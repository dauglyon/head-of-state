"""Several question readers stepped together, one forward pass per token for all their cache updates and one for all
their question branches.

A one-token step reads all of the model's weights, so readers stepped one by one each pay that cost. Here their caches
are stacked into one batch: key/value tensors left-padded to the longest cache and masked, DeltaNet conv and
recurrent states stacked by row, each row given its own positions. After a cache update the rows are split back into
the readers' caches; after a question branch the stacked copy is discarded, so each reader's cache holds only its
instruction and the text. A reading is the same quantity as H2OReader's and TargetedH2OReader's (letter
log-probabilities at their temperature, one option ordering); bfloat16 arithmetic differs slightly with the batch shape
(experiments/batched_readers.py check: at most 0.13 in letter log-probability over 80 tokens, the likeliest state
unchanged). No re-anchoring: a stream must fit in the readers' max_ctx.
"""
from __future__ import annotations

import copy
import inspect

import torch


def _is_linear(layer):
    return hasattr(layer, "recurrent_states")


def _stack(caches):
    """One cache holding every reader's cache as a row; returns (cache, pads) with pads[b] the left padding of row b."""
    lens = [c.get_seq_length() for c in caches]
    T = max(lens)
    out = copy.copy(caches[0])
    out.layers = []
    for parts in zip(*[c.layers for c in caches]):
        new = copy.copy(parts[0])
        if _is_linear(parts[0]):
            for name in ("conv_states", "recurrent_states"):
                setattr(new, name, {i: torch.cat([getattr(p, name)[i] for p in parts]) for i in getattr(parts[0], name)})
            for name in ("has_previous_state", "is_conv_states_initialized", "is_recurrent_states_initialized"):
                setattr(new, name, dict(getattr(parts[0], name)))
        else:
            def pad(t, n):
                return torch.cat([t.new_zeros(*t.shape[:2], T - n, t.shape[3]), t], dim=2) if n < T else t
            new.keys = torch.cat([pad(p.keys, n) for p, n in zip(parts, lens)])
            new.values = torch.cat([pad(p.values, n) for p, n in zip(parts, lens)])
        out.layers.append(new)
    return out, lens, T


def _run(model, caches, inputs, keep: bool):
    """One forward pass over every reader's cache plus its input tokens (right-padded to the longest). Returns the
    logits at each row's last real input token; with keep=True the inputs are appended to the readers' caches."""
    stacked, lens, T = _stack(caches)
    n = max(len(x) for x in inputs)
    B = len(caches)
    dev = next(model.parameters()).device
    x = torch.zeros(B, n, dtype=torch.long, device=dev)
    allow = torch.zeros(B, n, T + n, dtype=torch.bool, device=dev)
    pos = torch.zeros(B, n, dtype=torch.long, device=dev)
    causal = torch.ones(n, n, dtype=torch.bool, device=dev).tril()
    for b, (ids, L) in enumerate(zip(inputs, lens)):
        x[b, :len(ids)] = torch.tensor(ids, device=dev)
        allow[b, :, T - L:T] = True
        allow[b, :, T:] = causal
        pos[b] = L + torch.arange(n, device=dev)
    mask = torch.zeros(B, 1, n, T + n, dtype=torch.bfloat16, device=dev).masked_fill(~allow[:, None], float("-inf"))
    kw = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    with torch.no_grad():                  # the output layer only at each row's last real token
        hid = model.model(input_ids=x, position_ids=pos, use_cache=True, **{kw: stacked},
                          attention_mask={"full_attention": mask, "linear_attention": None}).last_hidden_state
        sel = torch.stack([hid[b, len(ids) - 1] for b, ids in enumerate(inputs)])
        logits = model.get_output_embeddings()(sel).float()
    if keep:
        assert all(len(ids) == n for ids in inputs), "cache updates must have equal lengths"
        for b, (c, L) in enumerate(zip(caches, lens)):
            for layer, big in zip(c.layers, stacked.layers):
                if _is_linear(layer):
                    for name in ("conv_states", "recurrent_states"):
                        for i, t in getattr(big, name).items():
                            getattr(layer, name)[i] = t[b:b + 1].clone()
                    layer.has_previous_state = dict(big.has_previous_state)
                else:
                    layer.keys = big.keys[b:b + 1, :, T - L:].contiguous()
                    layer.values = big.values[b:b + 1, :, T - L:].contiguous()
    return logits


def _branch(reader):
    """The token ids a reader appends to read the state now (its question branch; one option ordering)."""
    if hasattr(reader, "_span_open"):          # TargetedH2OReader: the current sentence, then the question
        span = reader._enc(reader._span_open()) + reader._escape(reader._span()) + reader._enc(reader._span_close())
        return span + reader._enc(reader._options(0) + reader._tail_text)
    return reader.branches[0]


def step(model, readers, token):
    """Feed one stream token to every reader and read each: [K] letter log-probabilities per reader (state order)."""
    for r in readers:
        r.stream.append(token)
        assert r.n_cached + 1 + len(_branch(r)) + 64 < r.max_ctx, "stream too long for the batched path (no re-anchoring)"
    _run(model, [r.cache for r in readers], [r._escape([token]) if hasattr(r, "_escape") else [token] for r in readers],
         keep=True)
    for r in readers:
        r.n_cached += 1
    logits = _run(model, [r.cache for r in readers], [_branch(r) for r in readers], keep=False)
    return [torch.log_softmax(lg[r.letters] / r.temperature, -1).tolist() for lg, r in zip(logits, readers)]




# ------------------------------------------------------------------ one pass per token: the new token inside the branch
#
# step() runs two passes per token: one adds the token to the readers' caches, one reads their question branches. Both
# start from the same cache, so the token can instead lead each branch row, provided the cache afterwards holds the
# state after that first token and nothing of the branch. Attention layers: keep the first token's keys and values,
# drop the rest. Gated DeltaNet layers return only the state after the whole input, so while _KEEP_FIRST is set their
# forward (patched below) runs the recurrence on the first token alone, keeps that state and conv window, and continues
# through the branch from it; the projections and the convolution still run over all tokens together, so the weights
# are read once per pass. The arithmetic is the same as step(); only bfloat16 rounding differs.

_KEEP_FIRST = False
_PATCHED = False


def _install():
    global _PATCHED
    if _PATCHED:
        return
    import torch.nn.functional as F
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    orig = m.Qwen3_5GatedDeltaNet.forward

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if not _KEEP_FIRST or cache is None or hidden_states.shape[1] < 2:
            return orig(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
        hidden_states = m.apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape
        conv_state = cache.get_conv_state(self.layer_idx, state_idx=0)
        recurrent_state = cache.get_recurrent_state(self.layer_idx, state_idx=0)
        old_conv = conv_state.clone() if conv_state is not None else None
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        raw_first = mixed_qkv[:, :, :1]
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        mixed_qkv = cache.update_conv_state(mixed_qkv, self.layer_idx, conv_kernel_size=self.conv_kernel_size)
        mixed_qkv = m.causal_conv1d_fn(mixed_qkv, self.conv1d.weight.squeeze(1), self.conv1d.bias,
                                       activation=self.activation)[:, :, -seq_len:]
        if old_conv is not None:                     # the conv window after the first token only
            conv_state.copy_(torch.cat([old_conv, raw_first], dim=-1)[..., -old_conv.shape[-1]:])
        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        out0, state0 = m.torch_recurrent_gated_delta_rule(
            query[:, :1], key[:, :1], value[:, :1], g=g[:, :1], beta=beta[:, :1], initial_state=recurrent_state,
            output_final_state=True, use_qk_l2norm_in_kernel=True)
        rest, _ = m.torch_chunk_gated_delta_rule(
            query[:, 1:].contiguous(), key[:, 1:].contiguous(), value[:, 1:].contiguous(), g=g[:, 1:].contiguous(),
            beta=beta[:, 1:].contiguous(), initial_state=state0, output_final_state=False, use_qk_l2norm_in_kernel=True)
        cache.update_recurrent_state(state0, self.layer_idx)
        core = torch.cat([out0, rest], dim=1).reshape(-1, self.head_v_dim)
        core = self.norm(core, z.reshape(-1, self.head_v_dim)).reshape(batch_size, seq_len, -1)
        return self.out_proj(core)

    m.Qwen3_5GatedDeltaNet.forward = forward
    _PATCHED = True


def _run_first(model, caches, inputs):
    """One pass over every reader's cache plus its input (first token, then its branch; right-padded). The first token
    is kept in each reader's cache, the branch discarded. Returns the logits at each row's last real token."""
    global _KEEP_FIRST
    _install()
    stacked, lens, T = _stack(caches)
    n = max(len(x) for x in inputs)
    B = len(caches)
    dev = next(model.parameters()).device
    x = torch.zeros(B, n, dtype=torch.long, device=dev)
    allow = torch.zeros(B, n, T + n, dtype=torch.bool, device=dev)
    pos = torch.zeros(B, n, dtype=torch.long, device=dev)
    causal = torch.ones(n, n, dtype=torch.bool, device=dev).tril()
    for b_, (ids, L) in enumerate(zip(inputs, lens)):
        x[b_, :len(ids)] = torch.tensor(ids, device=dev)
        allow[b_, :, T - L:T] = True
        allow[b_, :, T:] = causal
        pos[b_] = L + torch.arange(n, device=dev)
    mask = torch.zeros(B, 1, n, T + n, dtype=torch.bfloat16, device=dev).masked_fill(~allow[:, None], float("-inf"))
    kw = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    _KEEP_FIRST = True
    try:
        with torch.no_grad():
            hid = model.model(input_ids=x, position_ids=pos, use_cache=True, **{kw: stacked},
                              attention_mask={"full_attention": mask, "linear_attention": None}).last_hidden_state
    finally:
        _KEEP_FIRST = False
    sel = torch.stack([hid[b_, len(ids) - 1] for b_, ids in enumerate(inputs)])
    logits = model.get_output_embeddings()(sel).float()
    for b_, (c, L) in enumerate(zip(caches, lens)):
        for layer, big in zip(c.layers, stacked.layers):
            if _is_linear(layer):
                for name in ("conv_states", "recurrent_states"):
                    for i, t in getattr(big, name).items():
                        getattr(layer, name)[i] = t[b_:b_ + 1].clone()
                layer.has_previous_state = dict(big.has_previous_state)
            else:
                layer.keys = big.keys[b_:b_ + 1, :, T - L:T + 1].contiguous()
                layer.values = big.values[b_:b_ + 1, :, T - L:T + 1].contiguous()
    return logits


def step_fused(model, readers, token):
    """step() in one forward pass per token (see above): the same readings."""
    for r in readers:
        r.stream.append(token)
        assert r.n_cached + 1 + len(_branch(r)) + 64 < r.max_ctx, "stream too long for the batched path (no re-anchoring)"
    inputs = [(r._escape([token]) if hasattr(r, "_escape") else [token]) + _branch(r) for r in readers]
    assert all(len(i) > 1 for i in inputs)
    logits = _run_first(model, [r.cache for r in readers], inputs)
    for r in readers:
        r.n_cached += 1
    return [torch.log_softmax(lg[r.letters] / r.temperature, -1).tolist() for lg, r in zip(logits, readers)]
