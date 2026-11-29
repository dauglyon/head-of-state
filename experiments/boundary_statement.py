"""Next-token evidence with the state stated where its stretch begins, at the true boundaries (an upper bound).

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/boundary_statement.py [--model base]
                                                                  # results/boundary_statement.md

The per-state caches state the current state once, before the whole stream; by the time the text predicts itself the
statement is thousands of tokens back and moves the next-token prediction by 0.002-0.024 nats per token
(docs/LOG.md). Here the statement sits at the start of the stretch it describes, so every token of the stretch is
real text that follows it, as a section's text follows its heading. For every true segment [a, e) of the seed-0 news
and disease-section streams, and every state k, the model reads one sequence and scores the segment's tokens:
  start     the approved opening naming k at the end ("The end of the following text is in state: k"), the stream up
            to e (the per-state-cache form, for comparison);
  boundary  the opening without that line, then each earlier segment preceded by a statement of its own true state,
            then the statement of k, then the segment;
  boundary, earlier plain   the same, with no statements before the earlier segments;
  boundary, earlier random  each earlier segment preceded by a statement of a random state (seed 0);
  boundary, earlier decoded the stream before a split into the runs of decode 4's labels (Viterbi, then
            sentence-placed, on the saved question readings), each preceded by a statement of its decoded state.
The statement (this project's wording, extending the approved opening's terms): "\\n\\nThe next stretch is in state:
<name>\\n\\n". Reported per form: the mean per-token margin of the true state over the mean of the other states, over the
whole segment and over its first 32 tokens, and the share of segments whose summed log-likelihood is highest for the
true state (whole segment / first 32 tokens).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joined_documents as jd  # noqa: E402
from head_of_state.next_token import PER_STATE_HEAD  # noqa: E402

STATEMENT = "\n\nThe next stretch is in state: {name}\n\n"
FORMS = ("start", "boundary", "boundary, earlier plain", "boundary, earlier random", "boundary, earlier decoded")
FIRST = 32


def model_path(which):
    if which == "base":
        return next(Path.home().glob(".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots/*/")).as_posix()
    return os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b")


def span_logp(model, seq, a, n):
    """log P(seq[a + i] | seq[:a + i]) for i < n, one causal pass; the output layer only over the span."""
    import torch
    with torch.no_grad():
        x = torch.tensor([seq], device="cuda")
        hid = model.model(input_ids=x).last_hidden_state[0, a - 1:a - 1 + n]
        lp = torch.log_softmax(model.get_output_embeddings()(hid).float(), -1)
        return lp.gather(1, x[0, a:a + n, None])[:, 0].cpu().numpy()


def runs(lab):
    """(start, end, label) for each run of equal labels."""
    out, a = [], 0
    for t in range(1, len(lab) + 1):
        if t == len(lab) or lab[t] != lab[a]:
            out.append((a, t, int(lab[a]))); a = t
    return out


def decode4(name, tok):
    """Decode 4 (Viterbi with the declared length, then sentence-placed) on the saved seed-0 readings."""
    import json
    from confirm_sentence import place
    from head_of_state.decoders import probs
    from head_of_state.settle import settled_labels
    S = {r["id"]: r for r in map(json.loads, jd.out_file(name, 0, "sentence").open())}
    out = {}
    for r in map(json.loads, jd.out_file(name, 0).open()):
        p, pos = probs(r, rotations=1); q, _ = probs(S[r["id"]], rotations=1)
        out[r["id"]] = place(settled_labels(p, pos, jd.DECLARED[name]), q)
    return out


def main(which, forms=FORMS):
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(model_path(which), dtype=torch.bfloat16, device_map="cuda").eval()
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    sep = tok.convert_tokens_to_ids("<|endoftext|>")
    start_tok = [sep] if isinstance(sep, int) and sep >= 0 else []
    out = [f"Model: {'Qwen3.5-4B-Base' if which == 'base' else 'H2O-Lightning-4B'}. Seed-0 streams, every true segment. "
           "Cells: mean per-token margin of the true state over the mean of the others (nats), whole segment / first "
           f"{FIRST} tokens · share of segments won by the true state, whole / first {FIRST}.\n",
           "| Streams | segments | " + " | ".join(forms) + " |", "|---|---|" + "---|" * len(forms)]
    for name in ("ag_news", "wikisection"):
        states = jd.LISTS[name]; names = list(states); K = len(names)
        kinds = "\n".join(f"- {n}: {d}" for n, d in states.items())
        head_k = [start_tok + enc(PER_STATE_HEAD.format(kinds=kinds, name=n)) for n in names]
        head_plain = start_tok + enc(PER_STATE_HEAD.split("The end of")[0].format(kinds=kinds))
        stmt = [enc(STATEMENT.format(name=n)) for n in names]
        res = {f: [] for f in forms}
        rng = np.random.default_rng(0)
        decoded = decode4(name, tok)
        for s in jd.streams_for(name, tok, 0):
            ids, gold = tokens_and_gold(tok, s["text"], s["spans"])
            cuts = [0] + [i for i in range(1, len(gold)) if gold[i] != gold[i - 1]] + [len(ids)]
            segs = list(zip(cuts[:-1], cuts[1:]))
            rand = [int(z) for z in rng.integers(0, K, len(segs))]          # a random state for each true segment
            dec = decoded[s["id"]]                                          # decode 4's labels for this stream
            for j, (a, e) in enumerate(segs):
                true, n = gold[a], e - a
                for f in forms:
                    rows = []
                    for k in range(K):
                        if f == "start":
                            seq, at = head_k[k] + ids[:e], len(head_k[k]) + a
                        else:
                            pre = list(head_plain)
                            if f == "boundary":
                                for a2, e2 in segs[:j]:
                                    pre += stmt[gold[a2]] + ids[a2:e2]
                            elif f == "boundary, earlier random":
                                for (a2, e2), z in zip(segs[:j], rand[:j]):
                                    pre += stmt[z] + ids[a2:e2]
                            elif f == "boundary, earlier decoded":
                                for a2, e2, z in runs(dec[:a]):
                                    pre += stmt[z] + ids[a2:e2]
                            else:
                                pre += ids[:a]
                            pre += stmt[k]
                            seq, at = pre + ids[a:e], len(pre)
                        rows.append(span_logp(model, seq, at, n))
                    lp = np.stack(rows)                                     # [K, n]
                    other = np.delete(lp, true, 0)
                    whole = lp.sum(1); first = lp[:, :FIRST].sum(1)
                    res[f].append(((lp[true] - other.mean(0)).mean(), (lp[true, :FIRST] - other[:, :FIRST].mean(0)).mean(),
                                   int(whole.argmax() == true), int(first.argmax() == true)))
            print(f"{name} {s['id']} done", flush=True)
        cell = lambda r: (f"{np.mean([x[0] for x in r]):+.3f} / {np.mean([x[1] for x in r]):+.3f} · "
                          f"{np.mean([x[2] for x in r]):.2f} / {np.mean([x[3] for x in r]):.2f}")
        out.append(f"| {name} | {len(res[forms[0]])} | " + " | ".join(cell(res[f]) for f in forms) + " |")
    print("\n".join(out))


if __name__ == "__main__":
    main("base" if "base" in sys.argv else "h2o", forms=[f for f in FORMS if "only-new" not in sys.argv or "random" in f or "decoded" in f])
