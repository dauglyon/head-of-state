"""Next-token emissions from branches opened at each sentence start, the state stated where its stretch begins.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/branch_reader.py check       # branch == full recompute
    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/branch_reader.py run --list ag_news [--seed 0] [--feedback]
    uv run python -I experiments/branch_reader.py report                                   # results/branch_reader.md

One cache holds the approved opening (the catalogue of states, without the line naming a state) and the stream. At
every sentence start s (and at the first token) the cache is copied K times and each copy is fed the statement of one
state ("\\n\\nThe next stretch is in state: <name>\\n\\n", as in boundary_statement.py); from then on every stream
token is fed once into the main cache and every branch. The emission of state k at token t is the branch's
log P(token t | opening, stream before s, statement of k, stream from s to t - 1): the text itself, predicted after a
nearby statement of the state, with all earlier text kept. The branches are replaced at the next sentence start, so a
state's statement is never more than one sentence back. Decoded with the HMM-like decoder: Viterbi over states, stay
1 - 1/L, a switch allowed only into a sentence start (where the branches restart), weight 1; the live output is the
max-product forward pass. Records keep the plain prediction (main cache) beside the K emissions.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joined_documents as jd  # noqa: E402
from boundary_statement import STATEMENT  # noqa: E402
from common import RUNS  # noqa: E402
from confirm_sentence import sentence_starts, viterbi_gated  # noqa: E402
from head_of_state.next_token import PER_STATE_HEAD  # noqa: E402

OUT = RUNS / "branch_reader"


class BranchReader:
    def __init__(self, model, tok, states):
        import inspect
        self.model, self.tok = model.eval(), tok
        self.dev = next(model.parameters()).device
        self.kw = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
        self.names = list(states); self.K = len(states)
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        sep = tok.convert_tokens_to_ids("<|endoftext|>")
        kinds = "\n".join(f"- {n}: {d}" for n, d in states.items())
        self.opening = ([sep] if isinstance(sep, int) and sep >= 0 else []) + enc(PER_STATE_HEAD.split("The end of")[0].format(kinds=kinds))
        self.stmt = [enc(STATEMENT.format(name=n)) for n in self.names]

    def _step(self, ids, cache):
        import torch
        with torch.no_grad():
            out = self.model(input_ids=torch.tensor([ids], device=self.dev), use_cache=True, **{self.kw: cache})
        new = out[self.kw] if self.kw in out.keys() else out.past_key_values
        return torch.log_softmax(out.logits[0, -1].float(), -1), new

    def stream(self, ids, starts, feedback=False, L=None):
        """(branch_logp [T, K], plain_logp [T]): log-probabilities of ids[t] given everything before it.

        feedback: at each sentence start, the live decoder's state z (max-product forward pass over the branch
        emissions so far, switches at sentence starts, stay 1 - 1/L) is written into the stream. If z differs from
        the last state written, the branch that stated z before the sentence just ended becomes the main cache, so
        the stream from then on holds "... statement of z, that sentence, ..."; otherwise the plain main cache stays.
        Statements are written only where the live state changes, as at segment starts in boundary_statement.py."""
        lp_main, main = self._step(self.opening, None)
        branches, rows, plain = None, [], []
        K = self.K
        stay, move = (np.log(1 - 1 / L), np.log(1 / L / (K - 1))) if feedback else (0.0, 0.0)
        delta, stated, written = np.zeros(K), None, []
        for t, x in enumerate(ids):
            if starts[t]:
                if feedback and branches is not None:
                    z = int(delta.argmax())
                    if z != stated:
                        lp_main, main = branches[z]; stated = z; written.append((t, z))
                if feedback and t > 0:          # a switch may begin here
                    delta = np.maximum(delta + stay, delta.max() + move) if K > 1 else delta
                branches = [self._step(self.stmt[k], copy.deepcopy(main)) for k in range(self.K)]
            rows.append([float(lp[x]) for lp, _ in branches]); plain.append(float(lp_main[x]))
            if feedback:
                delta = delta + np.asarray(rows[-1]); delta -= delta.max()
            lp_main, main = self._step([x], main)
            branches = [self._step([x], c) for _, c in branches]
        self.written = written
        return np.asarray(rows), np.asarray(plain)


def load_model():
    import torch
    from transformers import AutoModelForCausalLM
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[os.environ.get("HOS_DTYPE", "bf16")]   # number format
    return AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                dtype=dtype, device_map="cuda").eval()


def check():
    """The streamed branch emissions equal one full pass over opening + stream before s + statement + stream after."""
    import torch
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer(); model = load_model()
    rd = BranchReader(model, tok, jd.LISTS["ag_news"])
    s = jd.streams_for("ag_news", tok, 0)[0]
    ids = tokens_and_gold(tok, s["text"], s["spans"])[0][:120]
    starts = sentence_starts(tok, ids)
    rows, plain = rd.stream(ids, starts)
    last = max(t for t in range(len(ids)) if starts[t])
    with torch.no_grad():                 # the plain reader, no branching: streamed against one full pass
        lp0 = torch.log_softmax(model(input_ids=torch.tensor([rd.opening + ids], device="cuda")).logits[0].float(), -1)
    h = len(rd.opening)
    full0 = np.asarray([float(lp0[h - 1 + t, ids[t]]) for t in range(len(ids))])
    d0 = np.abs(full0 - plain)
    print(f"plain: max |streamed - full pass| over {len(ids)} tokens = {d0.max():.4f}, mean {d0.mean():.4f}")
    worst, diffs, fulls = 0.0, [], []
    for k in range(rd.K):
        seq = rd.opening + ids[:last] + rd.stmt[k] + ids[last:]
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([seq], device="cuda")).logits[0].float()
        lp = torch.log_softmax(lg, -1)
        a = len(rd.opening) + last + len(rd.stmt[k])
        full = [float(lp[a - 1 + i, ids[last + i]]) for i in range(len(ids) - last)]
        fulls.append(full)
        dk = np.abs(np.asarray(full) - rows[last:, k]); diffs.append(dk)
        worst = max(worst, float(dk.max()))
    print(f"branches at sentence start {last}: max |streamed - full pass| over {len(ids) - last} tokens x {rd.K} states"
          f" = {worst:.4f}, mean {np.concatenate(diffs).mean():.4f}")
    # what the decoder uses: differences between two states' log-probabilities summed over the sentence
    F = np.asarray(fulls).sum(1); S = rows[last:].sum(0)
    pair = [(j, k) for j in range(rd.K) for k in range(j + 1, rd.K)]
    err = [abs((F[j] - F[k]) - (S[j] - S[k])) for j, k in pair]
    print(f"summed over the sentence, state j minus state k: streamed vs full pass differ by at most {max(err):.4f}"
          f" nats (mean {np.mean(err):.4f}); the full-pass differences themselves span "
          f"{min(abs(F[j] - F[k]) for j, k in pair):.3f}-{max(abs(F[j] - F[k]) for j, k in pair):.3f}")
    # the same sentence fed as one chunk into a cache that holds opening + stream before it + statement
    C = []
    for k in range(rd.K):
        lp_first, c = rd._step(rd.opening + ids[:last] + rd.stmt[k], None)
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids[last:]], device="cuda"), use_cache=True, **{rd.kw: c})
        lpc = torch.log_softmax(out.logits[0].float(), -1)
        first = float(lp_first[ids[last]])  # the sentence's first token, from the prefix pass's last position
        C.append(first + sum(float(lpc[i, ids[last + i + 1]]) for i in range(len(ids) - last - 1)))
    C = np.asarray(C)
    errc = [abs((F[j] - F[k]) - (C[j] - C[k])) for j, k in pair]
    print(f"sentence fed as one chunk after a one-pass prefix: differs from the full pass by at most {max(errc):.4f} nats"
          f" (mean {np.mean(errc):.4f})")


def run(name, seed, feedback=False):
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer(); model = load_model()
    rd = BranchReader(model, tok, jd.LISTS[name])
    OUT.mkdir(parents=True, exist_ok=True)
    fmt = "" if os.environ.get("HOS_DTYPE", "bf16") == "bf16" else "_" + os.environ["HOS_DTYPE"]
    f = OUT / f"{name}_seed{seed}{'_feedback' if feedback else ''}{fmt}.jsonl"
    done = {json.loads(l)["id"] for l in f.open()} if f.exists() else set()
    with f.open("a") as out:
        for s in jd.streams_for(name, tok, seed):
            if s["id"] in done:
                continue
            ids, gold = tokens_and_gold(tok, s["text"], s["spans"])
            starts = sentence_starts(tok, ids)
            t0 = time.time()
            rows, plain = rd.stream(ids, starts, feedback=feedback, L=jd.DECLARED[name])
            out.write(json.dumps({"id": s["id"], "n_tokens": len(ids), "gold": gold, "branch_logp": rows.tolist(),
                                  "plain_logp": plain.tolist(), "written": getattr(rd, "written", []), "sentence_starts": [int(t) for t in np.flatnonzero(starts)],
                                  "seconds": time.time() - t0}) + "\n"); out.flush()
            print(f"{s['id']}: {len(ids)} tokens, {1000 * (time.time() - t0) / len(ids):.0f} ms/token", flush=True)


def report():
    from head_of_state.decoders import probs
    from head_of_state.metrics import pool, stream_counts
    from head_of_state.settle import settled_labels
    print("Seed-0 tuning streams. Cells: token accuracy · switches placed within 16 tokens · false switches per 1,000 "
          "tokens.\n")
    print("| Streams | question readout (Viterbi) | branch emissions (Viterbi, switches at sentence starts) | mean evidence "
          "for the true state over the mean of the others, nats per token |\n|---|---|---|---|")
    for f in sorted(OUT.glob("*.jsonl")):
        if f.stat().st_size == 0:
            continue
        name, seed = f.stem.replace("_feedback", "").replace("_fp16", "").rsplit("_seed", 1)
        L = jd.DECLARED[name]
        base = {r["id"]: r for r in map(json.loads, jd.out_file(name, int(seed)).open())}
        a, b, ev = [], [], []; tokens = 0
        for r in map(json.loads, f.open()):
            q = base[r["id"]]; p, pos = probs(q, rotations=1)
            a.append(stream_counts(settled_labels(p, pos, L), p, q["gold"], pos))
            lp = np.asarray(r["branch_logp"]); g = np.asarray(r["gold"])
            allow = np.zeros(r["n_tokens"], bool); allow[r["sentence_starts"]] = True
            b.append(stream_counts(viterbi_gated(lp, L, allow), p, r["gold"], pos))
            K = lp.shape[1]; tr = lp[np.arange(len(g)), g]
            ev.append(float(np.mean(tr - (lp.sum(1) - tr) / (K - 1))))
            tokens += r["n_tokens"]
        cell = lambda c: (f"{pool(c, tokens)['accuracy']:.3f} · {sum(x['match'][16] for x in c)}/{sum(x['true_b'] for x in c)}"
                          f" · {1000 * sum(x['pred_b'] - x['match'][16] for x in c) / tokens:.1f}")
        print(f"| {f.stem} | {cell(a)} | {cell(b)} | {np.mean(ev):+.3f} |")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "check":
        check()
    elif a[1] == "run":
        run(a[a.index("--list") + 1], int(a[a.index("--seed") + 1]) if "--seed" in a else 0, feedback="--feedback" in a)
    else:
        report()
