"""Segmental decoding in the stream: fresh question readers started at recent sentence starts.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/restart_segmental.py run --list ag_news [--seed 0]
    uv run python -I experiments/restart_segmental.py report        # results/restart_segmental.md

The question readout is held back after a switch by the text before it; re-reading a new segment with nothing before
it was worth +5 to +9 points as an upper bound (docs/LOG.md, 2026-11-26), and switches placed at sentences helped on
unread documents (2026-11-27). Here, beside the main reader (the frozen question readout over the whole stream), up to
B fresh readers run at once, each started at one of the last B sentence starts with nothing before it; every reader is
fed each token once, in order, with its own cache, and gives a reading at every token. Decoder states are pairs (s,
k): the current segment began at sentence start s, in state k. A state's emission at token t is the reading of the
reader started at s while that reader is alive, and the main reader's after it has been replaced (lag matters near a
segment's start). A switch may begin only at a sentence start, into the reader starting there; stay 1 - 1/L, the
rest spread over the other states. The live output is the max-product forward pass, the settled labels its Viterbi
path; both give a label for every token. Weight 1 on log readings, as the main readout.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joined_documents as jd  # noqa: E402
from common import RUNS  # noqa: E402
from confirm_sentence import sentence_starts  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "restart_segmental"
B = 3


def run(name, seed):
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.h2o import H2OReader
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda")
    mk = lambda: H2OReader(model, tok, jd.LISTS[name], unit=jd.UNIT, **FROZEN)
    main, pool_ = mk(), [mk() for _ in range(B)]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{name}_seed{seed}.jsonl"
    done = {json.loads(l)["id"] for l in f.open()} if f.exists() else set()
    with f.open("a") as out:
        for s in jd.streams_for(name, tok, seed):
            if s["id"] in done:
                continue
            rec = read_fresh(main, pool_, tok, s)
            out.write(json.dumps(rec) + "\n"); out.flush()
            print(f"{s['id']}: {rec['n_tokens']} tokens, {1000 * rec['seconds'] / rec['n_tokens']:.0f} ms/token", flush=True)


def read_fresh(main, pool_, tok, s):
    """One stream: the main reader's readings at every token, and those of fresh readers started at each of the last B
    sentence starts (pool_ holds B readers, reused oldest first). A run_stream-format record plus "fresh"."""
    from head_of_state.harness import tokens_and_gold
    ids, gold = tokens_and_gold(tok, s["text"], s["spans"])
    allow = sentence_starts(tok, ids)
    main.reset()
    live = []                                   # (start, reader), oldest first
    main_rows, fresh = [], {}
    t0 = time.time()
    for t, x in enumerate(ids):
        if allow[t] and t > 0:                  # a new sentence starts: start a fresh reader here
            rd = pool_[0] if len(live) < B else live.pop(0)[1]
            if len(live) < B:
                pool_.append(pool_.pop(0))
            rd.reset()
            live.append((t, rd)); fresh[t] = []
        main_rows.append(main.push_tokens([x])[0].detail)
        for st, rd in live:
            fresh[st].append(rd.push_tokens([x])[0].detail[0])
    return {"id": s["id"], "n_tokens": len(ids), "gold": gold, "shifts": [0], "stride": 1,
            "positions": list(range(1, len(ids) + 1)), "shift_logp": main_rows,
            "sentence_starts": [int(t) for t in np.flatnonzero(allow)],
            "fresh": {str(k): v for k, v in fresh.items()}, "B": B, "seconds": time.time() - t0}


def decode(rec, L, K):
    """(live labels, settled labels): Viterbi over (segment start, state)."""
    from head_of_state.decoders import probs
    p, _ = probs(rec, rotations=1)
    main = np.log(np.maximum(p, 1e-12))                             # [T, K]
    T = rec["n_tokens"]
    fresh = {int(s): np.asarray(v) for s, v in rec["fresh"].items()}   # start -> [n, K] log-probabilities
    starts = [0] + sorted(fresh)
    is_start = np.zeros(T, bool); is_start[list(fresh)] = True
    stay, move = np.log(1 - 1 / L), np.log(1 / L / (K - 1))
    # emission of hypothesis (s, k) at token t: fresh reading while reader s is alive (t - s < len), else main
    def emit(s, t):
        if s in fresh and t - s < len(fresh[s]):
            return fresh[s][t - s]
        return main[t]
    idx = {s: i for i, s in enumerate(starts)}
    NEG = -1e18
    delta = np.full((len(starts), K), NEG); delta[0] = main[0] - np.log(K)
    back = []                                                       # per t: (from start index, from k) for new segments
    live_lab = [int(delta[0].argmax())]
    for t in range(1, T):
        new = delta + stay
        rec_back = None
        if is_start[t]:
            i = idx[t]
            flat = delta.reshape(-1)
            order = np.argsort(-flat)
            best_from = []
            for k in range(K):                                      # best previous (s', k') with k' != k
                for o in order:
                    sp, kp = divmod(int(o), K)
                    if kp != k:
                        best_from.append((flat[o] + move, sp, kp)); break
            new[i] = [b[0] for b in best_from]
            rec_back = (i, [(b[1], b[2]) for b in best_from])
        for s in starts:
            if s <= t:                       # segments that have begun by token t
                new[idx[s]] = new[idx[s]] + emit(s, t)
        delta = new
        back.append(rec_back)
        live_lab.append(int(delta.reshape(-1).argmax() % K))
    # backtrack: walk back from the best final state; a new segment at t records where it came from
    i, k = divmod(int(delta.reshape(-1).argmax()), K)
    lab = np.zeros(T, int)
    t = T - 1
    while t >= 0:
        s = starts[i]
        lab[s:t + 1] = k
        if s == 0:
            break
        i, k = back[s - 1][1][k]
        t = s - 1
    return np.asarray(live_lab), lab


def report():
    from head_of_state.decoders import probs
    from head_of_state.metrics import pool, stream_counts
    from head_of_state.settle import online_labels, settled_labels
    print("Cells: token accuracy · switches placed within 16 tokens · false switches per 1,000 tokens · time to notice "
          "(tokens, live output).\n")
    print("| Streams | main reader alone (Viterbi) | with fresh readers at the last 3 sentence starts |\n|---|---|---|")
    for f in sorted(OUT.glob("*.jsonl")):
        if f.stat().st_size == 0:
            continue
        name = f.stem.rsplit("_seed", 1)[0]
        L, K = jd.DECLARED[name], len(jd.LISTS[name])
        a, b = [], []; tokens = 0
        for r in map(json.loads, f.open()):
            p, pos = probs(r, rotations=1)
            a.append((stream_counts(settled_labels(p, pos, L), p, r["gold"], pos), stream_counts(online_labels(p, pos, L), p, r["gold"], pos)))
            live, lab = decode(r, L, K)
            b.append((stream_counts(lab, p, r["gold"], pos), stream_counts(live, p, r["gold"], pos)))
            tokens += r["n_tokens"]
        cell = lambda cs: (f"{pool([c for c, _ in cs], tokens)['accuracy']:.3f} · {sum(c['match'][16] for c, _ in cs)}/"
                           f"{sum(c['true_b'] for c, _ in cs)} · {1000 * sum(c['pred_b'] - c['match'][16] for c, _ in cs) / tokens:.1f}"
                           f" · {pool([o for _, o in cs], tokens)['mean_delay']:.0f}")
        print(f"| {f.stem} | {cell(a)} | {cell(b)} |")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "run":
        run(a[a.index("--list") + 1], int(a[a.index("--seed") + 1]) if "--seed" in a else 0)
    else:
        report()
