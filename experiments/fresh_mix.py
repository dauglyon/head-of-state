"""Fresh readers mixed with the main reader: a middle ground between forgetting the earlier text and keeping it.

    uv run python -I experiments/fresh_mix.py          # results/fresh_mix.md

The confirmation (docs/LOG.md, 2026-11-28) found fresh readers at sentence starts help where the text before a
sentence is another document (news) and hurt where it is the same document (PubMed abstracts). Here a new segment's
emission while its fresh reader is alive is log(w p_fresh + (1 - w) p_main), w = 0 (the main reader alone, gated to
sentence starts), 0.25, 0.5, 0.75, 1 (restart_segmental.decode); then sentence-placed. All records used are tuning
data now: the seed-0 and seed-2 news and seed-0 disease-section streams, and the confirmation's news and PubMed
documents, which were read when the confirmation was scored.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import confirm_fresh as cf  # noqa: E402
import joined_documents as jd  # noqa: E402
import pubmed_rct  # noqa: E402
import restart_segmental as rs  # noqa: E402
from confirm_sentence import place  # noqa: E402

WS = (0.0, 0.25, 0.5, 0.75, 1.0)


def mixed(rec, w):
    from head_of_state.decoders import probs
    p, _ = probs(rec, rotations=1)
    out = dict(rec)
    out["fresh"] = {s: np.log(w * np.exp(np.asarray(v)) + (1 - w) * p[int(s):int(s) + len(v)]).tolist()
                    for s, v in rec["fresh"].items()}
    return out


def sets():
    for name, seed in (("ag_news", 0), ("ag_news", 2), ("wikisection", 0)):
        F = list(map(json.loads, (rs.OUT / f"{name}_seed{seed}.jsonl").open()))
        S = {r["id"]: r for r in map(json.loads, jd.out_file(name, seed, "sentence").open())}
        yield f"{name} seed {seed}", F, S, jd.DECLARED[name], len(jd.LISTS[name])
    for name in ("news", "pubmed"):
        F = list(map(json.loads, (cf.OUT / f"{name}_fresh.jsonl").open()))
        S = {r["id"]: r for r in map(json.loads, (cf.OUT / f"{name}_sentence.jsonl").open())}
        K = len(pubmed_rct.STATES if name == "pubmed" else jd.LISTS["ag_news"])
        yield f"{name} (confirmation documents)", F, S, cf.DECLARED[name], K


def main():
    from head_of_state.decoders import probs
    from head_of_state.metrics import pool, stream_counts
    print("Cells: token accuracy · switches placed within 16 tokens · false switches per 1,000 tokens; each decode "
          "then sentence-placed. w = weight of the fresh reader.\n")
    print("| Streams | " + " | ".join(f"w = {w:g}" for w in WS) + " |\n|---|" + "---|" * len(WS))
    for label, F, S, L, K in sets():
        cells = []
        for w in WS:
            c = []; tokens = 0
            for r in F:
                p, pos = probs(r, rotations=1); q, _ = probs(S[r["id"]], rotations=1)
                _, lab = rs.decode(mixed(r, w), L, K)
                c.append(stream_counts(place(lab, q), p, r["gold"], pos)); tokens += r["n_tokens"]
            cells.append(f"{pool(c, tokens)['accuracy']:.3f} · {sum(x['match'][16] for x in c)}/{sum(x['true_b'] for x in c)}"
                         f" · {1000 * sum(x['pred_b'] - x['match'][16] for x in c) / tokens:.1f}")
        print(f"| {label} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
