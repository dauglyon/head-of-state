"""A moving window for the question readout: the cache rebuilt from the recent text whenever it reaches twice the window.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/staggered_window.py run --list ag_news --factor 1|2
    uv run python -I experiments/staggered_window.py report        # results/staggered_window.md

A cache whose oldest tokens can be popped is not available on this model: 24 of its 32 layers are Gated DeltaNet
layers whose state has no per-token removal (Yang et al. 2025, eq. 10), and in the attention layers the remaining
entries were computed while attending to the popped tokens. StreamingLLM's reference point, "sliding window with
re-computation" (Xiao et al. 2024, Fig. 1), rebuilds the cache from the last W tokens and so holds nothing older. The
reader already rebuilds its cache from the instruction plus the last keep_ctx tokens when it reaches max_ctx (its
context-limit re-anchoring); with keep_ctx = W and max_ctx = the instruction + 2W + the question, the cache always
holds between W and 2W of the latest stream tokens and nothing before them, at the cost of one W-token pass every W
tokens. W = factor x the declared length; otherwise the frozen question readout; records in run_stream's format.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joined_documents as jd  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "staggered_window"


def run(name, factor, seed=0):
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.h2o import H2OReader
    from head_of_state.harness import run_stream
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda")
    W = int(factor * jd.DECLARED[name])
    probe = H2OReader(model, tok, jd.LISTS[name], unit=jd.UNIT, **FROZEN)
    max_ctx = len(probe.head_ids) + 2 * W + max(len(b) for b in probe.branches)
    reader = H2OReader(model, tok, jd.LISTS[name], unit=jd.UNIT, **dict(FROZEN, max_ctx=max_ctx, keep_ctx=W))
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{name}_seed{seed}_W{factor:g}.jsonl"
    done = {json.loads(l)["id"] for l in f.open()} if f.exists() else set()
    with f.open("a") as out:
        for s in jd.streams_for(name, tok, seed):
            if s["id"] in done:
                continue
            rec = dict(run_stream(reader, s, tok), W=W)
            out.write(json.dumps(rec) + "\n"); out.flush()
            print(f"{s['id']} W={W}: {1000 * rec['seconds'] / rec['n_tokens']:.0f} ms/token", flush=True)


def report():
    from head_of_state.decoders import probs
    from head_of_state.metrics import pool, stream_counts
    from head_of_state.settle import settled_labels
    print("Cells: token accuracy · switches placed within 16 tokens · false switches per 1,000 tokens.\n")
    print("| Streams | full history (the question readout as run) | moving window |\n|---|---|---|")
    for f in sorted(OUT.glob("*.jsonl")):
        name, rest = f.stem.split("_seed")
        seed = int(rest.split("_")[0]); L = jd.DECLARED[name]
        base = {r["id"]: r for r in map(json.loads, jd.out_file(name, seed).open())}
        a, b = [], []; tokens = 0
        for r in map(json.loads, f.open()):
            for rec, cs in ((base[r["id"]], a), (r, b)):
                p, pos = probs(rec, rotations=1)
                cs.append(stream_counts(settled_labels(p, pos, L), p, rec["gold"], pos))
            tokens += r["n_tokens"]
        cell = lambda c: (f"{pool(c, tokens)['accuracy']:.3f} · {sum(x['match'][16] for x in c)}/{sum(x['true_b'] for x in c)}"
                          f" · {1000 * sum(x['pred_b'] - x['match'][16] for x in c) / tokens:.1f}")
        print(f"| {f.stem} | {cell(a)} | {cell(b)} |")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "run":
        run(a[a.index("--list") + 1], float(a[a.index("--factor") + 1]))
    else:
        report()
