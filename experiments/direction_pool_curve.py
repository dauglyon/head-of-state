"""Exploratory: how the direction placer improves with the amount of unlabelled text read under the same states.

    uv run python -I experiments/direction_pool_curve.py        # results/direction_pool_curve.json

For each document of the read confirm_fast sets, layer-20 directions are fitted (difference of means on the main
reader's own top states, no labels) on a pool of n other documents of the set, drawn at random (20 draws per n, seed
0), and used to move the switches of the label-free lag-aware decode earlier (lag_plus_directions.py). Reported per n:
the mean token accuracy over held-out documents, and the pool's size in tokens. n = 0 is the decode with no placing.
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import confirm_fast as cf
import lag_plus_directions as lpd                       # dirs() and the label-free rise curve, computed on import
import lag_viterbi as lv
from head_of_state.metrics import stream_counts
from head_of_state.refine import refine_switches

rng = np.random.default_rng(0)
out = {}
for name in cf.SETS:
    A = np.load(HERE / "runs" / "activations" / f"fast_{name}_old" / "acts_layer20.npz")
    R = list(map(json.loads, (cf.OUT / f"{name}.jsonl").open())); K = len(R[0]["q_old"][0]); Ld = cf.DECLARED[name]
    data = [(r, np.exp(np.asarray(r["q_old"])), A[str(r["id"])].astype(np.float32)) for r in R]
    base = [lv.decode(p, Ld, lpd.rise) for _, p, _ in data]
    sizes = [0, 1, 2, 4, 8, 16, 32, len(data) - 1]
    sizes = sorted({n for n in sizes if n <= len(data) - 1})
    rows = []
    for n in sizes:
        ok = tot = pool_tokens = draws = 0
        for i, (r, p, X) in enumerate(data):
            others = [j for j in range(len(data)) if j != i]
            for _ in range(1 if n in (0, len(others)) else 20):
                pick = rng.choice(others, n, replace=False) if n else []
                lab = base[i]
                if n:
                    q = lpd.dirs(np.concatenate([data[j][2] for j in pick]), np.concatenate([data[j][1].argmax(1) for j in pick]), K, X)
                    if q is not None:
                        lab = refine_switches(lab, q)
                ok += int((np.asarray(lab) == np.asarray(r["gold"])).sum()); tot += len(lab)
                pool_tokens += sum(len(data[j][1]) for j in pick); draws += 1
        rows.append({"pool_documents": n, "pool_tokens": pool_tokens / draws, "accuracy": ok / tot})
        print(f"{name} n={n:2d} pool {pool_tokens / draws:7.0f} tokens: accuracy {ok / tot:.3f}", flush=True)
    out[name] = rows
(HERE.parent / "results" / "direction_pool_curve.json").write_text(json.dumps(out, indent=1))
