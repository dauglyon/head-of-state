"""Exploratory: the label-free lag-aware decoder followed by the direction placer (read confirm_fast sets, one reader)."""
import json, sys; sys.path.insert(0, "experiments"); sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, joined_documents as jd, lag_viterbi as lv, confirm_fast as cf
from head_of_state.decoders import probs
from head_of_state.metrics import pool, stream_counts
from head_of_state.refine import refine_switches
from head_of_state.settle import settled_labels
exec(open(__import__("pathlib").Path(__file__).resolve().parent / "direction_placer_within.py").read().split("for name in cf.SETS:")[0])     # dirs()
tune = [(probs(r, rotations=1)[0], jd.DECLARED[n]) for n, sd in (("ag_news", 0), ("ag_news", 2), ("wikisection", 0)) for r in map(json.loads, jd.out_file(n, sd).open())]
labs = [settled_labels(p, np.arange(1, len(p)+1), L) for p, L in tune]
for it in range(3):                                           # the label-free, sentence-free rise curve (hard-EM)
    tot, cnt = np.zeros(lv.D), np.zeros(lv.D)
    for (p, L), g in zip(tune, labs):
        sw = [t for t in range(1, len(g)) if g[t] != g[t-1]]
        for i, t0 in enumerate(sw):
            end = sw[i+1] if i+1 < len(sw) else len(g)
            for d in range(min(lv.D, end - t0)):
                a, b = p[t0+d, g[t0]], p[t0+d, g[t0-1]]; tot[d] += a / max(a+b, 1e-12); cnt[d] += 1
    rise = np.maximum.accumulate(np.clip(np.where(cnt > 0, tot / np.maximum(cnt, 1), 1.0), 1e-3, 1.0))
    labs = [lv.decode(p, L, rise) for p, L in tune]
for name in cf.SETS:
    A = np.load(f"experiments/runs/activations/fast_{name}_old/acts_layer20.npz")
    R = list(map(json.loads, (cf.OUT / f"{name}.jsonl").open())); K = len(R[0]["q_old"][0]); Ld = cf.DECLARED[name]
    data = [(r, np.exp(np.asarray(r["q_old"])), A[str(r["id"])].astype(np.float32)) for r in R]
    c = {"vd": [], "ld": []}; tok = 0
    for i, (r, p, X) in enumerate(data):
        pos = np.arange(1, len(p)+1)
        q = dirs(np.concatenate([d[2] for j, d in enumerate(data) if j != i]), np.concatenate([d[1].argmax(1) for j, d in enumerate(data) if j != i]), K, X)
        c["vd"].append(stream_counts(refine_switches(settled_labels(p, pos, Ld), q), p, r["gold"], pos))
        c["ld"].append(stream_counts(refine_switches(lv.decode(p, Ld, rise), q), p, r["gold"], pos)); tok += len(p)
    f = lambda x: f"{pool(x, tok)['accuracy']:.3f} · {sum(y['match'][16] for y in x)}/{sum(y['true_b'] for y in x)}"
    print(f"{name:6s} Viterbi + directions {f(c['vd'])} | lag-aware + directions {f(c['ld'])}", flush=True)
