"""Exploratory: internal directions alone as the decoder's evidence, by emission sharpness, and the sharpness chosen
without labels from the declared switch rate (read confirm_fast sets, layer 20, old layout)."""
import json, sys; sys.path.insert(0, "experiments")
import numpy as np, confirm_fast as cf
from head_of_state.metrics import pool, stream_counts
from head_of_state.settle import settled_labels
def scores(X, y, K, Xq):
    present = [k for k in range(K) if (y == k).sum() >= 8]
    m = {k: X[y == k].mean(0) for k in present}; c = np.mean([m[k] for k in present], 0)
    D = np.stack([m[k] - c for k in present]); sc = ((X - c) @ D.T).std() + 1e-6
    out = np.full((len(Xq), K), -1e9); out[:, present] = ((Xq - c) @ D.T) / sc; return out
def soft(z, a):
    z = a * z; z = z - z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)
print("internal directions alone, emission sharpness scaled by a; accuracy · placed · false per 1,000 | raw top state right")
for name in cf.SETS:
    A = np.load(f"experiments/runs/activations/fast_{name}_old/acts_layer20.npz")
    R = list(map(json.loads, (cf.OUT / f"{name}.jsonl").open())); K = len(R[0]["q_old"][0]); L = cf.DECLARED[name]
    data = [(r, np.exp(np.asarray(r["q_old"])), A[str(r["id"])].astype(np.float32)) for r in R]
    Z = []
    for i, (r, p, X) in enumerate(data):
        Z.append(scores(np.concatenate([d[2] for j, d in enumerate(data) if j != i]), np.concatenate([d[1].argmax(1) for j, d in enumerate(data) if j != i]), K, X))
    raw = np.mean(np.concatenate([z.argmax(1) == np.asarray(r["gold"]) for z, (r, _, _) in zip(Z, data)]))
    cells = []
    for a in (1.0, 0.5, 0.25, 0.1):
        c = []; tok = 0
        for z, (r, p, X) in zip(Z, data):
            q = soft(z, a); pos = np.arange(1, len(q) + 1); c.append(stream_counts(settled_labels(q, pos, L), q, r["gold"], pos)); tok += len(q)
        cells.append(f"a={a}: {pool(c, tok)['accuracy']:.3f} · {sum(x['match'][16] for x in c)}/{sum(x['true_b'] for x in c)} · {1000*sum(x['pred_b']-x['match'][16] for x in c)/tok:.1f}")
    print(f"{name:6s} " + " | ".join(cells) + f" | raw {raw:.3f}", flush=True)

print("\nsharpness chosen without labels: the a whose decoded switch rate on the OTHER documents is closest to 1/declared length")
GRID = (1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1, 0.07, 0.05)
for name in cf.SETS:
    A = np.load(f"experiments/runs/activations/fast_{name}_old/acts_layer20.npz")
    R = list(map(json.loads, (cf.OUT / f"{name}.jsonl").open())); K = len(R[0]["q_old"][0]); L = cf.DECLARED[name]
    data = [(r, np.exp(np.asarray(r["q_old"])), A[str(r["id"])].astype(np.float32)) for r in R]
    Z = [scores(np.concatenate([d[2] for j, d in enumerate(data) if j != i]), np.concatenate([d[1].argmax(1) for j, d in enumerate(data) if j != i]), K, X) for i, (r, p, X) in enumerate(data)]
    labs = {a: [settled_labels(soft(z, a), np.arange(1, len(z) + 1), L) for z in Z] for a in GRID}
    rate = {a: [np.count_nonzero(np.diff(l)) / len(l) for l in labs[a]] for a in GRID}
    c = []; tok = 0; picks = []
    for i, (r, p, X) in enumerate(data):
        others = [j for j in range(len(data)) if j != i]
        a = min(GRID, key=lambda a: abs(np.mean([rate[a][j] for j in others]) - 1 / L)); picks.append(a)
        q = soft(Z[i], a); pos = np.arange(1, len(q) + 1); c.append(stream_counts(labs[a][i], q, r["gold"], pos)); tok += len(q)
    print(f"{name:6s} chosen a {sorted(set(picks))}: {pool(c, tok)['accuracy']:.3f} · {sum(x['match'][16] for x in c)}/{sum(x['true_b'] for x in c)} · {1000*sum(x['pred_b']-x['match'][16] for x in c)/tok:.1f}", flush=True)
