"""Exploratory: the direction placer fitted on the stream itself against on other documents (read confirm_fast sets, layer 20)."""
# Direction placer fitted on the stream itself (all of it, for settled labels), against fitted on other documents.
import json, sys; sys.path.insert(0, "experiments")
import numpy as np, confirm_fast as cf
from activation_directions import DiffMeans
from head_of_state.metrics import pool, stream_counts
from head_of_state.refine import refine_switches
from head_of_state.settle import settled_labels
L_ = 20
def dirs(X, y, K, Xq):
    present = [k for k in range(K) if (y == k).sum() >= 8]
    if len(present) < 2: return None
    m = {k: X[y == k].mean(0) for k in present}; c = np.mean([m[k] for k in present], 0)
    D = np.stack([m[k] - c for k in present]); s = (X - c) @ D.T; sc = s.std() + 1e-6
    out = np.full((len(Xq), K), -1e9); out[:, present] = ((Xq - c) @ D.T) / sc
    out = np.exp(out - out.max(1, keepdims=True)); return out / out.sum(1, keepdims=True)
for name in cf.SETS:
    A = np.load(f"experiments/runs/activations/fast_{name}_old/acts_layer{L_}.npz")
    R = [r for r in map(json.loads, (cf.OUT / f"{name}.jsonl").open())]
    K = len(R[0]["q_old"][0]); Ldecl = cf.DECLARED[name]
    data = []
    for r in R:
        p = np.exp(np.asarray(r["q_old"])); X = A[str(r["id"])].astype(np.float32)
        data.append((r, p, X, p.argmax(1), settled_labels(p, np.arange(1, len(p) + 1), Ldecl)))
    c = {k: [] for k in ("v", "own_raw", "own_settled", "other_raw")}; tok = 0
    for i, (r, p, X, yraw, lab) in enumerate(data):
        pos = np.arange(1, len(p) + 1)
        c["v"].append(stream_counts(lab, p, r["gold"], pos))
        for k, q in (("own_raw", dirs(X, yraw, K, X)), ("own_settled", dirs(X, lab, K, X)),
                     ("other_raw", dirs(np.concatenate([d[2] for j, d in enumerate(data) if j != i]),
                                        np.concatenate([d[3] for j, d in enumerate(data) if j != i]), K, X))):
            c[k].append(stream_counts(lab if q is None else refine_switches(lab, q), p, r["gold"], pos))
        tok += len(p)
    f = lambda x: f"{pool(x, tok)['accuracy']:.3f} · {sum(y['match'][16] for y in x)}/{sum(y['true_b'] for y in x)}"
    print(f"{name:6s} Viterbi {f(c['v'])} | placed by directions fitted on the stream's own top states {f(c['own_raw'])}, "
          f"on its own settled labels {f(c['own_settled'])} | on the other documents {f(c['other_raw'])}", flush=True)
