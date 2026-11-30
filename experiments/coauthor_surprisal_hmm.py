"""Exploratory: a two-state HMM on per-token log-probability (Gaussian per state, EM without labels) for CoAuthor tuning."""
import json, numpy as np
from head_of_state.settle import settled_labels
R = [json.loads(l) for l in open("experiments/runs/coauthor_surprisal/tuning.jsonl")]
X = [np.asarray(r["logp"]) for r in R]; G = [np.asarray(r["gold"]) for r in R]
L = np.array([29.7, 13.3])                                  # person, model: mean runs from sessions 80-279
def emis(x, mu, sd): return np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / sd
# EM on the pooled log-probabilities, two Gaussians, no labels; the higher-mean (more predictable) one is "model"
allx = np.concatenate(X); mu = np.percentile(allx, [30, 80]); sd = np.array([allx.std()] * 2); w = np.array([0.7, 0.3])
for _ in range(100):
    r = w * emis(allx, mu, sd); r /= r.sum(1, keepdims=True)
    w = r.mean(0); mu = (r * allx[:, None]).sum(0) / r.sum(0); sd = np.sqrt((r * (allx[:, None] - mu) ** 2).sum(0) / r.sum(0)) + 1e-3
order = np.argsort(mu)                                       # [person (lower log-prob), model]
mu, sd = mu[order], sd[order]
print(f"fitted (no labels): person mean {mu[0]:.2f} sd {sd[0]:.2f}; model mean {mu[1]:.2f} sd {sd[1]:.2f}")
for a in (1.0, 0.5, 0.25, 0.1):
    ok = tot = found = true = false = 0
    for x, g in zip(X, G):
        e = emis(x, mu, sd) ** a; e /= e.sum(1, keepdims=True)
        lab = settled_labels(e, np.arange(1, len(x) + 1), L)
        ok += (lab == g).sum(); tot += len(g)
        ts = [t for t in range(1, len(g)) if g[t] != g[t-1]]; ps = [t for t in range(1, len(lab)) if lab[t] != lab[t-1]]
        true += len(ts); m = sum(1 for t in ts if any(abs(t - u) <= 16 for u in ps)); found += m
        false += sum(1 for u in ps if not any(abs(t - u) <= 16 for t in ts))
    print(f"sharpness {a}: accuracy {ok / tot:.3f} · {found}/{true} · {1000 * false / tot:.1f} false per 1,000 (always 'person' 0.72)")
print("sharpness chosen without labels: decoded switch rate closest to 1 / 21.6 (mean run over all runs, sessions 80-279)")
best = None
for a in (1.0, 0.85, 0.7, 0.6, 0.5, 0.4, 0.35, 0.25):
    labs = []
    for x in X:
        e = emis(x, mu, sd) ** a; e /= e.sum(1, keepdims=True); labs.append(settled_labels(e, np.arange(1, len(x) + 1), L))
    rate = sum(np.count_nonzero(np.diff(l)) for l in labs) / sum(len(l) for l in labs)
    acc = sum((l == g).sum() for l, g in zip(labs, G)) / sum(len(g) for g in G)
    print(f"  a {a}: switch rate {rate:.4f} (target {1 / 21.6:.4f}), accuracy {acc:.3f}")
