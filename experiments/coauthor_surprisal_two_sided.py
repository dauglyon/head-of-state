"""Exploratory, CoAuthor tuning: per-token log-probability with two-sided smoothing, and an evidence weight from the
evidence's own autocorrelation (no labels).

    uv run python -I experiments/coauthor_surprisal_two_sided.py

1. As a marker of the model's tokens (median per-document AUC, the published measure): the log-probability averaged
   over a window centred on each token, and the posterior of the "model" state from forward-backward on the two-state
   HMM of coauthor_surprisal_hmm.py.
2. The weight a on each token's evidence from the composite-likelihood adjustment: the per-token log-likelihood ratio
   between the two fitted Gaussians is autocorrelated, so n tokens carry about n / (1 + 2 sum_k rho_k) independent ones;
   a = 1 / (1 + 2 sum_{k=1..K} rho_k), rho measured on the unlabelled pool (K = 16). Then Viterbi with per-state lengths.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from head_of_state.settle import settled_labels  # noqa: E402
from coauthor_surprisal import auc  # noqa: E402

R = [json.loads(l) for l in open(HERE / "runs" / "coauthor_surprisal" / "tuning.jsonl")]
X = [np.asarray(r["logp"]) for r in R]; G = [np.asarray(r["gold"]) for r in R]
L = np.array([29.7, 13.3])


def emis(x, mu, sd):
    return np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / sd


allx = np.concatenate(X); mu = np.percentile(allx, [30, 80]); sd = np.array([allx.std()] * 2); w = np.array([0.7, 0.3])
for _ in range(100):
    r = w * emis(allx, mu, sd); r /= r.sum(1, keepdims=True)
    w = r.mean(0); mu = (r * allx[:, None]).sum(0) / r.sum(0); sd = np.sqrt((r * (allx[:, None] - mu) ** 2).sum(0) / r.sum(0)) + 1e-3
o = np.argsort(mu); mu, sd = mu[o], sd[o]

# 1. two-sided smoothing as a marker
for wdw in (1, 9, 17, 33, 65):
    a = [auc(np.convolve(x, np.ones(wdw) / wdw, mode="same"), g == 1) for x, g in zip(X, G)]
    print(f"centred window {wdw:2d}: median per-document AUC {np.nanmedian(a):.3f}")


def forward_backward(e, L):
    K = e.shape[1]; stay = 1 - 1 / L
    A = np.array([[stay[0], 1 - stay[0]], [1 - stay[1], stay[1]]])
    T = len(e); f = np.zeros((T, K)); b = np.ones((T, K)); f[0] = e[0] / 2; f[0] /= f[0].sum()
    for t in range(1, T):
        f[t] = (f[t - 1] @ A) * e[t]; f[t] /= f[t].sum()
    for t in range(T - 2, -1, -1):
        b[t] = A @ (e[t + 1] * b[t + 1]); b[t] /= b[t].sum()
    p = f * b; return p / p.sum(1, keepdims=True)


# 2. the weight from the evidence's autocorrelation
llr = [np.log(emis(x, mu, sd)[:, 1]) - np.log(emis(x, mu, sd)[:, 0]) for x in X]
z = np.concatenate([v - v.mean() for v in llr]); var = z.var()
rho = []
for k in range(1, 17):
    num = sum(np.sum((v[:-k] - v.mean()) * (v[k:] - v.mean())) for v in llr if len(v) > k)
    den = sum(len(v) - k for v in llr if len(v) > k)
    rho.append(num / den / var)
a_cl = 1 / (1 + 2 * sum(rho))
print(f"autocorrelation of the per-token evidence, lags 1-4: {', '.join(f'{x:.2f}' for x in rho[:4])}; a = {a_cl:.2f}")
for a in (a_cl,):
    ok = tot = found = true = false = 0; aucs = []
    for x, g in zip(X, G):
        e = emis(x, mu, sd) ** a; e /= e.sum(1, keepdims=True)
        lab = settled_labels(e, np.arange(1, len(x) + 1), L)
        aucs.append(auc(forward_backward(e, L)[:, 1], g == 1))
        ok += (lab == g).sum(); tot += len(g)
        ts = [t for t in range(1, len(g)) if g[t] != g[t - 1]]; ps = [t for t in range(1, len(lab)) if lab[t] != lab[t - 1]]
        true += len(ts); found += sum(1 for t in ts if any(abs(t - u) <= 16 for u in ps))
        false += sum(1 for u in ps if not any(abs(t - u) <= 16 for t in ts))
    print(f"a = {a:.2f} (from the autocorrelation): Viterbi accuracy {ok / tot:.3f} · {found}/{true} · "
          f"{1000 * false / tot:.1f} false per 1,000; forward-backward posterior as a marker: median per-document AUC "
          f"{np.nanmedian(aucs):.3f}")
