"""Shared helpers for the statistical checks on saved Head of State readings (read-only on the repo).

Decoders are copied from the scratch scripts whose numbers are being checked (/tmp/hos/lib.py, m1.py, m3.py)
so that the labels are the ones those reports describe.
"""
import json
from pathlib import Path

import numpy as np

from head_of_state.decoders import probs
from head_of_state.settle import settled_labels, smoothed_estimated

R = Path("experiments/runs")
CACHE = Path(__file__).resolve().parent / ".cache"
SETS = {
    "ag0": ("joined/ag_news.jsonl", 270.0), "wk0": ("joined/wikisection.jsonl", 441.0), "im0": ("joined/imdb.jsonl", 274.0),
    "ag2": ("joined/ag_news_seed2.jsonl", 270.0), "wk2": ("joined/wikisection_seed2.jsonl", 441.0),
    "im2": ("joined/imdb_seed2.jsonl", 274.0), "S3": ("heldout/S3.jsonl", 30.0), "S2": ("heldout/S2.jsonl", 190.5),
}
LIST_OF = {"ag0": "ag_news", "wk0": "wikisection", "im0": "imdb", "ag2": "ag_news", "wk2": "wikisection", "im2": "imdb"}


def load(name):
    f, L = SETS[name]
    out = []
    for line in open(R / f):
        r = json.loads(line)
        p, pos = probs(r, 1)
        assert list(pos) == list(range(1, len(p) + 1)), "expects a reading at every token"
        out.append({"id": r["id"], "p": p, "pos": pos, "gold": np.asarray(r["gold"]), "n": r["n_tokens"]})
    return out, L


# ---- decoders under test (copied) -------------------------------------------------------------------
def sticky(K, stay):
    A = np.full((K, K), (1 - stay) / (K - 1)); np.fill_diagonal(A, stay); return A


def fb(logb, A):
    T, K = logb.shape; b = np.exp(logb - logb.max(1, keepdims=True))
    al = np.empty((T, K)); sc = np.empty(T); a = b[0] / K; sc[0] = a.sum(); al[0] = a / sc[0]
    for t in range(1, T):
        a = b[t] * (al[t - 1] @ A); sc[t] = a.sum(); al[t] = a / sc[t]
    be = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        be[t] = (A @ (b[t + 1] * be[t + 1])) / sc[t + 1]
    g = al * be; g /= g.sum(1, keepdims=True)
    stay = (al[:-1] * np.diag(A)[None] * b[1:] * be[1:] / sc[1:, None]).sum()
    return g, stay


def viterbi(logb, A):
    T, K = logb.shape; lA = np.log(np.maximum(A, 1e-300)); d = logb[0] - np.log(K); bp = np.zeros((T, K), int)
    for t in range(1, T):
        s = d[:, None] + lA; bp[t] = s.argmax(0); d = s.max(0) + logb[t]
    path = [int(d.argmax())]
    for t in range(T - 1, 0, -1):
        path.append(int(bp[t][path[-1]]))
    return np.array(path[::-1])


def acf1(e):
    e = e - e.mean(0); return float((e[1:] * e[:-1]).sum() / max((e * e).sum(), 1e-12))


def clr(p):
    lp = np.log(np.maximum(p, 1e-6)); return lp - lp.mean(1, keepdims=True)


def fit(p, L, stay="fixed", dec="post", iters=30, rho0=None, info=None, full=False):
    T, K = p.shape; y = clr(p); rho = rho0 if rho0 else 1 - 1 / L
    g = p / p.sum(1, keepdims=True)
    for _ in range(iters):
        on = float((g * y).sum() / T); off = float(((1 - g) * y).sum() / (T * (K - 1)))
        base = ((y - off) ** 2).sum(1, keepdims=True); d2 = base - (y - off) ** 2 + (y - on) ** 2
        var = float((g * d2).sum() / (T * K))
        e = y - (off + (on - off) * g); phi = min(max(acf1(e), 0.0), 0.995); tau = (1 + phi) / (1 - phi)
        eta = (on - off) / (var * tau)
        g, st = fb(eta * y, sticky(K, rho))
        if stay == "em":
            rho = min(max(st / (T - 1), 0.5), 1 - 1e-6)
    if info is not None:
        info.append(dict(on=on, off=off, var=var, phi=phi, eta=eta, rho=rho, tau=tau))
    lab = g.argmax(1) if dec == "post" else viterbi(eta * y, sticky(K, rho))
    return (lab, g) if full else lab


METHODS = {
    "baseline": lambda p, pos, L: np.asarray(settled_labels(p, pos, L)),
    "eta8": lambda p, pos, L: viterbi(np.log(np.maximum(p, 1e-12)) / 8, sticky(p.shape[1], 1 - 1 / L)),
    "A": lambda p, pos, L: fit(p, L, "fixed", "post"),
    "C": lambda p, pos, L: fit(p, L, "em", "post", rho0=0.999),
    "smoothed_est": lambda p, pos, L: smoothed_estimated(p)[0].argmax(1),
    "raw": lambda p, pos, L: p.argmax(1),
}


def labels(name, method):
    """Per-stream label arrays, cached on disk."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}__{method}.json"
    if f.exists():
        return [np.asarray(x) for x in json.load(open(f))]
    recs, L = load(name)
    out = [np.asarray(METHODS[method](r["p"], r["pos"], L)) for r in recs]
    json.dump([[int(v) for v in x] for x in out], open(f, "w"))
    return out


# ---- per-segment tallies ----------------------------------------------------------------------------
def boundaries(lab):
    lab = np.asarray(lab); return [int(i) for i in np.flatnonzero(lab[1:] != lab[:-1]) + 1]


def match_pairs(pred, true, k=16):
    """One-to-one matches within +-k, nearest first (the rule of head_of_state.metrics.boundary_matches)."""
    pairs = sorted((abs(a - b), i, j) for i, a in enumerate(pred) for j, b in enumerate(true) if abs(a - b) <= k)
    up, ut = set(), set()
    for _, i, j in pairs:
        if i not in up and j not in ut:
            up.add(i); ut.add(j)
    return up, ut


def segment_table(gold, lab, stream, k=16):
    """One row per gold segment: stream, tokens, correct, has an opening switch, that switch placed within k,
    predicted switches inside the segment that match no true switch."""
    gold = np.asarray(gold); lab = np.asarray(lab)
    tb, pb = boundaries(gold), boundaries(lab)
    up, ut = match_pairs(pb, tb, k)
    false_pos = np.array([b for i, b in enumerate(pb) if i not in up], dtype=int)
    starts, ends = [0] + tb, tb + [len(gold)]
    rows = []
    for j, (a, b) in enumerate(zip(starts, ends)):
        rows.append((stream, b - a, int((lab[a:b] == gold[a:b]).sum()), int(j > 0), int(j > 0 and (j - 1) in ut),
                     int(((false_pos >= a) & (false_pos < b)).sum())))
    return np.array(rows, dtype=float)   # columns: stream, n, ok, has_sw, placed, false


def table_for(name, method_or_labels, k=16):
    recs, _ = load(name)
    labs = labels(name, method_or_labels) if isinstance(method_or_labels, str) else method_or_labels
    return np.concatenate([segment_table(r["gold"], lab, i, k) for i, (r, lab) in enumerate(zip(recs, labs))])


def stats(t):
    n = t[:, 1].sum()
    return {"acc": t[:, 2].sum() / n, "placed": t[:, 4].sum(), "true": t[:, 3].sum(),
            "false_per_1k": 1000 * t[:, 5].sum() / n}


def boot(tabs, B=10000, seed=0, unit="segment"):
    """Paired cluster bootstrap. tabs: list of tables with identical rows (same segments, different methods).
    unit 'segment' resamples gold segments; 'stream' resamples whole streams.
    Returns arrays [B, len(tabs)] for acc, placed rate, false/1k."""
    rng = np.random.default_rng(seed)
    t0 = tabs[0]
    if unit == "stream":
        groups = [np.flatnonzero(t0[:, 0] == s) for s in np.unique(t0[:, 0])]
    else:
        groups = [np.array([i]) for i in range(len(t0))]
    G = len(groups)
    acc = np.empty((B, len(tabs))); placed = np.empty((B, len(tabs))); false = np.empty((B, len(tabs)))
    for b in range(B):
        idx = np.concatenate([groups[g] for g in rng.integers(0, G, G)])
        for m, t in enumerate(tabs):
            s = t[idx]
            n = s[:, 1].sum()
            acc[b, m] = s[:, 2].sum() / n
            placed[b, m] = s[:, 4].sum() / max(s[:, 3].sum(), 1)
            false[b, m] = 1000 * s[:, 5].sum() / n
    return acc, placed, false


def ci(x, lo=2.5, hi=97.5):
    return float(np.percentile(x, lo)), float(np.percentile(x, hi))


def signflip_p(d, B=20000, seed=0):
    """Two-sided paired sign-flip test on per-cluster differences d (sum statistic)."""
    d = np.asarray(d, dtype=float); d = d[d != 0]
    if len(d) == 0:
        return 1.0
    obs = abs(d.sum())
    if len(d) <= 16:
        signs = np.array(np.meshgrid(*[[-1, 1]] * len(d))).reshape(len(d), -1).T
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], size=(B, len(d)))
    return float((np.abs(signs @ d) >= obs - 1e-9).mean())
