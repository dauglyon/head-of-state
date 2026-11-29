"""Exploratory: lag_viterbi.py with three rise speeds (tuning switches split into thirds); worse than one curve."""
# Three rise speeds: tuning switches split into thirds by their mean new-state share over tokens 4-31; one curve each.
# The decoder's rising states carry the speed as well: (k, j, speed, d). A switch picks its speed with probability 1/3.
import json, sys; sys.path.insert(0, "experiments")
import numpy as np, confirm_mix as cm, joined_documents as jd
from head_of_state.decoders import probs
from head_of_state.metrics import pool, stream_counts
D = 64
def curves(records, n=3):
    rows = []
    for r in records:
        p, _ = probs(r, rotations=1); g = np.asarray(r["gold"]); sw = [t for t in range(1, len(g)) if g[t] != g[t-1]]
        for i, t0 in enumerate(sw):
            end = sw[i+1] if i+1 < len(sw) else len(g)
            if end - t0 < 32: continue
            row = np.full(D, np.nan)
            for d in range(min(D, end - t0)):
                a, b = p[t0+d, g[t0]], p[t0+d, g[t0-1]]; row[d] = a / max(a+b, 1e-12)
            rows.append(row)
    rows = np.asarray(rows); key = np.nanmean(rows[:, 4:32], 1); order = np.argsort(key)
    out = []
    for part in np.array_split(order, n):
        c = np.nanmean(rows[part], 0); c = np.where(np.isnan(c), 1.0, c)
        out.append(np.maximum.accumulate(np.clip(c, 1e-3, 1.0)))
    return np.asarray(out)                                    # [n, D]
def decode(p, L, C):
    T, K = p.shape; n = len(C); lp = np.log(np.maximum(p, 1e-12))
    stay, move = np.log(1 - 1/L), np.log(1/L/(K-1)) - np.log(n)
    NEG = -1e18; off = ~np.eye(K, dtype=bool)
    S = lp[0] - np.log(K); R = np.full((K, K, n, D), NEG)
    bS = np.zeros((T, K), np.int64); bR0 = np.zeros((T, K), np.int64)
    for t in range(1, T):
        Rk = R.reshape(K, -1); ri = Rk.argmax(1); rb = Rk[np.arange(K), ri]
        fromS = S >= rb; best = np.where(fromS, S, rb)
        new0 = np.repeat(best[None, :], K, 0) + move
        end = R[:, :, :, D-1].reshape(K, -1); ei = end.argmax(1); eb = end[np.arange(K), ei]
        sS = S + stay; useE = eb + stay > sS
        nS = np.where(useE, eb + stay, sS) + lp[t]; bS[t] = np.where(useE, ei, -1)
        nR = np.full_like(R, NEG); nR[..., 1:] = R[..., :-1] + stay
        nR[:, :, :, 0] = new0[:, :, None]
        bR0[t] = np.where(fromS, -1, ri)
        bl = C[None, None] * p[t][:, None, None, None] + (1 - C[None, None]) * p[t][None, :, None, None]
        nR = nR + np.log(np.maximum(bl, 1e-12)); nR[~off] = NEG
        S, R = nS, nR
    lab = np.zeros(T, int)
    Rk = R.reshape(K, -1); ri = Rk.argmax(1); rb = Rk[np.arange(K), ri]
    if S.max() >= rb.max(): k = int(S.argmax()); kind = "S"
    else: k = int(rb.argmax()); j, s, d = np.unravel_index(int(ri[k]), (K, n, D)); kind = "R"
    for t in range(T-1, -1, -1):
        lab[t] = k
        if t == 0: break
        if kind == "S":
            b = bS[t, k]
            if b >= 0: j, s = np.unravel_index(int(b), (K, n)); d = D - 1; kind = "R"
        elif d > 0: d -= 1
        else:
            src = int(j); b = bR0[t, src]; k = src
            if b < 0: kind = "S"
            else: j, s, d = np.unravel_index(int(b), (K, n, D)); kind = "R"
    return lab
tune = [r for name, seed in (("ag_news", 0), ("ag_news", 2), ("wikisection", 0)) for r in map(json.loads, jd.out_file(name, seed).open())]
C = curves(tune)
print("speeds, share at d=8/32/63:", "; ".join(f"{c[8]:.2f}/{c[32]:.2f}/{c[63]:.2f}" for c in C))
for name in cm.SETS:
    F = list(map(json.loads, (cm.OUT / f"{name}_fresh.jsonl").open())); c = []; tok = 0
    for r in F:
        p, pos = probs(r, rotations=1); c.append(stream_counts(decode(p, cm.DECLARED[name], C), p, r["gold"], pos)); tok += r["n_tokens"]
    print(f"  {name}: {pool(c, tok)['accuracy']:.3f} · {sum(x['match'][16] for x in c)}/{sum(x['true_b'] for x in c)} · {1000*sum(x['pred_b']-x['match'][16] for x in c)/tok:.1f}", flush=True)
