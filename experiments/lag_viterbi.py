"""Viterbi told how the question readout trails a switch: one reader, switches anywhere.

    uv run python -I experiments/lag_viterbi.py          # exploratory, CPU, on saved readings

Viterbi places a switch at the true point only if each token's evidence depends on the state at that token. The
question reading at token t judges "the last few sentences" with the earlier text still in the cache, so just after a
switch from A to B it still favours A: a plain Viterbi reads that as A continuing and places the switch late. Here the
decoder's state carries the tokens since the last switch, d, and the previous state, j: (k, j, d) for d < D after a
switch from j to k, and (k) once d reaches D. Its emission is log(r(d) p_t[k] + (1 - r(d)) p_t[j]), the reading
expected d tokens after a switch, with r(d) the share the new state holds of the two, measured on tuning streams (the
main reader's mean p[new] / (p[new] + p[old]) d tokens after each true switch, made non-decreasing, r(D) = 1). The
transitions are the sticky chain of the declared length L; a new switch may begin at any token, including during
another's rise. Settled labels are the Viterbi path. Tuning: the seed-0 news and disease-section streams and the seed-2
news streams; scored on the read documents of the combined-reader confirmation (main reader only).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import confirm_mix as cm  # noqa: E402
import joined_documents as jd  # noqa: E402

D = 64


def fit_rise(records):
    """r(d), d = 0..D-1: the main reader's mean share of the new state against the old, d tokens after a true switch."""
    from head_of_state.decoders import probs
    tot, n = np.zeros(D), np.zeros(D)
    for r in records:
        p, _ = probs(r, rotations=1); g = np.asarray(r["gold"])
        sw = [t for t in range(1, len(g)) if g[t] != g[t - 1]]
        for i, t0 in enumerate(sw):
            end = sw[i + 1] if i + 1 < len(sw) else len(g)
            old, new = g[t0 - 1], g[t0]
            for d in range(min(D, end - t0)):
                a, b = p[t0 + d, new], p[t0 + d, old]
                tot[d] += a / max(a + b, 1e-12); n[d] += 1
    r = np.where(n > 0, tot / np.maximum(n, 1), 1.0)
    return np.maximum.accumulate(np.clip(r, 1e-3, 1.0))


def decode(p, L, rise):
    """Settled labels [T] from readings p [T, K] by Viterbi over (k) and (k, j, d)."""
    T, K = p.shape
    lp = np.log(np.maximum(p, 1e-12))
    stay, move = np.log(1 - 1 / L), np.log(1 / L / (K - 1))
    NEG = -1e18
    S = lp[0] - np.log(K)                                   # settled states
    R = np.full((K, K, D), NEG)                             # rising states: [new k, old j, d]
    offdiag = ~np.eye(K, dtype=bool)
    back_S = np.zeros((T, K), np.int32)                     # -1: from S[k]; else j of R[k, j, D-1]
    back_R0 = np.zeros((T, K, 2), np.int32)                 # for R[k', k, 0]: (k, j or -1 for S[k], d) packed below
    back_R0d = np.zeros((T, K), np.int32)
    for t in range(1, T):
        # best way of being in state k at t-1 (settled or rising), for a new switch out of k
        Rk = R.reshape(K, -1)
        ri = Rk.argmax(1); rbest = Rk[np.arange(K), ri]
        from_S = S >= rbest
        best_k = np.where(from_S, S, rbest)
        newR0 = np.repeat(best_k[None, :], K, 0) + move     # [new k, old k]: switch from the old state into the new
        newR0[~offdiag] = NEG
        # settled: stay, or a rise completes
        end = R[:, :, D - 1]
        ej = end.argmax(1); ebest = end[np.arange(K), ej]
        stayS = S + stay; useE = ebest + stay > stayS
        newS = np.where(useE, ebest + stay, stayS)
        back_S[t] = np.where(useE, ej, -1)
        newR = np.full_like(R, NEG)
        newR[:, :, 1:] = R[:, :, :-1] + stay
        newR[:, :, 0] = newR0
        jj, dd = np.divmod(ri, D)
        back_R0[t, :, 0] = np.where(from_S, -1, jj); back_R0d[t] = np.where(from_S, -1, dd)
        # emissions
        newS = newS + lp[t]
        blend = rise[None, None, :] * p[t][:, None, None] + (1 - rise[None, None, :]) * p[t][None, :, None]
        newR = newR + np.log(np.maximum(blend, 1e-12))
        newR[~offdiag] = NEG
        S, R = newS, newR
    # backtrack: walk (kind, k, j, d)
    lab = np.zeros(T, int)
    Rk = R.reshape(K, -1); ri = Rk.argmax(1); rbest = Rk[np.arange(K), ri]
    if S.max() >= rbest.max():
        k = int(S.argmax()); kind = "S"; j = d = -1
    else:
        k = int(rbest.argmax()); j, d = divmod(int(ri[k]), D); kind = "R"
    for t in range(T - 1, -1, -1):
        lab[t] = k
        if t == 0:
            break
        if kind == "S":
            b = back_S[t, k]
            if b >= 0:
                kind, j, d = "R", int(b), D - 1
        else:
            if d > 0:
                d -= 1
            else:                                           # this rise began at t: where was the path at t-1?
                src = j
                bj, bd = back_R0[t, src, 0], back_R0d[t, src]
                k = src
                if bj < 0:
                    kind = "S"
                else:
                    kind, j, d = "R", int(bj), int(bd)
    return lab


def main():
    from head_of_state.decoders import probs
    from head_of_state.metrics import pool, stream_counts
    from head_of_state.refine import refine_switches
    from head_of_state.settle import settled_labels
    tune = [r for name, seed in (("ag_news", 0), ("ag_news", 2), ("wikisection", 0))
            for r in map(json.loads, jd.out_file(name, seed).open())]
    rise = fit_rise(tune)
    print("r(d) at d = 0, 4, 8, 16, 32, 63:", " ".join(f"{rise[d]:.2f}" for d in (0, 4, 8, 16, 32, 63)))
    print("EXPLORATORY (read documents; one reader unless noted). Token accuracy · placed within 16 · false per 1,000.\n")
    print("| Set | Viterbi | Viterbi, switches moved earlier (2 readers) | lag-aware Viterbi (1 reader) | lag-aware, moved "
          "earlier (2 readers) | confirmed decode (5 readers) |\n|---|---|---|---|---|---|")
    K = {"news": 4, "pubmed": 5, "articles": 10, "donor": 5}
    for name in cm.SETS:
        F = {r["id"]: r for r in map(json.loads, (cm.OUT / f"{name}_fresh.jsonl").open())}
        S = {r["id"]: r for r in map(json.loads, (cm.OUT / f"{name}_sentence.jsonl").open())}
        L = cm.DECLARED[name]
        c = {k: [] for k in ("v", "vp", "lag", "lagp", "conf")}; tokens = 0
        for i, r in F.items():
            p, pos = probs(r, rotations=1); q, _ = probs(S[i], rotations=1)
            v = settled_labels(p, pos, L); lg = decode(p, L, rise)
            labs = cm.decodes(r, S[i], L, K[name])[0]
            for k, l in (("v", v), ("vp", refine_switches(v, q)), ("lag", lg), ("lagp", refine_switches(lg, q)),
                         ("conf", labs[6])):
                c[k].append(stream_counts(l, p, r["gold"], pos))
            tokens += r["n_tokens"]
        f = lambda x: (f"{pool(x, tokens)['accuracy']:.3f} · {sum(y['match'][16] for y in x)}/{sum(y['true_b'] for y in x)}"
                       f" · {1000 * sum(y['pred_b'] - y['match'][16] for y in x) / tokens:.1f}")
        print(f"| {name} | " + " | ".join(f(c[k]) for k in ("v", "vp", "lag", "lagp", "conf")) + " |", flush=True)


if __name__ == "__main__":
    main()
