"""The decode confirmed on four unread sets (docs/LOG.md, 2026-11-29): a main question reader over the whole text, fresh
readers started at the last three sentence starts, and a decoder over (segment start, state).

The main reader's readings trail a switch, because the text before it stays in its cache; a reader started at a
sentence start has nothing before it and turns sooner, but loses earlier text that belongs to the same document. So a
new segment may begin only at a sentence start, and while the reader started there is alive its emission is the
normalised geometric mean of its reading and the main reader's (the product rule, Kirchhoff & Bilmes 1999, eq. 1);
after it is replaced, the main reader's. Viterbi over (segment start, state) gives the settled labels, the max-product
forward pass the live ones; each settled switch is then moved earlier by the current-sentence reading
(head_of_state.refine). The same algorithm as experiments/restart_segmental.decode with confirm_mix.combined's
"product" rule, on arrays instead of records.
"""
from __future__ import annotations

import numpy as np

FRESH = 3          # fresh readers alive at once


def sentence_starts(tok, ids) -> np.ndarray:
    """True at token 0 and at every token after ". ! ?" (optionally a closing quote) or a line break."""
    allow = np.zeros(len(ids), bool)
    if len(ids):
        allow[0] = True
    for t in range(1, len(ids)):
        prev = tok.decode([ids[t - 1]]).rstrip(" ")
        allow[t] = prev.endswith((".", "!", "?", '."', '?"', ".'", "\n")) or "\n" in tok.decode([ids[t]])
    return allow


def product(fresh_logp: np.ndarray, main_p: np.ndarray) -> np.ndarray:
    """Normalised geometric mean of a fresh reading (log-probabilities) and the main reading (probabilities)."""
    x = 0.5 * fresh_logp + 0.5 * np.log(np.maximum(main_p, 1e-12))
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


def decode(main_p: np.ndarray, fresh: dict, seg_len: float):
    """main_p: [T, K] main readings; fresh: {start: [n, K] log-probabilities of the reader started there}.
    Returns (live labels, settled labels), [T] each."""
    T, K = main_p.shape
    main = np.log(np.maximum(main_p, 1e-12))
    fresh = {int(s): product(np.asarray(v, float), main_p[int(s):int(s) + len(v)]) for s, v in fresh.items()}
    starts = [0] + sorted(s for s in fresh if s > 0)
    is_start = np.zeros(T, bool); is_start[[s for s in fresh if s > 0]] = True
    stay, move = np.log(1 - 1 / seg_len), np.log(1 / seg_len / (K - 1))

    def emit(s, t):
        if s in fresh and t - s < len(fresh[s]):
            return fresh[s][t - s]
        return main[t]
    idx = {s: i for i, s in enumerate(starts)}
    NEG = -1e18
    delta = np.full((len(starts), K), NEG); delta[0] = main[0] - np.log(K)
    back, live = [], [int(delta[0].argmax())]
    for t in range(1, T):
        new = delta + stay
        rec = None
        if is_start[t]:
            i = idx[t]
            flat = delta.reshape(-1)
            order = np.argsort(-flat)
            best = []
            for k in range(K):                       # best previous (segment, state) whose state is not k
                for o in order:
                    sp, kp = divmod(int(o), K)
                    if kp != k:
                        best.append((flat[o] + move, sp, kp)); break
            new[i] = [b[0] for b in best]
            rec = (i, [(b[1], b[2]) for b in best])
        for s in starts:
            if s <= t:
                new[idx[s]] = new[idx[s]] + emit(s, t)
        delta = new
        back.append(rec)
        live.append(int(delta.reshape(-1).argmax() % K))
    i, k = divmod(int(delta.reshape(-1).argmax()), K)
    lab = np.zeros(T, int)
    t = T - 1
    while t >= 0:
        s = starts[i]
        lab[s:t + 1] = k
        if s == 0:
            break
        i, k = back[s - 1][1][k]
        t = s - 1
    return np.asarray(live), lab
