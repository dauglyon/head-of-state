"""Move each settled switch back to where a reading of the current sentence first favoured the new state.

The question readout trails a switch, because the text before it is still in the cache. A second readout asks about
the current sentence alone (head_of_state.h2o.TargetedH2OReader) and turns sooner. For a switch from state A to B at
token s, the label B is extended back over the tokens before s while that readout prefers B to A there and they are
still labelled A, at most `back` tokens. Switches only move earlier; none is added, and a short run between two
switches can be absorbed. Confirmed on four samples of unread documents (docs/TEST_SUITE.md, docs/LOG.md 2026-11-27
and 2026-11-28); the same function as experiments/confirm_sentence.py's `place`.
"""
from __future__ import annotations

import numpy as np

BACK = 128


def refine_switches(labels, sentence_probs, back: int = BACK) -> np.ndarray:
    """labels: [T] settled states; sentence_probs: [T, K] current-sentence readings. Returns the moved labels."""
    lab = np.asarray(labels); q = np.asarray(sentence_probs)
    new = lab.copy()
    for s in range(1, len(lab)):
        if lab[s] != lab[s - 1]:
            old, nxt = lab[s - 1], lab[s]; t = s
            while t - 1 >= max(0, s - back) and q[t - 1, nxt] > q[t - 1, old] and new[t - 1] == old:
                t -= 1
            new[t:s] = nxt
    return new
