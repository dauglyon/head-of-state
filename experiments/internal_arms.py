"""Decodes from the main reader's internal numbers, set up on read text and frozen before a confirmation.

    uv run python -I experiments/internal_arms.py lengths            # per-state declared lengths, separate documents
    uv run python -I experiments/internal_arms.py freeze             # means and sharpness from the read pools
    uv run python -I experiments/internal_arms.py preview            # the arms on the read pools (exploratory)

Sets: CoAuthor (person / model; pool: the 18 tuning sessions) and ACI-Bench doctor-patient encounters with the turns
joined by one space (pool: test1 31-38). For each pool: the question's per-token readings (H2OReader, frozen
settings) and the residual stream after layer 20 (experiments/aci_every_token.py).

Arms, all Viterbi with the declared lengths (settled_labels), no placing, no sentences, one reader:
  Q    the question's readings;
  Qa   the question's readings with their log-probabilities scaled by a_Q;
  I    internal: difference-of-means directions (class means of the layer-20 states at tokens where the question's
       top answer is that class, centred on the mean of the class means, scores divided by their spread), softmax
       with sharpness a_I;
  B    both: the question's readings times the internal probabilities at sharpness a_B, renormalised.
Each a is chosen by a rule that uses no labels: the grid value whose decoded switch rate on the pool is closest to the
rate the declared lengths imply (1 / the mean run length over all runs, measured on separate documents). Within the pool the choice is out of sample: each
pool document is decoded with means fitted on the other pool documents; the means are then refitted on the whole pool
and frozen with the chosen a (runs/internal_arms/<set>.npz and .json).
"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RUNS  # noqa: E402

OUT = RUNS / "internal_arms"
LAYER = 20
GRID = (4.0, 3.0, 2.0, 1.5, 1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1, 0.07, 0.05)
POOLS = {"coauthor": ("aci_every_token/coauthor_tuning.jsonl", "activations/coauthor_tuning"),
         "aci": ("aci_every_token/no_line_breaks.jsonl", "activations/aci_no_line_breaks")}


def states(name):
    import aci_bench
    import coauthor
    return coauthor.STATES if name == "coauthor" else aci_bench.STATES


def lengths(name):
    """Mean run length of each state, in tokens, on labelled documents that are not scored, and the mean over all runs.
    Means, not medians: a sticky chain staying with probability 1 - 1/L has mean run length L, and the switch rate is
    1 / the mean run length; with skewed run lengths a median asks for too many switches."""
    import aci_bench
    import coauthor
    import joined_documents as jd
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    docs = coauthor.streams("declared") if name == "coauthor" else aci_bench.load(split="train", n=40, joiner=" ")
    runs = {k: [] for k in range(len(states(name)))}
    for s in docs:
        _, g = tokens_and_gold(tok, s["text"], s["spans"])
        a = 0
        for t in range(1, len(g) + 1):
            if t == len(g) or g[t] != g[a]:
                runs[g[a]].append(t - a); a = t
    allr = [x for k in runs for x in runs[k]]
    return [float(statistics.mean(runs[k])) for k in sorted(runs)], float(statistics.mean(allr))


def load_pool(name):
    rec_file, acts_dir = POOLS[name]
    A = np.load(RUNS / acts_dir / f"acts_layer{LAYER}.npz")
    out = []
    for r in map(json.loads, (RUNS / rec_file).open()):
        q = np.exp(np.asarray([row[0] for row in r["shift_logp"]], dtype=np.float64))
        out.append({"id": str(r["id"]), "gold": np.asarray(r["gold"]), "q": q / q.sum(1, keepdims=True),
                    "x": A[str(r["id"])].astype(np.float32)})
    return out


def fit_means(docs, K):
    X = np.concatenate([d["x"] for d in docs]); y = np.concatenate([d["q"].argmax(1) for d in docs])
    present = [k for k in range(K) if (y == k).sum() >= 8]
    means = np.stack([X[y == k].mean(0) if k in present else np.zeros(X.shape[1], np.float32) for k in range(K)])
    c = means[present].mean(0)
    D = means - c
    scale = float(((X - c) @ D[present].T).std() + 1e-6)
    return {"c": c, "D": D, "scale": scale, "present": np.asarray(present)}


def internal_scores(m, X):
    z = np.full((len(X), len(m["D"])), -1e9)
    z[:, m["present"]] = ((X - m["c"]) @ m["D"][m["present"]].T) / m["scale"]
    return z


def softmax(z):
    z = z - z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)


def arm(kind, a, q, z):
    if kind == "Q":
        return q
    if kind == "Qa":
        return softmax(a * np.log(np.maximum(q, 1e-12)))
    if kind == "I":
        return softmax(a * z)
    return softmax(np.log(np.maximum(q, 1e-12)) + a * z)          # B: question times internal at sharpness a


def decode(p, L):
    from head_of_state.settle import settled_labels
    return settled_labels(p, np.arange(1, len(p) + 1), np.asarray(L))


def choose(docs, K, L, kind, target):
    """The grid a whose out-of-sample decoded switch rate on the pool is closest to the declared rate."""
    zs = [internal_scores(fit_means([e for e in docs if e is not d], K), d["x"]) for d in docs]
    rate = {}
    for a in GRID:
        labs = [decode(arm(kind, a, d["q"], z), L) for d, z in zip(docs, zs)]
        rate[a] = sum(np.count_nonzero(np.diff(l)) for l in labs) / sum(len(l) for l in labs)
    best = min(GRID, key=lambda a: abs(rate[a] - target))
    return best, target, rate, zs


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in POOLS:
        docs = load_pool(name); K = len(states(name)); L, mean_run = lengths(name); target = 1.0 / mean_run
        picks = {}
        for kind in ("Qa", "I", "B"):
            a, _, rate, _ = choose(docs, K, L, kind, target)
            picks[kind] = {"a": a, "rates": {str(g): rate[g] for g in GRID}}
        m = fit_means(docs, K)
        f = OUT / f"{name}.npz"
        np.savez(f, c=m["c"], D=m["D"], scale=m["scale"], present=m["present"])
        meta = {"set": name, "layer": LAYER, "pool": [d["id"] for d in docs], "lengths": L, "mean_run": mean_run,
                "target_rate": target, "grid": GRID, "arms": picks,
                "means_sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
        (OUT / f"{name}.json").write_text(json.dumps(meta, indent=1))
        print(f"{name}: lengths {L}, target rate {meta['target_rate']:.4f}, a: "
              + ", ".join(f"{k} {v['a']}" for k, v in picks.items()) + f", means sha256 {meta['means_sha256'][:16]}")


def preview():
    """Exploratory: every arm on the read pool, out of sample, at the frozen a and at the single declared length."""
    from head_of_state.metrics import pool, stream_counts
    for name in POOLS:
        meta = json.loads((OUT / f"{name}.json").read_text()); docs = load_pool(name); K = len(states(name))
        L = meta["lengths"]; L1 = [meta["mean_run"]] * K
        zs = [internal_scores(fit_means([e for e in docs if e is not d], K), d["x"]) for d in docs]
        tokens = sum(len(d["gold"]) for d in docs)
        for label, Ls in (("per-state lengths", L), ("one length", L1)):
            cells = []
            for kind in ("Q", "Qa", "I", "B"):
                a = meta["arms"][kind]["a"] if kind != "Q" else 1.0
                c = [stream_counts(decode(arm(kind, a, d["q"], z), Ls), d["q"], d["gold"], np.arange(1, len(d["gold"]) + 1))
                     for d, z in zip(docs, zs)]
                cells.append(f"{kind}{'' if kind == 'Q' else f'(a={a})'} {pool(c, tokens)['accuracy']:.3f} · "
                             f"{sum(x['match'][16] for x in c)}/{sum(x['true_b'] for x in c)} · "
                             f"{1000 * sum(x['pred_b'] - x['match'][16] for x in c) / tokens:.1f}")
            print(f"{name} ({len(docs)} documents, {label}): " + " | ".join(cells))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "lengths":
        for n in POOLS:
            L, m = lengths(n)
            print(n, "mean run per state", [round(x, 1) for x in L], "mean over all runs", round(m, 1))
    else:
        {"freeze": freeze, "preview": preview}[cmd]()
