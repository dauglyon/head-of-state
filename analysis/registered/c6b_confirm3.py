"""News confirmation, analysis fixed before the data exist. Replaces c6_confirm.py (sha 155be602...), which had the
instruction form as primary; changed on 2026-11-26 before any file in experiments/runs/joined/news_confirm/ existed,
after the owner judged the catalogue form the improvement.

PRIMARY: token accuracy of next-token CATALOGUE form (best path, weight 1, declared length 270) minus the question
readout (settled labels, declared length 270), paired over the 12 streams. Test: two-sided exact sign-flip on the
per-stream difference in correct tokens. Interval: 95% by resampling streams.
SECONDARY (reported with intervals, not used for the claim): instruction form minus question readout; catalogue minus
instruction; for each pair also false switches per 1,000 tokens, switches placed within 16 tokens (McNemar), and the
accuracy comparison by gold segment. Compared on tokens 2..T of each stream. Read-only; CPU.
usage: c6b_confirm3.py <question.jsonl> <catalogue.jsonl> <instruction.jsonl> [declared length]"""
import json, sys
from math import comb
import numpy as np
from pathlib import Path as _P; _R = _P(__file__).resolve(); sys.path.insert(0, str(_R.parent))
from slib import sticky, viterbi, segment_table, stats, boot, ci, signflip_p
from head_of_state.decoders import probs
from head_of_state.settle import settled_labels

QF, CF, IF = sys.argv[1], sys.argv[2], sys.argv[3]; L = float(sys.argv[4]) if len(sys.argv) > 4 else 270.0
rd = lambda f: {json.loads(l)["id"]: json.loads(l) for l in open(f)}
q, c, ins = rd(QF), rd(CF), rd(IF)
ids = [i for i in q if i in c and i in ins]
print(f"streams in all three files: {len(ids)} (question {len(q)}, catalogue {len(c)}, instruction {len(ins)})")
tabs = {"question": [], "catalogue": [], "instruction": []}; rows = []
for si, i in enumerate(ids):
    gold = np.asarray(q[i]["gold"]); assert gold.tolist() == list(c[i]["gold"]) == list(ins[i]["gold"]), f"gold differs for {i}"
    p, pos = probs(q[i], 1); lpc = np.asarray(c[i]["state_logp"], float); lpi = np.asarray(ins[i]["state_logp"], float)
    T, K = lpc.shape; assert lpi.shape == (T, K); g = gold[1:1 + T]; A = sticky(K, 1 - 1 / L)
    lab = {"question": np.asarray(settled_labels(p, pos, L))[1:1 + T], "catalogue": viterbi(lpc, A), "instruction": viterbi(lpi, A)}
    for k in tabs: tabs[k].append(segment_table(g, lab[k], si))
    rows.append((i, T, {k: float((lab[k] == g).mean()) for k in lab}, {k: int((lab[k] == g).sum()) for k in lab}))
tabs = {k: np.concatenate(v) for k, v in tabs.items()}
for i, T, acc, _ in rows:
    print(f"  {i}: {T} tokens: question {acc['question']:.3f}, catalogue {acc['catalogue']:.3f}, instruction {acc['instruction']:.3f}")


def mcnemar_p(b01, b10):
    b01, b10 = int(b01), int(b10); n = b01 + b10
    return min(1.0, 2 * sum(comb(n, k) for k in range(0, min(b01, b10) + 1)) / 2 ** n) if n else 1.0


def compare(a, b, label):
    ta, tb = tabs[a], tabs[b]; sa, sb = stats(ta), stats(tb)
    print(f"\n{label}: {a} -> {b}")
    for unit in ("stream", "segment"):
        acc, placed, false = boot([ta, tb], B=10000, unit=unit); d = acc[:, 1] - acc[:, 0]; fd = false[:, 1] - false[:, 0]
        dd = np.array([r[3][b] - r[3][a] for r in rows]) if unit == "stream" else tb[:, 2] - ta[:, 2]
        n_units = len(rows) if unit == "stream" else len(ta)
        print(f"  by {unit} ({n_units}): token accuracy {sa['acc']:.3f} -> {sb['acc']:.3f}, difference {sb['acc'] - sa['acc']:+.3f} [{ci(d)[0]:+.3f}, {ci(d)[1]:+.3f}]; "
              f"sign-flip p {signflip_p(dd):.4f}; {unit}s better/worse {(dd > 0).sum()}/{(dd < 0).sum()}; "
              f"false switches per 1,000: {sa['false_per_1k']:.1f} -> {sb['false_per_1k']:.1f} [{ci(fd)[0]:+.1f}, {ci(fd)[1]:+.1f}]")
    sw = ta[:, 3] == 1; g01 = ((ta[sw, 4] == 0) & (tb[sw, 4] == 1)).sum(); g10 = ((ta[sw, 4] == 1) & (tb[sw, 4] == 0)).sum()
    print(f"  switches placed within 16 tokens: {int(sa['placed'])} -> {int(sb['placed'])} of {int(sa['true'])} (gained {g01}, lost {g10}; McNemar p = {mcnemar_p(g01, g10):.3f})")


compare("question", "catalogue", "PRIMARY")
compare("question", "instruction", "secondary")
compare("instruction", "catalogue", "secondary")
