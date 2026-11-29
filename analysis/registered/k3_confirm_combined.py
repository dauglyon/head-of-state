"""Combined-readout confirmation: analysis fixed before the data exist (2026-11-27; experiments/runs/confirm_combined/
held only empty files when this was written). Declared in docs/TEST_SUITE.md, commit 43287e0.

Documents: 12 seed-3 news streams; PubMed test abstracts 61-100. Decodes, with combine_readouts.py's own functions and
Viterbi at the declared length (news 270, PubMed 30): (1) question log readings, (2) the same counted fractionally,
(3) (2) plus the per-state cache log-likelihoods.

PRIMARY family, four two-sided tests, Holm-corrected at 5% across the four:
  per set: (a) false switches, 2 against 1;  (b) token accuracy, 3 against 2.
  Test: sign-flip on per-document paired differences (predicted switches matching no true switch within 16 tokens;
  correct tokens). Exact when at most 16 documents differ, otherwise 20,000 random sign patterns with seed 0.
  Interval: 95% by resampling documents (10,000 resamples, seed 0).
PRE-STATED READING for (a) accuracy, which is not tested: "the fractional count costs no accuracy" is supported on a
  set when the lower end of the by-document 95% interval of (2 minus 1) is above -0.02. Its gain has been positive and
  not established on every earlier sample, so it is reported as an interval, not spent as a test.
SECONDARY (reported, not used for the claim): the same by gold segment; switches placed within 16 tokens (McNemar);
false switches for (b); (b) repeated with the cache columns rotated between states.
Read-only; CPU. usage: k3_confirm_combined.py [directory [dry]]"""
import json, sys
from math import comb
from pathlib import Path
import numpy as np
from pathlib import Path as _P; _R = _P(__file__).resolve(); sys.path.insert(0, str(_R.parent)); sys.path.insert(0, str(_R.parents[2] / "experiments"))
import combine_readouts as cr
from slib import segment_table, stats, boot, ci, signflip_p
from head_of_state.settle import settled_labels

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("experiments/runs/confirm_combined")
EXPECT = {"news": 12, "pubmed": 40}          # a set is analysed only when both files hold exactly this many records
DRY = len(sys.argv) > 2 and sys.argv[2] == "dry"   # dry run on other documents: lifts the count check, prints a banner
if DRY: print("DRY RUN: not the confirmation documents")
DECL = {"news": 270.0, "pubmed": 30.0}
def mcnemar_p(b01, b10):
    b01, b10 = int(b01), int(b10); n = b01 + b10
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, min(b01, b10) + 1)) / 2 ** n) if n else 1.0
def decode(lp, g, L):
    p = np.exp(lp - lp.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return np.asarray(settled_labels(p, np.arange(1, len(g) + 1), L))
primary = []
for s in ("news", "pubmed"):
    fj, fc = D / f"{s}_jev.jsonl", D / f"{s}_cache.jsonl"
    if not (fj.exists() and fc.exists() and fj.stat().st_size and fc.stat().st_size):
        print(f"\n=== {s}: files not complete, skipped"); continue
    nj, nc = sum(1 for _ in fj.open()), sum(1 for _ in fc.open())
    if not DRY and (nj != EXPECT[s] or nc != EXPECT[s]):
        print(f"\n=== {s}: {nj} and {nc} records, expected {EXPECT[s]} each; not analysed"); continue
    jev = {r["id"]: r for r in map(json.loads, fj.open())}; cache = {r["id"]: r for r in map(json.loads, fc.open())}
    ids = [i for i in jev if i in cache]; L = DECL[s]; K = cr.K[s]
    labs = {1: [], 2: [], 3: []}; rot = {r: 0 for r in range(1, K)}; G = []; ntok = 0
    for i in ids:
        g = np.asarray(cache[i]["gold"]); assert list(jev[i]["gold"]) == g.tolist(), f"gold differs for {i}"
        q = cr.rows("jev", jev[i], K); c = cr.rows("cache", cache[i], K); f = cr.fractional(q, L)
        labs[1].append(decode(q, g, L)); labs[2].append(decode(f, g, L)); labs[3].append(decode(f + c, g, L)); G.append(g); ntok += len(g)
        for r in rot: rot[r] += int((decode(f + np.roll(c, r, axis=1), g, L) == g).sum())
    tabs = {k: np.concatenate([segment_table(g, lab, di) for di, (g, lab) in enumerate(zip(G, v))]) for k, v in labs.items()}
    docs = np.unique(tabs[1][:, 0])
    per = {k: (np.array([t[t[:, 0] == d, 2].sum() for d in docs]), np.array([t[t[:, 0] == d, 5].sum() for d in docs])) for k, t in tabs.items()}
    print(f"\n=== {s}: {len(ids)} documents (jev {len(jev)}, cache {len(cache)}), {len(tabs[1])} segments, {ntok} tokens")
    for k, name in ((1, "question readout"), (2, "fractional"), (3, "fractional + caches")):
        st = stats(tabs[k]); print(f"  {name:20s} accuracy {st['acc']:.3f}; switches placed {int(st['placed'])}/{int(st['true'])}; false switches per 1,000 {st['false_per_1k']:.1f}")
    for label, a, b in (("(a) fractional against question readout", 1, 2), ("(b) fractional + caches against fractional", 2, 3)):
        ta, tb = tabs[a], tabs[b]; sa, sb = stats(ta), stats(tb)
        accd, _, fald = boot([ta, tb], B=10000, unit="stream"); accs, _, _ = boot([ta, tb], B=10000, unit="segment")
        d_ok = per[b][0] - per[a][0]; d_fs = per[b][1] - per[a][1]; p_acc = signflip_p(d_ok); p_fs = signflip_p(d_fs)
        da = accd[:, 1] - accd[:, 0]; df = fald[:, 1] - fald[:, 0]; ds = accs[:, 1] - accs[:, 0]
        sw = ta[:, 3] == 1; g01 = ((ta[sw, 4] == 0) & (tb[sw, 4] == 1)).sum(); g10 = ((ta[sw, 4] == 1) & (tb[sw, 4] == 0)).sum()
        print(f"  {label}")
        print(f"     accuracy {sa['acc']:.3f} -> {sb['acc']:.3f}, difference {sb['acc'] - sa['acc']:+.3f}; by document [{ci(da)[0]:+.3f}, {ci(da)[1]:+.3f}], sign-flip p {p_acc:.4f}, documents better/worse {(d_ok > 0).sum()}/{(d_ok < 0).sum()}")
        print(f"     by segment [{ci(ds)[0]:+.3f}, {ci(ds)[1]:+.3f}], sign-flip p {signflip_p(tb[:, 2] - ta[:, 2]):.4f}")
        print(f"     false switches per 1,000: {sa['false_per_1k']:.1f} -> {sb['false_per_1k']:.1f}, difference by document [{ci(df)[0]:+.1f}, {ci(df)[1]:+.1f}], sign-flip p {p_fs:.4f}, documents fewer/more {(d_fs < 0).sum()}/{(d_fs > 0).sum()}")
        print(f"     switches placed within 16: {int(sa['placed'])} -> {int(sb['placed'])} of {int(sa['true'])} (gained {g01}, lost {g10}; McNemar p {mcnemar_p(g01, g10):.3f})")
        if a == 1:
            primary.append((f"{s} (a) false switches /1k", p_fs, sb['false_per_1k'] - sa['false_per_1k']))
            print(f"     pre-stated reading, no accuracy cost (lower end above -0.020): {'supported' if ci(da)[0] > -0.02 else 'not supported'} (lower end {ci(da)[0]:+.3f})")
        else:
            primary.append((f"{s} (b) accuracy", p_acc, sb['acc'] - sa['acc']))
    print("  (b) with the cache columns rotated between states, accuracy: real " + f"{stats(tabs[3])['acc']:.3f}; rotations " + ", ".join(f"{v / ntok:.3f}" for v in rot.values()))
print("\n=== primary family, Holm at 5% across", len(primary), "tests")
order = sorted(range(len(primary)), key=lambda i: primary[i][1]); alive = True
for rank, i in enumerate(order):
    name, p, eff = primary[i]; thr = 0.05 / (len(primary) - rank); ok = alive and p <= thr; alive = ok
    print(f"  {name:32s} effect {eff:+.3f}  p {p:.4f}  threshold {thr:.4f}  {'established' if ok else 'not established'}")
