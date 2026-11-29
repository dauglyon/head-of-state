"""Fresh readers at sentence starts, confirmation: analysis fixed before the data exist (2026-11-28;
experiments/runs/confirm_fresh/ held only empty files when this was written). Declared in docs/TEST_SUITE.md,
commit 2f7b23d. Labels from experiments/confirm_fresh.py decodes(frec, srec, L, K): (1) main reader, (2) fresh
readers, (3) fresh readers then sentence-placed, (4) main reader then sentence-placed. Documents: 12 seed-5 news
streams; PubMed test abstracts 141-180.

PRIMARY family, four two-sided tests, Holm-corrected at 5% across the four:
  per set: token accuracy, (a) 3 against 1 and (b) 2 against 1.
  Test: sign-flip on per-document differences in correct tokens; exact when at most 16 documents differ, otherwise
  20,000 random sign patterns with seed 0. Interval: 95% by resampling documents (10,000 resamples, seed 0).

GUARDS, read with every accuracy result on that set. CHANGED from k4, before any record existed: each guard now has a
tolerance m = max(1, round(0.05 x true switches in the set)), in switch counts (news 38 switches: m = 2; PubMed 134: m = 7).
  G1 holds when the variant places at least (decode 1's count - m) true switches within 16 tokens.
  G2 holds when the variant has at most (decode 1's count + m) predicted switches that match no true switch within 16.
  A variant is an improvement on a set only if its accuracy test is established in the family AND G1 and G2 hold there;
  established with a guard failing is a trade, naming the guard. The zero-tolerance guards of k4 are printed beside them.
  Reason: in k4 a net loss of 2 of 128 placed switches (McNemar p 0.69) turned an established accuracy gain into "trade".
  How the tolerance would have read earlier cases: fractional count, -12 of 36 and -13 of 132: fail. Sentence starts on
  news, -3 of 43 (m = 2): fail. Sentence-placed on PubMed, -2 of 128 (m = 6): hold.

PRE-STATED READING, not a test: decode 4 (main reader, sentence-placed) is already confirmed against decode 1 (+0.021 news,
  +0.014 PubMed). Decode 3 differs from decode 4 only in using fresh readers, so "fresh readers add to the confirmed
  decode" is supported on a set only when the by-document 95% interval of (3 minus 4) lies above zero. Comparison (a),
  3 against 1, cannot show this by itself. On the seed-0 tuning news streams decode 4 was 0.895 and decode 3 0.919, so
  about half of decode 3's tuning gain over decode 1 is the placing that is already confirmed.

PUBMED NOTE. Segments there are about 30 tokens with a sentence start at nearly every boundary, so decode 2 is close to
  sentence classification by readers that see the last 1-3 sentences. This does not change the primary tests: token
  accuracy against decode 1 on the same tokens is still the comparison. It changes the reading: a PubMed result for (b)
  speaks to short-context sentence classification, not to tracking a long stream, and the two sets are not pooled.
  For that reason the share of gold runs whose majority label is right is reported for every decode as a secondary.

SECONDARY, reported only: 4 against 1; the same by gold segment; per-document sign-flip p for placed and false switches;
  McNemar on switches placed; predicted switches per decode; gold runs with the right majority label.
Read-only; CPU. usage: k5_confirm_fresh.py [dry]"""
import json, sys
from math import comb
from pathlib import Path
import numpy as np
from pathlib import Path as _P; _R = _P(__file__).resolve(); sys.path.insert(0, str(_R.parent)); sys.path.insert(0, str(_R.parents[2] / "experiments"))
import confirm_fresh as cf
import joined_documents as jd
import pubmed_rct
from slib import segment_table, stats, boot, ci, signflip_p, boundaries

DRY = len(sys.argv) > 1 and sys.argv[1] == "dry"
EXPECT = {"news": 12, "pubmed": 40}          # a set is analysed only when both files hold exactly this many records
KS = {"news": len(jd.LISTS["ag_news"]), "pubmed": len(pubmed_rct.STATES)}
NAMES = {1: "main reader", 2: "fresh readers", 3: "fresh + sentence-placed", 4: "main + sentence-placed"}
def mcnemar_p(b01, b10):
    b01, b10 = int(b01), int(b10); n = b01 + b10
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, min(b01, b10) + 1)) / 2 ** n) if n else 1.0
if DRY:
    print("DRY RUN: seed-0 tuning news streams, not the confirmation documents")
    SOURCES = {"news": (Path("experiments/runs/restart_segmental/ag_news_seed0.jsonl"), Path("experiments/runs/joined/ag_news_target_sentence.jsonl"))}
else:
    SOURCES = {s: (cf.OUT / f"{s}_fresh.jsonl", cf.OUT / f"{s}_sentence.jsonl") for s in ("news", "pubmed")}
primary = []
for s, (ff, fs) in SOURCES.items():
    if not (ff.exists() and fs.exists() and ff.stat().st_size and fs.stat().st_size):
        print(f"\n=== {s}: files not complete, skipped"); continue
    nf, ns = sum(1 for _ in ff.open()), sum(1 for _ in fs.open())
    if not DRY and (nf != EXPECT[s] or ns != EXPECT[s]):
        print(f"\n=== {s}: {nf} and {ns} records, expected {EXPECT[s]} each; not analysed"); continue
    F = {r["id"]: r for r in map(json.loads, ff.open())}; S = {r["id"]: r for r in map(json.loads, fs.open())}
    ids = [i for i in F if i in S]; L = cf.DECLARED[s]; K = KS[s]
    tabs = {k: [] for k in NAMES}; npred = {k: 0 for k in NAMES}; runs_ok = {k: [0, 0] for k in NAMES}; ntok = 0
    for di, i in enumerate(ids):
        labs, p, pos = cf.decodes(F[i], S[i], L, K); g = np.asarray(F[i]["gold"]); ntok += len(g)
        tb = boundaries(g); runs = list(zip([0] + tb, tb + [len(g)]))
        for k in NAMES:
            lab = np.asarray(labs[k]); assert len(lab) == len(g), f"label length differs for {i}, decode {k}"
            tabs[k].append(segment_table(g, lab, di)); npred[k] += len(boundaries(lab))
            for a, b in runs:
                runs_ok[k][0] += int(np.bincount(lab[a:b], minlength=K).argmax() == g[a]); runs_ok[k][1] += 1
    tabs = {k: np.concatenate(v) for k, v in tabs.items()}; dd = np.unique(tabs[1][:, 0])
    per = {k: {c: np.array([t[t[:, 0] == d, c].sum() for d in dd]) for c in (2, 4, 5)} for k, t in tabs.items()}
    n_true = int(tabs[1][:, 3].sum()); m = max(1, int(round(0.05 * n_true)))
    print(f"\n=== {s}: {len(ids)} documents (fresh {len(F)}, sentence {len(S)}), {len(tabs[1])} segments, {ntok} tokens, {n_true} true switches; guard tolerance m = {m}")
    for k in NAMES:
        st = stats(tabs[k]); print(f"  ({k}) {NAMES[k]:24s} accuracy {st['acc']:.3f}; switches placed {int(st['placed'])}/{int(st['true'])}; false switches {int(tabs[k][:, 5].sum())} ({st['false_per_1k']:.1f} per 1,000); predicted switches {npred[k]}; gold runs with the right majority label {runs_ok[k][0]}/{runs_ok[k][1]}")
    def compare(label, a, b, kind):
        ta, tb = tabs[a], tabs[b]; sa, sb = stats(ta), stats(tb)
        accd, _, fald = boot([ta, tb], B=10000, unit="stream"); accs, _, _ = boot([ta, tb], B=10000, unit="segment")
        da = accd[:, 1] - accd[:, 0]; df = fald[:, 1] - fald[:, 0]; ds = accs[:, 1] - accs[:, 0]
        d_ok = per[b][2] - per[a][2]; d_pl = per[b][4] - per[a][4]; d_fs = per[b][5] - per[a][5]; p_acc = signflip_p(d_ok)
        sw = ta[:, 3] == 1; g01 = ((ta[sw, 4] == 0) & (tb[sw, 4] == 1)).sum(); g10 = ((ta[sw, 4] == 1) & (tb[sw, 4] == 0)).sum()
        pa, pb = int(sa["placed"]), int(sb["placed"]); fa, fb = int(ta[:, 5].sum()), int(tb[:, 5].sum())
        g1, g2 = pb >= pa - m, fb <= fa + m; g1s, g2s = pb >= pa, fb <= fa
        print(f"  {label}")
        print(f"     accuracy {sa['acc']:.3f} -> {sb['acc']:.3f}, difference {sb['acc'] - sa['acc']:+.3f}; by document [{ci(da)[0]:+.3f}, {ci(da)[1]:+.3f}], sign-flip p {p_acc:.4f}, documents better/worse {(d_ok > 0).sum()}/{(d_ok < 0).sum()}; by segment [{ci(ds)[0]:+.3f}, {ci(ds)[1]:+.3f}], p {signflip_p(tb[:, 2] - ta[:, 2]):.4f}")
        print(f"     switches placed within 16: {pa} -> {pb} of {n_true} (gained {g01}, lost {g10}; McNemar p {mcnemar_p(g01, g10):.3f}; per-document sign-flip p {signflip_p(d_pl):.4f}); G1 with tolerance {m}: {'holds' if g1 else 'FAILS'}; zero-tolerance: {'holds' if g1s else 'fails'}")
        print(f"     false switches: {fa} -> {fb} ({sa['false_per_1k']:.1f} -> {sb['false_per_1k']:.1f} per 1,000, difference by document [{ci(df)[0]:+.1f}, {ci(df)[1]:+.1f}], per-document sign-flip p {signflip_p(d_fs):.4f}); G2 with tolerance {m}: {'holds' if g2 else 'FAILS'}; zero-tolerance: {'holds' if g2s else 'fails'}")
        if kind == "primary": primary.append((f"{s} {label[:3]} accuracy", p_acc, sb['acc'] - sa['acc'], g1, g2))
        if kind == "reading": print(f"     pre-stated reading, fresh readers add to the confirmed decode (interval of 3 minus 4 above zero): {'supported' if ci(da)[0] > 0 else 'not supported'}")
    compare("(a) fresh + sentence-placed (3) against main reader (1)", 1, 3, "primary")
    compare("(b) fresh readers (2) against main reader (1)", 1, 2, "primary")
    compare("reading: fresh + sentence-placed (3) against main + sentence-placed (4)", 4, 3, "reading")
    compare("secondary: main + sentence-placed (4) against main reader (1)", 1, 4, "secondary")
print("\n=== primary family, Holm at 5% across", len(primary), "tests (declared family: 4)")
order = sorted(range(len(primary)), key=lambda i: primary[i][1]); alive = True
for rank, i in enumerate(order):
    name, p, eff, g1, g2 = primary[i]; thr = 0.05 / (len(primary) - rank); ok = alive and p <= thr; alive = ok
    verdict = "not established" if not ok else ("worse" if eff < 0 else ("improvement" if (g1 and g2) else "trade: " + ", ".join(n for n, h in (("G1 placed switches", g1), ("G2 false switches", g2)) if not h)))
    print(f"  {name:22s} effect {eff:+.3f}  p {p:.4f}  threshold {thr:.4f}  {verdict}")
