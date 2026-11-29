"""Sentence-placed and sentence-start confirmation: analysis fixed before the data exist (2026-11-27;
experiments/runs/confirm_sentence/ held only empty files when this was written). Declared in docs/TEST_SUITE.md,
commit 8f8f0c9. Labels come from experiments/confirm_sentence.py decodes(): (1) question readout, (2) sentence-placed,
(3) sentence starts, (4) both. Documents: 12 seed-4 news streams; PubMed test abstracts 101-140.

PRIMARY family, four two-sided tests, Holm-corrected at 5% across the four:
  per set: token accuracy, (a) 2 against 1 and (b) 3 against 1.
  Test: sign-flip on per-document differences in correct tokens; exact when at most 16 documents differ, otherwise
  20,000 random sign patterns with seed 0. Interval: 95% by resampling documents (10,000 resamples, seed 0).
PRE-STATED GUARDS, read with every accuracy result (point estimates on that set, not tests):
  G1 the variant places at least as many true switches within 16 tokens as (1);
  G2 the variant has no more false switches per 1,000 tokens than (1).
  A variant is called an improvement on a set only if its accuracy test is established in the family AND G1 and G2
  both hold there. Accuracy established with a guard failing is reported as a trade, naming the guard.
  (Reason: in the previous confirmation a false-switch test was passed by a decode that switched less.)
SECONDARY, reported only: 4 against 1; the same by gold segment; per-document sign-flip p for placed and false
  switches; McNemar on switches placed; the number of predicted switches under each decode.
PLANNING NOTE, written before the data: from the previous confirmation's by-document intervals the standard error of a
  paired accuracy difference is about 1.6 points on 12 news streams and 0.9 on 40 abstracts. The tuning effect of (2)
  on news was +1.2 to +3.0 points, so the news half has limited power for it; "not established" there is not evidence
  of no effect. Neither variant was tuned on PubMed.
Read-only; CPU. usage: k4_confirm_sentence.py [dry]"""
import json, os, sys
from math import comb
from pathlib import Path
import numpy as np
from pathlib import Path as _P; _R = _P(__file__).resolve(); sys.path.insert(0, str(_R.parent)); sys.path.insert(0, str(_R.parents[2] / "experiments"))
os.environ.setdefault("H2O_LIGHTNING_PATH", os.path.expanduser("~/work/h2o-lightning/h2o-lightning-4b"))
import confirm_sentence as cs
import joined_documents as jd
from slib import segment_table, stats, boot, ci, signflip_p, boundaries

DRY = len(sys.argv) > 1 and sys.argv[1] == "dry"
EXPECT = {"news": 12, "pubmed": 40}          # a set is analysed only when both files hold exactly this many records
tok = jd.tokenizer()
def mcnemar_p(b01, b10):
    b01, b10 = int(b01), int(b10); n = b01 + b10
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, min(b01, b10) + 1)) / 2 ** n) if n else 1.0
if DRY:
    print("DRY RUN: seed-0 tuning news streams, not the confirmation documents")
    SOURCES = {"news": (Path("experiments/runs/joined/ag_news.jsonl"), Path("experiments/runs/joined/ag_news_target_sentence.jsonl"),
                        lambda: jd.streams_for("ag_news", tok, 0))}
else:
    SOURCES = {s: (cs.OUT / f"{s}_question.jsonl", cs.OUT / f"{s}_sentence.jsonl", (lambda s=s: cs.documents(s, tok)[1])) for s in ("news", "pubmed")}
NAMES = {1: "question readout", 2: "sentence-placed", 3: "sentence starts", 4: "both"}
primary = []
for s, (fq, fs, get_docs) in SOURCES.items():
    if not (fq.exists() and fs.exists() and fq.stat().st_size and fs.stat().st_size):
        print(f"\n=== {s}: files not complete, skipped"); continue
    nq, ns = sum(1 for _ in fq.open()), sum(1 for _ in fs.open())
    if not DRY and (nq != EXPECT[s] or ns != EXPECT[s]):
        print(f"\n=== {s}: {nq} and {ns} records, expected {EXPECT[s]} each; not analysed"); continue
    Q = {r["id"]: r for r in map(json.loads, fq.open())}; S = {r["id"]: r for r in map(json.loads, fs.open())}
    docs = {d["id"]: d for d in get_docs()}; ids = [i for i in Q if i in S and i in docs]; L = cs.DECLARED[s]
    tabs = {k: [] for k in NAMES}; npred = {k: 0 for k in NAMES}; ntok = 0
    for di, i in enumerate(ids):
        labs, p, pos, gold = cs.decodes(tok, Q[i], S[i], docs[i], L); g = np.asarray(gold); ntok += len(g)
        for k in NAMES:
            lab = np.asarray(labs[k]); tabs[k].append(segment_table(g, lab, di)); npred[k] += len(boundaries(lab))
    tabs = {k: np.concatenate(v) for k, v in tabs.items()}; dd = np.unique(tabs[1][:, 0])
    per = {k: {c: np.array([t[t[:, 0] == d, c].sum() for d in dd]) for c in (2, 4, 5)} for k, t in tabs.items()}
    print(f"\n=== {s}: {len(ids)} documents (question {len(Q)}, sentence {len(S)}), {len(tabs[1])} segments, {ntok} tokens, {int(tabs[1][:, 3].sum())} true switches")
    for k in NAMES:
        st = stats(tabs[k]); print(f"  ({k}) {NAMES[k]:17s} accuracy {st['acc']:.3f}; switches placed {int(st['placed'])}/{int(st['true'])}; false switches per 1,000 {st['false_per_1k']:.1f}; predicted switches {npred[k]}")
    for label, b, is_primary in (("(a) sentence-placed against question readout", 2, True), ("(b) sentence starts against question readout", 3, True), ("secondary: both against question readout", 4, False)):
        ta, tb = tabs[1], tabs[b]; sa, sb = stats(ta), stats(tb)
        accd, _, fald = boot([ta, tb], B=10000, unit="stream"); accs, _, _ = boot([ta, tb], B=10000, unit="segment")
        da = accd[:, 1] - accd[:, 0]; df = fald[:, 1] - fald[:, 0]; ds = accs[:, 1] - accs[:, 0]
        d_ok = per[b][2] - per[1][2]; d_pl = per[b][4] - per[1][4]; d_fs = per[b][5] - per[1][5]; p_acc = signflip_p(d_ok)
        sw = ta[:, 3] == 1; g01 = ((ta[sw, 4] == 0) & (tb[sw, 4] == 1)).sum(); g10 = ((ta[sw, 4] == 1) & (tb[sw, 4] == 0)).sum()
        g1 = sb["placed"] >= sa["placed"]; g2 = sb["false_per_1k"] <= sa["false_per_1k"] + 1e-12
        print(f"  {label}")
        print(f"     accuracy {sa['acc']:.3f} -> {sb['acc']:.3f}, difference {sb['acc'] - sa['acc']:+.3f}; by document [{ci(da)[0]:+.3f}, {ci(da)[1]:+.3f}], sign-flip p {p_acc:.4f}, documents better/worse {(d_ok > 0).sum()}/{(d_ok < 0).sum()}; by segment [{ci(ds)[0]:+.3f}, {ci(ds)[1]:+.3f}], p {signflip_p(tb[:, 2] - ta[:, 2]):.4f}")
        print(f"     switches placed within 16: {int(sa['placed'])} -> {int(sb['placed'])} of {int(sa['true'])} (gained {g01}, lost {g10}; McNemar p {mcnemar_p(g01, g10):.3f}; per-document sign-flip p {signflip_p(d_pl):.4f}); guard G1 {'holds' if g1 else 'FAILS'}")
        print(f"     false switches per 1,000: {sa['false_per_1k']:.1f} -> {sb['false_per_1k']:.1f}, difference by document [{ci(df)[0]:+.1f}, {ci(df)[1]:+.1f}], per-document sign-flip p {signflip_p(d_fs):.4f}; guard G2 {'holds' if g2 else 'FAILS'}")
        if is_primary: primary.append((f"{s} {label[:3]} accuracy", p_acc, sb['acc'] - sa['acc'], g1, g2))
print("\n=== primary family, Holm at 5% across", len(primary), "tests (declared family: 4)")
order = sorted(range(len(primary)), key=lambda i: primary[i][1]); alive = True
for rank, i in enumerate(order):
    name, p, eff, g1, g2 = primary[i]; thr = 0.05 / (len(primary) - rank); ok = alive and p <= thr; alive = ok
    verdict = "not established" if not ok else ("improvement" if (eff > 0 and g1 and g2) else ("worse" if eff < 0 else "trade: " + ", ".join(n for n, h in (("G1 placed switches", g1), ("G2 false switches", g2)) if not h)))
    print(f"  {name:24s} effect {eff:+.3f}  p {p:.4f}  threshold {thr:.4f}  {verdict}")
