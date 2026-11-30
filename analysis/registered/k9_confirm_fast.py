"""The faster two-reader method, confirmation: analysis fixed before any record is read (2026-11-29). Declared in
docs/TEST_SUITE.md, commit d87547f. The run had started when this was written (experiments/runs/confirm_fast/news.jsonl
existed and was growing); no record of it was opened here, only the directory listing.
Labels from experiments/confirm_fast.py decodes(rec, L, rise()): (A) the old default, Viterbi with the declared length on
the old main reader, switches moved earlier by the old current-sentence reading; (B) the same on the faster method's two
readers; (C) the faster method with the lag-aware decoder in place of Viterbi.
Sets: news (12 seed-7 streams), pubmed (40 test abstracts after position 300), cut (12 seed-8 streams of articles cut
at random words, so most switches fall inside sentences).

PRIMARY family, three two-sided tests, Holm-corrected at 5% across the three: token accuracy of (B) against (A), one per set.
  Test: sign-flip on per-document differences in correct tokens; exact when at most 16 documents differ, otherwise
  20,000 random sign patterns with seed 0. Interval: 95% by resampling documents (10,000 resamples, seed 0).
  A set is analysed only when its file holds exactly the declared number of records with distinct ids (12 / 40 / 12).
  With fewer than three sets present, a test is called established only if p <= 0.05/3 (true whatever the others give),
  not established if p > 0.05, and otherwise left open until the family is complete.

GUARDS against the comparison's reference decode, with the tolerance of k5 and k7: m = max(1, round(0.05 x true
  switches)). G1: the variant places at least (reference - m) true switches within 16 tokens. G2: at most (reference
  + m) predicted switches that match no true switch within 16. (B) is an improvement on a set only if its test is
  established with a positive effect and both guards hold; established with a guard failing is a trade; established
  with a negative effect is worse. Zero-tolerance guards are printed beside them.

WHAT THESE SIZES CAN DETECT (the owner chose them to keep the run short; computed by /tmp/hos-stats/s9_sizing.py from
  documents already read, before any record of this run was read; output in /tmp/hos-stats/out/s9_sizing.md).
  Smallest true effect of (B) minus (A) with 80% power:
    pubmed, 40 abstracts: 0.030 at p <= 0.05 and 0.036 at p <= 0.0167; a 95% interval is about +-0.021.
      (From the same pair of decodes on the 40 read abstracts 141-180, where the faster layout's tuning readings gave
      +0.033 over the old default.)
    news and cut, 12 streams each: 0.046 to 0.064 at p <= 0.05 and 0.054 to 0.080 at p <= 0.0167; a 95% interval is
      about +-0.030 to +-0.040. (No such pair exists on enough read streams, so two pairs of decodes on the 24 read
      seed-6 streams stand in; the range is over the two.)
  On the three tuning news streams the faster method was +0.023 above the old default. A gain of that size on news or
  cut is well below what 12 streams can establish, so "not established" there is the likely outcome even if the gain
  is real, and it must not be read as "no difference". These sets can show a gain or a loss of about 5 points or more.

PRE-STATED READINGS, outside the family:
  "The lag-aware decoder adds", (C) minus (B): supported on a set only when the by-document 95% interval lies above zero.
  "The faster method is no worse than the old default by more than 2 points", (B) minus (A): supported on a set only
  when the lower end of the by-document 95% interval is above -0.020. The margin is mine; it is about the smallest gain
  this project has confirmed (1.8 points). At the interval widths above, news and cut can meet it only if (B) comes
  out about 1 to 2 points ahead.

SECONDARY, reported only: (C) against (A); the same by gold segment; per-document tests for placed and false switches;
  McNemar on switches placed; predicted switches; gold runs with the right majority label; tokens and true switches
  against the declared totals; on news and cut, true switches placed within 16 tokens separately for switches at a
  sentence start and inside a sentence (confirm_sentence.sentence_starts on the rebuilt stream, whose gold must equal
  the record's; the declaration gives 6 of 36 cut switches at a sentence start).
NOT MEASURABLE from these records: the speed of either method alone. All four readers were stepped together and
  "seconds" covers the four.
Read-only; CPU. usage: k9_confirm_fast.py [dry]
  (dry: stand-ins from read documents. news: the 24 read seed-6 streams with the old readings in both places, so (B)
  must equal (A). pubmed: the 40 read abstracts 141-180, old readings from confirm_fresh and the faster layout's tuning
  readings from catalogue_question.)"""
import hashlib, json, sys
from math import comb
from pathlib import Path
import numpy as np
from pathlib import Path as _P; _R = _P(__file__).resolve(); sys.path.insert(0, str(_R.parent)); sys.path.insert(0, str(_R.parents[2] / "experiments"))
import confirm_fast as cfast
import confirm_fresh as cfr
import confirm_mix as cm
import confirm_sentence as cs
import joined_documents as jd
import pubmed_rct
from head_of_state.decoders import probs
from head_of_state.harness import tokens_and_gold
from slib import segment_table, stats, boot, ci, signflip_p, boundaries

DRY = len(sys.argv) > 1 and sys.argv[1] == "dry"
EXPECT = {"news": 12, "pubmed": 40, "cut": 12}
DECLARED_TOTALS = {"news": (14931, 44), "pubmed": (17000, 129), "cut": (14288, 36)}
KS = {"news": len(jd.LISTS["ag_news"]), "pubmed": len(pubmed_rct.STATES), "cut": len(jd.LISTS["ag_news"])}
NAMES = {"A": "old default", "B": "faster method", "C": "faster method, lag-aware"}; FAMILY = 3; MARGIN = 0.020
tok = jd.tokenizer(); RISE = cfast.rise()
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16]
print("rise fitted on: " + ", ".join(f"{n}_names.jsonl sha256 {sha(Path('experiments/runs/catalogue_question') / (n + '_names.jsonl'))}" for n in ("ag_news", "wikisection")))


def mcnemar_p(b01, b10):
    b01, b10 = int(b01), int(b10); n = b01 + b10
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, min(b01, b10) + 1)) / 2 ** n) if n else 1.0


def stand_ins(s):
    lg = lambda p: np.log(np.maximum(p, 1e-12)).tolist()
    if s == "news":
        F = {r["id"]: r for r in map(json.loads, (cm.OUT / "news_fresh.jsonl").open())}; S = {r["id"]: r for r in map(json.loads, (cm.OUT / "news_sentence.jsonl").open())}
        return [{"id": i, "gold": F[i]["gold"], "n_tokens": len(F[i]["gold"]), "q_old": lg(probs(F[i], rotations=1)[0]), "s_old": lg(probs(S[i], rotations=1)[0]),
                 "q_new": lg(probs(F[i], rotations=1)[0]), "s_new": lg(probs(S[i], rotations=1)[0])} for i in F]
    F = {r["id"]: r for r in map(json.loads, (cfr.OUT / "pubmed_fresh.jsonl").open())}; S = {r["id"]: r for r in map(json.loads, (cfr.OUT / "pubmed_sentence.jsonl").open())}
    out = []
    for r in map(json.loads, open("experiments/runs/catalogue_question/pubmed_names.jsonl")):
        i = r["q"]["id"]
        if i in F: out.append({"id": i, "gold": F[i]["gold"], "n_tokens": len(F[i]["gold"]), "q_old": lg(probs(F[i], rotations=1)[0]), "s_old": lg(probs(S[i], rotations=1)[0]),
                               "q_new": lg(probs(r["q"], rotations=1)[0]), "s_new": lg(probs(r["s"], rotations=1)[0])})
    return out


if DRY: print("DRY RUN: stand-ins from read documents, not the declared sets")
primary = []
for s in (("news", "pubmed") if DRY else cfast.SETS):
    if DRY:
        recs = stand_ins(s)
    else:
        f = cfast.OUT / f"{s}.jsonl"
        if not f.exists(): print(f"\n=== {s}: file missing, skipped"); continue
        recs = [json.loads(l) for l in f.open()]
        if len(recs) != EXPECT[s] or len({r["id"] for r in recs}) != EXPECT[s]:
            print(f"\n=== {s}: {len(recs)} records, expected {EXPECT[s]} with distinct ids; not analysed"); continue
    L = cfast.DECLARED[s]; K = KS[s]; nd = len(recs)
    starts = None
    if s in ("news", "cut"):
        streams = {d["id"]: d for d in (cm.documents("news", tok)[1] if DRY else cfast.documents(s, tok)[1])}; starts = {}
        for r in recs:
            ids, gold = tokens_and_gold(tok, streams[r["id"]]["text"], streams[r["id"]]["spans"]); assert gold == r["gold"], f"rebuilt stream differs from the record: {r['id']}"
            starts[r["id"]] = cs.sentence_starts(tok, ids)
    tabs = {k: [] for k in NAMES}; npred = {k: 0 for k in NAMES}; runs_ok = {k: [0, 0] for k in NAMES}; ntok = 0
    kind = {k: {"start": [0, 0], "inside": [0, 0]} for k in NAMES}
    for di, r in enumerate(recs):
        labs, _, _ = cfast.decodes(r, L, RISE); g = np.asarray(r["gold"]); T = len(g); ntok += T
        tb = boundaries(g); runs = list(zip([0] + tb, tb + [T]))
        for k in NAMES:
            lab = np.asarray(labs[k]); assert len(lab) == T, f"label length differs for {r['id']}, decode {k}"
            t = segment_table(g, lab, di); tabs[k].append(t); npred[k] += len(boundaries(lab))
            for a, b in runs:
                runs_ok[k][0] += int(np.bincount(lab[a:b], minlength=K).argmax() == g[a]); runs_ok[k][1] += 1
            if starts is not None:
                seg = t[t[:, 3] == 1]                      # segments that begin with a true switch, in order
                for sw, row in zip(tb, seg):
                    kk = "start" if starts[r["id"]][sw] else "inside"; kind[k][kk][0] += int(row[4]); kind[k][kk][1] += 1
    tabs = {k: np.concatenate(v) for k, v in tabs.items()}; dd = np.unique(tabs["A"][:, 0])
    per = {k: {c: np.array([t[t[:, 0] == d, c].sum() for d in dd]) for c in (2, 4, 5)} for k, t in tabs.items()}
    n_true = int(tabs["A"][:, 3].sum()); m_tol = max(1, int(round(0.05 * n_true)))
    note = "" if DRY or (ntok, n_true) == DECLARED_TOTALS[s] else f"  ** DIFFERS FROM THE DECLARED {DECLARED_TOTALS[s][0]} tokens and {DECLARED_TOTALS[s][1]} switches **"
    print(f"\n=== {s}: {nd} documents, {len(tabs['A'])} segments, {ntok} tokens, {n_true} true switches; guard tolerance m = {m_tol}{note}")
    for k in NAMES:
        st = stats(tabs[k]); print(f"  ({k}) {NAMES[k]:25s} accuracy {st['acc']:.3f}; switches placed {int(st['placed'])}/{int(st['true'])}; false switches {int(tabs[k][:, 5].sum())} ({st['false_per_1k']:.1f} per 1,000); predicted switches {npred[k]}; gold runs with the right majority label {runs_ok[k][0]}/{runs_ok[k][1]}")
    if starts is not None:
        print("  true switches placed within 16 tokens, at a sentence start / inside a sentence: " + "; ".join(f"({k}) {kind[k]['start'][0]}/{kind[k]['start'][1]} / {kind[k]['inside'][0]}/{kind[k]['inside'][1]}" for k in NAMES)
              + ("" if DRY or s != "cut" or kind["A"]["start"][1] == 6 else "  ** the declaration gives 6 switches at a sentence start **"))

    def compare(label, a, b, what):
        ta, tb_ = tabs[a], tabs[b]; sa, sb = stats(ta), stats(tb_)
        accd, _, fald = boot([ta, tb_], B=10000, unit="stream"); accs, _, _ = boot([ta, tb_], B=10000, unit="segment")
        da = accd[:, 1] - accd[:, 0]; df = fald[:, 1] - fald[:, 0]; dseg = accs[:, 1] - accs[:, 0]
        d_ok = per[b][2] - per[a][2]; d_pl = per[b][4] - per[a][4]; d_fs = per[b][5] - per[a][5]; p_acc = signflip_p(d_ok)
        sw = ta[:, 3] == 1; g01 = ((ta[sw, 4] == 0) & (tb_[sw, 4] == 1)).sum(); g10 = ((ta[sw, 4] == 1) & (tb_[sw, 4] == 0)).sum()
        pa, pb = int(sa["placed"]), int(sb["placed"]); fa, fb = int(ta[:, 5].sum()), int(tb_[:, 5].sum())
        g1, g2 = pb >= pa - m_tol, fb <= fa + m_tol
        print(f"  {label}")
        print(f"     accuracy {sa['acc']:.3f} -> {sb['acc']:.3f}, difference {sb['acc'] - sa['acc']:+.3f}; by document [{ci(da)[0]:+.3f}, {ci(da)[1]:+.3f}], sign-flip p {p_acc:.4f}, documents better/worse {(d_ok > 0).sum()}/{(d_ok < 0).sum()}; by segment [{ci(dseg)[0]:+.3f}, {ci(dseg)[1]:+.3f}], p {signflip_p(tb_[:, 2] - ta[:, 2]):.4f}")
        print(f"     switches placed within 16: {pa} -> {pb} of {n_true} (gained {g01}, lost {g10}; McNemar p {mcnemar_p(g01, g10):.3f}; per-document sign-flip p {signflip_p(d_pl):.4f}); G1 with tolerance {m_tol}: {'holds' if g1 else 'FAILS'}; zero-tolerance: {'holds' if pb >= pa else 'fails'}")
        print(f"     false switches: {fa} -> {fb} ({sa['false_per_1k']:.1f} -> {sb['false_per_1k']:.1f} per 1,000, difference by document [{ci(df)[0]:+.1f}, {ci(df)[1]:+.1f}], per-document sign-flip p {signflip_p(d_fs):.4f}); G2 with tolerance {m_tol}: {'holds' if g2 else 'FAILS'}; zero-tolerance: {'holds' if fb <= fa else 'fails'}")
        if what == "primary":
            primary.append((s, p_acc, sb['acc'] - sa['acc'], g1, g2))
            print(f"     pre-stated reading, the faster method is no worse than the old default by more than 2 points (lower end above {-MARGIN:+.3f}): {'supported' if ci(da)[0] > -MARGIN else 'not supported'}")
        if what == "reading": print(f"     pre-stated reading, the lag-aware decoder adds (interval above zero): {'supported' if ci(da)[0] > 0 else 'not supported'}")
    compare("PRIMARY: faster method (B) against the old default (A)", "A", "B", "primary")
    compare("reading: faster method, lag-aware (C) against faster method (B)", "B", "C", "reading")
    compare("secondary: faster method, lag-aware (C) against the old default (A)", "A", "C", "secondary")

print(f"\n=== primary family: faster method (B) against the old default (A), Holm at 5% across the declared {FAMILY} sets; {len(primary)} present")
order = sorted(range(len(primary)), key=lambda i: primary[i][1]); alive = True
for rank, i in enumerate(order):
    name, p, eff, g1, g2 = primary[i]
    if len(primary) == FAMILY:
        thr = 0.05 / (FAMILY - rank); ok = alive and p <= thr; alive = ok; state = "established" if ok else "not established"
    else:
        thr = 0.05 / FAMILY; ok = p <= thr; state = "established whatever the other sets give" if ok else ("not established" if p > 0.05 else "open until the family is complete")
    verdict = state if not ok else state + ": " + ("worse" if eff < 0 else ("improvement" if (g1 and g2) else "trade: " + ", ".join(n for n, h in (("G1 placed switches", g1), ("G2 false switches", g2)) if not h)))
    print(f"  {name:7s} effect {eff:+.3f}  p {p:.4f}  threshold {thr:.4f}  {verdict}")
