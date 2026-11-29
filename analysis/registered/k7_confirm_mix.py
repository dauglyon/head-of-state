"""Fresh and main readers combined, confirmation: analysis fixed before the data exist (2026-11-28;
experiments/runs/confirm_mix/ did not exist when this was written). Declared in docs/TEST_SUITE.md, commit c54d54c.
Labels from experiments/confirm_mix.py decodes(frec, srec, L, K): (1) main reader, Viterbi; (4) (1) sentence-placed, the
reference; (5) the (segment start, state) decoder on the main reader alone, placed; (6) the same decoder with the
product rule of the fresh and main readings, placed; (7) the same decoder with the fresh reading alone, placed.
Sets: news (24 seed-6 streams), pubmed (test abstracts 181-260), articles (12 whole WikiSection test articles),
donor (abstracts 261-300 with every sentence replaced by a same-label sentence from another abstract).

PRIMARY family, four two-sided tests, Holm-corrected at 5% across the four: token accuracy of (6) against (4), one per set.
  Test: sign-flip on per-document differences in correct tokens; exact when at most 16 documents differ, otherwise
  20,000 random sign patterns with seed 0. Interval: 95% by resampling documents (10,000 resamples, seed 0).
  A set is analysed only when both its files hold exactly the declared number of records with the same ids. With
  fewer than four sets present, a test is called established only if p <= 0.05/4 (true whatever the others give),
  not established if p > 0.05, and otherwise left open until the family is complete.

GUARDS, against the comparison's reference decode, with the tolerance of k5: m = max(1, round(0.05 x true switches)).
  G1 holds when the variant places at least (reference count - m) true switches within 16 tokens.
  G2 holds when the variant has at most (reference count + m) predicted switches that match no true switch within 16.
  (6) is an improvement on a set only if its test is established with a positive effect AND G1 and G2 hold there;
  established with a guard failing is a trade, naming the guard. Zero-tolerance guards are printed beside them.

PRE-STATED READINGS, outside the family, each supported on a set only when the by-document 95% interval lies above zero:
  "the decoder change alone holds": (5) minus (4).
  "the fresh readers add": (6) minus (5). Little power on pubmed at this size (declared), so a miss there does not
  show they add nothing.

READINGS BY KIND OF START (declared; defined here). Every fresh reader started at a sentence start s. Kinds: switch
  (the true state changes at s); join (no change, and s is the first token of a source document: a joined article on
  news, a sentence taken from another abstract on donor); inside (no change, inside a source document).
  After a true switch that has a fresh reader: the mean probability each reader gives the new state over tokens 8-31
  after s that are still in the new state and within the fresh reader's life (at least 8 such tokens); fresh minus
  main with a 95% interval by resampling documents (4,000 resamples). On pubmed and donor also by pair of states, for
  pairs with at least 8 such switches.
  At starts with no switch: fresh minus main probability of the true state over tokens 0-7, 8-15, 16-31 and 32-63
  after s (while the state lasts and the reader lives), for join and inside separately and together; interval by
  resampling documents (2,000 resamples).
PREDICTIONS from the exploratory analysis of the documents read before (f2, f4b), stated before these records exist.
  Each holds when its interval excludes zero on the stated side.
  P1 news, after a true switch: fresh minus main above zero (was +0.29).
  P2 pubmed, methods -> results: fresh minus main above zero (was +0.18).
  P3 pubmed, results -> conclusions: fresh minus main below zero (was -0.29).
  P4 every set, starts with no switch (join and inside together), tokens 0-7: fresh minus main below zero
     (was -0.17 on news, -0.28 on PubMed).
TWO READINGS OF THE CONFOUND SETS, fixed here.
  By decode, (7) minus (5), fresh reading alone against main reader alone in the same decoder, per set with its
  by-document interval. The account "fresh readers help when the earlier text is another document" predicts above
  zero on news and donor and not above zero on pubmed and articles. The account "fresh readers help when segments are
  long" predicts above zero on news and articles and not above zero on pubmed and donor. The script prints which
  pattern, if either, the four intervals show.
  By reading: the main reader's mean probability of the new state after results -> conclusions switches, donor minus
  pubmed, with an interval from resampling each set's documents independently. "Recognising conclusions needs the
  same study" is supported only when that interval lies below zero; an interval above -0.10 throughout says the order
  of the sections is enough.

SECONDARY, reported only: (7) against (4); (6) against (7); (4) against (1) (sentence-placing on two more unread
  samples); the same by gold segment; per-document sign-flip p for placed and false switches; McNemar on switches
  placed; predicted switches per decode; gold runs with the right majority label; tokens and true switches against
  the declared totals.
Read-only; CPU. usage: k7_confirm_mix.py [dry]   (dry: the read news and PubMed documents of the fresh-reader confirmation)"""
import json, sys
from math import comb
from pathlib import Path
import numpy as np
from pathlib import Path as _P; _R = _P(__file__).resolve(); sys.path.insert(0, str(_R.parent)); sys.path.insert(0, str(_R.parents[2] / "experiments"))
import confirm_fresh as cf
import confirm_mix as cm
import joined_documents as jd
import pubmed_rct
import wikisection
from head_of_state.decoders import probs
from head_of_state.harness import tokens_and_gold
from slib import segment_table, stats, boot, ci, signflip_p, boundaries

DRY = len(sys.argv) > 1 and sys.argv[1] == "dry"
EXPECT = {"news": 24, "pubmed": 80, "articles": 12, "donor": 40}
DECLARED_TOTALS = {"news": (28338, 79), "pubmed": (34058, 259), "articles": (22038, 55), "donor": (17043, 127)}
KS = {"news": len(jd.LISTS["ag_news"]), "pubmed": len(pubmed_rct.STATES), "articles": len(wikisection.STATES), "donor": len(pubmed_rct.STATES)}
NAMES = {1: "main reader", 4: "main + placed (reference)", 5: "start-state decoder, main", 6: "product rule", 7: "fresh reading alone"}
PM = list(pubmed_rct.STATES); FAMILY = 4
rng = np.random.default_rng(0); tok = jd.tokenizer()


def mcnemar_p(b01, b10):
    b01, b10 = int(b01), int(b10); n = b01 + b10
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, min(b01, b10) + 1)) / 2 ** n) if n else 1.0


def source_starts(s, stream, rec):
    """token indices at which a source document starts; the rebuilt stream is checked against the record's gold"""
    if s not in ("news", "donor"): return {0}
    ids, gold = tokens_and_gold(tok, stream["text"], stream["spans"]); assert gold == rec["gold"], f"rebuilt stream differs from the record: {rec['id']}"
    offs = [a for a, _ in tok(stream["text"], add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
    if s == "news":
        assert stream["text"] == " ".join(stream["docs"]); chars, c = [], 0
        for d in stream["docs"]: chars.append(c); c += len(d) + 1
    else:
        chars = [a for a, _, _ in stream["spans"]]
    out, j = set(), 0
    for c in chars:
        while j < len(offs) and offs[j] < c - 1: j += 1      # a token starting on the separator belongs to the next document
        out.add(j)
    return out


def boot_ratio(num, den, docs, nd, B):
    """interval of sum(num) / sum(den) over rows, resampling documents"""
    out = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, nd, nd), minlength=nd)[docs]
        if (w * den).sum() > 0: out.append((w * num).sum() / (w * den).sum())
    return np.percentile(out, [2.5, 97.5]) if out else (np.nan, np.nan)


if DRY:
    print("DRY RUN: the read news and PubMed documents of the fresh-reader confirmation, not the declared sets")
    SOURCES = {s: (cf.OUT / f"{s}_fresh.jsonl", cf.OUT / f"{s}_sentence.jsonl") for s in ("news", "pubmed")}
    get_docs = {"news": lambda: cf.documents("news", tok)[1]}
else:
    SOURCES = {s: (cm.OUT / f"{s}_fresh.jsonl", cm.OUT / f"{s}_sentence.jsonl") for s in cm.SETS}
    get_docs = {s: (lambda s=s: cm.documents(s, tok)[1]) for s in ("news", "donor")}
primary, two_by_two, SW = [], {}, {}
BINS = [(0, 8), (8, 16), (16, 32), (32, 64)]
for s, (ff, fs) in SOURCES.items():
    if not (ff.exists() and fs.exists()):
        print(f"\n=== {s}: files missing, skipped"); continue
    F = {r["id"]: r for r in map(json.loads, ff.open())}; S = {r["id"]: r for r in map(json.loads, fs.open())}
    if not DRY and (len(F) != EXPECT[s] or len(S) != EXPECT[s] or set(F) != set(S)):
        print(f"\n=== {s}: {len(F)} and {len(S)} records, expected {EXPECT[s]} each with the same ids; not analysed"); continue
    ids = list(F); L = cm.DECLARED[s]; K = KS[s]; nd = len(ids)
    streams = {d["id"]: d for d in get_docs[s]()} if s in get_docs else {}
    tabs = {k: [] for k in NAMES}; npred = {k: 0 for k in NAMES}; runs_ok = {k: [0, 0] for k in NAMES}; ntok = 0
    sw_rows, cost = [], {}
    for di, i in enumerate(ids):
        r = F[i]; labs, p, pos = cm.decodes(r, S[i], L, K); g = np.asarray(r["gold"]); T = len(g); ntok += T
        tb = boundaries(g); runs = list(zip([0] + tb, tb + [T]))
        for k in NAMES:
            lab = np.asarray(labs[k]); assert len(lab) == T, f"label length differs for {i}, decode {k}"
            tabs[k].append(segment_table(g, lab, di)); npred[k] += len(boundaries(lab))
            for a, b in runs:
                runs_ok[k][0] += int(np.bincount(lab[a:b], minlength=K).argmax() == g[a]); runs_ok[k][1] += 1
        ds = source_starts(s, streams[i], r) if streams else {0}; p = np.maximum(p, 1e-12)
        for s_, v in r["fresh"].items():
            st = int(s_); v = np.asarray(v, float); idx = np.arange(st, min(T, st + len(v))); same = g[idx] == g[st]
            m = len(idx) if same.all() else int(np.argmin(same)); idx = idx[:m]; k = g[st]; off = idx - st
            if g[st] != g[st - 1]:
                sel = (off >= 8) & (off < 32)
                if sel.sum() >= 8: sw_rows.append((di, p[idx[sel], k].mean(), np.exp(v[off[sel], k]).mean(), g[st - 1], k))
            else:
                kind = "join" if st in ds else "inside"
                for bi, (lo, hi) in enumerate(BINS):
                    sel = (off >= lo) & (off < hi)
                    if sel.any():
                        a = cost.setdefault((kind, bi), np.zeros((nd, 2))); a[di] += [sel.sum(), (np.exp(v[off[sel], k]) - p[idx[sel], k]).sum()]
    tabs = {k: np.concatenate(v) for k, v in tabs.items()}; dd = np.unique(tabs[1][:, 0])
    per = {k: {c: np.array([t[t[:, 0] == d, c].sum() for d in dd]) for c in (2, 4, 5)} for k, t in tabs.items()}
    n_true = int(tabs[1][:, 3].sum()); m_tol = max(1, int(round(0.05 * n_true)))
    note = "" if DRY or (ntok, n_true) == DECLARED_TOTALS[s] else f"  ** DIFFERS FROM THE DECLARED {DECLARED_TOTALS[s][0]} tokens and {DECLARED_TOTALS[s][1]} switches **"
    print(f"\n=== {s}: {nd} documents, {len(tabs[1])} segments, {ntok} tokens, {n_true} true switches; guard tolerance m = {m_tol}{note}")
    for k in NAMES:
        st = stats(tabs[k]); print(f"  ({k}) {NAMES[k]:27s} accuracy {st['acc']:.3f}; switches placed {int(st['placed'])}/{int(st['true'])}; false switches {int(tabs[k][:, 5].sum())} ({st['false_per_1k']:.1f} per 1,000); predicted switches {npred[k]}; gold runs with the right majority label {runs_ok[k][0]}/{runs_ok[k][1]}")

    def compare(label, a, b, kind):
        ta, tb_ = tabs[a], tabs[b]; sa, sb = stats(ta), stats(tb_)
        accd, _, fald = boot([ta, tb_], B=10000, unit="stream"); accs, _, _ = boot([ta, tb_], B=10000, unit="segment")
        da = accd[:, 1] - accd[:, 0]; df = fald[:, 1] - fald[:, 0]; dseg = accs[:, 1] - accs[:, 0]
        d_ok = per[b][2] - per[a][2]; d_pl = per[b][4] - per[a][4]; d_fs = per[b][5] - per[a][5]; p_acc = signflip_p(d_ok)
        sw = ta[:, 3] == 1; g01 = ((ta[sw, 4] == 0) & (tb_[sw, 4] == 1)).sum(); g10 = ((ta[sw, 4] == 1) & (tb_[sw, 4] == 0)).sum()
        pa, pb = int(sa["placed"]), int(sb["placed"]); fa, fb = int(ta[:, 5].sum()), int(tb_[:, 5].sum())
        g1, g2 = pb >= pa - m_tol, fb <= fa + m_tol; g1s, g2s = pb >= pa, fb <= fa
        print(f"  {label}")
        print(f"     accuracy {sa['acc']:.3f} -> {sb['acc']:.3f}, difference {sb['acc'] - sa['acc']:+.3f}; by document [{ci(da)[0]:+.3f}, {ci(da)[1]:+.3f}], sign-flip p {p_acc:.4f}, documents better/worse {(d_ok > 0).sum()}/{(d_ok < 0).sum()}; by segment [{ci(dseg)[0]:+.3f}, {ci(dseg)[1]:+.3f}], p {signflip_p(tb_[:, 2] - ta[:, 2]):.4f}")
        print(f"     switches placed within 16: {pa} -> {pb} of {n_true} (gained {g01}, lost {g10}; McNemar p {mcnemar_p(g01, g10):.3f}; per-document sign-flip p {signflip_p(d_pl):.4f}); G1 with tolerance {m_tol}: {'holds' if g1 else 'FAILS'}; zero-tolerance: {'holds' if g1s else 'fails'}")
        print(f"     false switches: {fa} -> {fb} ({sa['false_per_1k']:.1f} -> {sb['false_per_1k']:.1f} per 1,000, difference by document [{ci(df)[0]:+.1f}, {ci(df)[1]:+.1f}], per-document sign-flip p {signflip_p(d_fs):.4f}); G2 with tolerance {m_tol}: {'holds' if g2 else 'FAILS'}; zero-tolerance: {'holds' if g2s else 'fails'}")
        if kind == "primary": primary.append((s, p_acc, sb['acc'] - sa['acc'], g1, g2))
        if kind.startswith("reading"): print(f"     pre-stated reading, {kind[8:]} (interval above zero): {'supported' if ci(da)[0] > 0 else 'not supported'}")
        return ci(da)
    compare("PRIMARY: product rule (6) against the reference (4)", 4, 6, "primary")
    compare("reading: start-state decoder on the main reader (5) against the reference (4)", 4, 5, "reading the decoder change alone holds")
    compare("reading: product rule (6) against the main reader in the same decoder (5)", 5, 6, "reading the fresh readers add")
    compare("secondary: fresh reading alone (7) against the reference (4)", 4, 7, "secondary")
    compare("secondary: product rule (6) against fresh reading alone (7)", 7, 6, "secondary")
    compare("secondary: sentence-placing, (4) against (1)", 1, 4, "secondary")
    two_by_two[s] = compare("confound reading: fresh reading alone (7) against the main reader (5), same decoder", 5, 7, "secondary")

    print("  readings by kind of start")
    R = np.array(sw_rows, float) if sw_rows else np.zeros((0, 5)); SW[s] = (R, nd)
    def sw_line(mask, label):
        if mask.sum() < 8: return None
        docs = R[mask, 0].astype(int); d = R[mask, 2] - R[mask, 1]; lo, hi = boot_ratio(d, np.ones(len(d)), docs, nd, 4000)
        print(f"     after a true switch, {label}: {int(mask.sum())} switches in {len(set(docs))} documents; main {R[mask, 1].mean():.3f}, fresh {R[mask, 2].mean():.3f}, fresh minus main {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        return lo, hi
    all_iv = sw_line(np.ones(len(R), bool), "all")
    pair_iv = {}
    if s in ("pubmed", "donor"):
        for a in range(K):
            for b in range(K):
                iv = sw_line((R[:, 3] == a) & (R[:, 4] == b), f"{PM[a]} -> {PM[b]}")
                if iv is not None: pair_iv[(PM[a], PM[b])] = iv
    p4 = None
    for kinds, label in ((("join",), "join"), (("inside",), "inside"), (("join", "inside"), "all starts with no switch")):
        cells = []
        for bi, (lo_, hi_) in enumerate(BINS):
            arrs = [cost[(k, bi)] for k in kinds if (k, bi) in cost]
            if not arrs or sum(a[:, 0].sum() for a in arrs) < 50: continue
            a = sum(arrs); lo, hi = boot_ratio(a[:, 1], a[:, 0], np.arange(nd), nd, 2000)
            cells.append(f"tokens {lo_}-{hi_ - 1}: {a[:, 1].sum() / a[:, 0].sum():+.3f} [{lo:+.3f}, {hi:+.3f}] (n {int(a[:, 0].sum())})")
            if len(kinds) == 2 and bi == 0: p4 = (lo, hi)
        if cells: print(f"     no switch, {label}: fresh minus main probability of the true state: " + "; ".join(cells))
    side = lambda iv, above: "no such switches" if iv is None else ("holds" if (iv[0] > 0 if above else iv[1] < 0) else "DOES NOT HOLD")
    if s == "news": print(f"     P1 (fresh minus main above zero after a true switch): {side(all_iv, True)}")
    if s == "pubmed":
        print(f"     P2 (methods -> results above zero): {side(pair_iv.get(('methods', 'results')), True)}; P3 (results -> conclusions below zero): {side(pair_iv.get(('results', 'conclusions')), False)}")
    print(f"     P4 (no switch, tokens 0-7, fresh minus main below zero): {side(p4, False)}")

print(f"\n=== primary family: product rule (6) against the reference (4), Holm at 5% across the declared {FAMILY} sets; {len(primary)} present")
order = sorted(range(len(primary)), key=lambda i: primary[i][1]); alive = True
for rank, i in enumerate(order):
    name, p, eff, g1, g2 = primary[i]
    if len(primary) == FAMILY:
        thr = 0.05 / (FAMILY - rank); ok = alive and p <= thr; alive = ok; state = "established" if ok else "not established"
    else:
        thr = 0.05 / FAMILY; ok = p <= thr; state = "established whatever the other sets give" if ok else ("not established" if p > 0.05 else "open until the family is complete")
    verdict = state if not ok else state + ": " + ("worse" if eff < 0 else ("improvement" if (g1 and g2) else "trade: " + ", ".join(n for n, h in (("G1 placed switches", g1), ("G2 false switches", g2)) if not h)))
    print(f"  {name:9s} effect {eff:+.3f}  p {p:.4f}  threshold {thr:.4f}  {verdict}")

if len(two_by_two) == FAMILY:
    cls = {s: ("above zero" if iv[0] > 0 else "below zero" if iv[1] < 0 else "not separated from zero") for s, iv in two_by_two.items()}
    print("\n=== confound reading by decode: (7) minus (5) per set: " + "; ".join(f"{s} {cls[s]} [{two_by_two[s][0]:+.3f}, {two_by_two[s][1]:+.3f}]" for s in two_by_two))
    fits = lambda up: all(cls[s] == "above zero" for s in up) and all(cls[s] != "above zero" for s in two_by_two if s not in up)
    print(f"  pattern of 'the earlier text is another document' (news and donor above zero only): {'shown' if fits(('news', 'donor')) else 'not shown'}; "
          f"pattern of 'segments are long' (news and articles above zero only): {'shown' if fits(('news', 'articles')) else 'not shown'}")
if "pubmed" in SW and "donor" in SW:
    a, b = PM.index("results"), PM.index("conclusions"); out = {}
    for s in ("pubmed", "donor"):
        R, nd = SW[s]; mk = (R[:, 3] == a) & (R[:, 4] == b); docs = R[mk, 0].astype(int); vals = R[mk, 1]
        bs = []
        for _ in range(4000):
            w = np.bincount(rng.integers(0, nd, nd), minlength=nd)[docs]
            if w.sum(): bs.append((w * vals).sum() / w.sum())
        out[s] = (vals.mean() if len(vals) else np.nan, np.array(bs), int(mk.sum()))
    n = min(len(out["pubmed"][1]), len(out["donor"][1]))
    if n and out["pubmed"][2] >= 8 and out["donor"][2] >= 8:
        d = out["donor"][1][:n] - out["pubmed"][1][:n]; lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"\n=== confound reading by reading: main reader's probability of the new state after results -> conclusions: pubmed {out['pubmed'][0]:.3f} ({out['pubmed'][2]} switches), donor {out['donor'][0]:.3f} ({out['donor'][2]}); "
              f"donor minus pubmed {out['donor'][0] - out['pubmed'][0]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(f"  'recognising conclusions needs the same study' (interval below zero): {'supported' if hi < 0 else 'not supported'}; 'the order of the sections is enough' (interval above -0.10 throughout): {'supported' if lo > -0.10 else 'not supported'}")
