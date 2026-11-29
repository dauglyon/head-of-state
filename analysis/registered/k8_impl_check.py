"""Are the batched readers equivalent to one-by-one reading, for the combined-reader confirmation? Comparison fixed before
the records exist (2026-11-29; experiments/runs/impl_check/ did not exist when this was written). The check and its two
pass marks were stated to the working session beforehand; its script is experiments/impl_check.py (commit d5c88b1 era).

Records compared, same documents read both ways:
  batched      experiments/runs/impl_check/{articles,pubmed}_{fresh,sentence}.jsonl  (2 articles, 10 abstracts)
  one by one   the records of the same ids in experiments/runs/confirm_mix/ (already scored by k7)
A set is compared only when its impl_check files hold exactly 2 (articles) or 10 (pubmed) records with the same ids, every
one flagged "batched", and the confirm_mix records of those ids are not flagged.

PASS MARKS (both must hold for "equivalent for this confirmation"):
  M1  decodes (4) and (6) of confirm_mix.decodes give the same label on at least 98% of tokens, for each decode and each
      set, tokens pooled over the set's documents (four shares, all at least 0.98).
  M2  the main reader's mean probability of the new state over tokens 8-31 after results -> conclusions switches, as
      k7 defines it (switches with a fresh reader in the one-by-one record, tokens still in the new state and within
      that fresh reader's life, at least 8 such tokens), differs by less than 0.02 between the two implementations
      (difference of the two means over the switches of the ten abstracts).
If either fails: the donor-against-PubMed reading of k7 is to be reported as unreadable, and the donor and articles
results as holding for the batched readers.

REPORTED, not part of the marks: per document and per set, for the main, sentence and fresh readings, the mean and the
largest absolute difference in state probability and the share of tokens whose top state agrees; label agreement and
token accuracy of every decode under each implementation; (6) minus (4) under each; the fresh reader's counterpart of M2.
Read-only; CPU. usage: k8_impl_check.py [dry]   (dry: the one-by-one records stand in for the batched ones)"""
import json, sys
from pathlib import Path
import numpy as np
from pathlib import Path as _P; _R = _P(__file__).resolve(); sys.path.insert(0, str(_R.parent)); sys.path.insert(0, str(_R.parents[2] / "experiments"))
import confirm_mix as cm
import pubmed_rct, wikisection
from head_of_state.decoders import probs
from slib import boundaries

DRY = len(sys.argv) > 1 and sys.argv[1] == "dry"
CHECK = Path("experiments/runs/impl_check"); EXPECT = {"articles": 2, "pubmed": 10}
KS = {"articles": len(wikisection.STATES), "pubmed": len(pubmed_rct.STATES)}; PM = list(pubmed_rct.STATES)
rd = lambda f: {r["id"]: r for r in map(json.loads, f.open())}
if DRY: print("DRY RUN: the one-by-one records stand in for the batched ones, so every agreement must be 1 and every difference 0")
m1, m2 = {}, None
for s in ("articles", "pubmed"):
    oF, oS = rd(cm.OUT / f"{s}_fresh.jsonl"), rd(cm.OUT / f"{s}_sentence.jsonl")
    if DRY:
        ids = [i for i in oF if not oF[i].get("batched")][:EXPECT[s]] if s == "articles" else [i for i in oF if any(a == PM.index("results") and b == PM.index("conclusions") for a, b in zip(oF[i]["gold"], oF[i]["gold"][1:]))][:EXPECT[s]]
        bF, bS = {i: oF[i] for i in ids}, {i: oS[i] for i in ids}
    else:
        ff, fs = CHECK / f"{s}_fresh.jsonl", CHECK / f"{s}_sentence.jsonl"
        if not (ff.exists() and fs.exists()): print(f"\n=== {s}: files missing, skipped"); continue
        bF, bS = rd(ff), rd(fs)
        ok = len(bF) == EXPECT[s] and set(bF) == set(bS) and all(i in oF and i in oS for i in bF) and all(r.get("batched") for r in list(bF.values()) + list(bS.values())) \
            and not any(oF[i].get("batched") or oS[i].get("batched") for i in bF if i in oF)
        if not ok: print(f"\n=== {s}: {len(bF)} and {len(bS)} records; expected {EXPECT[s]} flagged batched, with unflagged one-by-one records of the same ids; not compared"); continue
    K = KS[s]; L = cm.DECLARED[s]; agree = {k: [0, 0] for k in (1, 4, 5, 6, 7)}; acc = {imp: {k: 0 for k in agree} for imp in ("one", "bat")}; ntok = 0; rc = []
    print(f"\n=== {s}: {len(bF)} documents read both ways")
    for i in bF:
        fo, so, fb, sb = oF[i], oS[i], bF[i], bS[i]; g = np.asarray(fo["gold"]); T = len(g); ntok += T
        assert fb["gold"] == fo["gold"] == sb["gold"] == so["gold"], f"gold differs for {i}"
        po, _ = probs(fo, rotations=1); pb, _ = probs(fb, rotations=1); qo, _ = probs(so, rotations=1); qb, _ = probs(sb, rotations=1)
        same_starts = set(fo["fresh"]) == set(fb["fresh"]); fr_d, fr_top = [], []
        for st in fo["fresh"]:
            if st in fb["fresh"]:
                a, b = np.exp(np.asarray(fo["fresh"][st], float)), np.exp(np.asarray(fb["fresh"][st], float)); n = min(len(a), len(b))
                fr_d.append(np.abs(a[:n] - b[:n]).max(1)); fr_top.append(a[:n].argmax(1) == b[:n].argmax(1))
        fr_d = np.concatenate(fr_d) if fr_d else np.zeros(0); fr_top = np.concatenate(fr_top) if fr_top else np.zeros(0, bool)
        lo, _, _ = cm.decodes(fo, so, L, K); lb, _, _ = cm.decodes(fb, sb, L, K)
        row = []
        for k in agree:
            a, b = np.asarray(lo[k]), np.asarray(lb[k]); agree[k][0] += int((a == b).sum()); agree[k][1] += T
            acc["one"][k] += int((a == g).sum()); acc["bat"][k] += int((b == g).sum()); row.append(f"({k}) {np.mean(a == b):.3f}")
        d_main, d_sent = np.abs(po - pb).max(1), np.abs(qo - qb).max(1)
        print(f"  {i[-40:]}, {T} tokens: main reading, difference in state probability mean {d_main.mean():.4f} max {d_main.max():.3f}, top state agrees {np.mean(po.argmax(1) == pb.argmax(1)):.3f}; "
              f"sentence reading mean {d_sent.mean():.4f} max {d_sent.max():.3f}, top agrees {np.mean(qo.argmax(1) == qb.argmax(1)):.3f}; fresh readings mean {fr_d.mean() if len(fr_d) else float('nan'):.4f} max {fr_d.max() if len(fr_d) else float('nan'):.3f}, top agrees {fr_top.mean() if len(fr_top) else float('nan'):.3f}"
              f"{'' if same_starts else '; FRESH STARTS DIFFER'}; labels agree " + " ".join(row))
        if s == "pubmed":
            for st in boundaries(g):
                if PM[g[st - 1]] == "results" and PM[g[st]] == "conclusions" and str(st) in fo["fresh"]:
                    v = np.asarray(fo["fresh"][str(st)], float); idx = np.arange(st + 8, min(T, st + 32, st + len(v))); idx = idx[g[idx] == g[st]]
                    if len(idx) >= 8:
                        vb = np.asarray(fb["fresh"].get(str(st), fo["fresh"][str(st)]), float); j = idx[idx - st < len(vb)] - st
                        rc.append((po[idx, g[st]].mean(), pb[idx, g[st]].mean(), np.exp(v[idx - st, g[st]]).mean(), np.exp(vb[j, g[st]]).mean() if len(j) else np.nan))
    print(f"  POOLED {s}, {ntok} tokens: labels agree " + ", ".join(f"({k}) {a / n:.4f}" for k, (a, n) in agree.items()))
    print(f"      token accuracy one by one / batched: " + ", ".join(f"({k}) {acc['one'][k] / ntok:.3f} / {acc['bat'][k] / ntok:.3f}" for k in agree)
          + f"; (6) minus (4): {(acc['one'][6] - acc['one'][4]) / ntok:+.3f} / {(acc['bat'][6] - acc['bat'][4]) / ntok:+.3f}")
    m1[s] = {k: agree[k][0] / agree[k][1] for k in (4, 6)}
    if s == "pubmed" and rc:
        R = np.array(rc); d = R[:, 1].mean() - R[:, 0].mean(); m2 = d
        print(f"      results -> conclusions, {len(R)} switches, tokens 8-31: main reader's probability of the new state one by one {R[:, 0].mean():.3f}, batched {R[:, 1].mean():.3f}, difference {d:+.4f} "
              f"(largest per switch {np.abs(R[:, 1] - R[:, 0]).max():.3f}); fresh reader {R[:, 2].mean():.3f} / {np.nanmean(R[:, 3]):.3f}")
print("\n=== pass marks")
if len(m1) == 2 and m2 is not None:
    ok1 = all(v >= 0.98 for d in m1.values() for v in d.values()); ok2 = abs(m2) < 0.02
    print(f"  M1 (decodes 4 and 6 agree on at least 98% of tokens in each set): " + "; ".join(f"{s} (4) {d[4]:.4f} (6) {d[6]:.4f}" for s, d in m1.items()) + f": {'holds' if ok1 else 'FAILS'}")
    print(f"  M2 (main reader after results -> conclusions within 0.02): difference {m2:+.4f}: {'holds' if ok2 else 'FAILS'}")
    print(f"  VERDICT: {'equivalent for this confirmation' if ok1 and ok2 else 'NOT equivalent: report the donor-against-PubMed reading as unreadable, and the donor and articles results as holding for the batched readers'}")
else:
    print("  not all records present; no verdict")
