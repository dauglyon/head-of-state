"""Two new sets with a state change at any word, confirmation: analysis fixed before any record is read (2026-11-30).
Run declared in experiments/confirm_new_sets.py (git blob be827d37, commit 922f0b4). When this was written
experiments/runs/confirm_new_sets/uwb.jsonl existed and was growing; no record was opened at any point, only the
directory listing, the run script, the loaders and frozen.json (the readers' leans).
Sets, never read by any run:
  uwb        UWB-ATCC air-traffic radio transcripts, controller (0) or pilot (1) per word: confirmation recordings
             40-239 of uwb_atcc.streams (declared: 200 recordings, 15,561 tokens); mean run lengths 20.7 / 17.8.
  semeval_c  SemEval-2024 Task 8 Subtask C, a person's text (0) continued by a language model (1), one change per
             text: semeval_c.streams("confirmation")[:60] (declared: 60 texts, 18,132 tokens); lengths 96.5 / 202.1.
Per token two readers answer: M6, the tool's reader (the last 8 tokens quoted after the record), and R8, a reader whose
record is only the last 8 tokens. A reader's lean is its mean answer over the unlabelled tuning text of the set, frozen
in frozen.json (sha256 5ce9ca50b5683e121f140047032c041389614f78f77d89ad533abc2d49acac69) before the run.
Decodes, each row normalised, then head_of_state.settle.settled_labels with the set's per-state mean run lengths:
  (A) M6 as it is: the tool as pushed.
  (B) M6 with its lean subtracted in log space. Dividing a classifier's answer by its prior gives a scaled likelihood,
      the form a hidden-Markov decoder takes as input (IDIAP-RR 05-23 sec. 2, which I opened; the working session cites
      Bourlard & Morgan 1994 and Saerens et al. 2002, which I have not opened). There the prior is the class frequency of
      the classifier's training data; using the reader's mean answer on unlabelled text in its place is this project's step.
  (C) (B) plus R8 with its lean subtracted: the two readers' log scaled likelihoods summed.

MEASURE: the mean of the two states' accuracies (tokens labelled right on each state's tokens, pooled over documents,
  then averaged). A constant answer scores 0.500 on it whatever the mix of states.

PRIMARY family, two two-sided tests, Holm-corrected at 5% across the two sets: (B) against (A) on the measure.
  Test: sign-flip on per-document contributions to the difference (they sum exactly to it); exact when at most 16
  documents differ, otherwise 20,000 random sign patterns with seed 0. Interval: 95% by resampling documents (10,000
  resamples, seed 0). A set is analysed only when its file holds exactly the declared number of records with distinct
  ids, the ids are the loader's, each record's gold equals the gold rebuilt from the document, and frozen.json has the
  hash above. With one set present, a test is established only if p <= 0.025, not established if p > 0.05, otherwise
  open until the other is in.
GUARDS against (A), m = max(1, round(0.05 x true changes)), counted within the set's margin: 16 tokens on semeval_c;
  4 tokens on uwb, where the mean run is about 19 tokens and a 16-token margin would match almost any predicted change.
  G1: (B) finds at least (A - m) true changes within the margin. G2: (B) makes at most (A + m) predicted changes that
  match no true change within the margin. If (A) makes no more than m predicted changes in the whole set it never
  really switches, G2 has no reference and is not applied; the verdict then says so and (B)'s false changes per 1,000
  tokens and the share of its predicted changes that match a true one are to be read beside it.
  VERDICT per set: improvement only if established with a positive effect and the applicable guards hold; established
  with a guard failing is a trade; established with a negative effect is worse.
  No guard on each state's accuracy here (k11's GS): where (A) answers one state throughout, as on the semeval_c tuning
  texts, any decode that switches lowers that state's accuracy, and the measure already ignores a constant lean.

WHAT THESE SIZES CAN DETECT (this script's dry mode, from the tuning records, before any record of this run was read;
  the leans were computed from those same tuning records, so the tuning effects are in-sample).
  semeval_c: on 12 tuning texts (B) minus (A) was +0.156 with (A) answering "model" throughout. Resampled to 60 texts,
    the smallest effect with 80% power is about 0.12 at p <= 0.05 and 0.13 at p <= 0.025; a 95% interval is about
    +-0.09; an effect of the tuning size would be established about 19 times in 20. Twelve texts estimate the spread
    poorly: under (B) 4 of them improved, 4 got worse and 4 did not change.
  uwb: on 40 tuning recordings (B) minus (A) was +0.019 and neither reader's answers told controller from pilot (mean
    per-recording area under the curve 0.47 for M6, 0.48 for R8; 0.5 is chance). Resampled to 200 recordings, the
    smallest effect with 80% power is about 0.038 at p <= 0.05 and 0.042 at p <= 0.025; a 95% interval is about
    +-0.027. The likely outcome on uwb is that no decode is above a constant answer; "not established" there says
    nothing in favour of any arm, and R0 and R6 are the readings to look at.

PRE-STATED READINGS, outside the family; each is supported only when its by-document 95% interval lies above the value named.
  R0 "the decode does better than a constant answer": the measure above 0.500, for (A), (B) and (C) separately.
  R1 "the decode beats always answering the commoner state" on token accuracy, above zero, for (A), (B), (C). The
     commoner state is fixed beforehand as the one with the longer declared mean run: controller on uwb, model on semeval_c.
  R5 "(C) adds to (B)": (C) minus (B) on the measure, above zero.
  R6 "the reader's answers carry information about the state": the mean over documents of the area under the curve of
     the answer's log-odds for state 1 (ties counted half), above 0.500, for M6, for R8 and for their lean-free sum.
     Documents holding one state only are left out and counted. A constant lean does not change this number.
  R7, semeval_c only, descriptive, no rule: the task's published measure, the mean absolute error in words between the
     first word the decode labels "model" and the true first machine word (positions in text.split(" ")). A text the
     decode never labels "model" is counted as placing the change after the last word. Printed beside it on the same
     texts: the error of always "model" (change at word 0), and the error when the change is placed at the single
     split of the decoded labels that disagrees with the fewest of them (this uses the knowledge that there is one
     change, which the tool does not have). The working session cites 15.68 (best) and 21.54 (baseline) from arXiv
     2404.14183; I have not opened it, those are systems trained on the task's labelled data, on its whole test set, so
     they are context, not a comparison on these 60 texts.
  R2 by true run length (1-4, 5-8, 9-16, 17-32, 33+ tokens), per state and decode, descriptive.

SECONDARY, reported only: each state's accuracy and token accuracy with their differences; changes found within 16
  and within 4 tokens, false changes, predicted changes; the evidence for the true state per token under each
  decode's input (mean of log input(true) - log input(other)); tokens and counts against the declared totals.
Read-only; CPU; run from the repository root. usage: k12_confirm_new_sets.py [dry]
  (dry: the tuning records experiments/runs/recent_reader/{uwb,semeval_c}.jsonl with the frozen leans, then the sizing.)"""
import hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, "experiments")
import semeval_c, uwb_atcc
from head_of_state.settle import settled_labels
from slib import segment_table, stats, ci, signflip_p, boundaries

DRY = len(sys.argv) > 1 and sys.argv[1] == "dry"
OUT = Path("experiments/runs/confirm_new_sets"); FROZEN_SHA = "5ce9ca50b5683e121f140047032c041389614f78f77d89ad533abc2d49acac69"; FAMILY = 2
SETS = {"uwb": dict(docs=lambda: uwb_atcc.streams("confirmation"), tune=lambda: uwb_atcc.streams("tuning"), names=list(uwb_atcc.STATES), L=[20.7, 17.8], n=200, tokens=15561, margin=4, common=0),
        "semeval_c": dict(docs=lambda: semeval_c.streams("confirmation")[:60], tune=lambda: semeval_c.streams("tuning"), names=list(semeval_c.STATES), L=[96.5, 202.1], n=60, tokens=18132, margin=16, common=1)}
assert SETS["uwb"]["names"] == ["controller", "pilot"] and SETS["semeval_c"]["names"] == ["person", "model"]
ARMS = {"A": "M6 as it is (the tool)", "B": "M6 minus its lean", "C": "B plus R8 minus its lean"}; BINS = [(1, 4), (5, 8), (9, 16), (17, 32), (33, 10 ** 9)]
PINNED = {"experiments/confirm_new_sets.py": "be827d37", "experiments/semeval_c.py": "500dafda", "experiments/uwb_atcc.py": "8450e8a8",
          "src/head_of_state/settle.py": "0ec37606", "src/head_of_state/reader.py": "2f8cf40b", "src/head_of_state/harness.py": "b5ed6cab"}
for f, h in PINNED.items():
    got = subprocess.run(["git", "hash-object", f], capture_output=True, text=True).stdout.strip()[:8]
    print(f"code {f}: git blob {got}" + ("" if got == h else f"  ** DIFFERS FROM THE PINNED {h} **"))
got = hashlib.sha256((OUT / "frozen.json").read_bytes()).hexdigest()
if got != FROZEN_SHA: sys.exit(f"frozen.json sha256 {got} is not the registered {FROZEN_SHA}; nothing analysed")
LEAN = json.loads((OUT / "frozen.json").read_text())["lean_log"]
import joined_documents as jd
from head_of_state.harness import tokens_and_gold
tok = jd.tokenizer()


def logsm(lp):
    lp = np.asarray(lp, float); lp = lp - lp.max(1, keepdims=True); return lp - np.log(np.exp(lp).sum(1, keepdims=True))


def inputs(rec, name):
    """log inputs [T, 2] of the three decodes, and the readers' log-odds for state 1"""
    m = logsm(rec["M6"]); r = logsm(rec["R8"]); mb = m - np.asarray(LEAN[name]["M6"]); rb = r - np.asarray(LEAN[name]["R8"])
    return {"A": m, "B": logsm(mb), "C": logsm(mb + rb)}, {"M6": m[:, 1] - m[:, 0], "R8": r[:, 1] - r[:, 0], "M6 + R8, leans removed": (mb + rb)[:, 1] - (mb + rb)[:, 0]}


def auc(x, y):
    """P(score of a state-1 token > score of a state-0 token), ties half; None if one state is absent"""
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return None
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True); rank = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((rank[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def word_positions(text, n_tok):
    """word index in text.split(" ") of each token's first non-space character, and the number of words"""
    off = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]; assert len(off) == n_tok; out = []
    for s, e in off:
        c = next((i for i in range(s, e) if text[i] != " "), max(s, e - 1)); out.append(text[:c].count(" "))
    return np.asarray(out), len(text.split(" "))


def load(name):
    cfg = SETS[name]
    if DRY:
        recs = [json.loads(l) for l in open(f"experiments/runs/recent_reader/{name}.jsonl")]; docs = {d["id"]: d for d in cfg["tune"]()}
    else:
        f = OUT / f"{name}.jsonl"
        if not f.exists() or f.stat().st_size == 0: print(f"\n=== {name}: file missing or empty, skipped"); return None
        recs = [json.loads(l) for l in f.open()]
        if len(recs) != cfg["n"] or len({r["id"] for r in recs}) != cfg["n"]: print(f"\n=== {name}: {len(recs)} records, expected {cfg['n']} with distinct ids; not analysed"); return None
        docs = {d["id"]: d for d in cfg["docs"]()}
        if set(docs) != {r["id"] for r in recs}: print(f"\n=== {name}: record ids are not the loader's; not analysed"); return None
    for r in recs:
        d = docs[r["id"]]; _, gold = tokens_and_gold(tok, d["text"], d["spans"]); assert gold == r["gold"], f"rebuilt gold differs from the record: {r['id']}"; r["_text"] = d["text"]; r["_spans"] = d["spans"]
    return recs


def bal(x): return (x[:, :, 1].sum(0) / np.maximum(1, x[:, :, 0].sum(0))).mean()
def acc(x): return x[:, :, 1].sum() / x[:, :, 0].sum()
def sp_acc(x, s): return x[:, s, 1].sum() / max(1, x[:, s, 0].sum())
def contrib(xa, xb): return (0.5 * (xb[:, :, 1] - xa[:, :, 1]) / xa[:, :, 0].sum(0)[None]).sum(1)


def analyse(name, recs):
    cfg = SETS[name]; nm = cfg["names"]; L = np.asarray(cfg["L"]); gm = cfg["margin"]; nd = len(recs); keys = ("K", *ARMS)
    out = {k: dict(t16=[], t4=[], enc=[], npred=0, runs={}) for k in keys}; ev = {k: [[], []] for k in ARMS}; aucs = {}; skipped = 0; ntok = 0; mae = {k: [] for k in (*ARMS, "K", "A split", "B split", "C split")}; mism = 0
    for di, r in enumerate(recs):
        g = np.asarray(r["gold"]); T = len(g); ntok += T; assert set(np.unique(g)) <= {0, 1}
        for k in ("M6", "R8"): assert np.asarray(r[k]).shape == (T, 2), f"{r['id']}: reader {k} is not one row of two numbers per token"
        inp, odds = inputs(r, name); labs = {"K": np.full(T, cfg["common"])}; tb = boundaries(g); runs = list(zip([0] + tb, tb + [T]))
        for k in ARMS:
            labs[k] = np.asarray(settled_labels(np.exp(inp[k]), np.arange(1, T + 1), L)); assert len(labs[k]) == T; gap = inp[k][:, 1] - inp[k][:, 0]
            for s in (0, 1): ev[k][s].append((gap if s == 1 else -gap)[g == s])
        for k, lab in labs.items():
            o = out[k]; o["t16"].append(segment_table(g, lab, di)); o["t4"].append(segment_table(g, lab, di, k=4)); o["npred"] += len(boundaries(lab)); o["enc"].append([[(g == s).sum(), ((lab == g) & (g == s)).sum()] for s in (0, 1)])
            for a, b in runs:
                c = o["runs"].setdefault((int(g[a]), next(i for i, (lo, hi) in enumerate(BINS) if lo <= b - a <= hi)), [0, 0, 0]); c[0] += int(np.bincount(lab[a:b], minlength=2).argmax() == g[a]); c[1] += 1; c[2] += int((lab[a:b] == g[a:b]).sum())
        a_ = {k: auc(v, g == 1) for k, v in odds.items()}
        if a_["M6"] is None: skipped += 1
        else:
            for k, v in a_.items(): aucs.setdefault(k, []).append(v)
        if name == "semeval_c":
            wp, nw = word_positions(r["_text"], T); true_k = r["_text"][:r["_spans"][1][0]].count(" "); mism += int(wp[int(np.argmax(g == 1))] != true_k)
            for k, lab in labs.items():
                first = int(wp[np.argmax(lab == 1)]) if (lab == 1).any() else nw; mae[k].append(abs(first - true_k))
                if k != "K":
                    cost = np.r_[0, np.cumsum(lab == 1)] + ((lab == 0).sum() - np.r_[0, np.cumsum(lab == 0)]); b = int(np.argmin(cost)); mae[f"{k} split"].append(abs((int(wp[b]) if b < T else nw) - true_k))
    for o in out.values():
        o["t16"] = np.concatenate(o["t16"]); o["t4"] = np.concatenate(o["t4"]); o["enc"] = np.asarray(o["enc"], float)
    E = {k: out[k]["enc"] for k in out}; idx = np.random.default_rng(0).integers(0, nd, size=(10000, nd)); iv = lambda f: ci(np.array([f(ix) for ix in idx]))
    tg = lambda k: out[k]["t4"] if gm == 4 else out[k]["t16"]; n_true = int(out["A"]["t16"][:, 3].sum()); m_tol = max(1, int(round(0.05 * n_true)))
    note = "" if DRY or ntok == cfg["tokens"] else f"  ** DIFFERS FROM THE DECLARED {cfg['tokens']} tokens **"
    print(f"\n=== {name}: {nd} documents, {ntok} tokens ({int(E['A'][:, 0, 0].sum())} {nm[0]}'s, {int(E['A'][:, 1, 0].sum())} {nm[1]}'s), {len(out['A']['t16'])} true runs, {n_true} true changes; guards at {gm} tokens, tolerance m = {m_tol}{note}")
    for k in keys:
        label = f"always {nm[cfg['common']]}" if k == "K" else ARMS[k]; t16, t4 = out[k]["t16"], out[k]["t4"]; fp = int(tg(k)[:, 5].sum()); hit = int(tg(k)[:, 4].sum())
        print(f"  ({k}) {label:26s} measure {bal(E[k]):.3f} ({nm[0]}'s tokens {sp_acc(E[k], 0):.3f}, {nm[1]}'s {sp_acc(E[k], 1):.3f}); token accuracy {acc(E[k]):.3f}; changes found within 16: {int(t16[:, 4].sum())}/{n_true}, within 4: {int(t4[:, 4].sum())}; "
              f"predicted changes {out[k]['npred']}, of which matching no true change within {gm}: {fp} ({1000 * fp / ntok:.1f} per 1,000 tokens; share matching {hit / max(1, out[k]['npred']):.2f})")

    def on_measure(a, b):
        d = bal(E[b]) - bal(E[a]); lo, hi = iv(lambda ix: bal(E[b][ix]) - bal(E[a][ix])); c = contrib(E[a], E[b]); assert abs(c.sum() - d) < 1e-9
        return d, lo, hi, signflip_p(c), int((c > 0).sum()), int((c < 0).sum())

    def detail(a, b):
        for s in (0, 1):
            lo, hi = iv(lambda ix: sp_acc(E[b][ix], s) - sp_acc(E[a][ix], s)); print(f"     {nm[s]}'s tokens right {sp_acc(E[a], s):.3f} -> {sp_acc(E[b], s):.3f}, difference {sp_acc(E[b], s) - sp_acc(E[a], s):+.3f}, by document [{lo:+.3f}, {hi:+.3f}]")
        lo, hi = iv(lambda ix: acc(E[b][ix]) - acc(E[a][ix])); print(f"     token accuracy {acc(E[a]):.3f} -> {acc(E[b]):.3f}, difference {acc(E[b]) - acc(E[a]):+.3f}, by document [{lo:+.3f}, {hi:+.3f}]")

    d, lo, hi, p, up, down = on_measure("A", "B")
    print(f"  PRIMARY: (B) {ARMS['B']} against (A) {ARMS['A']}, on the measure")
    print(f"     {bal(E['A']):.3f} -> {bal(E['B']):.3f}, difference {d:+.3f}; by document [{lo:+.3f}, {hi:+.3f}], sign-flip p {p:.4f}, documents better/worse {up}/{down}")
    detail("A", "B"); pa, pb = int(tg("A")[:, 4].sum()), int(tg("B")[:, 4].sum()); fa, fb = int(tg("A")[:, 5].sum()), int(tg("B")[:, 5].sum()); g1 = pb >= pa - m_tol; ref_switches = out["A"]["npred"] > m_tol; g2 = (fb <= fa + m_tol) if ref_switches else None
    print(f"     G1, changes found within {gm}: {pa} -> {pb}, tolerance {m_tol}: {'holds' if g1 else 'FAILS'}.  G2, predicted changes matching no true change within {gm}: {fa} -> {fb}: " + ("not applied, (A) makes " + str(out['A']['npred']) + " predicted changes in the whole set" if g2 is None else ("holds" if g2 else "FAILS")))
    for k in ARMS:
        lo_, hi_ = iv(lambda ix: bal(E[k][ix])); print(f"  reading R0, ({k}) does better than a constant answer: measure {bal(E[k]):.3f}, by document [{lo_:.3f}, {hi_:.3f}]: {'supported' if lo_ > 0.5 else 'not supported'}")
    for k in ARMS:
        lo_, hi_ = iv(lambda ix: acc(E[k][ix]) - acc(E['K'][ix])); print(f"  reading R1, ({k}) beats always answering {nm[cfg['common']]} on token accuracy: {acc(E[k]):.3f} against {acc(E['K']):.3f}, difference {acc(E[k]) - acc(E['K']):+.3f}, by document [{lo_:+.3f}, {hi_:+.3f}]: {'supported' if lo_ > 0 else 'not supported'}")
    d5, lo5, hi5, p5, up5, dn5 = on_measure("B", "C"); print(f"  reading R5, (C) adds to (B) on the measure: {bal(E['B']):.3f} -> {bal(E['C']):.3f}, difference {d5:+.3f}, by document [{lo5:+.3f}, {hi5:+.3f}] (sign-flip p {p5:.4f}, documents better/worse {up5}/{dn5}): {'supported' if lo5 > 0 else 'not supported'}")
    detail("B", "C")
    na = len(aucs.get("M6", [])); ia = np.random.default_rng(0).integers(0, max(1, na), size=(10000, max(1, na)))
    for k, v in aucs.items():
        v = np.asarray(v); lo_, hi_ = ci(v[ia].mean(1)); print(f"  reading R6, {k} carries information about the state: mean area under the curve over {na} documents {v.mean():.3f}, by document [{lo_:.3f}, {hi_:.3f}] ({skipped} documents with one state left out): {'supported' if lo_ > 0.5 else 'not supported'}")
    if name == "semeval_c":
        print(f"  reading R7 (descriptive), mean absolute error in words placing the first machine word; {nd} texts; first machine token's word equals the label in {nd - mism} of {nd} texts")
        for k, v in mae.items():
            v = np.asarray(v, float); lo_, hi_ = ci(v[idx].mean(1)); label = "always model (change at word 0)" if k == "K" else (f"({k}) first word labelled model" if len(k) == 1 else f"({k[0]}) best single split of its labels")
            print(f"     {label:36s} {v.mean():7.2f} words, by document [{lo_:.2f}, {hi_:.2f}]; median {np.median(v):.0f}" + ("" if k == "K" or len(k) > 1 else f"; texts never labelled model {int(sum((np.asarray(settled_labels(np.exp(inputs(r, name)[0][k]), np.arange(1, len(r['gold']) + 1), L)) == 1).sum() == 0 for r in recs))}"))
    print("  reading R2, by true run length (descriptive): tokens labelled right · runs with the right majority label · opening change found within 16 (within 4)")
    t0 = out["A"]["t16"]; first = np.r_[True, t0[1:, 0] != t0[:-1, 0]]; sp = np.empty(len(t0), int); cur = 0
    for i in range(len(t0)):
        cur = int(recs[int(t0[i, 0])]["gold"][0]) if first[i] else 1 - cur; sp[i] = cur
    for s in (0, 1):
        for bi, (lo_, hi_) in enumerate(BINS):
            sel = (sp == s) & (t0[:, 1] >= lo_) & (t0[:, 1] <= hi_); n_runs, n_tok = int(sel.sum()), int(t0[sel, 1].sum()); op = sel & (t0[:, 3] == 1); cells = []
            if n_runs == 0: continue
            for k in keys:
                t, t4 = out[k]["t16"], out[k]["t4"]; rk = out[k]["runs"].get((s, bi), [0, 0, 0]); assert rk[1] == n_runs and rk[2] == int(t[sel, 2].sum())
                cells.append(f"({k}) {t[sel, 2].sum() / max(1, n_tok):.2f} · {rk[0]}/{rk[1]} · {int(t[op, 4].sum())}/{int(op.sum())} ({int(t4[op, 4].sum())})")
            print(f"    {nm[s]:10s} runs of {lo_}-{hi_ if hi_ < 10 ** 8 else '...'} tokens: {n_runs} runs, {n_tok} tokens:  " + "   ".join(cells))
    print("  secondary, evidence for the true state per token under each decode's input: " + "; ".join(f"({k}) {nm[0]}'s tokens {np.concatenate(ev[k][0]).mean():+.3f}, {nm[1]}'s {np.concatenate(ev[k][1]).mean():+.3f}" for k in ARMS))
    return dict(p=p, eff=d, g1=g1, g2=g2, contrib=contrib(E["A"], E["B"]) * nd)


results = {}
if DRY: print("DRY RUN: tuning records with the frozen leans (computed from these same records), not the declared sets")
for name in SETS:
    recs = load(name)
    if recs is not None: results[name] = analyse(name, recs)

print(f"\n=== primary family: (B) against (A) on the measure, Holm at 5% across the declared {FAMILY} sets; {len(results)} present")
order = sorted(results, key=lambda n: results[n]["p"]); alive = True
for rank, name in enumerate(order):
    r = results[name]
    if len(results) == FAMILY:
        thr = 0.05 / (FAMILY - rank); ok = alive and r["p"] <= thr; alive = ok; state = "established" if ok else "not established"
    else:
        thr = 0.05 / FAMILY; ok = r["p"] <= thr; state = "established whatever the other set gives" if ok else ("not established" if r["p"] > 0.05 else "open until the family is complete")
    if ok:
        fails = [n for n, h in (("G1 changes found", r["g1"]), ("G2 false changes", r["g2"])) if h is False]
        state += ": " + ("worse" if r["eff"] < 0 else ("improvement" if not fails else "trade: " + ", ".join(fails))) + ("" if r["g2"] is not None else " (G2 not applied: the reference never switches)")
    print(f"  {name:10s} effect {r['eff']:+.3f}  p {r['p']:.4f}  threshold {thr:.4f}  {state}")

if DRY:
    rng = np.random.default_rng(0); signs = rng.choice([-1.0, 1.0], size=(2000, 256))
    for name, r in results.items():
        c = r["contrib"]; c0 = c - c.mean(); nn = SETS[name]["n"]
        def power(eff, alpha, B=3000):
            D = (c0 + eff)[rng.integers(0, len(c0), size=(B, nn))]; p = (np.abs(D @ signs[:, :nn].T) >= np.abs(D.sum(1))[:, None] - 1e-9).mean(1); return float(np.mean((p <= alpha) & (D.sum(1) > 0)))
        mde = lambda alpha: next((e for e in np.arange(0.002, 0.3001, 0.002) if power(e, alpha) >= 0.8), float("nan"))
        print(f"  SIZING {name}: {len(c)} tuning documents, (B) minus (A) {c.mean():+.4f}, SD of per-document contributions {c.std(ddof=1):.4f}; at {nn} documents the smallest effect with 80% power is {mde(0.05):.3f} at p <= 0.05 and {mde(0.025):.3f} at p <= 0.025; half-width of a 95% interval about {1.96 * c.std(ddof=1) / np.sqrt(nn):.3f}; power at the tuning effect {power(c.mean(), 0.025):.2f} at p <= 0.025")
