"""Question phrasing, confirmation on unread doctor-patient encounters: analysis fixed before any record is read
(2026-11-30). Run declared in experiments/confirm_phrasing.py, commit 3b6af8d. When this was first written
experiments/runs/confirm_phrasing/records.jsonl had 0 bytes; no record was opened at any point, only the directory listing.
Documents: ACI-Bench train encounters 41-67, the 27 two-speaker ones, turns joined with one space (declared: 35,095
tokens), never read by any run. Three readers stepped together, one answer per token:
  P0  the tool's current question
  P3  "Which option applies to the words at the very end of the record?"
  P6  the last 8 tokens quoted after the record, "Which option do these most recent words belong to?"
Labels: each row of log-probabilities exponentiated and normalised, then head_of_state.settle.settled_labels with the
per-state mean run lengths 32.6 / 13.4 (doctor / patient, measured on train 1-40). Decode code pinned as git blobs:
settle.py 0ec37606, reader.py 2f8cf40b; run script confirm_phrasing.py 9c6bf4bb.

MEASURE. The mean of the two speakers' accuracies: tokens labelled right on the doctor's tokens and on the patient's
  tokens, each pooled over encounters, then averaged. Unlike token accuracy it does not rise when a reader simply answers
  "doctor" more often (k10: guide B gained 2.9 points of token accuracy and 1.2 of this, the patient's tokens falling).

PRIMARY, one two-sided test at 5%: P6 against P0 on that measure.
  Test: sign-flip on per-encounter contributions to the difference (each encounter's difference in right tokens per
  speaker, divided by that speaker's total tokens in the set, halved and summed over the two speakers; these sum to the
  difference in the measure); 20,000 random sign patterns with seed 0, exact when at most 16 encounters differ.
  Interval: 95% by resampling encounters (10,000 resamples, seed 0), the measure recomputed in each resample.
  Analysed only when the file holds exactly 27 records with distinct ids, the ids are those of
  aci_bench.load(split="train", n=67, joiner=" ")[40:], and each record's gold equals the gold rebuilt from the document.

GUARDS against P0. m = max(1, round(0.05 x true changes)), as in k5-k10.
  G1: P6 finds at least (P0 - m) true changes within 16 tokens. G2: P6 makes at most (P0 + m) predicted changes that
  match no true change within 16. GS: on neither speaker's tokens is P6's pooled accuracy more than 0.010 below P0's
  (the tolerance is mine: it lets through the noise of a speaker whose accuracy is truly unchanged about four times in
  five at this size, and would have stopped guide B, whose patient accuracy fell 0.031).
  VERDICT: P6 is an improvement only if the test is established with a positive effect and G1, G2 and GS all hold;
  established with a guard failing is a trade; established with a negative effect is worse. The working session adopts
  P6 in the tool only on "improvement".

WHAT 27 ENCOUNTERS CAN DETECT (computed by this script's dry mode before any record of this run existed).
  Effect seen on tuning: P6 minus P0 = +0.055 on the measure, on 3 encounters (test1 31-33). P3 and P6 were the best
  two of six alternative phrasings tried on those 3 encounters, so that figure is expected to shrink a good deal.
  Spread: no pair of phrasings exists on enough read encounters, so the two arms of the guide confirmation (the 19
  ACI valid encounters, no guide against guide B, already read and scored by k10) stand in. With their per-encounter
  spread, at 27 encounters the smallest true effect with 80% power at p <= 0.05 is about 0.018 and a 95% interval is
  about +-0.011. So a true gain of 2 points or more should be established; one of 1 point would be missed more often
  than not, and "not established" must not be read as "no difference".

PRE-STATED READINGS, outside the primary; each is supported only when its by-encounter 95% interval lies above zero.
  R1 "the tool beats always answering doctor" on token accuracy, for P0 and for P6 separately.
  R4 "P6 labels short patient runs better than P0": tokens labelled right inside true patient runs of 1-8 tokens,
     pooled, P6 minus P0. (The owner's requirement is that short runs be handled; in k10 both arms labelled under half
     of these tokens right.)
  R5 "P6 is better than P3" on the measure.
  R2 by true run length, descriptive, no test: runs binned 1-4, 5-8, 9-16, 17-32, 33+ tokens, per speaker and reader:
     tokens labelled right, runs with the right majority label, the run's opening change found within 16 and within 4.

SECONDARY, reported only: P3 against P0 on the measure (same test and interval, no verdict); token accuracy and its
  differences; each speaker's accuracy difference with its interval; McNemar on changes found; predicted changes; tokens
  against the declared total; and per reader the evidence each answer carries for the true speaker (mean of log P(true)
  - log P(other) per token) against what the transition table requires before the best path marks a run of n tokens:
  (n+1) log p_ii - log p_ij - (n-1) log p_jj - log p_ji (m3_evidence_per_token.py; in k10, 974 of 977 runs that carried
  enough were labelled).
Read-only; CPU; run from the repository root. usage: k11_confirm_phrasing.py [dry]
  (dry: the 3 read tuning encounters from experiments/runs/phrasing_study/aci.jsonl, then the sizing above from
  experiments/runs/confirm_guide/valid.jsonl with N standing in for P0 and G for P6.)"""
import json, subprocess, sys
from math import comb
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, "experiments")
import aci_bench
from head_of_state.settle import settled_labels
from slib import segment_table, stats, ci, signflip_p, boundaries

DRY = len(sys.argv) > 1 and sys.argv[1] == "dry"
EXPECT = 27; DECLARED_TOKENS = 35095; LENGTHS = np.array([32.6, 13.4]); TOL_S = 0.010
NAMES = {"D": "always doctor", "P0": "current question", "P3": "'the very end'", "P6": "last 8 tokens quoted"}; ARMS = ("P0", "P3", "P6")
BINS = [(1, 4), (5, 8), (9, 16), (17, 32), (33, 10 ** 9)]; SPEAKERS = list(aci_bench.STATES); assert SPEAKERS == ["doctor", "patient"]
PINNED = {"src/head_of_state/settle.py": "0ec37606", "src/head_of_state/reader.py": "2f8cf40b", "experiments/confirm_phrasing.py": "9c6bf4bb"}
A = np.array([[1 - 1 / LENGTHS[0], 1 / LENGTHS[0]], [1 / LENGTHS[1], 1 - 1 / LENGTHS[1]]])
for f, h in PINNED.items():
    got = subprocess.run(["git", "hash-object", f], capture_output=True, text=True).stdout.strip()[:8]
    print(f"code {f}: git blob {got}" + ("" if got == h else f"  ** DIFFERS FROM THE PINNED {h} **"))


def mcnemar_p(b01, b10):
    b01, b10 = int(b01), int(b10); n = b01 + b10
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, min(b01, b10) + 1)) / 2 ** n) if n else 1.0


def need(n, i, j):
    return (n + 1) * np.log(A[i, i]) - np.log(A[i, j]) - (n - 1) * np.log(A[j, j]) - np.log(A[j, i])


def decode(rows):
    p = np.exp(np.asarray(rows, float)); p /= p.sum(1, keepdims=True); return np.asarray(settled_labels(p, np.arange(1, len(p) + 1), LENGTHS))


def load():
    f = Path("experiments/runs/confirm_phrasing/records.jsonl")
    if not f.exists() or f.stat().st_size == 0: sys.exit("records.jsonl missing or empty; nothing analysed")
    recs = [json.loads(l) for l in f.open()]
    if len(recs) != EXPECT or len({r["id"] for r in recs}) != EXPECT: sys.exit(f"{len(recs)} records, expected {EXPECT} with distinct ids; not analysed")
    import joined_documents as jd
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer(); docs = {d["id"]: d for d in aci_bench.load(split="train", n=67, joiner=" ")[40:]}
    if set(docs) != {r["id"] for r in recs}: sys.exit("record ids are not those of the declared documents; not analysed")
    for r in recs:
        _, gold = tokens_and_gold(tok, docs[r["id"]]["text"], docs[r["id"]]["spans"]); assert gold == r["gold"], f"rebuilt gold differs from the record: {r['id']}"
    return recs


def collect(recs, arms):
    """per arm: segment tables (within 16 and within 4), per-encounter [speaker, (tokens, right)], short-run counts, run and evidence tallies"""
    out = {k: dict(t16=[], t4=[], enc=[], short=[], npred=0, runs={}) for k in ("D", *arms)}; ev = {k: dict(gap=[[], []], enough=np.zeros((2, 4))) for k in arms}; ntok = 0
    for di, r in enumerate(recs):
        g = np.asarray(r["gold"]); T = len(g); ntok += T; assert set(np.unique(g)) <= {0, 1}; tb = boundaries(g); runs = list(zip([0] + tb, tb + [T]))
        short = np.zeros(T, bool)
        for a, b in runs:
            if b - a <= 8: short[a:b] = True
        labs = {"D": np.zeros(T, int)}
        for k in arms:
            assert np.asarray(r[k]).shape == (T, 2), f"{r['id']}: reader {k} is not one row of two numbers per token"; labs[k] = decode(r[k]); assert len(labs[k]) == T
        for k, lab in labs.items():
            o = out[k]; o["t16"].append(segment_table(g, lab, di)); o["t4"].append(segment_table(g, lab, di, k=4)); o["npred"] += len(boundaries(lab))
            o["enc"].append([[(g == s).sum(), ((lab == g) & (g == s)).sum()] for s in (0, 1)]); o["short"].append([[((g == s) & short).sum(), ((lab == g) & (g == s) & short).sum()] for s in (0, 1)])
            for a, b in runs:
                c = o["runs"].setdefault((int(g[a]), next(i for i, (lo, hi) in enumerate(BINS) if lo <= b - a <= hi)), [0, 0, 0]); c[0] += int(np.bincount(lab[a:b], minlength=2).argmax() == g[a]); c[1] += 1; c[2] += int((lab[a:b] == g[a:b]).sum())
        for k in arms:
            lp = np.asarray(r[k], float); gap = lp[:, 1] - lp[:, 0]
            for s in (0, 1): ev[k]["gap"][s].append((gap if s == 1 else -gap)[g == s])
            for a, b in runs:
                s = int(g[a]); has = (gap[a:b].sum() if s == 1 else -gap[a:b].sum()) > need(b - a, 1 - s, s); marked = np.bincount(labs[k][a:b], minlength=2).argmax() == s
                ev[k]["enough"][s] += [1, int(has), int(marked), int(has and marked)]
    for o in out.values():
        o["t16"] = np.concatenate(o["t16"]); o["t4"] = np.concatenate(o["t4"]); o["enc"] = np.asarray(o["enc"], float); o["short"] = np.asarray(o["short"], float)
    return out, ev, ntok


def bal(x): return (x[:, :, 1].sum(0) / np.maximum(1, x[:, :, 0].sum(0))).mean()
def acc(x): return x[:, :, 1].sum() / x[:, :, 0].sum()
def sp_acc(x, s): return x[:, s, 1].sum() / max(1, x[:, s, 0].sum())
def contrib(xa, xb): return (0.5 * (xb[:, :, 1] - xa[:, :, 1]) / xa[:, :, 0].sum(0)[None]).sum(1)


def analyse(recs, arms, ref, cand, third):
    out, ev, ntok = collect(recs, arms); nd = len(recs); E = {k: out[k]["enc"] for k in out}; idx = np.random.default_rng(0).integers(0, nd, size=(10000, nd))
    n_true = int(out[ref]["t16"][:, 3].sum()); m_tol = max(1, int(round(0.05 * n_true))); note = "" if DRY or ntok == DECLARED_TOKENS else f"  ** DIFFERS FROM THE DECLARED {DECLARED_TOKENS} tokens **"
    print(f"\n=== {nd} encounters, {len(out[ref]['t16'])} true runs, {ntok} tokens ({int(E[ref][:, 0, 0].sum())} doctor's, {int(E[ref][:, 1, 0].sum())} patient's), {n_true} true changes; guard tolerance m = {m_tol}{note}")
    for k in out:
        st = stats(out[k]["t16"]); print(f"  ({k:2s}) {NAMES[k]:21s} mean of the two speakers' accuracies {bal(E[k]):.3f} (doctor's tokens {sp_acc(E[k], 0):.3f}, patient's {sp_acc(E[k], 1):.3f}); token accuracy {acc(E[k]):.3f}; "
                                              f"changes found within 16: {int(st['placed'])}/{int(st['true'])} (within 4: {int(out[k]['t4'][:, 4].sum())}); false changes {int(out[k]['t16'][:, 5].sum())} ({st['false_per_1k']:.1f} per 1,000); predicted changes {out[k]['npred']}")
    iv = lambda f: ci(np.array([f(ix) for ix in idx]))

    def on_measure(a, b):
        d = bal(E[b]) - bal(E[a]); lo, hi = iv(lambda ix: bal(E[b][ix]) - bal(E[a][ix])); c = contrib(E[a], E[b]); assert abs(c.sum() - d) < 1e-9
        return d, lo, hi, signflip_p(c), int((c > 0).sum()), int((c < 0).sum())

    def detail(a, b):
        for s in (0, 1):
            lo, hi = iv(lambda ix: sp_acc(E[b][ix], s) - sp_acc(E[a][ix], s)); print(f"     {SPEAKERS[s]}'s tokens right {sp_acc(E[a], s):.3f} -> {sp_acc(E[b], s):.3f}, difference {sp_acc(E[b], s) - sp_acc(E[a], s):+.3f}, by encounter [{lo:+.3f}, {hi:+.3f}]")
        dt = E[b][:, :, 1].sum(1) - E[a][:, :, 1].sum(1); lo, hi = iv(lambda ix: acc(E[b][ix]) - acc(E[a][ix])); print(f"     token accuracy {acc(E[a]):.3f} -> {acc(E[b]):.3f}, difference {acc(E[b]) - acc(E[a]):+.3f}, by encounter [{lo:+.3f}, {hi:+.3f}], sign-flip p {signflip_p(dt):.4f}")
        ta, tb_ = out[a]["t16"], out[b]["t16"]; sw = ta[:, 3] == 1; g01 = ((ta[sw, 4] == 0) & (tb_[sw, 4] == 1)).sum(); g10 = ((ta[sw, 4] == 1) & (tb_[sw, 4] == 0)).sum()
        pa, pb = int(ta[:, 4].sum()), int(tb_[:, 4].sum()); fa, fb = int(ta[:, 5].sum()), int(tb_[:, 5].sum()); g1, g2 = pb >= pa - m_tol, fb <= fa + m_tol
        print(f"     changes found within 16: {pa} -> {pb} of {n_true} (gained {g01}, lost {g10}; McNemar p {mcnemar_p(g01, g10):.3f}); G1 with tolerance {m_tol}: {'holds' if g1 else 'FAILS'}; zero-tolerance: {'holds' if pb >= pa else 'fails'}")
        print(f"     false changes: {fa} -> {fb} ({1000 * fa / ntok:.1f} -> {1000 * fb / ntok:.1f} per 1,000); G2 with tolerance {m_tol}: {'holds' if g2 else 'FAILS'}; zero-tolerance: {'holds' if fb <= fa else 'fails'}")
        drops = [sp_acc(E[a], s) - sp_acc(E[b], s) for s in (0, 1)]; gs = max(drops) <= TOL_S
        print(f"     GS, neither speaker's accuracy more than {TOL_S:.3f} lower: {'holds' if gs else 'FAILS (' + ', '.join(SPEAKERS[s] for s in (0, 1) if drops[s] > TOL_S) + ')'}; zero-tolerance: {'holds' if max(drops) <= 0 else 'fails'}")
        return g1, g2, gs

    d, lo, hi, p, up, down = on_measure(ref, cand)
    print(f"  PRIMARY: {NAMES[cand]} ({cand}) against {NAMES[ref]} ({ref}), mean of the two speakers' accuracies")
    print(f"     {bal(E[ref]):.3f} -> {bal(E[cand]):.3f}, difference {d:+.3f}; by encounter [{lo:+.3f}, {hi:+.3f}], sign-flip p {p:.4f}, encounters better/worse {up}/{down}")
    g1, g2, gs = detail(ref, cand); ok = p <= 0.05
    verdict = "not established" if not ok else "established: " + ("worse" if d < 0 else ("improvement" if (g1 and g2 and gs) else "trade: " + ", ".join(n for n, h in (("G1 changes found", g1), ("G2 false changes", g2), ("GS a speaker's accuracy", gs)) if not h)))
    print(f"     PRIMARY VERDICT at 5%: effect {d:+.3f}, p {p:.4f}: {verdict}")
    for k in (ref, cand):
        lo_, hi_ = iv(lambda ix: acc(E[k][ix]) - acc(E['D'][ix])); print(f"  reading R1, {NAMES[k]} ({k}) beats always answering doctor on token accuracy: {acc(E[k]) - acc(E['D']):+.3f}, by encounter [{lo_:+.3f}, {hi_:+.3f}]: {'supported' if lo_ > 0 else 'not supported'}")
    S = {k: out[k]["short"] for k in out}
    for s in (1, 0):
        f = lambda x: x[:, s, 1].sum() / max(1, x[:, s, 0].sum()); lo_, hi_ = iv(lambda ix: f(S[cand][ix]) - f(S[ref][ix]))
        tag = f"reading R4, {cand} labels short patient runs better than {ref}" if s == 1 else "(reported beside R4) the same for the doctor's short runs"
        print(f"  {tag}: tokens right inside true {SPEAKERS[s]} runs of 1-8 tokens ({int(S[ref][:, s, 0].sum())} tokens) {f(S[ref]):.3f} -> {f(S[cand]):.3f}, difference {f(S[cand]) - f(S[ref]):+.3f}, by encounter [{lo_:+.3f}, {hi_:+.3f}]" + (f": {'supported' if lo_ > 0 else 'not supported'}" if s == 1 else ""))
    if third:
        d5, lo5, hi5, p5, up5, dn5 = on_measure(third, cand); print(f"  reading R5, {cand} is better than {third} on the measure: {d5:+.3f}, by encounter [{lo5:+.3f}, {hi5:+.3f}] (sign-flip p {p5:.4f}, encounters better/worse {up5}/{dn5}): {'supported' if lo5 > 0 else 'not supported'}")
        d3, lo3, hi3, p3, up3, dn3 = on_measure(ref, third); print(f"  secondary: {NAMES[third]} ({third}) against {NAMES[ref]} ({ref}) on the measure: {bal(E[ref]):.3f} -> {bal(E[third]):.3f}, difference {d3:+.3f}; by encounter [{lo3:+.3f}, {hi3:+.3f}], sign-flip p {p3:.4f}, encounters better/worse {up3}/{dn3}")
        detail(ref, third)
    print("\n  reading R2, by true run length (descriptive): tokens labelled right · runs with the right majority label · opening change found within 16 (within 4)")
    t0 = out[ref]["t16"]; first = np.r_[True, t0[1:, 0] != t0[:-1, 0]]; sp = np.empty(len(t0), int); cur = 0
    for i in range(len(t0)):
        cur = int(recs[int(t0[i, 0])]["gold"][0]) if first[i] else 1 - cur; sp[i] = cur          # true runs alternate within an encounter
    for s in (0, 1):
        for bi, (lo_, hi_) in enumerate(BINS):
            sel = (sp == s) & (t0[:, 1] >= lo_) & (t0[:, 1] <= hi_); n_runs, n_tok = int(sel.sum()), int(t0[sel, 1].sum()); op = sel & (t0[:, 3] == 1); cells = []
            for k in out:
                t, t4 = out[k]["t16"], out[k]["t4"]; rk = out[k]["runs"].get((s, bi), [0, 0, 0]); assert rk[1] == n_runs and rk[2] == int(t[sel, 2].sum())
                cells.append(f"({k}) {t[sel, 2].sum() / max(1, n_tok):.2f} · {rk[0]}/{rk[1]} · {int(t[op, 4].sum())}/{int(op.sum())} ({int(t4[op, 4].sum())})")
            print(f"    {SPEAKERS[s]:7s} runs of {lo_}-{hi_ if hi_ < 10 ** 8 else '...'} tokens: {n_runs} runs, {n_tok} tokens:  " + "   ".join(cells))
    print("\n  secondary, evidence for the true speaker carried by each answer (log P(true) - log P(other), mean per token), and runs whose summed evidence exceeds what the transition table requires:")
    print(f"    required for a patient run inside doctor: {need(1, 0, 1):.2f} for 1 token, {need(4, 0, 1):.2f} for 4 ({need(4, 0, 1) / 4:.2f} per token), {need(8, 0, 1):.2f} for 8 ({need(8, 0, 1) / 8:.2f} per token), {need(13, 0, 1):.2f} for 13 ({need(13, 0, 1) / 13:.2f} per token); for a doctor run inside patient: {need(4, 1, 0):.2f} for 4, {need(8, 1, 0):.2f} for 8, {need(33, 1, 0):.2f} for 33")
    for k in arms:
        e = ev[k]; print(f"    ({k}) {NAMES[k]:21s} " + "; ".join(f"{SPEAKERS[s]}'s tokens {np.concatenate(e['gap'][s]).mean():+.3f} per token, runs with enough evidence {int(e['enough'][s, 1])}/{int(e['enough'][s, 0])}, runs labelled {int(e['enough'][s, 2])}, both {int(e['enough'][s, 3])}" for s in (0, 1)))
    return E


if DRY:
    print("DRY RUN 1: the 3 read tuning encounters (test1 31-33), not the declared set")
    analyse([json.loads(l) for l in open("experiments/runs/phrasing_study/aci.jsonl")], ARMS, "P0", "P6", "P3")
    print("\nDRY RUN 2 and SIZING: the 19 read encounters of the guide confirmation, N standing in for P0 and G for P6")
    NAMES.update({"N": "stand-in for P0", "G": "stand-in for P6"}); E = analyse([json.loads(l) for l in open("experiments/runs/confirm_guide/valid.jsonl")], ("N", "G"), "N", "G", None)
    c = contrib(E["N"], E["G"]) * len(c_ := E["N"]); rng = np.random.default_rng(0); signs = rng.choice([-1.0, 1.0], size=(2000, 64)); c0 = c - c.mean()   # per-encounter contributions scaled to "difference per encounter"
    def power(eff, nn=EXPECT, B=4000):
        D = (c0 + eff)[rng.integers(0, len(c0), size=(B, nn))]; p = (np.abs(D @ signs[:, :nn].T) >= np.abs(D.sum(1))[:, None] - 1e-9).mean(1); return float(np.mean((p <= 0.05) & (D.sum(1) > 0)))
    mde = next((e for e in np.arange(0.002, 0.2001, 0.002) if power(e) >= 0.8), float("nan")); sd = c.std(ddof=1)
    print(f"\n  SIZING: SD of per-encounter contributions to the difference in the measure {sd:.4f} (19 encounters); at {EXPECT} encounters the smallest effect with 80% power at p <= 0.05 is {mde:.3f}; power at 0.010: {power(0.010):.2f}, at 0.020: {power(0.020):.2f}, at 0.055: {power(0.055):.2f}; half-width of a 95% interval about {1.96 * sd / np.sqrt(EXPECT):.3f}")
    for s in (0, 1):
        ds = (E["G"][:, s, 1] - E["N"][:, s, 1]) / E["N"][:, s, 0].mean(); se = ds.std(ddof=1) / np.sqrt(EXPECT); from math import erf
        print(f"  SIZING, guard GS: SD of per-encounter differences in {SPEAKERS[s]}'s accuracy {ds.std(ddof=1):.4f}; standard error at {EXPECT} encounters {se:.4f}; a speaker whose accuracy is truly unchanged passes the {TOL_S:.3f} tolerance with probability {0.5 * (1 + erf(TOL_S / se / np.sqrt(2))):.2f}")
else:
    analyse(load(), ARMS, "P0", "P6", "P3")
