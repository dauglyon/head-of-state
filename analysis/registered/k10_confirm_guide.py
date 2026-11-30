"""Instructions in the cached prompt (guide B), confirmation on unread doctor-patient encounters: analysis fixed before
any record is read (2026-11-30). Declared in docs/TEST_SUITE.md, last paragraph, commit 5932a66. When this was first written
experiments/runs/confirm_guide/valid.jsonl had 0 bytes; when it was hashed the run had started and the file was growing.
No record was opened at any point, only the directory listing.
Documents: the 19 two-speaker encounters of the ACI-Bench valid split, turns joined with one space (declared: 23,969
tokens, 925 speaker changes). Labels from experiments/confirm_guide.py decodes(rec): Viterbi with the per-state mean run
lengths 32.6 / 13.4 on the per-token answers of (N) the reader with no guide and (G) the same reader with guide B before
the record. Decode code pinned as git blobs: confirm_guide.py c8447a5e, settle.py 0ec37606, reader.py 2f8cf40b.

PRIMARY, one two-sided test at 5%: token accuracy of (G) against (N).
  Test: sign-flip on per-encounter differences in correct tokens; exact when at most 16 encounters differ, otherwise
  20,000 random sign patterns with seed 0. Interval: 95% by resampling encounters (10,000 resamples, seed 0).
  Analysed only when the file holds exactly 19 records with distinct ids, the ids are those of
  confirm_guide.documents(), and each record's gold equals the gold rebuilt from the document.

GUARDS against (N), with the tolerance of k5, k7 and k9: m = max(1, round(0.05 x true changes)) (46 at 925 changes).
  G1: (G) finds at least (N - m) true changes within 16 tokens. G2: (G) makes at most (N + m) predicted changes that
  match no true change within 16. (G) is an improvement only if the test is established with a positive effect and both
  guards hold; established with a guard failing is a trade; established with a negative effect is worse.
  Zero-tolerance guards are printed beside them.

WHAT 19 ENCOUNTERS CAN DETECT (computed by this script's dry mode from the 8 tuning encounters, test1 31-38, before any
  record of this run existed; rough, because 8 encounters estimate the spread of per-encounter differences poorly).
  On tuning (G) minus (N) was +0.045 with a per-encounter SD of 0.044. Resampled to 19 encounters, the smallest true
  effect with 80% power at p <= 0.05 is about 0.030; power is about 0.99 at +0.045 and 0.61 at half of it; a 95%
  interval is about +-0.020. Guide B was the better of two guides tried on those 8 encounters (A scored 0.807), so the
  tuning gain is expected to shrink on new encounters; a true gain of 2 points would be missed about four times in
  ten, and "not established" must not be read as "no difference".

PRE-STATED READINGS, outside the primary:
  R1 "the tool beats always answering doctor": for (N) and for (G) separately, supported only when the by-encounter 95%
     interval of (arm minus always-doctor) token accuracy lies above zero.
  R3 "guide B's gain is more than a shift toward the commoner speaker". On tuning the guide raised the share of the
     doctor's tokens labelled right (0.799 -> 0.882) and lowered the patient's (0.746 -> 0.684); the mean of the two
     rose by 0.010 only, against +0.045 for token accuracy, which counts the doctor's 73% of tokens more. R3 is
     supported only when the by-encounter 95% interval of (G) minus (N) in the mean of the two speakers' accuracies
     (each pooled over encounters; 10,000 resamples of encounters, seed 0) lies above zero. If the primary is
     established and R3 is not supported, the gain is reported as "more tokens right by answering doctor more often",
     not as better recognition of the speaker.
  R2 changes found by run length, descriptive, no test. True runs binned by length 1-4, 5-8, 9-16, 17-32, 33+ tokens,
     per arm and per speaker: tokens labelled right, runs with the right majority label, and the run's opening change
     found within 16 and within 4 tokens.

SECONDARY, reported only: the same comparison by gold segment; per-encounter tests for changes found and false changes;
  McNemar on changes found; predicted changes; accuracy on each speaker's tokens; tokens and true changes against the
  declared totals; and per arm the evidence each answer carries for the true speaker (mean of log P(true) - log P(other)
  per token) against what the transition table requires before the best path marks a run:
  (n+1) log p_ii - log p_ij - (n-1) log p_jj - log p_ji summed over the run's n tokens (m3_evidence_per_token.py).
Read-only; CPU. usage: k10_confirm_guide.py [dry]
  (dry: stand-ins from the 8 read tuning encounters: N from experiments/runs/unit_words/aci.jsonl field q, G from
  experiments/runs/guide_variants/aci.jsonl field B; also prints the sizing above.)"""
import hashlib, json, subprocess, sys
from math import comb
from pathlib import Path
import numpy as np
from pathlib import Path as _P; _R = _P(__file__).resolve(); sys.path.insert(0, str(_R.parent)); sys.path.insert(0, str(_R.parents[2] / "experiments"))
import aci_bench
import confirm_guide as cg
from slib import segment_table, stats, boot, ci, signflip_p, boundaries

DRY = len(sys.argv) > 1 and sys.argv[1] == "dry"
EXPECT = 19; DECLARED = (23969, 925); NAMES = {"D": "always doctor", "N": "no guide", "G": "guide B"}; BINS = [(1, 4), (5, 8), (9, 16), (17, 32), (33, 10 ** 9)]
PINNED = {"experiments/confirm_guide.py": "c8447a5e", "src/head_of_state/settle.py": "0ec37606", "src/head_of_state/reader.py": "2f8cf40b"}
SPEAKERS = list(aci_bench.STATES); assert SPEAKERS == ["doctor", "patient"]
for f, h in PINNED.items():
    got = subprocess.run(["git", "hash-object", f], capture_output=True, text=True).stdout.strip()[:8]
    print(f"decode code {f}: git blob {got}" + ("" if got == h else f"  ** DIFFERS FROM THE PINNED {h} **"))


def mcnemar_p(b01, b10):
    b01, b10 = int(b01), int(b10); n = b01 + b10
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, min(b01, b10) + 1)) / 2 ** n) if n else 1.0


def load():
    if DRY:
        base = {r["id"]: r for r in map(json.loads, open("experiments/runs/unit_words/aci.jsonl"))}; out = []
        for r in map(json.loads, open("experiments/runs/guide_variants/aci.jsonl")):
            assert base[r["id"]]["gold"] == r["gold"]; out.append({"id": r["id"], "gold": r["gold"], "N": base[r["id"]]["q"], "G": r["B"]})
        return out
    f = cg.OUT / "valid.jsonl"
    if not f.exists() or f.stat().st_size == 0: sys.exit("valid.jsonl missing or empty; nothing analysed")
    recs = [json.loads(l) for l in f.open()]
    if len(recs) != EXPECT or len({r["id"] for r in recs}) != EXPECT: sys.exit(f"{len(recs)} records, expected {EXPECT} with distinct ids; not analysed")
    import joined_documents as jd
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer(); docs = {d["id"]: d for d in cg.documents()}
    if set(docs) != {r["id"] for r in recs}: sys.exit("record ids are not those of confirm_guide.documents(); not analysed")
    for r in recs:
        _, gold = tokens_and_gold(tok, docs[r["id"]]["text"], docs[r["id"]]["spans"]); assert gold == r["gold"], f"rebuilt gold differs from the record: {r['id']}"
    return recs


def need(n, A, i, j):
    return (n + 1) * np.log(A[i, i]) - np.log(A[i, j]) - (n - 1) * np.log(A[j, j]) - np.log(A[j, i])


if DRY: print("DRY RUN: stand-ins from the 8 read tuning encounters, not the declared set")
recs = load(); nd = len(recs); tabs = {k: [] for k in NAMES}; tabs4 = {k: [] for k in NAMES}; npred = {k: 0 for k in NAMES}; ntok = 0
by_sp = {k: np.zeros((2, 2)) for k in NAMES}; enc_sp = {k: [] for k in NAMES}; runs_ok = {k: {} for k in NAMES}; ev = {k: [[], []] for k in ("N", "G")}; enough = {k: np.zeros((2, 4)) for k in ("N", "G")}
Lg = cg.LENGTHS; A = np.array([[1 - 1 / Lg[0], 1 / Lg[0]], [1 / Lg[1], 1 - 1 / Lg[1]]])
for di, r in enumerate(recs):
    g = np.asarray(r["gold"]); T = len(g); ntok += T; assert set(np.unique(g)) <= {0, 1}
    for k in ("N", "G"): assert np.asarray(r[k]).shape == (T, 2), f"{r['id']}: arm {k} is not one row of two numbers per token"
    labs = dict(cg.decodes(r)); labs["D"] = np.zeros(T, int); tb = boundaries(g); runs = list(zip([0] + tb, tb + [T]))
    for k in NAMES:
        lab = np.asarray(labs[k]); assert len(lab) == T, f"label length differs for {r['id']}, arm {k}"
        tabs[k].append(segment_table(g, lab, di)); tabs4[k].append(segment_table(g, lab, di, k=4)); npred[k] += len(boundaries(lab))
        for s in (0, 1): by_sp[k][s] += [(g == s).sum(), ((lab == g) & (g == s)).sum()]
        enc_sp[k].append([[(g == s).sum(), ((lab == g) & (g == s)).sum()] for s in (0, 1)])
        for a, b in runs:
            key = (int(g[a]), next(i for i, (lo, hi) in enumerate(BINS) if lo <= b - a <= hi)); c = runs_ok[k].setdefault(key, [0, 0]); c[0] += int(np.bincount(lab[a:b], minlength=2).argmax() == g[a]); c[1] += 1
    for k in ("N", "G"):
        lp = np.asarray(r[k], float); gap = lp[:, 1] - lp[:, 0]; lab = np.asarray(labs[k])
        for s in (0, 1): ev[k][s].append((gap if s == 1 else -gap)[g == s])
        for a, b in runs:
            s = int(g[a]); has = (gap[a:b].sum() if s == 1 else -gap[a:b].sum()) > need(b - a, A, 1 - s, s); marked = np.bincount(lab[a:b], minlength=2).argmax() == s
            enough[k][s] += [1, int(has), int(marked), int(has and marked)]
tabs = {k: np.concatenate(v) for k, v in tabs.items()}; tabs4 = {k: np.concatenate(v) for k, v in tabs4.items()}; dd = np.unique(tabs["N"][:, 0])
per = {k: {c: np.array([t[t[:, 0] == d, c].sum() for d in dd]) for c in (1, 2, 4, 5)} for k, t in tabs.items()}
n_true = int(tabs["N"][:, 3].sum()); m_tol = max(1, int(round(0.05 * n_true)))
note = "" if DRY or (ntok, n_true) == DECLARED else f"  ** DIFFERS FROM THE DECLARED {DECLARED[0]} tokens and {DECLARED[1]} changes **"
print(f"\n=== {nd} encounters, {len(tabs['N'])} true runs, {ntok} tokens, {n_true} true changes; guard tolerance m = {m_tol}{note}")
for k in NAMES:
    st = stats(tabs[k]); print(f"  ({k}) {NAMES[k]:14s} accuracy {st['acc']:.3f}; changes found within 16: {int(st['placed'])}/{int(st['true'])} (within 4: {int(tabs4[k][:, 4].sum())}); false changes {int(tabs[k][:, 5].sum())} ({st['false_per_1k']:.1f} per 1,000); predicted changes {npred[k]}; "
                                   f"doctor's tokens right {by_sp[k][0, 1] / by_sp[k][0, 0]:.3f}, patient's {by_sp[k][1, 1] / by_sp[k][1, 0]:.3f}")


def compare(label, a, b, what):
    ta, tb_ = tabs[a], tabs[b]; sa, sb = stats(ta), stats(tb_)
    accd, _, fald = boot([ta, tb_], B=10000, unit="stream"); accs, _, _ = boot([ta, tb_], B=10000, unit="segment")
    da = accd[:, 1] - accd[:, 0]; df = fald[:, 1] - fald[:, 0]; dseg = accs[:, 1] - accs[:, 0]
    d_ok = per[b][2] - per[a][2]; d_pl = per[b][4] - per[a][4]; d_fs = per[b][5] - per[a][5]; p_acc = signflip_p(d_ok); eff = sb["acc"] - sa["acc"]
    print(f"  {label}")
    print(f"     accuracy {sa['acc']:.3f} -> {sb['acc']:.3f}, difference {eff:+.3f}; by encounter [{ci(da)[0]:+.3f}, {ci(da)[1]:+.3f}], sign-flip p {p_acc:.4f}, encounters better/worse {(d_ok > 0).sum()}/{(d_ok < 0).sum()}; by true run [{ci(dseg)[0]:+.3f}, {ci(dseg)[1]:+.3f}]")
    if what == "reading":
        print(f"     pre-stated reading R1, {NAMES[b]} beats always answering doctor (interval above zero): {'supported' if ci(da)[0] > 0 else 'not supported'}"); return
    sw = ta[:, 3] == 1; g01 = ((ta[sw, 4] == 0) & (tb_[sw, 4] == 1)).sum(); g10 = ((ta[sw, 4] == 1) & (tb_[sw, 4] == 0)).sum()
    pa, pb = int(sa["placed"]), int(sb["placed"]); fa, fb = int(ta[:, 5].sum()), int(tb_[:, 5].sum()); g1, g2 = pb >= pa - m_tol, fb <= fa + m_tol
    print(f"     changes found within 16: {pa} -> {pb} of {n_true} (gained {g01}, lost {g10}; McNemar p {mcnemar_p(g01, g10):.3f}; per-encounter sign-flip p {signflip_p(d_pl):.4f}); G1 with tolerance {m_tol}: {'holds' if g1 else 'FAILS'}; zero-tolerance: {'holds' if pb >= pa else 'fails'}")
    print(f"     false changes: {fa} -> {fb} ({sa['false_per_1k']:.1f} -> {sb['false_per_1k']:.1f} per 1,000, difference by encounter [{ci(df)[0]:+.1f}, {ci(df)[1]:+.1f}], per-encounter sign-flip p {signflip_p(d_fs):.4f}); G2 with tolerance {m_tol}: {'holds' if g2 else 'FAILS'}; zero-tolerance: {'holds' if fb <= fa else 'fails'}")
    ok = p_acc <= 0.05; verdict = "not established" if not ok else "established: " + ("worse" if eff < 0 else ("improvement" if (g1 and g2) else "trade: " + ", ".join(n for n, h in (("G1 changes found", g1), ("G2 false changes", g2)) if not h)))
    print(f"     PRIMARY VERDICT at 5%: effect {eff:+.3f}, p {p_acc:.4f}: {verdict}")
    return d_ok


d_primary = compare("PRIMARY: guide B (G) against no guide (N)", "N", "G", "primary")
compare("reading R1: no guide (N) against always doctor", "D", "N", "reading")
compare("reading R1: guide B (G) against always doctor", "D", "G", "reading")

E = {k: np.asarray(enc_sp[k], float) for k in ("N", "G")}                    # [encounter, speaker, (tokens, right)]
bal = lambda x: (x[:, :, 1].sum(0) / np.maximum(1, x[:, :, 0].sum(0))).mean(); rngb = np.random.default_rng(0); idx = rngb.integers(0, nd, size=(10000, nd))
db = np.array([bal(E["G"][ix]) - bal(E["N"][ix]) for ix in idx]); lo3, hi3 = ci(db)
print(f"  reading R3: mean of the two speakers' accuracies, (N) {bal(E['N']):.3f} -> (G) {bal(E['G']):.3f}, difference {bal(E['G']) - bal(E['N']):+.3f}; by encounter [{lo3:+.3f}, {hi3:+.3f}]")
print(f"     pre-stated reading R3, guide B's gain is more than a shift toward the commoner speaker (interval above zero): {'supported' if lo3 > 0 else 'not supported'}")

print("\n  reading R2, by true run length (descriptive): tokens labelled right · runs with the right majority label · opening change found within 16 (within 4)")
for s in (0, 1):
    for bi, (lo, hi) in enumerate(BINS):
        cells = []; n_runs = n_tok = 0
        for k in NAMES:
            t, t4 = tabs[k], tabs4[k]; first = np.r_[True, t[1:, 0] != t[:-1, 0]]; sp = np.empty(len(t), int); cur = 0
            # speaker of each true run: runs alternate within an encounter, starting from the encounter's first gold label
            starts_lab = {di: int(recs[di]["gold"][0]) for di in range(nd)}
            for i in range(len(t)):
                cur = starts_lab[int(t[i, 0])] if first[i] else 1 - cur; sp[i] = cur
            sel = (sp == s) & (t[:, 1] >= lo) & (t[:, 1] <= hi); n_runs, n_tok = int(sel.sum()), int(t[sel, 1].sum()); rk = runs_ok[k].get((s, bi), [0, 0]); assert rk[1] == n_runs
            op = sel & (t[:, 3] == 1); cells.append(f"({k}) {t[sel, 2].sum() / max(1, n_tok):.2f} · {rk[0]}/{rk[1]} · {int(t[op, 4].sum())}/{int(op.sum())} ({int(t4[op, 4].sum())})")
        print(f"    {SPEAKERS[s]:7s} runs of {lo}-{hi if hi < 10 ** 8 else '...'} tokens: {n_runs} runs, {n_tok} tokens:  " + "   ".join(cells))

print("\n  secondary, evidence for the true speaker carried by each answer (log P(true) - log P(other), mean per token), and runs whose summed evidence exceeds what the transition table requires:")
print(f"    required for a patient run inside doctor: {need(1, A, 0, 1):.2f} for 1 token, {need(8, A, 0, 1):.2f} for 8 ({need(8, A, 0, 1) / 8:.2f} per token), {need(13, A, 0, 1):.2f} for 13 ({need(13, A, 0, 1) / 13:.2f} per token); for a doctor run inside patient: {need(8, A, 1, 0):.2f} for 8, {need(33, A, 1, 0):.2f} for 33")
for k in ("N", "G"):
    print(f"    ({k}) {NAMES[k]:9s} " + "; ".join(f"{SPEAKERS[s]}'s tokens {np.concatenate(ev[k][s]).mean():+.3f} per token, runs with enough evidence {int(enough[k][s, 1])}/{int(enough[k][s, 0])}, runs labelled {int(enough[k][s, 2])}, both {int(enough[k][s, 3])}" for s in (0, 1)))

if DRY:
    rng = np.random.default_rng(0); signs = rng.choice([-1.0, 1.0], size=(2000, 64)); d = d_primary.astype(float); nt = per["N"][1]
    def power(eff, nn=EXPECT, alpha=0.05, B=4000):
        dd_ = d - d.sum() / nt.sum() * nt + eff * nt; D = dd_[rng.integers(0, len(dd_), size=(B, nn))]
        p = (np.abs(D @ signs[:, :nn].T) >= np.abs(D.sum(1))[:, None] - 1e-9).mean(1); return float(np.mean((p <= alpha) & (D.sum(1) > 0)))
    obs = d.sum() / nt.sum(); sd = np.std(d / nt, ddof=1); mde = next((e for e in np.arange(0.002, 0.2001, 0.002) if power(e) >= 0.8), float("nan"))
    print(f"\n  SIZING from the 8 tuning encounters: (G) minus (N) {obs:+.4f}, SD of per-encounter accuracy differences {sd:.4f}; at {EXPECT} encounters the smallest effect with 80% power at p <= 0.05 is {mde:.3f}; "
          f"power at the tuning effect {power(obs):.2f}, at half of it {power(obs / 2):.2f}; half-width of a 95% interval about {1.96 * sd / np.sqrt(EXPECT):.3f}")
