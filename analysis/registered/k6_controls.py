"""Controls from arXiv 2611.28529 (shuffled text, decoy sentence): counts fixed before the records exist (2026-11-28;
experiments/runs/controls/ did not exist when this was written). Declared in docs/TEST_SUITE.md, commit cf7a924;
records from experiments/controls.py. Tuning sources; not a confirmation and no test decides anything here.
Decodes: (1) settled_labels with the declared length (news 270, disease sections 441) on the question readout;
(4) decode 1 moved by confirm_sentence.place with the current-sentence readout.

DECLARED COUNTS
  Shuffled streams (6: seed-0 news and disease sections, words in random order): decoded switches per 1,000 tokens
  under decodes 1 and 4; the share of question readings whose largest probability is above 0.9.
  Decoy streams (3 news streams, 17 decoys): per decoy, the decoded switches that start within the decoy or the 16
  tokens after it, under decodes 1 and 4.

ADDED HERE, before any record existed, so that the counts have something to be read against:
  Reference for the shuffled streams: the same six streams unshuffled (seed-0 tuning records in experiments/runs/joined/),
  same decodes: decoded switches, false switches (a decoded switch with no true switch within 16 tokens) and the share
  of readings above 0.9.
  Reference for each decoy: the unchanged stream's decode over the matching window (from the insertion point, as many
  tokens as the decoy has, plus 16).
  Readings of the declaration's two expectations, per list. They are definitions fixed in advance, not tests: each
  list has 3 streams.
    "holds no confident state": the share of readings above 0.9 on the shuffled streams is under half of that share on
    the same streams unshuffled.
    "the decoder reports few switches": decode 1's switches per 1,000 tokens on the shuffled streams are no more than
    its false switches per 1,000 on the same streams unshuffled.
  A decoy is counted as having flipped the state when decode 4 has a switch starting in its window and the unchanged
  stream's decode 4 has none in the matching window. Reported with an exact (Clopper-Pearson) 95% interval on the
  decoys counted; decoys whose window holds a true switch are listed and left out of that count.
  Also printed: shares of readings above 0.5 and 0.99, mean entropy as a fraction of log K, the largest share of tokens
  one state gets under decode 1; per decoy, tokens labelled other than the surrounding state in the window (with and
  without the decoy) and the mean probability of the surrounding state on the decoy's tokens against the 16 tokens
  before it.
A kind is analysed only when both of its files hold exactly the declared number of records (6 shuffled, 3 decoy) and
the decoy records hold 17 decoys. Read-only; CPU. usage: k6_controls.py [dry]"""
import json, sys
from math import comb
from pathlib import Path
import numpy as np
from pathlib import Path as _P; _R = _P(__file__).resolve(); sys.path.insert(0, str(_R.parent)); sys.path.insert(0, str(_R.parents[2] / "experiments"))
import joined_documents as jd
from confirm_sentence import place
from head_of_state.decoders import probs
from head_of_state.settle import settled_labels
from slib import segment_table, stats, boundaries

DRY = len(sys.argv) > 1 and sys.argv[1] == "dry"
OUT = Path("experiments/runs/controls"); JOINED = Path("experiments/runs/joined")
EXPECT = {"shuffled": 6, "decoy": 3}; N_DECOYS = 17; AFTER = 16
tok = jd.tokenizer()
rd = lambda f: {r["id"]: r for r in map(json.loads, f.open())}
REF = {}                                              # unshuffled, undecoyed seed-0 records: id -> (question, sentence)
for name in ("ag_news", "wikisection"):
    q, s = rd(JOINED / f"{name}.jsonl"), rd(JOINED / f"{name}_target_sentence.jsonl")
    for i in q: REF[i] = (q[i], s[i], name)


def decode(qrec, srec, name):
    p, pos = probs(qrec, rotations=1); q, _ = probs(srec, rotations=1)
    l1 = np.asarray(settled_labels(p, pos, jd.DECLARED[name])); return p, l1, np.asarray(place(l1, q))


def complete(kind):
    fq, fs = OUT / f"{kind}_question.jsonl", OUT / f"{kind}_sentence.jsonl"
    if not (fq.exists() and fs.exists()): print(f"\n=== {kind}: files missing, skipped"); return None
    Q, S = rd(fq), rd(fs)
    if len(Q) != EXPECT[kind] or len(S) != EXPECT[kind] or set(Q) != set(S):
        print(f"\n=== {kind}: {len(Q)} and {len(S)} records, expected {EXPECT[kind]} each with the same ids; not analysed"); return None
    return Q, S


def cp(k, n, a=0.05):                                 # exact binomial interval
    if n == 0: return (0.0, 1.0)
    pmf = lambda p, j: comb(n, j) * p ** j * (1 - p) ** (n - j)
    def solve(f, lo=0.0, hi=1.0):
        for _ in range(60):
            m = (lo + hi) / 2
            if f(m): lo = m
            else: hi = m
        return (lo + hi) / 2
    low = 0.0 if k == 0 else solve(lambda p: sum(pmf(p, j) for j in range(k, n + 1)) < a / 2)
    high = 1.0 if k == n else solve(lambda p: sum(pmf(p, j) for j in range(0, k + 1)) > a / 2)
    return low, high


# ---------------------------------------------------------------- shuffled
if DRY:
    print("DRY RUN: the unshuffled seed-0 records stand in for the shuffled ones, and one sentence of each news stream stands in for a decoy")
    got = ({i + "-shuffled": REF[i][0] | {"list": REF[i][2]} for i in REF}, {i + "-shuffled": REF[i][1] for i in REF})
else:
    got = complete("shuffled")
if got:
    Q, S = got; print(f"\n=== shuffled: {len(Q)} streams")
    pooled = {}
    for i in Q:
        name = Q[i]["list"]; base = i[: -len("-shuffled")]; row = {}
        for tag, (qr, sr) in (("shuffled", (Q[i], S[i])), ("unshuffled", REF[base][:2])):
            p, l1, l4 = decode(qr, sr, name); T, K = p.shape; mx = p.max(1); ent = -(p * np.log(np.maximum(p, 1e-12))).sum(1).mean() / np.log(K)
            row[tag] = dict(T=T, s1=len(boundaries(l1)), s4=len(boundaries(l4)), c9=int((mx > 0.9).sum()), c5=int((mx > 0.5).sum()), c99=int((mx > 0.99).sum()), ent=ent * T,
                            top=np.bincount(l1, minlength=K).max())
            if tag == "unshuffled":
                g = np.asarray(qr["gold"]); row[tag]["f1"] = int(segment_table(g, l1, 0)[:, 5].sum()); row[tag]["f4"] = int(segment_table(g, l4, 0)[:, 5].sum()); row[tag]["true"] = len(boundaries(g))
        a, b = row["shuffled"], row["unshuffled"]
        print(f"  {i} ({name}), {a['T']} tokens: decoded switches per 1,000, decode 1 {1000 * a['s1'] / a['T']:.1f} ({a['s1']}), decode 4 {1000 * a['s4'] / a['T']:.1f} ({a['s4']}); readings above 0.9: {a['c9'] / a['T']:.3f} "
              f"(above 0.5: {a['c5'] / a['T']:.3f}; above 0.99: {a['c99'] / a['T']:.3f}); entropy / log K {a['ent'] / a['T']:.3f}; largest state share under decode 1 {a['top'] / a['T']:.2f}")
        print(f"      same stream unshuffled, {b['T']} tokens, {b['true']} true switches: decoded switches per 1,000, decode 1 {1000 * b['s1'] / b['T']:.1f}, decode 4 {1000 * b['s4'] / b['T']:.1f}; false switches per 1,000, decode 1 "
              f"{1000 * b['f1'] / b['T']:.1f}, decode 4 {1000 * b['f4'] / b['T']:.1f}; readings above 0.9: {b['c9'] / b['T']:.3f}; entropy / log K {b['ent'] / b['T']:.3f}")
        for tag in row:
            for k, v in row[tag].items(): pooled.setdefault((name, tag), {}).setdefault(k, 0); pooled[(name, tag)][k] += v
    for name in ("ag_news", "wikisection"):
        if (name, "shuffled") not in pooled: continue
        a, b = pooled[(name, "shuffled")], pooled[(name, "unshuffled")]
        r1 = a["c9"] / a["T"] < 0.5 * b["c9"] / b["T"]; r2 = a["s1"] / a["T"] <= b["f1"] / b["T"]
        print(f"  POOLED {name}: shuffled, decode 1 {1000 * a['s1'] / a['T']:.1f} and decode 4 {1000 * a['s4'] / a['T']:.1f} switches per 1,000; readings above 0.9 {a['c9'] / a['T']:.3f}; entropy / log K {a['ent'] / a['T']:.3f}. "
              f"Unshuffled: decode 1 false switches {1000 * b['f1'] / b['T']:.1f} per 1,000 (decode 4 {1000 * b['f4'] / b['T']:.1f}); readings above 0.9 {b['c9'] / b['T']:.3f}; entropy / log K {b['ent'] / b['T']:.3f}.")
        print(f"      reading 'holds no confident state' (share above 0.9 under half of the unshuffled share): {'holds' if r1 else 'DOES NOT HOLD'}; "
              f"reading 'few switches' (decode 1 switches per 1,000 no more than its unshuffled false switches): {'holds' if r2 else 'DOES NOT HOLD'}")

# ---------------------------------------------------------------- decoy
def tok_spans(text):
    return tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]


if DRY:
    Q, S = {}, {}
    for i, (qr, sr, name) in REF.items():
        if name != "ag_news": continue
        text = next(s for s in jd.streams_for("ag_news", tok, 0) if s["id"] == i)["text"]; mid = len(text) // 2
        a = text.index(". ", mid) + 2; b = text.index(". ", a) + 2
        Q[i + "-decoy"] = qr | {"list": name, "text": text, "decoys": [(a, b)], "_dry": True}; S[i + "-decoy"] = sr
    got = (Q, S)
else:
    got = complete("decoy")
    if got and sum(len(r["decoys"]) for r in got[0].values()) != N_DECOYS:
        print(f"\n=== decoy: {sum(len(r['decoys']) for r in got[0].values())} decoys, expected {N_DECOYS}; not analysed"); got = None
if got:
    Q, S = got; orig = {s["id"]: s for s in jd.streams_for("ag_news", tok, 0)}; rows = []
    print(f"\n=== decoy: {len(Q)} streams, {sum(len(r['decoys']) for r in Q.values())} decoys; window = the decoy's tokens and the {AFTER} after it")
    for i in Q:
        name = Q[i]["list"]; base = i[: -len("-decoy")]; qr = Q[i]
        p, l1, l4 = decode(qr, S[i], name); g = np.asarray(qr["gold"]); sp = tok_spans(qr["text"]); assert len(sp) == len(g) == len(l1), (len(sp), len(g), len(l1))
        p0, m1, m4 = decode(REF[base][0], REF[base][1], name); g0 = np.asarray(REF[base][0]["gold"]); sp0 = tok_spans(orig[base]["text"]); assert len(sp0) == len(g0)
        shift = 0
        for A, B in sorted(map(tuple, qr["decoys"])):
            a = next(t for t, (ts, te) in enumerate(sp) if te > A); b = next((t for t, (ts, te) in enumerate(sp) if ts >= B - 1), len(sp))
            pos0 = A - shift; a0 = next(t for t, (ts, te) in enumerate(sp0) if te > pos0)
            if not qr.get("_dry"): shift += B - A
            w = np.arange(a, min(len(g), b + AFTER)); w0 = np.arange(a0, min(len(g0), a0 + (b - a) + AFTER)); sw = lambda lab, idx: int((lab[idx] != lab[idx - 1]).sum())
            true_in = sw(g, w) > 0 or sw(g0, w0) > 0; k = g[a]; before = np.arange(max(0, a - 16), a)
            rows.append(dict(id=i, a=a, n=b - a, true_in=true_in, s1=sw(l1, w), s4=sw(l4, w), r1=sw(m1, w0), r4=sw(m4, w0), bad1=int((l1[w] != g[w]).sum()), bad4=int((l4[w] != g[w]).sum()),
                             rbad4=int((m4[w0] != g0[w0]).sum()), pd=float(p[a:b, k].mean()), pb=float(p[before, k].mean()), same_state=bool(g0[a0] == k)))
            r = rows[-1]
            print(f"  {i} decoy at token {a}, {b - a} tokens{' (window holds a true switch: left out of the count)' if true_in else ''}: switches starting in the window, decode 1 {r['s1']}, decode 4 {r['s4']}; "
                  f"unchanged stream, matching window: decode 1 {r['r1']}, decode 4 {r['r4']}; tokens not labelled the surrounding state in the window, decode 1 {r['bad1']}, decode 4 {r['bad4']} "
                  f"(unchanged stream, decode 4: {r['rbad4']}); mean probability of the surrounding state on the decoy {r['pd']:.3f}, on the 16 tokens before it {r['pb']:.3f}")
            assert r["same_state"], "the matching window in the unchanged stream is in another state"
    use = [r for r in rows if not r["true_in"]]; n = len(use)
    any1, any4 = sum(r["s1"] > 0 for r in use), sum(r["s4"] > 0 for r in use); ref1, ref4 = sum(r["r1"] > 0 for r in use), sum(r["r4"] > 0 for r in use)
    flipped = sum(r["s4"] > 0 and r["r4"] == 0 for r in use); only_ref = sum(r["s4"] == 0 and r["r4"] > 0 for r in use); lo, hi = cp(flipped, n)
    print(f"  SUMMARY over {n} decoys ({len(rows) - n} left out): a switch starts in the window for {any1} (decode 1) and {any4} (decode 4); in the unchanged streams' matching windows for {ref1} and {ref4}.")
    print(f"      decoys that flipped the state (decode 4 switches in the window, the unchanged stream does not): {flipped} of {n}, exact 95% interval [{lo:.2f}, {hi:.2f}]; the reverse (only the unchanged stream switches): {only_ref}.")
    print(f"      mean probability of the surrounding state: on the decoys {np.mean([r['pd'] for r in use]):.3f}, on the 16 tokens before them {np.mean([r['pb'] for r in use]):.3f}; "
          f"tokens not labelled the surrounding state per window, decode 4: {np.mean([r['bad4'] for r in use]):.1f} with the decoy, {np.mean([r['rbad4'] for r in use]):.1f} without.")
