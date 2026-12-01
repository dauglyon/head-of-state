"""A second reader that holds only the last W tokens, combined with the main reader by the product rule (tuning).

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/recent_reader.py run
    uv run python -I experiments/recent_reader.py report

The main reader keeps the whole text in its cache, so its reading changes slowly: on the tuning encounters of
experiments/phrasing_study.py one token's reading correlates 0.99 with the next (0.97 with the last words quoted). A
reader whose record is only the last W tokens has no earlier text to hold it back. Per token:
  - main readers, stepped with head_of_state.batched.step_fused: M0, the tool's question; M6, the last 8 tokens quoted
    after the record (phrasing_study P6);
  - recent readers, W = 8, 16, 32: H2OReader's instruction (cached once), "record: " and the last W tokens only, then
    "Which option describes the last few words of the record?"; one batched pass, nothing kept.
Combined emission: the normalised geometric mean of a main and a recent reading (product rule, Kirchhoff & Bilmes 1999,
eq. 1; no parameter), as in the confirmed combination of docs/LOG.md 2026-11-29. Decoded with Viterbi and per-state mean
run lengths. Tuning documents: doctor-patient test1 31-33 (turns joined), CoAuthor tuning sessions 1-6 (both read by
experiments/phrasing_study.py), UWB-ATCC tuning recordings 1-40 and SemEval Subtask C tuning texts 1-12 (unread before;
lengths from their declared parts, experiments/uwb_atcc.py and semeval_c.py).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RUNS  # noqa: E402
from phrasing_study import PHRASINGS, SETS as _SETS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402
import semeval_c  # noqa: E402
import uwb_atcc  # noqa: E402

SETS = dict(_SETS,
            uwb=(lambda: uwb_atcc.streams("tuning"), uwb_atcc.STATES, [20.7, 17.8]),
            semeval_c=(lambda: semeval_c.streams("tuning")[:12], semeval_c.STATES, [96.5, 202.1]))

OUT = RUNS / "recent_reader"
WS = (8, 16, 32)
RECENT_Q = "Which option describes the last few words of the record?"


def run():
    import torch
    from transformers import AutoModelForCausalLM
    import joined_documents as jd
    from head_of_state.batched import _run, step_fused
    from head_of_state.h2o import H2OReader, TargetedH2OReader
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (docs, states, _) in SETS.items():
        mains = [H2OReader(model, tok, states, unit="the last few words", question_text=PHRASINGS["P0"], **FROZEN),
                 TargetedH2OReader(model, tok, states, span_kind="tokens", max_span=8, **FROZEN,
                                   question_text="Which option do these most recent words belong to?")]
        rec = H2OReader(model, tok, states, unit="the last few words", question_text=RECENT_Q, **FROZEN)
        rec.reset()                                    # its cache holds the instruction and "record: " only, for good
        f = OUT / f"{name}.jsonl"
        done = {json.loads(l)["id"] for l in f.open() if l.endswith("\n")} if f.exists() else set()
        with f.open("a") as out:
            for d in docs():
                if d["id"] in done:
                    continue
                ids, gold = tokens_and_gold(tok, d["text"], d["spans"])
                for r in mains:
                    r.reset()
                M, R = [], []
                for t, x in enumerate(ids):
                    M.append(step_fused(model, mains, x))
                    lg = _run(model, [rec.cache] * len(WS), [ids[max(0, t + 1 - W):t + 1] + rec.branches[0] for W in WS],
                              keep=False)
                    R.append([torch.log_softmax(g[rec.letters] / rec.temperature, -1).tolist() for g in lg])
                row = {"id": d["id"], "gold": gold, "M0": [m[0] for m in M], "M6": [m[1] for m in M]}
                row.update({f"R{W}": [r[i] for r in R] for i, W in enumerate(WS)})
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(f"{name} {d['id']}: {len(ids)} tokens", flush=True)


def norm(lp):
    lp = lp - lp.max(1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(1, keepdims=True)


def report():
    from head_of_state.settle import settled_labels
    bins = [(1, 4), (5, 8), (9, 16), (17, 10**6)]
    for name, (_, states, L) in SETS.items():
        names = list(states)
        recs = list(map(json.loads, (OUT / f"{name}.jsonl").open()))
        arms = {k: (lambda r, k=k: np.asarray(r[k])) for k in ["M0", "M6"] + [f"R{W}" for W in WS]}
        for m in ("M0", "M6"):
            for W in WS:
                arms[f"{m}xR{W}"] = lambda r, m=m, W=W: 0.5 * (np.asarray(r[m]) + np.asarray(r[f"R{W}"]))
        print(f"\n{name} ({len(recs)} documents). evidence {names[0]} / {names[1]} (nats per token) · accuracy {names[0]} / "
              f"{names[1]} · mean of the two · token accuracy · {names[1]} runs 1-4 / 5-8 / 9-16 / 17+ · lag-1 correlation")
        for k, get in arms.items():
            ev = {0: [], 1: []}; ok = {0: [0, 0], 1: [0, 0]}; rb = {b: [0, 0] for b in bins}; rho = []
            for r in recs:
                lp = get(r); g = np.asarray(r["gold"]); e = lp[:, 1] - lp[:, 0]
                ev[0] += list(-e[g == 0]); ev[1] += list(e[g == 1])
                c = e - e.mean(); rho.append((c[:-1] * c[1:]).sum() / (c * c).sum())
                lab = settled_labels(norm(lp), np.arange(1, len(lp) + 1), np.asarray(L))
                for s in (0, 1):
                    ok[s][0] += int(((lab == s) & (g == s)).sum()); ok[s][1] += int((g == s).sum())
                a = 0
                for t in range(1, len(g) + 1):
                    if t == len(g) or g[t] != g[a]:
                        if g[a] == 1:
                            b = next(b for b in bins if b[0] <= t - a <= b[1])
                            rb[b][0] += int((lab[a:t] == 1).sum()); rb[b][1] += t - a
                        a = t
            acc = [ok[s][0] / ok[s][1] for s in (0, 1)]
            tot = (ok[0][0] + ok[1][0]) / (ok[0][1] + ok[1][1])
            print(f"{k:8s} {np.mean(ev[0]):+.2f} / {np.mean(ev[1]):+.2f} · {acc[0]:.3f} / {acc[1]:.3f} · {np.mean(acc):.3f} · "
                  f"{tot:.3f} · " + " / ".join(f"{x[0] / max(1, x[1]):.2f}" for x in rb.values()) + f" · {np.mean(rho):.2f}")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
