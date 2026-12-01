"""Confirmation on the two new token-level sets: the tool's question, its own lean divided out, and a last-8-tokens
reader combined with it. Records only; the analysis is fixed separately before any record is read.

    uv run python -I experiments/confirm_new_sets.py freeze          # readers' leans from the tuning records
    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/confirm_new_sets.py run

Sets, never read: UWB-ATCC confirmation recordings 40-239 (200 recordings, 15,561 tokens; controller / pilot per word)
and SemEval-2024 Task 8 Subtask C test texts 0-59 of the seed-0 shuffle (60 texts, 18,132 tokens; person / model per
word). Per token, H2O-Lightning-4B, frozen settings:
  M6  the tool's reader (the last 8 tokens quoted after the record, "Which option do these most recent words belong
      to?"), step_fused;
  R8  a reader whose record is only the last 8 tokens, "Which option describes the last few words of the record?"
      (experiments/recent_reader.py), one batched pass, nothing kept.
Lean: a reader's mean reading over unlabelled text read with the same states, its implied prior P_r(state)
(Saerens, Latinne & Decaestecker 2002). Dividing a reading by it gives a scaled likelihood (the hybrid HMM emission of
Bourlard & Morgan 1994), so the decoder's transitions alone carry the prior. Frozen here from the tuning records of
recent_reader.py (UWB tuning 0-39, Subtask C tuning 0-11), with no labels.
Decodes, Viterbi with per-state mean run lengths from the declared parts (UWB 20.7 / 17.8, Subtask C 96.5 / 202.1):
  (A) M6, as the tool; (B) M6 / lean; (C) M6 / lean x R8 / lean (sum of the two log scaled likelihoods).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import semeval_c  # noqa: E402
import uwb_atcc  # noqa: E402
from common import RUNS  # noqa: E402
from recent_reader import RECENT_Q  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "confirm_new_sets"
SETS = {"uwb": (lambda: uwb_atcc.streams("confirmation"), uwb_atcc.STATES, [20.7, 17.8]),
        "semeval_c": (lambda: semeval_c.streams("confirmation")[:60], semeval_c.STATES, [96.5, 202.1])}


def logsm(lp):
    lp = np.asarray(lp, dtype=np.float64); lp = lp - lp.max(1, keepdims=True)
    return lp - np.log(np.exp(lp).sum(1, keepdims=True))


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    lean = {}
    for name in SETS:
        recs = list(map(json.loads, (RUNS / "recent_reader" / f"{name}.jsonl").open()))
        lean[name] = {k: np.log(np.concatenate([np.exp(logsm(r[k])) for r in recs]).mean(0)).tolist() for k in ("M6", "R8")}
    (OUT / "frozen.json").write_text(json.dumps({"lean_log": lean, "from": "recent_reader tuning records, no labels"}, indent=1))
    print(json.dumps({n: {k: np.round(np.exp(v), 3).tolist() for k, v in d.items()} for n, d in lean.items()}))


def run():
    import torch
    from transformers import AutoModelForCausalLM
    import joined_documents as jd
    from head_of_state.batched import _run, step_fused
    from head_of_state.h2o import H2OReader, TargetedH2OReader
    from head_of_state.harness import tokens_and_gold
    assert (OUT / "frozen.json").exists(), "freeze first"
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    for name, (docs, states, _) in SETS.items():
        main = TargetedH2OReader(model, tok, states, span_kind="tokens", max_span=8, **FROZEN,
                                 question_text="Which option do these most recent words belong to?")
        rec = H2OReader(model, tok, states, unit="the last few words", question_text=RECENT_Q, **FROZEN)
        rec.reset()
        f = OUT / f"{name}.jsonl"
        done = {json.loads(l)["id"] for l in f.open() if l.endswith("\n")} if f.exists() else set()
        with f.open("a") as out:
            for d in docs():
                if d["id"] in done:
                    continue
                ids, gold = tokens_and_gold(tok, d["text"], d["spans"])
                main.reset()
                M, R = [], []
                for t, x in enumerate(ids):
                    M.append(step_fused(model, [main], x)[0])
                    lg = _run(model, [rec.cache], [ids[max(0, t - 7):t + 1] + rec.branches[0]], keep=False)
                    R.append(torch.log_softmax(lg[0][rec.letters] / rec.temperature, -1).tolist())
                out.write(json.dumps({"id": d["id"], "gold": gold, "M6": M, "R8": R}) + "\n")
                out.flush()
                print(f"{name} {d['id']}: {len(ids)} tokens", flush=True)


if __name__ == "__main__":
    {"freeze": freeze, "run": run}[sys.argv[1]]()
