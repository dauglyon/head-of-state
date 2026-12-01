"""Confirmation of the question phrasing on unread doctor-patient encounters: records only.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/confirm_phrasing.py

ACI-Bench train encounters 41-67 (27 two-speaker encounters, turns joined with one space, 35,095 tokens), never read by
any run; the per-state lengths (doctor 32.6, patient 13.4) were measured on train 1-40. Three readers stepped together,
H2O-Lightning-4B, frozen settings, one forward pass per token, phrasings fixed on the tuning encounters
(experiments/phrasing_study.py):
  P0  the tool's current question
  P3  "Which option applies to the words at the very end of the record?"
  P6  the last 8 tokens quoted after the record, "Which option do these most recent words belong to?"
Writes runs/confirm_phrasing/records.jsonl (per encounter: gold, per-token log-probabilities per reader). The analysis
is fixed separately before this file is read.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aci_bench  # noqa: E402
from common import RUNS  # noqa: E402
from phrasing_study import PHRASINGS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "confirm_phrasing"
KEYS = ("P0", "P3", "P6")


def main():
    import torch
    from transformers import AutoModelForCausalLM
    import joined_documents as jd
    from head_of_state.batched import step_fused
    from head_of_state.h2o import H2OReader, TargetedH2OReader
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    S = aci_bench.STATES
    rs = [H2OReader(model, tok, S, unit="the last few words", question_text=PHRASINGS["P0"], **FROZEN),
          H2OReader(model, tok, S, unit="the last few words", question_text=PHRASINGS["P3"], **FROZEN),
          TargetedH2OReader(model, tok, S, span_kind="tokens", max_span=8, **FROZEN,
                            question_text="Which option do these most recent words belong to?")]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "records.jsonl"
    done = set()
    if f.exists():
        for line in f.open():
            if line.endswith("\n"):
                done.add(json.loads(line)["id"])
    with f.open("a") as out:
        for d in aci_bench.load(split="train", n=67, joiner=" ")[40:]:
            if d["id"] in done:
                continue
            ids, gold = tokens_and_gold(tok, d["text"], d["spans"])
            for r in rs:
                r.reset()
            rows = [step_fused(model, rs, x) for x in ids]
            out.write(json.dumps({"id": d["id"], "gold": gold, **{k: [row[i] for row in rows] for i, k in enumerate(KEYS)}}) + "\n")
            out.flush()
            print(f"{d['id']}: {len(ids)} tokens", flush=True)


if __name__ == "__main__":
    main()
