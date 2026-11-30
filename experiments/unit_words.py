"""The question's unit: "the last few words" in place of a sentence- or turn-based unit, on the token-level tuning sets.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/unit_words.py run
    uv run python -I experiments/unit_words.py report

H2OReader, frozen settings, a reading at every token, unit "the last few words"; the 8 doctor-patient encounters
(turns joined, ACI test1 31-38) and the 18 CoAuthor tuning sessions. Against the saved readings with the earlier units
("the last turn" on doctor-patient, "the last few sentences" on CoAuthor; experiments/aci_every_token.py). Decoded as the
tool does: Viterbi with the per-state mean run lengths (doctor 32.6 / patient 13.4; person 29.7 / model 13.3).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "unit_words"
SETS = {"aci": ([32.6, 13.4], "no_line_breaks.jsonl"), "coauthor": ([29.7, 13.3], "coauthor_tuning.jsonl")}


def docs(name):
    import aci_bench
    import coauthor
    if name == "aci":
        return aci_bench.STATES, aci_bench.load(n=38, joiner=" ")[30:]
    return coauthor.STATES, coauthor.streams("tuning")


def run():
    import torch
    from transformers import AutoModelForCausalLM
    import joined_documents as jd
    from head_of_state.batched import step_fused
    from head_of_state.h2o import H2OReader
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in SETS:
        states, ds = docs(name)
        rd = H2OReader(model, tok, states, unit="the last few words", **FROZEN)
        with (OUT / f"{name}.jsonl").open("w") as f:
            for d in ds:
                ids, gold = tokens_and_gold(tok, d["text"], d["spans"]); rd.reset()
                q = [step_fused(model, [rd], x)[0] for x in ids]
                f.write(json.dumps({"id": d["id"], "gold": gold, "q": q}) + "\n"); f.flush()
        print(f"{name} done", flush=True)


def report():
    from head_of_state.metrics import pool, stream_counts
    from head_of_state.settle import settled_labels
    for name, (L, old) in SETS.items():
        new = {r["id"]: r for r in map(json.loads, (OUT / f"{name}.jsonl").open())}
        olds = {r["id"]: r for r in map(json.loads, (RUNS / "aci_every_token" / old).open())}
        c = {"old": [], "new": []}; tokens = 0
        for i, r in new.items():
            g = r["gold"]; pos = np.arange(1, len(g) + 1)
            for k, rows in (("old", [row[0] for row in olds[i]["shift_logp"]]), ("new", r["q"])):
                p = np.exp(np.asarray(rows)); p /= p.sum(1, keepdims=True)
                c[k].append(stream_counts(settled_labels(p, pos, np.asarray(L)), p, g, pos))
            tokens += len(g)
        cell = lambda x: (f"{pool(x, tokens)['accuracy']:.3f} · {sum(y['match'][16] for y in x)}/{sum(y['true_b'] for y in x)}"
                          f" · {1000 * sum(y['pred_b'] - y['match'][16] for y in x) / tokens:.1f}")
        print(f"{name}: earlier unit {cell(c['old'])} | 'the last few words' {cell(c['new'])}")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
