"""Confirmation of guide B on unread doctor-patient encounters (docs/TEST_SUITE.md, 2026-11-30).

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/confirm_guide.py run
    uv run python -I experiments/confirm_guide.py report
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aci_bench  # noqa: E402
import guide_variants as gv  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "confirm_guide"
LENGTHS = np.array([32.6, 13.4])


def documents():
    return aci_bench.load(split="valid", n=10 ** 6, joiner=" ")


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
    rs = [H2OReader(model, tok, aci_bench.STATES, unit="the last few words", guide=g, **FROZEN) for g in ("", gv.GUIDES["B"])]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "valid.jsonl"
    done = {json.loads(l)["id"] for l in f.open()} if f.exists() else set()
    with f.open("a") as out:
        for d in documents():
            if d["id"] in done:
                continue
            ids, gold = tokens_and_gold(tok, d["text"], d["spans"])
            for r in rs:
                r.reset()
            rows = [step_fused(model, rs, x) for x in ids]
            out.write(json.dumps({"id": d["id"], "gold": gold, "N": [r[0] for r in rows], "G": [r[1] for r in rows]}) + "\n")
            out.flush()
            print(f"{d['id']}: {len(ids)} tokens", flush=True)


def decodes(rec):
    from head_of_state.settle import settled_labels
    out = {}
    for k in ("N", "G"):
        p = np.exp(np.asarray(rec[k])); p /= p.sum(1, keepdims=True)
        out[k] = settled_labels(p, np.arange(1, len(p) + 1), LENGTHS)
    return out


def report():
    from head_of_state.metrics import pool, stream_counts
    recs = list(map(json.loads, (OUT / "valid.jsonl").open()))
    c = {k: [] for k in ("doctor", "N", "G")}; tokens = 0
    for r in recs:
        labs = decodes(r); g = r["gold"]; flat = np.full((len(g), 2), 0.5); pos = np.arange(1, len(g) + 1)
        c["doctor"].append(stream_counts(np.zeros(len(g), int), flat, g, pos))
        for k in ("N", "G"):
            c[k].append(stream_counts(labs[k], flat, g, pos))
        tokens += len(g)
    cell = lambda x: (f"{pool(x, tokens)['accuracy']:.3f} · {sum(y['match'][16] for y in x)}/{sum(y['true_b'] for y in x)}"
                      f" · {1000 * sum(y['pred_b'] - y['match'][16] for y in x) / tokens:.1f}")
    print(f"| always doctor | (N) no guide | (G) guide B |  ({len(recs)} encounters)\n| {cell(c['doctor'])} | {cell(c['N'])} | {cell(c['G'])} |")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
