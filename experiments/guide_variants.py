"""Instructions in the cached part of the prompt: does telling the reader how the stream works help where it breaks?

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/guide_variants.py run
    uv run python -I experiments/guide_variants.py report

H2OReader, frozen settings, unit "the last few words", a reading at every token, with each guide below placed before
the record (computed once per stream). Both readers stepped together. The 8 doctor-patient encounters (turns joined)
and the 18 CoAuthor tuning sessions; against experiments/unit_words.py (no guide). Viterbi with per-state mean lengths.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import unit_words as uw  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "guide_variants"
GUIDES = {
    "A": ("The record is a stream with no markers between parts: no labels, line breaks or punctuation show where the "
          "state changes, and a change can happen at any word, even in the middle of a sentence."),
}
GUIDES["B"] = GUIDES["A"] + (" Answer for the last few words only. Decide from what those words themselves say which "
                             "state they belong to, not from what most of the record is about: a few words can belong "
                             "to a different state from everything before them.")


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
    for name in uw.SETS:
        states, ds = uw.docs(name)
        rs = [H2OReader(model, tok, states, unit="the last few words", guide=g, **FROZEN) for g in GUIDES.values()]
        with (OUT / f"{name}.jsonl").open("w") as f:
            for d in ds:
                ids, gold = tokens_and_gold(tok, d["text"], d["spans"])
                for r in rs:
                    r.reset()
                rows = [step_fused(model, rs, x) for x in ids]
                f.write(json.dumps({"id": d["id"], "gold": gold, **{k: [row[i] for row in rows] for i, k in enumerate(GUIDES)}}) + "\n")
                f.flush()
        print(f"{name} done", flush=True)


def report():
    from head_of_state.metrics import pool, stream_counts
    from head_of_state.settle import settled_labels
    for name, (L, _) in uw.SETS.items():
        base = {r["id"]: r for r in map(json.loads, (uw.OUT / f"{name}.jsonl").open())}
        c = {k: [] for k in ("none", *GUIDES)}; tokens = 0; first = {k: [] for k in c}
        for r in map(json.loads, (OUT / f"{name}.jsonl").open()):
            g = np.asarray(r["gold"]); pos = np.arange(1, len(g) + 1)
            for k, rows in (("none", base[r["id"]]["q"]), *((k, r[k]) for k in GUIDES)):
                p = np.exp(np.asarray(rows)); p /= p.sum(1, keepdims=True)
                c[k].append(stream_counts(settled_labels(p, pos, np.asarray(L)), p, r["gold"], pos))
                sw = [t for t in range(1, len(g)) if g[t] != g[t - 1]]      # the reading 0-7 tokens into each run
                first[k] += [p[t:t + 8, g[t]].mean() for t in sw]
            tokens += len(g)
        cell = lambda x: (f"{pool(x, tokens)['accuracy']:.3f} · {sum(y['match'][16] for y in x)}/{sum(y['true_b'] for y in x)}"
                          f" · {1000 * sum(y['pred_b'] - y['match'][16] for y in x) / tokens:.1f}")
        print(f"{name}: " + " | ".join(f"{k} {cell(c[k])} (new state's mean probability, first 8 tokens of a run, "
                                       f"{np.mean(first[k]):.2f})" for k in c))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
