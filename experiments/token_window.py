"""A second reader of the last W tokens, in place of the current-sentence reader: no sentence boundaries.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/token_window.py run --set cut|news|pubmed
    uv run python -I experiments/token_window.py report        # results/token_window.md

TargetedH2OReader with span_kind "tokens": the record holds the text so far and, set apart as "most recent text", its
last W tokens, then "Which option describes the most recent text?" with neutral option names; W = 16 and 32, both
readers stepped together (head_of_state.batched.step_fused). On the read sets of the faster-method confirmation, whose
main question readings (q_old) and current-sentence readings (s_old) are saved: settled labels of the main reader
(Viterbi), moved earlier by each second reader (head_of_state.refine), against the current-sentence reader's placing.
Exploratory: these documents have been read.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import confirm_fast as cf  # noqa: E402
import joined_documents as jd  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "token_window"
WS = (16, 32)


def run(name):
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.batched import step_fused
    from head_of_state.h2o import TargetedH2OReader
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    states, docs = cf.documents(name, tok)
    rs = [TargetedH2OReader(model, tok, states, span_kind="tokens", max_span=w, **FROZEN,
                            question_text="Which option describes the most recent text?",
                            option_names=[f"s{i + 1}" for i in range(len(states))]) for w in WS]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{name}.jsonl"
    done = {json.loads(l)["id"] for l in f.open()} if f.exists() else set()
    with f.open("a") as out:
        for d in docs:
            if d["id"] in done:
                continue
            ids, gold = tokens_and_gold(tok, d["text"], d["spans"])
            for r in rs:
                r.reset()
            t0 = time.time()
            rows = [step_fused(model, rs, x) for x in ids]
            out.write(json.dumps({"id": d["id"], "gold": gold, "seconds": time.time() - t0,
                                  **{f"w{w}": [row[i] for row in rows] for i, w in enumerate(WS)}}) + "\n"); out.flush()
            print(f"{name} {d['id']}: {1000 * (time.time() - t0) / len(ids):.0f} ms/token", flush=True)


def report():
    from head_of_state.metrics import pool, stream_counts
    from head_of_state.refine import refine_switches
    from head_of_state.settle import settled_labels
    print("Read documents (exploratory). Main question reader, Viterbi, then each switch moved earlier by a second reader. "
          "Cells: token accuracy · switches placed within 16 tokens · false switches per 1,000 tokens.\n")
    print("| Set | not moved | moved by the current-sentence reader | moved by the last 16 tokens | moved by the last 32 tokens |"
          "\n|---|---|---|---|---|")
    for name in cf.SETS:
        f = OUT / f"{name}.jsonl"
        if not f.exists():
            continue
        R = {r["id"]: r for r in map(json.loads, (cf.OUT / f"{name}.jsonl").open())}
        c = {k: [] for k in ("v", "s", "w16", "w32")}; tokens = 0
        for w in map(json.loads, f.open()):
            r = R[w["id"]]; p = np.exp(np.asarray(r["q_old"])); pos = np.arange(1, len(p) + 1)
            lab = settled_labels(p, pos, cf.DECLARED[name])
            for k, q in (("v", None), ("s", r["s_old"]), ("w16", w["w16"]), ("w32", w["w32"])):
                l = lab if q is None else refine_switches(lab, np.exp(np.asarray(q)))
                c[k].append(stream_counts(l, p, r["gold"], pos))
            tokens += len(p)
        cell = lambda x: (f"{pool(x, tokens)['accuracy']:.3f} · {sum(y['match'][16] for y in x)}/{sum(y['true_b'] for y in x)}"
                          f" · {1000 * sum(y['pred_b'] - y['match'][16] for y in x) / tokens:.1f}")
        print(f"| {name} ({len(c['v'])}) | " + " | ".join(cell(c[k]) for k in ("v", "s", "w16", "w32")) + " |")


if __name__ == "__main__":
    a = sys.argv
    run(a[a.index("--set") + 1]) if a[1] == "run" else report()
