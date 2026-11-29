"""The question readout with its options listed before the record (the catalogue layout), against the current layout.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/catalogue_question.py run
    uv run python -I experiments/catalogue_question.py report        # results/catalogue_question.md

Tuning documents that already have records of the current layout: the seed-0 news and disease-section streams
(joined_documents.py), and the read PubMed abstracts 141-180 of the fresh-reader confirmation. Both readers, the
question readout and the current-sentence readout, are run in the catalogue layout (head_of_state.h2o.
CatalogueH2OReader, CatalogueTargetedH2OReader), stepped together (head_of_state.batched). Decodes as in the
confirmations: (1) Viterbi with the declared length; (4) (1) with each switch moved earlier by the current-sentence
reading. Reported beside the current layout's figures on the same documents, with the cost per token.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import confirm_fresh as cf  # noqa: E402
import joined_documents as jd  # noqa: E402
import pubmed_rct  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "catalogue_question"
SETS = {"news": ("ag_news", 270.0), "disease sections": ("wikisection", 441.0), "pubmed": ("pubmed", 30.0)}


def documents(label, tok):
    name, _ = SETS[label]
    if name == "pubmed":
        s = pubmed_rct.load("test"); random.Random(0).shuffle(s)
        return pubmed_rct.STATES, pubmed_rct.UNIT, s[140:180]
    return jd.LISTS[name], jd.UNIT, jd.streams_for(name, tok, 0)


def old_records(label):
    """(question records, sentence records) of the current layout, by id."""
    name, _ = SETS[label]
    if name == "pubmed":
        F = {r["id"]: r for r in map(json.loads, (cf.OUT / "pubmed_fresh.jsonl").open())}
        S = {r["id"]: r for r in map(json.loads, (cf.OUT / "pubmed_sentence.jsonl").open())}
        return F, S
    return ({r["id"]: r for r in map(json.loads, jd.out_file(name, 0).open())},
            {r["id"]: r for r in map(json.loads, jd.out_file(name, 0, "sentence").open())})


def run(names=False):
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.batched import step
    from head_of_state.h2o import CatalogueH2OReader, CatalogueTargetedH2OReader
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    OUT.mkdir(parents=True, exist_ok=True)
    for label in SETS:
        states, unit, docs = documents(label, tok)
        if names and label == "pubmed" and "--pubmed" not in sys.argv:
            continue
        q = CatalogueH2OReader(model, tok, states, unit=unit, names_in_question=names, **FROZEN)
        s = CatalogueTargetedH2OReader(model, tok, states, span_kind="sentence", names_in_question=names, **FROZEN,
                                       question_text="Which option describes the current sentence?",
                                       option_names=[f"s{i + 1}" for i in range(len(states))])
        f = OUT / f"{SETS[label][0]}{'_names' if names else ''}.jsonl"
        done = {json.loads(l)["q"]["id"] for l in f.open()} if f.exists() else set()
        with f.open("a") as out:
            for d in docs:
                if d["id"] in done:
                    continue
                ids, gold = tokens_and_gold(tok, d["text"], d["spans"])
                q.reset(); s.reset()
                torch.cuda.synchronize(); t0 = time.time()
                rows = [step(model, [q, s], x) for x in ids]
                torch.cuda.synchronize(); secs = time.time() - t0
                pos = list(range(1, len(ids) + 1))
                rec = lambda i: {"id": d["id"], "n_tokens": len(ids), "gold": gold, "shifts": [0], "stride": 1,
                                 "positions": pos, "shift_logp": [[r[i]] for r in rows]}
                out.write(json.dumps({"q": rec(0), "s": rec(1), "seconds": secs}) + "\n"); out.flush()
                print(f"{label} {d['id']}: {1000 * secs / len(ids):.0f} ms/token", flush=True)


def report():
    from confirm_sentence import place
    from head_of_state.decoders import probs
    from head_of_state.metrics import pool, stream_counts
    from head_of_state.settle import settled_labels
    print("Tuning documents. Cells: token accuracy · switches placed within 16 tokens · false switches per 1,000 "
          "tokens. Decode (4) moves each switch earlier by the current-sentence reading.\n")
    print("| Documents | current layout (1) | current layout (4) | catalogue layout (1) | catalogue layout (4) | "
          "catalogue cost, ms per token (both readers) | names in the question (4) | its cost |\n|---|---|---|---|---|---|---|---|")
    for label, (name, L) in SETS.items():
        f = OUT / f"{name}.jsonl"
        if not f.exists():
            continue
        new = list(map(json.loads, f.open()))
        OQ, OS = old_records(label)
        cells = {k: [] for k in ("o1", "o4", "n1", "n4")}; tokens = 0; secs = 0.0
        for r in new:
            i = r["q"]["id"]
            for tag, qr, sr in (("o", OQ[i], OS[i]), ("n", r["q"], r["s"])):
                p, pos = probs(qr, rotations=1); qq, _ = probs(sr, rotations=1)
                l1 = settled_labels(p, pos, L)
                cells[tag + "1"].append(stream_counts(l1, p, r["q"]["gold"], pos))
                cells[tag + "4"].append(stream_counts(place(l1, qq), p, r["q"]["gold"], pos))
            tokens += r["q"]["n_tokens"]; secs += r["seconds"]
        cell = lambda c: (f"{pool(c, tokens)['accuracy']:.3f} · {sum(x['match'][16] for x in c)}/{sum(x['true_b'] for x in c)}"
                          f" · {1000 * sum(x['pred_b'] - x['match'][16] for x in c) / tokens:.1f}")
        extra = " | | "
        fn = OUT / f"{name}_names.jsonl"
        if fn.exists():
            c4, t2, s2 = [], 0, 0.0
            for r in map(json.loads, fn.open()):
                p, pos = probs(r["q"], rotations=1); qq, _ = probs(r["s"], rotations=1)
                c4.append(stream_counts(place(settled_labels(p, pos, L), qq), p, r["q"]["gold"], pos))
                t2 += r["q"]["n_tokens"]; s2 += r["seconds"]
            extra = (f" | {pool(c4, t2)['accuracy']:.3f} · {sum(x['match'][16] for x in c4)}/{sum(x['true_b'] for x in c4)} · "
                     f"{1000 * sum(x['pred_b'] - x['match'][16] for x in c4) / t2:.1f} | {1000 * s2 / t2:.0f} |")
        print(f"| {label} ({len(new)}) | " + " | ".join(cell(cells[k]) for k in ("o1", "o4", "n1", "n4"))
              + f" | {1000 * secs / tokens:.0f}" + extra)


if __name__ == "__main__":
    run("--names" in sys.argv) if sys.argv[1] == "run" else report()
