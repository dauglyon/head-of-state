"""Confirmation on unread documents: fresh readers at recent sentence starts, alone and with sentence-placed switches.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/confirm_fresh.py run --set news|pubmed
    uv run python -I experiments/confirm_fresh.py report          # results/confirm_fresh.md

Declared before any of these documents was read (docs/TEST_SUITE.md, 2026-11-28):
  documents  news: 12 streams of about 1,000 tokens built with seed 5 from AG News test articles in none of the seed-0,
             2, 3 and 4 streams; PubMed: test abstracts 141-180 of the seed-0 shuffle (1-140 used before).
  readouts   H2O-Lightning-4B, frozen settings: the question readout over the whole stream (the main reader); fresh
             question readers started at each of the last 3 sentence starts with nothing before them
             (restart_segmental.read_fresh); the current-sentence readout of confirm_sentence.py.
  decodes    (1) Viterbi with the declared length (news 270, PubMed 30) on the main reader; (2) fresh readers: Viterbi over
             (segment start, state), a switch only at a sentence start (restart_segmental.decode); (3) (2) then
             sentence-placed (confirm_sentence.place); (4) (1) then sentence-placed, for reference.
  comparisons (a) 3 against 1, (b) 2 against 1; secondary 4 against 1. Token accuracy paired by document; switches
             placed within 16 tokens; false switches per 1,000 tokens.
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import confirm_sentence as cs  # noqa: E402
import joined_documents as jd  # noqa: E402
import news_confirm  # noqa: E402
import pubmed_rct  # noqa: E402
import restart_segmental as rs  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "confirm_fresh"
DECLARED = {"news": 270.0, "pubmed": 30.0}


def documents(name, tok):
    if name == "news":
        used = {d for seed in (0, 2) for s in jd.streams_for("ag_news", tok, seed) for d in s["docs"]}
        used |= {d for s in news_confirm.streams(tok) for d in s["docs"]}
        used |= {d for s in cs.documents("news", tok)[1] for d in s["docs"]}
        return jd.LISTS["ag_news"], jd.build("ag_news", tok, seed=5, n_streams=12, stream_tokens=1000, exclude=used)[0]
    s = pubmed_rct.load("test")
    random.Random(0).shuffle(s)
    return pubmed_rct.STATES, s[140:180]


def run(name):
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.h2o import H2OReader, TargetedH2OReader
    from head_of_state.harness import run_stream
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda")
    states, docs = documents(name, tok)
    unit = pubmed_rct.UNIT if name == "pubmed" else jd.UNIT
    mk = lambda: H2OReader(model, tok, states, unit=unit, **FROZEN)
    main, pool_ = mk(), [mk() for _ in range(rs.B)]
    sent = TargetedH2OReader(model, tok, states, span_kind="sentence", **FROZEN,
                             question_text="Which option describes the current sentence?",
                             option_names=[f"s{i + 1}" for i in range(len(states))])
    OUT.mkdir(parents=True, exist_ok=True)
    ff, fs = OUT / f"{name}_fresh.jsonl", OUT / f"{name}_sentence.jsonl"
    done = {json.loads(l)["id"] for l in ff.open()} if ff.exists() else set()
    with ff.open("a") as out_f, fs.open("a") as out_s:
        for d in docs:
            if d["id"] in done:
                continue
            out_s.write(json.dumps(dict(run_stream(sent, d, tok), set=name)) + "\n"); out_s.flush()
            out_f.write(json.dumps(dict(rs.read_fresh(main, pool_, tok, d), set=name)) + "\n"); out_f.flush()
            print(f"{name} {d['id']} done", flush=True)


def decodes(frec, srec, L, K):
    """{1, 2, 3, 4: labels} for one document, plus the main reader's probabilities and positions."""
    from head_of_state.decoders import probs
    from head_of_state.settle import settled_labels
    p, pos = probs(frec, rotations=1); q, _ = probs(srec, rotations=1)
    assert frec["gold"] == srec["gold"]
    l1 = settled_labels(p, pos, L); _, l2 = rs.decode(frec, L, K)
    return {1: l1, 2: l2, 3: cs.place(l2, q), 4: cs.place(l1, q)}, p, pos


def report():
    from head_of_state.metrics import pool, stream_counts
    print("Unread documents; decodes and comparisons declared beforehand. Cells: token accuracy · switches placed within "
          "16 tokens · false switches per 1,000 tokens.\n")
    print("| Set | documents | (1) main reader | (2) fresh readers | (3) fresh + sentence-placed | (4) main + sentence-placed |"
          "\n|---|---|---|---|---|---|")
    for name, L in DECLARED.items():
        ff, fs = OUT / f"{name}_fresh.jsonl", OUT / f"{name}_sentence.jsonl"
        if not (ff.exists() and fs.exists()):
            continue
        F = {r["id"]: r for r in map(json.loads, ff.open())}
        S = {r["id"]: r for r in map(json.loads, fs.open())}
        ids = [i for i in F if i in S]
        if not ids:
            continue
        K = len(pubmed_rct.STATES if name == "pubmed" else jd.LISTS["ag_news"])
        c = {k: [] for k in (1, 2, 3, 4)}; tokens = 0
        for i in ids:
            labs, p, pos = decodes(F[i], S[i], L, K)
            for k in c:
                c[k].append(stream_counts(labs[k], p, F[i]["gold"], pos))
            tokens += F[i]["n_tokens"]
        cell = lambda x: (f"{pool(x, tokens)['accuracy']:.3f} · {sum(y['match'][16] for y in x)}/{sum(y['true_b'] for y in x)}"
                          f" · {1000 * sum(y['pred_b'] - y['match'][16] for y in x) / tokens:.1f}")
        print(f"| {name} | {len(ids)} | " + " | ".join(cell(c[k]) for k in (1, 2, 3, 4)) + " |")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "run":
        run(a[a.index("--set") + 1])
    else:
        report()
