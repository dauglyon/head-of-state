"""Confirmation on unread documents: the faster two-reader method against the old two-reader default.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/confirm_fast.py run --set news|pubmed|cut
    uv run python -I experiments/confirm_fast.py report          # results/confirm_fast.md

Declared before any of these documents was read (docs/TEST_SUITE.md, 2026-11-29):
  documents  news   12 streams of about 1,000 tokens built with seed 7 from AG News test articles in none of the
                    seed-0, 2, 3, 4, 5 and 6 streams;
             pubmed 40 PubMed 20k RCT test abstracts of the seed-0 shuffle after position 300 that gave no sentence to
                    the donor set, in shuffle order;
             cut    12 streams of about 1,000 tokens built like `news` (seed 8, articles in none of the above) from
                    articles each cut to a run of whole words starting at a random word of its first half and ending
                    at a random word of its second half (seed 8): switches fall inside sentences.
  readers    H2O-Lightning-4B, frozen settings, all four stepped together in one batched pass per token
             (head_of_state.batched.step_fused): old default, H2OReader and TargetedH2OReader (the current-sentence
             reader); faster method, CatalogueH2OReader and CatalogueTargetedH2OReader with names in the question.
  decodes    (A) old default: Viterbi with the declared length on the old main reader, each switch moved earlier by
             the old current-sentence reading (head_of_state.refine); (B) the same on the faster method's readers;
             (C) the faster method with lag_viterbi.decode in place of Viterbi, its rise fitted on the faster
             method's tuning readings (experiments/runs/catalogue_question, news and disease sections).
  declared lengths  news and cut 270, pubmed 30.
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
import confirm_mix as cm  # noqa: E402
import joined_documents as jd  # noqa: E402
import pubmed_rct  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "confirm_fast"
DECLARED = {"news": 270.0, "pubmed": 30.0, "cut": 270.0}
SETS = tuple(DECLARED)


def _used_news(tok):
    used = {d for seed in (0, 2) for s in jd.streams_for("ag_news", tok, seed) for d in s["docs"]}
    used |= {d for s in cm.cf.news_confirm.streams(tok) for d in s["docs"]}
    used |= {d for s in cm.cs.documents("news", tok)[1] for d in s["docs"]}
    used |= {d for s in cm.cf.documents("news", tok)[1] for d in s["docs"]}
    used |= {d for s in cm.documents("news", tok)[1] for d in s["docs"]}
    return used


def _donor_sources():
    """Ids of the abstracts that gave a sentence to confirm_mix's donor set (its draw, replayed)."""
    order = cm._pubmed_order()
    templates, donors = order[260:300], order[300:]
    pools = {}
    for d in donors:
        for a, e, k in d["spans"]:
            pools.setdefault(k, []).append((d["id"], d["text"][a:e]))
    rng = random.Random(0)
    for k in pools:
        rng.shuffle(pools[k])
    used = set()
    for t in templates:
        seen = set()
        for a, e, k in t["spans"]:
            i = next(i for i, (src, _) in enumerate(pools[k]) if src not in seen)
            src, _ = pools[k].pop(i); seen.add(src); used.add(src)
    return used


def _cut_article(text, rng):
    w = text.split(" ")
    if len(w) < 8:
        return text
    a = rng.randrange(0, len(w) // 2)
    b = rng.randrange(len(w) // 2 + 1, len(w) + 1)
    return " ".join(w[a:b])


def documents(name, tok):
    if name == "news":
        return jd.LISTS["ag_news"], jd.build("ag_news", tok, seed=7, n_streams=12, stream_tokens=1000,
                                             exclude=_used_news(tok))[0]
    if name == "pubmed":
        order = cm._pubmed_order(); gave = _donor_sources()
        return pubmed_rct.STATES, [d for d in order[300:] if d["id"] not in gave][:40]
    used = _used_news(tok) | {d for s in jd.build("ag_news", tok, seed=7, n_streams=12, stream_tokens=1000,
                                                    exclude=_used_news(tok))[0] for d in s["docs"]}
    rng = random.Random(8)
    orig = jd.documents
    def cut_docs(n, t):                     # unused articles only, each cut to a run of whole words
        return {g: [_cut_article(d, rng) for d in v if d not in used] for g, v in orig(n, t).items()}
    jd.documents = cut_docs
    try:
        streams = jd.build("ag_news", tok, seed=8, n_streams=12, stream_tokens=1000)[0]
    finally:
        jd.documents = orig
    return jd.LISTS["ag_news"], [dict(s_, id=s_["id"].replace("ag_news", "cut")) for s_ in streams]


def unit(name):
    return pubmed_rct.UNIT if name == "pubmed" else jd.UNIT


def readers(model, tok, states, u):
    from head_of_state.h2o import (CatalogueH2OReader, CatalogueTargetedH2OReader, H2OReader,
                                   TargetedH2OReader)
    kw = dict(span_kind="sentence", question_text="Which option describes the current sentence?",
              option_names=[f"s{i + 1}" for i in range(len(states))])
    return [H2OReader(model, tok, states, unit=u, **FROZEN), TargetedH2OReader(model, tok, states, **FROZEN, **kw),
            CatalogueH2OReader(model, tok, states, unit=u, names_in_question=True, **FROZEN),
            CatalogueTargetedH2OReader(model, tok, states, names_in_question=True, **FROZEN, **kw)]


def run(name):
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.batched import step_fused
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    states, docs = documents(name, tok)
    rs = readers(model, tok, states, unit(name))
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{name}.jsonl"
    if f.exists():                          # a run stopped mid-write leaves a partial last line: drop it
        lines = f.read_text().splitlines(keepends=True)
        if lines and not lines[-1].endswith("\n"):
            f.write_text("".join(lines[:-1]))
    done = {json.loads(l)["id"] for l in f.open()} if f.exists() else set()
    with f.open("a") as out:
        for d in docs:
            if d["id"] in done:
                continue
            ids, gold = tokens_and_gold(tok, d["text"], d["spans"])
            for r in rs:
                r.reset()
            t0 = time.time()
            # the old layout's two readers and the faster layout's two in separate passes: rows of similar length,
            # so little of each pass is padding
            rows = [a + b for a, b in ((step_fused(model, rs[:2], x), step_fused(model, rs[2:], x)) for x in ids)]
            secs = time.time() - t0
            rec = {"id": d["id"], "set": name, "n_tokens": len(ids), "gold": gold, "seconds": secs}
            for i, key in enumerate(("q_old", "s_old", "q_new", "s_new")):
                rec[key] = [r[i] for r in rows]
            out.write(json.dumps(rec) + "\n"); out.flush()
            print(f"{name} {d['id']}: {len(ids)} tokens, {1000 * secs / len(ids):.0f} ms/token", flush=True)


def as_probs(rows):
    return np.exp(np.asarray(rows, dtype=np.float64))


def rise():
    import catalogue_question as cq
    import lag_viterbi as lv
    recs = [r["q"] for n in ("ag_news", "wikisection") for r in map(json.loads, (cq.OUT / f"{n}_names.jsonl").open())]
    return lv.fit_rise(recs)


def decodes(rec, L, r_):
    """{A, B, C: labels} for one document, plus the old main readings and positions."""
    import lag_viterbi as lv
    from head_of_state.refine import refine_switches
    from head_of_state.settle import settled_labels
    pos = np.arange(1, rec["n_tokens"] + 1)
    qo, so, qn, sn = (as_probs(rec[k]) for k in ("q_old", "s_old", "q_new", "s_new"))
    return {"A": refine_switches(settled_labels(qo, pos, L), so), "B": refine_switches(settled_labels(qn, pos, L), sn),
            "C": refine_switches(lv.decode(qn, L, r_), sn)}, qo, pos


def report():
    from head_of_state.metrics import pool, stream_counts
    r_ = rise()
    print("Unread documents; decodes declared beforehand. Cells: token accuracy · switches placed within 16 tokens · "
          "false switches per 1,000 tokens.\n")
    print("| Set | documents | (A) old default | (B) faster method | (C) faster method, lag-aware | ms per token, all four "
          "readers |\n|---|---|---|---|---|---|")
    for name in SETS:
        f = OUT / f"{name}.jsonl"
        if not f.exists():
            continue
        recs = list(map(json.loads, f.open()))
        c = {k: [] for k in "ABC"}; tokens = 0; secs = 0.0
        for r in recs:
            labs, p, pos = decodes(r, DECLARED[name], r_)
            for k in c:
                c[k].append(stream_counts(labs[k], p, r["gold"], pos))
            tokens += r["n_tokens"]; secs += r["seconds"]
        cell = lambda x: (f"{pool(x, tokens)['accuracy']:.3f} · {sum(y['match'][16] for y in x)}/{sum(y['true_b'] for y in x)}"
                          f" · {1000 * sum(y['pred_b'] - y['match'][16] for y in x) / tokens:.1f}")
        print(f"| {name} | {len(recs)} | " + " | ".join(cell(c[k]) for k in "ABC") + f" | {1000 * secs / tokens:.0f} |")


if __name__ == "__main__":
    a = sys.argv
    run(a[a.index("--set") + 1]) if a[1] == "run" else report()
