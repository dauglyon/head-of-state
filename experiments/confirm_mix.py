"""Confirmation on unread documents: the fresh and main readers combined by the product rule, against sentence-placing.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/confirm_mix.py run --set news|pubmed|articles|donor
    uv run python -I experiments/confirm_mix.py report          # results/confirm_mix.md

Declared before any of these documents was read (docs/TEST_SUITE.md, 2026-11-28):
  documents  news      24 streams of about 1,000 tokens built with seed 6 from AG News test articles in none of the
                       seed-0, 2, 3, 4 and 5 streams (different documents, segments of about 270 tokens);
             pubmed    PubMed 20k RCT test abstracts 181-260 of the seed-0 shuffle (1-180 used before; one document,
                       short segments);
             articles  the 12 WikiSection en_disease test articles of stated_sets.py's confirmation sample, whole, in
                       their section order (one document, long segments);
             donor     abstracts 261-300 of the same shuffle with every sentence replaced by a sentence of the same
                       label from another abstract (drawn from 301 on, seed 0, each donor abstract used once per
                       stream): the segment structure and lengths of real abstracts, every sentence from a different
                       document.
  readouts   H2O-Lightning-4B, frozen settings: the main reader; fresh readers at the last 3 sentence starts
             (restart_segmental.read_fresh); the current-sentence readout.
  decodes    all sentence-placed except (1): (1) Viterbi with the declared length; (4) (1) then placed, the reference;
             (5) w = 0: the (segment start, state) decoder on the main reader alone, switches at sentence starts;
             (6) product rule: the same decoder, a new segment's emission while its fresh reader lives the normalised
             geometric mean of the fresh and main readings (Kirchhoff & Bilmes 1999, eq. 1); (7) w = 1: the fresh
             reading alone (confirm_fresh decode 3).
  declared lengths  news 270, pubmed and donor 30, articles 184 (stated_sets.py, from the training articles).
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import confirm_fresh as cf  # noqa: E402
import confirm_sentence as cs  # noqa: E402
import joined_documents as jd  # noqa: E402
import pubmed_rct  # noqa: E402
import restart_segmental as rs  # noqa: E402
import wikisection  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "confirm_mix"
DECLARED = {"news": 270.0, "pubmed": 30.0, "articles": 184.0, "donor": 30.0}
SETS = tuple(DECLARED)


def _pubmed_order():
    s = pubmed_rct.load("test")
    random.Random(0).shuffle(s)
    return s


def donor_streams():
    order = _pubmed_order()
    templates, donors = order[260:300], order[300:]
    pools = {}
    for d in donors:
        for a, e, k in d["spans"]:
            pools.setdefault(k, []).append((d["id"], d["text"][a:e]))
    rng = random.Random(0)
    for k in pools:
        rng.shuffle(pools[k])
    out = []
    for t in templates:
        text, spans, seen = "", [], set()
        for a, e, k in t["spans"]:
            i = next(i for i, (src, _) in enumerate(pools[k]) if src not in seen)
            src, sent = pools[k].pop(i); seen.add(src)
            if text:
                text += " "
            spans.append((len(text), len(text) + len(sent), k)); text += sent
        out.append({"id": f"donor-{t['id']}", "text": text, "spans": spans})
    return out


def documents(name, tok):
    if name == "news":
        used = {d for seed in (0, 2) for s in jd.streams_for("ag_news", tok, seed) for d in s["docs"]}
        used |= {d for s in cf.news_confirm.streams(tok) for d in s["docs"]}
        used |= {d for s in cs.documents("news", tok)[1] for d in s["docs"]}
        used |= {d for s in cf.documents("news", tok)[1] for d in s["docs"]}
        return jd.LISTS["ag_news"], jd.build("ag_news", tok, seed=6, n_streams=24, stream_tokens=1000, exclude=used)[0]
    if name == "pubmed":
        return pubmed_rct.STATES, _pubmed_order()[180:260]
    if name == "donor":
        return pubmed_rct.STATES, donor_streams()
    import stated_sets
    return wikisection.STATES, stated_sets.samples("wiki_articles", tok)["confirmation"]


def unit(name):
    return pubmed_rct.UNIT if name in ("pubmed", "donor") else jd.UNIT


def run(name):
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.h2o import H2OReader, TargetedH2OReader
    from head_of_state.harness import run_stream
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda")
    states, docs = documents(name, tok)
    mk = lambda: H2OReader(model, tok, states, unit=unit(name), **FROZEN)
    main, pool_ = mk(), [mk() for _ in range(rs.B)]
    sent = TargetedH2OReader(model, tok, states, span_kind="sentence", **FROZEN,
                             question_text="Which option describes the current sentence?",
                             option_names=[f"s{i + 1}" for i in range(len(states))])
    OUT.mkdir(parents=True, exist_ok=True)
    ff, fs = OUT / f"{name}_fresh.jsonl", OUT / f"{name}_sentence.jsonl"
    for f in (ff, fs):                     # a run stopped mid-write leaves a partial last line: drop it
        if f.exists():
            lines = f.read_text().splitlines(keepends=True)
            if lines and not lines[-1].endswith("\n"):
                f.write_text("".join(lines[:-1]))
    done_f = {json.loads(l)["id"] for l in ff.open()} if ff.exists() else set()
    done_s = {json.loads(l)["id"] for l in fs.open()} if fs.exists() else set()
    with ff.open("a") as out_f, fs.open("a") as out_s:
        for d in docs:
            if d["id"] not in done_s:
                out_s.write(json.dumps(dict(run_stream(sent, d, tok), set=name)) + "\n"); out_s.flush()
            if d["id"] not in done_f:
                out_f.write(json.dumps(dict(rs.read_fresh(main, pool_, tok, d), set=name)) + "\n"); out_f.flush()
            print(f"{name} {d['id']} done", flush=True)


def combined(rec, rule):
    """A copy of rec whose fresh readings are replaced by the declared combination with the main reading."""
    from head_of_state.decoders import probs
    p, _ = probs(rec, rotations=1)
    out = dict(rec)
    fr = {}
    for s, v in rec["fresh"].items():
        f = np.asarray(v, float); m = np.log(np.maximum(p[int(s):int(s) + len(f)], 1e-12))
        if rule == "main":
            x = m
        elif rule == "product":
            x = 0.5 * f + 0.5 * m
            x = x - np.logaddexp.reduce(x, axis=1, keepdims=True)
        else:
            x = f
        fr[s] = x.tolist()
    out["fresh"] = fr
    return out


def decodes(frec, srec, L, K):
    """{1, 4, 5, 6, 7: labels} for one document, plus the main reader's probabilities and positions."""
    from head_of_state.decoders import probs
    from head_of_state.settle import settled_labels
    p, pos = probs(frec, rotations=1); q, _ = probs(srec, rotations=1)
    assert frec["gold"] == srec["gold"]
    l1 = settled_labels(p, pos, L)
    seg = {r: rs.decode(combined(frec, r), L, K)[1] for r in ("main", "product", "fresh")}
    return {1: l1, 4: cs.place(l1, q), 5: cs.place(seg["main"], q), 6: cs.place(seg["product"], q),
            7: cs.place(seg["fresh"], q)}, p, pos


def report():
    from head_of_state.metrics import pool, stream_counts
    print("Unread documents; decodes declared beforehand. Cells: token accuracy · switches placed within 16 tokens · "
          "false switches per 1,000 tokens.\n")
    print("| Set | documents | (1) main | (4) main + placed | (5) w = 0 | (6) product rule | (7) w = 1 |\n|---|---|---|---|---|---|---|")
    for name in SETS:
        ff, fs = OUT / f"{name}_fresh.jsonl", OUT / f"{name}_sentence.jsonl"
        if not (ff.exists() and fs.exists()):
            continue
        F = {r["id"]: r for r in map(json.loads, ff.open())}
        S = {r["id"]: r for r in map(json.loads, fs.open())}
        ids = [i for i in F if i in S]
        if not ids:
            continue
        K = len(pubmed_rct.STATES if name in ("pubmed", "donor") else
                (wikisection.STATES if name == "articles" else jd.LISTS["ag_news"]))
        c = {k: [] for k in (1, 4, 5, 6, 7)}; tokens = 0
        for i in ids:
            labs, p, pos = decodes(F[i], S[i], DECLARED[name], K)
            for k in c:
                c[k].append(stream_counts(labs[k], p, F[i]["gold"], pos))
            tokens += F[i]["n_tokens"]
        cell = lambda x: (f"{pool(x, tokens)['accuracy']:.3f} · {sum(y['match'][16] for y in x)}/{sum(y['true_b'] for y in x)}"
                          f" · {1000 * sum(y['pred_b'] - y['match'][16] for y in x) / tokens:.1f}")
        print(f"| {name} | {len(ids)} | " + " | ".join(cell(c[k]) for k in (1, 4, 5, 6, 7)) + " |")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "run":
        run(a[a.index("--set") + 1])
    else:
        report()
