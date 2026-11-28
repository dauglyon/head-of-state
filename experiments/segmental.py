"""Segmental decoding over question readings of candidate segments, each read alone.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/segmental.py run --docs tuning [--one-way]
    uv run python -I experiments/segmental.py report          # results/segmental.md

Three findings combined (docs/LOG.md, 2026-11-26/27): readings taken after a switch are held back by the earlier
text, and re-reading the new segment with nothing before it was worth +5 to +9 points (upper bound); counting a
question reading at every token overcounts consecutive, nearly identical readings, while the evidence a stretch of
text gives is one judgement of that stretch; switches placed at sentences improved accuracy on unread documents.
So: candidate segments are spans of whole sentences (from a sentence start to a later sentence start, at most
MAX_FACTOR x the declared length L); each span is read once, alone (the question readout's instruction, the span as the
record, the question), two-way unless --one-way. A span's score for state k is its segment likelihood by Bayes' rule,
log P(span | k) = log P(span alone) + log P(k | span) - log P(k): P(k | span) is the reading, P(k) flat, and P(span
alone) the model's own one-way likelihood of the span's tokens after the instruction with nothing before them. The
text term is what makes a split cost something: two segments read alone lose what the first would have helped predict
in the second, the cross-segment PMI that Wagner et al. 2022 (App. A) segment with; across a true switch that loss is
small. Without it a split can gain at most log K per segment from the capped readings, less than the duration
prior's cost of a segment, and the decoder never splits. A semi-Markov
decoder (dynamic programming over span ends, the segment-level decoding of Eisenstein & Barzilay 2008) picks the
segmentation and states, with a geometric duration prior of mean L, neighbouring segments in different states and the
other K - 1 states equally likely after a switch. Every token takes its segment's state.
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
import joined_documents as jd  # noqa: E402
import pubmed_rct  # noqa: E402
import two_way  # noqa: E402
from common import RUNS  # noqa: E402
from confirm_sentence import sentence_starts  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "segmental"
DECLARED = {"news": 270.0, "articles": 184.0, "pubmed": 30.0}
MAX_FACTOR = 4


def boundaries(tok, ids):
    """Sentence starts (token indices, 0 first) plus the stream's end."""
    allow = sentence_starts(tok, ids)
    return [t for t in range(len(ids)) if allow[t]] + [len(ids)]


def causal_pass(model, seq, h, n, chunk=256):
    """One one-way pass over instruction + span + question: (logits at the last position, log-likelihood of the span's
    n tokens after the instruction). The output layer is applied in chunks to bound memory."""
    import torch
    with torch.no_grad():
        x = torch.tensor([seq], device="cuda")
        hid = model.model(input_ids=x).last_hidden_state[0]
        head = model.get_output_embeddings()
        last = head(hid[-1:]).float()[0]
        total = 0.0
        for a in range(h - 1, h - 1 + n, chunk):
            e = min(a + chunk, h - 1 + n)
            lp = torch.log_softmax(head(hid[a:e]).float(), -1)
            total += float(lp.gather(1, x[0, a + 1:e + 1, None]).sum())
    return last, total


def run(which, two):
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.h2o import H2OReader
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{which}_{'two_way' if two else 'one_way'}.jsonl"
    done = {json.loads(l)["id"] for l in f.open()} if f.exists() else set()
    with f.open("a") as out:
        for s, (states, docs) in two_way.documents(which, tok).items():
            reader = H2OReader(model, tok, states, unit=pubmed_rct.UNIT if s == "pubmed" else jd.UNIT, **FROZEN)
            branch, Lmax = reader.branches[0], int(MAX_FACTOR * DECLARED[s])
            for d in docs:
                if d["id"] in done:
                    continue
                ids, gold = tokens_and_gold(tok, d["text"], d["spans"])
                b = boundaries(tok, ids)
                spans, t0 = [], time.time()
                h = len(reader.head_ids)
                for i in range(len(b) - 1):
                    for j in range(i + 1, len(b)):
                        if b[j] - b[i] > Lmax and j > i + 1:
                            break
                        seq = reader.head_ids + ids[b[i]:b[j]] + branch
                        last, text_lp = causal_pass(model, seq, h, b[j] - b[i])
                        lg = two_way.two_way_logits(model, seq) if two else last
                        lp = torch.log_softmax(lg[reader.letters] / reader.temperature, dim=-1)
                        spans.append([b[i], b[j], lp.tolist(), text_lp])
                out.write(json.dumps({"set": s, "id": d["id"], "n_tokens": len(ids), "gold": gold, "spans": spans,
                                      "two_way": two, "seconds": time.time() - t0}) + "\n"); out.flush()
                print(f"{s} {d['id']}: {len(spans)} spans, {time.time() - t0:.0f} s", flush=True)


def decode(rec, K, L):
    """Semi-Markov Viterbi over the read spans; returns a label per token."""
    T = rec["n_tokens"]
    by_end = {}
    for a, e, lp, text_lp in rec["spans"]:
        # log P(span | k) = log P(span alone) + log P(k | span) - log(1/K)
        by_end.setdefault(e, []).append((a, np.asarray(lp) + np.log(K) + text_lp))
    stay, leave = np.log(1 - 1 / L), np.log(1 / L)
    switch = np.log(1 / (K - 1))
    best = {0: np.zeros(K)}; back = {}
    for e in sorted(by_end):
        cand = []
        for a, sc in by_end[e]:
            if a not in best:
                continue
            dur = (e - a - 1) * stay + leave
            prev = best[a]
            if a == 0:
                into = np.zeros(K)
                arg = np.full(K, -1)
            else:      # the previous segment's state must differ: best over k' != k
                order = np.argsort(-prev)
                top, second = order[0], order[1]
                into = np.where(np.arange(K) == top, prev[second], prev[top]) + switch
                arg = np.where(np.arange(K) == top, second, top)
            cand.append((into + sc + dur, a, arg))
        if not cand:
            continue
        tot = np.stack([c[0] for c in cand])
        k_best = tot.argmax(0)
        best[e] = tot[k_best, np.arange(K)]
        back[e] = [(cand[k_best[k]][1], int(cand[k_best[k]][2][k])) for k in range(K)]
    lab = np.zeros(T, int)
    e, k = T, int(best[T].argmax())
    while e > 0:
        a, kp = back[e][k]
        lab[a:e] = k
        e, k = a, kp
    return lab


def report():
    from head_of_state.decoders import probs
    from head_of_state.metrics import pool, stream_counts
    from head_of_state.settle import settled_labels
    import wording_screen as ws
    one_way = {}
    for r in map(json.loads, jd.out_file("ag_news", 0).open()):
        one_way[("news", r["id"])] = r
    for r in map(json.loads, (ws.OUT / "jev__h2o-lightning-4b.jsonl").open()):
        one_way.setdefault((r["set"], r["id"]), r)
    K = {"news": len(jd.LISTS["ag_news"]), "articles": 10, "pubmed": len(pubmed_rct.STATES)}
    print("Tuning documents. Cells: token accuracy · switches placed within 16 tokens · false switches per 1,000 tokens.\n")
    for f in sorted(OUT.glob("*.jsonl")):
        recs = list(map(json.loads, f.open()))
        print(f"{f.stem}\n\n| Set | documents | question readout every token, Viterbi (one-way) | segmental, spans read alone |\n|---|---|---|---|")
        for s, L in DECLARED.items():
            rs = [r for r in recs if r["set"] == s]
            if not rs:
                continue
            a, b = [], []; tokens = 0
            for r in rs:
                o = one_way[(s, r["id"])]; p, pos = probs(o, rotations=1)
                a.append(stream_counts(settled_labels(p, pos, L), p, o["gold"], pos))
                pos2 = np.arange(1, r["n_tokens"] + 1)
                b.append(stream_counts(decode(r, K[s], L), np.full((r["n_tokens"], K[s]), 1 / K[s]), r["gold"], pos2))
                tokens += r["n_tokens"]
            cell = lambda c: (f"{pool(c, tokens)['accuracy']:.3f} · {sum(x['match'][16] for x in c)}/{sum(x['true_b'] for x in c)}"
                              f" · {1000 * sum(x['pred_b'] - x['match'][16] for x in c) / tokens:.1f}")
            print(f"| {s} | {len(rs)} | {cell(a)} | {cell(b)} |")
        print()


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "run":
        run(a[a.index("--docs") + 1], "--one-way" not in a)
    else:
        report()
