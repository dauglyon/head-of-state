"""Confirmation on unread CoAuthor sessions: the reader's own per-token predictability, decoded, against the question.

    uv run python -I experiments/confirm_coauthor.py freeze          # parameters from the 18 tuning sessions
    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/confirm_coauthor.py run
    uv run python -I experiments/confirm_coauthor.py report          # results/confirm_coauthor.md

Sessions 20-79 of the seed-0 shuffle (57 with at least one author change), never read. Per session:
  - one plain forward pass (H2OReader's instruction, then the text): each token's log-probability given the text before
    it;
  - the question reader (H2OReader, frozen settings) at every token, one forward pass per token.
Decodes, Viterbi with the per-state mean run lengths measured on sessions 80-279 (person 29.7, model 13.3 tokens):
  (Q) the question's readings;
  (P) predictability: per-token emissions from two Gaussians on the log-probability, fitted by EM without labels on the
      18 tuning sessions; the component with the higher mean log-probability is called "model" (prior knowledge that
      machine-written text is more predictable, not the state descriptions); each token's emissions raised to a, the
      composite-likelihood weight 1 / (1 + 2 sum of the first 16 autocorrelations of the per-token log-likelihood ratio)
      on the tuning sessions. The components are hard- and easy-to-predict tokens, not the authors' distributions.
Frozen in runs/confirm_coauthor/frozen.json before any unread session is read.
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
import coauthor  # noqa: E402
import joined_documents as jd  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "confirm_coauthor"
LENGTHS = [29.7, 13.3]


def emis(x, mu, sd):
    return np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / sd


def freeze():
    X = [np.asarray(json.loads(l)["logp"]) for l in open(RUNS / "coauthor_surprisal" / "tuning.jsonl")]
    allx = np.concatenate(X)
    mu = np.percentile(allx, [30, 80]); sd = np.array([allx.std()] * 2); w = np.array([0.7, 0.3])
    for _ in range(100):
        r = w * emis(allx, mu, sd); r /= r.sum(1, keepdims=True)
        w = r.mean(0); mu = (r * allx[:, None]).sum(0) / r.sum(0)
        sd = np.sqrt((r * (allx[:, None] - mu) ** 2).sum(0) / r.sum(0)) + 1e-3
    o = np.argsort(mu); mu, sd, w = mu[o], sd[o], w[o]            # [person (less predictable), model]
    llr = [np.log(emis(x, mu, sd)[:, 1]) - np.log(emis(x, mu, sd)[:, 0]) for x in X]
    var = np.concatenate([v - v.mean() for v in llr]).var()
    rho = [sum(np.sum((v[:-k] - v.mean()) * (v[k:] - v.mean())) for v in llr if len(v) > k)
           / sum(len(v) - k for v in llr if len(v) > k) / var for k in range(1, 17)]
    a = 1 / (1 + 2 * sum(rho))
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"means": mu.tolist(), "sds": sd.tolist(), "shares": w.tolist(), "a": a, "rho": rho, "lengths": LENGTHS,
            "rule": "the component with the higher mean log-probability is model", "fitted_on": "coauthor tuning (18 sessions)"}
    (OUT / "frozen.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in meta.items() if k != "rho"}))


def run():
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.batched import step_fused
    from head_of_state.h2o import H2OReader
    from head_of_state.harness import tokens_and_gold
    assert (OUT / "frozen.json").exists(), "freeze first"
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    rd = H2OReader(model, tok, coauthor.STATES, unit=jd.UNIT, **FROZEN)
    f = OUT / "confirmation.jsonl"
    done = {json.loads(l)["id"] for l in f.open()} if f.exists() else set()
    with f.open("a") as out:
        for s in coauthor.streams("confirmation"):
            if s["id"] in done:
                continue
            ids, gold = tokens_and_gold(tok, s["text"], s["spans"])
            with torch.no_grad():
                hid = model.model(input_ids=torch.tensor([rd.head_ids + ids], device="cuda")).last_hidden_state[0, len(rd.head_ids) - 1:-1]
                lp = torch.log_softmax(model.get_output_embeddings()(hid).float(), -1)
                lp = lp.gather(1, torch.tensor(ids, device="cuda")[:, None])[:, 0].cpu().numpy()
            rd.reset(); t0 = time.time()
            q = [step_fused(model, [rd], x)[0] for x in ids]
            out.write(json.dumps({"id": s["id"], "gold": gold, "logp": lp.tolist(), "q": q, "seconds": time.time() - t0}) + "\n")
            out.flush()
            print(f"{s['id']}: {len(ids)} tokens", flush=True)


def decodes(rec, meta):
    from head_of_state.settle import settled_labels
    x = np.asarray(rec["logp"]); pos = np.arange(1, len(x) + 1)
    q = np.exp(np.asarray(rec["q"])); q /= q.sum(1, keepdims=True)
    e = emis(x, np.asarray(meta["means"]), np.asarray(meta["sds"])) ** meta["a"]; e /= e.sum(1, keepdims=True)
    return {"Q": settled_labels(q, pos, np.asarray(LENGTHS)), "P": settled_labels(e, pos, np.asarray(LENGTHS))}, e


def report():
    from head_of_state.metrics import pool, stream_counts
    meta = json.loads((OUT / "frozen.json").read_text())
    recs = list(map(json.loads, (OUT / "confirmation.jsonl").open()))
    c = {k: [] for k in ("Q", "P", "person")}; tokens = 0
    for r in recs:
        labs, e = decodes(r, meta); pos = np.arange(1, len(e) + 1)
        for k in ("Q", "P"):
            c[k].append(stream_counts(labs[k], e, r["gold"], pos))
        c["person"].append(stream_counts(np.zeros(len(e), int), e, r["gold"], pos)); tokens += len(e)
    cell = lambda x: (f"{pool(x, tokens)['accuracy']:.3f} · {sum(y['match'][16] for y in x)}/{sum(y['true_b'] for y in x)}"
                      f" · {1000 * sum(y['pred_b'] - y['match'][16] for y in x) / tokens:.1f}")
    print(f"Unread CoAuthor sessions ({len(recs)}). Cells: token accuracy · changes within 16 tokens · false per 1,000.\n")
    print("| always person | (Q) question | (P) predictability |\n|---|---|---|")
    print(f"| {cell(c['person'])} | {cell(c['Q'])} | {cell(c['P'])} |")


if __name__ == "__main__":
    {"freeze": freeze, "run": run, "report": report}[sys.argv[1]]()
