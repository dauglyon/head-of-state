"""The question readout read two-way (bidirectional attention), as H2O-Lightning's card recommends.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/two_way.py probe      # check against the card's references
    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/two_way.py run --docs tuning
    uv run python -I experiments/two_way.py report                                   # results/two_way.md

H2O-Lightning-4B was trained to read a prompt one-way (causal) and two-way: bidirectional attention on its
full-attention layers, the Gated DeltaNet layers causal (card, "Two-way reading"; "Two-way reads better: the answer
position sees the whole prompt"). In transformers the full-attention layers take their own mask: an all-zero 4D mask
makes them read in both directions, the DeltaNet layers stay causal. Checked against the card's three recorded two-way
probe answers (serve_config.json two_way.probe_reference): max difference 0.009 (tolerance 0.05); one-way differs by
0.100 (`probe`). A two-way reading cannot reuse a cache of the stream (every stream token attends to the question), so
each reading is one full pass over the instruction, the stream so far and the question. Same question, options,
temperature and letters as the one-way readout (head_of_state.h2o.H2OReader, frozen settings); records in run_stream's
format, so every decoder applies unchanged.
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
import wording_screen as ws  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "two_way"


def two_way_logits(model, ids):
    import torch
    T = len(ids)
    mask = {"full_attention": torch.zeros(1, 1, T, T, dtype=torch.bfloat16, device="cuda"), "linear_attention": None}
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids], device="cuda"), attention_mask=mask, logits_to_keep=1).logits[0, -1].float()


def read_stream(reader, model, tok, stream, two_way=True):
    """A run_stream-format record: at every token, the question over the stream so far, read two-way."""
    import torch
    from head_of_state.harness import tokens_and_gold
    ids, gold = tokens_and_gold(tok, stream["text"], stream["spans"])
    branch = reader.branches[0]
    rows = []
    t0 = time.time()
    for t in range(1, len(ids) + 1):
        seq = reader.head_ids + ids[:t] + branch
        if two_way:
            lg = two_way_logits(model, seq)
        else:
            with torch.no_grad():
                lg = model(input_ids=torch.tensor([seq], device="cuda"), logits_to_keep=1).logits[0, -1].float()
        lp = torch.log_softmax(lg[reader.letters] / reader.temperature, dim=-1)
        rows.append([[float(lp[k]) for k in range(reader.K)]])      # one ordering, state order (shift 0)
    return {"id": stream["id"], "n_tokens": len(ids), "gold": gold, "shifts": [0], "positions": list(range(1, len(ids) + 1)),
            "shift_logp": rows, "stride": 1, "seconds": time.time() - t0}


def documents(which, tok):
    if which == "tuning":
        news = jd.streams_for("ag_news", tok, 0)
        sc = ws.screen_docs(tok)
        return {"news": (jd.LISTS["ag_news"], news), "articles": sc["articles"], "pubmed": sc["pubmed"]}
    raise ValueError(which)


def run(which):
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.h2o import H2OReader
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{which}.jsonl"
    done = {json.loads(l)["id"] for l in f.open()} if f.exists() else set()
    with f.open("a") as out:
        for s, (states, docs) in documents(which, tok).items():
            reader = H2OReader(model, tok, states, unit=pubmed_rct.UNIT if s == "pubmed" else jd.UNIT, **FROZEN)
            for d in docs:
                if d["id"] in done:
                    continue
                rec = dict(read_stream(reader, model, tok, d), set=s)
                out.write(json.dumps(rec) + "\n"); out.flush()
                print(f"{s} {d['id']}: {rec['n_tokens']} tokens, {1000 * rec['seconds'] / rec['n_tokens']:.0f} ms/token", flush=True)


def report():
    from head_of_state.decoders import probs
    from head_of_state.metrics import pool, stream_counts
    from head_of_state.settle import settled_labels
    one_way = {}
    for r in map(json.loads, jd.out_file("ag_news", 0).open()):
        one_way[("news", r["id"])] = r
    for r in map(json.loads, (ws.OUT / "jev__h2o-lightning-4b.jsonl").open()):
        one_way.setdefault((r["set"], r["id"]), r)
    L = {"news": 270.0, "articles": 184.0, "pubmed": 30.0}
    recs = list(map(json.loads, (OUT / "tuning.jsonl").open()))
    print("Tuning documents. Viterbi with the declared length on the question readout's readings. Cells: token accuracy "
          "· switches placed within 16 tokens · false switches per 1,000 tokens.\n")
    print("| Set | documents | one-way (as before) | two-way |\n|---|---|---|---|")
    for s in L:
        rs = [r for r in recs if r["set"] == s]
        if not rs:
            continue
        a, b = [], []; tokens = 0
        for r in rs:
            o = one_way[(s, r["id"])]
            for rec, cs in ((o, a), (r, b)):
                p, pos = probs(rec, rotations=1)
                cs.append(stream_counts(settled_labels(p, pos, L[s]), p, rec["gold"], pos))
            tokens += r["n_tokens"]
        cell = lambda c: (f"{pool(c, tokens)['accuracy']:.3f} · {sum(x['match'][16] for x in c)}/{sum(x['true_b'] for x in c)}"
                          f" · {1000 * sum(x['pred_b'] - x['match'][16] for x in c) / tokens:.1f}")
        print(f"| {s} | {len(rs)} | {cell(a)} | {cell(b)} |")


# The card's three two-way probes and the prompt pieces they need, copied from the model checkout's
# h2o_lightning_shim.py (TWO_WAY_PROBES, render_state, options_of, user_turn, render_chat), so that no code from the
# downloaded checkout runs; the label-row file is read as data (its JSON header's "groups": label -> token ids).
TWO_WAY_PROBES = [
    {"state": {"ticket": "Checkout returns HTTP 500 for every customer since 09:12.", "plan": "enterprise"},
     "questions": {"outage": {"type": "noul", "instructions": "Is this a full outage?", "criteria": {"true": "yes", "false": "no"}},
                   "team": {"type": "choice", "instructions": "Which team should take it?",
                            "criteria": {"payments": "Payments", "web": "Web frontend", "support": "Customer support"}}}},
    {"state": "The parcel left the depot on Monday, was scanned in Lyon on Tuesday and has not moved since.",
     "questions": {"lost": {"type": "noul", "instructions": "Should the parcel be declared lost?",
                            "criteria": {"true": "yes", "false": "no"}},
                   "next": {"type": "choice", "instructions": "What should happen next?",
                            "criteria": {"wait": "Wait two more days", "trace": "Open a trace with the carrier",
                                         "refund": "Refund the customer now"}}}},
    {"state": {"review": "Battery lasts two days, screen is dim outdoors, support replaced it once without fuss.", "stars": 3},
     "questions": {"tone": {"type": "score", "instructions": "How positive is the review?", "criteria": ["Negative", "Mixed", "Positive"]},
                   "issue": {"type": "choice", "instructions": "What is the main complaint?",
                             "criteria": {"battery": "Battery", "screen": "Screen", "support": "Support", "none": "No complaint"}}}},
]
CHATML = {"system": "<|im_start|>system\n{content}<|im_end|>\n", "user": "<|im_start|>user\n{content}<|im_end|>\n",
          "generation": "<|im_start|>assistant\n<think>\n\n</think>\n\n"}


def _options(q):
    c = q.get("criteria")
    if q["type"] == "noul":
        return ["true", "false"], [c["true"], c["false"]]
    if q["type"] == "score":
        return [str(i) for i in range(len(c))], list(c)
    return list(c), [c[n] for n in c]


def _prompt(cfg, probe, q, labels):
    st = probe["state"]
    state = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False, separators=(",", ":"))
    names, descs = _options(q)
    body = "\n".join(f"{l}) {n}: {d}" for l, n, d in zip(labels, names, descs))
    user = f"record: {state}\nquestion: {q['instructions']}\noptions:\n{body}"
    p = cfg["prompt"]
    return (CHATML["system"].replace("{content}", p["system"].strip()) + CHATML["user"].replace("{content}", user.strip())
            + CHATML["generation"] + p["prefill"]), names


def probe():
    """The card's three two-way probes, one-way and two-way, against the release's recorded two-way answers."""
    import struct
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    D = Path(os.environ["H2O_LIGHTNING_PATH"])
    cfg = json.load((D / "serve_config.json").open())
    with (D / cfg["two_way"]["label_rows"]).open("rb") as fh:       # 8-byte little-endian length, then a JSON header
        (n,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(n).decode("utf-8"))
    groups = {str(l): [int(i) for i in g] for l, g in json.loads(header["__metadata__"]["groups"])}
    tok = AutoTokenizer.from_pretrained(D / "tokenizer")
    model = AutoModelForCausalLM.from_pretrained(D, dtype=torch.bfloat16, device_map="cuda").eval()
    labels = [str(l) for l in cfg["labels"]]
    worst = {True: 0.0, False: 0.0}
    for k, (pb, ref) in enumerate(zip(TWO_WAY_PROBES, cfg["two_way"]["probe_reference"])):
        for qid, q in pb["questions"].items():
            names = _options(q)[0]
            labs = labels[:len(names)]
            text, names = _prompt(cfg, pb, q, labs)
            ids = tok(text, add_special_tokens=False)["input_ids"]
            for tw in (False, True):
                if tw:
                    lg = two_way_logits(model, ids)
                else:
                    with torch.no_grad():
                        lg = model(input_ids=torch.tensor([ids], device="cuda"), logits_to_keep=1).logits[0, -1].float()
                g = torch.tensor([float(torch.logsumexp(lg[groups[l]], 0)) for l in labs])
                p = torch.softmax(g, 0).numpy()
                r = np.array([ref[qid][n] for n in names])
                worst[tw] = max(worst[tw], float(np.abs(p - r).max()))
                print(f"probe {k} {qid:7s} {'two-way' if tw else 'one-way'}: " + " ".join(f"{n}={v:.3f}" for n, v in zip(names, p))
                      + "   reference two-way: " + " ".join(f"{n}={v:.3f}" for n, v in zip(names, r)))
    print(f"max |p - reference| one-way {worst[False]:.3f}, two-way {worst[True]:.3f} "
          f"(card tolerance {cfg['two_way']['probe_tolerance']})")


if __name__ == "__main__":
    a = sys.argv
    {"run": lambda: run(a[a.index("--docs") + 1]), "report": report, "probe": probe}[a[1]]()
