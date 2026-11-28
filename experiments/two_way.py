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


def probe():
    """The card's three two-way probes, one-way and two-way, against the release's recorded two-way answers."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    D = os.environ["H2O_LIGHTNING_PATH"]
    sys.path.insert(0, D)
    import h2o_lightning_shim as shim, pooled_readout as pr
    cfg = json.load(open(os.path.join(D, "serve_config.json")))
    tok = AutoTokenizer.from_pretrained(os.path.join(D, "tokenizer"))
    model = AutoModelForCausalLM.from_pretrained(D, dtype=torch.bfloat16, device_map="cuda").eval()
    rows = pr.read_label_rows(os.path.join(D, cfg["two_way"]["label_rows"]))
    labels = [str(l) for l in cfg["labels"]]
    system, prefill = cfg["prompt"]["system"], cfg["prompt"]["prefill"]
    
    def last_logits(ids, two_way):
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            if two_way:
                T = len(ids)
                mask = {"full_attention": torch.zeros(1, 1, T, T, dtype=torch.bfloat16, device="cuda"), "linear_attention": None}
                out = model(input_ids=x, attention_mask=mask)
            else:
                out = model(input_ids=x)
        return out.logits[0, -1].float()
    
    worst = {True: 0.0, False: 0.0}
    for k, (probe, ref) in enumerate(zip(shim.TWO_WAY_PROBES, cfg["two_way"]["probe_reference"])):
        state = shim.render_state(probe["state"], cfg["prompt"].get("state_compact", True))
        for qid, q in probe["questions"].items():
            names, descs = shim.options_of(q, len(labels))
            labs = labels[:len(names)]
            user = shim.user_turn(state, shim.render_instr(q["instructions"]), names, descs, labs, cfg["prompt"].get("layout", "plain"))
            text = shim.render_chat(system, user, prefill, cfg["prompt"].get("chat_template", True))
            ids = tok(text, add_special_tokens=False)["input_ids"]
            for tw in (False, True):
                lg = last_logits(ids, tw)
                g = torch.tensor([float(torch.logsumexp(lg[rows.group_for(l)], 0)) for l in labs])
                p = torch.softmax(g, 0).numpy()
                r = np.array([ref[qid][n] for n in names])
                worst[tw] = max(worst[tw], float(np.abs(p - r).max()))
                print(f"probe {k} {qid:7s} {'two-way' if tw else 'one-way'}: " + " ".join(f"{n}={v:.3f}" for n, v in zip(names, p)) + "   reference two-way: " + " ".join(f"{n}={v:.3f}" for n, v in zip(names, r)))
    print(f"max |p - reference| one-way {worst[False]:.3f}, two-way {worst[True]:.3f} (card tolerance {cfg['two_way']['probe_tolerance']})")
    


if __name__ == "__main__":
    a = sys.argv
    {"run": lambda: run(a[a.index("--docs") + 1]), "report": report, "probe": probe}[a[1]]()
