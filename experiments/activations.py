"""Save the main reader's stream activations at several layers, for documents that already have readings on disk.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/activations.py

One forward pass per document (no question branches): the question readout's instruction (H2OReader, frozen
settings) then the stream, the residual stream after layers 6, 8, 10, 12, 16, 20, 24 and 28 of 32 kept for the stream
tokens. Written as experiments/runs/activations/<set>/acts_layer<L>.npz, keyed by document id, one float16 row per
stream token (the layout of experiments/runs/distilled/). Sets, each with readings already saved:
  news_seed0, news_seed2   joined_documents.py streams (readings: jd.out_file, and the sentence readout);
  wiki_articles            stated_sets.py tuning articles (readings: runs/stated_sets/wiki_articles_tuning_question.jsonl);
  pubmed_141_180           the read abstracts of the fresh-reader confirmation (readings: runs/confirm_fresh/).
For the second session's label-free fits: how soon after a switch the true state can be read from these layers.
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
import joined_documents as jd  # noqa: E402
import pubmed_rct  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "activations"
LAYERS = (6, 8, 10, 12, 16, 20, 24, 28)


def sets(tok):
    import stated_sets
    s = pubmed_rct.load("test"); random.Random(0).shuffle(s)
    return {"news_seed0": (jd.LISTS["ag_news"], jd.streams_for("ag_news", tok, 0)),
            "news_seed2": (jd.LISTS["ag_news"], jd.streams_for("ag_news", tok, 2)),
            "wiki_articles": (stated_sets.STATES["wiki_articles"], stated_sets.samples("wiki_articles", tok)["tuning"]),
            "pubmed_141_180": (pubmed_rct.STATES, s[140:180])}


def main():
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.h2o import H2OReader
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    for name, (states, docs) in sets(tok).items():
        head = H2OReader(model, tok, states, unit=jd.UNIT, **FROZEN).head_ids
        acts = {L: {} for L in LAYERS}; meta = {}
        for d in docs:
            ids, gold = tokens_and_gold(tok, d["text"], d["spans"])
            with torch.no_grad():
                out = model.model(input_ids=torch.tensor([head + ids], device="cuda"), output_hidden_states=True)
            for L in LAYERS:                      # hidden_states[L] is the residual stream after layer L
                acts[L][str(d["id"])] = out.hidden_states[L][0, len(head):].to(torch.float16).cpu().numpy()
            meta[str(d["id"])] = {"n_tokens": len(ids), "gold": gold}
        (OUT / name).mkdir(parents=True, exist_ok=True)
        for L in LAYERS:
            np.savez(OUT / name / f"acts_layer{L}.npz", **acts[L])
        (OUT / name / "meta.json").write_text(json.dumps({"layers": LAYERS, "head_tokens": len(head), "docs": meta}))
        print(f"{name}: {len(docs)} documents", flush=True)


if __name__ == "__main__":
    main()
