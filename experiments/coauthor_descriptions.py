"""CoAuthor: state descriptions that name a visible cue, with the stream guide B (guide_variants.py), tuning sessions.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/coauthor_descriptions.py

The person's text has typos and uneven phrasing; GPT-3's suggestions are fluent and error-free. Descriptions written for
this test; the question reader at every token, unit "the last few words", Viterbi with per-state mean lengths.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import coauthor  # noqa: E402
import guide_variants as gv  # noqa: E402
import joined_documents as jd  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

STATES = {
    "person": "text the person typed themselves: it may have typos, missing or doubled letters, odd punctuation and "
              "uneven or awkward phrasing",
    "model": "text suggested by an AI writing assistant (GPT-3) and accepted: fluent, polished and free of typos, "
             "smoothly continuing what came before",
}


def main():
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.batched import step_fused
    from head_of_state.h2o import H2OReader
    from head_of_state.harness import tokens_and_gold
    from head_of_state.metrics import pool, stream_counts
    from head_of_state.settle import settled_labels
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    rd = H2OReader(model, tok, STATES, unit="the last few words", guide=gv.GUIDES["B"], **FROZEN)
    c = []; tokens = 0; pm = {0: [], 1: []}
    out = RUNS / "coauthor_descriptions.jsonl"
    with out.open("w") as f:
        for d in coauthor.streams("tuning"):
            ids, gold = tokens_and_gold(tok, d["text"], d["spans"]); rd.reset()
            q = [step_fused(model, [rd], x)[0] for x in ids]
            f.write(json.dumps({"id": d["id"], "gold": gold, "q": q}) + "\n"); f.flush()
            p = np.exp(np.asarray(q)); p /= p.sum(1, keepdims=True); g = np.asarray(gold); pos = np.arange(1, len(g) + 1)
            c.append(stream_counts(settled_labels(p, pos, np.array([29.7, 13.3])), p, gold, pos)); tokens += len(g)
            pm[0] += list(p[g == 0, 1]); pm[1] += list(p[g == 1, 1])
    print(f"mean P(model): on GPT-3's tokens {np.mean(pm[1]):.3f}, on the person's {np.mean(pm[0]):.3f}")
    print(f"accuracy {pool(c, tokens)['accuracy']:.3f} · {sum(x['match'][16] for x in c)}/{sum(x['true_b'] for x in c)} · "
          f"{1000 * sum(x['pred_b'] - x['match'][16] for x in c) / tokens:.1f} (always person 0.72)")


if __name__ == "__main__":
    main()
