"""Short runs: the ACI-Bench encounters of aci_unsegmented.py (two speakers, turns joined with one space, no line
breaks), read at every token, with the main reader's activations saved for the direction read.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/aci_every_token.py [--set aci|coauthor_tuning]

H2OReader with the frozen settings (a reading at every token, one forward pass per token), test encounters 31-38;
records in run_stream's format to experiments/runs/aci_every_token/no_line_breaks.jsonl; the residual stream after
layers 16, 20 and 24 of one plain pass per encounter (the same instruction, then the text) to
experiments/runs/activations/aci_no_line_breaks/.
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
import aci_bench  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "aci_every_token"
ACTS = RUNS / "activations" / "aci_no_line_breaks"
LAYERS = (16, 20, 24)


def sets(name):
    """(states, unit, streams, records file, activations directory)."""
    if name == "coauthor_tuning":
        import coauthor
        import joined_documents as jd
        return (coauthor.STATES, jd.UNIT, coauthor.streams("tuning"), OUT / "coauthor_tuning.jsonl",
                RUNS / "activations" / "coauthor_tuning")
    return aci_bench.STATES, aci_bench.UNIT, aci_bench.load(n=38, joiner=" ")[30:], OUT / "no_line_breaks.jsonl", ACTS


def main(name="aci"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from head_of_state.batched import step_fused
    from head_of_state.h2o import H2OReader
    from head_of_state.harness import tokens_and_gold
    path = os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b")
    tok = AutoTokenizer.from_pretrained(os.path.join(path, "tokenizer") if os.path.isdir(os.path.join(path, "tokenizer")) else path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    states, unit, streams, rec_file, acts_dir = sets(name)
    rd = H2OReader(model, tok, states, unit=unit, **FROZEN)
    OUT.mkdir(parents=True, exist_ok=True); acts_dir.mkdir(parents=True, exist_ok=True)
    acts = {L: {} for L in LAYERS}; meta = {}
    with rec_file.open("w") as f:
        for s in streams:
            ids, gold = tokens_and_gold(tok, s["text"], s["spans"])
            with torch.no_grad():
                hs = model.model(input_ids=torch.tensor([rd.head_ids + ids], device="cuda"), output_hidden_states=True).hidden_states
            for L in LAYERS:
                acts[L][str(s["id"])] = hs[L][0, len(rd.head_ids):].to(torch.float16).cpu().numpy()
            del hs
            meta[str(s["id"])] = {"n_tokens": len(ids), "gold": gold}
            rd.reset(); t0 = time.time()
            rows = [[step_fused(model, [rd], x)[0]] for x in ids]
            f.write(json.dumps({"id": s["id"], "n_tokens": len(ids), "gold": gold, "shifts": [0], "stride": 1,
                                "positions": list(range(1, len(ids) + 1)), "shift_logp": rows,
                                "seconds": time.time() - t0}) + "\n"); f.flush()
            print(f"{s['id']}: {len(ids)} tokens", flush=True)
    for L in LAYERS:
        np.savez(acts_dir / f"acts_layer{L}.npz", **acts[L])
    (acts_dir / "meta.json").write_text(json.dumps({"layers": LAYERS, "head_tokens": len(rd.head_ids), "docs": meta}))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "aci")
