"""Which layers carry the earlier text's hold on the question readout after a switch?

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/holdback_layers.py      # results/holdback_layers.md

H2O-Lightning-4B has 8 full-attention layers (3, 7, ..., 31) and 24 Gated DeltaNet layers. StreamingLLM (Xiao et al.
2024) keeps a few initial "attention sink" tokens plus a rolling window of recent tokens in the attention layers' cache;
on this model that could window only the attention layers, since a DeltaNet state has no per-token removal (Yang et al.
2025, eq. 10). For every true switch in the seed-0 news streams, the question readout (frozen settings) is computed
k = 8, 16, 32, 64 tokens into the new segment, in one full forward pass per reading, four ways:
  in stream   the instruction head, the whole stream so far, the question;
  alone       the head, only the new segment's tokens so far, the question (nothing before the switch);
  attention windowed   the whole stream, but on the full-attention layers the new segment's tokens and the question
              cannot attend to the stream before the switch (the head stays visible, as sinks); the DeltaNet layers
              read everything;
  DeltaNet windowed    the whole stream, but the DeltaNet layers' inputs are zeroed over the stream before the switch
              (their padding mask; the gate still decays the state there, so this is approximate); the attention layers
              read everything.
Reported: the mean probability of the new segment's state, and the share of readings whose likeliest state is it.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joined_documents as jd  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

KS = (8, 16, 32, 64)
CONDITIONS = ("in stream", "alone", "attention windowed", "DeltaNet windowed")


def read(model, reader, seq, h, s_old_end, mode):
    """Letter probabilities at the end of seq = head (h tokens) + stream tokens + question, with the stream's first
    s_old_end tokens hidden from the attention or DeltaNet layers per mode."""
    import torch
    T = len(seq)
    x = torch.tensor([seq], device="cuda")
    kw = {}
    if mode in ("attention windowed", "DeltaNet windowed"):
        old = torch.zeros(T, dtype=torch.bool, device="cuda"); old[h:h + s_old_end] = True
        causal = torch.ones(T, T, dtype=torch.bool, device="cuda").tril()
        if mode == "attention windowed":
            allowed = causal.clone()
            allowed[h + s_old_end:, :] &= ~old[None, :]        # later queries cannot see the old stream
            full = torch.zeros(1, 1, T, T, dtype=torch.bfloat16, device="cuda").masked_fill(~allowed, float("-inf"))
            kw["attention_mask"] = {"full_attention": full, "linear_attention": None}
        else:
            full = torch.zeros(1, 1, T, T, dtype=torch.bfloat16, device="cuda").masked_fill(~causal, float("-inf"))
            lin = (~old).to(torch.long)[None, :]
            kw["attention_mask"] = {"full_attention": full, "linear_attention": lin}
    with torch.no_grad():
        lg = model(input_ids=x, logits_to_keep=1, **kw).logits[0, -1].float()
    return torch.softmax(lg[reader.letters] / reader.temperature, -1).cpu().numpy()


def main():
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.h2o import H2OReader
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    reader = H2OReader(model, tok, jd.LISTS["ag_news"], unit=jd.UNIT, **FROZEN)
    h, branch = len(reader.head_ids), reader.branches[0]
    res = {(c, k): [] for c in CONDITIONS for k in KS}
    for s in jd.streams_for("ag_news", tok, 0):
        ids, gold = tokens_and_gold(tok, s["text"], s["spans"])
        sw = [i for i in range(1, len(gold)) if gold[i] != gold[i - 1]]
        for j, st in enumerate(sw):
            end = sw[j + 1] if j + 1 < len(sw) else len(ids)
            for k in KS:
                if st + k > end:
                    continue
                new = gold[st]
                for c in CONDITIONS:
                    if c == "alone":
                        p = read(model, reader, reader.head_ids + ids[st:st + k] + branch, h, 0, "in stream")
                    else:
                        p = read(model, reader, reader.head_ids + ids[:st + k] + branch, h, st, c)
                    res[(c, k)].append((float(p[new]), int(p.argmax() == new)))
    out = ["Seed-0 news streams, every true switch; the question readout k tokens into the new segment. Cells: mean "
           "probability of the new state / share of readings naming it.\n",
           "| Condition | " + " | ".join(f"k = {k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
    for c in CONDITIONS:
        out.append(f"| {c} | " + " | ".join(
            f"{np.mean([a for a, _ in res[(c, k)]]):.2f} / {np.mean([b for _, b in res[(c, k)]]):.2f} (n={len(res[(c, k)])})"
            for k in KS) + " |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
