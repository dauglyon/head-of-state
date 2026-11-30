"""CoAuthor: does the reader's own next-token probability separate the model's text from the person's?

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/coauthor_surprisal.py [--set tuning]

One plain forward pass per session (H2OReader's instruction, then the text; no question): each token's log-probability
under the model given the text before it. Machine-written text is more predictable to a language model, the signal
the published per-token detectors use (arXiv 2607.21458 reports a best median per-document AUC of 0.765 on CoAuthor,
from kernel smoothing over per-token scores). Reported: the median per-document AUC of -surprisal for marking the
model's tokens, raw and smoothed over a window of w tokens (mean of the last w), and the overall share of model tokens.
Exploratory, tuning sessions.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import coauthor  # noqa: E402
import joined_documents as jd  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "coauthor_surprisal"


def auc(score, label):
    pos, neg = score[label], score[~label]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg]); r = allv.argsort().argsort().astype(float) + 1
    for v in np.unique(allv):
        m = allv == v; r[m] = r[m].mean()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main(which="tuning"):
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.h2o import H2OReader
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    head = H2OReader(model, tok, coauthor.STATES, unit=jd.UNIT, **FROZEN).head_ids
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with (OUT / f"{which}.jsonl").open("w") as f:
        for s in coauthor.streams(which):
            ids, gold = tokens_and_gold(tok, s["text"], s["spans"])
            seq = head + ids
            with torch.no_grad():
                hid = model.model(input_ids=torch.tensor([seq], device="cuda")).last_hidden_state[0, len(head) - 1:-1]
                lp = torch.log_softmax(model.get_output_embeddings()(hid).float(), -1)
                lp = lp.gather(1, torch.tensor(ids, device="cuda")[:, None])[:, 0].cpu().numpy()
            f.write(json.dumps({"id": s["id"], "gold": gold, "logp": lp.tolist()}) + "\n")
            rows.append((lp, np.asarray(gold) == 1))
    for w in (1, 4, 8, 16, 32):
        a = []
        for lp, lab in rows:
            sm = np.convolve(lp, np.ones(w) / w, mode="full")[:len(lp)] if w > 1 else lp
            a.append(auc(sm, lab))
        print(f"window {w:2d}: median per-document AUC of the log-probability for the model's tokens {np.nanmedian(a):.3f}"
              f" (per document {np.nanmin(a):.2f}-{np.nanmax(a):.2f})")
    print(f"model share of tokens {np.mean(np.concatenate([l for _, l in rows])):.2f}; mean log-probability: model "
          f"{np.mean(np.concatenate([lp[l] for lp, l in rows])):.2f}, person {np.mean(np.concatenate([lp[~l] for lp, l in rows])):.2f}")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "tuning")
