"""Human text continued by a language model, human or machine per word (SemEval-2024 Task 8 Subtask C, from M4GT-Bench;
arXiv 2404.14183, best published mean error 15.68 words in placing the change).

    uv run python -I experiments/semeval_c.py       # counts and the per-state mean run lengths (declared part)

Data: data/semeval2024_task8_c/{train,dev,test}.parquet from the Apache-2.0 mirror huggingface.co/datasets/d0rj/
SemEval2024-task8 (the official repository is blocked). Each text is a human-written peer review or essay cut off and
continued by an LLM; `label` is the index of the first machine word in text.split(" "). One stream per text. Parts:
tuning dev 0-39 and confirmation test 0-199 (each split shuffled with seed 0), declared lengths train 0-999. Texts whose
change is at word 0 are left out.
"""
from __future__ import annotations

import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

DATA = common.DATA / "semeval2024_task8_c"
# Descriptions written for this evaluation (not taken from the dataset).
STATES = {
    "person": "a person is writing the text",
    "model": "an AI language model is writing the text, continuing what came before",
}


def texts(split):
    import pandas as pd
    d = pd.read_parquet(DATA / f"{split}.parquet")
    out = []
    for _, r in d.iterrows():
        words = r["text"].split(" ")
        k = int(r["label"])
        if not 0 < k < len(words):
            continue
        cut = len(" ".join(words[:k]))
        out.append({"id": f"semc-{r['id'][:12]}", "text": r["text"], "spans": [(0, cut, 0), (cut + 1, len(r["text"]), 1)]})
    random.Random(0).shuffle(out)
    return out


def streams(which):
    return {"tuning": lambda: texts("dev")[:40], "confirmation": lambda: texts("test")[:200],
            "declared": lambda: texts("train")[:1000]}[which]()


if __name__ == "__main__":
    import joined_documents as jd
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    runs = {0: [], 1: []}
    for s in streams("declared"):
        _, g = tokens_and_gold(tok, s["text"], s["spans"])
        a = 0
        for t in range(1, len(g) + 1):
            if t == len(g) or g[t] != g[a]:
                runs[g[a]].append(t - a); a = t
    print("mean run, person / model:", [round(statistics.mean(runs[k]), 1) for k in (0, 1)],
          "median:", [statistics.median(runs[k]) for k in (0, 1)])
    s = streams("tuning")[0]; c = s["spans"][0][1]
    print(len(streams("tuning")), "tuning texts;", repr(s["text"][c - 80:c]), "|||", repr(s["text"][c:c + 80]))
