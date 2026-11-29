"""Two controls borrowed from arXiv 2611.28529: shuffled text and a decoy sentence (seed-0 tuning sources).

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/controls.py run
    (counts: the second session's script, fixed before these records are read)

  shuffled  each seed-0 news and disease-section stream with its words (whitespace-separated) in random order
            (seed 0). The text has no topic structure left; a sound reader holds no confident state and the decoder
            reports few switches.
  decoy     each seed-0 news stream with one sentence from an IMDB test review (a film review, in none of the four
            news states) inserted at the sentence boundary nearest the middle of every segment of at least 128
            tokens. The decoy's tokens carry the surrounding segment's state as gold, so a decoder that switches
            there is counted wrong; the inserted spans are recorded.
Readouts as in confirm_sentence.py: the question readout with the frozen settings, and the current-sentence readout.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joined_documents as jd  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "controls"


def shuffled(tok):
    rng = random.Random(0)
    out = []
    for name in ("ag_news", "wikisection"):
        for s in jd.streams_for(name, tok, 0):
            words = s["text"].split()
            rng.shuffle(words)
            text = " ".join(words)
            out.append((name, {"id": s["id"] + "-shuffled", "text": text, "spans": [(0, len(text), 0)]}))
    return out


def decoy(tok):
    rng = random.Random(0)
    reviews = [d for v in jd.documents("imdb", tok).values() for d in v]
    rng.shuffle(reviews)
    sents = [x for r in reviews for x in re.split(r"(?<=[.!?])\s+", r) if 60 <= len(x) <= 200 and "<br" not in x]
    out = []
    for s in jd.streams_for("ag_news", tok, 0):
        text, spans, inserted, shift = s["text"], [], [], 0
        new_text = text
        for a, e, g in s["spans"]:
            a2, e2 = a + shift, e + shift
            seg = new_text[a2:e2]
            if len(tok(seg, add_special_tokens=False)["input_ids"]) >= 128:
                cuts = [m.end() for m in re.finditer(r"[.!?] ", seg)]
                if cuts:
                    c = min(cuts, key=lambda x: abs(x - len(seg) / 2))
                    d = sents.pop() + " "
                    new_text = new_text[:a2 + c] + d + new_text[a2 + c:]
                    inserted.append((a2 + c, a2 + c + len(d)))
                    e2 += len(d); shift += len(d)
            spans.append((a2, e2, g))
        out.append(("ag_news", {"id": s["id"] + "-decoy", "text": new_text, "spans": spans, "decoys": inserted}))
    return out


def run():
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.h2o import H2OReader, TargetedH2OReader
    from head_of_state.harness import run_stream
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    for kind, docs in (("shuffled", shuffled(tok)), ("decoy", decoy(tok))):
        with (OUT / f"{kind}_question.jsonl").open("w") as fq, (OUT / f"{kind}_sentence.jsonl").open("w") as fs:
            for name, d in docs:
                states = jd.LISTS[name]
                q = H2OReader(model, tok, states, unit=jd.UNIT, **FROZEN)
                s = TargetedH2OReader(model, tok, states, span_kind="sentence", **FROZEN,
                                      question_text="Which option describes the current sentence?",
                                      option_names=[f"s{i + 1}" for i in range(len(states))])
                extra = {"list": name, "text": d["text"], "decoys": d.get("decoys", [])}
                fq.write(json.dumps(dict(run_stream(q, d, tok), **extra)) + "\n"); fq.flush()
                fs.write(json.dumps(dict(run_stream(s, d, tok), list=name)) + "\n"); fs.flush()
                print(f"{kind} {d['id']} done", flush=True)


if __name__ == "__main__":
    run()
