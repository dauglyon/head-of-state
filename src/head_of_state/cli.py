"""Head of State: label every token of a text stream with hidden states defined in plain English.

Default readout ("question"): at every token the model is asked, in a temporary branch after the text so far,
which state description fits the last few sentences, and a second branch asks the same about the current sentence.
An HMM-like decoder with sticky transitions turns the first readings into a probability for each state at every
token (forward pass, live) and settled segments (Viterbi over the whole stream); each settled switch is then moved
back to where the current-sentence readings first favoured the new state (head_of_state.refine).

"next-token": the designed emission, the model's prediction of the next token once per state (head_of_state.
next_token); weaker so far.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .reader import DEMO_SEGMENTS, DEMO_STATES, build_stream

DEFAULT_MODEL = "h2oai/h2o-lightning-4b"
# The settings every confirmed result used (experiments/scored_runs.py FROZEN): one option ordering, a reading at
# every token, the cache rebuilt from the last 2,048 tokens when it reaches 8,192.
QUESTION = dict(rotations=1, stride=1, persist=3, prior_power=0.0, max_ctx=8192, keep_ctx=2048)
UNIT = "the last few sentences"


def question_readings(reader, ids):
    """[T, K] state probabilities, one reading per token, from an H2OReader-style reader."""
    from .decoders import probs
    reader.reset()
    rows, positions = [], []
    for t in ids:
        for r in reader.push_tokens([t]):
            rows.append(r.detail); positions.append(r.pos)
    for r in reader.finish():
        rows.append(r.detail); positions.append(r.pos)
    p, _ = probs({"shift_logp": rows, "shifts": reader.shifts, "positions": positions, "stride": 1}, rotations=1)
    return p


def emission_rows(state_logp: list[list[float]], n_tokens: int) -> np.ndarray:
    """Per-token emissions normalised over states, [n_tokens, K]; the first token has no emission (nothing
    precedes it) and gets a flat row."""
    lp = np.asarray(state_logp, dtype=np.float64).reshape(-1, len(state_logp[0]) if state_logp else 1)
    K = lp.shape[1]
    e = np.exp(np.vstack([np.zeros((1, K)), lp - lp.max(1, keepdims=True)]))[:n_tokens]
    return e / e.sum(1, keepdims=True)


def batched_readings(readers, ids, model):
    """[T, K] state probabilities per reader, all readers stepped together (head_of_state.batched)."""
    from .batched import step
    for r in readers:
        r.reset()
    rows = [step(model, readers, t) for t in ids]
    return [np.exp(np.asarray([row[i] for row in rows], dtype=np.float64)) for i in range(len(readers))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="Hugging Face id or local path of a causal language model with a chat template\n"
                         "(default: H2O-Lightning-4B)")
    ap.add_argument("--demo", action="store_true", help="run the built-in support-call stream")
    ap.add_argument("--text", help="path to a text file to label instead of the demo")
    ap.add_argument("--states", help="path to a JSON file {name: description}")
    ap.add_argument("--segment-length", type=float, default=30.0,
                    help="declared typical segment length in tokens (default 30): the transition model")
    ap.add_argument("--readout", choices=["question", "next-token"], default="question",
                    help="question (default): asks at every token which state fits the recent text, and moves each\n"
                         "switch earlier using the same question about the current sentence;\n"
                         "next-token: the designed per-state next-token emission")
    ap.add_argument("--save", help="write the per-token readings, live and settled labels to this JSON file")
    a = ap.parse_args()
    if not (a.demo or a.text):
        ap.error("give --demo or --text")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .metrics import forward_posteriors
    from .next_token import StatedNextTokenReader
    from .settle import online_labels, settled_labels
    sub = os.path.join(a.model, "tokenizer")
    if os.path.isdir(sub):
        tok = AutoTokenizer.from_pretrained(sub)          # H2O-Lightning keeps its tokenizer in a subfolder
    elif "h2o-lightning" in a.model.lower() and not os.path.isdir(a.model):
        tok = AutoTokenizer.from_pretrained(a.model, subfolder="tokenizer")
    else:
        tok = AutoTokenizer.from_pretrained(a.model)
    if not getattr(tok, "chat_template", None):
        ap.error("the model's tokenizer has no chat template; the state questions need one")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, device_map="auto")

    states = json.load(open(a.states)) if a.states else DEMO_STATES
    names = list(states)
    if a.text:
        ids, gold = tok(open(a.text).read(), add_special_tokens=False)["input_ids"], None
    else:
        ids, gold = build_stream(tok, DEMO_SEGMENTS, names)

    pos = np.arange(1, len(ids) + 1)
    if a.readout == "question":
        from .h2o import H2OReader, TargetedH2OReader
        from .refine import refine_switches
        qr = H2OReader(model, tok, states, unit=UNIT, **QUESTION)
        sr = TargetedH2OReader(model, tok, states, span_kind="sentence", **QUESTION,
                               question_text="Which option describes the current sentence?",
                               option_names=[f"s{i + 1}" for i in range(len(states))])
        if len(qr.head_ids) + len(ids) + 512 < QUESTION["max_ctx"]:
            e, q = batched_readings([qr, sr], ids, model)       # both readers in one pass per step
        else:                                                    # long text: one by one, with re-anchoring
            e, q = question_readings(qr, ids), question_readings(sr, ids)
        settled = refine_switches(settled_labels(e, pos, a.segment_length), q)
        saved = {"readings": e.tolist(), "sentence_readings": q.tolist()}
    else:
        reader = StatedNextTokenReader(model, tok, states, form="catalogue")
        state_lp, _ = reader.emissions(ids)
        e = emission_rows(state_lp, len(ids))
        settled = settled_labels(e, pos, a.segment_length)
        saved = {"state_logp": state_lp}
    live = online_labels(e, pos, a.segment_length)
    prob = forward_posteriors(e, 1.0, a.segment_length)

    print(f"{'token':>7} {'text':>16}  {'live state':<16} p")
    for t in range(len(ids)):
        mark = "  <-- switch" if t and live[t] != live[t - 1] else ""
        word = tok.decode([ids[t]]).replace("\n", "\\n")
        print(f"{t + 1:>7} {word!r:>16}  {names[live[t]]:<16} {prob[t].max():.2f}{mark}")
    print("settled segments:")
    start = 0
    for t in range(len(ids)):
        if t == len(ids) - 1 or settled[t + 1] != settled[t]:
            print(f"  tokens {start + 1:>5d}-{t + 1:<5d} {names[settled[t]]}")
            start = t + 1
    if gold:
        g = np.asarray(gold)
        print(f"token accuracy: live {np.mean(live == g):.3f}, settled {np.mean(settled == g):.3f}")
    if a.save:
        with open(a.save, "w") as f:
            json.dump({"states": names, "readout": a.readout, "n_tokens": len(ids), "segment_length": a.segment_length,
                       **saved, "probabilities": prob.tolist(), "live": live.tolist(),
                       "settled": settled.tolist(), "gold": gold}, f)


if __name__ == "__main__":
    main()
