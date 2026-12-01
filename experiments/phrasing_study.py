"""Question phrasing on the token-level tuning sets: seven ways of asking, read together at every token.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/phrasing_study.py run
    uv run python -I experiments/phrasing_study.py report        # results/phrasing_study.md

Doctor-patient encounters test1 31-33 (turns joined) and CoAuthor tuning sessions 1-6 (read). H2O-Lightning-4B, frozen
settings, all readers stepped together, one forward pass per token. Phrasings (the state descriptions follow as
lettered options in every case):
  P0  "Which state is the most recent part of the record in? Judge only the last few words, not the record as a whole."
  P1  "Which option describes the last word of the record?"
  P2  "Which option describes the last few words of the record?"
  P3  "Which option applies to the words at the very end of the record?"
  P4  "The record stops in the middle. Which option do its final words belong to?"
  P5  P0 with neutral option names (s1, s2) in place of the state names
  P6  the last 8 tokens quoted after the record as "most recent text", then "Which option do these most recent words
      belong to?" (TargetedH2OReader, span of tokens; no boundaries)
Scored: evidence for the true state per token, log P(true) - log P(other), by state (the decoder needs roughly 6 nats
over a run, so about 0.5-0.8 per token for runs of 8-13 tokens); token accuracy and the mean of the per-state accuracies
of Viterbi with the per-state mean run lengths.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aci_bench  # noqa: E402
import coauthor  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "phrasing_study"
Q0 = "Which state is the most recent part of the record in? Judge only {unit}, not the record as a whole."
PHRASINGS = {"P0": Q0,
             "P1": "Which option describes the last word of the record?",
             "P2": "Which option describes the last few words of the record?",
             "P3": "Which option applies to the words at the very end of the record?",
             "P4": "The record stops in the middle. Which option do its final words belong to?"}
SETS = {"aci": (lambda: aci_bench.load(n=38, joiner=" ")[30:33], aci_bench.STATES, [32.6, 13.4]),
        "coauthor": (lambda: coauthor.streams("tuning")[:6], coauthor.STATES, [29.7, 13.3])}
KEYS = ("P0", "P1", "P2", "P3", "P4", "P5", "P6")


def run():
    import torch
    from transformers import AutoModelForCausalLM
    import joined_documents as jd
    from head_of_state.batched import step_fused
    from head_of_state.h2o import H2OReader, TargetedH2OReader
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (docs, states, _) in SETS.items():
        neutral = {f"s{i + 1}": d for i, d in enumerate(states.values())}
        rs = [H2OReader(model, tok, states, unit="the last few words", question_text=PHRASINGS[k], **FROZEN)
              for k in ("P0", "P1", "P2", "P3", "P4")]
        rs.append(H2OReader(model, tok, neutral, unit="the last few words", question_text=Q0, **FROZEN))
        rs.append(TargetedH2OReader(model, tok, states, span_kind="tokens", max_span=8, **FROZEN,
                                    question_text="Which option do these most recent words belong to?"))
        with (OUT / f"{name}.jsonl").open("w") as f:
            for d in docs():
                ids, gold = tokens_and_gold(tok, d["text"], d["spans"])
                for r in rs:
                    r.reset()
                rows = [step_fused(model, rs, x) for x in ids]
                f.write(json.dumps({"id": d["id"], "gold": gold, **{k: [row[i] for row in rows] for i, k in enumerate(KEYS)}}) + "\n")
                f.flush()
                print(f"{name} {d['id']}: {len(ids)} tokens", flush=True)


def report():
    from head_of_state.settle import settled_labels
    lines = ["Tuning documents. Evidence: nats per token for the true state, on each state's tokens. Accuracy: Viterbi "
             "with per-state mean run lengths; token accuracy / mean of the per-state accuracies.\n"]
    for name, (_, states, L) in SETS.items():
        names = list(states)
        recs = list(map(json.loads, (OUT / f"{name}.jsonl").open()))
        lines += [f"\n{name} ({len(recs)} documents)\n",
                  f"| Phrasing | evidence on {names[0]}'s tokens | on {names[1]}'s tokens | token accuracy | mean of per-state |",
                  "|---|---|---|---|---|"]
        for k in KEYS:
            ev = {0: [], 1: []}; ok = {0: [0, 0], 1: [0, 0]}
            for r in recs:
                lp = np.asarray(r[k]); g = np.asarray(r["gold"])
                e = lp[:, 1] - lp[:, 0]
                ev[0] += list(-e[g == 0]); ev[1] += list(e[g == 1])
                p = np.exp(lp); p /= p.sum(1, keepdims=True)
                lab = settled_labels(p, np.arange(1, len(p) + 1), np.asarray(L))
                for s in (0, 1):
                    ok[s][0] += int(((lab == s) & (g == s)).sum()); ok[s][1] += int((g == s).sum())
            acc = (ok[0][0] + ok[1][0]) / (ok[0][1] + ok[1][1]); bal = (ok[0][0] / ok[0][1] + ok[1][0] / ok[1][1]) / 2
            lines.append(f"| {k} | {np.mean(ev[0]):+.2f} | {np.mean(ev[1]):+.2f} | {acc:.3f} | {bal:.3f} |")
    print("\n".join(lines))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
