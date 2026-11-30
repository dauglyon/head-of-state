"""CoAuthor, the designed emission: P(next token | text so far, state k) from one cache per state.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/coauthor_per_state.py [--set aci]

next_token.PerStateCacheReader with the approved opening (the states listed, then "The end of the following text is in
state: <name>"), on the 18 tuning sessions. Reported: per state, the mean log-probability of the actual tokens by true
author; the per-token evidence for "model" over "person" (log P under the model statement minus under the person
statement) as a marker of the model's tokens (median per-document AUC); and Viterbi on it with the per-state lengths.
Exploratory.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import coauthor  # noqa: E402
import joined_documents as jd  # noqa: E402
from coauthor_surprisal import auc  # noqa: E402
from common import RUNS  # noqa: E402

OUT = RUNS / "coauthor_per_state"


def main(name="coauthor"):
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.harness import tokens_and_gold
    from head_of_state.next_token import PerStateCacheReader
    from head_of_state.settle import settled_labels
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    if name == "aci":                     # the 8 doctor-patient encounters of aci_every_token.py, turns joined
        import aci_bench
        states, docs, fname = aci_bench.STATES, aci_bench.load(n=38, joiner=" ")[30:], "aci_tuning.jsonl"
    else:
        states, docs, fname = coauthor.STATES, coauthor.streams("tuning"), "tuning.jsonl"
    rd = PerStateCacheReader(model, tok, states)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with (OUT / fname).open("w") as f:
        for s in docs:
            ids, gold = tokens_and_gold(tok, s["text"], s["spans"])
            st, plain = rd.emissions(ids)
            f.write(json.dumps({"id": s["id"], "gold": gold, "state_logp": st, "plain_logp": plain}) + "\n"); f.flush()
            rows.append((np.asarray(st), np.asarray(gold[1:])))
    if name == "aci":
        return
    S = np.concatenate([r[0] for r in rows]); G = np.concatenate([r[1] for r in rows])
    for k, n in enumerate(coauthor.STATES):
        print(f"under the {n} statement: mean log-probability, person's tokens {S[G == 0, k].mean():.3f}, model's {S[G == 1, k].mean():.3f}")
    ev = [r[0][:, 1] - r[0][:, 0] for r in rows]
    print(f"evidence for model over person per token: mean on person's tokens {np.mean(np.concatenate([e[g == 0] for e, (_, g) in zip(ev, rows)])):+.4f}, "
          f"on model's {np.mean(np.concatenate([e[g == 1] for e, (_, g) in zip(ev, rows)])):+.4f}")
    for w in (1, 9, 17):
        a = [auc(np.convolve(e, np.ones(w) / w, mode="same"), g == 1) for e, (_, g) in zip(ev, rows)]
        print(f"centred window {w}: median per-document AUC {np.nanmedian(a):.3f}")
    ok = tot = 0
    for st, g in rows:
        p = np.exp(st - st.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        lab = settled_labels(p, np.arange(1, len(p) + 1), np.array([29.7, 13.3])); ok += (lab == g).sum(); tot += len(g)
    print(f"Viterbi on the per-state emissions, weight 1: accuracy {ok / tot:.3f} (always person 0.72)")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "coauthor")
