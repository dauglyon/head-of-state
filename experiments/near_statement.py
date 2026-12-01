"""How much does a state statement a few tokens before the predicted token move the prediction, in a stream?

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/near_statement.py [--n 2]

The designed emission with the statement kept close: at every token t, for each state k and d = 2, 4, 8, the
log-probability of the actual token t after the approved opening (the catalogue of states), the text up to t - d,
"The next stretch is in state: <k>", and the last d tokens. One cache holds the opening and the text up to t - 8; each
token's 2 x 3 branches run as one batched pass. Doctor-patient encounters test1 31-32 (turns joined; read). Reported per
d: the evidence for the true speaker, log P under the true statement minus under the other, in nats per token, on each
speaker's tokens; about 0.5-0.8 per token is what runs of 8-13 tokens need under the declared lengths.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aci_bench  # noqa: E402
from boundary_statement import STATEMENT  # noqa: E402
from common import RUNS  # noqa: E402

DS = (2, 4, 8)


def main(n):
    import torch
    from transformers import AutoModelForCausalLM
    import joined_documents as jd
    from head_of_state.batched import _run
    from head_of_state.harness import tokens_and_gold
    from head_of_state.next_token import PER_STATE_HEAD
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    states = aci_bench.STATES; names = list(states)
    kinds = "\n".join(f"- {k}: {v}" for k, v in states.items())
    sep = tok.convert_tokens_to_ids("<|endoftext|>")
    opening = ([sep] if isinstance(sep, int) and sep >= 0 else []) + enc(PER_STATE_HEAD.split("The end of")[0].format(kinds=kinds))
    stmt = [enc(STATEMENT.format(name=k)) for k in names]
    D = max(DS)
    rows = []
    for doc in aci_bench.load(n=38, joiner=" ")[30:30 + n]:
        ids, gold = tokens_and_gold(tok, doc["text"], doc["spans"])
        with torch.no_grad():
            out = model(input_ids=torch.tensor([opening], device="cuda"), use_cache=True)
        cache = out.past_key_values
        for t in range(D, len(ids)):                       # before token t the main cache holds the text up to t - D
            inputs = []
            for d in DS:
                for k in range(len(names)):
                    inputs.append(ids[t - D:t - d] + stmt[k] + ids[t - d:t])
            lg = _run(model, [cache] * len(inputs), inputs, keep=False)
            lp = torch.log_softmax(lg, -1)[:, ids[t]].cpu().numpy().reshape(len(DS), len(names))
            rows.append((gold[t], lp))
            with torch.no_grad():                          # advance the main cache by one token: now holds up to t - D + 1
                cache = model(input_ids=torch.tensor([[ids[t - D]]], device="cuda"), use_cache=True,
                              past_key_values=cache).past_key_values
        print(f"{doc['id']}: {len(ids)} tokens", flush=True)
    g = np.asarray([r[0] for r in rows]); L = np.stack([r[1] for r in rows])          # [T, d, k]
    for i, d in enumerate(DS):
        ev = L[:, i, 1] - L[:, i, 0]                                                  # patient minus doctor
        print(f"statement {d} tokens before the predicted token: evidence for the true speaker, nats per token: "
              f"patient's tokens {ev[g == 1].mean():+.3f}, doctor's tokens {-ev[g == 0].mean():+.3f}")
    (RUNS / "near_statement.json").write_text(json.dumps({"gold": g.tolist(), "logp": L.tolist(), "d": DS}))


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 2)
