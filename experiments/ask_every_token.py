"""Ask for the state and for where the most recent part begins at every token, as two questions about the same record.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/ask_every_token.py run --options 8|16
    uv run python -I experiments/ask_every_token.py report        # results/ask_every_token.md

The model card serves several questions about one record as separate branches off the shared record, run together
(h2o_lightning_shim.py: "Several questions about one state are sent concurrently; vLLM's prefix cache shares the
state between them"). Here every token gets two branches off the main reader's cache, read in one batched pass
(StreamStateReader._branch_all): the question readout's state question (H2OReader, frozen settings), and a choice
question "Which option is where the most recent part begins?" whose options are the last N tokens, each shown as the
text from that token to the newest one, plus "earlier than all of these". Each settled switch at s (plain Viterbi,
and lag_viterbi.py's lag-aware decoder, on this run's own state readings) is then placed at the token whose options
gather the most probability, summed over the readings that offered it, within 64 tokens after s and before the next
switch. Tuning: the seed-0 news and disease-section streams.
"""
from __future__ import annotations

import json
import os
import string
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joined_documents as jd  # noqa: E402
import lag_viterbi as lv  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "ask_every_token"
AFTER = 64
N = int(sys.argv[sys.argv.index("--options") + 1]) if "--options" in sys.argv else 8
SETS = ("ag_news", "wikisection")


def run():
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.h2o import H2OReader
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in SETS:
        states = jd.LISTS[name]; names = list(states); K = len(names)
        rd = H2OReader(model, tok, states, unit=jd.UNIT, **FROZEN)
        tail_text = rd._template()[1]
        q1 = rd._enc(rd._question(0) + tail_text)
        base = rd._enc(tail_text)
        sep = next(sp for sp in (" ", "") if all(len(rd._enc(tail_text + sp + L)) == len(base) + 1
                                                 for L in string.ascii_uppercase[:max(K, N + 1)]))
        letter = [rd._enc(tail_text + sep + L)[-1] for L in string.ascii_uppercase[:max(K, N + 1)]]
        with (OUT / f"{name}_N{N}.jsonl").open("w") as out:
            for s in jd.streams_for(name, tok, 0):
                ids, gold = tokens_and_gold(tok, s["text"], s["spans"])
                rd.reset()
                state_rows, place_rows = [], []
                for t, x in enumerate(ids):
                    rd.stream.append(x); rd._feed([x])
                    n = t + 1
                    lo = max(0, n - N)
                    opts = [f'{string.ascii_uppercase[i]}) "{tok.decode(ids[c:n]).strip()}"' for i, c in enumerate(range(lo, n))]
                    opts.append(f"{string.ascii_uppercase[len(opts)]}) earlier than all of these")
                    q2 = rd._enc("\nquestion: Which option is where the most recent part begins?\noptions:\n"
                                 + "\n".join(opts) + tail_text)
                    rd.branches = [q1, q2]
                    lg1, lg2 = rd._branch_all()
                    lp1 = torch.log_softmax(lg1[letter[:K]] / rd.temperature, -1)
                    lp2 = torch.log_softmax(lg2[letter[:len(opts)]] / rd.temperature, -1)
                    state_rows.append(lp1.tolist()); place_rows.append([lo] + lp2.tolist())
                out.write(json.dumps({"id": s["id"], "n_tokens": len(ids), "gold": gold, "shifts": [0], "stride": 1,
                                      "positions": list(range(1, len(ids) + 1)), "shift_logp": [[r] for r in state_rows],
                                      "place": place_rows}) + "\n"); out.flush()
                print(f"{name} {s['id']} done", flush=True)


def placed(lab, place):
    """Each settled switch moved to the token whose options gathered the most probability after it."""
    lab = np.asarray(lab); new = lab.copy(); T = len(lab)
    sw = [t for t in range(1, T) if lab[t] != lab[t - 1]]
    for i, s in enumerate(sw):
        prev = sw[i - 1] if i else 0
        nxt = sw[i + 1] if i + 1 < len(sw) else T
        mass = {}
        for t in range(s, min(s + AFTER, nxt)):
            lo, *lp = place[t]
            for j, v in enumerate(lp[:-1]):              # the last option is "earlier than all of these"
                c = lo + j
                if prev < c < nxt:
                    mass[c] = mass.get(c, 0.0) + float(np.exp(v))
        if not mass:
            continue
        best = max(mass, key=mass.get)
        if best < s:
            new[best:s] = lab[s]
        elif best > s:
            new[s:best] = lab[s - 1]
    return new


def report():
    from head_of_state.decoders import probs
    from head_of_state.metrics import pool, stream_counts
    from head_of_state.settle import settled_labels
    tune = [r for name, seed in (("ag_news", 0), ("ag_news", 2), ("wikisection", 0))
            for r in map(json.loads, jd.out_file(name, seed).open())]
    rise = lv.fit_rise(tune)
    print(f"Seed-0 tuning streams, {N} options; one reader, two questions per token as two branches of one pass. Cells: token accuracy · "
          "switches placed within 16 tokens · false switches per 1,000.\n")
    print("| Streams | Viterbi | Viterbi, placed by the readings | lag-aware | lag-aware, placed |\n|---|---|---|---|---|")
    for name in SETS:
        f = OUT / f"{name}_N{N}.jsonl"
        if not f.exists():
            continue
        L = jd.DECLARED[name]
        c = {k: [] for k in ("v", "vp", "l", "lp")}; tokens = 0
        for r in map(json.loads, f.open()):
            p, pos = probs(r, rotations=1)
            v = settled_labels(p, pos, L); lg = lv.decode(p, L, rise)
            for k, lab in (("v", v), ("vp", placed(v, r["place"])), ("l", lg), ("lp", placed(lg, r["place"]))):
                c[k].append(stream_counts(lab, p, r["gold"], pos))
            tokens += r["n_tokens"]
        cell = lambda x: (f"{pool(x, tokens)['accuracy']:.3f} · {sum(y['match'][16] for y in x)}/{sum(y['true_b'] for y in x)}"
                          f" · {1000 * sum(y['pred_b'] - y['match'][16] for y in x) / tokens:.1f}")
        print(f"| {name} | " + " | ".join(cell(c[k]) for k in ("v", "vp", "l", "lp")) + " |")


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else report()
