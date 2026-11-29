"""Ask for the state and for where its stretch began in the same branch, at every token.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/ask_every_token.py run
    uv run python -I experiments/ask_every_token.py report        # results/ask_every_token.md

The question readout's branch at every token (H2OReader, frozen settings) continues after its "Answer:" with the
state the reader gave at the previous token, closes the turn, and asks in a new turn: "Quote the first few words of
the most recent part, <state>.", with its answer opened by a quotation mark. One forward pass per token reads both
answer positions: the state reading (the same quantity as H2OReader's, from the same branch prefix) and, at the
quotation mark, the probability of every token; each of the last 128 stream tokens gets the probability of the token
its quote would start with, so every position is a candidate, with no grid. Each settled switch at s (plain Viterbi,
and lag_viterbi.py's lag-aware decoder, on this run's own state readings) is then placed from the readings taken at
tokens s+1 .. s+64 (before the next switch) that name the switch's new state: each position's mean log-probability
over the readings that cover it, and the switch moves to the best position after the previous switch. Tuning: the seed-0 news
and disease-section streams.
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
BACK, AFTER = 128, 64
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
        tail_text = rd._template()[1]                       # "<|im_end|>\n<|im_start|>assistant ... Answer:"
        q1 = rd._enc(rd._question(0) + tail_text)
        base = rd._enc(tail_text)
        sep = next(sp for sp in (" ", "") if all(len(rd._enc(tail_text + sp + L)) == len(base) + 1
                                                 for L in string.ascii_uppercase[:K]))
        letter = {L: rd._enc(tail_text + sep + L)[-1] for L in string.ascii_uppercase[:K]}
        user_open = rd._enc("<|im_end|>\n<|im_start|>user\n")
        opened = rd._enc(tail_text + ' "')
        with (OUT / f"{name}.jsonl").open("w") as out:
            for s in jd.streams_for(name, tok, 0):
                ids, gold = tokens_and_gold(tok, s["text"], s["spans"])
                first = []                                   # the token a quote starting at each position begins with
                for c in range(len(ids)):
                    full = rd._enc(tail_text + ' "' + tok.decode(ids[c:c + 3]).lstrip())
                    first.append(full[len(opened)] if full[:len(opened)] == opened and len(full) > len(opened) else -1)
                rd.reset()
                prev_state = 0
                state_rows, place_rows = [], []
                for t, x in enumerate(ids):
                    rd.stream.append(x); rd._feed([x])
                    n = t + 1
                    q2 = rd._enc(f"question: Quote the first few words of the most recent part, {names[prev_state]}."
                                 + tail_text + ' "')
                    branch = q1 + [letter[string.ascii_uppercase[prev_state]]] + user_open + q2
                    a1 = len(q1) - 1
                    layers = rd.cache.layers
                    saved = [None if (st := rd._linear_state(l)) is None else [z.clone() for z in st] for l in layers]
                    with torch.no_grad():
                        o = model(input_ids=torch.tensor([branch], device="cuda"), use_cache=True,
                                  **{rd._cache_kw: rd.cache})
                    for l, kept in zip(rd.cache.layers, saved):
                        if kept is None:
                            l.crop(-len(branch))
                        else:
                            for live, old in zip(rd._linear_state(l), kept):
                                live.copy_(old)
                    lg = o.logits[0].float()
                    lp1 = torch.log_softmax(lg[a1, [letter[L] for L in string.ascii_uppercase[:K]]] / rd.temperature, -1)
                    lpq = torch.log_softmax(lg[-1], -1)
                    lo = max(0, n - BACK)
                    cand = [first[c] for c in range(lo, n)]
                    vals = lpq[torch.tensor([max(v, 0) for v in cand], device="cuda")].tolist()
                    place_rows.append([prev_state, lo] + [v if f >= 0 else -1e9 for v, f in zip(vals, cand)])
                    state_rows.append(lp1.tolist())
                    prev_state = int(lp1.argmax())
                out.write(json.dumps({"id": s["id"], "n_tokens": len(ids), "gold": gold, "shifts": [0], "stride": 1,
                                      "positions": list(range(1, len(ids) + 1)), "shift_logp": [[r] for r in state_rows],
                                      "place": place_rows}) + "\n"); out.flush()
                print(f"{name} {s['id']} done", flush=True)


def placed(lab, place):
    """Each settled switch moved to the position its quote readings favour (see the module docstring)."""
    lab = np.asarray(lab); new = lab.copy(); T = len(lab)
    sw = [t for t in range(1, T) if lab[t] != lab[t - 1]]
    for i, s in enumerate(sw):
        prev = sw[i - 1] if i else 0
        nxt = sw[i + 1] if i + 1 < len(sw) else T
        tot, cnt = {}, {}
        for t in range(s, min(s + AFTER, nxt)):
            named, lo, *lp = place[t]
            if named != lab[s]:
                continue
            for j, v in enumerate(lp):
                c = lo + j
                if prev < c < T and v > -1e8:
                    tot[c] = tot.get(c, 0.0) + v; cnt[c] = cnt.get(c, 0) + 1
        if not tot:
            continue
        best = max(tot, key=lambda c: tot[c] / cnt[c])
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
    print("Seed-0 tuning streams, one reader asking both questions in one branch per token. Cells: token accuracy · "
          "switches placed within 16 tokens · false switches per 1,000.\n")
    print("| Streams | Viterbi | Viterbi, placed by the readings | lag-aware | lag-aware, placed |\n|---|---|---|---|---|")
    for name in SETS:
        f = OUT / f"{name}.jsonl"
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
