"""Ask for the state and for where the most recent part begins at every token, as two questions about the same record.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/ask_every_token.py run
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
NS = (8, 16)                                   # option counts, asked together
SETS = ("ag_news", "wikisection")


def needed(lab, T):
    """Tokens at which placement readings are used: the AFTER tokens after each switch, before the next."""
    sw = [t for t in range(1, T) if lab[t] != lab[t - 1]]
    out = set()
    for i, s in enumerate(sw):
        out.update(range(s, min(s + AFTER, sw[i + 1] if i + 1 < len(sw) else T)))
    return out


def run():
    """Only what placement needs: the state readings are the saved ones (jd.out_file, the same reader and settings);
    the text is fed in chunks between the tokens where a placement reading is used, and there both option counts are
    asked as two rows of one pass."""
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.decoders import probs
    from head_of_state.h2o import H2OReader
    from head_of_state.harness import tokens_and_gold
    from head_of_state.settle import settled_labels
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    tune = [r for name, seed in (("ag_news", 0), ("ag_news", 2), ("wikisection", 0))
            for r in map(json.loads, jd.out_file(name, seed).open())]
    rise = lv.fit_rise(tune)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in SETS:
        states = jd.LISTS[name]; L = jd.DECLARED[name]
        rd = H2OReader(model, tok, states, unit=jd.UNIT, **FROZEN)
        tail_text = rd._template()[1]
        base = rd._enc(tail_text)
        sep = next(sp for sp in (" ", "") if all(len(rd._enc(tail_text + sp + L_)) == len(base) + 1
                                                 for L_ in string.ascii_uppercase[:max(NS) + 1]))
        letter = [rd._enc(tail_text + sep + L_)[-1] for L_ in string.ascii_uppercase[:max(NS) + 1]]
        recs = {r["id"]: r for r in map(json.loads, jd.out_file(name, 0).open())}
        with (OUT / f"{name}.jsonl").open("w") as out:
            for s in jd.streams_for(name, tok, 0):
                ids, gold = tokens_and_gold(tok, s["text"], s["spans"])
                p, pos = probs(recs[s["id"]], rotations=1)
                want = needed(settled_labels(p, pos, L), len(ids)) | needed(lv.decode(p, L, rise), len(ids))
                rd.reset()
                place = {n_: {} for n_ in NS}
                fed = 0
                for t in sorted(want):
                    if t + 1 > fed:
                        rd._feed(ids[fed:t + 1]); fed = t + 1        # the text up to token t, in one pass
                    n = t + 1
                    rows = []
                    for n_ in NS:
                        lo = max(0, n - n_)
                        opts = [f'{string.ascii_uppercase[i]}) "{tok.decode(ids[c:n]).strip()}"' for i, c in enumerate(range(lo, n))]
                        opts.append(f"{string.ascii_uppercase[len(opts)]}) earlier than all of these")
                        rows.append((lo, len(opts), rd._enc("\nquestion: Which option is where the most recent part begins?"
                                                            "\noptions:\n" + "\n".join(opts) + tail_text)))
                    rd.branches = [r_[2] for r_ in rows]
                    for n_, (lo, k, _), lg in zip(NS, rows, rd._branch_all()):
                        lp = torch.log_softmax(lg[letter[:k]] / rd.temperature, -1)
                        place[n_][t] = [lo] + lp.tolist()
                out.write(json.dumps({"id": s["id"], "place": {str(k): v for k, v in place.items()}}) + "\n"); out.flush()
                print(f"{name} {s['id']}: {len(want)} placement readings", flush=True)


def placed(lab, place):
    """Each settled switch moved to the token whose options gathered the most probability after it."""
    lab = np.asarray(lab); new = lab.copy(); T = len(lab)
    sw = [t for t in range(1, T) if lab[t] != lab[t - 1]]
    for i, s in enumerate(sw):
        prev = sw[i - 1] if i else 0
        nxt = sw[i + 1] if i + 1 < len(sw) else T
        mass = {}
        for t in range(s, min(s + AFTER, nxt)):
            if t not in place:
                continue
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
    print("Seed-0 tuning streams; the start asked as a second question with the last N tokens as options. Cells: token "
          "accuracy · switches placed within 16 tokens · false switches per 1,000.\n")
    print("| Streams | Viterbi | placed, N = 8 | placed, N = 16 | lag-aware | placed, N = 8 | placed, N = 16 |\n"
          "|---|---|---|---|---|---|---|")
    for name in SETS:
        f = OUT / f"{name}.jsonl"
        if not f.exists():
            continue
        L = jd.DECLARED[name]
        recs = {r["id"]: r for r in map(json.loads, jd.out_file(name, 0).open())}
        keys = ("v", "v8", "v16", "l", "l8", "l16"); c = {k: [] for k in keys}; tokens = 0
        for r in map(json.loads, f.open()):
            q = recs[r["id"]]; p, pos = probs(q, rotations=1)
            pl = {int(n): {int(t): v for t, v in d.items()} for n, d in r["place"].items()}
            v = settled_labels(p, pos, L); lg = lv.decode(p, L, rise)
            for k, lab in (("v", v), ("v8", placed(v, pl[8])), ("v16", placed(v, pl[16])),
                           ("l", lg), ("l8", placed(lg, pl[8])), ("l16", placed(lg, pl[16]))):
                c[k].append(stream_counts(lab, p, q["gold"], pos))
            tokens += q["n_tokens"]
        cell = lambda x: (f"{pool(x, tokens)['accuracy']:.3f} · {sum(y['match'][16] for y in x)}/{sum(y['true_b'] for y in x)}"
                          f" · {1000 * sum(y['pred_b'] - y['match'][16] for y in x) / tokens:.1f}")
        print(f"| {name} | " + " | ".join(cell(c[k]) for k in keys) + " |")


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else report()
