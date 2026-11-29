"""Ask the reader where its switch is: one question per settled switch, instead of a second reader at every token.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/ask_placement.py run
    uv run python -I experiments/ask_placement.py report        # results/ask_placement.md

Viterbi on the main question reader's saved readings proposes the switches (plain, and lag_viterbi.py's lag-aware
decoder). For each settled switch from A to B at token s, the reader is asked, once it has read 32 tokens past s (or
up to the next switch), in a branch after the text: "The most recent part of the record is <B: description>; before
it, <A: description>. Quote the first few words of the most recent part.", and its answer is opened with a quotation
mark. Every token c from s - 128 to s + 32 (after the previous switch, before the question point) is a candidate
start, with no grid: one pass gives each candidate the probability of its first quoted token, and the 12 best are
scored on their first four quoted tokens in batched passes. The switch moves to the best start. No sentence
boundaries are used. Tuning: the seed-0 news and disease-section streams.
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

OUT = RUNS / "ask_placement"
AHEAD, BACK = 32, 128
SETS = ("ag_news", "wikisection")


def switches(lab):
    return [t for t in range(1, len(lab)) if lab[t] != lab[t - 1]]


def quote_ids(rd, open_ids, open_text, ids, c, n=4):
    """Token ids of the quote starting at stream token c, as they follow the opened quotation mark."""
    full = rd._enc(open_text + rd.tok.decode(ids[c:c + n]).lstrip())
    return full[len(open_ids):] if full[:len(open_ids)] == open_ids else None


WORDING = "last" if "--last" in sys.argv else "part"


def ask(rd, names, states, a, b):
    if WORDING == "last":       # name the one point: the latest change from the old state to the new
        return ("\nquestion: The most recent part of the record is " + f"{names[b]}: {states[names[b]]}"
                + "; the part before it is " + f"{names[a]}: {states[names[a]]}"
                + f". Quote the first few words after the last change from {names[a]} to {names[b]}.")
    return ("\nquestion: The most recent part of the record is " + f"{names[b]}: {states[names[b]]}" + "; before it, "
            + f"{names[a]}: {states[names[a]]}" + ". Quote the first few words of the most recent part.")


def run():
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
        states = jd.LISTS[name]; names = list(states); L = jd.DECLARED[name]
        rd = H2OReader(model, tok, states, unit=jd.UNIT, **FROZEN)
        head, tail_text = rd.head_ids, rd._template()[1]
        recs = {r["id"]: r for r in map(json.loads, jd.out_file(name, 0).open())}
        with (OUT / f"{name}{'_last' if WORDING == 'last' else ''}.jsonl").open("w") as out:
            for s in jd.streams_for(name, tok, 0):
                ids, gold = tokens_and_gold(tok, s["text"], s["spans"])
                p, pos = probs(recs[s["id"]], rotations=1)
                row = {"id": s["id"], "gold": gold, "decodes": {}}
                for dname, lab in (("viterbi", settled_labels(p, pos, L)), ("lag-aware", lv.decode(p, L, rise))):
                    sw = switches(lab); asked = []
                    for i, t in enumerate(sw):
                        prev = sw[i - 1] if i else 0
                        nxt = sw[i + 1] if i + 1 < len(sw) else len(ids)
                        at = min(t + AHEAD, nxt, len(ids))
                        open_text = ask(rd, names, states, int(lab[t - 1]), int(lab[t])) + tail_text + ' "'
                        open_ids = rd._enc(open_text)
                        cands = [c for c in range(max(prev + 1, t - BACK), at)]
                        qs = {c: quote_ids(rd, open_ids, open_text, ids, c) for c in cands}
                        qs = {c: q for c, q in qs.items() if q}
                        prefix = head + ids[:at] + open_ids
                        with torch.no_grad():
                            lg = model(input_ids=torch.tensor([prefix], device="cuda"), logits_to_keep=1).logits[0, -1].float()
                        first = torch.log_softmax(lg, -1).cpu().numpy()
                        top = sorted(qs, key=lambda c: -first[qs[c][0]])[:12]
                        scores = {}
                        for c in top:            # the quote's first four tokens, teacher-forced
                            seq = prefix + qs[c]
                            with torch.no_grad():
                                hid = model.model(input_ids=torch.tensor([seq], device="cuda")).last_hidden_state[0]
                                lp = torch.log_softmax(model.get_output_embeddings()(hid[len(prefix) - 1:-1]).float(), -1)
                            scores[c] = float(lp.gather(1, torch.tensor(qs[c], device="cuda")[:, None]).sum())
                        best = max(scores, key=scores.get) if scores else t
                        asked.append([t, int(best), top, [scores[c] for c in top]])
                    row["decodes"][dname] = {"labels": lab.tolist(), "asked": asked}
                out.write(json.dumps(row) + "\n"); out.flush()
                print(f"{name} {s['id']} done", flush=True)


def moved(lab, asked):
    new = np.asarray(lab).copy()
    for t, c, _, _ in asked:
        if c < t:
            new[c:t] = lab[t]
        elif c > t:
            new[t:c] = lab[t - 1]
    return new


def report():
    from head_of_state.metrics import pool, stream_counts
    print("Seed-0 tuning streams. Cells: token accuracy · switches placed within 16 tokens · false switches per 1,000.\n")
    print("| Streams | Viterbi | Viterbi, placed by asking | lag-aware | lag-aware, placed by asking |\n|---|---|---|---|---|")
    for name in SETS:
        f = OUT / f"{name}{'_last' if WORDING == 'last' else ''}.jsonl"
        if not f.exists():
            continue
        c = {k: [] for k in ("v", "va", "l", "la")}; tokens = 0
        for r in map(json.loads, f.open()):
            g = r["gold"]; K = len(jd.LISTS[name]); flat = np.full((len(g), K), 1 / K); pos = np.arange(1, len(g) + 1)
            for k, dn in (("v", "viterbi"), ("l", "lag-aware")):
                d = r["decodes"][dn]
                c[k].append(stream_counts(np.asarray(d["labels"]), flat, g, pos))
                c[k + "a"].append(stream_counts(moved(d["labels"], d["asked"]), flat, g, pos))
            tokens += len(g)
        cell = lambda x: (f"{pool(x, tokens)['accuracy']:.3f} · {sum(y['match'][16] for y in x)}/{sum(y['true_b'] for y in x)}"
                          f" · {1000 * sum(y['pred_b'] - y['match'][16] for y in x) / tokens:.1f}")
        print(f"| {name} | " + " | ".join(cell(c[k]) for k in ("v", "va", "l", "la")) + " |")


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else report()
