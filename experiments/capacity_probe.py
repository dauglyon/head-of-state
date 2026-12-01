"""Is the short-turn failure the model's or the question's? The tool's question at sampled positions, several models.

    uv run python -I experiments/capacity_probe.py <model path or id> [--offload] [--per N] [--label NAME]
    uv run python -I experiments/capacity_probe.py report

On turns shorter than about 8 tokens the tool's reader (H2O-Lightning-4B) gives evidence of the wrong sign for both
speakers (docs/LOG.md). Here the same prompt (the tool's: text so far, the last 8 tokens quoted as "most recent text",
"Which option do these most recent words belong to?", the speakers as options) is read by other models at the same
positions: one full forward pass per position, no cache. Positions: doctor-patient encounters test1 31-38 (read),
turns joined with one space; every token is classed by the true run it sits in: patient or doctor, run of 1-4, 5-8 or
17+ tokens; up to 60 positions per class (seed 0). A position is a character offset (the end of a token in
H2O-Lightning's tokenisation), so each model tokenises the same prefix itself. Reported per model and class: the mean
evidence for patient, log P(patient) - log P(doctor), and the AUC of patient against doctor positions within a length
band; the sign on short runs is the question.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aci_bench  # noqa: E402
from common import RUNS  # noqa: E402

OUT = RUNS / "capacity_probe"
BANDS = {"1-4": (1, 4), "5-8": (5, 8), "17+": (17, 10**6)}
PER = 60


def positions():
    import joined_documents as jd
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    docs = aci_bench.load(n=38, joiner=" ")[30:38]
    pools = {(s, b): [] for s in (0, 1) for b in BANDS}
    for di, d in enumerate(docs):
        ids, gold = tokens_and_gold(tok, d["text"], d["spans"])
        ends = np.cumsum([len(tok.decode([i])) for i in ids])
        a = 0
        for t in range(1, len(gold) + 1):
            if t == len(gold) or gold[t] != gold[a]:
                n = t - a
                for b, (lo, hi) in BANDS.items():
                    if lo <= n <= hi:
                        pools[(gold[a], b)] += [(di, int(ends[u]), int(ends[u - 1]), int(ends[min(u + 3, len(ids) - 1)]))
                                                for u in range(a, t) if u >= 16]
                a = t
    rng = random.Random(0)
    out = []
    for (s, b), p in pools.items():
        for di, end, start, end3 in rng.sample(p, min(PER, len(p))):
            out.append({"doc": di, "end": end, "start": start, "end3": end3, "state": s, "band": b})
    return docs, out


QUESTIONS = {   # name: (question, mark this many newest tokens with "|" before them; 0 = no mark)
    "default": ("Which option do these most recent words belong to?", 0),
    "mark1": ("Who is speaking at the word after the mark | ?", 1),
    "mark2": ("Who is speaking in the words after the mark | ?", 2),
    "said1": ("The record is a conversation written out with no speaker labels. Who said the words after the mark | ?", 1),
    "ahead3": ("Who is speaking at the word right after the mark | ?", "ahead3"),   # mark before the token, 3 more tokens shown
}


def run(path, offload, label, per, question="default"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from head_of_state.h2o import TargetedH2OReader
    # bf16 throughout; a model larger than the GPU keeps part of its layers in CPU memory (slower, same arithmetic)
    kw = dict(device_map="auto", max_memory={0: "6GiB", "cpu": "48GiB"}) if offload else dict(device_map="cuda")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, **kw).eval()
    r = TargetedH2OReader(model, tok, aci_bench.STATES, span_kind="tokens", max_span=8, rotations=1, stride=1,
                          persist=3, prior_power=0.0, max_ctx=8192, keep_ctx=2048,
                          question_text=QUESTIONS[question][0])
    mark = QUESTIONS[question][1]
    docs, pos = positions()
    if per < PER:                                  # a subset of the same positions: the first `per` of each class
        seen = {}
        pos = [p for p in pos if seen.setdefault((p["state"], p["band"]), []).append(1) or len(seen[(p["state"], p["band"])]) <= per]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in pos:
        text = docs[p["doc"]]["text"]
        if mark == "ahead3":
            stream = tok(text[:p["end3"]], add_special_tokens=False)["input_ids"]
            r.stream = stream
            n_after = len(tok(text[p["start"]:p["end3"]], add_special_tokens=False)["input_ids"])
            quoted = r._span()
            quoted = quoted[:-n_after] + r._enc(" |") + quoted[-n_after:] if n_after < len(quoted) else quoted
        else:
            stream = tok(text[:p["end"]], add_special_tokens=False)["input_ids"]
            r.stream = stream
            quoted = r._span()
        if mark and mark != "ahead3":
            quoted = quoted[:-mark] + r._enc(" |") + quoted[-mark:]
        span = r._enc(r._span_open()) + r._escape(quoted) + r._enc(r._span_close())
        ids = r.head_ids + stream + span + r._enc(r._options(0) + r._tail_text)
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([ids], device="cuda"), logits_to_keep=1).logits[0, -1].float()
        lp = torch.log_softmax(lg[r.letters] / r.temperature, -1).tolist()
        rows.append(dict(p, logp=lp))
    (OUT / f"{label}.json").write_text(json.dumps(rows))
    print(f"{label}: {len(rows)} positions")


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def report():
    print("evidence for patient, log P(patient) - log P(doctor), mean by true speaker and run length; AUC patient vs doctor")
    files = sorted(OUT.glob("*.json"))
    keep = None
    for f in files:                                # compare every model on the positions all of them read
        k = {(x["doc"], x["end"]) for x in json.loads(f.read_text())}
        keep = k if keep is None else keep & k
    for f in files:
        rows = [x for x in json.loads(f.read_text()) if (x["doc"], x["end"]) in keep]
        e = {(s, b): [x["logp"][1] - x["logp"][0] for x in rows if x["state"] == s and x["band"] == b] for s in (0, 1) for b in BANDS}
        cells = [f"{b}: patient {np.mean(e[(1, b)]):+.2f} doctor {np.mean(e[(0, b)]):+.2f} AUC {auc(e[(1, b)], e[(0, b)]):.2f}"
                 for b in BANDS]
        print(f"{f.stem:22s} " + " | ".join(cells))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else Path(sys.argv[1]).name
        per = int(sys.argv[sys.argv.index("--per") + 1]) if "--per" in sys.argv else PER
        q = sys.argv[sys.argv.index("--question") + 1] if "--question" in sys.argv else "default"
        run(sys.argv[1], "--offload" in sys.argv, label, per, q)
