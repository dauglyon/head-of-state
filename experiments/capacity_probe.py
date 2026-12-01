"""Is the short-turn failure the model's or the question's? The tool's question at sampled positions, several models.

    uv run --with bitsandbytes python -I experiments/capacity_probe.py <model path or id> [--4bit] [--label NAME]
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
                        pools[(gold[a], b)] += [(di, int(ends[u])) for u in range(a, t) if u >= 16]
                a = t
    rng = random.Random(0)
    out = []
    for (s, b), p in pools.items():
        for di, end in rng.sample(p, min(PER, len(p))):
            out.append({"doc": di, "end": end, "state": s, "band": b})
    return docs, out


def run(path, four_bit, label):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from head_of_state.h2o import TargetedH2OReader
    kw = {}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    r = TargetedH2OReader(model, tok, aci_bench.STATES, span_kind="tokens", max_span=8, rotations=1, stride=1,
                          persist=3, prior_power=0.0, max_ctx=8192, keep_ctx=2048,
                          question_text="Which option do these most recent words belong to?")
    docs, pos = positions()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in pos:
        stream = tok(docs[p["doc"]]["text"][:p["end"]], add_special_tokens=False)["input_ids"]
        r.stream = stream
        span = r._enc(r._span_open()) + r._escape(r._span()) + r._enc(r._span_close())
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
    for f in sorted(OUT.glob("*.json")):
        rows = json.loads(f.read_text())
        e = {(s, b): [x["logp"][1] - x["logp"][0] for x in rows if x["state"] == s and x["band"] == b] for s in (0, 1) for b in BANDS}
        cells = [f"{b}: patient {np.mean(e[(1, b)]):+.2f} doctor {np.mean(e[(0, b)]):+.2f} AUC {auc(e[(1, b)], e[(0, b)]):.2f}"
                 for b in BANDS]
        print(f"{f.stem:22s} " + " | ".join(cells))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else Path(sys.argv[1]).name
        run(sys.argv[1], "--4bit" in sys.argv, label)
