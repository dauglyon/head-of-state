"""Air-traffic radio: do descriptions that state radio conventions let the question tell controller from pilot? (tuning)

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/uwb_descriptions.py run
    uv run python -I experiments/uwb_descriptions.py report

The tool's reader (last 8 tokens quoted) with three description sets, stepped together on UWB-ATCC tuning recordings
1-40 (read). D0: experiments/uwb_atcc.py STATES (actions: clearances against readbacks, which share their words). D1:
the callsign convention of radio phraseology (ICAO Doc 9432): a controller's transmission starts with the aircraft's
callsign, a pilot's ends with it. D2: D1 plus typical phrases of each side. Scored: AUC of the evidence within a
recording (does it rank the speakers' tokens), mean of the two speakers' accuracies as read and with each reader's
mean answer divided out.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import uwb_atcc  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "uwb_descriptions"
DESC = {
    "D0": uwb_atcc.STATES,
    "D1": {"controller": "the air traffic controller is speaking: a controller's transmission starts with the aircraft's "
                         "callsign and then gives the instruction (\"CSA 4 8 0 climb FL 1 6 0\")",
           "pilot": "a pilot is speaking: a pilot's transmission repeats the instruction and ends with the aircraft's "
                    "callsign (\"climbing FL 1 6 0 CSA 4 8 0\"), or calls the station by name first (\"Praha radar ...\")"},
    "D2": {"controller": "the air traffic controller is speaking: a controller's transmission starts with the aircraft's "
                         "callsign and then gives the instruction (\"CSA 4 8 0 climb FL 1 6 0\"); controllers say "
                         "\"radar contact\", \"cleared\", \"contact ... on frequency\", \"report\", \"expect\"",
           "pilot": "a pilot is speaking: a pilot's transmission repeats the instruction and ends with the aircraft's "
                    "callsign (\"climbing FL 1 6 0 CSA 4 8 0\"), or calls the station by name first (\"Praha radar ...\"); "
                    "pilots say \"request\", \"ready for departure\", \"with you\", \"wilco\", \"passing\""},
}
L = [20.7, 17.8]


def run():
    import torch
    from transformers import AutoModelForCausalLM
    import joined_documents as jd
    from head_of_state.batched import step_fused
    from head_of_state.h2o import TargetedH2OReader
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    model = AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                 dtype=torch.bfloat16, device_map="cuda").eval()
    rs = [TargetedH2OReader(model, tok, DESC[k], span_kind="tokens", max_span=8, **FROZEN,
                            question_text="Which option do these most recent words belong to?") for k in DESC]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "uwb.jsonl").open("w") as out:
        for d in uwb_atcc.streams("tuning"):
            ids, gold = tokens_and_gold(tok, d["text"], d["spans"])
            for r in rs:
                r.reset()
            rows = [step_fused(model, rs, x) for x in ids]
            out.write(json.dumps({"id": d["id"], "gold": gold, **{k: [x[i] for x in rows] for i, k in enumerate(DESC)}}) + "\n")
    print("done")


def report():
    from head_of_state.settle import settled_labels
    recs = list(map(json.loads, (OUT / "uwb.jsonl").open()))
    for k in DESC:
        lps = [np.asarray(r[k]) for r in recs]
        lean = np.log(np.concatenate([np.exp(x) for x in lps]).mean(0))
        aucs = []
        for r, lp in zip(recs, lps):
            g = np.asarray(r["gold"]); e = lp[:, 1] - lp[:, 0]
            if 0 < g.sum() < len(g):
                p, n = e[g == 1], e[g == 0]
                aucs.append(((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))
        out = []
        for name, sub in (("as read", 0), ("lean divided", lean)):
            ok = {0: [0, 0], 1: [0, 0]}
            for r, lp in zip(recs, lps):
                g = np.asarray(r["gold"]); x = lp - sub; p = np.exp(x - x.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
                lab = settled_labels(p, np.arange(1, len(p) + 1), np.asarray(L))
                for s in (0, 1):
                    ok[s][0] += int(((lab == s) & (g == s)).sum()); ok[s][1] += int((g == s).sum())
            acc = [ok[s][0] / ok[s][1] for s in (0, 1)]
            out.append(f"{name} {acc[0]:.3f} / {acc[1]:.3f} mean {np.mean(acc):.3f}")
        print(f"{k}: mean P(pilot) {np.exp(lean[1]):.2f} · AUC within recordings {np.mean(aucs):.3f} · " + " · ".join(out))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
