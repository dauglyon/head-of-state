"""Several question readers stepped together: one forward pass per token for all their cache updates, and one for all
their question branches, instead of one pass per reader for each.

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/batched_readers.py check     # batched == one by one
    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/batched_readers.py run --set articles|donor|...

A one-token step reads all of the model's weights, about 22 ms on an RTX 3060 for a 4B model, and the confirmation
runs five readers (the main reader, three fresh readers, the current-sentence reader), each paying it separately.
Here the readers' caches are stacked into one batch: key/value tensors left-padded to the longest cache and masked,
DeltaNet conv and recurrent states stacked by row, each row given its own positions. After a cache update the rows are
split back into the readers' caches; after a question branch the stacked copy is discarded, so the readers' caches
hold only the instruction and the text, as when they run one by one. The readings are the same quantity as
H2OReader's and TargetedH2OReader's (letter log-probabilities at their temperature), in the same record formats as
harness.run_stream and restart_segmental.read_fresh, so confirm_mix.decodes applies unchanged; bfloat16 arithmetic
differs slightly with the batch shape (`check` measures by how much).
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import confirm_mix as cm  # noqa: E402
import joined_documents as jd  # noqa: E402
import restart_segmental as rs  # noqa: E402
from confirm_sentence import sentence_starts  # noqa: E402
from scored_runs import FROZEN  # noqa: E402
from head_of_state.batched import step  # noqa: E402


def read_document(model, tok, main, pool_, sent, d):
    """The records restart_segmental.read_fresh (main and fresh readers) and harness.run_stream (sentence reader)
    write for one document, from batched steps."""
    from head_of_state.harness import tokens_and_gold
    ids, gold = tokens_and_gold(tok, d["text"], d["spans"])
    allow = sentence_starts(tok, ids)
    sent.reset(); sent._read(); content_free = sent.last_shift_logp; sent.reset()
    main.reset()
    live, fresh, main_rows, sent_rows = [], {}, [], []
    t0 = time.time()
    for t, x in enumerate(ids):
        if allow[t] and t > 0:
            rd = pool_[0] if len(live) < rs.B else live.pop(0)[1]
            if len(live) < rs.B:
                pool_.append(pool_.pop(0))
            rd.reset()
            live.append((t, rd)); fresh[t] = []
        rows = step(model, [main, sent] + [rd for _, rd in live], x)
        main_rows.append([rows[0]]); sent_rows.append([rows[1]])
        for (st, _), row in zip(live, rows[2:]):
            fresh[st].append(row)
    secs = time.time() - t0
    pos = list(range(1, len(ids) + 1))
    frec = {"id": d["id"], "n_tokens": len(ids), "gold": gold, "shifts": [0], "stride": 1, "positions": pos,
            "shift_logp": main_rows, "sentence_starts": [int(t) for t in np.flatnonzero(allow)],
            "fresh": {str(k): v for k, v in fresh.items()}, "B": rs.B, "seconds": secs, "batched": True}
    srec = {"id": d["id"], "n_tokens": len(ids), "gold": gold, "shifts": [0], "content_free": content_free,
            "positions": pos, "decided": pos, "shift_logp": sent_rows, "seconds": secs, "stride": 1, "batched": True}
    return frec, srec


def readers(model, tok, states, unit):
    from head_of_state.h2o import H2OReader, TargetedH2OReader
    mk = lambda: H2OReader(model, tok, states, unit=unit, **FROZEN)
    sent = TargetedH2OReader(model, tok, states, span_kind="sentence", **FROZEN,
                             question_text="Which option describes the current sentence?",
                             option_names=[f"s{i + 1}" for i in range(len(states))])
    return mk(), [mk() for _ in range(rs.B)], sent


def load():
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b"),
                                                dtype=torch.bfloat16, device_map="cuda").eval()


def check(n_tokens=80):
    """The first n_tokens of a disease-section stream, batched against the readers run one by one."""
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer(); model = load()
    s = jd.streams_for("wikisection", tok, 0)[0]
    d = dict(s, text=s["text"]); ids, _ = tokens_and_gold(tok, s["text"], s["spans"])
    cut = len(tok.decode(ids[:n_tokens]))
    d = {"id": "check", "text": s["text"][:cut], "spans": [(a, min(e, cut), g) for a, e, g in s["spans"] if a < cut]}
    main, pool_, sent = readers(model, tok, jd.LISTS["wikisection"], jd.UNIT)
    t0 = time.time(); fb, sb = read_document(model, tok, main, pool_, sent, d); tb = time.time() - t0
    main, pool_, sent = readers(model, tok, jd.LISTS["wikisection"], jd.UNIT)
    from head_of_state.harness import run_stream
    t0 = time.time(); fo = rs.read_fresh(main, pool_, tok, d); so = run_stream(sent, d, tok); to = time.time() - t0
    dm = np.abs(np.asarray(fb["shift_logp"]) - np.asarray(fo["shift_logp"])).max()
    ds = np.abs(np.asarray(sb["shift_logp"]) - np.asarray(so["shift_logp"])).max()
    df = max(np.abs(np.asarray(fb["fresh"][k]) - np.asarray(fo["fresh"][k])).max() for k in fo["fresh"])
    agree = np.mean(np.asarray(fb["shift_logp"])[:, 0].argmax(1) == np.asarray(fo["shift_logp"])[:, 0].argmax(1))
    print(f"{fb['n_tokens']} tokens: batched {tb:.1f} s, one by one {to:.1f} s ({to / tb:.1f}x)")
    print(f"max |difference| in letter log-probabilities: main {dm:.4f}, fresh {df:.4f}, sentence {ds:.4f}; "
          f"main reader's likeliest state agrees on {agree:.0%} of tokens")


def run(name):
    tok = jd.tokenizer(); model = load()
    states, docs = cm.documents(name, tok)
    main, pool_, sent = readers(model, tok, states, cm.unit(name))
    cm.OUT.mkdir(parents=True, exist_ok=True)
    ff, fs = cm.OUT / f"{name}_fresh.jsonl", cm.OUT / f"{name}_sentence.jsonl"
    for f in (ff, fs):                     # a run stopped mid-write leaves a partial last line: drop it
        if f.exists():
            lines = f.read_text().splitlines(keepends=True)
            if lines and not lines[-1].endswith("\n"):
                f.write_text("".join(lines[:-1]))
    done_f = {json.loads(l)["id"] for l in ff.open()} if ff.exists() else set()
    done_s = {json.loads(l)["id"] for l in fs.open()} if fs.exists() else set()
    with ff.open("a") as out_f, fs.open("a") as out_s:
        for d in docs:
            if d["id"] in done_f and d["id"] in done_s:
                continue
            frec, srec = read_document(model, tok, main, pool_, sent, d)
            if d["id"] not in done_s:
                out_s.write(json.dumps(dict(srec, set=name)) + "\n"); out_s.flush()
            if d["id"] not in done_f:
                out_f.write(json.dumps(dict(frec, set=name)) + "\n"); out_f.flush()
            print(f"{name} {d['id']}: {frec['n_tokens']} tokens, {1000 * frec['seconds'] / frec['n_tokens']:.0f} ms/token",
                  flush=True)


if __name__ == "__main__":
    a = sys.argv
    check() if a[1] == "check" else run(a[a.index("--set") + 1])
