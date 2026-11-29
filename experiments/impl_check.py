"""Are the batched readers equivalent to one-by-one reading for the combined confirmation? (check fixed by the second
session, 2026-11-29, before any of these records existed)

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/impl_check.py

Re-reads with experiments/batched_readers.py, into experiments/runs/impl_check/ (not into confirm_mix):
  articles  the first two articles of the confirmation's articles set, which were read one by one;
  pubmed    the first ten of test abstracts 181-260 (seed-0 order) with a results -> conclusions switch.
The second session compares each with its one-by-one record in experiments/runs/confirm_mix/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batched_readers as br  # noqa: E402
import confirm_mix as cm  # noqa: E402
import joined_documents as jd  # noqa: E402
from common import RUNS  # noqa: E402

OUT = RUNS / "impl_check"
RESULTS, CONCLUSIONS = 3, 4


def chosen(tok):
    _, arts = cm.documents("articles", tok)
    _, abstracts = cm.documents("pubmed", tok)
    rc = [d for d in abstracts if any(a[2] == RESULTS and b[2] == CONCLUSIONS for a, b in zip(d["spans"], d["spans"][1:]))]
    return {"articles": arts[:2], "pubmed": rc[:10]}


def main():
    tok = jd.tokenizer(); model = br.load()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, docs in chosen(tok).items():
        states, _ = cm.documents(name, tok)
        main_, pool_, sent = br.readers(model, tok, states, cm.unit(name))
        pf, ps = OUT / f"{name}_fresh.jsonl", OUT / f"{name}_sentence.jsonl"
        done = ({json.loads(l)["id"] for l in pf.open()} & {json.loads(l)["id"] for l in ps.open()}
                if pf.exists() and ps.exists() else set())
        for f in (pf, ps):                 # keep only documents with both records, then resume after them
            if f.exists():
                f.write_text("".join(l for l in f.open() if json.loads(l)["id"] in done))
        with pf.open("a") as ff, ps.open("a") as fs:
            for d in docs:
                if d["id"] in done:
                    continue
                frec, srec = br.read_document(model, tok, main_, pool_, sent, d)
                ff.write(json.dumps(dict(frec, set=name)) + "\n"); fs.write(json.dumps(dict(srec, set=name)) + "\n")
                ff.flush(); fs.flush()
                print(f"{name} {d['id']} done", flush=True)


if __name__ == "__main__":
    main()
