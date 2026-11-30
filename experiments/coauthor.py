"""CoAuthor (Lee, Liang & Yang, CHI 2022, arXiv 2201.06796): people writing a story or essay with GPT-3 suggestions,
logged per keystroke, so every character has an author. States: written by the person, or suggested by the model and
accepted. Author changes can fall at any word (38% inside a sentence in a replay of 300 sessions) and runs are short
(median 11 words for the model, 17 for the person).

    uv run python -I experiments/coauthor.py measure        # declared run length, from sessions not used for scoring

Data: https://coauthor.stanford.edu (Google Drive zip, 49,956,179 bytes; no licence stated for the data), unpacked to
data/coauthor/coauthor-v1.0/, one .jsonl of Quill delta events per session. Each session is replayed from its events
(system-initialize, then every textDelta's retain / insert / delete), giving the final text with an author per
character; the task prompt the session opens with is dropped, so the stream is the writer's and the model's text only.
Sessions are shuffled with seed 0: positions 0-19 tuning, 20-79 confirmation, 80-279 for the declared length.
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DATA  # noqa: E402

DIR = DATA / "coauthor" / "coauthor-v1.0"
# Descriptions written for this evaluation (not taken from the dataset).
STATES = {
    "person": "text the person typed themselves while writing the story or essay",
    "model": "text suggested by the AI writing assistant (GPT-3) and accepted by the person",
}
AUTHOR = {"user": 0, "api": 1}


def replay(path):
    """(text, spans): the session's final text without its prompt, and runs (start, end, state) of one author."""
    doc = []
    for line in path.open():
        e = json.loads(line)
        if e.get("eventName") == "system-initialize":
            doc = [[c, "prompt"] for c in e.get("currentDoc", "")]
            continue
        td = e.get("textDelta")
        if isinstance(td, dict) and "ops" in td:
            i = 0
            for op in td["ops"]:
                if "retain" in op:
                    i += op["retain"]
                elif "insert" in op:
                    s = op["insert"] if isinstance(op["insert"], str) else ""
                    doc[i:i] = [[c, e.get("eventSource")] for c in s]; i += len(s)
                elif "delete" in op:
                    del doc[i:i + op["delete"]]
    body = [(c, a) for c, a in doc if a in AUTHOR]
    text = "".join(c for c, _ in body).lstrip()
    body = body[len(body) - len(text):]
    spans, a0 = [], 0
    for i in range(1, len(body) + 1):
        if i == len(body) or body[i][1] != body[a0][1]:
            spans.append((a0, i, AUTHOR[body[a0][1]])); a0 = i
    return text, spans


def sessions():
    files = sorted(DIR.glob("*.jsonl"))
    random.Random(0).shuffle(files)
    return files


def streams(which):
    files = sessions()
    part = {"tuning": files[:20], "confirmation": files[20:80], "declared": files[80:280]}[which]
    out = []
    for f in part:
        text, spans = replay(f)
        if len(spans) >= 2:
            out.append({"id": f"coauthor-{f.stem[:12]}", "text": text, "spans": spans})
    return out


def measure():
    import joined_documents as jd
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    lens = []
    for s in streams("declared"):
        _, g = tokens_and_gold(tok, s["text"], s["spans"])
        run = 1
        for t in range(1, len(g)):
            if g[t] == g[t - 1]:
                run += 1
            else:
                lens.append(run); run = 1
        lens.append(run)
    print(f"declared length: median run {statistics.median(lens)} tokens over {len(lens)} runs (sessions 80-279)")


if __name__ == "__main__":
    measure()
