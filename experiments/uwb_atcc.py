"""Air-traffic radio transcripts, controller or pilot per word (UWB-ATCC, CC BY-NC-SA 4.0; scored per word by BERTraffic,
arXiv 2110.05781).

    uv run python -I experiments/uwb_atcc.py        # counts and the per-state mean run lengths (declared part)

Data: data/uwb_atcc/extracted/*.trs, the transcripts of the LINDAT archive (handle 11858/00-097C-0000-0001-CCA1-0;
audio not used). One stream per recording, its transmissions in order, joined with one space. Speakers come from the
line tags [air] / [ground] and from inline spans [air_|]...[|_air], [ground_|]...[|_ground], which mark speaker changes
inside one segment. Other tags are removed and their words kept; "X(Y)" pronunciation notes keep X. Recordings with an
untagged or [speaker] line are left out, and so are recordings with no speaker change. Parts, from one shuffle (seed 0)
of the remaining recordings: tuning 0-39, confirmation 40-239, declared lengths 240 on.
"""
from __future__ import annotations

import random
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

DATA = common.DATA / "uwb_atcc" / "extracted"
# Descriptions written for this evaluation (not taken from the dataset).
STATES = {
    "controller": "the air traffic controller is speaking: giving clearances, instructions, frequencies or traffic information",
    "pilot": "a pilot is speaking: calling in, reading back clearances, reporting position or level, or making requests",
}
WHO = {"ground": 0, "air": 1}
TAG = re.compile(r"\[(air|ground)_\|\]|\[\|_(air|ground)\]|\[[^\]]*\]")


def clean(s):
    s = re.sub(r"\(([^()]*)\([^()]*\)\)", r"\1", s)
    return s.replace("(", " ").replace(")", " ")


def parse(path):
    """[(speaker, words)] for the recording, or None if any speech has no speaker."""
    raw = path.read_bytes().decode("cp1250", errors="replace")
    body = re.findall(r"<Sync[^>]*/>\s*\n(.*?)(?=\n<)", raw, flags=re.S)
    parts = []
    for line in body:
        line = line.strip()
        if not line or line == ".." or line.startswith("<"):
            continue
        m = re.match(r"^\[(air|ground)\]\s*", line)
        default = WHO[m.group(1)] if m else None
        if m:
            line = line[m.end():]
        if "[speaker" in line:
            return None
        cur, pos = default, 0
        for t in TAG.finditer(line):
            words = clean(line[pos:t.start()]).split()
            if words:
                if cur is None:
                    return None
                parts.append((cur, words))
            if t.group(1):
                cur = WHO[t.group(1)]
            elif t.group(2):
                cur = default
            pos = t.end()
        words = clean(line[pos:]).split()
        if words:
            if cur is None:
                return None
            parts.append((cur, words))
    return parts


def recordings():
    out = []
    for f in sorted(DATA.glob("*.trs")):
        parts = parse(f)
        if not parts:
            continue
        text, spans = "", []
        for g, words in parts:
            said = " ".join(words)
            start = len(text) + (1 if text else 0)
            text = (text + " " + said) if text else said
            if spans and spans[-1][2] == g:
                spans[-1] = (spans[-1][0], len(text), g)
            else:
                spans.append((start, len(text), g))
        if len(spans) >= 2:
            out.append({"id": f"uwb-{f.stem}", "text": text, "spans": spans})
    random.Random(0).shuffle(out)
    return out


def streams(which):
    r = recordings()
    return {"tuning": r[:40], "confirmation": r[40:240], "declared": r[240:]}[which]


if __name__ == "__main__":
    import joined_documents as jd
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    r = recordings()
    runs = {0: [], 1: []}; n = 0
    for s in streams("declared"):
        _, g = tokens_and_gold(tok, s["text"], s["spans"]); n += len(g)
        a = 0
        for t in range(1, len(g) + 1):
            if t == len(g) or g[t] != g[a]:
                runs[g[a]].append(t - a); a = t
    print(f"{len(r)} recordings with a speaker change; declared part {len(r) - 240} recordings, {n} tokens")
    print("mean run, controller / pilot:", [round(statistics.mean(runs[k]), 1) for k in (0, 1)],
          "median:", [statistics.median(runs[k]) for k in (0, 1)])
    print(r[0]["text"][:300]); print(r[0]["spans"])
