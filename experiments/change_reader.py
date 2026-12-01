"""A second reader that asks whether the speaker changed at a marked word, decoded with the state reader (tuning).

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/change_reader.py run
    uv run python -I experiments/change_reader.py report

On turns shorter than about 8 tokens every state reader tried gives evidence of the wrong sign for both speakers
(docs/LOG.md 2026-11-30, "evidence by run length"): a reading names who has been talking over the recent stretch, so a
short turn reads as its surroundings. A question about the change itself may not: "no" between two of the doctor's
questions is a change of speaker even if the stretch is the doctor's.

Readers, stepped together with head_of_state.batched.step_fused (one forward pass per token):
  M6   the tool's reader (the last 8 tokens quoted after the record);
  C0   the last 8 tokens quoted with a mark "|" before the newest token: "Does a different person start speaking at
       the mark | ?", options yes / no;
  C3   the same with the mark before the token 3 back (so 3 tokens after the marked word are visible).
Decoder (report): Viterbi over the states with the change reading as evidence on the transition into the marked token
(an arc-emission HMM): the step from state i at the marked token minus 1 to j at the marked token scores log A_ij plus
log(P(yes)/lean_yes) if i != j, log(P(no)/lean_no) if i == j, where lean is the change reader's mean reading on the
pool (no labels), as for the state readers. Tuning documents: doctor-patient test1 31-33, UWB-ATCC tuning 1-40.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aci_bench  # noqa: E402
import uwb_atcc  # noqa: E402
from common import RUNS  # noqa: E402
from scored_runs import FROZEN  # noqa: E402

OUT = RUNS / "change_reader"
SETS = {"aci": (lambda: aci_bench.load(n=38, joiner=" ")[30:33], aci_bench.STATES, [32.6, 13.4]),
        "uwb": (lambda: uwb_atcc.streams("tuning"), uwb_atcc.STATES, [20.7, 17.8])}
OFFSETS = (0, 3)
CHANGE = {"yes": "a different person starts speaking at the mark |",
          "no": "the same person keeps speaking through the mark |"}


def change_reader_cls():
    from head_of_state.h2o import TargetedH2OReader

    class ChangeReader(TargetedH2OReader):
        """The last max_span tokens with a mark before the token `offset` back from the newest."""
        offset: int = 0

        def _span(self):
            st = self.stream[-self.max_span:]
            i = len(st) - 1 - self.offset
            if i < 0:
                return st
            return st[:i] + self._enc(" |") + st[i:]

    return ChangeReader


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
    Change = change_reader_cls()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (docs, states, _) in SETS.items():
        rs = [TargetedH2OReader(model, tok, states, span_kind="tokens", max_span=8, **FROZEN,
                                question_text="Which option do these most recent words belong to?")]
        for o in OFFSETS:
            c = Change(model, tok, CHANGE, span_kind="tokens", max_span=8, **FROZEN,
                       question_text="Does a different person start speaking at the mark | in these most recent words?")
            c.offset = o
            rs.append(c)
        f = OUT / f"{name}.jsonl"
        done = {json.loads(l)["id"] for l in f.open() if l.endswith("\n")} if f.exists() else set()
        with f.open("a") as out:
            for d in docs():
                if d["id"] in done:
                    continue
                ids, gold = tokens_and_gold(tok, d["text"], d["spans"])
                for r in rs:
                    r.reset()
                rows = [step_fused(model, rs, x) for x in ids]
                row = {"id": d["id"], "gold": gold, "M6": [x[0] for x in rows]}
                row.update({f"C{o}": [x[1 + i] for x in rows] for i, o in enumerate(OFFSETS)})
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(f"{name} {d['id']}: {len(ids)} tokens", flush=True)


def logsm(x):
    x = np.asarray(x, float); x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def viterbi_arc(E, L, ch=None, offset=0, lean=None):
    """E [T, K] log emissions; ch [T, 2] change readings (yes, no) taken at token u about the mark at u - offset."""
    T, K = E.shape
    stay = 1 - 1 / np.asarray(L, float)
    logA = np.log(np.where(np.eye(K, dtype=bool), stay[:, None], (1 - stay)[:, None] / (K - 1)))
    arc = np.zeros((T, 2))                                   # [log yes-ratio, log no-ratio] for the step into token t
    if ch is not None:
        r = ch - lean
        for u in range(T):
            m = u - offset
            if m >= 1:
                arc[m] = r[u]
    d = E[0] - np.log(K); bp = np.zeros((T, K), int)
    for t in range(1, T):
        sc = d[:, None] + logA + np.where(np.eye(K, dtype=bool), arc[t, 1], arc[t, 0])
        bp[t] = sc.argmax(0); d = sc.max(0) + E[t]
    path = [int(d.argmax())]
    for t in range(T - 1, 0, -1):
        path.append(int(bp[t, path[-1]]))
    return np.asarray(path[::-1])


def report():
    for name, (_, states, L) in SETS.items():
        recs = list(map(json.loads, (OUT / f"{name}.jsonl").open()))
        lean = {k: np.log(np.concatenate([np.exp(logsm(r[k])) for r in recs]).mean(0)) for k in ["M6"] + [f"C{o}" for o in OFFSETS]}
        print(f"\n{name} ({len(recs)} documents); change readers' mean P(yes): "
              + ", ".join(f"C{o} {np.exp(lean[f'C{o}'][0]):.3f}" for o in OFFSETS))
        for o in OFFSETS:                                    # does the change reading separate true changes?
            pos, neg = [], []
            for r in recs:
                g = np.asarray(r["gold"]); c = logsm(r[f"C{o}"]); e = c[:, 0] - c[:, 1]
                for u in range(len(g)):
                    m = u - o
                    if m >= 1:
                        (pos if g[m] != g[m - 1] else neg).append(e[u])
            pos, neg = np.asarray(pos), np.asarray(neg)
            auc = (np.searchsorted(np.sort(neg), pos).sum() + 0.5 * 0) / (len(pos) * len(neg))
            print(f"  C{o}: log-odds of yes at true changes {pos.mean():+.2f}, elsewhere {neg.mean():+.2f}; AUC {auc:.3f} "
                  f"({len(pos)} changes)")
        arms = [("M6", None, 0)] + [(f"M6 + C{o}", f"C{o}", o) for o in OFFSETS]
        for label, ck, o in arms:
            ok = {0: [0, 0], 1: [0, 0]}; short = [0, 0]; sw = 0; found = 0; true = 0
            for r in recs:
                g = np.asarray(r["gold"]); E = logsm(r["M6"])
                lab = viterbi_arc(E, L, logsm(r[ck]) if ck else None, o, lean[ck] if ck else None)
                for s in (0, 1):
                    ok[s][0] += int(((lab == s) & (g == s)).sum()); ok[s][1] += int((g == s).sum())
                tc = np.flatnonzero(np.diff(g)) + 1; pc = np.flatnonzero(np.diff(lab)) + 1
                true += len(tc); sw += len(pc); found += sum(np.min(np.abs(pc - c)) <= 4 for c in tc) if len(pc) else 0
                a = 0
                for t in range(1, len(g) + 1):
                    if t == len(g) or g[t] != g[a]:
                        if t - a <= 8:
                            short[0] += int((lab[a:t] == g[a]).sum()); short[1] += t - a
                        a = t
            acc = [ok[s][0] / ok[s][1] for s in (0, 1)]
            print(f"  {label:9s} {acc[0]:.3f} / {acc[1]:.3f} · mean {np.mean(acc):.3f} · runs of 1-8 tokens (both) "
                  f"{short[0] / max(1, short[1]):.2f} · changes found within 4: {found}/{true} · predicted changes {sw}")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
