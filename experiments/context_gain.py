"""A restart trigger from the model's own next-token predictions (joined-document streams).

    H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/context_gain.py run [--seed N]
    uv run python -I experiments/context_gain.py report [--seed N]      # results/context_gain*.md

Online changepoint detection (Adams & MacKay 2007) and its restarted form (Alami, Maillard & Feraud 2020)
compare forecasters of the data: one that uses everything since the last restart, one started at a candidate
changepoint, restarting when the newer one predicts the data since the candidate as well or better. The
state readings cannot play that role (they are posteriors over states, not predictions of the text), but the
language model's next-token probabilities can. For a window of W tokens starting at r:
    gain(r) = sum_{t=r}^{r+W-1} [ log p(x_t | instruction, x_1..x_{t-1}) - log p(x_t | instruction, x_r..x_{t-1}) ]
the log-probability the earlier stream adds to the window's text. Inside a document the earlier text predicts
the window and the gain is large; where an unrelated document starts it adds little. gain(r) is available
W tokens after r. Measured here: how well a low gain picks out true switches (and document starts that keep
the state), against the live decision's switches as a trigger. No question branch: one pass over the stream
and one short pass per candidate.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joined_documents as jd  # noqa: E402

W, EVERY, NEAR = 32, 4, 8


def out_file(seed):
    return jd.OUT / f"context_gain_seed{seed}.jsonl"


def token_logp(model, ids, chunk=256):
    """log p(ids[i+1] | ids[:i+1]) for every i; the output layer is applied in chunks to bound memory."""
    import torch
    with torch.no_grad():
        x = torch.tensor([ids], device="cuda")
        h = model.model(input_ids=x).last_hidden_state[0, :-1]
        out = []
        for i in range(0, len(h), chunk):
            lp = torch.log_softmax(model.get_output_embeddings()(h[i:i + chunk]).float(), -1)
            out.append(lp.gather(1, x[0, 1 + i:1 + i + chunk, None])[:, 0])
        return torch.cat(out).cpu().numpy()


def run(seed):
    import torch
    from transformers import AutoModelForCausalLM
    from head_of_state.h2o import H2OReader
    from head_of_state.harness import tokens_and_gold
    tok = jd.tokenizer()
    path = os.environ.get("H2O_LIGHTNING_PATH", "h2oai/h2o-lightning-4b")
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    probe = tok("A short check of the chunked output layer against the model's own logits.")["input_ids"]
    with torch.no_grad():
        x = torch.tensor([probe], device="cuda")
        ref = torch.log_softmax(model(input_ids=x).logits[0, :-1].float(), -1).gather(1, x[0, 1:, None])[:, 0]
    assert np.allclose(token_logp(model, probe, chunk=4), ref.cpu().numpy(), atol=0.05), "chunked logp differs"
    with out_file(seed).open("w") as f:
        for name in jd.LISTS:
            head = H2OReader(model, tok, jd.LISTS[name], unit=jd.UNIT, rotations=1).head_ids
            for s in jd.streams_for(name, tok, seed):
                ids, gold = tokens_and_gold(tok, s["text"], s["spans"])
                h = len(head)
                cont = token_logp(model, head + ids)[h - 1:]            # cont[t] = log p(ids[t] | head, ids[:t])
                starts = list(range(EVERY, len(ids) - W, EVERY))
                gain = []
                for r in starts:
                    fresh = token_logp(model, head + ids[r:r + W])[h - 1:]
                    gain.append(float(cont[r:r + W].sum() - fresh.sum()))
                doc_starts, cursor = [], 0
                enc = tok(s["text"], add_special_tokens=False, return_offsets_mapping=True)
                first = [a for a, _ in enc["offset_mapping"]]
                for d in s["docs"]:
                    a = s["text"].index(d, cursor); cursor = a + len(d)
                    doc_starts.append(next(i for i, x in enumerate(first) if x >= a))
                f.write(json.dumps({"list": name, "id": s["id"], "gold": gold, "starts": starts, "gain": gain,
                                    "doc_starts": doc_starts}) + "\n")
            print(f"{name} done", flush=True)


def auc(score, label):
    """Probability that a random positive scores higher than a random negative (ties count half)."""
    score, label = np.asarray(score), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):                                   # average ranks of ties
        m = allv == v
        ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def report(seed):
    from head_of_state.decoders import probs
    from head_of_state.settle import online_labels
    rows = [json.loads(l) for l in out_file(seed).open()]
    print(f"Seed {seed}. A candidate start r is near a switch if a true switch is within {NEAR} tokens; near a "
          f"document start likewise. Gain over a {W}-token window, candidates every {EVERY} tokens.\n")
    print("| State list | AUC of low gain, switch vs elsewhere | AUC, document start vs elsewhere | live decision as "
          "trigger: switches per 1k / share near a true switch | low gain at the same rate: share near a true "
          "switch / near a document start |\n|---|---|---|---|---|")
    for name in jd.LISTS:
        sel = [r for r in rows if r["list"] == name]
        if not sel:
            continue
        saved = {json.loads(l)["id"]: json.loads(l) for l in jd.out_file(name, seed).open()}
        sc, near_sw, near_doc, n_tok, trig, trig_ok = [], [], [], 0, 0, 0
        for r in sel:
            g = np.asarray(r["gold"]); sw = np.flatnonzero(np.diff(g)) + 1
            ds = np.asarray(r["doc_starts"]); st = np.asarray(r["starts"])
            sc += [-x for x in r["gain"]]
            near_sw += [bool(len(sw)) and np.abs(sw - s).min() <= NEAR for s in st]
            near_doc += [np.abs(ds - s).min() <= NEAR for s in st]
            n_tok += len(g)
            p, pos = probs(saved[r["id"]], rotations=1)
            on = online_labels(p, pos, jd.DECLARED[name])
            ch = pos[1:][on[1:] != on[:-1]]
            trig += len(ch)
            # a live switch at t is "near" when a true switch lies in the 64 tokens before it (notice delay)
            trig_ok += sum(bool(len(sw)) and ((t - sw >= 0) & (t - sw <= 64)).any() for t in ch)
        sc, near_sw, near_doc = np.asarray(sc), np.asarray(near_sw), np.asarray(near_doc)
        # the same number of triggers from the lowest-gain candidates, at least 2 * W tokens apart
        k = trig
        picked, order = [], np.argsort(-sc)
        cand_pos = np.concatenate([np.asarray(r["starts"]) + 10**7 * i for i, r in enumerate(sel)])
        for i in order:
            if len(picked) == k:
                break
            if all(abs(cand_pos[i] - cand_pos[j]) >= 2 * W for j in picked):
                picked.append(i)
        picked = np.asarray(picked, int)
        print(f"| {name} | {auc(sc, near_sw):.2f} | {auc(sc, near_doc):.2f} | {1000 * trig / n_tok:.1f} / "
              f"{trig_ok / max(trig, 1):.2f} | {near_sw[picked].mean():.2f} / {near_doc[picked].mean():.2f} |")


if __name__ == "__main__":
    a = sys.argv
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 0
    {"run": run, "report": report}[a[1]](seed)
