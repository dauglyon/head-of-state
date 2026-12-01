# Head of State

Zero-shot regime tracking from an open-weights LLM's output head.
Hidden-state inference from plain-English descriptions.

Head of State labels a text stream with hidden states (regimes) defined in plain English at run time.
For every token it reports a probability for each state and the likeliest state, and it marks where the
state changes. Nothing is trained: the language model's weights are not changed and no classifier is fitted to labelled data.

A state is a name and a one-line description. The built-in demo, a support call, uses five:

```
greeting         opening pleasantries and identifying the caller
problem          the customer describes what is wrong
troubleshooting  the agent gives steps to try and the customer tries them
billing          discussion of charges, refunds or payment
closing          wrapping up and saying goodbye
```

A hidden state here is the condition the text is written under: the topic being discussed, the section of a
document, the phase of a call. The words come out differently because of it, and that difference is what
the method reads.

## How it works

1. An open-weights language model (H2O-Lightning-4B, a Qwen3.5-4B fine-tuned to answer choice questions) reads the
   text once, token by token as it arrives, and keeps it in its cache.
2. At every token, in a temporary branch after the text so far, the last 8 tokens are quoted again as "most recent
   text" and the model is asked "Which option do these most recent words belong to?", with the state descriptions as
   lettered options. The probabilities it gives the letters are that token's reading. The branch is then removed, so
   the cache holds only a fixed instruction and the text.
3. A decoder with sticky transitions, set from a declared typical segment length, gives a live state at every token
   and, once the text is read, settled segments (the Viterbi path). A switch may start at any token, and nothing waits
   for a sentence or any other unit to end.

One forward pass per token: 63 ms per token with four states and 147 ms with ten on an RTX 3060, with the convolution
kernel below. Token accuracy of this method on documents it had not seen, scored as the baseline of comparisons
fixed beforehand (`docs/TEST_SUITE.md`), with the question's earliest form (no quoted words; "Judge only the last few
sentences"). These sets change state at sentence or article starts, so they do not test a change inside a sentence:

| Documents | Token accuracy |
|---|---|
| News topics, AG News articles joined end to end (three samples, 12-24 streams each) | 0.848-0.868 |
| Sections of PubMed abstracts (three samples, 40-80 abstracts each) | 0.773-0.804 |
| Whole WikiSection disease articles (12) | 0.748 |
| Abstracts rebuilt from sentences of other abstracts (40) | 0.753 |

On sets where the state can change at any token. Doctor-patient conversations with the speaker turns joined into one
stream (ACI-Bench train 41-67, 27 encounters never read before, 35,095 tokens, 1,203 speaker changes; comparison fixed
beforehand):

| Question | Doctor's tokens right | Patient's tokens right | Mean of the two | All tokens | Changes found within 16 tokens | False changes |
|---|---|---|---|---|---|---|
| Always "doctor" | 1.000 | 0.000 | 0.500 | 0.725 | 0 | 0 |
| Earlier: "Judge only the last few words" | 0.782 | 0.689 | 0.735 | 0.756 | 262 | 38 |
| Now: the last 8 tokens quoted | 0.836 | 0.692 | 0.764 | 0.797 | 559 | 57 |

The gain in the mean of the two speakers' accuracies is +2.9 points (95% interval +0.6 to +5.2, 21 of 27 encounters
better), with neither speaker's accuracy lower. Patient turns of 1-8 tokens are still mostly missed (0.50 of their
tokens right; 0.30 for turns of 1-4 tokens).

Two more sets, also never read before and scored by comparisons fixed beforehand:

- Air-traffic radio transcripts (UWB-ATCC, 200 recordings, 15,561 tokens; controller or pilot per word): mean of the two
  speakers' accuracies 0.527, against 0.500 for always "controller". Within a recording the readings do not rank the
  speakers' tokens better than chance (AUC 0.485): the tool does not tell the controller from the pilot.
- Human text continued by a language model (SemEval-2024 Task 8 Subtask C, 60 texts, 18,132 tokens; person or model per
  word): the reader answers "model" almost throughout (0.506). Its readings do rank the tokens (AUC 0.697 within a
  text), and with the reader's average answer divided out the mean of the two accuracies is 0.655, with the change
  placed 63 words from the true one on average (systems trained on the task's labels: 16-22 words). The same division
  makes the air-traffic result worse (0.506), so the tool does not apply it.

On CoAuthor sessions (who wrote each word, the person or GPT-3; tuning documents only) the question answers "person"
throughout, under every wording tried.

**Limits.** Short turns are missed. A reading names who has been talking over the recent stretch, so on turns shorter
than about 8 tokens its evidence points to the other speaker (doctor-patient: patient turns of 1-4 tokens get 0.30 of
their tokens right, 5-8 tokens 0.65). A run is labelled only when its summed evidence exceeds what the sticky
transitions require, about 6 nats, against 1.0 (patient) to 1.7 (doctor) nats per token from the readings. Controller
against pilot is not read at all, and authorship (person or language model) weakly at best. The reading trails a
switch, because the text before it is still in the cache: on news the reader gives the new state about 0.3 of its
probability in the first 8 tokens after a switch and about 0.6 at 32-63 tokens. Related states whose words overlap
(symptom, mechanism, prognosis) are confused a whole section at a time.

**Earlier results that are not this method.** Methods that also used a reader of the current sentence, or readers
restarted at sentence starts, scored 1.4-5.9 points higher on the same kinds of documents. Both depend on sentence
boundaries, which a stream only knows once the sentence has ended, and on test sets whose states changed at sentence
starts; they are recorded in `docs/LOG.md` and are not part of the tool.

**In progress.** Short runs, with at most two readers: a second reader whose prompt holds only the last 8-32 tokens,
combined with the main reader by the product rule. Two more test sets with changes inside sentences: air-traffic radio
transcripts (controller or pilot per word, UWB-ATCC) and human text continued by a language model (SemEval-2024 Task 8
Subtask C). The design
the project is working towards reads the model's prediction of the next token once per state instead of asking a
question; it points the right way but is too weak to place switches.

**Status: early prototype, with no settled use case yet.** Descriptions of problems that resemble this one
are welcome in the issue tracker.

## Run it

```
uv sync
uv run head-of-state --demo                  # downloads H2O-Lightning-4B (9.3 GB) on first use; needs a CUDA GPU
```

About twice as fast with the DeltaNet convolution kernel, which is compiled against the installed torch and needs the
CUDA toolkit: `CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=<your GPU's compute capability, e.g. 8.6> uv sync
--extra kernels`.

The demo labels a short support call with the five states above. It prints each token's live state and its
probability, then the settled segments and, for the demo, the token accuracy.

Own states and text:

```
uv run head-of-state --states states.json --text call.txt --segment-length 30 --save out.json
```

- `states.json` holds `{"name": "one-line description", ...}`.
- `--segment-length` is the typical number of tokens a state lasts; it sets how readily the decoder switches.
- `--save` writes every token's readings, probabilities, live and settled labels.
- `--model` takes another Hugging Face id or a local path (it needs a chat template).
- `--readout next-token` runs the designed per-state next-token emission instead.

## Documentation

- `docs/method.md`: the method and the decoder.
- `docs/LOG.md`: every run, its settings and results, with corrections.
- `docs/TEST_SUITE.md`: the evaluation plan and each confirmation's declaration; `analysis/registered/` holds the
  analysis scripts fixed before those runs.
- `docs/EXPERIMENTS.md`: planned experiments; `docs/research/prior-art.md`: prior work; `docs/HANDOFF.md`: the
  original brief.
- `experiments/`: the evaluation scripts (commands in their headers); `experiments/data/download.sh` fetches the
  datasets.

Licensed under the Apache License 2.0 (`LICENSE`).

<p align="center"><img src="docs/assets/logo/head-of-state-logo.svg" width="96" alt="Head of State logo"></p>
