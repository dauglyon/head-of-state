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
   text once, token by token, and keeps it in its cache.
2. At every token, in a temporary branch after the text so far, the model is asked which of the state descriptions
   fits the last few sentences. The probabilities it gives the option letters are that token's reading. The branch
   is then removed, so the cache holds only a fixed instruction and the text.
3. That reading trails a switch, because the text before it is still in the cache. So three more readers ask the
   same question about the text since each of the last three sentence starts, with nothing before it in their caches.
   A new segment may begin only at a sentence start, and while the reader started there is alive, the segment's
   evidence is the geometric mean of its reading and the main reader's: the fresh reader sees the new text alone,
   the main reader keeps earlier text that may belong to the same document.
4. A decoder with sticky transitions, set from a declared typical segment length, gives a live state at every token
   and, once the text is read, settled segments (the Viterbi path over segment starts and states).
5. A fifth reader asks about the current sentence alone; each settled switch is moved back to where that reading
   first favoured the new state, at most 128 tokens.

All five readers are stepped together in one batched pass per step. On four sets of documents it had not seen, with
the comparison and its analysis fixed beforehand, steps 3-4 raised the share of tokens with the right state over steps
2, 4 and 5 alone on every set: news topics (24 streams of AG News articles joined end to end, nothing marking the
joins) 0.892 to 0.918; the sections of PubMed abstracts (80) 0.796 to 0.814; whole WikiSection disease articles (12)
0.744 to 0.764; abstracts rebuilt from sentences of other abstracts (40) 0.770 to 0.810. Step 5 added 1.4 to 2.6 points
on seven of eight unread samples, and nothing on the whole articles. The five readers cost 276 ms per token with four
states and 430 ms with ten on an RTX 3060, with the convolution kernel below.

**Limits.** In all four confirmation sets the states change at sentence starts (508 of 520 switches), and step 3 lets
a segment begin only there; the method has not been tested where states change inside sentences. In a test built for
that (news articles cut at random words, 30 of 36 switches inside a sentence), the earlier two-reader method (main and
current-sentence readers, plain Viterbi) placed 19 of the 30 within 16 tokens. Readings trail a switch: on news the
main reader gives the new state about 0.3 of its probability in the first 8 tokens after a switch and about 0.6 at
32-63 tokens. Related states whose words overlap (symptom, mechanism, prognosis) are confused a whole section at a
time.

**In progress** (`docs/LOG.md`). A faster layout lists the state descriptions once before the text and only the names
after the question; with two readers it costs 97 ms per token with four states. On unread PubMed abstracts it beat the
two-reader method above by 3.9 points; on text cut inside sentences it placed fewer switches (12 of 30 against 19):
its main reader already misses them before placing, and turns more slowly after a switch on news text. In that layout,
directions read from the main reader's own activations, fitted to its own answers with no labels, placed switches
about as well as the current-sentence reader on already-read news and PubMed documents (exploratory), at no extra cost
per token.

The design the project is working towards reads the model's prediction of the next token once per state, instead of
asking a question. It points the right way but is too weak to place switches; computing it in float16, with a tenth of
bfloat16's rounding error, did not change that (`docs/method.md`).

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
