# Head of State

Zero-shot regime tracking from an open-weights LLM's output head.
Hidden-state inference from plain-English descriptions.

Head of State labels a text stream with hidden states (regimes) defined in plain English at run time.
For every token it reports a probability for each state and the likeliest state, and it marks where the
state changes. Nothing is trained: the language model's weights are not changed and no classifier is fitted.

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

The text passes once through an open-weights language model and stays in its key/value cache. The design
calls for each token's emission to be P(next token | text so far, state k): the model's prediction of the
text's own continuation, once for each state. An HMM-like decoder combines the K emissions with sticky
transitions set from a declared typical segment length:
- the live output is the likeliest state of a forward pass, available as each token arrives;
- the settled labels are the Viterbi path over all tokens, so a switch is placed where the new state's
  tokens begin to favour it rather than where the live output noticed it.

If each emission is the model's prediction of the text given the state, the product of emissions over
tokens is the likelihood of the text under a sequence of states, as in a Markov-switching model (Hamilton,
"Regime switching models", eq. 7).

**What the tool reads today.** All states' names and descriptions are listed at the start of a chat turn
that holds the stream. At every token, one temporary branch per state closes that turn with "This part of the
text is <state>. What word comes next?", and the head is read at the start of the reply. That reading is the
start of an answer, not the text's continuation: the actual next token's median rank there is 229 before a
word and 54,680 inside one, against 16 and 1 for the model's plain prediction. Its differences between states
come from how strongly each token goes with each named state. It is the strongest readout found so far.

**Where the state is stated matters for the designed emission** (`docs/LOG.md`, 2026-11-28). With one cache per
state and the state stated once before the whole stream, the statement changes the next-token prediction by only
0.002–0.024 nats per token: by the end of a long stream the text predicts itself. Stated where its stretch begins,
the true state's prediction of the stretch's own text beats the other states' by 0.03 nats per token on news
topics (0.056 over the first 32 tokens after the statement), and by 0.05 (0.13) when every earlier stretch is also
preceded by its own state; measured with the statements at the true boundaries, so these are upper bounds. Read in
the stream, with K branches re-opened at every sentence start, the true state's branch predicts the text best for
every state on news, but at that strength a switch takes 130–220 tokens to detect (the delay bound for sequential
change detection, Lai; Veeravalli & Banerjee eq. 70): decoded alone it labels 0.63 of news tokens correctly, and
added to the question readout below it changes nothing.

The default model is H2O-Lightning-4B, an open-weights Qwen3.5-4B fine-tuned to answer choice questions
about a record.

**Status: early prototype, with no settled use case yet.** Descriptions of problems that resemble this one
are welcome in the issue tracker.

## Results on unread documents

The comparisons below were declared and their analysis fixed by a second session before the documents were read
(`docs/TEST_SUITE.md`; the analysis scripts are in `analysis/registered/`). They use the **question readout**: at every
token the model is asked, in a temporary branch after the stream, which of the state descriptions fits "the last few
sentences", and the probabilities of the option letters are the reading. It is a question about the text, not the
designed emission, and it is the strongest readout found so far. Viterbi with the declared segment length settles
the labels. Two additions on top of it:
- **sentence placing**: a second readout asks about the current sentence alone; each settled switch is moved back
  to where that readout first favoured the new state, at most 128 tokens. It only moves switches earlier.
- **fresh readers**: beside the main reader, three readers start at the last three sentence starts with nothing
  before them, and a decoder over (segment start, state) lets a new segment begin only at a sentence start and use
  the reader started there.

Token accuracy (streams of AG News articles joined end to end with single spaces; PubMed RCT abstracts, sentence
roles):

| Documents | question readout | + sentence placing | + fresh readers + sentence placing |
|---|---|---|---|
| News topics, 12 streams (seed 4) | 0.854 | **0.875** | |
| PubMed abstracts 101–140 | 0.785 | **0.799** | |
| News topics, 12 streams (seed 5) | 0.848 | 0.865 | **0.904** |
| PubMed abstracts 141–180 | 0.804 | **0.830** | 0.825 |

- Sentence placing has raised accuracy on all four samples: established on the first two (on PubMed a trade under its
  pre-stated guards, 92 of 128 switches placed against 94), and a replicated secondary result on the other two.
- Fresh readers with placing are established on news (+5.5 points over the question readout, p 0.002) but not on
  PubMed, where they do no better than placing alone. A reader started at a sentence loses the text before it: on
  news that text is another article and holds the main reader back after a switch; in an abstract it is the same
  study, and some sections (conclusions) are recognised only from what came before them.
- Running: a confirmation of the fresh and main readings combined (their normalised geometric mean while a fresh
  reader lives) on 24 news streams, 80 abstracts, 12 whole WikiSection articles, and 40 abstracts rebuilt from
  sentences of other abstracts, which separate "the earlier text is another document" from "segments are short";
  and two controls, shuffled text and a decoy sentence inside a stretch.

Earlier tuning results with reply-slot readouts (above), on the seed-0 streams:
news topics 0.93, WikiSection disease articles 0.67, joined disease sections 0.57, against 0.34, 0.23 and 0.27 for
always answering the most common state.

Known limits:
- **Related states are confused.** Section types that change the words in overlapping ways are read as one
  another, a whole section at a time: in one stream 98% of the symptom tokens are labelled mechanism.
- **Labels the text does not depend on are not recovered.** Dialogue acts, news sentence roles and story
  stages were tried: they describe how finished text functions, a state's prediction barely changes the next
  word, and labels stayed at or below always the most common state. They are not hidden states in the sense
  above.
- **Readings trail a switch.** The text before a switch stays in the cache, in the attention layers and more so in
  the DeltaNet layers, whose running state cannot drop a token; a moving window rebuilt from recent text did worse.
- **The decoder's weight is not calibrated.** A single token's evidence is 1.8 to 2.8 times too weak, while
  sums over 16 tokens are 2 to 3 times too strong and over 64 tokens 6 to 10 times, because the model's
  errors carry over from token to token.
- **Cost**, on an RTX 3060: the question readout about 100 ms per token with 4 or 5 states; with the sentence
  readout and three fresh readers about 460–500 ms.
- The command-line tool runs the reply-slot readout and does not yet include sentence placing or fresh readers.

Every run's settings and results, including the readouts tried before this one, are in `docs/LOG.md`, with
an audit of the scoring and its corrections.

## Run the demo

```
uv sync
uv run head-of-state --demo                  # downloads H2O-Lightning-4B (9.3 GB) on first use
uv run python tests/test_next_token.py       # mechanics tests on a tiny random model
```

A run prints each token's live state and its probability, then the settled segments. Own states and text:
`--states states.json` (`{"name": "description", ...}`), `--text file.txt` and `--segment-length <tokens>`;
`--save out.json` writes the emissions and labels. Another model or a local checkout: `--model <id or path>`
(it needs a chat template). The evaluation runs: `experiments/stated_next_token.py` and
`experiments/stated_sets.py` (commands in their headers).

Method and decoder notes: `docs/method.md`. Experiment log: `docs/LOG.md`; planned experiments:
`docs/EXPERIMENTS.md`; evaluation plan: `docs/TEST_SUITE.md`; prior work: `docs/research/prior-art.md`;
original brief: `docs/HANDOFF.md`. Datasets for the experiments: `experiments/data/download.sh`.

Licensed under the Apache License 2.0 (`LICENSE`).

<p align="center"><img src="docs/assets/logo/head-of-state-logo.svg" width="96" alt="Head of State logo"></p>
