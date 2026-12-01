# Method and decoder notes

Terms: a *hidden state* (*regime*) is one of the states described at run time (name plus one-line
description), the condition the text is written under; a *switch* is a change from one hidden state to
another; the *head* is the model's existing output layer. The method is HMM-like: the head supplies the
emissions, a sticky transition model supplies the dynamics, and nothing is trained.

## The readout in use: a question at every token

`src/head_of_state/h2o.py` (`H2OReader`, `TargetedH2OReader`), `src/head_of_state/segments.py`, `src/head_of_state/
refine.py`, `src/head_of_state/batched.py`.

The command-line tool uses step 1 alone with plain Viterbi: one reader, read at every token as the text arrives, and
a switch may start at any token. Steps 2-4 are a record of what was confirmed, not part of the tool: each depends on
sentence boundaries (readers restarted at sentence starts, segments allowed to begin only there, a reader of the
current sentence), which a stream knows only after a sentence has ended, and every set on which they were confirmed had
almost all of its switches at sentence starts (508 of 520).

1. **Main reader.** The text sits in the user turn of the model's chat format after a fixed instruction ("You are a
   decision engine ... record: "). Each text token is fed once and stays in the key/value cache. At every token a
   temporary branch appends the last 8 tokens again under "most recent text:", the question "Which option do these
   most recent words belong to?", the options (one line per state, letter, name and description) and "Answer:"
   (`TargetedH2OReader`, `span_kind="tokens"`). Until 2026-11-30 the branch held only the question "Which state is the
   most recent part of the record in? Judge only the last few sentences (later: words), not the record as a whole.";
   quoting the words was confirmed on 27 unread doctor-patient encounters (docs/LOG.md, "Question phrasing,
   confirmation"). The steps below were confirmed with the earlier question. The probabilities of the option letters, at the model's own choice temperature 0.75, are that
   token's reading, P(state | text so far). The branch is then removed: attention layers drop its keys and values,
   and the Gated DeltaNet layers' running states, which a branch overwrites in place, are copied before and
   restored after.
2. **Fresh readers.** The main reader's reading trails a switch, because the text before it stays in its cache, in
   the attention layers and more so in the DeltaNet layers, whose state cannot drop a token. Three more readers of the
   same kind start at each of the last three sentence starts (after ". ! ?" or a line break) with nothing before
   them; the oldest is replaced when a fourth sentence starts.
3. **Decoder over (segment start, state).** A new segment may begin only at a sentence start. While the reader
   started there is alive, the segment's emission is the normalised geometric mean of that reader's reading and the
   main reader's (the product rule for combining two classifiers' posteriors, Kirchhoff & Bilmes 1999, eq. 1);
   afterwards the main reader's. A fresh reader alone sees only the new text: it recognises a news topic or a
   results section from its own words, but not a conclusions section, which is recognised by the study before it;
   the main reader keeps that text. Transitions are sticky (below). The settled labels are the Viterbi path, the
   live labels the max-product forward pass.
4. **Switches moved earlier.** A fifth reader asks the same question about the current sentence alone, set apart in
   the record ("current sentence:"), with neutral option names. Each settled switch from state A to B is moved back
   over the tokens before it while that reading prefers B to A there and they are still labelled A, at most 128
   tokens. Switches only move earlier; a short run between two switches can be absorbed.
5. **Batching.** The readers are stepped together in one forward pass per token. The new token leads each
   reader's branch row; afterwards each cache keeps that token and drops the branch: the attention layers keep its
   keys and values, and the Gated DeltaNet layers, which return only the state after a whole input, run the recurrence
   on the first token alone, keep that state and continue through the branch from it
   (`head_of_state.batched.step_fused`). Caches of different lengths are stacked by left-padding and masking, with
   per-row positions. A reading differs from one-by-one reading by at most 0.13 in letter log-probability (bfloat16
   arithmetic depends on the batch shape), with the same likeliest state on 99.6-100% of readings.

Confirmed on four sets of unread documents with the comparison and its analysis fixed beforehand (`docs/TEST_SUITE.md`,
`docs/LOG.md` 2026-11-29): steps 2-3 against steps 1, 3 (switches anywhere) and 4 alone, token accuracy, news topics
0.892 -> 0.918, PubMed abstract sections 0.796 -> 0.814, whole WikiSection articles 0.744 -> 0.764, abstracts rebuilt
from other abstracts' sentences 0.770 -> 0.810. Step 4 alone added 1.4-2.6 points on seven of eight unread samples and
nothing on the whole articles.

## Decoder

`src/head_of_state/settle.py`, `src/head_of_state/metrics.py`, `src/head_of_state/segments.py`.

- **Transitions**: stay probability 1 − 1/L per token, the rest spread evenly over the other states, where L is
  the declared typical segment length (geometric segment lengths; `reader.sticky_transition`).
- **Live output**: the likeliest state of the max-product forward pass, with no lookahead; the probability printed
  beside it is the forward filter's on the main reader's readings (`metrics.forward_posteriors`).
- **Settled labels**: the Viterbi path over all tokens.
- **Weight**: readings enter at weight 1. Measured on the tuning streams (`docs/LOG.md`), this is not calibrated:
  one token's evidence is 1.8–2.8 times too weak and sums over 16 or more tokens 2–10 times too strong, because the
  model's errors are correlated from token to token. No other weight has been chosen.
- All decoders work in log space; the forward filter rescales at every token.

## Judging

Settled labels are scored against the true state of every token: token accuracy, switches placed within 16
tokens, false switches per 1,000 tokens, against always the most common state. Time to notice, the tokens from
a true switch to the first live output showing the new state, is reported separately and not counted as error:
a stream read left to right cannot know sooner. Tuning documents (the ones settings were chosen on) and
confirmation documents (read once, with the comparison declared beforehand) are kept apart (`docs/TEST_SUITE.md`).

## The designed emission: the next token, predicted once per state

`src/head_of_state/next_token.py` (`--readout next-token` in the command-line tool), `experiments/
boundary_statement.py`, `experiments/branch_reader.py`.

The design reads P(next token | text so far, state k): the model's prediction of the text's own continuation, once
per state. If each emission is that, the product of emissions over tokens is the likelihood of the text under a state
path, the regime density of a Markov-switching model (Hamilton, "Regime switching models", eq. 7,
econweb.ucsd.edu/~jhamilton/palgrav1.pdf), and the forward filter, smoother and Viterbi apply as printed. The opening
lists every state's name and description once, so the branches differ only in the state they name.

Where the state is stated decides how much it moves the prediction (`docs/LOG.md`, 2026-11-28):
- before the whole stream (one cache per state): 0.002–0.024 nats per token of evidence for the true state;
- where its stretch begins ("The next stretch is in state: <name>"), with the statements at the true boundaries:
  0.03 per token on news (0.056 over the first 32 tokens after the statement), 0.05 (0.13) when every earlier stretch
  carries its own state; the decoder's own labels from the finished stream do as well as the true ones, random labels
  no better than none;
- in the stream, with branches re-opened at every sentence start: the true state's branch predicts the text best for
  every state, but at that strength the delay bound for detecting a switch is about 90 tokens or more, and decoded
  alone it labels 0.63 of news tokens and 0.55 of disease-section tokens; written back into the stream as the live
  decoder decides, wrong labels compound (0.48).
- bfloat16 arithmetic on this model differs between two ways of splitting the same computation by a few tenths of a
  nat per sentence in the difference between two states, about the size of the per-sentence evidence above. In float16
  the difference is a tenth as large, and the branch reader decodes exactly as before (0.627 on seed-0 news): the
  rounding is not what limits this emission.

The command-line tool's next-token readout is the earlier catalogue form, which reads the head at the start of a chat
reply ("Next word:") and so predicts an answer's first token, not the text's continuation (the actual next token's
median rank 229 before a word and 54,680 inside one, against 16 and 1 for the plain prediction).

## What the emissions can and cannot carry

By Bayes' rule, P(x_t | x_<t, k) = P(k | x_<=t) P(x_t | x_<t) / P(k | x_<t) (Yang & Klein 2021, sec. 3). For an
emission that is a true next-token prediction given the state, the log-ratio between two states summed over a
segment equals the change in log-odds of the belief the model's own predictions imply across the segment. That is an
equality, not a bound: where the predictions differ by state, the wrong state's belief keeps falling and the evidence
grows with the number of tokens (true per-state language models segment text well: Dragon's topic HMM, Stolcke et
al.'s dialogue-act HMM). What was measured here is that this model's text predictions barely respond to the stated
state, wherever it is stated (0.002-0.12 nats per token; `docs/LOG.md`, 2026-11-26 and 2026-11-27). The ratio of
consecutive question readings decoded into a single state for a different reason: an answer-letter softmax at
temperature 0.75 never exceeds about 0.96, so one reading expresses at most about 4.6 nats of log-odds and the
telescoped total stays below the cost of a switch.

The readouts that decode well (the reply slot, the question readout) are not such conditionals: each restates the
evidence for the state at every token, and the decoder counts it again at each one. Labels the text does not depend
on (dialogue acts, news sentence roles, story stages) were not recovered by any form and are not used as tests.
Related section types whose words overlap (symptom, mechanism, prognosis) are confused a whole section at a time.

## Cost

On an RTX 3060 (12 GB) with H2O-Lightning-4B, the `causal_conv1d` kernel (`uv sync --extra kernels`) and one forward
pass per token, measured on the first 400 tokens of a seed-0 stream (4 / 10 states): the tool's one reader 68 / 111 ms
per token; with the current-sentence reader of step 4 beside it, 144 / 217. Almost
all of it is the question branch (118-205 tokens with 4-10 states), recomputed after every token: each question token's
representation depends on the text before it, so none of that work can be reused.

## Work in progress (`docs/LOG.md`, 2026-11-29)

- **A faster layout.** The descriptions are listed once in the cached instruction before the record, and only the
  letters and names follow the question (`h2o.CatalogueH2OReader`, `names_in_question=True`): branches of 61-86 tokens,
  47 / 62 ms per token for one reader, 97 / 111 for two. With only the question after the text the readout is much
  worse, because the letters' meanings are then thousands of tokens back. Confirmed against the two-reader method on
  unread PubMed abstracts (+3.9 points); not established on news (+2.0) or on news cut inside sentences (-3.8), where it
  places fewer switches (12 of 30 against 19) because its main reader turns more slowly after a switch on news text.
  Under test: repeating the first words of each description after the question.
- **A decoder told how readings trail a switch** (`experiments/lag_viterbi.py`). Its state carries the tokens since the
  last switch and the old state, and its emission blends the two states' readings by the measured rise of the new
  state's share. With one reader it beats plain Viterbi on every read set, mostly with fewer false switches; fitted
  without labels (on the readout's own switches) it keeps about half of that gain.
- **Directions as the placer.** Difference-of-means directions in the main reader's own activations (layers 16-24),
  fitted to its own answers with no labels, move switches earlier about as well as the current-sentence reader, at no
  extra cost per token (exploratory, read documents).
- **Asking the reader where its switch is** (one question per switch, or a second question at every token) did not beat
  Viterbi's own placement. Writing the decoder's live state back into the text made the next-token emission worse.

## Readouts tried before

All with numbers and commands in `docs/LOG.md` and code in `src/head_of_state/` and `experiments/`:
a multiple-choice question about the most recent text whose option-letter probabilities give P(state | text
so far) (`reader.StreamStateReader`, `h2o.H2OReader`); one stream copy per state opened by that state's
description, scored by next-token likelihood, whose effect faded within about 32 tokens (`readouts.py`,
`window_likelihood.py`); embedding similarity; activation directions. Decoders tried on the question readings
(persist rule, fixed-lag Viterbi, estimated weights and transitions) are there too.
