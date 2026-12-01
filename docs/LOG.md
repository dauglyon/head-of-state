# Experiment log

Newest last. Model: Qwen3.5-4B (bf16) on one RTX 3060 (12 GB) unless stated. Raw outputs go to
`experiments/runs/` (not in git); summary tables to `results/`. Entries dated 2026-11-25 before the
repository existed were run from an earlier unversioned copy of the same scripts; their commands are
given in this repository's layout and reproduce from the same code.

---

**2026-11-25 · Mechanics tests on tiny random models**
- Command: `uv run python tests/test_reader.py`
- Result: a reading through the cached branch equals a full recompute (max diff 3e-8); the cache is
  restored after every reading; re-anchoring keeps a stream running past the context limit; the
  persist rule and the scorer behave on hand-made cases.
- Conclusion: the plumbing is correct; nothing here measures accuracy.

**2026-11-25 · Model choice**
- Checked: weight sizes on Hugging Face; layer layouts in each model's config; transformers 5.24.1
  cache code.
- Result: Qwen2.5-7B needs about 15 GB at bf16 and Gemma 4 E4B ships a 16.0 GB file, so neither fits
  12 GB. Qwen3.5-4B (9.32 GB with its vision encoder; 8.4 GB loaded as text-only) fits. 24 of its 32
  layers are Gated DeltaNet layers, which keep a running state that transformers' `crop` cannot undo.
- Conclusion: use Qwen3.5-4B. Save and restore those states around each question branch (tested in
  `tests/test_reader.py`, case 6).

**2026-11-25 · Demo stream**
- Command: `uv run head-of-state --demo` (2 orderings, a reading at every token, persist 3)
- Result: token accuracy 0.869 raw, 0.837 committed. 4 of 4 switches found, at 3, 9, 11 and 17 tokens
  after the true switch (mean 10). No spurious switches. The prompt shows an empty `<think>` block
  before the `Answer:` prefill, and the option letters are single tokens.
- Conclusion: the method runs end to end on a real model. One 245-token stream is a smoke test, not
  an accuracy estimate.

**2026-11-25 · Scorer fix (TEST_SUITE H7)**
- Change: `score()` now counts a true switch as found only through a commit event into the new
  regime. Before the fix, a decoder that stayed in a regime the stream returned to was credited.
- Command: `uv run python tests/test_reader.py` (case 5b)
- Conclusion: the demo numbers are unchanged, because no regime recurs in the demo.

**2026-11-25 · Declared segment lengths (TEST_SUITE D1)**
- Commands: `uv run python -I experiments/pubmed_rct.py measure`;
  `uv run python -I experiments/wikisection.py measure`
- Result: PubMed 20k RCT dev median sentence is 30 tokens (30,212 sentences). WikiSection en_disease
  validation median merged section is 190.5 tokens (260 documents).
- Conclusion: recorded in the pre-registration table of `docs/TEST_SUITE.md` before any scored run.

**2026-11-25 · Cost profile and speed-ups**
- Measured with the S3 prompt:
  - One stream token: 31 ms.
  - One question pass: 66 ms at 113 tokens, 69 ms at 128 tokens, 96 ms at 129–130 tokens.
  - A reading at every token: 233 ms with 2 orderings, 539 ms with 5.
- Changes:
  - Ran all orderings as one batched pass.
  - Shortened the S3 background description so the question is 126 tokens.
  - With stride N, fed the N tokens since the last reading in one pass.
  - Installed flash-linear-attention.
- Result: 150 ms per token with 2 orderings at every token. With 1 ordering:
  - every token: 103 ms
  - every 4th token: 27 ms
  - every 8th token: 14 ms
  - every 16th token: 7 ms

  On the 10-regime WikiSection prompt the corresponding figures are 248, 153, 40, 20 and 10 ms. The
  demo numbers were identical before and after.
- Conclusion: the cost is now about (stream pass + reading) / stride. The remaining lever is the
  length of the question.

**2026-11-25 · PubMed dev question run, all 5 orderings saved**
- Command: `uv run python -I experiments/pubmed_rct.py run --split dev --n 40 --rotations 5 --out experiments/runs/s3_dev_r5.jsonl`
- Result: stopped by hand at 10 of 40 abstracts. The full sweep was too large for an exploration
  stage. These 10 abstracts (36 switches) are the question-method baseline used below.
- Conclusion: offline replay of saved readings replaces most reruns (`src/head_of_state/decoders.py`;
  checked against the online reader in `tests/test_harness.py`).

**2026-11-25 · Option orderings × stride, offline**
- Command: `uv run python -I experiments/stride_sweep.py` → `results/stride_sweep.md`
- Result (6 abstracts, 21 switches):
  - 1, 2 or 5 orderings give the same accuracy (0.81–0.82).
  - With a reading at every token, no decoder keeps spurious switches at or under 2 per 1k tokens.
  - Reading every 2nd to 8th token meets that cap with a decision latency of 26–32 tokens.
- Conclusion: 1 ordering, reading every 4th–8th token, keeps accuracy at about a tenth of the cost.
  This conflicts with the brief's "one reading per token" and needs the owner's decision.

**2026-11-25 · Readout comparison (question after the stream vs four alternatives)**
- Commands: `uv run python -I experiments/compare_readouts.py E1:gen E1:embed E1:qbefore E1:genrefresh`,
  then `uv run python -I experiments/compare_readouts.py E2:gen E2:embed E2:qafter`. Report:
  `uv run python -I experiments/compare_readouts_report.py` → `results/compare_readouts.md`
- Sets: E1 is 6 PubMed dev abstracts (2,830 tokens). E2 is 2 WikiSection validation streams
  (2,645 tokens, 10 regimes).
- Result (best committed token accuracy E1 / E2):

  | Readout | E1 | E2 |
  |---|---|---|
  | question after the stream | 0.835 | 0.578 |
  | question before the stream | 0.505 | — |
  | next-token likelihood, description at the start | 0.293 | 0.218 |
  | same, refreshed every 64 tokens | 0.289 | — |
  | embedding similarity (bge-m3) | 0.554 | 0.258 |

  The per-token log-likelihood advantage of the right description averaged about 0.01 nats on both
  sets.
- Conclusion: the question readout is the only one with a strong signal on these sets.

**2026-11-25 · Content-free calibration**
- Commands: `uv run python -I experiments/calibration_check.py run`, then `... report` →
  `results/calibration_check.md`
- Result: calibration lowered accuracy from 0.811 to 0.768 (E1) and from 0.578 to 0.389 (E2) with 1
  ordering.
- Conclusion: drop calibration.

**2026-11-25 · Windowed likelihood emissions: fade curve (A) and window sweep (B)**
- Commands: `uv run python -I experiments/window_likelihood_sweep.py run`, then `... report` →
  `results/window_likelihood_sweep.md`
- Sets: 10 PubMed dev abstracts; 2 WikiSection validation streams. Decoder: forward filter, η = 1.
- Fade curve (right minus mean wrong log-probability per token, by distance from the description):
  - PubMed: +0.32 at 0–4 tokens, about +0.08 at 4–32, about 0 beyond 32.
  - WikiSection: +0.43, +0.15, +0.13 and +0.06 up to 32 tokens; about 0 beyond 128.
- Token accuracy by W (fraction of the declared length):

  | W | 0.0625× | 0.125× | 0.25× | 0.5× | 1× | 2× | no window |
  |---|---|---|---|---|---|---|---|
  | PubMed | 0.587 | 0.625 | 0.463 | 0.403 | 0.340 | 0.272 | 0.294 |
  | WikiSection | 0.389 | 0.311 | 0.340 | 0.222 | 0.175 | 0.188 | 0.200 |

  Spurious switches stayed at 58–120 per 1k tokens at every W.
- Conclusion: W = 0.0625 × declared length (2 tokens for S3, 12 for S1), by the pre-stated rule (best
  mean accuracy over the two sets). Recorded in `docs/TEST_SUITE.md` before the scored runs below.

**2026-11-25 · Likelihood vs question, head to head (C), delay by history length (D), windowed question (E)**
- Commands: `uv run python -I experiments/likelihood_vs_question.py run s1_lik s3_qwin s1_q s1_qwin`, then
  `... report` → `results/likelihood_vs_question.md`
- C, PubMed dev (10 abstracts, 36 switches), each method read at every token:
  - windowed likelihood (W = 2): 0.587 accuracy, 26/36 matched, 10.6-token delay, 108 spurious per 1k
  - question, 2 orderings, persist 3: 0.784 accuracy, 34/36 matched, 22.2-token delay, 5.0 spurious per 1k
- C, S1 lag streams (WikiSection test; 12 streams, a symptom→treatment switch each), scored from 16
  tokens before the switch:

  | Method | accuracy | delay (tokens) | spurious per 1k |
  |---|---|---|---|
  | question, full history | 0.879 | 23.7 | 2.9 |
  | question, window W = 12 | 0.581 | 14.8 | 40.0 |
  | windowed likelihood | 0.519 | 54.8 | 51.1 |

- D, mean delay for previous segments of 50 / 200 / 800 / 3000 tokens:
  - question, full history: 21 / 7 / 54 / 13
  - question, window W = 12: 15 / 6 / 29 / 10
  - windowed likelihood: 52 / 74 / 43 / 50
- E on PubMed (W = 2): the question sees 2–3 tokens; accuracy 0.08.
- Conclusion:
  - The question readout stays well ahead of windowed likelihood.
  - With 3 streams per length, D shows no growth of the question method's delay with history length.
  - Windowing the question shortens delay a little but costs about 30 points of accuracy and raises
    spurious switches more than tenfold.

**2026-11-25 · Fixed-lag Viterbi decoder, replayed on saved readings**
- Command: `uv run head-of-state --demo --save-readings experiments/runs/demo_readings.json`; then
  `uv run python -I experiments/decoder_replay.py` → `results/decoder_replay.md`
- Result, against persist 3 (placement error is distance from the true switch to where the final
  labels put it; decision latency adds the lag):
  - Demo: Viterbi L ≥ 8 places every switch 8 tokens after the true switch (persist 3: 10), with 0
    spurious and accuracy 0.869 (persist 3: 0.837).
  - PubMed dev (10 abstracts), L ≥ 8: spurious per 1k drops from 5.8 to 1.0–2.1. Placement 21–25
    tokens (persist 3: 22.7; raw readings 16.6). Accuracy 0.78–0.81 (persist 3: 0.79).
  - WikiSection (2 streams, regimes recur), L ≥ 8: spurious per 1k drops from 17 to 4.5–6.8.
    Placement 15–22 tokens (persist 3: 22.5). Accuracy 0.55–0.58 (persist 3: 0.56).
  - Scaling the emissions by a running regime prior raised PubMed accuracy to 0.88 with 8–9 tokens
    placement. The gain did not hold where regimes recur (WikiSection: placement 7–64, more spurious
    switches). PubMed abstracts list each section once, in a fixed order, which is likely what the
    scaling exploits.
  - Decoded segments under 5 tokens: about 0 per 1k at L ≥ 8.
- Conclusion:
  - Fixed-lag Viterbi mainly removes spurious switches.
  - Placement moves toward the readings' own lag on the demo but not on PubMed.
  - The geometric-duration assumption does not visibly hurt (no surviving short segments), so an
    explicit-duration decoder is not needed yet.

**2026-11-25 · Reading interval adopted as a parameter**
- Decision (owner): a reading every 4th–8th token is acceptable, kept as the `stride` parameter
  (`--stride`). The default stays at every token.
- Change: each reading now labels every token since the previous reading, and `finish()` reads the
  tail, so every token gets a label. Token accuracy in `score()` counts every labelled token. Tested in
  `tests/test_reader.py`, case 9.
- Commands: `uv run head-of-state --demo --stride 8 --rotations 1 --persist 1` (and `--persist 2`, `3`);
  PubMed dev persist × stride replayed offline from `experiments/runs/s3_dev_r5.jsonl`.
- Result:
  - Demo, every 8th token, 1 ordering, persist 1: committed accuracy 0.894, 4 of 4 switches, mean delay
    8 tokens, 0 spurious. With persist 3 at the same stride: 0.645, 3 of 4, 18.7 tokens.
  - PubMed dev (10 abstracts), 1 ordering, every 8th token, persist 1: 0.795 accuracy, 19.3-token
    delay, 7.1 spurious per 1k. Every token, persist 3: 0.779, 22.5, 7.7.
- Conclusion: `persist` counts readings, so it has to shrink with the stride. Every 8th token with
  persist 1 matches every token with persist 3 at about a seventh of the cost.

**2026-11-25 · Evidence mechanism, Path 1b: double counting (offline)**
- Command: `uv run python -I experiments/evidence_table.py` → `results/evidence_table.md`
- Data: the saved asked readings (PubMed dev, 10 abstracts, 1 and 2 option orderings, every token);
  WikiSection validation (2 streams, regimes recur).
- New scorer: `src/head_of_state/metrics.py`. It adds boundary F1 within ±8 and ±16 tokens, and Brier
  score and ECE on the probabilities each decoder reports.
- Result, PubMed, 1 ordering:
  - Raw argmax: accuracy 0.794, ECE 0.037, 41 spurious per 1k.
  - Forward filter: accuracy 0.774, ECE 0.205, 3.5 spurious per 1k. Tempering (η = 0.5, 0.25) leaves
    ECE at 0.20 and lowers accuracy.
  - Dividing by the mean prediction over unlabelled positions: 0.758, ECE 0.22.
  - Dividing by a running prior: accuracy 0.834 and delay 13.2 tokens (filter: 25.9), but 12.5
    spurious per 1k.
- Result, WikiSection: the running prior gives accuracy 0.563 (raw 0.564), delay 12.0 tokens (filter:
  17.3) and 17 spurious per 1k.
- Conclusion: filtering the asked probabilities makes them overconfident (ECE about 0.04 → 0.20),
  which is the double-counting signature; tempering does not repair it. The running prior trades lower
  delay for more spurious switches, and its accuracy gain holds only on PubMed.

**2026-11-25 · Evidence mechanism, Path 2a: how concentrated the likelihood evidence is (offline)**
- Command: `uv run python -I experiments/likelihood_concentration.py` → `results/likelihood_concentration.md`
- Result:
  - Description only at the start: the top 10% of tokens carry 74% (PubMed) and 69% (WikiSection) of
    the positive log-likelihood ratio, and the mean ratio is about 0.
  - With the declared hopped window: 48% and 61%, and the mean ratio is positive.
  - On PubMed the evidence sits on number and statistics tokens (`0`, `=`, `P`, `%`, `vs`, `placebo`).
- Conclusion: the evidence decays within about 32 tokens and sits on a few content tokens. That meets
  the brief's stop condition, so Path 2 is closed as no-go and the reset-on-switch variant is not run.

**2026-11-25 · Supervised ceiling, checked**
- Source: Dernoncourt & Lee 2017, Table 3 (https://ar5iv.labs.arxiv.org/html/1710.06071).
- Result: bi-ANN (bi-LSTM token and sentence layers with a CRF) scores F1 90.0 on the PubMed 20k RCT
  test set. The paper does not state the averaging. It is a sentence-level score on the test split,
  so it is not directly comparable with token accuracy on dev.

**2026-11-25 · Evidence mechanism, Paths 1a and 1c: asking with the question seeing only the last W tokens**
- Commands: `uv run python -I experiments/windowed_asking.py run`, then `... report` →
  `results/windowed_asking.md`
- Setup: windows declared before the runs as fractions of the declared segment length: PubMed
  1×, 2× and 4× (30 / 60 / 120 tokens); S1 0.25×, 0.5× and 1× (48 / 95 / 190 tokens). 1 option
  ordering, a reading every 2nd token, one batched pass per reading over opening + window + question
  (79–171 ms per reading).
- Result, PubMed (10 abstracts), delay of the raw readings:
  - full history: 16.4 tokens
  - last 30 tokens: 17.9
  - last 60 tokens: 15.2
  - last 120 tokens: 21.9

  Accuracy 0.756 / 0.796 / 0.761 against 0.795 with full history.
- Result, S1 (12 streams), forward filter:
  - delay 18.8 / 22.5 / 20.0 tokens against 23.7 with full history
  - accuracy 0.767 / 0.826 / 0.857 against 0.879
  - only the 800-token history condition gets shorter (about 37 against 54 tokens)
- Conclusion: restricting the question to recent tokens does not remove the lag, so earlier history is
  not its cause. A new section stays ambiguous to the question until enough of it has arrived. Small
  windows also cost accuracy on S1.

**2026-11-25 · Evidence mechanism, Path 3: activation directions and the asking cascade**
- Commands: `uv run python -I experiments/activation_directions.py run`, then `... report` →
  `results/activation_directions.md`; the consolidated table is `results/evidence_table.md`.
- Setup:
  - Residual-stream activations at layers 16 / 20 / 24 / 28 of 32, from one pass over each abstract
    (0.51 ms per token).
  - 3a: 20 passages per regime written by the model from the regime's name and description only.
  - 3b: directions fitted on abstracts 1–5 labelled by asking (full history, running-prior filter);
    no gold labels.
  - 3c: logistic probe on gold labels of abstracts 1–5.
  - 3b and 3c are scored on abstracts 6–10 (18 switches). The layer, 24, was chosen with 3a on all
    10 dev abstracts.
- Result on abstracts 6–10, forward filter:

  | Mechanism | accuracy | delay (tokens) | spurious per 1k | ECE |
  |---|---|---|---|---|
  | asking | 0.760 | 27.3 | 2.1 | 0.22 |
  | 3a (model-written passages) | 0.743 | 57.7 | 18.3 | 0.17 |
  | 3b (distilled from asking) | 0.821 | 7.9 | 19.1 | 0.10 |
  | 3c (gold-label probe) | 0.847 | 24.6 | 28.7 | 0.12 |
  | bge-m3 similarity | 0.599 | — | — | — |

  3a misses 8 of 18 switches.
- Result, 3d cascade (the cheap reading everywhere, the asked reading wherever the filter's entropy
  is above a threshold):
  - With 3a, asking at 9% of tokens gives 0.810 accuracy, 19.6-token delay and 2.9 spurious per 1k,
    at an estimated 9 ms per token. That is better than either part alone.
  - With 3b, asking more never helps: 3b alone is already ahead of asking.
- Conclusion: directions distilled from asking are the most promising per-token sensor so far. They
  are 200 times cheaper than asking and switch 3.5 times sooner, but have more spurious switches.
  The sample is small (5 held-out abstracts), the directions are fitted per regime set without gold
  labels (a departure from the original brief), and they have not yet been tested where regimes
  recur or on S1.

**2026-11-25 · Distilled activation directions on more data and where states recur**
- Commands: `uv run python -I experiments/distilled_directions.py run`, then `... report` →
  `results/distilled_directions.md`
- Setup: the Path 3 settings, unchanged (layer 24, each token's own activation, difference of means,
  warm-up labels from the running-prior filter over asked readings).
- Result, PubMed dev abstracts 11–40 (97 switches), directions fitted on asked labels of abstracts 1–10:
  - Distilled directions: 0.734–0.756 accuracy, 17–20-token delay, 11–23 spurious per 1k.
  - Asking every 8th token alone: 0.694 accuracy, 34.5-token delay.
  - Both fused in one filter: 0.790 accuracy, 13.5-token delay, 29 spurious per 1k, at about 15 ms
    per token.
- Result, WikiSection validation streams 3–6 (10 states, recurring), directions fitted on asked labels
  of streams 0–2:
  - Distilled directions: 0.28–0.33 accuracy.
  - Asking alone (every 2nd token): 0.599.
  - Fused: 0.556–0.582.
- Result, S1 lag streams (directions fitted on WikiSection validation):
  - Distilled directions: 0.702 accuracy, 13.3-token delay, 30 spurious per 1k.
  - Full-history asking: 0.879, 23.7 tokens, 2.9 per 1k.
  - The distilled delay does not grow with history (19 / 5 / 23 / 6 tokens).
- Conclusion: the earlier 0.82 on 5 held-out abstracts did not hold up. Distilled directions are fast
  and react sooner, but they generalise poorly, and with 10 similar states they fail. Asking stays the
  per-token sensor. Directions are worth keeping only as a supplement fused with sparse asking, and
  only on state sets where they carry signal (here PubMed).

**2026-11-25 · First scored runs with frozen settings (PubMed test, null streams)**
- Frozen settings, recorded in `docs/TEST_SUITE.md` before the runs: 1 option ordering, a reading
  every 8th token, persist 1, prior-power 0, max_ctx 8192, keep_ctx 2048, forward filter η = 1
  (persist 1 reported alongside).
- Commands: `uv run python -I experiments/scored_runs.py run`, then `... report` →
  `results/scored_runs.md`
- Result, S3 (30 PubMed 20k RCT test abstracts, 98 switches, 13.7 ms per token):
  - persist 1: token accuracy 0.701, 83/98 switches, mean delay 26.8 tokens, 8.2 spurious per 1k
  - forward filter: 0.647, 77/98, 39.0 tokens, 3.0 spurious per 1k
  - The same setting scored 0.795 on 10 dev abstracts.
- Result, S2 (4 single-state WikiSection test streams, 15,039 tokens, 21.1 ms per token): false
  switches per 1k, 24.5 with persist 1 and 5.3 with the filter. Share of tokens on the true state:
  - treatment 95%, diagnosis 88%
  - symptom 48%, often read as epidemiology or mechanism
  - cause 49%, often read as mechanism or epidemiology
- Conclusion: on held-out data the cheap frozen setting scores about 0.70, well below the 0.80 seen on
  the small dev sample. Some states are rarely mistaken and others are often confused with related
  states, so the descriptions of those states are the next lever.

**2026-11-25 · S1 seam control (re-anchoring the cache)**
- Commands: `uv run python -I experiments/seam_runs.py run`, then `... report` → `results/seam_runs.md`
- Setup: one stream of whole WikiSection en_disease test articles (15,440 tokens), frozen settings.
  The cache re-anchors to opening + last 2,048 tokens when it would pass 8,192, at stream positions
  7,936 and 13,824. Run B starts about 1,000 tokens later, so each switch sits at a different distance
  from the seams.
- Result:
  - Switches within 500 tokens after a seam: 7 of 7 found, mean delay 20.6 tokens.
  - Elsewhere: 57 of 69 found, 34.0 tokens.
  - Matched pairs (the same switch near a seam in one run and away from it in the other) were no
    slower near the seam.
  - Committed switches in the 24 tokens right after a seam: 4 across the 4 seams, against about 2
    expected from the background rate. Inconclusive.
  - The background rate on these whole-article streams is 19–21 spurious switches per 1k (persist 1).
- Conclusion: re-anchoring does not delay or lose switches. A small label jump right at the seam is
  possible but not established with 4 seams.

**2026-11-25 · H2O-Lightning-4B as the readout model**
- Why: H2O-Lightning-4B (h2oai/h2o-lightning-4b, Apache-2.0) is an open-weights Jev-class decision
  model fine-tuned from Qwen3.5-4B to answer choice questions about a record with calibrated option
  probabilities. It was not considered when the base model was chosen.
- Setup: `head_of_state.h2o.H2OReader` builds the model's own prompt format around the cached stream
  (system line, `record:`, `question:`, lettered `options:`, `Answer:` prefill, choice temperature
  0.75). The prompt text was checked identical to the model's serving shim. Frozen settings and the
  scored streams of the previous entry.
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/h2o_readout.py run`, then
  `... report` → `results/h2o_readout.md`
- Result, PubMed test (30 abstracts), persist 1, base model → H2O-Lightning:
  - token accuracy 0.701 → 0.757
  - boundary F1 ±8 0.26 → 0.43
  - mean delay 26.8 → 18.8 tokens
  - spurious per 1k 8.2 → 7.2
  - ECE 0.142 → 0.059
  - cost about 13–14 ms per token for both
- Result, null streams: the true state held for 0.705 of tokens (base 0.622), with 14.4 false
  switches per 1k under persist 1 (base 24.5) and 4.3 under the filter (base 5.3).
- Conclusion: the decision-tuned model is better on every measure at the same cost, including about 8
  tokens less delay and much better calibrated probabilities.

**2026-11-25 · H2O-Lightning-4B made the default model**
- Decision (owner): H2O-Lightning-4B becomes the default model of the `head-of-state` command and the
  demo. `--prompt auto` uses its prompt format for H2O-Lightning models and the original format for any
  other model (`--model Qwen/Qwen3.5-4B`).
- Commands: `uv run head-of-state --demo --model <local checkout>`, with and without
  `--stride 8 --rotations 1 --persist 1`; and `uv run head-of-state --demo --model Qwen/Qwen3.5-4B --stride 8 --rotations 1 --persist 1`
- Result, demo:
  - H2O-Lightning, defaults: committed accuracy 0.841, 4 of 4 switches, 9.8-token mean delay,
    0 spurious (base model: 0.837, 4/4, 10.0, 0).
  - H2O-Lightning, every 8th token with persist 1: 0.861, 4 of 4 switches, 2 spurious. "Thanks Priya,
    nice to meet you" is read as closing for one reading.
  - The base model at the same setting still gives 0.894 with no spurious switches.
- Conclusion: on the 245-token demo the two models are on a par. The 30-abstract test comparison is
  the evidence for the default.

**2026-11-25 · S5: speaker roles in doctor–patient conversations (ACI-Bench)**
- Data: ACI-Bench (CC BY 4.0) `clinicalnlp_taskB_test1`, the first 10 two-speaker encounters (11,921
  tokens). Speaker tags removed, one turn per line, the tags as gold. Declared length 12 tokens (median
  turn, train split; recorded in `docs/TEST_SUITE.md` before the run). Unit "the last turn".
  H2O-Lightning-4B.
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/aci_bench.py run`, then `... report`
  → `results/aci_bench.md`
- Result, frozen settings (every 8th token, 12.8 ms per token):
  - token accuracy 0.855 (persist 1) and 0.862 (filter)
  - switches matched 181–199 of 378, caught within about 3 tokens
  - 2.6–4.8 spurious per 1k, ECE 0.03–0.06
- Result, every token on 3 encounters (not frozen, 95.7 ms per token): 0.835–0.846 accuracy, 76–77 of
  194 switches matched. The frozen setting on the same 3 encounters scored 0.875–0.882.
- Conclusion: who is speaking is read quickly and accurately, so detection lag depends on how clearly
  the text signals a change. About half the turn changes are missed because many turns are shorter
  than the reading interval or the commit rule allows; reading every token does not recover them.

**2026-11-25 · Correction: delay is now counted from the switch token**
- Change: `score()` counted a switch's delay from the first reading after the true switch. With a
  reading every N tokens that left out the wait for that reading (0 to N−1 tokens), so delays of
  sparse-reading runs were understated. Delay now runs from the token where the true switch happens.
  Tested in `tests/test_reader.py`, case 10. Every results table was regenerated from the saved runs.
- Corrected delays (old → new), runs with sparse readings:
  - PubMed test, every 8th token: base model, persist 1, 26.8 → 30.7 tokens (filter 39.0 → 42.8);
    H2O-Lightning, persist 1, 18.8 → 22.8 (filter 27.0 → 31.0).
  - ACI-Bench, every 8th token: 2.9–3.8 → 6.4–7.2 tokens. A breakdown of the caught turn changes:
    3.4 tokens of wait until the next reading, then 86% labelled correctly at that first reading.
  - Seam control: 20.6 → 23.4 near seams, 34.0 → 36.9 elsewhere.
  - Asking every 8th token on PubMed dev 11–40: 34.5 → 38.3. Windowed asking and S1 runs read every
    2nd token and changed by about 1 token (`results/windowed_asking.md`,
    `results/likelihood_vs_question.md`).
  - Stride sweep: see `results/stride_sweep.md`.
- Accuracy, switch counts and spurious rates are unchanged. Runs that read every token are unchanged.

**2026-11-25 · Bisection between disagreeing readings; per-token scoring; Viterbi on the scored sets**
- Change 1, `--refine` (`StreamStateReader.refine`): with a reading every N tokens, where two
  consecutive readings disagree on the likeliest state, the reader bisects the gap (+4, then ±2, then
  ±1 tokens for N = 8). Each probe rebuilds the cache from a snapshot taken at the previous reading, so
  the main cache is untouched. Tested in `tests/test_reader.py` (cases 11 and 11b): probes equal the
  readings of an every-token reader, and regular readings are unchanged.
- Change 2, scoring: `metrics.stream_counts` averaged accuracy, Brier and ECE over readings and placed
  a predicted boundary at the reading. It now expands each reading over the tokens it labels and scores
  per token, with a boundary at the first token of the span whose label changes. Runs that read every
  token are unchanged. With a fixed interval the change is small (PubMed test, base model 0.701 →
  0.712; H2O-Lightning 0.757 → 0.763; ACI-Bench 0.855 → 0.842). With bisection it is large, because
  probes concentrate at ambiguous boundaries. All tables using these metrics were regenerated.
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/refine_runs.py run`, then
  `... report` → `results/refine_runs.md`
- Result, H2O-Lightning, frozen settings, persist 1 (every 8th token → plus bisection):

  | Set | token accuracy | boundary F1 ±2 | delay (tokens) | spurious per 1k | ms per token |
  |---|---|---|---|---|---|
  | ACI-Bench | 0.842 → 0.855 | 0.24 → 0.39 | 6.4 → 3.6 | 2.6 → 1.7 | 13 → 18 |
  | PubMed test | 0.763 → 0.755 | 0.22 → 0.20 | 22.8 → 20.1 | 7.2 → 8.5 | 13 → 18 |

- Result, Viterbi on the same readings:
  - Offline Viterbi on PubMed: boundary F1 ±16 0.52 → 0.61, spurious per 1k 7.2 → 2.1.
  - On ACI-Bench it adds spurious switches (17–49 per 1k). With 12-token turns and a reading every
    8 tokens, the declared length is 1.5 readings, so the transition model is no longer sticky.
- Conclusion: bisection resolves switches below the reading interval where the change is sharp
  (speaker turns), at about 40% more cost. It cannot place a switch before the readings turn, so it
  does not help where they drift (PubMed sections). Viterbi suits sets whose segments span several
  readings.

**2026-11-25 · Audit of the evaluation code, and fixes**
- An independent review of the scoring and evaluation code, plus my own review, found these problems.
  All are fixed in code, and every results table was regenerated from the saved runs.
  1. **Bisection delay.** A switch placed by a bisection probe was scored from the probe's position,
     but it was only decided at the next regular reading. Readings now carry `decided`, and delay runs
     to it. Bisection does not shorten delay (ACI-Bench 5.9 → 6.0 tokens, PubMed 22.8 → 23.4). It
     sharpens placement only (ACI-Bench boundary F1 ±2 0.24 → 0.39). The earlier "6.4 → 3.6" was wrong.
  2. **Switch counts.** True switches were counted only between readings, so short segments vanished
     at stride 8. They now come from the token-level gold, and an unread segment counts as missed.
     ACI-Bench: 190 of 545 turn changes caught (about a third), not "about half".
  3. **Transition model.** It was built from "declared length ÷ readings". With 12-token turns read
     every 8 tokens, that favoured switching. It is now the per-token chain raised to the gap between
     readings (`reader.sticky_transition`). The ACI-Bench filter has 1.5 spurious per 1k (was 4.8),
     and Viterbi on ACI-Bench is no longer degenerate.
  4. **Two accuracy definitions.** `decoders.evaluate` scored one token per reading. It now goes
     through the same per-token scoring as everything else.
  5. **Lookahead.** At a reading every 8th token, a token's label comes from a reading up to 7 tokens
     later. That is why the every-8th-token accuracy looked higher than every-token accuracy. The
     every-token readings rebuilt into the every-8th-token scheme give the same accuracy (PubMed test
     0.759 against 0.763), and with 4–8 tokens of lookahead every-token labels reach 0.762–0.764.
  6. **Mixed comparisons and selection.**
     - Some comparisons changed the decoder together with the reading interval.
     - The README picked a different decoder per row.
     - H2O-Lightning and the revised settings were chosen after seeing the first test samples.
     - Headline numbers now come from new held-out samples with one pre-registered decoder (next
       entry).
     - The earlier claim that H2O-Lightning was "better on every measure" was wrong: under the
       forward filter it had more spurious switches (3.8 against 3.0 per 1k).
  7. **Unequal starting points in S1.** In the S1 comparison, the likelihood path was filtered over
     the whole stream but the question method only near the switch. Both are now decoded and scored
     from the same token.
  8. **Unread tails.** Tokens after the last regular reading were never read. `run_stream` now calls
     `finish()`; runs made before this miss up to the last stride − 1 tokens per stream.
- Tests: `tests/test_reader.py`, case 12 (unread segments counted as missed, decision-time delay, a
  sticky transition across 8-token gaps).

**2026-11-25 · Revised judging (settled labels) and the held-out confirmation**
- Judging, revised before the held-out samples were scored and recorded in `docs/TEST_SUITE.md`:
  - The output is judged on its settled labels: Viterbi over all readings, each reading treated as
    evidence for the state round(0.2 × declared length) tokens earlier. The code is
    `head_of_state.settle`.
  - Time to notice (the online decision, no lookahead) is reported beside it and not counted as error,
    because a stream read left to right cannot know what comes next.
  - Reason: the earlier scoring compared a live labeller with hindsight gold. At "Okay, let's…" the
    readings correctly answer "problem" about the previous sentences, so the first tokens of every new
    segment were counted as errors that no left-to-right reader can avoid.
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/scored_heldout.py run S3|ACI|S2`;
  `uv run python -I experiments/settled_judging.py` → `results/settled_judging.md`;
  `uv run python -I experiments/scored_heldout.py report` → `results/scored_heldout.md` (live decoders)
- Result, held-out samples (H2O-Lightning-4B, every token, 1 ordering; about 100 ms per token):

  | Sample | settled accuracy | boundary F1 ±8 / ±16 | switches placed within 16 tokens | spurious per 1k | time to notice |
  |---|---|---|---|---|---|
  | PubMed test abstracts 31–60 | 0.788 | 0.51 / 0.57 | 63 of 95 | 4.5 | 22.8 tokens |
  | ACI-Bench encounters 11–20 | 0.868 | 0.56 / 0.58 | 199 of 476 | 0.7 | 5.1 tokens |
  | 2 null streams (symptom, cause) | 0.468 | — | — | 7.0 | — |

  Live labels with the forward filter, for comparison: 0.750 (PubMed) and 0.841 (ACI-Bench).
- Result, demo with settled labels: switches at tokens 51 / 95 / 167 / 214 against true 49 / 97 / 163 /
  213; settled token accuracy 0.963 (live 0.841).
- Conclusion: once corrected labels are judged, most of the apparent lag disappears. What remains is
  the time to notice, set by how soon the text reveals the change. Short conversational turns are still
  mostly missed, and related states (symptom, cause) are still often confused.

**2026-11-26 · How to ask a Jev-class model: documented question formats, small comparison**
- Research: a literature and documentation survey of how Jev-class decision models should be asked.
  Sources: TypeSafe's Jev docs, the H2O-Lightning card, Sun et al., AnyJev, LLM-as-Jev, Large Decision
  Models, Releasing the Inner Jev. Documented recommendations:
  - state the exact condition and mark the target in the record;
  - use neutral option names, with the meaning carried by the descriptions;
  - average over option orders;
  - prefer a JSON record with named parts;
  - send only what the decision needs;
  - give examples for options the model confuses;
  - one joint choice beats one yes/no question per option, by 2–5 points in the papers.
- Command: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/ask_variants.py run_research`,
  then `... report` → `results/ask_variants.md`
- Setup: tuning data only, small (3 PubMed dev abstracts, 1 WikiSection validation stream, 1 ACI-Bench
  train encounter), a reading every 4th token, H2O-Lightning-4B. Judged on settled labels.
- Result (settled token accuracy; current question → R1 → R2):
  - PubMed: 0.878 → 0.893 → 0.927, time to notice 18.3 → 10.7 → 7.1 tokens
  - ACI-Bench: 0.847 → 0.923 → 0.924, turn changes placed within 16 tokens 16 → 37 of 54
  - WikiSection: 0.675 → 0.547 → 0.523
  - R1 is the current sentence (or line) as its own part of the record with a direct question; R2 adds
    neutral option names.
- Other arms against R1:
  - two option orders, a JSON record, a domain-worded question, recent text only and two real examples
    per state did not help;
  - one yes/no question per state was much worse on every set (PubMed 0.452).
- Conclusion: marking the current sentence or line as the target, with neutral names, helps where the
  states change at that scale (sections of an abstract, speaker turns). It hurts for multi-sentence
  topic sections (WikiSection), where one sentence alone is often ambiguous. These are small samples;
  a larger check and a passage-sized target for WikiSection are next.

**2026-11-26 · Targeted question, larger tuning check**
- Command: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/ask_confirm.py run`, then `... report`
  → `results/ask_confirm.md`
- Setup: tuning samples not used in the first comparison; a reading every 4th token; settled labels.
- Result (current question → R2):
  - ACI-Bench train encounters 2–4 (230 turn changes): accuracy 0.871 → 0.905, turn changes placed
    within 16 tokens 63 → 159, boundary F1 ±8 0.42 → 0.81, time to notice 5.3 → 2.9 tokens.
  - PubMed dev abstracts 4–10: accuracy 0.894 → 0.872, time to notice 18.3 → 10.6 tokens.
  - WikiSection validation, with the last 3 sentences as the target: 0.533 → 0.507.
- Conclusion: marking the current line as the target is a large gain for conversations. For abstracts
  it trades a little accuracy for faster noticing, and the earlier 0.927 came from 3 abstracts. For
  multi-sentence topic sections it does not help.

**2026-11-26 · Targeted question on conversations, held-out check**
- Declared in `docs/TEST_SUITE.md` before the run: ACI-Bench test encounters 21–30, the current
  question against R2 (the current line as its own part of the record, a direct question, neutral
  option names), both read every 4th token by H2O-Lightning-4B, settled labels.
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/ask_heldout.py run`, then
  `... report` → `results/ask_heldout.md`
- Result (507 turn changes, current → targeted):
  - token accuracy 0.793 → 0.831
  - turn changes placed within 16 tokens 167 → 341 (33% → 67%)
  - boundary F1 ±8 0.47 → 0.79
  - time to notice 7.7 → 3.7 tokens
  - spurious per 1k 0.7 → 0.6
- Conclusion: confirmed on held-out conversations. Available as `--target line` (off by default).

**2026-11-26 · Conversations without line breaks (stopped; speaker work parked)**
- Command: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/aci_unsegmented.py run` (stopped
  after the first version), then `... report`
- Setup: ACI-Bench test encounters 31–38 joined with spaces, so speaker changes are not marked by line
  breaks (the text has no punctuation either); the current question, a reading every 4th token, settled labels.
- Result (8 encounters, 10,502 tokens, 355 speaker changes): token accuracy 0.793; labelling every token
  "doctor" scores 0.734. 67 of 355 changes placed within 16 tokens; time to notice 11 tokens. The
  comparison with line breaks was not run.
- Majority-state accuracy of earlier conversation samples: 0.729 (held-out encounters 11–20, reported
  0.87) and 0.67 (encounters 21–30).
- Conclusion: in all earlier conversation runs each turn was one line, so the boundaries were given and
  only the speaker was inferred. Without that, the gain over always answering "doctor" is 6 points.
  Speaker turns (median 12 tokens) are not the state changes this tool is for; this line of work stops
  here, and evaluation returns to HANDOFF task 5 (labelled documents joined into streams, several
  unrelated state lists).

**2026-11-26 · Joined labelled documents, three unrelated state lists (HANDOFF task 5)**
- Declared in `docs/TEST_SUITE.md` before the run. Commands: `uv run python -I experiments/joined_documents.py
  measure`; `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/joined_documents.py run`, then `... report`
  → `results/joined_documents.md`
- Setup: segments of one or more same-label documents (sizes 64–512 tokens), joined with single spaces, so
  nothing in the formatting marks a switch; 3 streams of about 2,000 tokens per list, seed 0; a reading at
  every token, H2O-Lightning-4B. Declared lengths from seed-1 streams: AG News 270, WikiSection 441, IMDB 274.
- Result, settled labels with the pre-registered reading shift (0.2 × declared length) / without it:
  - AG News, 4 topics: token accuracy 0.779 / 0.865 (always the most common state 0.338); switches placed
    within 16 tokens 6 / 15 of 21; time to notice 33 tokens.
  - WikiSection, 10 section types: 0.616 / 0.683 (0.271); 3 / 4 of 8; time to notice 90 tokens.
  - IMDB, positive / negative: 0.890 / 0.889 (0.507); 3 / 7 of 19; time to notice 49 tokens.
- The shift moves every reading 54–88 tokens earlier here, and placed AG News switches a median 48 tokens
  early. Without it, Viterbi puts switches after the true point (AG News median +6 tokens, IMDB +28: a
  review's opening plot summary carries no sentiment).
- Time to notice did not grow with the length of the segment before the switch (HANDOFF question 1), on
  4–12 switches per length bin.
- Conclusion: on streams whose switches are not marked by formatting, the readings plus Viterbi beat the
  most-common-state baseline by 38–53 points. The 0.2 × length shift is wrong for long segments: how far a
  reading runs behind the text depends on how much new text the model needs, not on the segment length. The
  unshifted rule was chosen after seeing these streams, so it is confirmed on new streams (seed 2) next.

**2026-11-26 · Joined labelled documents, confirmation on new streams; judging revised**
- Declared in `docs/TEST_SUITE.md` before the run. Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I
  experiments/joined_documents.py run --seed 2`, then `... report --seed 2` → `results/joined_documents_seed2.md`
- Setup: as the seed-0 run; 3 new streams per list built with seed 2 from documents not used in the seed-0
  streams.
- Result, settled labels without the reading shift (with the 0.2 × length shift in brackets):
  - AG News: token accuracy 0.874 (0.832), always the most common state 0.339; switches placed within 16
    tokens 10 of 18 (3); time to notice 30 tokens.
  - WikiSection: 0.655 (0.642), baseline 0.296; 5 of 11 (2); time to notice 92 tokens.
  - IMDB: 0.809 (0.811), baseline 0.665; 5 of 15 (1); time to notice 55 tokens.
- The held-out PubMed and null streams re-judged without the shift: PubMed 0.776 (0.788 with its 6-token
  shift), 63 of 95 placed either way; null streams 0.468 either way.
- Conclusion: confirmed. Settled labels are now the Viterbi path over the readings where they were taken
  (TEST_SUITE judging revised; the CLI's settled output changed to match). Viterbi still places most switches
  after the true point, because the readings name the new state only once its text shows it.

**2026-11-26 · Does the earlier stream hold the readings back? (HANDOFF question 1, joined documents)**
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/joined_inertia.py run`, then
  `... report` → `results/joined_inertia.md`
- Setup: for each of the 48 switches in the seed-0 joined-document streams, the first 128 tokens of the new
  segment read again alone (nothing before them), against the in-stream readings at the same tokens.
- Result, mean probability of the new state 8 / 16 / 64 tokens into the new segment, in stream → alone:
  - AG News: 0.46 → 0.76, 0.56 → 0.82, 0.67 → 0.79
  - IMDB: 0.34 → 0.65, 0.46 → 0.74, 0.71 → 0.89
  - WikiSection: 0.35 → 0.33, 0.42 → 0.55, 0.61 → 0.70
- Conclusion: for news topics and review sentiment, the text before the switch holds the readings back:
  the new text alone is named within a few tokens, in the stream only after tens of tokens. For disease
  article sections the new text itself is ambiguous at first, as the earlier windowed-question runs found
  on WikiSection. Part of the hold-back is the question itself, which asks about "the last few sentences"
  and so still covers the previous segment for the first sentence or two.

**2026-11-26 · Joined documents: asking about the current sentence (tuning streams)**
- Declared in `docs/TEST_SUITE.md` before the run. Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I
  experiments/joined_documents.py run --target sentence`, then `... report --target sentence` →
  `results/joined_documents_target_sentence.md`
- Setup: the seed-0 streams; the current sentence as its own part of the record, a direct question,
  neutral option names; every token; settled labels without shift.
- Result, current question → current-sentence question:
  - AG News: accuracy 0.865 → 0.881, switches placed within 16 tokens 15 → 18 of 21, time to notice
    33 → 13 tokens, spurious per 1k 3.1 → 4.9
  - WikiSection: 0.683 → 0.628, 4 → 8 of 8, 90 → 70 tokens, spurious 4.8 → 14.0
  - IMDB: 0.889 → 0.881, 7 → 7 of 19, 49 → 46 tokens, spurious 2.1 → 2.3
- Offline, both readings combined as two emission streams in Viterbi (product of the probabilities, each
  raised to 0.5): AG News 0.903, WikiSection 0.675, IMDB 0.881, at twice the reading cost.
- Conclusion: not better on every list, so no confirmation run and no change of default. Asking about one
  sentence notices news-topic changes much sooner but gives noisier readings where a state spans many
  sentences (disease-article sections), as on WikiSection before.

**2026-11-26 · Joined documents: reading interval and decoder length (HANDOFF task 6, offline)**
- Commands: `uv run python -I experiments/joined_knobs.py > results/joined_knobs.md`, then the
  `plot_tradeoff.py` line in its docstring → `results/joined_knobs.html`
- Setup: the saved every-token readings of the seed-0 streams, replayed. Keeping every Nth reading
  reproduces `--stride N`, since a reading at token N sees the same cache either way. Decoder length 0.25×
  to 4× the declared length; reading interval 1 to 16 tokens.
- Result:
  - The decoder length changes almost nothing at one reading per token (AG News accuracy 0.865 at every
    length): each reading is counted as independent evidence, and with one per token they outweigh the
    transition probabilities.
  - Reading less often lowers false switches and keeps or raises settled accuracy; time to notice grows.
    Every token → every 8th token: AG News 0.865 → 0.886, false switches 3.1 → 1.9 per 1k, time to notice
    33 → 50 tokens; WikiSection 0.683 → 0.706, 4.8 → 1.6; IMDB 0.889 → 0.891, 2.1 → 1.5, 49 → 64.
  - Keeping every reading but raising each to the power η (η = 1/8) gives the same trade: AG News 0.898,
    WikiSection 0.712, IMDB 0.885.
  - Mean time to notice is averaged over the switches the live output noticed, so it moves when one slow
    switch drops in or out (WikiSection: 90 tokens at every token, 26 at every 2nd).
- Conclusion: consecutive readings are not independent evidence, and the decoder treats them as if they
  were. Reading every token buys earlier noticing only; settled labels are as good or better from a reading
  every 4th–8th token at a quarter to an eighth of the cost.

**2026-11-26 · Reading weight η = 1/8, checked on the confirmation streams (offline)**
- Declared in `docs/TEST_SUITE.md` before scoring. Command: `uv run python -I experiments/joined_eta.py >
  results/joined_eta.md`
- Result, η = 1 → 1/8 on the saved seed-2 readings (every token):
  - AG News: accuracy 0.874 → 0.879, placed within 16 tokens 10 → 8 of 18, false switches 2.4 → 1.6 per
    1k, time to notice 30 → 56 tokens
  - WikiSection: 0.655 → 0.669, 5 → 5 of 11, 5.3 → 2.1, 92 → 197
  - IMDB: 0.809 → 0.833, 5 → 4 of 15, 2.4 → 1.7, 55 → 90
- Conclusion: a trade, not a gain: slightly higher accuracy and 30–60% fewer false switches for much later
  noticing and a few switches placed further off. The default stays η = 1; the trade is the same one a
  longer reading interval gives at lower cost.

**2026-11-26 · Decoders on the same readings, joined documents (HANDOFF question 2, offline)**
- Command: `uv run python -I experiments/joined_decoders.py > results/joined_decoders.md`
- Result, seed-2 streams, every token (raw argmax / persist 3 / forward filter / Viterbi):
  - AG News: accuracy 0.858 / 0.858 / 0.859 / 0.874; false switches per 1k 27.9 / 6.6 / 3.4 / 2.4
  - WikiSection: 0.630 / 0.634 / 0.628 / 0.655; 91.1 / 24.1 / 10.5 / 5.3
  - IMDB: 0.800 / 0.799 / 0.803 / 0.809; 33.2 / 8.2 / 4.8 / 2.4
- Conclusion: as the literature in HANDOFF expects, decoding changes stability far more than accuracy:
  Viterbi removes about 90% of the raw readings' false switches and adds 1–2.5 points of accuracy. Raw
  argmax places the most switches within 16 tokens only because it switches so often.

**2026-11-26 · Settled labels from the evidence each reading adds**
- Declared in `docs/TEST_SUITE.md` before scoring the sets below. Command: `uv run python -I
  experiments/joined_evidence.py > results/joined_evidence.md`
- Reason: a reading is the model's answer given all text so far, a running estimate of the state, which is
  what an HMM's forward pass produces. Decoding readings as evidence counts the history again at every token
  (why the decoder length barely mattered, and why consecutive readings acted as repeated evidence). The
  forward identity estimate_t ∝ evidence_t × (estimate_{t-1} A) gives evidence_t ∝ reading_t / (reading_{t-1}
  A); Viterbi decodes that with the declared segment length (`settle.reading_evidence`).
- The A in that identity is how fast the readings themselves change, a property of the model and question.
  Chosen once on the seed-0 streams from 10 / 20 / 50 tokens: 20.
- Result, current settled labels → recovered evidence (sets not used to choose it; every token):
  - AG News (seed 2): accuracy 0.874 → 0.850, placed within 16 tokens 10 → 8 of 18, false switches 2.4 → 0.9
    per 1k
  - WikiSection (seed 2): 0.655 → 0.705, 5 → 5 of 11, 5.3 → 1.3
  - IMDB (seed 2): 0.809 → 0.838, 5 → 5 of 15, 2.4 → 1.5
  - PubMed abstracts 31–60: 0.776 → 0.783, 63 → 53 of 95, 4.9 → 2.2
  - single-state streams (seed 1): 0.468 → 0.574, false switches 7.2 → 2.1
- Conclusion: false switches fall by 40–75% on every set and accuracy rises on four of five (AG News loses
  2.4 points); a few switches are placed further off. Adopted as the tool's settled labels (CLI); the demo
  settles at 0.894 token accuracy. README results updated.

**2026-11-26 · Correction: recovered-evidence decoding withdrawn from the tool**
- The previous entry's second transition table (switch probability 1/20 per token, used to turn readings
  into evidence) was not estimated from anything: 20 was picked from 10 / 20 / 50 by accuracy against true
  labels, and its description as "how fast the readings themselves change" was never measured. The forward
  identity it relies on assumes the model's readings behave like an HMM filter with that table, which has not
  been shown.
- The tool's settled labels are back to Viterbi over the readings with the declared segment length (the
  constant-hazard transition of HANDOFF question 2). README results restored. The held-out numbers in the
  previous entry stand as an experiment, not as a method.

**2026-11-26 · Emissions derived from the readings, transitions estimated from them**
- Declared in `docs/TEST_SUITE.md` before scoring. Command: `uv run python -I
  experiments/estimated_transitions.py > results/estimated_transitions.md`
- Method (`settle.estimate_transition`, `evidence_from_readings`, `smoothed_estimated`): the readings are
  running estimates P(state | text so far), so they are the forward half of the HMM, not its emissions. The
  transition table is estimated from the readings alone, with no labels, by the filtered form of the
  Baum-Welch transition update repeated to a fixed point. Each token's evidence is reading_t / (reading_{t-1} A).
  The backward pass with the same table completes forward-backward; each token takes its likeliest state.
  Posterior decoding replaced Viterbi here: on one tuning stream Viterbi over the derived evidence scored 0.655
  against 0.934, because Viterbi picks one whole path and the per-token evidence is weak.
- Result, current settled labels → estimated table (start value 0.5 / 0.9 / 0.99 changes nothing):
  - AG News (seed 2): accuracy 0.874 → 0.899, placed within 16 tokens 10 → 12 of 18, false switches 2.4 →
    1.8 per 1k; estimated stay probability per token 0.990
  - IMDB (seed 2): 0.809 → 0.828, 5 → 7 of 15, 2.4 → 2.4; stay 0.992
  - PubMed abstracts 31–60: 0.776 → 0.804, 63 → 68 of 95, 4.9 → 5.4; stay 0.952 (about 21 tokens per
    segment; the true median sentence is 30)
  - WikiSection (seed 2, 10 states): 0.655 → 0.627, 5 → 7 of 11, 5.3 → 9.1; stay 0.947
  - single-state streams (seed 1): 0.468 → 0.376, false switches 7.2 → 10.7; stay 0.911
- Conclusion: with no setting tuned against labels, it beats the current decoding on news topics, review
  sentiment and abstracts. It loses where the table has many entries to estimate from few switches (10
  states) and where readings wander with no real switch (single-state streams): the estimated table follows
  the readings' own movement, so noisy readings yield a table that switches often. Not yet the tool's default.

**2026-11-26 · Autoregressive HMM over the readings (offline)**
- Declared in `docs/TEST_SUITE.md` before scoring. Command: `uv run python -I experiments/ar_hmm.py >
  results/ar_hmm.md`
- Setup: observation = the reading's centred log-ratios; emission o_t = c_k + φ·o_{t−1} + Gaussian noise
  (switching intercept, order 1); c, φ, noise and the transition table learned per stream by EM, no labels.
- Result: worse on every set. False switches rise from 2–7 to 75–250 per 1k tokens; accuracy falls 1–6
  points (AG News seed 2 0.874 → 0.861, PubMed 0.776 → 0.752, single-state streams 0.468 → 0.357). EM learns
  a carry-over φ of 0.8–0.9 and a stay probability of 0.38–0.91 per token.
- Conclusion: with φ near 0.9, the state enters each observation only through the small intercept, so the
  fitted states explain the token-to-token noise of the readings rather than the text's regimes, and they
  switch every few tokens. The switching-intercept form makes the states describe changes, not levels.

**2026-11-26 · State-conditioned next-token emissions: the intended method, first run (tuning streams)**
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/stated_next_token.py run --model h2o
  --form instruction` (and `--model qwen`; `--form bracket` for comparison), then `... report` →
  `results/stated_next_token.md`
- Method (`head_of_state.next_token.StatedNextTokenReader`): the owner's design, which the earlier runs did not
  build. The stream sits in the user turn of the model's chat format. At every position, one temporary branch
  per state asks "This part of the text is about <description>. What word comes next?" with the answer opened
  by "Next word:"; the head's probability for the token that actually comes next (with or without its leading
  space) is that token's emission for the state, P(next token | text so far, state). Branches run as one batch
  and are removed, so nothing naming a state stays in the cache. The HMM-like decoder uses these emissions at
  weight 1 with the declared length. The Jev-style readout gives P(state | text so far) instead; the
  2026-11-25 likelihood runs put one state sentence above the text rather than asking at each position.
- Setup: the first seed-0 stream of each list (2,100–2,300 tokens, 3–8 switches), every token.
- Result, H2O-Lightning, token accuracy · switches placed within 16 tokens · false switches per 1k (Jev-style
  readout on the same stream in brackets):
  - News topics: 0.916 · 4/7 · 1.4 (0.887 · 4/7 · 2.9); evidence for the true state over the others 0.75 nats
    per token
  - Disease sections: 0.785 · 2/3 · 2.2 (0.596 · 2/3 · 5.6); 0.85 nats per token
  - Reviews: 0.591 · 2/8 · 1.9 (0.827 · 3/8 · 2.4); 0.11 nats per token, and each state's question shifts the
    probability of all text by its own amount, as large as the signal
- Qwen3.5-4B with the same wording: 0.858 / 0.520 / 0.523, per-token evidence about twice as noisy. The
  bracket wording " [name: description]" on plain text (H2O-Lightning): 0.922 / 0.169 / 0.713, with the wrong
  states winning on disease sections.
- Weight 1 is not exact (statistics by a second session): a single token's evidence is 2–2.5 times too weak on
  news and disease sections, and sums over 16 or more tokens are 2–4 times too strong, because the model's
  errors carry over between tokens (lag-1 autocorrelation 0.25–0.36).
- Cost: 104–279 ms per token (H2O-Lightning; ten states with long descriptions cost the most).
- Conclusion: on one stream per list, the intended method beats the question readout on news topics and disease
  sections and fails on review sentiment, which barely changes the next word. Too few switches to establish a
  difference; the remaining tuning streams are next.

**2026-11-26 · State-conditioned next-token emissions on all three tuning streams (news topics, disease sections)**
- Command: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/stated_next_token.py run --model h2o
  --form instruction --streams rest ag_news wikisection`, then `... report` → `results/stated_next_token.md`
- Setup: as the previous entry, the other two seed-0 streams of each list; reviews left out (the owner: sentiment
  is not a fair hidden-state test). The frame is now "This part of the text is {description}. What word comes
  next?", with "about " in these descriptions, so the wording of these runs is unchanged.
- Result, token accuracy of settled labels pooled over the three streams (Jev-style readout in brackets):
  - News topics: 0.929 (0.865); per stream 0.916, 0.916, 0.955 (0.887, 0.835, 0.873); switches placed within 16
    tokens 18 of 21 (15).
  - Disease sections: 0.571 (0.683); per stream 0.785, 0.305, 0.596 (0.596, 0.816, 0.647). In the 0.305 stream
    every symptom token is labelled mechanism, a prevention section splits between cause, prevention and
    treatment, and half of a prognosis section is labelled mechanism.
- Conclusion: better than the question readout on news topics on every stream; worse on disease sections, where
  the first stream's gain did not hold. Related section types change the next word in overlapping ways.

**2026-11-26 · Decoder with an estimated reading weight, re-run; restart-at-the-switch upper bound (question readout)**
- Commands: `uv run python -I experiments/tied_target_hmm.py > results/tied_target_hmm.md`; `uv run python -I
  experiments/joined_inertia.py run --seed 2` (GPU), then `uv run python -I experiments/restart_bound.py [--seed 2]`
  → `results/restart_bound[_seed2].md`
- Both work on the Jev-style readout, before the owner restated the method (next entries).
- The tied-target decoder (readings as observations, reading weight from the stream's own spread and
  autocorrelation, η 0.07–0.41) reproduces a sub-agent's numbers exactly. Paired by segment (statistics by a
  second session): false switches fall by 1.6 per 1,000 tokens [1.0, 2.2]; token accuracy +1.9 points [−0.7, +4.2]
  over four confirmation sets, not established. It is the current decoder at a higher switch cost chosen per
  stream, and lies on the current decoder's own trade-off curve.
- Restarting the reading at the true switch (the first 128 tokens of each new segment read with nothing before
  them), an upper bound: seed 0 news 0.865 → 0.920, disease sections 0.683 → 0.695, reviews 0.889 → 0.978; seed 2
  0.874 → 0.934, 0.655 → 0.688, 0.809 → 0.850. A reader restarted by the live decision was started and stopped
  after 3 of 9 streams when the method was restated; not scored.

**2026-11-26 · Test sets from prior work: Switchboard acts, WikiSection articles, NewsDiscourse, TRIPOD**
- Chosen by a second session the owner delegated the choice to: states published as holding over a stretch and
  switching, from named classes; access requirements reported, not used to exclude. LinCE (word-level language)
  waits for the owner to obtain it: its Hugging Face copy is a loader that fetches the data through another
  account's access link, which is not used.
- Loaders: `experiments/swda.py` (Switchboard dialogue acts, GPL-2.0; acts collapsed as the corpus code does; 7
  acts with at least 2% of training utterances plus other; speaker letter only at a change of speaker),
  `experiments/tripod.py` (TRIPOD synopses; six stages between the five turning points; a turning-point sentence
  opens the stage after it, decided before any run), `experiments/newsdiscourse.py` (9 sentence roles), and
  WikiSection whole articles with the 10 merged groups. Downloads in `experiments/data/download.sh`.
- Declared lengths, measured on training data before any reading (`experiments/stated_sets.py measure`): articles
  184 tokens, acts 9, story stages 124, news roles 42. Protocol: a tuning sample for the go / no-go checks, then
  12 unread documents per set for confirmation.

**2026-11-26 · Next-token emissions on the four tuning samples; the catalogue form**
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/stated_sets.py run --set <set> --sample
  tuning [--form catalogue]`, then `... report --sample tuning` → `results/stated_sets_tuning.md`
- Instruction form (each branch "This part of the text is <description>. What word comes next?"), token accuracy
  of settled labels pooled over the tuning documents (always the most common state in brackets):
  - WikiSection articles (3): 0.587 (0.228); evidence for the true state 0.68 nats per token. Go.
  - Switchboard acts (2 conversations): 0.119 (0.639); opinion takes 83% of labels. No-go.
  - NewsDiscourse (3 articles): 0.059 (0.478); main event takes 84% of labels. No-go.
  - TRIPOD (3 synopses): 0.215 (0.231); final push takes 89% of labels. No-go.
  - Evidence per token splits by kind of state: topics and sections 0.62–0.74 nats; sentiment, dialogue acts,
    sentence roles and story stages 0.03–0.11.
- Cause of the takeovers: a description tells the model what kind of text this is as well as which state, so one
  state's description raises the probability of all text, and that differs between states. Catalogue form
  (`head_of_state.next_token`, form "catalogue"): every state's name and description listed once at the start of
  the cache, each branch naming only its state; the list names no state, so emissions still depend only on the
  current state and the text. Branches are 26–28 tokens, cost 170–213 ms per token against 279.
  - Switchboard: 0.119 → 0.587, +46.8 points [+32.2, +58.9] by act run; still below always-statement (0.639).
  - WikiSection articles: 0.587 → 0.674 [+8.7 points, −2.6 to +19.1], not established on 3 articles; symptom's
    share of labels 44% → 26% (true 18%).
  - NewsDiscourse: 0.059 → 0.241; no state takes over, still far below 0.478.
  - TRIPOD: first synopsis only so far, 0.175; final push still takes 90%.
- A normalisation by each state's expected log-probability under the plain prediction (the Fast-DetectGPT
  statistic) removed the lift but more of the signal; accuracy fell on both sets tried. Withdrawn.
- The owner: "Catalogue is a clear improvement yup".
- Conclusion: the catalogue form removes most of the takeover by one state. On states about what the text is
  doing, the per-token evidence stays small. The question readout on the same tuning documents (queued) will show
  whether that is the next-token form or what the model knows.

**2026-11-26 · News confirmation declared (not yet run)**
- `experiments/news_confirm.py`: 12 new news streams of about 1,000 tokens (13,088 tokens, 36 switches), seed 3,
  from AG News test documents in neither the seed-0 nor the seed-2 streams. Three readouts on the same streams:
  the question readout, the next-token instruction form and the catalogue form. Declared before any data: primary
  comparison catalogue against the question readout; secondary, instruction against the question readout and
  catalogue against instruction; paired over the 12 streams, exact sign-flip test, interval by resampling streams.
  The catalogue form is checked on the three seed-0 news streams first.

**2026-11-26 · TRIPOD tuning, catalogue form (all three synopses)**
- Command: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/stated_sets.py run --set tripod --sample
  tuning --form catalogue` → `results/stated_sets_tuning.md`
- Result: token accuracy 0.208 (instruction form 0.215; always the most common stage 0.231). Evidence for the true
  stage rises from −0.03 / 0.16 / 0.02 to 0.21 / 0.35 / 0.16 nats per token, but final push still takes 88% of the
  labels (true 11%).
- Conclusion: no-go for story stages in both forms; the catalogue form raises the evidence without removing the
  takeover.

**2026-11-26 · Question readout on the four tuning samples (attribution)**
- Command: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/stated_sets.py run --set <set> --sample
  tuning --form question` → `results/stated_sets_tuning.md`
- Setup: the Jev-style readout with the frozen settings of joined_documents.py on the same tuning documents, same
  names and descriptions; unit "the last utterance" for Switchboard.
- Result, token accuracy of settled labels (next-token catalogue form; always the most common state):
  WikiSection articles 0.675 (0.674; 0.228); Switchboard acts 0.276 (0.587; 0.639); NewsDiscourse roles 0.369
  (0.241; 0.478); TRIPOD stages 0.425 (0.208; 0.231).
- Conclusion: on section types the two readouts are level. Asking for the label reads story stages better than
  the next-token emissions do, while both fall below always the most common state on acts and sentence roles.
  These three label how finished text functions; the text barely depends on them (next-token evidence about a
  third of that for topics and sections), so they do not test the method's hidden states (owner, 2026-11-26).

**2026-11-26 · Switchboard, NewsDiscourse and TRIPOD dropped from the evaluation**
- Owner's decision. A hidden state here is the condition the text is written under (the topic of an article, the
  section of a document, the phase of a call), so the words differ because of it; the next-token emission
  measures exactly that. Dialogue acts, sentence roles and story stages are labels put on finished text, and the
  text barely depends on them. Test sets are being reselected on that criterion.

**2026-11-26 · Catalogue form on the news tuning streams; the command-line tool moved to next-token emissions**
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/stated_next_token.py run --model h2o --form
  catalogue --streams first|rest ag_news` → `results/stated_next_token.md`; `uv run head-of-state --demo`;
  `uv run python tests/test_next_token.py`
- News topics, three seed-0 streams, settled labels: catalogue form 0.866 (0.881 / 0.798 / 0.921), switches
  placed within 16 tokens 17 of 21, false switches 2.6 per 1,000; instruction form 0.929, 18 of 21, 1.6; question
  readout 0.865. 111 ms per token against 135. On news the catalogue form is worse; the primary comparison of the
  confirmation is the owner's decision, and the confirmation waits for it.
- The command-line tool (`head_of_state.cli`) now runs the method as designed: next-token emissions per state
  (catalogue form), forward filter for the live output, Viterbi for the settled segments. Demo: settled token
  accuracy 0.682; greeting, problem, troubleshooting and closing found, billing read as troubleshooting.
  `tests/test_next_token.py`: branch emissions equal a full recompute (difference below 1e-6) for both forms,
  and the cache holds only the instruction and the stream after every token. README and `docs/method.md` now
  describe this method.

**2026-11-26 · Screening runs stopped; a mislabelled candidate**
- The screening runs of the bracketed note and the lead-in sentence on Qwen3.5-4B-Base were stopped before
  completing and deleted: both put the state text inside the stream rather than after it.
- The lead-in candidate had been labelled as Gen-Z's; Gen-Z states its condition once before the whole input, and the
  mid-text placement, domain word and line break were this project's choices.
- An entry here briefly claimed that every branch form, the catalogue form included, conditions the wrong quantity.
  That claim had no grounds and is withdrawn: the state text after the stream, read at its end, is the design, and
  the catalogue form is its best-performing version so far. Measured, and still to be explained: the branches lose
  4–6 nats against the plain prediction, 7–8.5 nats on word pieces against about 2 on word starts.

**2026-11-26 · What the head predicts at the read position (catalogue form)**
- Command: a one-off script (not committed) on the first seed-0 news stream, H2O-Lightning-4B, catalogue form: at
  24 sampled positions (12 before a word start, 12 before a word piece), the actual next token's rank under the
  plain prediction and under the true state's branch, and each branch's top tokens.
- Result: at the end of the branch the head's top tokens are the same few at every position whatever the text: a
  space, quote marks, commas, dashes, full stops, "?", and words from the state names and descriptions (" news",
  " war", " politics", " markets", " talks"). The actual next token's median rank is 229 before a word start
  (plain prediction: 16) and 54,680 before a word piece (plain: 1). Examples: "Yudhoy" → "ono" is rank 1 under the
  plain prediction and 45,493 under the true state's branch; "Association" → " of", 1 and 30.
- Conclusion: at the read position the head does not predict the text's next token; it predicts the start of an
  answer. The differences between states that carried the news-topic result come from how strongly each token is
  associated with a state's name and description in that answer distribution, not from a prediction of the text.

**2026-11-26 · Correction: the next-token runs read an assistant's reply, not the text**
- The instruction and catalogue forms put the stream in the user turn of the chat template, and each branch closed
  that turn and opened an assistant reply ending "Next word:". The head at the read position therefore predicted the
  first token of a reply. All next-token results above in those forms (news topics, joined disease sections, the
  four test sets, the catalogue comparisons) measure that reply distribution, not a prediction of the text.
- Read-slot check on plain text, no chat markers, the stream followed by " This part of the text is <name>." (one-off
  script, first seed-0 news stream, 24 positions): median rank of the actual next token before a word start 1,051 on
  Qwen3.5-4B-Base (plain prediction 7) and 382 on H2O-Lightning (15); before a word piece 74,062 (1) and 58,831 (2).
  After the statement the head's top tokens are a new line, " The", " This", " It": the start of the next sentence.
- Conclusion: any text placed after the stream, chat or plain, makes the head predict what follows that text. The
  head's prediction of the stream's next token is the distribution at the stream's own last token.

**2026-11-26 · One cache per state, the state stated before the stream (owner's design and wording)**
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/wording_screen.py run --spec per-state-cache
  --model <Qwen3.5-4B-Base | H2O-Lightning-4B>`, then `... report` → `results/wording_screen.md`; evidence by position
  from a second session's script.
- Method (`head_of_state.next_token.PerStateCacheReader`): one key/value cache per state, opening with "The following
  text is written in stretches, and each stretch is in one of these states. The state can change from one stretch to
  the next.", the list of states with descriptions, and "The end of the following text is in state: <name>", then the
  stream as plain text, each token fed once into every cache. The head at the stream's last token of cache k is
  P(next token | text so far, state k). A cache with the sentence and list only gives the plain prediction.
  `tests/test_next_token.py`: equal to a full recompute (difference 4.8e-07).
- Screen documents (one news stream, one WikiSection article, 8 PubMed abstracts), per token:
  - The state predictions are the text's own prediction: within 0.0–0.1 nats of the plain prediction (the reply-slot
    forms were 4.6–5.6 nats below it).
  - Evidence for the true state over the mean of the others: Qwen3.5-4B-Base 0.002 / 0.002 / 0.006 nats per token
    (news / article / PubMed), positive on 50–52% of tokens; H2O-Lightning 0.020 / 0.024 / 0.002, 50–59%. The
    reply-slot readout on the same tokens: 0.75 / 0.64 / 0.27.
  - By position: largest in the first 32 tokens (H2O-Lightning news +0.21, Base +0.03 to +0.05), near zero after 128
    tokens.
- Conclusion: the caches predict the text, and the stated state barely changes that prediction: the next token is
  predicted from the text itself, and a line naming the state, hundreds of tokens back, moves it by hundredths of a
  nat. At 0.02 nats per token the decoder cannot separate states (about 0.2 is needed for 10% error at the declared
  news segment length).

**2026-11-26 · A thinking block before the next token (owner's suggestion): read-slot checks**
- Command: a one-off rank script (not committed) on the first seed-0 news stream, 24 positions, post-trained
  Qwen3.5-4B unless stated; specs `think-*` in `experiments/wording_screen.py`.
- Form: the stream is the assistant's own reply; before the next token a temporary thinking block states the state
  ("<think>\nThe text is now in state: <name> (<description>).\n</think>"), and the head is read after it.
- Median rank of the actual next token, before a word start / inside a word (plain prediction 6 / 1):
  - user turn listing the states, line break after "</think>": 64,148 / 9,359 (H2O-Lightning 9,366 / 3,468); the
    model starts a new reply ("world", "The", "Based", "**").
  - user turn asking for the text ("Write a text that moves between these states: ..."): 29,923 / 9,101.
  - the same without the line break: 1,572 / 9,908; the model tries to end the turn ("\n\n", "<|im_end|>").
  - the same with the stream's last 8 tokens repeated after the thinking block: 23 / 2 ("Yudhoy" → "ono" rank 2,
    "seemingly un" → "ass" rank 1).
- Conclusion: after a thinking block the model starts something new unless the text it is writing is visible again;
  with the last 8 tokens repeated, the next token is again the stream's continuation, with the state stated directly
  before it. Screened next for separation between states.

**2026-11-26 · Thinking block with the last tokens repeated: screened**
- Command: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/wording_screen.py run --spec think-write-repeat
  --model <post-trained Qwen3.5-4B | H2O-Lightning-4B>`, then `... report` → `results/wording_screen.md`; evidence by
  position from a second session's script; best path at weight 1 with the declared lengths (270 / 184 / 30).
- State predictions against the plain prediction: 0.4–1.0 nats below it (post-trained Qwen), 1.4–3.0 (H2O-Lightning).
- Evidence for the true state per token (news / article / PubMed): post-trained Qwen 0.023 / 0.009 / 0.013, positive
  on 54–56% of tokens; H2O-Lightning 0.122 / 0.003 / 0.065, 50–63%. Largest in the first 32 tokens (0.15–0.33); on
  H2O-Lightning news it stays at 0.10 past 512 tokens.
- Token accuracy of settled labels: post-trained Qwen 0.378 / 0.149 / 0.155; H2O-Lightning 0.254 / 0.080 / 0.353
  (per-state caches on H2O-Lightning 0.489 / 0.572 / 0.164; the reply-slot readout 0.916 / 0.709 / 0.526).
- Conclusion: with the state stated right before a prediction that continues the text, the state still moves the
  next token little, and decoding is worse than the per-state caches. In every form where the head predicts the text,
  the evidence is largest in a document's first tokens and small after: once the text so far shows what it is about,
  the stated state adds little to the prediction of the next token.

**2026-11-26 · Why the text-predicting forms decode poorly (diagnosis)**
- One-off analysis of the screen files (not committed): per true segment, each state's log-probability summed over
  the segment's tokens; which state wins; settled label shares; per-state lift (a state's centred log-probability
  on text of other states).
- Thinking block with repeat, H2O-Lightning, news: the true state wins 6 of 8 segments on summed log-probability,
  yet the settled labels give business 85% of tokens (true 11%). Business's branch raises the probability of all text
  by 0.089 nats per token (its own text: 0.12), and in four segments the true state leads business by only 0.2–5.4
  nats, less than the cost of the two switches that labelling it would need (about 13 nats at L = 270). Extreme tokens
  are not the cause: the top 1% of tokens carry 7% of the absolute evidence. Articles: true state wins 1 of 7
  segments, prognosis takes 87% of labels.
- Per-state caches, H2O-Lightning: true state wins 6 of 8 news segments and 4 of 7 article segments with almost no
  lift (range 0.01–0.02), but per-token margins of 0.02 nats sum to a few nats per segment, so the path keeps few
  switches and one state (science and technology, 55%) covers most of the stream.
- Conclusion: two causes. (1) A state whose branch raises the probability of all text takes over (as in the reply-slot
  forms); (2) where that is absent, per-segment margins are too small against the cost of a switch. The evidence is
  there at the segment level (6 of 8 news segments won with known boundaries) but too weak per token for the decoder.

**2026-11-26 · Per-state offsets estimated from the stream (no labels): not a fix**
- One-off analysis of the screen files (not committed): each state's offset is its mean centred log-probability on
  tokens the forward-backward posterior assigns to other states; emissions minus offsets; repeated to convergence;
  settled labels at weight 1 with the declared lengths.
- Token accuracy, as read → with offsets (news / article / PubMed): thinking block with repeat, H2O-Lightning 0.254 →
  0.771, 0.080 → 0.013, 0.353 → 0.285; same, post-trained Qwen 0.378 → 0.148, 0.149 → 0.108, 0.155 → 0.191; per-state
  caches, H2O-Lightning 0.489 → 0.110, 0.572 → 0.638, 0.164 → 0.443; per-state caches, Qwen3.5-4B-Base 0.646 → 0.120,
  0.364 → 0.121, 0.135 → 0.138; reply-slot readout 0.916 → 0.752, 0.709 → 0.677, 0.526 → 0.394.
- Conclusion: circular when the evidence is weak. The offset is measured on tokens the decoding assigns wrongly, so it
  absorbs real signal with the bias and penalises states that fill much of the stream. Not adopted.
- A segment-level decoder was considered for the second cause and not run: the cost of a switch (about 7 nats at the
  news length) is the prior price of a switch for segments that long, and a decoder cannot replace missing evidence.

**2026-11-27 · Per-state word distributions from the descriptions (history-free emissions): trials**
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/state_vocab.py build`, then `... report` →
  `results/state_vocab.md`; the common-token variant by a one-off script (not committed).
- Method: a per-state distribution over the vocabulary, built once from the description, used as the emission of every
  token (the form of Dragon's topic unigrams, TDT pilot report sec. 2.2, derived zero-shot): (a) Qwen3.5-4B-Base writes
  8 passages of 96 tokens from an opening naming the state, P_k = the next-token distribution averaged over all their
  positions (openings: "The following text is about <description>." and Gen-Z's topic template); (b) H2O-Lightning's
  reply-slot distribution computed once per state with no stream text.
- Token accuracy of settled labels on the screening documents (news / article / PubMed): (a) own opening 0.322 / 0.296
  / 0.406, Gen-Z opening 0.478 / 0.403 / 0.484; (b) 0.542 / 0.195 / 0.442. Per-state caches 0.489 / 0.572 / 0.164;
  reply slot at every token 0.916 / 0.709 / 0.526.
- Evidence on news 0.31–0.42 nats per token, but only 49–63% of tokens favour the true state and the per-state lift
  ranges 1.1–1.8 nats: a state's distribution can raise the commonest tokens, which make up most of a text.
- Giving the 174 or 500 commonest tokens (by the states' mixture) no evidence, as Dragon dropped 174 stop words:
  (b) news 0.542 → 0.555 / 0.799, article 0.195 → 0.340 / 0.452, PubMed 0.442 → 0.353 / 0.325; (a, Gen-Z) news 0.478 →
  0.512 / 0.584, article 0.403 → 0.283 / 0.261. Mixed; the counts were chosen here and read on these documents.
- Conclusion: history-free per-state distributions carry evidence but decode at 0.2–0.6 on these documents, below the
  reply slot read at every token, and well below it on news: most of that readout's news result came from the stream
  text in its context, not from a fixed word list. One news stream and one article; differences of this size are not
  established.

**2026-11-27 · Per-state distributions re-estimated from the decoding (MAP adaptation): trial**
- One-off script (not committed) on the screening documents: starting from each per-state distribution of the previous
  entry, forward-backward posteriors give each state's expected token counts; each state's distribution becomes its
  description-based prior (weighted as one declared segment, L tokens) plus those counts, each token scored with its own
  count left out; 15 iterations; settled labels at weight 1.
- Token accuracy, start → adapted (news / article / PubMed): Gen-Z passages 0.478 → 0.490, 0.403 → 0.376, 0.484 →
  0.467; own passages 0.322 → 0.436, 0.296 → 0.316, 0.406 → 0.351; reply slot once 0.542 → 0.540, 0.195 → 0.254, 0.442
  → 0.279.
- Conclusion: re-estimation reinforces the first decoding; from starting labels at 0.2–0.5 accuracy the counts are
  mostly wrong too, so it does not lift a weak emission. It could only refine one that already decodes well.

**2026-11-27 · Per-state words learned from the reply slot's decoding: trial**
- One-off script (not committed): forward-backward posteriors from the reply slot read at every token (ref-instruction,
  H2O-Lightning) give each state's expected token counts on its own stream; per-state unigram distributions are those
  counts with a description-based prior (the Gen-Z passages or the reply slot once per state) worth one declared
  segment, each token's own count left out.
- Token accuracy (news / article / PubMed): the reply slot 0.916 / 0.709 / 0.526; the learned unigrams alone 0.721–0.831
  / 0.550–0.570 / 0.450–0.464; the reply slot plus the learned unigrams 0.828–0.874 / 0.555–0.595 / 0.530–0.547.
- Conclusion: from good starting labels the learned word distributions are far better than ones built from the
  descriptions (0.48–0.54 on news), but below the reply slot itself; adding them to it counts the same evidence twice
  and does not help.

**2026-11-27 · Tie-break documents: the reply slot against the history-free word distributions**
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/wording_screen.py run --spec ref-instruction
  --tiebreak`; the word distributions of `experiments/state_vocab.py` scored on the same documents (one-off script).
  Tie-break documents: seed-0 news streams 1 and 2, one WikiSection validation article outside the tuning sample,
  8 other PubMed dev abstracts.
- Token accuracy of settled labels, tie-break (screening documents in brackets), news / article / PubMed: reply slot at
  every token 0.935 / 0.609 / 0.492 (0.916 / 0.709 / 0.526); passages from Qwen3.5-4B-Base, Gen-Z opening 0.621 / 0.399
  / 0.413 (0.478 / 0.403 / 0.484); reply slot once per state 0.478 / 0.157 / 0.350 (0.542 / 0.195 / 0.442).
- Conclusion: on twice the data the reply slot read at every token stays ahead of both history-free word
  distributions on every set; its strength comes from reading the stream, not from a fixed per-state word list.

**2026-11-27 · Next-token emissions from the question readout by Bayes' rule (FUDGE identity), offline**
- Command: `uv run python -I experiments/readout_ratio.py` → `results/readout_ratio.md`
- Method: P(x_t | x_<t, k) = P(k | x_<=t) P(x_t | x_<t) / P(k | x_<t) (Yang & Klein 2021, sec. 3); between states the
  emission of token t is the ratio of consecutive readings, r_t(k) / r_{t-1}(k), no constant set. Saved every-token
  question readings; Viterbi with the declared length, weight 1.
- Result, token accuracy · switches placed within 16 tokens (readings used directly, the earlier settled labels, in
  brackets): news seed 0 0.242 · 0 of 21 (0.865 · 15); disease sections seed 0 0.140 · 0 of 8 (0.683 · 4); news seed 2
  0.404 · 0 of 18 (0.874 · 10); disease sections seed 2 0.362 · 0 of 11 (0.655 · 5); PubMed 0.199 · 1 of 95 (0.776 ·
  63); single-state streams 0.463 (0.468), no false switches.
- Why it collapses: the log-ratios telescope. Summed over a segment they equal log r_end(k) - log r_start(k), the change
  in the model's belief about the state across the segment, a few nats at most (an even split to 0.99 is about 4-5),
  while a switch costs about log(L (K - 1)), 6.7 nats at the news length. The decoder never finds enough evidence to
  switch.
- Conclusion: by the same identity, any emission that is a true P(next token | text so far, state) sums over a segment
  to the model's own change of belief about the state, so its per-token evidence is small by construction; this is
  the pattern of every text-predicting form run on 2026-11-26. The reply slot and the question readout decode well
  because they are not such conditionals: each restates the state evidence at every token, and the decoder counts it
  again at each one.
- Check on the screen files (one-off script): per true segment, the true state's summed log-probability minus the best
  other state's, against the switch cost log(L (K - 1)) (6.7 / 7.4 / 4.8 nats for news / article / PubMed). Median
  lead and share of segments above the cost: per-state caches, H2O-Lightning +1.7 (12% of 8) / +0.4 (14% of 7) / -3.9
  (0% of 33); per-state caches, Qwen3.5-4B-Base -0.2 / -0.6 / -0.2 (0% on all); thinking block with repeat,
  H2O-Lightning +1.6 (25%) / -19.5 (0%) / -1.2 (27%); the reply slot +111.5 (75%) / +45.2 (86%) / -8.9 (30%). The
  text-predicting emissions lead by a nat or two per segment, below the cost of a switch; the reply slot by a hundred.

**2026-11-27 · Correction: the identity is an equality, not a ceiling**
- The two entries above concluded that true next-token emissions carry little evidence per segment "by construction".
  That does not follow (a second session's check): summed over a segment, the log-ratio equals the change in the
  belief the predictions imply, and that change is unbounded; where predictions differ by state, evidence grows with
  the number of tokens, and per-state language-model HMMs segment text well.
- The ratio-of-readings test decoded into one state because the question readout is capped: the largest reading for
  any state is 0.96, the widest log-odds between two states at a token 4.6-5.2 nats, so the telescoped segment total
  (median 2.8-3.3 nats on news, at most 7.3) rarely exceeds the 6.7-nat switch cost (2-3% of segment pairs).
- The per-state-cache result stands as a measurement: this model's text prediction is almost independent of a state
  stated at the top. The repeated-counting reading of the readouts that decode well stands for the question readout
  (consecutive readings correlated 0.93-0.95) and in smaller measure for the reply slot (per-token evidence
  autocorrelation 0.26-0.34).

**2026-11-27 · Restart upper bound: each state's context restarts at the true segment start**
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/restart_upper_bound.py run --model
  <Qwen3.5-4B-Base | H2O-Lightning-4B>`, then `... report` → `results/restart_upper_bound.md`; segment leads and settled
  labels by a one-off script.
- Method: for token t in a true segment starting at r, the emission for state k is P(x_t | opening_k, x_r..x_{t-1}),
  with the per-state-cache opening (the owner's wording), so each emission conditions on the state and only the text
  since the segment began (the restart that Eisenstein & Barzilay 2008 and Wagner et al. 2022 score with). The true
  boundaries are given to the emissions, so this bounds what restarted contexts can give.
- Evidence for the true state per token (news / article / PubMed): Base +0.007 / +0.011 / +0.012; H2O-Lightning +0.030 /
  +0.024 / -0.007. Largest in the first 8-32 tokens after a restart (Base article +0.21, H2O news +0.085), about zero
  after 32.
- Median segment lead of the true state and share of segments above the switch cost: Base -0.3 (0% of 8) / +0.4 (0% of
  7) / +0.5 (0% of 33); H2O-Lightning +1.9 (25%) / -5.7 (14%) / -1.8 (6%). Settled accuracy: Base 0.646 / 0.066 /
  0.306; H2O-Lightning 0.724 / 0.370 / 0.188.
- Conclusion: even restarted at the true boundary, the stated state moves this model's text prediction little beyond a
  segment's first sentences; per segment it totals a few nats (expected from the stream-start measurement: about 11 on
  H2O-Lightning news; measured median 1.9). The weak conditioning of the per-state caches is not mainly the earlier
  text holding the state back.

**2026-11-27 · Where the reply slot fails on PubMed**
- One-off script (not committed): confusion of settled labels, reply slot at every token (ref-instruction,
  H2O-Lightning), the 16 screen and tie-break PubMed abstracts.
- Share of each true section's tokens labelled methods: background 0.95, objective 1.00, methods 1.00, results 0.62,
  conclusions 0.20 (conclusions 0.63 labelled results).
- Conclusion: its PubMed accuracy (0.49-0.53) is mostly the methods state taking over, the per-state lift seen on the
  other sets; it does not read the abstract sections.

**2026-11-27 · Per-state caches with model-written examples of each state (trial)**
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/state_examples.py write` (two passages per
  state written on request by the post-trained Qwen3.5-4B; the base model's continuations of Gen-Z's template were
  fragments about the text, not text in the state, and were not used), then `... wording_screen.py run --spec
  per-state-examples --model <H2O-Lightning-4B | Qwen3.5-4B-Base>` → `results/wording_screen.md`.
- Form: the per-state-cache opening with "Text in state <name>:" and the two passages before "The end of the following
  text is in state: <name>".
- Evidence for the true state per token (news / article / PubMed): H2O-Lightning -0.016 / +0.019 / +0.016; Base 0.00 /
  0.00 / 0.00. Settled accuracy: H2O-Lightning 0.280 / 0.066 / 0.223, Base 0.120 / 0.121 / 0.124 (label-only caches
  0.489 / 0.572 / 0.164 and 0.646 / 0.364 / 0.135).
- Conclusion: a richer opening does not make the model's text prediction depend more on the state; it is worse than the
  label alone.

**2026-11-27 · Combining the readouts on the same tokens (screening and tie-break documents)**
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/jev_screen.py run [--tiebreak]`; `...
  wording_screen.py run --spec per-state-cache|think-write-repeat --tiebreak`; `uv run python -I
  experiments/combine_readouts.py` → `results/combine_readouts.md`. 21 documents: 3 news streams, 2 WikiSection
  articles, 16 PubMed abstracts; every readout on H2O-Lightning-4B, Viterbi with the declared length.
- "Fractional": each reading of the question readout or the reply slot counts as 1/tau of a fresh observation, the
  weight from the stream's own autocorrelation (tied_target_hmm.fit, no labels). Combinations add a next-token form's
  emissions to the fractional readout in log space.
- Token accuracy · switches placed within 16 tokens · false switches per 1,000 tokens (news / articles / PubMed):
  - question readout 0.865 · 15/21 · 3.1 | 0.829 · 9/12 · 3.6 | 0.802 · 37/53 · 4.7
  - question readout, fractional 0.902 · 15/21 · 0.8 | 0.855 · 10/12 · 1.9 | 0.814 · 35/53 · 2.5
  - reply slot 0.929 · 18/21 · 1.6 | 0.656 · 8/12 · 2.2 | 0.507 · 5/53 · 2.1
  - next-token alone: per-state caches 0.343 / 0.270 / 0.164; thinking block 0.389 / 0.061 / 0.376
  - question fractional + per-state caches 0.917 · 14/21 · 1.5 | 0.826 · 10/12 · 1.9 | 0.830 · 40/53 · 1.7
  - question fractional + thinking block 0.880 / 0.776 / 0.789; reply fractional + caches 0.907 / 0.589 / 0.538
- Conclusion: the question readout counted fractionally is better than counted in full on every set, with a third to
  half the false switches; adding the per-state caches' next-token evidence to it gives the best news and PubMed rows
  (0.917, 0.830) and places more PubMed switches (40 against 35). The reply slot is best on news alone and weak
  elsewhere. Differences of a few points on these documents are not yet tested for noise.

**2026-11-27 · Combined-readout confirmation, news (12 unread seed-3 streams)**
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/confirm_combined.py run --set news`, then `...
  report` → `results/confirm_combined.md`; the registered tests by a second session's fixed script (sha256 0f87f457...,
  docs/TEST_SUITE.md).
- Decodes (token accuracy · switches placed within 16 tokens · false switches per 1,000): (1) question readout 0.858 ·
  25/36 · 3.6; (2) counted fractionally 0.866 · 13/36 · 0.6; (3) fractional plus per-state caches 0.873 · 12/36 · 1.0.
- Registered: (a) false switches, 2 against 1: 3.6 → 0.6 per 1,000, by document [-4.2, -1.9], sign-flip p 0.001, 11
  streams fewer and none more; established. (b) accuracy, 3 against 2: +0.007 [-0.021, +0.042], p 0.66; not
  established. Pre-stated reading for (a), "no accuracy cost": not supported, +0.008 [-0.067, +0.060].
- Secondary: true switches placed within 16 tokens, 2 against 1: 25 → 13 of 36, none gained, 12 lost (McNemar p <
  0.001). The fractional count removed false switches by removing switches, true ones included; two streams with 4 and
  2 true switches get none, and 6 of the 12 lost switches have no fractional switch within 64 tokens. The weight fitted
  per stream ranges 0.010-0.148 (median 0.058); the stream at 0.010 falls from 0.908 to 0.538. These streams are
  1,000-1,400 tokens with 1-6 switches, shorter than the tuning streams; the per-stream weight estimate likely needs
  longer streams (not tested).
- Conclusion: on unread news, counting the question readout fractionally cuts false switches but loses half the true
  switches; adding the per-state caches' evidence does not raise accuracy. The false-switch endpoint alone would have
  read as a gain. PubMed half running.

**2026-11-27 · Combined-readout confirmation, complete (news and PubMed, unread)**
- PubMed, test abstracts 61-100 (40 abstracts, 17,757 tokens), token accuracy · switches placed within 16 · false
  switches per 1,000: (1) question readout 0.783 · 98/132 · 4.9; (2) fractional 0.772 · 85/132 · 2.6; (3) fractional
  plus per-state caches 0.766 · 91/132 · 2.5. News as in the previous entry.
- Registered tests (second session's fixed script, Holm at 5% over four): false switches, 2 against 1, established on
  both sets (PubMed 4.9 → 2.6, [-3.2, -1.5], p < 0.0001, 21 abstracts fewer and none more; news p 0.001). Accuracy, 3
  against 2, not established on either (PubMed -0.006 [-0.026, +0.010], p 0.56; news +0.007, p 0.66). "No accuracy
  cost" for 2 against 1 not supported on either (lower ends -0.067 news, -0.041 PubMed).
- Secondary: true switches placed, 2 against 1: news 25 → 13, PubMed 98 → 85, none gained on either. Adding the caches:
  PubMed 85 → 91 placed (not established); with the cache columns rotated between states accuracy falls (news 0.741-0.822
  against 0.873), so the evidence is state-directed but does not raise accuracy.
- Exploratory: the loss sits where the weight fitted per document is small (PubMed median 0.187, minimum 0.000); below
  the median weight the fractional count loses 2.9 points and placed switches fall 46 → 36.
- Conclusion: on unread documents neither change beats the plain question readout on accuracy or on switches placed.
  Counting its readings fractionally lowers false switches by switching less; the per-state cache evidence does not
  improve it. The tuning-document gains did not hold.

**2026-11-27 · New directions from a review session, first trials on saved readings (no GPU)**
- A Fable sub-agent reviewed the evidence and proposed directions (switches only at sentence starts; a long reading to
  decide the state and a short one to place the boundary; decoding over non-overlapping blocks; centred windows; a
  segmental decoder; a mirror reader for lookahead; restarts triggered by settled switches). One-off scripts, not
  committed; token accuracy · switches placed within 16 tokens · false switches per 1,000.
- Switches allowed only at sentence starts (a token after ". ! ?" or a line break), question readout, Viterbi with the
  declared length; Dragon's topic HMM likewise used one sentence per frame (TDT pilot report sec. 2.2): news seed 0
  0.865 · 15/21 · 3.1 → 0.879 · 15/21 · 2.6; seed 2 0.874 · 10/18 · 2.4 → 0.882 · 10/18 · 1.6; disease sections seed 0
  0.683 → 0.693, seed 2 0.655 → 0.639; on the confirmation documents (exploratory, already read) news 0.858 · 25/36 · 3.6
  → 0.862 · 22/36 · 2.8, PubMed 0.783 · 98/132 · 4.9 → 0.805 · 98/132 · 3.2. Fewer false switches, true switches mostly
  kept.
- Long reading decides, short reading places: the few-sentences readout's settled switches moved back to where the
  current-sentence readout first favoured the new state (within 128 tokens), seed-0 streams: news 0.865 · 15/21 → 0.895
  · 16/21; disease sections 0.683 → 0.690; reviews 0.889 → 0.892.
- The abandoned restart run (restart when the live decision changes, 3 news streams) scored: 0.854 · 14/21 against 0.865
  · 15/21, 27 restarts for 21 true switches; restarts on false alarms cost more than they gain.
- Windowed question readings centred on their window, and non-overlapping blocks decoded at block scale (PubMed dev,
  WikiSection lag streams): worse than the readings as they are on all six runs.
- Conclusion: two structural changes help on these documents without losing switches: allowing switches only at
  sentence starts, and placing switches with the current-sentence readout. Both need the current-sentence readings on
  more documents before any claim.

**2026-11-27 · Sentence-placed and sentence-start switches on the seed-2 streams; confirmation declared**
- Command: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/joined_documents.py run ag_news wikisection --seed
  2 --target sentence`; decodes by a one-off script (the same functions as `experiments/confirm_sentence.py`).
- Token accuracy · placed within 16 · false per 1,000, as read / sentence starts / sentence-placed / both: news seed 2
  0.874 · 10/18 · 2.4 / 0.882 · 10/18 · 1.6 / 0.886 · 12/18 · 2.1 / 0.883 · 9/18 · 1.8; disease sections seed 2 0.655 ·
  5/11 · 5.3 / 0.639 · 4/11 · 4.7 / 0.669 · 6/11 · 5.0 / 0.639 · 4/11 · 4.7. Seed 0, both: news 0.910 · 15/21 · 1.9,
  disease sections 0.696.
- Sentence-placed is better than as read on all four tuning sets, with more switches placed each time; sentence starts
  helps news and hurts disease sections on seed 2. Confirmation declared on unread documents (12 seed-4 news streams,
  PubMed test 101-140; docs/TEST_SUITE.md), running.

**2026-11-27 · Sentence confirmation, news (12 unread seed-4 streams)**
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/confirm_sentence.py run --set news`, then `...
  report` → `results/confirm_sentence.md`; registered tests by a second session's fixed script (sha256 ee930368...,
  docs/TEST_SUITE.md).
- Decodes, token accuracy · placed within 16 · false per 1,000 · predicted switches: (1) question readout 0.854 · 27/43
  · 2.6 · 65; (2) sentence-placed 0.875 · 29/43 · 2.3 · 63; (3) sentence starts 0.861 · 24/43 · 1.9 · 52; (4) both 0.870
  · 25/43 · 1.8 · 52.
- Registered: (a) sentence-placed against the question readout, +0.021, by document [+0.009, +0.033], sign-flip p
  0.006, 9 streams better and 1 worse; established under the four-test Holm family. Both guards hold (placed 27 → 29,
  none lost; false switches 2.6 → 2.3): an improvement on news, the first on unread documents with the comparison fixed
  beforehand. (b) sentence starts, +0.007, p 0.21, not established; it places 3 fewer true switches (a trade, as with
  the fractional count).
- PubMed half running; neither variant was tuned on PubMed.

**2026-11-27 · Sentence confirmation, complete (news and PubMed, unread)**
- PubMed, test abstracts 101-140 (40 abstracts, 16,842 tokens, 128 true switches), token accuracy · placed within 16 ·
  false per 1,000 · predicted switches: (1) question readout 0.785 · 94/128 · 4.8 · 175; (2) sentence-placed 0.799 ·
  92/128 · 4.7 · 171; (3) sentence starts 0.801 · 90/128 · 3.1 · 143; (4) both 0.802 · 90/128 · 3.1 · 143.
- Registered, Holm at 5% over four, with the pre-stated guards: sentence-placed is established on news (+0.021 [+0.009,
  +0.033], p 0.006; both guards hold: an improvement) and on PubMed (+0.014 [+0.002, +0.024], p 0.010, 35 abstracts
  better and 2 worse; false switches 4.8 → 4.7, switches placed 94 → 92, gained 2 and lost 4, McNemar p 0.69: by the
  rule a trade, on a net change of two switches in 128). Sentence starts is not established on either set (PubMed
  +0.015, p 0.032 against a threshold of 0.025; news p 0.21) and places fewer true switches on both.
- Exploratory: on PubMed 100 of 173 switches moved, median 2 tokens; the 4 switches lost were moved 18-66 tokens too
  early. On news 35 of 65 moved, none lost.
- Conclusion: placing the question readout's switches where the current-sentence readout first turns is the first
  change confirmed on unread documents: +2.1 points of token accuracy on news and +1.4 on PubMed, false switches not
  raised, switches placed essentially unchanged (+2 of 43, -2 of 128). It costs one more readout per token (the
  current-sentence question).

**2026-11-28 · Two-way reading: checked, then dropped**
- `uv run python -I experiments/two_way.py probe` (transformers, an all-zero mask on the 8 full-attention layers of 32,
  the Gated DeltaNet layers causal) reproduced the card's recorded two-way probe answers to within 0.009 (tolerance
  0.05; one-way differs by 0.100). The probe helpers are copied into the repo; no code from the model checkout runs.
- Two-way readings differ from one-way by up to 1.1 nats per reading. A run on the tuning documents was started and
  stopped before any document finished.
- Dropped (owner's decision): in two-way mode every stream token attends to the question, so nothing above the first
  full-attention layer (layer 3) can be cached between readings, and a reading at every token becomes a full pass over
  the record each time.

**2026-11-28 · Fresh question readers at recent sentence starts, in the stream (tuning)**
- Commands: `H2O_LIGHTNING_PATH=<checkout> uv run python -I experiments/restart_segmental.py run --list ag_news --seed
  0`, then `... report` → `results/restart_segmental.md`. A version that re-read candidate spans offline was replaced:
  the tool reads the stream once, in order, with a label for every token.
- Method: beside the main question reader, up to 3 fresh readers, each started at one of the last 3 sentence starts
  with nothing before it, each fed every token once with its own cache and read at every token. Decoder states (segment
  start s, state k); emission = the reading of the reader started at s while it lives, the main reader's after; a switch
  only at a sentence start, into the reader starting there; Viterbi for settled labels, the max-product forward pass
  for the live output. Checked on a constructed case: a switch the main reader saw 15 tokens late is settled at the true
  sentence start.
- Seed-0 news streams, token accuracy · placed within 16 · false per 1,000 · time to notice: main reader alone 0.865 ·
  15/21 · 3.1 · 33; with fresh readers 0.899 · 16/21 · 2.4 · 29. 390 ms per token (four readers), against about 100.
- Conclusion: removing the earlier text's hold on the readings near a segment's start, in the stream, gains on all four
  measures on the tuning streams, about as much as sentence-placed switches (0.895 there). More tuning streams next.
- Stacked with sentence-placed switches (one-off script, the functions of `confirm_sentence.py` on the decoded
  labels), seed-0 news: main 0.865 · 15/21 · 3.1; main + sentence-placed 0.895 · 16/21 · 2.9; fresh readers 0.899 ·
  16/21 · 2.4; fresh readers + sentence-placed 0.919 · 16/21 · 2.1.
- Seed-2 news streams (`... run --list ag_news --seed 2`): main 0.874 · 10/18 · 2.4; main + sentence-placed 0.886 ·
  12/18 · 2.1; fresh readers 0.928 · 13/18 · 2.8; fresh readers + sentence-placed 0.936 · 13/18 · 1.9. The two together
  are best on both seeds (+5.4 and +6.2 points over the main reader); both seeds are tuning streams.
- Which layers hold the readout back after a switch (`experiments/holdback_layers.py`, seed-0 news, all 21 true
  switches, results/holdback_layers.md). Mean probability of the new state k tokens into the new segment: in stream
  0.46 / 0.56 / 0.61 / 0.66 at k = 8 / 16 / 32 / 64; the new segment read alone 0.76 / 0.82 / 0.82 / 0.80; the 8
  attention layers blind to the text before the switch 0.61 / 0.67 / 0.79 / 0.74; the 24 DeltaNet layers blind to it
  (inputs zeroed; approximate) 0.70 / 0.75 / 0.79 / 0.77. Both kinds of layer carry the hold-back and the DeltaNet
  layers carry more of it: at k = 8, cutting the attention layers recovers half of the gap to reading alone, cutting
  the DeltaNet layers four-fifths. Consequence: a StreamingLLM-style cache (sinks plus a rolling window on the attention
  layers only) is bounded by the attention-windowed row even with the cut placed exactly at the switch, which these
  cuts are; it cannot reach the fresh readers, which read each new sentence with nothing before it in any layer, and it
  saves no compute over them, since the DeltaNet layers would still have to be run per reader. Not built.
- A moving window by rebuilding (`experiments/staggered_window.py`, seed-0 news, results/staggered_window.md): the
  question readout's cache rebuilt from the last W tokens whenever it holds 2W, so nothing older than 2W is read.
  Full history 0.865 · 15/21 · 3.1; W = 270 (the declared length) 0.856 · 14/21 · 4.0; W = 540 0.837 · 16/21 · 3.9.
  Worse at both sizes, with more false switches. The false switches are not concentrated after rebuilds (W = 270: 10
  within W/2 after one, 15 elsewhere, about the share of tokens there)); the cause of the loss is not
  established. 102 ms per token, the same as the question readout over the full history (101-102 ms on the confirmation runs). Not pursued.
- Fresh readers on wikisection, seed-0 tuning streams (3 streams, 6,411 tokens, about 600 ms per token):
  main 0.683 · 4/8 · 4.8; main + sentence-placed 0.690 · 5/8 · 4.5; fresh readers 0.718 · 4/8 · 3.7; fresh readers +
  sentence-placed 0.725 · 6/8 · 3.4. The combination is best on all three tuning runs (news seeds 0 and 2, wikisection
  seed 0): +5.4, +6.2 and +4.2 points over the main reader, with fewer false switches on each.
- Fresh-reader confirmation, news half (`experiments/confirm_fresh.py`, 12 unread seed-5 streams, 13,896 tokens, 38
  switches; analysis fixed beforehand, k5, results/confirm_fresh.md). (1) main reader 0.848 · 25/38 · 2.7; (2) fresh
  readers 0.884 · 27/38 · 3.7; (3) fresh + sentence-placed 0.904 · 29/38 · 2.4; (4) main + sentence-placed 0.865 ·
  29/38 · 2.4. (a) 3 against 1: +0.055, by-document interval [+0.028, +0.085], sign-flip p 0.0024, below 0.05/4 so
  established under the four-test Holm family whatever PubMed gives; both guards hold, also at zero tolerance:
  improvement, the size of the tuning gains (+0.054, +0.062). (b) 2 against 1: +0.035 [+0.000, +0.069], p 0.089, not
  established; false switches 37 -> 51, guard G2 fails: the fresh readers alone over-switch, and the placing step brings
  predicted switches back from 78 to 63. Reading 3 against 4 (do the fresh readers add to the confirmed placing): +0.039
  [+0.006, +0.072], p 0.058; the interval lies above zero, so supported by the rule fixed beforehand, narrowly. The gain
  over (4) is in tokens labelled right (gold segments with the right majority label 44 -> 47 of 50), not in boundaries
  (placed 29 and 29). Secondary, 4 against 1: +0.017, p 0.0073, a second unread set on which sentence-placing helps.
- Fresh-reader confirmation, complete (k5, both sets; PubMed test abstracts 141-180, 17,274 tokens, 134 switches).
  PubMed: (1) main reader 0.804 · 99/134 · 4.2; (2) fresh readers 0.820 · 92/134 · 3.0; (3) fresh + sentence-placed
  0.825 · 95/134 · 2.5; (4) main + sentence-placed 0.830 · 103/134 · 3.5. Holm over the four primary tests: news (a)
  established (p 0.0024), an improvement; PubMed (a) +0.021, p 0.042 against a threshold of 0.0167, not established;
  (b) not established on either set (p 0.089, 0.114). Do the fresh readers add to sentence-placing: news +0.039
  [+0.006, +0.072], supported narrowly; PubMed -0.005 [-0.026, +0.013], not supported, with 8 fewer switches placed.
  Secondary, 4 against 1 on PubMed: +0.026 [+0.019, +0.034], 37 of 40 abstracts better, p < 0.0001: sentence-placing
  on the main reader has raised accuracy on all four unread samples it has met (news +0.021, +0.017; PubMed +0.014,
  +0.026). Segments with the right majority label rise with fresh readers on news (44 -> 47 of 50) and fall on PubMed
  (141 -> 133 of 174): the text before a news switch is another article and holds the main reader back, while the text
  before a sentence in an abstract is the same study, which a reader started at that sentence has lost. Which decode is
  better depends on whether the earlier text belongs to the same document; the tool is not told that, and choosing per
  stream would be new tuning needing its own unread documents. The decode that helped on both sets is main reader +
  sentence-placed.
- The state stated where its stretch begins (`experiments/boundary_statement.py`, H2O-Lightning, seed-0 news and
  disease-section streams, every true segment, statements at the true boundaries; results/boundary_statement.md).
  Each branch: the approved opening, the stream, "The next stretch is in state: <name>" before the segment, the
  segment's own tokens scored as next-token predictions. Margin of the true state over the mean of the others, nats
  per token, whole segment / first 32 tokens: statement before the whole stream (the per-state caches) +0.008 / +0.023
  on news, +0.007 / +0.003 on disease sections; at the segment's start with every earlier segment also preceded by its
  true state +0.052 / +0.129 and +0.023 / +0.093; at the segment's start with no earlier statements +0.030 / +0.056 and
  +0.013 / +0.085. Segments won by the true state's summed log-likelihood, whole / first 32: 0.46 / 0.38, 0.71 / 0.83,
  0.46 / 0.62 on news; 0.18 / 0.09, 0.36 / 0.73, 0.36 / 0.45 on disease sections. A statement next to the text moves
  its prediction several times more than one at the start of the stream, most in the first 32 tokens after it, and
  more again when earlier segments carry statements of their own (with the true states here: an upper bound for
  feeding the decoder's states back). Next: branches restarted at every sentence start, in the stream
  (`experiments/branch_reader.py`).
- Fresh readers mixed with the main reader (`experiments/fresh_mix.py`, results/fresh_mix.md; tuning data only: news
  seeds 0 and 2, disease sections seed 0, and the confirmation's documents, read when it was scored). A new segment's
  emission log(w p_fresh + (1 - w) p_main), then sentence-placed. w = 0.5 against w = 1 (the confirmed fresh
  readers): news seed 0 0.933 / 0.919, seed 2 0.920 / 0.936, disease sections 0.725 / 0.725, confirmation news 0.895 /
  0.904, confirmation PubMed 0.851 / 0.825; against w = 0 (the main reader with switches at sentence starts, then
  placed) it is higher on all five (0.930, 0.899, 0.701, 0.877, 0.843). The one setting not worse than w = 0 anywhere
  and not far below the best anywhere; chosen on these data, so it needs its own unread documents.
- Branches re-opened at every sentence start, in the stream (`experiments/branch_reader.py`, seed-0 news, 163 ms per
  token). Check against one full pass: the streamed branch emissions differ by up to 0.197 nats per token (29 tokens
  x 4 states after one sentence start); the plain reader is now checked the same way to see whether that is bfloat16
  incremental-against-chunked arithmetic or the branch copying. Decoded alone (Viterbi, switches at sentence starts,
  weight 1): 0.627 · 5/21 · 0.8 against the question readout's 0.865 · 15/21 · 3.1, with evidence for the true
  state of +0.046 nats per token. The true state's branch has the highest mean likelihood for every true state
  (centred, per token: world +0.030, sports +0.025, business +0.038, science and technology +0.047, every other
  entry lower), so the signal points the right way but is too weak against its noise to place switches. Added to
  the question readout's log-probabilities at beta = 0.25 / 0.5 / 1 / 2 (switches at sentence starts, then
  sentence-placed): 0.925 / 0.926 / 0.926 / 0.928 against 0.930 without it. Adds nothing on news.
- A supervised baseline, by the second session (exploratory, CPU, on the read documents of the fresh-reader
  confirmation; its scratch script u2_unigram_hmm.py): per-state token counts from labelled text the streams do not
  use (AG News test articles, the PubMed 20k training split, WikiSection training sections), Viterbi with the declared
  length, weight 1; three smoothings, one fixed beforehand. News seed 5: 0.926-0.928 (0.919-0.942 with switches only at
  sentence starts) against the question readout's 0.848, with switches moved earlier 0.865, and fresh readers with
  that step 0.904; ahead of 0.865 on 9-11 of 12 streams. PubMed 141-180: 0.730-0.769 (0.800-0.816 at sentence starts)
  against 0.804 and 0.830, not separated. Disease sections (seed-0 tuning): 0.18-0.45 against 0.68-0.69, a threefold
  spread over smoothings. This is the classical supervised form (topic unigrams with an HMM), using labels Head of
  State does not: on news topics, word counts from about 373,000 labelled tokens beat the zero-shot readout. It also
  recognises PubMed conclusions from their own words (0.87-0.90), so the fresh reader's 0.48 there is a limit of the
  zero-shot reader, not of the text.
- The state stated where its stretch begins, on Qwen3.5-4B-Base (results/boundary_statement_base.md): the same pattern
  as H2O-Lightning and no stronger. News, whole segment / first 32 tokens: start +0.004 / +0.011; boundary with earlier
  segments labelled +0.027 / +0.119 (segments won 0.75 / 0.88); boundary, earlier plain +0.012 / +0.064 (0.62 / 0.67).
  Disease sections: +0.003 / +0.032, +0.010 / +0.083, +0.004 / +0.034.
- Branch reader on the disease sections (seed 0, 363 ms per token with 10 states): 0.554 · 2/8 · 1.2 against the
  question readout's 0.683 · 4/8 · 4.8, evidence +0.041 nats per token; as on news, too weak alone to place switches.
- The new default of the command-line tool (the question readout, each settled switch moved earlier by the
  current-sentence reading; `src/head_of_state/refine.py`) on the demo call: all five phases found, settled token
  accuracy 0.910 (live 0.841), against 0.682 for the reply-slot readout it ran before.
- Branch-reader precision: the plain reader alone, streamed against one full pass, differs by up to 0.283 nats per
  token (mean 0.039 over 120 tokens); the branches by 0.197 (mean 0.036). The difference is bfloat16 arithmetic on
  the two paths (one token at a time against a whole sequence), not the branch copying.
- Feeding the decoder's states back (`boundary_statement.py only-new`, results/boundary_statement_feedback.md, seed-0
  tuning): earlier stretches labelled with random states give +0.031 / +0.078 on news (whole segment / first 32
  tokens), about the unlabelled +0.030 / +0.056; labelled with the states decode 4 settled on, +0.050 / +0.143, level
  with the true states' +0.052 / +0.129. Disease sections: random +0.018 / +0.079, decoded +0.015 / +0.099, true +0.023
  / +0.093, unlabelled +0.013 / +0.085. Wrong labels lose the gain without going below unlabelled, so
  the gain comes from the labels being right, and wrong ones do not compound. Decode 4's labels come from the finished
  stream (hindsight), so +0.050 / +0.143 is an upper bound for a decoder feeding its own states back as it reads; the
  streaming figure needs each earlier stretch labelled as it was known at that token, which the branch reader with
  feedback measures. 24 news and 11 disease-section segments, no intervals; the segment shares are not
  distinguishable. At +0.143 nats per token for 32 tokens and about +0.037 after (from the whole-segment figure), the
  delay bound for detecting a news switch is about 90 tokens (the second session's arithmetic).
- Context gain (`experiments/context_gain.py`, seed 0, results/context_gain.md): how much the earlier stream helps
  predict the next 32 tokens. Low gain marks document starts better than state switches (AUC 0.72 / 0.80 / 0.75 for a
  document start on news / disease sections / reviews, 0.70 / 0.84 / 0.71 for a switch); taken at the live decision's
  rate, its lowest-gain points fall near a document start 0.88 / 0.30 / 0.41 of the time and near a true switch 0.12
  / 0.11 / 0.05. It tells whether the earlier text is another document, not whether the state changed.
- Controls from arXiv 2611.28529 (`experiments/controls.py`; counted by the second session's fixed script, k6, sha256
  96d6fba4...). Shuffled words, 3 streams per list: readings above 0.9 on 0.1% of news tokens and 0.7% of
  disease-section tokens, against 17.6% and 31.7% on the same streams in order, so the reader holds no confident state
  ("holds", by the pre-stated reading). Decoded switches 3.6 and 5.9 per 1,000 tokens, every one spurious, against
  false switches of 3.1 and 4.8 on the ordered streams: "few switches" does not hold; the decoder switches on
  structureless text at about its false-switch rate on real text (1.9 to 10.2 per stream). Decoy film-review sentences
  inside news stretches (17): the settled labels switch at 3 of them where the unchanged stream does not (exact 95%
  interval 0.04-0.43), and the reverse once; the surrounding state's probability drops from 0.754 before a decoy to
  0.550 on it. In two of the three flips the reader was already unsure before the decoy (0.42, 0.40).
- bfloat16 noise in what the decoder uses (`branch_reader.py check`): summed over one 29-token sentence, the
  difference between two states' log-likelihoods differs between streaming (one token at a time) and one full pass by
  up to 0.780 nats (mean 0.465 over the 6 pairs), while the full-pass differences themselves are 0.305-2.369. The two
  paths' errors do not cancel between states: on this model in bfloat16 the arithmetic adds noise about the size of the
  per-sentence state evidence of the next-token emission. Feeding the sentence as one chunk after a one-pass prefix
  narrows the gap only partly: up to 0.501 nats from the full pass (mean 0.284). Any two ways of splitting the same
  computation differ by a few tenths of a nat per sentence, so this is the noise floor of bfloat16 on this model, not
  a fault of streaming. Not measured: which is nearer the exact value (float32 does not fit on the 12 GB card).
- Branch reader with the live decoder's state written into the stream (`branch_reader.py run --feedback`, seed-0 news):
  0.483 · 4/21 · 0.3, against 0.627 · 5/21 · 0.8 without feedback; evidence for the true state +0.059 nats per token
  (+0.046 without). The live decoder wrote 11, 9 and 14 statements in streams with 7, 5 and 9 true switches, mostly
  alternating between world and business, and each wrong statement shaped what followed. Fed back live, wrong labels do
  compound here, unlike the finished-stream labels of the boundary test (an upper bound, as noted). Not pursued in this
  form.
- Combined-reader confirmation, news (`experiments/confirm_mix.py`, 24 unread seed-6 streams, 28,338 tokens, 79
  switches; analysis k7 fixed beforehand). (1) main 0.868 · 56/79 · 2.8; (4) main, switches moved earlier, the
  reference 0.892 · 64/79 · 2.3; (5) the start-state decoder on the main reader 0.899 · 57/79 · 2.1; (6) product rule
  0.918 · 62/79 · 2.3; (7) the fresh reading alone 0.908 · 66/79 · 2.8. Primary, (6) against (4): +0.026 [+0.007,
  +0.047], p 0.023, 16 streams better and 6 worse; open until the other sets are scored (established under Holm only if
  two of them pass first). Readings: the decoder change alone +0.007, p 0.25, with 7 fewer true switches placed, not
  supported; the fresh readers on top +0.019 [-0.001, +0.040], not supported. Moving switches earlier, (4) against (1):
  +0.024, 21 of 22 changed streams better, p < 0.0001, no true switch lost: its fifth unread sample. Predictions from
  the read documents held: after a true switch the fresh reader gives the new state 0.810 against the main reader's
  0.584 (tokens 8-31); at sentence starts with no switch it starts behind by 0.144 over its first 8 tokens (0.076 at a
  join to another article, 0.228 inside one).
- Combined-reader confirmation, PubMed (test abstracts 181-260, 34,058 tokens, 259 switches; k7). (1) main 0.773 ·
  166/259 · 5.0; (4) reference 0.796 · 178/259 · 4.3; (5) start-state decoder 0.801 · 176/259 · 3.2; (6) product rule
  0.814 · 178/259 · 2.9; (7) fresh alone 0.795 · 164/259 · 2.8. Primary, (6) against (4): +0.018 [+0.007, +0.029], p
  0.0009, 57 abstracts better and 20 worse; established whatever the other sets give, and an improvement (no true
  switch lost, false switches 147 -> 99). News (p 0.023) is now established if either remaining set passes at p <=
  0.0167. Readings: the decoder change alone +0.005, not supported; the fresh readers on top +0.013 [+0.003, +0.024],
  supported, the reverse of the split the read documents suggested. Fresh alone loses true switches (178 -> 164);
  combined with the main reader it does not. Moving switches earlier, (4) against (1): +0.023, 73 better and 5 worse,
  its sixth unread sample. Predictions from the read documents held: after methods -> results the fresh reader gives
  the new state 0.63 against the main reader's 0.38; after results -> conclusions 0.42 against 0.65; at sentence
  starts with no switch it starts 0.229 behind over its first 8 tokens and is level from token 16.
- Speed (2026-11-29). The confirmation runs five readers, each paying two forward passes per token: a one-token cache
  update, which reads all the model's weights, and a question branch of 118-205 tokens. Two fixes that keep the method:
  the `causal_conv1d` kernel, which the DeltaNet layers had fallen back from to a reference PyTorch implementation
  (its warning had been filtered from the run logs; built with `uv pip install --no-build-isolation causal-conv1d`,
  CUDA 12.8, arch 8.6), and `experiments/batched_readers.py`, which steps all readers in one pass for their cache
  updates and one for their branches (caches stacked, key/value left-padded and masked, per-row positions). On 80
  tokens of a disease-section stream: 25.5 s batched, 34.8 s one by one with the kernel, against about 72 s before
  either fix; letter log-probabilities differ from one by one by at most 0.13, the main reader's likeliest state
  agrees on every token. The combined confirmation's articles 6-12 and donor set are read this way (records marked
  "batched"); each document's decodes come from one implementation, so the per-document comparisons are unaffected.
- Combined-reader confirmation, whole articles (12 WikiSection test articles, 22,038 tokens, 55 switches; k7). (1)
  0.748 · 42/55 · 4.5; (4) reference 0.744 · 46/55 · 4.3; (5) start-state decoder 0.753 · 47/55 · 3.0; (6) product
  rule 0.764 · 44/55 · 3.0; (7) fresh alone 0.745 · 44/55 · 3.1. Primary, (6) against (4): +0.019 [+0.003, +0.034],
  exact p 0.044, 10 articles better and 2 worse; open. With PubMed established (p 0.0009), news (0.023) and articles
  (0.044) are both established if the donor set passes at p <= 0.0167, and neither if it does not. Readings: the
  decoder change alone +0.008, supported here (false switches 95 -> 67); the fresh readers on top +0.011, not
  supported. Moving switches earlier gives no accuracy gain on whole articles (-0.003), the first of seven unread
  samples where it gives none, though it still places more true switches (42 -> 46). Inside an article a restarted
  reader stays behind through 64 tokens (-0.37 at tokens 0-7, -0.14 at 32-63), and at a section boundary it gains
  nothing (+0.03): the earlier text of the same article keeps helping.
- Implementation of the confirmation's readings: articles 1-8 and every news and PubMed record were read one by one;
  articles 10-12 and the donor set with experiments/batched_readers.py and the causal_conv1d kernel; article 9 has a
  one-by-one sentence record and a batched fresh record (the run was stopped between its two writes). An earlier
  entry and message put the split at 5 and 7; the records' flags are right. A check fixed by the second session before
  its records exist re-reads two one-by-one articles and ten PubMed abstracts batched (`experiments/impl_check.py`):
  equivalent if decodes 4 and 6 agree on at least 98% of token labels and the main reader's probability of the new
  state after results -> conclusions differs by under 0.02.
- The tool's default readout with both readers batched (`head_of_state.batched`, used by `head_of_state.cli` when the
  text fits in the cache): demo settled 0.910, unchanged; 179 ms per token with 4 states and 252 with 10 (first 400
  tokens of a seed-0 stream, with the causal_conv1d kernel), against 213-219 ms one by one without the kernel.
- The question readout's options listed once before the record (`experiments/catalogue_question.py`, tuning; results/
  catalogue_question.md). With only the question after the text (40-token branch) it is fast (111-117 ms per token,
  both readers) and much worse: with switches moved earlier, news 0.659 against 0.895, disease sections 0.300 against
  0.690, PubMed (11 of 40) 0.761 against 0.802; the letters' meanings are thousands of tokens back. With the letters
  and state names repeated after the question (descriptions still only at the top): news 0.918 · 17/21 · 2.3 at 131
  ms per token, disease sections 0.734 · 5/8 · 4.7 at 151 ms, against the current layout's 0.895 · 16/21 · 2.9 at 179
  ms and 0.690 · 5/8 · 4.5 at 252 ms. Better and faster on both; PubMed next.
- Combined-reader confirmation, complete (k7; the donor set: 40 rebuilt abstracts, 17,043 tokens, 127 switches, every
  record batched). Donor: (1) 0.753 · 82/127 · 7.2; (4) 0.770 · 87/127 · 6.7; (5) 0.791 · 81/127 · 3.7; (6) 0.810 ·
  87/127 · 3.3; (7) 0.804 · 87/127 · 3.1. The primary family, the product rule (6) against the reference (4), Holm at 5%:
  donor +0.039 (p 0.0001), PubMed +0.018 (p 0.0009), news +0.026 (p 0.023, threshold 0.025), articles +0.019 (p 0.044,
  threshold 0.05): all four established, all four improvements by the declared guards (on news and articles the
  placed-switch guard holds only with its tolerance, 64 -> 62 and 46 -> 44). Neither ingredient alone is shown on every
  set: the decoder change alone on articles and donor, the fresh readers on top on PubMed and donor; the two together
  on all four. The four predictions from the read documents held on every set they were stated for. The main
  reader's probability of the new state after results -> conclusions is 0.654 on PubMed and 0.353 on donor (-0.300
  [-0.401, -0.189]): recognising a conclusions sentence needs the earlier text of the same study (this reading compares
  batched with one-by-one records; it stands subject to the equivalence check). Moving switches earlier, as a
  secondary: news +0.024, PubMed +0.023, donor +0.017, articles -0.003. Cost: five readers per token against two.
- The command-line tool's default is now the confirmed decode (`head_of_state.segments`, `cli.confirmed_readings`:
  main reader, three fresh readers, current-sentence reader, batched): demo settled 0.927 (live 0.808), against 0.910
  for the previous default; 312 ms per token with 4 states and 466 with 10. README and `docs/method.md` describe it.
- Viterbi told how the readings trail a switch (`experiments/lag_viterbi.py`; exploratory, CPU, the main reader's
  saved readings of the combined confirmation's read documents). Viterbi places a switch at the true point only if each
  token's evidence depends on the state at that token; the question reading judges the last few sentences with the
  earlier text in the cache, so just after a switch it still favours the old state. The decoder's state here carries
  the tokens since the last switch d and the previous state j, and its emission is log(r(d) p[new] + (1 - r(d))
  p[old]), with r(d) the new state's mean share of the two d tokens after a true switch on the tuning streams (seed-0
  news and disease sections, seed-2 news): 0.26 at d = 0, 0.58 at 8, 0.71 at 32, 0.78 at 63. Switches may begin at
  any token. One reader: news 0.892 · 60/79 · 2.0, PubMed 0.791 · 166/259 · 3.3, articles 0.764 · 43/55 · 3.4, donor
  0.785 · 77/127 · 4.9, against plain Viterbi's 0.868 / 0.773 / 0.748 / 0.753 with more false switches on every set;
  with switches then moved earlier by the current-sentence reading (two readers), 0.904 / 0.797 / 0.761 / 0.797; the
  confirmed five-reader decode 0.918 / 0.814 / 0.764 / 0.810. A rise window of 128 or 256 tokens changes little; three
  rise speeds (`lag_viterbi_speeds.py`) are worse (0.876 / 0.777 / 0.751 / 0.765): a slow curve lets the decoder explain
  away readings that still favour the old state with extra switches.
- The faster layout on PubMed (descriptions before the record, letters and names after the question; the read abstracts
  141-180, both layouts on the same 40): with switches moved earlier, 0.863 · 109/134 · 2.6 at 126 ms per token against
  the current layout's 0.830 · 103/134 · 3.5. With news (0.918 against 0.895) and disease sections (0.734 against
  0.690), better on all three tuning sets, and faster (126-151 ms against 179-252, two readers). Tuning only; it needs
  a confirmation on unread documents. (The report table's PubMed row compares 11 abstracts in its first columns with
  40 in its names column; the figures here are on the same 40.)
- Implementation equivalence (k8, fixed beforehand): two one-by-one articles and ten PubMed abstracts re-read with the
  batched readers. Decodes 4 and 6 agree on 99.44-100% of token labels (mark 98%); the main reader's probability of the
  new state after results -> conclusions differs by 0.001 (mark 0.02); token accuracy of every decode identical to three
  places on PubMed, and on the articles except decode 6 on one article (1.1% of its tokens). Equivalent for the combined
  confirmation: its four sets are reported as one confirmation with the change of implementation stated, and the
  donor-against-PubMed reading stands (recognising a conclusions sentence needs the same study's earlier text). The
  check covers about 8,700 tokens of already-scored documents, not every kind of input. The registered scripts k6-k8
  and their outputs are in analysis/registered/ (import paths moved from /tmp as for k3-k5; both hashes recorded).
- Asking the reader once per settled switch to quote where the new part begins (`experiments/ask_placement.py`,
  tuning; every token from 128 before to 32 after the switch a candidate, scored by its quote's first four tokens):
  news 0.865 -> 0.850 (Viterbi), 0.898 -> 0.870 (lag-aware); disease sections 0.683 -> 0.657, 0.682 -> 0.662. When the
  true start is in the window the answer is usually exact: on news decoded switches 1, 1, 3, 2, 1 and 30 tokens late
  moved to the true start, on disease sections 58, 93, 3 and 6 tokens late. It loses where it jumps to a wrong earlier
  start (0 -> -39, +9 -> -28 on news; +26 -> -102, -31 -> -96 on disease sections) and cannot repair false switches.
  Next: choose the start by the quote's score together with the readings' evidence for relabelling the tokens it
  moves, so a start the readings contradict loses.
- The per-switch quote question worded as "Quote the first few words after the last change from <old> to <new>"
  (results/ask_placement_last.md): news 0.823 · 11/21 (Viterbi source) and 0.861 (lag-aware), disease sections 0.651 and
  0.646, worse than the first wording (0.850, 0.870; 0.657, 0.662) and than not asking (0.865, 0.898; 0.683, 0.682).
  Asked once with candidates reaching 128 tokens back, the reader picks plausible wrong starts too often. Next: the
  start asked at every token with only the last 8 or 16 tokens as options (`ask_every_token.py`).
- The start asked at reading time as a second branch, the last 8 or 16 tokens as options (`experiments/ask_every_token.py`;
  saved state readings, the question asked only in the 64 tokens after each decoded switch, about 3,800 readings;
  results/ask_every_token.md). Summing the options' probability favours positions after the decoded switch, which more
  readings offer: news 0.865 -> 0.783 / 0.792 (8 / 16 options). Averaged over the readings that offer each position:
  0.861 / 0.859 (Viterbi source, 0.865), 0.889 / 0.867 (lag-aware, 0.898); disease sections 0.677 / 0.672 (0.683),
  0.656 / 0.669 (0.682). Asked either way, the start question does not beat Viterbi's own placement on these streams.
- The lag-aware decoder on the faster layout's readings (rise fitted on its news and disease-section readings: 0.24 /
  0.54 / 0.75 / 0.78 at d = 0 / 8 / 32 / 63). With switches moved earlier by the current-sentence reading: news 0.920
  (Viterbi 0.918), disease sections 0.745 (0.734), PubMed 0.855 (0.863). The faster layout with two readers (main,
  current sentence) matches the confirmed five-reader decode on tuning news (0.919) at 126-151 ms per token against
  312-466.
- One forward pass per token (`head_of_state.batched.step_fused`). The readers had paid two passes per token, one to add
  the token to their caches and one for their question branches, each reading the 8 GB of weights (measured: a
  one-token step 31.7 ms, a 61-token branch 46.1 ms; as two rows of one pass 69.5 ms, the short row padded). Now the
  new token leads each branch row; attention layers keep its keys and values and drop the branch's, and the Gated
  DeltaNet layers (patched forward, active only inside this step) run the recurrence on the first token alone, keep
  that state and conv window, and continue through the branch from it, with projections and convolution over all
  tokens at once. Against two passes on 120 news tokens: current layout 169 -> 138 ms per token, faster layout 123 -> 89;
  letter log-probabilities differ by at most 0.117 / 0.135, the likeliest state agrees on 100% / 99.6% of readings.
  The tool now uses it: demo settled 0.927, unchanged; five readers 276 ms per token with 4 states and 430 with 10
  (312 and 466 before).
- Where the lag lives (second session, exploratory, CPU; its g1_probe_timing.py on the saved layer-24 activations of
  Qwen3.5-4B and the question readings of PubMed dev abstracts 11-40). True state on top at tokens 0-7 / 8-15 / 16-31 /
  32-63 / 64+ after a true switch: the question readout 0.24 / 0.39 / 0.55 / 0.77 / 0.94; a ridge probe on the
  activations fitted to true labels on other abstracts 0.78 / 0.88 / 0.83 / 0.88 / 0.88 (0.65 at the first token after
  the switch); the same probe fitted to the readout's own top state, no true labels, 0.30 / 0.46 / 0.53 / 0.65 / 0.80. On
  WikiSection (7 streams, 10 states) the labelled probe is worse than asking (0.40 against 0.64). On PubMed the
  activations hold the new state almost at once; the trailing is in the question readout. Reading it from the
  activations took labels, which the method does not use, and a labelled probe also learns the fixed order of sections.
  The older model and one layer; nothing run on H2O-Lightning.
- Correction to the entry above (second session): label-free directions do turn sooner when fitted with this
  project's difference-of-means estimator (activation_directions.DiffMeans) instead of a ridge regression on 2,560
  features and about 1,300 positions. Directions from the question readout's own top state, no true labels, true state
  on top at tokens 0-7 / 8-15 / 16-31 / 32-63 / 64+ after a switch: 0.54 / 0.62 / 0.66 / 0.72 / 0.73, against asking's
  0.24 / 0.39 / 0.55 / 0.77 / 0.94 (+0.30 [+0.21, +0.39] over the first 8 tokens); overall 0.67 against 0.74, with the
  raw top state changing 281 times per 1,000 tokens. On PubMed the two are complementary, the directions right early
  and noisy, asking right late and steady, as the 2026-11-25 directions run found (delay 7.9 against 27.3 tokens).
- Owner's decision (2026-11-29): zero-shot in the usual sense, no labelled examples. The handoff's "nothing fitted
  per problem" no longer excludes fitting per set of states from unlabelled text, such as activation directions
  distilled from the question readout's own answers; fitting to gold labels stays out (docs/EXPERIMENTS.md).
- The lag-aware decoder's rise curve without labels (exploratory, CPU, the read documents of the combined confirmation):
  fitted on the readout's own settled switches (Viterbi, then moved earlier) on the tuning streams instead of the true
  ones, it is steeper (0.49 / 0.72 / 0.78 / 0.83 at d = 0 / 8 / 32 / 63, against 0.26 / 0.58 / 0.71 / 0.78), because
  those switches are themselves placed late. Lag-aware decoding with it: news 0.881, PubMed 0.783, articles 0.758, donor
  0.767, against 0.892 / 0.791 / 0.764 / 0.785 with the curve from true switches and 0.868 / 0.773 / 0.748 / 0.753 for
  plain Viterbi: about half the gain kept without labels.
- Faster two-reader confirmation, news and cut (`experiments/confirm_fast.py`, k9 fixed beforehand; confirm_fast.py
  blob d440e68a after the recorded change to run()). News (12 seed-7 streams, 44 switches): (A) old default 0.881 ·
  33/44 · 2.6; (B) faster method 0.901 · 35/44 · 2.5; (C) faster, lag-aware 0.920 · 35/44 · 1.3. (B) against (A) +0.020
  [-0.004, +0.049], p 0.21, not established; "no worse by more than 2 points" supported (lower end -0.004). Cut (12
  streams cut at random words, 36 switches, 30 inside a sentence): (A) 0.903 · 24/36 · 2.4; (B) 0.865 · 16/36 · 2.7; (C)
  0.879 · 17/36 · 1.8. (B) against (A) -0.038 [-0.072, -0.008], p 0.042, 10 streams worse and 2 better, both guards
  fail (placed 24 -> 16, false 35 -> 39); not established under the family (news at p 0.21 leaves cut against a
  threshold of 0.025), and "no worse by 2 points" not supported. The loss is in switches inside sentences: placed
  within 16 tokens 19 of 30 by the old default, 12 of 30 by the faster method. The lag-aware decoder adds on both
  (+0.019, +0.014 by the pre-stated reading), mostly by fewer false switches (37 -> 20, 39 -> 26), but does not recover
  the lost switches on cut. PubMed (40 abstracts) still reading.
- float16 instead of bfloat16 (`HOS_DTYPE=fp16 ... branch_reader.py check`): the plain reader streamed against one full
  pass differs by at most 0.026 nats per token (mean 0.006; bfloat16 0.283 / 0.039); two states' difference summed over
  a sentence by at most 0.079 (mean 0.043; bfloat16 0.780 / 0.465), against full-pass differences of 0.65-2.85. No
  overflow. The arithmetic noise falls about tenfold, to under a tenth of the per-sentence evidence. Next: the branch
  reader in float16 on seed-0 news, against its bfloat16 0.627.
- Saved for the second session's label-free fits (`experiments/activations.py`): H2O-Lightning's residual stream after
  layers 6-28 on news seeds 0 and 2, the wiki_articles tuning articles and PubMed 141-180, 1.6 GB (not committed).
- Faster two-reader confirmation, complete (k9). PubMed (40 unread abstracts, 129 switches): (A) old default 0.794 ·
  81/129 · 5.0; (B) faster method 0.833 · 92/129 · 3.1; (C) lag-aware 0.838 · 94/129 · 2.9. (B) against (A) +0.039
  [+0.022, +0.058], p 0.0001: established, an improvement (11 more switches placed, false switches 85 -> 53). Family:
  PubMed established; news (+0.020, p 0.21) and cut (-0.038, p 0.042 against 0.025) not established. The lag-aware
  decoder adds on news and cut by the pre-stated reading, not on PubMed (+0.005). What can be claimed: where states
  change at sentence starts the faster method is at least as good and on PubMed better; where they change inside
  sentences the evidence points to a loss in switch placement (12 of 30 against 19 of 30) that 12 streams could not
  establish. It does not replace the old default without loss. Stated with the result: run() changed after the
  analysis was fixed (two two-row passes from news stream 6 on); the fused step is new since k7; the records do not
  measure either method's speed alone. (results/confirm_fast.md)
- Activation directions as the switch placer, in place of the current-sentence reader (second session, exploratory,
  CPU; its g4/g5 scripts on `experiments/runs/activations/`). Difference-of-means directions fitted on other documents
  of the set from the main reader's own top state (no true labels), read on the held-out document, used to move each
  settled switch earlier as the current-sentence reading does. PubMed 141-180: decode 1 0.804, the current-sentence
  reader as placer 0.830; directions as placer 0.827-0.842 by layer, best at layer 20 (0.842 · 106/134 · 51 false;
  +0.012 [+0.002, +0.024] over the current-sentence reader); layer chosen on random halves (layer 20 in 97% of
  splits), held out +0.011 [+0.001, +0.022]. News seeds 0 and 2 (3 streams each): about level with the
  current-sentence reader; whole articles: decode 1 0.675 -> 0.688-0.703. As a labeller the directions stay below
  asking (PubMed 0.64-0.76 against 0.79), and true labels give no better directions with this estimator. Layers 16-20
  best, 6 and 8 worst. The activations come from the main reader's own pass, so this placer costs no second reader.
  Next: the same on the read confirm_fast sets, the cut set above all.
- The branch reader in float16 (`HOS_DTYPE=fp16 ... branch_reader.py run --list ag_news`, seed-0 news, 161 ms per
  token): 0.627 · 5/21 · 0.8, evidence +0.046 nats per token, the same as in bfloat16 to three places, although the
  per-token log-likelihoods differ by 0.04 on average (up to 0.88) between the two runs. The bfloat16 noise was not what
  held the next-token emission back; its signal is. Closed.
- Cost of one reader against two (one-pass step, first 400 tokens of a seed-0 stream): news, 4 states, current layout
  68 / 144 ms per token, faster layout 47 / 97; disease sections, 10 states, current 111 / 217, faster 62 / 111. Taking
  the main reader's layer-20 state for directions adds no computation, so a one-reader method with a direction placer
  would cost 47-111 ms per token. Activations of the three read confirm_fast sets under both main readers' instructions
  saved for the second session (layers 16, 20, 24).
- The direction placer on the read confirm_fast sets (second session, exploratory): in the faster layout it replaces
  the current-sentence reader at no loss on news (-0.003) and with a gain on PubMed (+0.010 [+0.003, +0.016]); on cut
  -0.014; in the old layout it is worse on news (-0.028, 11 of 12 streams) and cut. It does not place switches inside
  sentences better than the sentence reader (13 of 30 against 12 in the faster layout). The faster layout's loss on
  cut sits in its main reader: settled labels before any placing 0.833 · 11/36 against the old layout's 0.872 · 18/36.
- Why: the faster layout's main reading of the new state rises more slowly after a switch on news-type text and faster
  on PubMed (mean probability of the new state at tokens 8-15 / 16-31 / 32-63: cut 0.35 / 0.42 / 0.50 against 0.43 /
  0.49 / 0.59 for the old layout, also at its 6 switches at sentence starts; news 0.40 / 0.53 / 0.57 against 0.45 / 0.57
  / 0.61; PubMed 0.58 / 0.68 / 0.80 against 0.50 / 0.61 / 0.76). Hypothesis, not tested: after the question the faster
  layout repeats only the names, which describe PubMed's sections ("methods", "results") but not news topics ("world",
  "business"), whose descriptions are then thousands of tokens back.
- The tool no longer uses sentences (2026-11-30, owner: a stream only knows a sentence once it has ended). Its default
  is the main question reader with Viterbi: one reader, one forward pass per token, a switch at any token; demo settled
  0.882 (live 0.841), against 0.927 for the five-reader method and 0.910 for the two-reader one, both sentence-based and
  now records only. README and docs/method.md give this method's own confirmed figures (the baseline decode of every
  confirmation: news 0.848-0.868, PubMed 0.773-0.804, articles 0.748, rebuilt abstracts 0.753). Work now: matching the
  sentence-based results at the token level with at most two readers.
- The lag-aware decoder with no labels and no sentences (exploratory, CPU; main reader's readings on the read confirm_fast
  sets): rise curve fitted on the reader's own Viterbi switches, then re-fitted on the lag-aware decoder's own switches
  for three rounds (hard-EM). It settles at 0.61 / 0.78 / 0.82 / 0.86 (d = 0 / 8 / 32 / 63), far from the 0.26 / 0.58 /
  0.71 / 0.78 of true switches: the decoder's own switches stay late. Accuracy news 0.817, PubMed 0.792, cut 0.887,
  against one-reader Viterbi 0.822 / 0.780 / 0.872 and the current-sentence reader's placing 0.881 / 0.794 / 0.903.
- Direction placer, where the directions come from (`experiments/direction_placer_within.py`, exploratory, CPU; layer
  20 of the main reader, difference of means on its own answers, no labels, no sentences; the read confirm_fast sets).
  Fitted on the stream itself (all of it, for settled labels): news 0.830-0.832, PubMed 0.793-0.795, cut 0.877-0.879;
  fitted on the other documents of the set: 0.853 / 0.801 / 0.886; one-reader Viterbi 0.822 / 0.780 / 0.872; the
  current-sentence reader's placing 0.881 / 0.794 / 0.903. One stream is too little text for good directions; a pool
  of unlabelled text read with the same states does better, and beats the sentence reader on PubMed.
- One reader, no sentences, no labels (`experiments/lag_plus_directions.py`, exploratory, read confirm_fast sets): the
  lag-aware decoder with its curve from its own switches, then switches moved earlier by layer-20 directions fitted on
  the other documents' own answers. News 0.848 · 33/44, PubMed 0.807 · 85/129, cut 0.896 · 24/36, against the
  sentence-based two-reader placing 0.881 · 33/44, 0.794 · 81/129, 0.903 · 24/36. Ahead on PubMed, close on cut, 3.3
  points behind on news.
- How the direction placer grows with unlabelled text (`experiments/direction_pool_curve.py`, exploratory, read
  confirm_fast sets; results/direction_pool_curve.png). Directions fitted on n other documents (20 random draws), used
  after the label-free lag-aware decode: news 0.817 (none) -> 0.819 / 0.838 / 0.848 / 0.849 at about 1.2k / 2.5k / 5k /
  10k tokens; PubMed 0.792 -> 0.790 / 0.806 / 0.811 / 0.811 at about 0.4k / 0.8k / 1.7k / 3.4k; cut 0.887 -> 0.869 /
  0.893 / 0.896 / 0.896. The gain comes from the first 2-5 thousand tokens and then levels off, below the two-reader
  sentence-based placing on news and cut and above it on PubMed. A pool of one document is no better than none.
- Owner's rulings on test sets (2026-11-30; docs/TEST_SUITE.md): changes must be able to fall at any token, and short
  runs are a requirement, not a reason to exclude a set. The doctor-patient transcripts without line breaks (2026-11-26:
  0.793 against 0.734 for always "doctor", 67 of 355 changes placed) are a valid test the tool fails, not out of scope.
  Next: those encounters read at every token, with activations for the direction read (`experiments/aci_every_token.py`).
- Directions as evidence, not only as a placer (second session, exploratory, CPU; its g7_directions_as_evidence.py).
  Layer-20 class means fitted on the other documents' own top answers (no labels); each token's direction probabilities
  used as the decoder's emissions alone ("internal") or multiplied with the question readings and renormalised ("both");
  Viterbi with the declared length, no placing, no sentences, one reader. "both" against the question alone: PubMed
  141-180 0.842 against 0.804 (38 of 38 changed abstracts better), PubMed after 300 0.809 against 0.780 (old layout),
  news seed 7 0.875 against 0.822 (old) and 0.911 against 0.868 (new), cut 0.905 against 0.872 (old; the two-reader
  sentence-based decode A 0.903) and 0.885 against 0.833 (new, 26 of 36 changes placed against 11), news seeds 0 / 2
  0.895 / 0.885 against 0.865 / 0.874, whole wiki articles 0.706 against 0.675. "internal" alone finds more true changes
  but with more false ones, and fails on ten similar states (0.400). Needs unlabelled text read with the same states
  first (2-5 thousand tokens by the pool curve). Next: score it on the doctor-patient transcripts; then a confirmation
  against the question alone, one reader in both arms, on unread documents and a token-level set.
- A second reader of the last W tokens instead of the current sentence (`experiments/token_window.py`, read cut set,
  results/token_window.md): moving the one-reader Viterbi switches earlier, W = 16 gives 0.887 · 23/36 · 3.1 and W = 32
  0.892 · 22/36 · 2.9, against 0.872 · 18/36 not moved and 0.903 · 24/36 with the current-sentence reader. It recovers
  about two thirds of the sentence reader's gain; one reader with the layer-20 directions multiplied into its evidence
  (0.905 · 28/36) does better at half the cost, so the second reader is not pursued.
- Is the internal-only weakness calibration or state differentiation? (`experiments/direction_calibration.py`,
  exploratory, read confirm_fast sets, layer 20, directions fitted on the other documents' own answers, no labels.)
  Scaling the directions' softmax sharpness by a: news 0.853 / 0.887 / 0.915 / 0.937 at a = 1 / 0.5 / 0.25 / 0.1, cut
  0.854 / 0.895 / 0.938 / 0.950, PubMed 0.796 / 0.822 / 0.812 / 0.763; false switches fall from 4.2-7.4 to 0.6 per 1,000.
  On news and cut the per-token readings (right on 72-75% of tokens) hold the state; the decoder trusted each one too
  much: calibration. On the ten-state articles (0.400) it is differentiation. Chosen without labels, as the a whose
  decoded switch rate on the other documents is closest to 1 / declared length: news 0.931 · 37/44 · 1.1, cut 0.935 ·
  28/36 · 1.6, PubMed 0.796 · 102/129 · 4.4 (a = 1 kept), against the question alone 0.822 / 0.872 / 0.780 and the
  sentence-based two-reader placing 0.881 / 0.903 / 0.794. Decoding this way needs no question at run time: the question
  reader labels a pool of unlabelled text once, then each token costs one plain forward pass.
- Doctor-patient encounters with turns joined, every token (second session, exploratory; 8 read encounters, 355 changes):
  question 0.796 · 79/355, internal directions 0.772 · 84/355, both 0.791 · 96/355, always "doctor" 0.734. Nothing gains
  here. Read raw, the internal numbers turn within 16 tokens of 286 of the 355 changes, but on runs under 25 tokens no
  decode labels more than 0.63 of tokens right; more weight per token trades changes found for false ones along one
  curve. The declared length had been a median (12) where a sticky chain needs the mean (28.9 on these runs): the decoder
  and the switch-rate rule now use mean run lengths, per state where given (doctor 32.6 / patient 13.4 tokens; CoAuthor
  person 29.7 / model 13.3; measured on documents that are not scored).
- The qualifying sets, tuning (`experiments/internal_arms.py freeze` / `preview`; means and sharpness frozen out of sample
  on the read pools, per-state mean run lengths). CoAuthor (18 sessions, 338 author changes, always "person" 0.72): the
  question 0.722 · 2/338, internal 0.711, both 0.722; the question cannot tell the person's text from GPT-3's, and the
  internal means, fitted from its answers, inherit that; the switch-rate rule ran to the grid's edge (a = 4) on every
  arm. Doctor-patient (8 encounters): question 0.797, internal 0.772, both 0.784; per-state lengths 0.797 against one
  length 0.794. The confirmation as designed is not declared: on these sets its outcome is already plain.
- CoAuthor and the reader's own next-token probability (`experiments/coauthor_surprisal.py`, one plain pass, no
  question; tuning). The model's tokens are more predictable (mean log-probability -2.41 against -3.35); as a marker of
  the model's tokens, median per-document AUC 0.575 per token, 0.672 averaged over the last 8 tokens (published best
  0.765 on its own sample, arXiv 2607.21458). A two-state HMM on it (`experiments/coauthor_surprisal_hmm.py`; one
  Gaussian per state fitted by EM without labels, the more predictable one "model", per-state lengths): 0.674 / 0.737 /
  0.775 / 0.796 at sharpness 1 / 0.7 / 0.5 / 0.25, finding 297 / 177 (at 0.5) of 338 changes against the question's 2;
  the label-free switch-rate rule picks 0.7 (0.737).
- CoAuthor, per-token predictability, two-sided and weighted without labels (`experiments/coauthor_surprisal_two_sided.py`,
  tuning). Centred smoothing: median per-document AUC 0.692 (window 9). The per-token evidence between the two fitted
  Gaussians is autocorrelated (0.07, 0.05, 0.06, 0.05 at lags 1-4); the composite-likelihood weight a = 1 / (1 + 2 sum of
  16 lags) = 0.39, no labels. With it: Viterbi 0.793 · 125/338 · 2.1 false per 1,000 (question 0.722 · 2/338); the
  forward-backward probability of "model" as a marker, median per-document AUC 0.771 (published best 0.765, arXiv
  2607.21458, on its own sample). Which fitted group is "model" was set by prior knowledge (machine text is more
  predictable), not from the state descriptions: an authorship detector, not yet the general method; the general form
  is the design's per-state next-token prediction.
- The designed emission on CoAuthor (`experiments/coauthor_per_state.py`; one cache per state with the approved opening,
  18 tuning sessions). The stated state barely moves the prediction: the person's tokens average -3.304 under the person
  statement and -3.328 under the model statement, the model's -2.319 and -2.341; the evidence for "model" is -0.024 per
  token on both authors' tokens (per-document AUC 0.49), and Viterbi gives 0.723 against 0.72 for always "person". The
  text's predictability separates the authors (-2.3 against -3.3) whichever state is stated; telling the model who wrote
  it does not change how it predicts. The statistics session's single model (Hamilton's filter, one transition table,
  no weights) is scoring each kind of evidence on the two token-level tuning sets; the doctor-patient per-state run is
  next.
- One model, every input (statistics session, exploratory, tuning; its m2_model_inputs.py and m3_evidence_per_token.py).
  Hamilton's switching filter with the per-state mean lengths, plain Viterbi, no weight, power, shift or grid; each input
  fed in the one way the sources give. Doctor-patient (always doctor 0.734): the question used as fresh evidence each
  token 0.796 · 71/355; the question as the filter output it is, its evidence recovered (Hamilton eq. 12), 0.744 ·
  14/355; internal numbers through a switching autoregression fitted without labels 0.750 · 75/355. CoAuthor (always
  person 0.723): question 0.722, per-state next-token 0.723, question recovered 0.721, internal 0.677, predictability
  through a switching autoregression 0.723 · 15/338. The bound behind them: under these transition probabilities the
  best path marks an n-token run of another state only if the evidence summed over it exceeds about 6 nats, so 0.49
  nats per token for a 13-token run and 0.8 for an 8-token run (Ephraim & Merhav 2002, eq. 5.3). Delivered, with true
  labels, nats per token for the true state: CoAuthor predictability +0.135 (at most 0.11-0.14 for this number if
  tokens are independent within an author), per-state next-token -0.023; doctor-patient question recovered +0.33 /
  +0.14, internal +0.85 / +0.50. No input here carries enough per token for these run lengths. My two-Gaussian decode
  (0.793 at a = 0.39) is not reproduced in the model form (0.723): its separated components and weight amplified
  evidence beyond what the number holds. First check for any new input: its nats per token for the true state on
  tuning documents against 6 / n for the set's run lengths.
- The designed emission on the doctor-patient encounters (`experiments/coauthor_per_state.py --set aci`, 8 encounters,
  10,494 tokens). Stating the speaker barely moves the prediction: the doctor's tokens average -3.342 under the doctor
  statement and -3.386 under the patient statement, the patient's -3.753 and -3.776. Evidence for the true state: -0.023
  nats per token on the patient's tokens, +0.044 on the doctor's, against about 0.8 needed for patient turns. On both
  token-level sets, one statement at the top of the stream does not make the model predict the text differently.
- The second session's single model on the doctor-patient per-state run: 0.734 · 0/355, the same as always "doctor"; no
  patient run carries enough evidence to be marked. Its rerun of the 2026-11-25 windowed likelihood files (PubMed, older
  model): evidence for the true state +0.260 nats per token with the state sentence followed by only the last 2-3
  tokens, +0.088 with 8-12, +0.004 with 30-45, +0.013 with the sentence at the start of the stream. The more text after
  the statement, the less it moves the next-token prediction; the best case is under the ~0.5 a 13-token run needs.
- The question's unit "the last few words" (owner, 2026-11-30: a stream reader should not judge sentences), in the tool and
  tested on the token-level tuning sets (`experiments/unit_words.py`; one reader, Viterbi with per-state mean lengths):
  doctor-patient 0.785 · 77/355 · 0.8 against 0.797 · 72/355 · 1.0 with "the last turn"; CoAuthor 0.721 · 1/338 against
  0.722 · 2/338 with "the last few sentences". About level; on 8 encounters the differences are not meaningful.
- Where the question breaks, and instructions in the cached part of the prompt (`experiments/guide_variants.py`; tuning).
  Read failures: on doctor-patient, short replies are read but the decoder does not switch for them ("<<PATIENT: no
  nothing like that>>" at P(patient) 0.74), the question leans on who has been talking ("<<PATIENT: yeah if i start that
  medicine today am i going to be able to ski tomorrow...>>" at 0.33), one-word replies are missed, and some gold labels
  in D2N125 look wrong; on CoAuthor GPT-3's suggestions continue the story seamlessly and get P(model) 0.21 against 0.20
  on the person's tokens. Instructions placed before the record (computed once per stream; `H2OReader.guide`): A, "the
  record is a stream with no markers between parts ... a change can happen at any word"; B, A plus "answer for the last
  few words only ... from what those words themselves say ... not from what most of the record is about".
  Doctor-patient: none 0.785 · 77/355, A 0.807 · 98/355, B 0.829 · 98/355. CoAuthor: 0.721 / 0.722 / 0.723, no change.
- CoAuthor with descriptions that name a cue (`experiments/coauthor_descriptions.py`, guide B; tuning): "person ... may have
  typos ... uneven phrasing", "model ... fluent, polished and free of typos". The readings move but barely separate:
  P(model) 0.830 on GPT-3's tokens, 0.778 on the person's; accuracy 0.324 (always person 0.72). Dividing each reading by
  the stream's own running or overall mean reading (no labels): 0.403 / 0.484. The question cannot read authorship in
  this model, under any wording tried.
- Guide B, confirmation on unread doctor-patient encounters (ACI valid, 19 encounters, 23,969 tokens, 925 changes; k10
  fixed beforehand; results/confirm_guide.md). Always "doctor" 0.691; (N) no guide 0.799 · 221/925 · 0.7; (G) guide B
  0.827 · 277/925 · 1.2. G against N +0.029 [+0.018, +0.039], p < 0.0001, 16 encounters better and 2 worse: established,
  an improvement by the guards. But the pre-stated reading R3 is not supported: the mean of the two speakers' accuracies
  moves 0.772 -> 0.784 [-0.002, +0.024]; the doctor's tokens right go 0.842 -> 0.897 and the patient's 0.701 -> 0.670,
  and every patient run-length bin is worse. By the pre-stated rule the gain is more tokens right by answering "doctor"
  more often, not better recognition of the speaker. Neither arm handles runs under 9 tokens (patient runs of 1-4 tokens
  0.21 / 0.16 right). A run whose summed evidence exceeded what the transition table requires was labelled almost
  without exception (470 of 471 without the guide), so the bound held on unread data. Not adopted in the tool: the owner
  requires short runs to be handled, and the guide makes the short patient turns worse.
- The designed emission with the statement kept close (`experiments/near_statement.py`; doctor-patient test1 31-32, 2,388
  tokens): at every token, "The next stretch is in state: <k>" placed d tokens before the predicted token, after the
  approved opening and the text before. Evidence for the true speaker, nats per token, patient's / doctor's tokens:
  d = 2 +0.067 / +0.074; d = 4 +0.074 / +0.090; d = 8 +0.054 / +0.078. Two to three times the statement at the top
  (-0.023 / +0.044) and about a tenth of the 0.5-0.8 per token that patient turns of 8-13 tokens need. Closed for this set.
- Question phrasing, 2026-11-30 (`experiments/phrasing_study.py`; tuning: doctor-patient test1 31-33, 3,767 tokens;
  CoAuthor tuning sessions 1-6, 2,675 tokens; all seven readers stepped together, about 30 minutes). Evidence for the
  true state, nats per token, on each state's tokens; Viterbi with per-state mean lengths, token accuracy / mean of the
  per-state accuracies. Doctor-patient (doctor / patient evidence):
  P0 current wording +1.69 / +1.68, 0.826 / 0.841; P1 "the last word" +1.27 / +2.21, 0.818 / 0.854; P2 "the last few
  words of the record" +1.79 / +2.04, 0.854 / 0.872; P3 "the words at the very end" +2.09 / +1.62, 0.902 / 0.891;
  P4 "the record stops in the middle" +2.02 / +1.55, 0.869 / 0.861; P5 current wording, neutral names s1/s2 +1.62 /
  +1.63, 0.822 / 0.840; P6 the last 8 tokens quoted after the record +1.98 / +2.02, 0.895 / 0.896. The current wording
  is last or level-last on all three encounters (mean per-state 0.847 / 0.813 / 0.861; P6 0.855 / 0.903 / 0.921).
  Neutral names change nothing, so the state names are not what steers the answer. CoAuthor: every phrasing answers
  "person" throughout (mean per-state 0.500; evidence on the two states equal and opposite, a constant lean).
  Conclusion: on doctor-patient the wording matters by about 5 points of balanced accuracy; quoting the last words
  (P6) helps both speakers, while "the very end" (P3) gains mostly on the doctor. To confirm on unread encounters.
- Question phrasing, confirmation (k11; `experiments/confirm_phrasing.py`, analysis fixed beforehand by the second
  session, sha256 ca5dc0cf...; ACI-Bench train 41-67, 27 encounters never read, 35,095 tokens, 1,203 speaker changes).
  Mean of the two speakers' accuracies (doctor's / patient's) · token accuracy · changes found within 16 · false:
  always "doctor" 0.500 · 0.725; P0 the tool's question 0.735 (0.782 / 0.689) · 0.756 · 262 · 38; P3 "the words at the
  very end" 0.748 (0.860 / 0.635) · 0.799 · 440 · 45; P6 the last 8 tokens quoted 0.764 (0.836 / 0.692) · 0.797 · 559 ·
  57. Primary, P6 against P0: +0.029 [+0.006, +0.052], sign-flip p 0.030, 21 encounters better and 6 worse; doctor's
  tokens +0.054, patient's +0.004 [-0.038, +0.050]; changes found 262 -> 559 (324 gained, 27 lost); false changes 38 ->
  57 (within the 5% tolerance); neither speaker lower: established, an improvement. P6 against P3 +0.017, p 0.003. P3
  against P0 not established, and the patient's tokens fall 0.689 -> 0.635: more "doctor", as guide B did. Not shown: a
  gain on patient turns of 1-8 tokens (0.466 -> 0.502, interval [-0.014, +0.093]; 1-4 tokens 0.35 -> 0.30, 5-8 0.55 ->
  0.65). Evidence for the true speaker, nats per token, doctor's / patient's: P0 +1.43 / +0.79, P6 +1.72 / +0.97. Runs
  whose summed evidence exceeded what the transitions require were labelled 626 of 630 times (P6). On this set the old
  question does not clearly beat always "doctor" on token accuracy (+0.031 [-0.009, +0.065]); P6 does (+0.071).
  Conclusion: the tool now quotes the last 8 tokens and asks "Which option do these most recent words belong to?"
  (`cli.py`, TargetedH2OReader with span_kind "tokens"); README and docs/method.md updated. Short turns remain the gap.
- The tool with the quoted last 8 tokens: demo settled 0.898, live 0.869 (old question 0.882 / 0.841). Speed, one reader,
  400 tokens of a doctor-patient encounter after 20 warm-up tokens (/tmp script, step_fused): 4 states 63 ms per token
  (old question 62), 10 states with one-line descriptions 147 ms (old 147); the README's earlier 111 ms for ten states
  was measured with shorter descriptions.
- A reader of only the last W tokens, alone and combined with the main reader (`experiments/recent_reader.py`, tuning:
  doctor-patient test1 31-33, CoAuthor 1-6, UWB-ATCC tuning 1-40, Subtask C tuning 1-12). Doctor-patient (doctor's /
  patient's tokens right, patient turns of 1-4 tokens right): M6 (the tool) 0.893 / 0.899, 0.24; R8 alone 0.373 /
  0.983, 0.79; product rule M6 x R8 0.794 / 0.939, 0.48. The recent reader sees short patient turns but leans to
  "patient" (mean reading 0.65 against M6's 0.36), and the product trades doctor's tokens for patient's (mean of the
  two 0.896 -> 0.866). Dividing each reader's readings by its own mean reading on the pool (its implied prior, no labels;
  Saerens et al. 2002; the decoder's emission becomes a scaled likelihood as in hybrid HMM decoders, Bourlard & Morgan
  1994; /tmp script, in sample): M6 / lean 0.848 / 0.919; M6 x R8 / leans 0.808 / 0.941, patient turns of 1-8 tokens
  0.55 -> 0.72, mean of the two 0.875. UWB-ATCC: no reader separates controller from pilot (median per-recording AUC of
  the evidence 0.43-0.51; mean of the two 0.47-0.55 with or without leans). Subtask C: every reader answers "model"
  throughout (mean reading 0.86-0.88), but M6's evidence ranks the tokens (per-text AUC 0.693); with the lean divided
  out, mean of the two 0.656 (M6) and 0.669 (M6 x R8), against 0.500. CoAuthor: no ranking (AUC 0.45-0.52).
  Conclusion: a reader's constant lean, not missing evidence, hides what it reads on Subtask C; on UWB-ATCC the
  question reads nothing. Confirmation of the lean division and the combination on unread UWB and Subtask C documents
  next (`experiments/confirm_new_sets.py`, leans frozen from these tuning records).
- Why short turns are missed (CPU, read records: k11's 27 encounters and the tuning encounters test1 31-33). Evidence
  for the true speaker, nats per token, by length of the true run, patient's / doctor's runs: the tool's reader (P6)
  1-4 tokens -0.52 / -1.36, 5-8 +1.58 / -0.34, 9-16 +1.58 / +0.26, 17+ +2.26 / +2.12; every wording tried and the
  recent-words readers have the same shape (the recent-words reader is positive on short patient runs and negative on
  every doctor run, a lean). A reading names who has been talking over the recent stretch, so a turn shorter than about
  8 tokens reads as its surroundings, for either speaker; no decoder recovers evidence of the wrong sign. Checked on
  k11's records: taking each reading 2-12 tokens later does not turn the sign on 1-4-token patient turns (-0.20 at
  best); a two-geometric turn-length mixture per state, fitted on train 1-40, instead of one mean length, changes
  nothing (mean of the two 0.764 -> 0.766, short patient turns 0.30 -> 0.29). Using the reading 2 tokens later raises
  the mean of the two to 0.783 (the readings trail by about two tokens) but leaves short turns where they were. Next:
  a second reader asking whether the speaker changed at a marked word (`experiments/change_reader.py`), decoded as
  evidence on the transition.
- The two new token-level sets, confirmation (k12; `experiments/confirm_new_sets.py`, analysis fixed beforehand by the
  second session, sha256 dcf84b16...; leans frozen from tuning records, sha256 5ce9ca50...). UWB-ATCC recordings 40-239
  (200, 15,561 tokens, 617 speaker changes) and Subtask C test texts 0-59 (60, 18,132 tokens, one change each). Mean of
  the two states' accuracies (state 0 / state 1) · token accuracy · changes found within 16 · predicted changes:
  UWB, always "controller" 0.500 · 0.520: (A) the tool 0.527 (0.882 / 0.172) · 0.541 · 106 · 126; (B) lean divided
  out 0.506 (0.558 / 0.454) · 0.508 · 196 · 252; (C) (B) plus the last-8-tokens reader 0.526 · 0.528 · 254 · 349.
  Subtask C, always "model" 0.500 · 0.670: (A) 0.506 (0.011 / 1.000) · 0.674 · 1 · 2; (B) 0.655 (0.384 / 0.925) · 0.747 ·
  14 · 46; (C) 0.609 · 0.667 · 20 · 95. Primary, (B) against (A), Holm over two: Subtask C +0.149 [+0.095, +0.209], p
  0.0001, 39 texts better and 5 worse, an improvement; UWB -0.021 [-0.039, -0.003], p 0.046, worse. Ranking within a
  document (AUC): UWB M6 0.485 (not above chance), Subtask C M6 0.697. Subtask C placement of the change, error in
  words: (A) 81.5 (as always "model"), (B) 63.0 (published systems trained on the task's labels: 15.68-21.54, context
  only). Conclusion: the tool does not tell controller from pilot inside a recording (its 0.527 comes from pooling
  recordings, not from ranking inside one). On Subtask C it reads authorship weakly once its lean toward "model" is
  divided out, labelling tokens better but placing the change poorly. Dividing out the lean helps on one set and hurts
  on the other, so the tool does not adopt it.
- A change reader (`experiments/change_reader.py`, tuning: doctor-patient test1 31-33, UWB tuning 1-40): the last 8
  tokens quoted with a mark "|" before the newest token (C0) or 3 tokens back (C3), "Does a different person start
  speaking at the mark | ?", decoded with the tool's reader as evidence on the transition into the marked token (an
  arc-emission HMM; the yes/no reading divided by its mean, no labels). Doctor-patient: log-odds of "yes" at true
  changes -1.68 against -2.21 elsewhere (AUC 0.763, C0); decoded with the tool's reader, mean of the two 0.896 ->
  0.900, runs of 1-8 tokens 0.46 -> 0.46. UWB: AUC 0.489 / 0.554, nothing. Conclusion: the change question carries
  about half a nat at a change, too little to move the decode.
- Is it the model? (`experiments/capacity_probe.py`, the tool's prompt at sampled positions of test1 31-38, read; one
  full pass per position; evidence for patient by true speaker and run length, AUC patient against doctor):
  H2O-Lightning-4B 1-4 tokens AUC 0.30, 5-8 0.51, 17+ 0.93; Qwen3.5-4B (its base, an instruction model) 0.32 / 0.47 /
  0.94. The decision tuning does not cause the inversion on short runs. Qwen3.5-9B next.
- Capacity probe, continued (`experiments/capacity_probe.py`; positions in test1 31-38, read; AUC patient against doctor
  positions by length of the true run, 1-4 / 5-8 / 17+ tokens). On 120 common positions: H2O-Lightning-4B 0.24 / 0.44 /
  0.98, Qwen3.5-4B 0.31 / 0.51 / 0.96, Qwen3.5-9B (bf16, part on the CPU) 0.32 / 0.55 / 0.97. Questions pointing at the
  newest word, H2O-Lightning-4B, 353 positions: the tool's 0.30 / 0.51 / 0.93; a mark "|" before the newest token, "Who
  is speaking at the word after the mark | ?" 0.33 / 0.63 / 0.94; before the newest two 0.36 / 0.67 / 0.93; with "The
  record is a conversation written out with no speaker labels" 0.40 / 0.61 / 0.93; the mark with 3 later tokens shown
  0.34 / 0.71 / 0.92. Pointing at the word helps on turns of 5-8 tokens (0.51 -> 0.63-0.71) and not on turns of 1-4,
  which every model and question reads as the speaker around them (a "yes" after "does that hurt", an "okay" after
  the doctor's explanation). Neither model size up to 9B nor the decision tuning causes it.
- Air-traffic radio, descriptions and where the evidence sits (`experiments/uwb_descriptions.py`, UWB tuning 1-40,
  read). Descriptions: D0 the loader's (actions), D1 the callsign convention (a controller starts with the aircraft's
  callsign, a pilot ends with it), D2 D1 plus each side's typical phrases. AUC within recordings 0.467 / 0.478 / 0.498;
  mean of the two speakers' accuracies, lean divided out, 0.493 / 0.520 / 0.506: no description makes the per-token
  readings separate the speakers. On transmissions of 8+ tokens, the reading at the transmission's last token
  separates them (AUC pilot against controller 0.661 / 0.769 / 0.805), the reading at its 8th token points the wrong
  way (0.321 / 0.346 / 0.351): a readback looks like an instruction until the closing callsign, and a controller's
  opening callsign looks like a pilot's ending. The evidence arrives at the end of a transmission, about the whole of
  it. A segmental decode scoring each segment by the reading at its last token (/tmp script, geometric durations,
  segments up to 80 tokens): UWB 0.541 (D0), 0.512 (D2); doctor-patient tuning 0.523 against 0.884 per token: letting
  the decoder pick which reading counts for a segment rewards ends placed at favourable readings. Not pursued.
