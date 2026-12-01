# Test suite for zero-shot stream state labelling — v4 (final)

Tool: this repository (docs/HANDOFF.md, src/head_of_state/reader.py). Model: Qwen3.5-4B, max_ctx 8192, keep_ctx 2048.
Reviewed in three rounds before adoption; round 3 verdict: ready to build.
Owner decisions: D1, typical segment length declared per stream; D2, unit-to-judge wording supplied per stream.

## Build order
0. HANDOFF tasks 1-4: the tool has never run on a real model.
1. S3 PubMed RCT: no offsets, no long streams; exposes prompt and letter-token faults in minutes.
2. S1 + S2 WikiSection controlled and null streams.
3. S8 notebooks, S5 ACI-Bench, S6 Supreme Court, then the rest.

## Harness (all sets)
- H1 Offset-based gold. Tokenise each whole stream once with `return_offsets_mapping`; assign gold from spans. WikiSection offsets are characters; PDNC and `ast` offsets are bytes. Any text edit (S11 quote stripping, H2 tag removal) is applied before spans are computed. `reader.build_stream` is not used: it strips segments and joins with one space.
- H2 Dialogue formatting. Speaker tags removed; turns separated by a single newline in every dialogue set.
- H3 Settings.
  - Frozen across all sets: stride, rotations, persist, prior-power, max_ctx, keep_ctx, η, and the fixed question frame.
  - Per-stream inputs, and only these: state descriptions, declared segment length (D1), unit wording (D2).
  - Declared length: one value per set, fixed in the table below before any run, from dataset documentation or a non-evaluated split; never from the evaluated stream's own gold.
  - η is swept on tuning data only: PubMed 20k dev, and an S1 slice built from articles not used in reported S1 streams.
- H4 Unit wording (D2). Supplied per stream; must not name or imply any state; must be no longer than the set's typical shortest segment. Implemented by overriding `_question` in a subclass; the default reproduces the current `reader.QUESTION_HEAD`, so `tests/test_reader.py` still passes.
- H5 Seam control. Log actual re-anchor positions (subclass wrapping `_reanchor`). Run each S1 seam stream twice, the second time with the first N tokens of the opening segment dropped, so the same switch is scored near and far from a seam.
- H6 Save every reading's probabilities; run raw argmax, persist, and the sticky forward filter offline on the same readings (HANDOFF Q2).
- H7 Scorer fix. `score()` counts a true switch as found when the committed state equals the new gold state anywhere in the segment, with no commit event. On gold A-B-A a tool that never leaves A scores one switch found with delay 0, and that credit cancels a real false switch (verified with a scratch script). Fix: match each commit event to a true switch (same target state, inside that segment); unmatched commits are spurious; delay only from matched commits. Applied 2026-11-25; regression cases in `tests/test_reader.py` (5b).
- H8 Measure tokens/s on the first stream; size every set from it.

## Pre-registration (fixed before any run)
Lengths marked "measure" are taken from the named non-evaluated split before the first scored run and written here; they are not changed afterwards.

| Set | Declared segment length | Unit wording |
|---|---|---|
| S1, S2, S4 | 190.5 tokens (median merged-section length, WikiSection en_disease validation split as the S1 tuning articles, 260 documents, 1,238 segments, Qwen3.5-4B tokenizer; `eval/wikisection.py measure`, 2026-11-25) (one value for all S1 length conditions and S2) | "the last few sentences" |
| S3 | 30 tokens (median sentence length, PubMed 20k RCT dev, 30,212 sentences, Qwen3.5-4B tokenizer; `eval/s3_pubmed.py measure`, 2026-11-25) | "the last sentence" |
| S5 | 12 tokens (median turn length, ACI-Bench train, 3,735 turns, H2O-Lightning-4B tokenizer; 2026-11-25) | "the last turn" |
| S6 | measure: median turn length, one held-out year | "the last turn" |
| S7 | measure: median message length, oasst1 validation | "the last message" |
| S8 | measure: median cell length, held-out notebooks | "the last few lines" |
| S9 | measure: median span length, held-out files | "the last few lines" |
| S10 | measure: median solution length, held-out tasks | "the last few lines" |
| S11 | measure: median narration/quote span, one held-out novel | "the last sentence" |
| S12 | measure: median human-prefix length, SemEval 8C train | "the last few sentences" |

Frozen settings (H3), revised 2026-11-25: a reading at every token, 1 option ordering, persist 3, prior-power 0, max_ctx 8192, keep_ctx 2048, forward filter with eta = 1 (persist 3 reported alongside); model H2O-Lightning-4B. Question frame unchanged. Reading every 8th token (stride 8, persist 1) was the earlier frozen setting; it is kept as an optional experiment (`--stride`, `--refine`), and its scored results are in docs/LOG.md.

Held-out samples (designated 2026-11-25, before their runs): the default model (H2O-Lightning-4B) and the revised frozen settings were chosen after the first test samples (PubMed test abstracts 1-30, the first 10 two-speaker ACI-Bench encounters, the seed-0 null streams) had been seen, so those samples are no longer held out for them. Confirmation uses new samples: PubMed 20k RCT test abstracts 31-60 (seed-0 order), ACI-Bench clinicalnlp_taskB_test1 two-speaker encounters 11-20, and 2 null streams built with seed 1 (`experiments/scored_heldout.py`). Headline decoder: forward filter with eta = 1 at the declared length; persist 3 and the filter at 0.25x and 4x the declared length reported alongside.

Judging (revised 2026-11-25, before the held-out samples are scored): the output is judged on its settled labels, the best path from Viterbi over all readings of the stream, with each reading treated as evidence for the state d tokens earlier, d = round(0.2 x declared segment length) (PubMed 6, ACI-Bench 2, null streams 38); token accuracy, boundary F1 within 8 and 16 tokens and spurious switches come from those labels. Time to notice, the tokens from a true switch to the first reading at which the online decision (max-product forward pass, no lookahead) shows the new state, is reported alongside and is not counted as error: a stream read left to right cannot know what comes next.

Judging revised 2026-11-26 (after the joined-document runs): settled labels are the Viterbi path over the readings where they were taken, with no shift. Moving readings 0.2 x the declared length earlier placed switches about 48 tokens early on segments of about 270 tokens, because how far a reading runs behind the text depends on how much new text the model needs, not on the segment length. Confirmed on new streams (seed 2) before adoption; results judged under the earlier rule are kept as they were reported.

Targeted question, held-out check (declared 2026-11-26, before the run): ACI-Bench clinicalnlp_taskB_test1 two-speaker encounters 21-30, the current question against R2 (the current line as its own part of the record, a direct question, neutral option names), both read every 4th token by H2O-Lightning-4B and judged on settled labels (`experiments/ask_heldout.py`).

Conversations without line breaks (declared 2026-11-26, before the run): in the ACI-Bench streams each turn is one line, so every switch falls on a line break and the task reduces to classifying lines. To test segmentation, ACI-Bench clinicalnlp_taskB_test1 two-speaker encounters 31-38 are joined into continuous text (turns separated by one space) and read with the current question; the same encounters with line breaks are the comparison. H2O-Lightning-4B, a reading every 4th token, settled labels (`experiments/aci_unsegmented.py`).

Joined labelled documents, HANDOFF task 5 (declared 2026-11-26, before the run): three unrelated state lists, AG News test (world / sports / business / science and technology), WikiSection en_disease train sections (the merged labels) and IMDB test reviews of at most 300 tokens (positive / negative). Segments of one or more same-label documents, sizes drawn from 64/128/256/512 tokens, consecutive segments in different states, joined with single spaces; 3 streams of about 2,000 tokens per list, seed 0. Declared segment length: the median segment length of 10 streams built with seed 1 (AG News 270, WikiSection 441, IMDB 274 tokens). Unit: "the last few sentences". Frozen settings (every token, 1 ordering), settled labels with time to notice, reported beside the accuracy of always answering the most common state (`experiments/joined_documents.py`).

Joined labelled documents, confirmation (declared 2026-11-26, before the run): the same three lists and construction, 3 new streams per list built with seed 2 (documents not used in the seed-0 streams), judged on settled labels with no reading shift (readings used where they were taken), the rule chosen after the seed-0 streams; the pre-registered 0.2 x length shift is reported alongside (`experiments/joined_documents.py run --seed 2`).

Joined labelled documents, targeted question (declared 2026-11-26, before the run): tuning comparison on the seed-0 streams, the current question against the current sentence as its own part of the record with a direct question and neutral option names, every token, settled labels without shift. If it is better on the tuning streams, it is confirmed on 3 new streams per list (seed 3, documents not in the seed-0 streams) before any change of default.

Reading weight eta (declared 2026-11-26, before scoring the confirmation streams with it): each reading's probabilities raised to eta = 1/8 before decoding (the per-frame scale used for correlated frame posteriors in hybrid neural-network/HMM speech recognisers), chosen on the seed-0 joined-document streams from 1, 1/2, 1/4, 1/8, 1/16. Checked on the saved seed-2 readings, every token, settled labels and time to notice, against eta = 1 (`experiments/joined_eta.py`).

Evidence recovered from readings (declared 2026-11-26, before scoring the confirmation streams with it): each reading is a running estimate given all text so far, so the evidence of the tokens since the previous reading is recovered as reading_t / (reading_{t-1} A_m), where A_m is a sticky chain with switch probability 1/20 per token (the readings' own rate of change, one value for the model, chosen from 10 / 20 / 50 on the seed-0 joined-document streams); Viterbi then decodes that evidence with the declared segment length (`head_of_state.settle.reading_evidence`). Scored on the saved seed-2 joined-document readings and the held-out PubMed abstracts 31-60 and null streams (seed 1), against the current settled labels (`experiments/joined_evidence.py`).

Emissions derived from the readings, transitions estimated from them (declared 2026-11-26, before scoring the sets below with it): readings are running estimates P(state | text so far); the transition table is estimated from the readings alone by the filtered form of the Baum-Welch transition update, started at stay 0.9; the evidence of each token is reading_t / (reading_{t-1} A); forward-backward gives each token's probabilities and the likeliest state is the label (`head_of_state.settle.smoothed_estimated`). No setting chosen against labels. Scored on the seed-2 joined-document streams, held-out PubMed abstracts 31-60 and the seed-1 single-state streams, against the current settled labels; the start value 0.5 / 0.9 / 0.99 reported alongside (`experiments/estimated_transitions.py`).

Autoregressive HMM over the readings (declared 2026-11-26, before scoring): observation o_t = centred log-ratios of the reading (log r_t minus its mean over options); emission o_t = c_k + phi * o_{t-1} + Gaussian noise (switching intercept, autoregression of order 1, phi and the noise variance per coordinate, shared by states); transition table, c, phi and noise learned per stream by EM with no labels; c_k started at the log-ratios of a reading of 0.9 on option k, the transition table started from the declared segment length; settled labels = likeliest state per token from forward-backward. Scored on the seed-0 and seed-2 joined-document streams, held-out PubMed abstracts 31-60 and the seed-1 single-state streams, against the current settled labels (`experiments/ar_hmm.py`).

Windowed likelihood emissions (HANDOFF Q3 extended, added 2026-11-25): W = 0.0625 x declared segment length (S3: 2 tokens, S1: 12 tokens), hop W/2, sticky forward filter with eta = 1 and switch probability 1/L. Chosen before scored runs by mean committed accuracy over the tuning sets (first 10 PubMed 20k RCT dev abstracts; 2 WikiSection en_disease validation streams), from 0.0625 / 0.125 / 0.25 / 0.5 / 1 / 2 x and no window (`eval/exp_window.py`). The same W applies to the windowed question method (experiment E).

## Sets

### Lag, seam, null rate (HANDOFF Q1, Q3; task 6)
S1 WikiSection en_disease controlled concatenations (CC BY-SA 3.0, 3,590 articles; `text` excludes headings).
- Labels merged into 10 groups: symptom; cause (cause, risk, genetics, infection); diagnosis (diagnosis, tomography, classification); prevention (prevention, screening); treatment (treatment, management, medication, surgery); mechanism (mechanism, pathology, pathophysiology); epidemiology (epidemiology, geography); history (history, etymology); prognosis (prognosis, complication); society and research (culture, research). Documents with fauna or other are dropped. Count class frequencies before freezing the groups.
- Adjacent sections with the same merged label are fused in the gold.
- Previous-segment length 50 / 200 / 800 / 3000 tokens, topic pair fixed. 3000-token segments join same-label sections from several articles (a disease change inside a segment); same join pattern across conditions. After the first re-anchor the model sees at most 2048 stream tokens, so the 3000 condition exists only before the first seam.
- Seam streams 15k+ tokens, switches from 500 tokens before to 500 after a re-anchor point (with H5).
- Also used for: HANDOFF Q3 (log-likelihood gap vs distance from prefix); knob sweep (task 6, with S3 dev); K sweep on a fixed stream with unused in-domain labels as distractors (3, 6, 10), plus 26 reported separately as "with out-of-domain distractors" (en_city labels).
S2 Null streams: long single-label streams with S1's declared length; false switches per 1k tokens.

### Decoder comparison on natural structure (HANDOFF Q2)
S3 PubMed 20k RCT, 5 labels, short ordered segments. Dev split is tuning data. Underlying abstracts carry no stated licence; research use. Knob sweep also runs on the dev split.
S4 WikiSection en_disease natural documents, S1's label mapping.

### Speakers / roles
S5 ACI-Bench doctor/patient (CC BY 4.0): virtassist, `*_virtscribe_humantrans`, `*_aci_asrcorr`, up to 207 encounters (about 52-58 turns and about 1,300 tokens each; never reaches the seam). Spot-check `asrcorr` for swapped tags.
S6 Supreme Court oral arguments (ConvoKit `supreme-YYYY`, source Oyez): justice / petitioner's advocate / respondent's advocate. Corpus licence not stated; confirm before publishing. Token-count one transcript to confirm seam crossing.
S7 OpenAssistant oasst1 (Apache-2.0): user vs assistant, many short streams. Last in order.

### Code
S8 codeparrot/github-jupyter-parsed (59k notebooks, 295 MB, per-row repo licence): explanatory prose vs Python code by cell. Check one row for cell order.
S9 Python files, spans from `ast` + `tokenize`: docstring/comment / imports+signature / body / test assertions. Syntactic ceiling.
S10 Rosetta Code (GFDL): one task in several languages concatenated; states = languages. Sanity case.

### Dominant state
S11 PDNC novels (CC BY 4.0): narration vs quoted speech. Quote marks stripped before spans are computed. Crosses the seam many times.

### Negative control
S12 SemEval-2024 8C small sample: expected near chance. Licence unverified (task repo returned HTTP 451).

## Out of scope
HANDOFF Q4 (detector directions) needs Llama-3.1-8B neuron descriptions.
Dropped after review: AMI roles, Friends, Code4ML, DistilKaggle, legal rhetorical roles, MultiWOZ, LinCE.

## Report per set
- Accuracy raw and committed; matched switches / true switches; mean delay over matched switches; spurious commits per 1k tokens; tokens/s.
- The set's declared length and unit wording.
- Forward-filter results at the declared length ×0.25 and ×4 (sensitivity to D1).
- S1: delay broken out by previous-segment length.
- Optional: one common neutral wording on a small subsample of each set, to separate wording from dataset.

Combined readouts, confirmation (declared 2026-11-27, before any of these documents was read): the 12 seed-3 news
streams of `experiments/news_confirm.py` and PubMed 20k RCT test abstracts 61-100 (seed-0 order; 1-60 used before).
H2O-Lightning-4B; the question readout with the frozen settings (unit "the last few sentences", "the last sentence" for
PubMed) and one cache per state (the owner's opening). Decodes, Viterbi with the declared length (news 270, PubMed 30):
(1) the question readout's log readings; (2) the same counted fractionally, the weight from the stream's own
autocorrelation (`tied_target_hmm.fit`); (3) (2) plus the cache log-likelihoods. Comparisons: (a) 2 against 1, (b) 3
against 2; token accuracy paired by document and by gold segment, false switches per 1,000 tokens, switches placed
within 16 tokens (`experiments/confirm_combined.py`; a second session fixes its analysis script before the run).
Its analysis, fixed by the second session before any confirmation record was decoded
(`/tmp/hos-stats/k3_confirm_combined.py`, sha256 starting 0f87f45726f8d186; scratch, not in the repo): primary family of
four two-sided tests, Holm-corrected at 5%: per set, (a) false switches, decode 2 against 1, and (b) token accuracy,
decode 3 against 2, each a sign-flip test on per-document differences (exact up to 16 documents, else 20,000 random
patterns, seed 0); 95% intervals by resampling documents. Pre-stated reading, not tested: for (a), "the fractional
count costs no accuracy" is supported on a set when the lower end of the by-document interval of (2 minus 1) is above
-0.02. Secondary, reported only: the same by gold segment, switches placed (McNemar), false switches for (b), and (b)
with the cache columns rotated between states.

Sentence-placed switches and sentence-start switches, confirmation (declared 2026-11-27, before any of these documents
was read): 12 news streams of about 1,000 tokens built with seed 4 from AG News test articles in none of the seed-0, 2
and 3 streams, and PubMed test abstracts 101-140 (seed-0 order; 1-100 used before). H2O-Lightning-4B; the question
readout with the frozen settings and the current-sentence readout of `joined_documents.py`. Decodes: (1) Viterbi with
the declared length (news 270, PubMed 30); (2) (1)'s switches each moved back to where the current-sentence readout
first favoured the new state over the old, no further than 128 tokens; (3) Viterbi with switches only into a token
after ". ! ?" or a line break; (4) (3) then (2), landing on a sentence start. Comparisons: (a) 2 against 1, (b) 3
against 1; secondary 4 against 1. Token accuracy paired by document and by gold segment; switches placed within 16
tokens; false switches per 1,000 tokens (`experiments/confirm_sentence.py`).
Its analysis, fixed by the second session before any record was read (`/tmp/hos-stats/k4_confirm_sentence.py`, sha256
starting ee930368976b5533; scratch, not in the repo): four two-sided tests, Holm-corrected at 5% — per set, token
accuracy of 2 against 1 and of 3 against 1, sign-flip on per-document differences, 95% intervals by resampling
documents. Pre-stated guards read with each: the variant places at least as many true switches within 16 tokens as
decode 1 (G1) and has no more false switches per 1,000 tokens (G2); a variant is an improvement on a set only if its
accuracy test is established and both guards hold, and a trade otherwise. Secondary: 4 against 1, by gold segment,
placed and false-switch tests, predicted switch counts.

Fresh readers at sentence starts, confirmation (declared 2026-11-28, before any of these documents was read): 12 news
streams of about 1,000 tokens built with seed 5 from AG News test articles in none of the seed-0, 2, 3 and 4 streams
(13,896 tokens, 38 switches), and PubMed test abstracts 141-180 (seed-0 order; 1-140 used before; 17,274 tokens, 134
switches). H2O-Lightning-4B, frozen settings. Readouts: the question readout over the whole stream (main reader); fresh
question readers started at each of the last 3 sentence starts with nothing before them; the current-sentence readout of
`confirm_sentence.py`. Decodes: (1) Viterbi with the declared length (news 270, PubMed 30) on the main reader; (2)
Viterbi over (segment start, state), a switch only at a sentence start, a segment's emission the reading of the reader
started at its start while that reader is alive and the main reader's after; (3) (2) then sentence-placed; (4) (1) then
sentence-placed, for reference. Comparisons: (a) 3 against 1, (b) 2 against 1; secondary 4 against 1. Chosen on the
tuning streams (news seeds 0 and 2, WikiSection seed 0), where (3) was best on all three (`experiments/confirm_fresh.py`;
a second session fixes its analysis script before the run).
Its analysis, fixed by the second session before any record was read (`/tmp/hos-stats/k5_confirm_fresh.py`, sha256
starting 89b6b2c1200ddae6; scratch, not in the repo): four two-sided tests, Holm-corrected at 5%: per set, token accuracy
of 3 against 1 and of 2 against 1, sign-flip on per-document differences, 95% intervals by resampling documents; a set is
analysed only with all its documents (12 news, 40 PubMed). Guards with a tolerance of m = max(1, round(0.05 x true
switches in the set)), 2 on news and 7 on PubMed: G1, the variant places at least decode 1's count minus m true
switches within 16 tokens; G2, it has at most decode 1's count plus m false switches. A variant is an improvement on a
set only if its accuracy test is established and both guards hold, a trade otherwise; the zero-tolerance guards of the
sentence confirmation are reported beside them. Pre-stated reading, outside the family: decode 4 is already confirmed
against decode 1, so (a) alone cannot show that the fresh readers add anything; "the fresh readers add to the confirmed
decode" is supported on a set only when the by-document interval of 3 minus 4 lies above zero. News and PubMed results
are not pooled: on PubMed's one-sentence segments decode 2 is close to classifying sentences from the last 1-3 sentences.
Secondary: 4 against 1, by gold segment, placed and false-switch tests, the share of gold segments whose majority label
is right.

Controls from arXiv 2611.28529, shuffled text and a decoy sentence (declared 2026-11-28, before the run; tuning
sources, not a confirmation): the six seed-0 news and disease-section streams with their words in random order (seed
0), and the three seed-0 news streams with one IMDB test-review sentence inserted at the sentence boundary nearest
the middle of every segment of at least 128 tokens (17 decoys). H2O-Lightning-4B, the frozen question readout and the
current-sentence readout; decodes (1) Viterbi with the declared length and (4) (1) then sentence-placed. Counted:
decoded switches per 1,000 tokens and the share of readings above 0.9 on the shuffled streams; decoded switches that
start within the decoy or the 16 tokens after it, per decoy (`experiments/controls.py`; the counting script is fixed
by the second session before the records are read).
Its counting script, fixed by the second session before any control record existed (`/tmp/hos-stats/k6_controls.py`,
sha256 starting 96d6fba469b0cd74): the declared counts, plus (1) the same six streams unshuffled as the reference
(switches, false switches, share of readings above 0.9); (2) definitions, not tests: "holds no confident state" when
the share above 0.9 on shuffled text is under half its share unshuffled, "few switches" when decode 1's switches per
1,000 on shuffled text are no more than its false switches per 1,000 unshuffled; (3) per decoy, the unchanged stream's
decode over the same window: a decoy flipped the state when decode 4 switches in its window and does not in the
unchanged stream's, counted with an exact binomial interval; windows holding a true switch are listed and left out.

Fresh and main readers combined, confirmation (declared 2026-11-28, before any of these documents was read; chosen on
the tuning streams and on the read documents of the fresh-reader confirmation): four sets. News: 24 streams of about
1,000 tokens built with seed 6 from AG News test articles in none of the seed-0, 2, 3, 4 and 5 streams (28,338
tokens, 79 switches; different documents, long segments). PubMed: test abstracts 181-260 (seed-0 order; 34,058
tokens, 259 switches; one document, short segments). Articles: the 12 WikiSection en_disease test articles of the
`stated_sets.py` confirmation sample, whole (22,038 tokens, 55 switches; one document, long segments). Donor: test
abstracts 261-300 with each sentence replaced by a same-label sentence from another abstract (301 on, seed 0; 17,043
tokens, 127 switches; the segment structure of real abstracts, every sentence from a different document). Declared
lengths 270 / 30 / 184 / 30. H2O-Lightning-4B, frozen settings; the main reader, fresh readers at the last 3 sentence
starts, the current-sentence readout. Decodes, all but (1) sentence-placed: (1) Viterbi; (4) (1) placed, the
reference; (5) the (segment start, state) decoder on the main reader alone; (6) the same decoder with a new segment's
emission, while its fresh reader lives, the normalised geometric mean of the fresh and main readings (product rule,
Kirchhoff & Bilmes 1999, eq. 1; no parameter); (7) the fresh reading alone. Primary: (6) against (4) on each set.
Pre-stated readings outside the family: (5) against (4), and (6) against (5) (do the fresh readers add; little power
on PubMed at this size, so a miss there does not show they add nothing). Readings by kind of start on every set: the
main and fresh readers' probability of the new state after a true switch, and the fresh reader's deficit at sentence
starts with no switch (`experiments/confirm_mix.py`; a second session fixes the analysis before the run).
Its analysis, fixed by the second session before any record existed (`/tmp/hos-stats/k7_confirm_mix.py`, sha256
starting 2dcd14e91b073ce9; the decode code pinned as git blobs: confirm_mix.py f0433266, restart_segmental.py a81c0ce7,
confirm_sentence.py 5a3a3add, settle.py 0ec37606, decoders.py 5fdc4191): the primary family as declared, sign-flip
per set, Holm at 5% across the four; guards against (4) with tolerance m = max(1, round(0.05 x true switches)), an
improvement only if established and both guards hold. Readings, each supported only when its by-document interval
excludes zero on the stated side: (5) minus (4); (6) minus (5); four predictions from the read documents (news,
fresh minus main after a switch, above zero; PubMed methods -> results above zero; results -> conclusions below zero;
every set, starts with no switch, tokens 0-7, below zero); the confound pattern of (7) minus (5) over the four sets
(above zero on news and donor only: the earlier text being another document; on news and articles only: long
segments); and the main reader on results -> conclusions, donor minus PubMed (below zero: recognising conclusions
needs the same study; above -0.10 throughout: the order of sections is enough). Expected beforehand from the read
news documents: the product rule has more false switches than (4) there, so an established gain on news may be a
trade.

Implementation equivalence for the combined confirmation (fixed 2026-11-29 by the second session before its records
existed; `/tmp/hos-stats/k8_impl_check.py`, sha256 starting f5788b16404e3f1c): the records of `experiments/impl_check.py`
(two one-by-one articles and ten PubMed abstracts with a results -> conclusions switch, re-read batched) against their
one-by-one records. Equivalent for this confirmation only if decodes 4 and 6 give the same label on at least 98% of
tokens on each set, and the main reader's mean probability of the new state on tokens 8-31 after results ->
conclusions differs by less than 0.02. Otherwise the donor-against-PubMed reading is reported as unreadable, and the
donor and articles results as holding for the batched readers.

The faster two-reader method, confirmation (declared 2026-11-29, before any of these documents was read; chosen on
tuning streams and read documents): three sets. News: 12 streams of about 1,000 tokens built with seed 7 from AG News
test articles in none of the seed-0, 2, 3, 4, 5 and 6 streams (14,931 tokens, 44 switches). PubMed: 40 test abstracts
of the seed-0 shuffle after position 300 that gave no sentence to the donor set, in shuffle order (17,000 tokens, 129
switches). Cut: 12 streams built with seed 8 from articles in none of the above, each cut to a run of whole words
from a random word of its first half to a random word of its second half (14,288 tokens, 36 switches, 6 of them at a
sentence start). H2O-Lightning-4B, frozen settings; the old default's two readers (question readout, current-sentence
reader) and the faster method's two (descriptions before the record, letters and names after the question) stepped
together, one batched pass per token. Decodes: (A) old default, Viterbi with the declared length then switches moved
earlier by the current-sentence reading; (B) the same on the faster method's readers; (C) the faster method with the
lag-aware decoder in place of Viterbi (rise fitted on its tuning readings). Primary: (B) against (A) on each set.
Pre-stated reading outside the family: (C) against (B). Declared lengths 270 / 30 / 270 (`experiments/confirm_fast.py`;
a second session fixes the analysis before the run).
Its analysis, fixed by the second session after the run had started and before any record was opened
(`/tmp/hos-stats/k9_confirm_fast.py`, sha256 starting 46081a451b55878a; decode code pinned as git blobs: confirm_fast.py
3e94da3c, lag_viterbi.py 24f3edaa, refine.py 9641a8cd, settle.py 0ec37606, catalogue_question.py 7e31ac1c): (B) against
(A) per set, sign-flip on per-document differences, Holm at 5% across three; guards with the 5% tolerance (m = 2 / 6 /
2); (C) minus (B) supported only when its interval lies above zero. Detectable at these sizes (80% power, p <= 0.05):
about 3 points on PubMed, 4.6-6.4 on news and cut, so on news and cut "not established" is the likely outcome for a
gain of the tuning size and is not to be read as "no difference". A second reading: "no worse than the old default by
more than 2 points", supported on a set when the lower end of (B) minus (A)'s by-document interval is above -0.020.
Not measurable: either method's speed alone (all four readers were stepped together).

Owner's rulings on test sets (2026-11-30, typed to the second session): test sets must have state changes that can
fall at any token; sets whose changes sit at sentence, line or section boundaries do not qualify (PubMed RCT sentences,
the joined news articles, WikiSection sections, AMI agenda items, WikiSection en_city). Test cases are not chosen by
what the tool can do: short runs are a requirement it does not yet meet, not a reason to drop a set ("It's not that it
shouldn't be able to handle short runs"). The sentence-based results above were confirmed on sets that no longer
qualify and need re-testing on token-level sets.

Instructions in the cached prompt, confirmation (declared 2026-11-30, before any of these documents was read): the 19
two-speaker encounters of the ACI-Bench valid split, turns joined with one space (never read by any run). H2O-Lightning-4B,
H2OReader with the frozen settings and unit "the last few words", a reading at every token, two readers stepped
together: (N) no guide; (G) guide B of `experiments/guide_variants.py` before the record. Decoded with Viterbi and the
per-state mean run lengths measured on ACI train 1-40 (doctor 32.6, patient 13.4 tokens). Primary: (G) against (N),
token accuracy by encounter, sign-flip; guards on changes found and false changes with the 5% tolerance. Readings: both
against always "doctor"; changes found by run length. Chosen on the 8 test1 encounters 31-38 (0.785 -> 0.829)
(19 encounters, 23,969 tokens, 925 speaker changes; `experiments/confirm_guide.py`; a second session fixes the analysis
before any record is read).
Its analysis, fixed by the second session before any record was read (`analysis/registered/k10_confirm_guide.py`, sha256
as fixed starting 67c72d766e9df174; the repository copy differs only in its import paths, line 56): (G) against (N), one two-sided sign-flip test at 5% on per-encounter differences,
guards with m = 46; R1 each arm against always "doctor"; R2 by true run length per speaker; R3, stated before the data
because on tuning the guide's gain was mostly a shift toward "doctor" (doctor's tokens 0.799 -> 0.882, patient's 0.746
-> 0.684; short patient runs worse): "the gain is more than a shift toward the commoner speaker", supported only when
the by-encounter interval of (G) minus (N) in the mean of the two speakers' accuracies lies above zero; if the primary is
established and R3 is not, the result is reported as more tokens right by answering "doctor" more often.

Question phrasing, confirmation (declared 2026-11-30, before any of these documents was read): ACI-Bench train
encounters 41-67 (27 two-speaker encounters, turns joined with one space, 35,095 tokens; the per-state lengths come from
train 1-40). H2O-Lightning-4B, frozen settings, three readers stepped together: P0 the tool's question ("Judge only the
last few words"); P3 "Which option applies to the words at the very end of the record?"; P6 the last 8 tokens quoted
after the record, "Which option do these most recent words belong to?". Chosen on test1 31-33 (`experiments/
phrasing_study.py`). Its analysis, fixed by the second session before any record was read
(`analysis/registered/k11_confirm_phrasing.py`, sha256 ca5dc0cfb0ec476a; the repository copy is byte-identical):
primary P6 against P0 on the mean of the two speakers' accuracies, one two-sided sign-flip test at 5% by encounter;
guards G1, G2 (5% tolerance) and GS (neither speaker more than 0.010 lower); R1 against always "doctor"; R2 by run
length; R4 short patient runs (1-8 tokens); R5 P6 against P3. Result: established, an improvement (docs/LOG.md).

Two new token-level sets, confirmation (declared 2026-11-30, before any of these documents was read): UWB-ATCC
recordings 40-239 (controller / pilot per word) and SemEval-2024 Task 8 Subtask C test texts 0-59 of the seed-0 shuffle
(person / model per word). Readers: the tool's (M6) and a reader of only the last 8 tokens (R8); leans (each reader's
mean reading on the tuning records, no labels) frozen beforehand. Decodes: (A) M6; (B) M6 with its lean divided out;
(C) (B) plus R8 with its lean divided out. Analysis fixed by the second session before any record was read
(`analysis/registered/k12_confirm_new_sets.py`, sha256 dcf84b168cb3734c; byte-identical copy): primary (B) against (A)
on the mean of the two states' accuracies per set, Holm over two; guards on changes found and false changes; readings
R0, R1, R5, R6 (AUC within documents), R7 (Subtask C error in words). Result in docs/LOG.md.
