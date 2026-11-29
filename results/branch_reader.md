Seed-0 tuning streams. Cells: token accuracy · switches placed within 16 tokens · false switches per 1,000 tokens.

| Streams | question readout (Viterbi) | branch emissions (Viterbi, switches at sentence starts) | mean evidence for the true state over the mean of the others, nats per token |
|---|---|---|---|
| ag_news_seed0 | 0.865 · 15/21 · 3.1 | 0.627 · 5/21 · 0.8 | +0.046 |
| ag_news_seed0_feedback | 0.865 · 15/21 · 3.1 | 0.483 · 4/21 · 0.3 | +0.059 |
| wikisection_seed0 | 0.683 · 4/8 · 4.8 | 0.554 · 2/8 · 1.2 | +0.041 |
