Seed 0. A candidate start r is near a switch if a true switch is within 8 tokens; near a document start likewise. Gain over a 32-token window, candidates every 4 tokens.

| State list | AUC of low gain, switch vs elsewhere | AUC, document start vs elsewhere | live decision as trigger: switches per 1k / share near a true switch | low gain at the same rate: share near a true switch / near a document start |
|---|---|---|---|---|
| ag_news | 0.70 | 0.72 | 6.5 / 0.47 | 0.12 / 0.88 |
| wikisection | 0.84 | 0.80 | 8.9 / 0.12 | 0.11 / 0.30 |
| imdb | 0.71 | 0.75 | 3.4 / 0.64 | 0.05 / 0.41 |
