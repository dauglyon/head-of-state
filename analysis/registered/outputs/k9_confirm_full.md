rise fitted on: ag_news_names.jsonl sha256 c636cc06340353ce, wikisection_names.jsonl sha256 53ba9779529ac3d3

=== news: 12 documents, 56 segments, 14931 tokens, 44 true switches; guard tolerance m = 2
  (A) old default               accuracy 0.881; switches placed 33/44; false switches 39 (2.6 per 1,000); predicted switches 72; gold runs with the right majority label 53/56
  (B) faster method             accuracy 0.901; switches placed 35/44; false switches 37 (2.5 per 1,000); predicted switches 72; gold runs with the right majority label 54/56
  (C) faster method, lag-aware  accuracy 0.920; switches placed 35/44; false switches 20 (1.3 per 1,000); predicted switches 55; gold runs with the right majority label 52/56
  true switches placed within 16 tokens, at a sentence start / inside a sentence: (A) 30/37 / 3/7; (B) 32/37 / 3/7; (C) 32/37 / 3/7
  PRIMARY: faster method (B) against the old default (A)
     accuracy 0.881 -> 0.901, difference +0.020; by document [-0.004, +0.049], sign-flip p 0.2051, documents better/worse 7/4; by segment [-0.037, +0.091], p 0.6194
     switches placed within 16: 33 -> 35 of 44 (gained 2, lost 0; McNemar p 0.500; per-document sign-flip p 0.5000); G1 with tolerance 2: holds; zero-tolerance: holds
     false switches: 39 -> 37 (2.6 -> 2.5 per 1,000, difference by document [-1.0, +0.8], per-document sign-flip p 0.8926); G2 with tolerance 2: holds; zero-tolerance: holds
     pre-stated reading, the faster method is no worse than the old default by more than 2 points (lower end above -0.020): supported
  reading: faster method, lag-aware (C) against faster method (B)
     accuracy 0.901 -> 0.920, difference +0.019; by document [+0.005, +0.036], sign-flip p 0.0322, documents better/worse 9/2; by segment [-0.000, +0.038], p 0.0651
     switches placed within 16: 35 -> 35 of 44 (gained 2, lost 2; McNemar p 1.000; per-document sign-flip p 1.0000); G1 with tolerance 2: holds; zero-tolerance: holds
     false switches: 37 -> 20 (2.5 -> 1.3 per 1,000, difference by document [-1.9, -0.5], per-document sign-flip p 0.0117); G2 with tolerance 2: holds; zero-tolerance: holds
     pre-stated reading, the lag-aware decoder adds (interval above zero): supported
  secondary: faster method, lag-aware (C) against the old default (A)
     accuracy 0.881 -> 0.920, difference +0.039; by document [+0.018, +0.063], sign-flip p 0.0068, documents better/worse 11/1; by segment [-0.021, +0.114], p 0.3373
     switches placed within 16: 33 -> 35 of 44 (gained 4, lost 2; McNemar p 0.688; per-document sign-flip p 0.7500); G1 with tolerance 2: holds; zero-tolerance: holds
     false switches: 39 -> 20 (2.6 -> 1.3 per 1,000, difference by document [-1.9, -0.6], per-document sign-flip p 0.0098); G2 with tolerance 2: holds; zero-tolerance: holds

=== pubmed: 40 documents, 169 segments, 17000 tokens, 129 true switches; guard tolerance m = 6
  (A) old default               accuracy 0.794; switches placed 81/129; false switches 85 (5.0 per 1,000); predicted switches 166; gold runs with the right majority label 125/169
  (B) faster method             accuracy 0.833; switches placed 92/129; false switches 53 (3.1 per 1,000); predicted switches 145; gold runs with the right majority label 138/169
  (C) faster method, lag-aware  accuracy 0.838; switches placed 94/129; false switches 50 (2.9 per 1,000); predicted switches 144; gold runs with the right majority label 134/169
  PRIMARY: faster method (B) against the old default (A)
     accuracy 0.794 -> 0.833, difference +0.039; by document [+0.022, +0.058], sign-flip p 0.0001, documents better/worse 29/9; by segment [+0.021, +0.060], p 0.0000
     switches placed within 16: 81 -> 92 of 129 (gained 17, lost 6; McNemar p 0.035; per-document sign-flip p 0.0419); G1 with tolerance 6: holds; zero-tolerance: holds
     false switches: 85 -> 53 (5.0 -> 3.1 per 1,000, difference by document [-2.8, -1.0], per-document sign-flip p 0.0000); G2 with tolerance 6: holds; zero-tolerance: holds
     pre-stated reading, the faster method is no worse than the old default by more than 2 points (lower end above -0.020): supported
  reading: faster method, lag-aware (C) against faster method (B)
     accuracy 0.833 -> 0.838, difference +0.005; by document [-0.005, +0.015], sign-flip p 0.3587, documents better/worse 21/17; by segment [-0.005, +0.014], p 0.3543
     switches placed within 16: 92 -> 94 of 129 (gained 10, lost 8; McNemar p 0.815; per-document sign-flip p 0.8268); G1 with tolerance 6: holds; zero-tolerance: holds
     false switches: 53 -> 50 (3.1 -> 2.9 per 1,000, difference by document [-0.7, +0.4], per-document sign-flip p 0.6945); G2 with tolerance 6: holds; zero-tolerance: holds
     pre-stated reading, the lag-aware decoder adds (interval above zero): not supported
  secondary: faster method, lag-aware (C) against the old default (A)
     accuracy 0.794 -> 0.838, difference +0.044; by document [+0.025, +0.065], sign-flip p 0.0001, documents better/worse 28/12; by segment [+0.023, +0.067], p 0.0000
     switches placed within 16: 81 -> 94 of 129 (gained 23, lost 10; McNemar p 0.035; per-document sign-flip p 0.0326); G1 with tolerance 6: holds; zero-tolerance: holds
     false switches: 85 -> 50 (5.0 -> 2.9 per 1,000, difference by document [-3.1, -1.1], per-document sign-flip p 0.0001); G2 with tolerance 6: holds; zero-tolerance: holds

=== cut: 12 documents, 48 segments, 14288 tokens, 36 true switches; guard tolerance m = 2
  (A) old default               accuracy 0.903; switches placed 24/36; false switches 35 (2.4 per 1,000); predicted switches 59; gold runs with the right majority label 46/48
  (B) faster method             accuracy 0.865; switches placed 16/36; false switches 39 (2.7 per 1,000); predicted switches 55; gold runs with the right majority label 42/48
  (C) faster method, lag-aware  accuracy 0.879; switches placed 17/36; false switches 26 (1.8 per 1,000); predicted switches 43; gold runs with the right majority label 41/48
  true switches placed within 16 tokens, at a sentence start / inside a sentence: (A) 5/6 / 19/30; (B) 4/6 / 12/30; (C) 4/6 / 13/30
  PRIMARY: faster method (B) against the old default (A)
     accuracy 0.903 -> 0.865, difference -0.038; by document [-0.072, -0.008], sign-flip p 0.0420, documents better/worse 2/10; by segment [-0.078, -0.007], p 0.0255
     switches placed within 16: 24 -> 16 of 36 (gained 1, lost 9; McNemar p 0.021; per-document sign-flip p 0.0312); G1 with tolerance 2: FAILS; zero-tolerance: fails
     false switches: 35 -> 39 (2.4 -> 2.7 per 1,000, difference by document [-0.5, +0.9], per-document sign-flip p 0.5898); G2 with tolerance 2: FAILS; zero-tolerance: fails
     pre-stated reading, the faster method is no worse than the old default by more than 2 points (lower end above -0.020): not supported
  reading: faster method, lag-aware (C) against faster method (B)
     accuracy 0.865 -> 0.879, difference +0.014; by document [+0.002, +0.026], sign-flip p 0.0518, documents better/worse 8/3; by segment [-0.007, +0.034], p 0.2096
     switches placed within 16: 16 -> 17 of 36 (gained 3, lost 2; McNemar p 1.000; per-document sign-flip p 1.0000); G1 with tolerance 2: holds; zero-tolerance: holds
     false switches: 39 -> 26 (2.7 -> 1.8 per 1,000, difference by document [-1.5, -0.4], per-document sign-flip p 0.0156); G2 with tolerance 2: holds; zero-tolerance: holds
     pre-stated reading, the lag-aware decoder adds (interval above zero): supported
  secondary: faster method, lag-aware (C) against the old default (A)
     accuracy 0.903 -> 0.879, difference -0.024; by document [-0.055, +0.005], sign-flip p 0.1680, documents better/worse 4/8; by segment [-0.060, +0.005], p 0.1348
     switches placed within 16: 24 -> 17 of 36 (gained 3, lost 10; McNemar p 0.092; per-document sign-flip p 0.0312); G1 with tolerance 2: FAILS; zero-tolerance: fails
     false switches: 35 -> 26 (2.4 -> 1.8 per 1,000, difference by document [-1.1, -0.2], per-document sign-flip p 0.0312); G2 with tolerance 2: holds; zero-tolerance: holds

=== primary family: faster method (B) against the old default (A), Holm at 5% across the declared 3 sets; 3 present
  pubmed  effect +0.039  p 0.0001  threshold 0.0167  established: improvement
  cut     effect -0.038  p 0.0420  threshold 0.0250  not established
  news    effect +0.020  p 0.2051  threshold 0.0500  not established
