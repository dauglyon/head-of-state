
=== articles: 2 documents read both ways
  ki-https://en.wikipedia.org/wiki/Choking, 2031 tokens: main reading, difference in state probability mean 0.0049 max 0.040, top state agrees 0.999; sentence reading mean 0.0040 max 0.040, top agrees 0.997; fresh readings mean 0.0065 max 0.046, top agrees 0.992; labels agree (1) 0.999 (4) 1.000 (5) 1.000 (6) 1.000 (7) 1.000
  ki-https://en.wikipedia.org/wiki/Rosacea, 2278 tokens: main reading, difference in state probability mean 0.0060 max 0.045, top state agrees 0.996; sentence reading mean 0.0057 max 0.100, top agrees 0.995; fresh readings mean 0.0068 max 0.060, top agrees 0.993; labels agree (1) 1.000 (4) 1.000 (5) 1.000 (6) 0.989 (7) 1.000
  POOLED articles, 4309 tokens: labels agree (1) 0.9995, (4) 1.0000, (5) 1.0000, (6) 0.9944, (7) 1.0000
      token accuracy one by one / batched: (1) 0.872 / 0.872, (4) 0.867 / 0.867, (5) 0.868 / 0.868, (6) 0.893 / 0.887, (7) 0.887 / 0.887; (6) minus (4): +0.026 / +0.021

=== pubmed: 10 documents read both ways
  25061709, 360 tokens: main reading, difference in state probability mean 0.0040 max 0.033, top state agrees 0.994; sentence reading mean 0.0023 max 0.026, top agrees 1.000; fresh readings mean 0.0039 max 0.031, top agrees 0.998; labels agree (1) 1.000 (4) 1.000 (5) 1.000 (6) 1.000 (7) 1.000
  26441182, 666 tokens: main reading, difference in state probability mean 0.0054 max 0.040, top state agrees 0.994; sentence reading mean 0.0037 max 0.041, top agrees 0.995; fresh readings mean 0.0053 max 0.039, top agrees 0.995; labels agree (1) 1.000 (4) 1.000 (5) 1.000 (6) 1.000 (7) 1.000
  25629571, 425 tokens: main reading, difference in state probability mean 0.0059 max 0.040, top state agrees 0.998; sentence reading mean 0.0034 max 0.044, top agrees 0.995; fresh readings mean 0.0054 max 0.040, top agrees 0.998; labels agree (1) 1.000 (4) 1.000 (5) 1.000 (6) 1.000 (7) 1.000
  24611923, 224 tokens: main reading, difference in state probability mean 0.0045 max 0.029, top state agrees 0.996; sentence reading mean 0.0031 max 0.039, top agrees 1.000; fresh readings mean 0.0051 max 0.031, top agrees 0.997; labels agree (1) 1.000 (4) 1.000 (5) 1.000 (6) 1.000 (7) 1.000
  24534402, 416 tokens: main reading, difference in state probability mean 0.0050 max 0.030, top state agrees 0.995; sentence reading mean 0.0034 max 0.026, top agrees 1.000; fresh readings mean 0.0048 max 0.029, top agrees 0.997; labels agree (1) 1.000 (4) 1.000 (5) 1.000 (6) 1.000 (7) 1.000
  25200848, 475 tokens: main reading, difference in state probability mean 0.0062 max 0.030, top state agrees 0.996; sentence reading mean 0.0053 max 0.055, top agrees 0.996; fresh readings mean 0.0052 max 0.038, top agrees 0.993; labels agree (1) 1.000 (4) 1.000 (5) 1.000 (6) 1.000 (7) 1.000
  24565129, 427 tokens: main reading, difference in state probability mean 0.0056 max 0.036, top state agrees 0.998; sentence reading mean 0.0032 max 0.038, top agrees 0.998; fresh readings mean 0.0038 max 0.033, top agrees 1.000; labels agree (1) 1.000 (4) 1.000 (5) 1.000 (6) 1.000 (7) 1.000
  25297016, 756 tokens: main reading, difference in state probability mean 0.0049 max 0.039, top state agrees 1.000; sentence reading mean 0.0045 max 0.039, top agrees 0.993; fresh readings mean 0.0037 max 0.037, top agrees 0.998; labels agree (1) 1.000 (4) 1.000 (5) 0.997 (6) 0.997 (7) 0.997
  24557812, 338 tokens: main reading, difference in state probability mean 0.0035 max 0.024, top state agrees 1.000; sentence reading mean 0.0028 max 0.041, top agrees 0.997; fresh readings mean 0.0030 max 0.030, top agrees 0.999; labels agree (1) 1.000 (4) 1.000 (5) 1.000 (6) 1.000 (7) 1.000
  24339310, 312 tokens: main reading, difference in state probability mean 0.0045 max 0.030, top state agrees 0.994; sentence reading mean 0.0026 max 0.028, top agrees 1.000; fresh readings mean 0.0042 max 0.030, top agrees 0.999; labels agree (1) 1.000 (4) 1.000 (5) 1.000 (6) 1.000 (7) 1.000
  POOLED pubmed, 4399 tokens: labels agree (1) 1.0000, (4) 1.0000, (5) 0.9995, (6) 0.9995, (7) 0.9995
      token accuracy one by one / batched: (1) 0.822 / 0.822, (4) 0.844 / 0.844, (5) 0.843 / 0.843, (6) 0.852 / 0.852, (7) 0.832 / 0.832; (6) minus (4): +0.008 / +0.008
      results -> conclusions, 10 switches, tokens 8-31: main reader's probability of the new state one by one 0.725, batched 0.726, difference +0.0010 (largest per switch 0.007); fresh reader 0.462 / 0.460

=== pass marks
  M1 (decodes 4 and 6 agree on at least 98% of tokens in each set): articles (4) 1.0000 (6) 0.9944; pubmed (4) 1.0000 (6) 0.9995: holds
  M2 (main reader after results -> conclusions within 0.02): difference +0.0010: holds
  VERDICT: equivalent for this confirmation
