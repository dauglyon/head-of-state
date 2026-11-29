
=== news: 24 documents, 103 segments, 28338 tokens, 79 true switches; guard tolerance m = 4
  (1) main reader                 accuracy 0.868; switches placed 56/79; false switches 78 (2.8 per 1,000); predicted switches 134; gold runs with the right majority label 94/103
  (4) main + placed (reference)   accuracy 0.892; switches placed 64/79; false switches 64 (2.3 per 1,000); predicted switches 128; gold runs with the right majority label 97/103
  (5) start-state decoder, main   accuracy 0.899; switches placed 57/79; false switches 60 (2.1 per 1,000); predicted switches 117; gold runs with the right majority label 95/103
  (6) product rule                accuracy 0.918; switches placed 62/79; false switches 66 (2.3 per 1,000); predicted switches 128; gold runs with the right majority label 99/103
  (7) fresh reading alone         accuracy 0.908; switches placed 66/79; false switches 78 (2.8 per 1,000); predicted switches 144; gold runs with the right majority label 99/103
  PRIMARY: product rule (6) against the reference (4)
     accuracy 0.892 -> 0.918, difference +0.026; by document [+0.007, +0.047], sign-flip p 0.0230, documents better/worse 16/6; by segment [+0.004, +0.050], p 0.0266
     switches placed within 16: 64 -> 62 of 79 (gained 5, lost 7; McNemar p 0.774; per-document sign-flip p 0.8086); G1 with tolerance 4: holds; zero-tolerance: fails
     false switches: 64 -> 66 (2.3 -> 2.3 per 1,000, difference by document [-0.4, +0.6], per-document sign-flip p 0.8903); G2 with tolerance 4: holds; zero-tolerance: fails
  reading: start-state decoder on the main reader (5) against the reference (4)
     accuracy 0.892 -> 0.899, difference +0.007; by document [-0.004, +0.019], sign-flip p 0.2472, documents better/worse 13/8; by segment [-0.006, +0.020], p 0.2997
     switches placed within 16: 64 -> 57 of 79 (gained 1, lost 8; McNemar p 0.039; per-document sign-flip p 0.0938); G1 with tolerance 4: FAILS; zero-tolerance: fails
     false switches: 64 -> 60 (2.3 -> 2.1 per 1,000, difference by document [-0.4, +0.1], per-document sign-flip p 0.4375); G2 with tolerance 4: holds; zero-tolerance: holds
     pre-stated reading, the decoder change alone holds (interval above zero): not supported
  reading: product rule (6) against the main reader in the same decoder (5)
     accuracy 0.899 -> 0.918, difference +0.019; by document [-0.001, +0.040], sign-flip p 0.0904, documents better/worse 10/6; by segment [-0.000, +0.040], p 0.0649
     switches placed within 16: 57 -> 62 of 79 (gained 6, lost 1; McNemar p 0.125; per-document sign-flip p 0.3125); G1 with tolerance 4: holds; zero-tolerance: holds
     false switches: 60 -> 66 (2.1 -> 2.3 per 1,000, difference by document [-0.2, +0.6], per-document sign-flip p 0.4360); G2 with tolerance 4: FAILS; zero-tolerance: fails
     pre-stated reading, the fresh readers add (interval above zero): not supported
  secondary: fresh reading alone (7) against the reference (4)
     accuracy 0.892 -> 0.908, difference +0.017; by document [-0.013, +0.046], sign-flip p 0.2958, documents better/worse 16/7; by segment [-0.014, +0.047], p 0.3004
     switches placed within 16: 64 -> 66 of 79 (gained 9, lost 7; McNemar p 0.804; per-document sign-flip p 0.8281); G1 with tolerance 4: holds; zero-tolerance: holds
     false switches: 64 -> 78 (2.3 -> 2.8 per 1,000, difference by document [-0.2, +1.3], per-document sign-flip p 0.2656); G2 with tolerance 4: FAILS; zero-tolerance: fails
  secondary: product rule (6) against fresh reading alone (7)
     accuracy 0.908 -> 0.918, difference +0.010; by document [-0.004, +0.025], sign-flip p 0.2295, documents better/worse 8/7; by segment [-0.004, +0.025], p 0.2225
     switches placed within 16: 66 -> 62 of 79 (gained 0, lost 4; McNemar p 0.125; per-document sign-flip p 0.1250); G1 with tolerance 4: holds; zero-tolerance: fails
     false switches: 78 -> 66 (2.8 -> 2.3 per 1,000, difference by document [-0.8, -0.0], per-document sign-flip p 0.0684); G2 with tolerance 4: holds; zero-tolerance: holds
  secondary: sentence-placing, (4) against (1)
     accuracy 0.868 -> 0.892, difference +0.024; by document [+0.013, +0.037], sign-flip p 0.0000, documents better/worse 21/1; by segment [+0.011, +0.041], p 0.0000
     switches placed within 16: 56 -> 64 of 79 (gained 8, lost 0; McNemar p 0.008; per-document sign-flip p 0.0078); G1 with tolerance 4: holds; zero-tolerance: holds
     false switches: 78 -> 64 (2.8 -> 2.3 per 1,000, difference by document [-0.8, -0.2], per-document sign-flip p 0.0020); G2 with tolerance 4: holds; zero-tolerance: holds
  confound reading: fresh reading alone (7) against the main reader (5), same decoder
     accuracy 0.899 -> 0.908, difference +0.010; by document [-0.019, +0.038], sign-flip p 0.5285, documents better/worse 11/8; by segment [-0.018, +0.038], p 0.5177
     switches placed within 16: 57 -> 66 of 79 (gained 10, lost 1; McNemar p 0.012; per-document sign-flip p 0.0547); G1 with tolerance 4: holds; zero-tolerance: holds
     false switches: 60 -> 78 (2.1 -> 2.8 per 1,000, difference by document [-0.0, +1.4], per-document sign-flip p 0.1128); G2 with tolerance 4: FAILS; zero-tolerance: fails
  readings by kind of start
     after a true switch, all: 69 switches in 24 documents; main 0.584, fresh 0.810, fresh minus main +0.226 [+0.167, +0.277]
     no switch, join: fresh minus main probability of the true state: tokens 0-7: -0.076 [-0.112, -0.042] (n 3368); tokens 8-15: +0.068 [+0.037, +0.099] (n 3366); tokens 16-31: +0.085 [+0.057, +0.113] (n 6676); tokens 32-63: +0.099 [+0.070, +0.130] (n 11736)
     no switch, inside: fresh minus main probability of the true state: tokens 0-7: -0.228 [-0.263, -0.196] (n 2700); tokens 8-15: -0.019 [-0.051, +0.012] (n 2612); tokens 16-31: +0.076 [+0.041, +0.109] (n 4790); tokens 32-63: +0.107 [+0.076, +0.135] (n 7594)
     no switch, all starts with no switch: fresh minus main probability of the true state: tokens 0-7: -0.144 [-0.171, -0.116] (n 6068); tokens 8-15: +0.030 [+0.004, +0.055] (n 5978); tokens 16-31: +0.081 [+0.055, +0.104] (n 11466); tokens 32-63: +0.103 [+0.075, +0.129] (n 19330)
     P1 (fresh minus main above zero after a true switch): holds
     P4 (no switch, tokens 0-7, fresh minus main below zero): holds

=== pubmed: 80 documents, 339 segments, 34058 tokens, 259 true switches; guard tolerance m = 13
  (1) main reader                 accuracy 0.773; switches placed 166/259; false switches 170 (5.0 per 1,000); predicted switches 336; gold runs with the right majority label 272/339
  (4) main + placed (reference)   accuracy 0.796; switches placed 178/259; false switches 147 (4.3 per 1,000); predicted switches 325; gold runs with the right majority label 273/339
  (5) start-state decoder, main   accuracy 0.801; switches placed 176/259; false switches 109 (3.2 per 1,000); predicted switches 285; gold runs with the right majority label 269/339
  (6) product rule                accuracy 0.814; switches placed 178/259; false switches 99 (2.9 per 1,000); predicted switches 277; gold runs with the right majority label 270/339
  (7) fresh reading alone         accuracy 0.795; switches placed 164/259; false switches 96 (2.8 per 1,000); predicted switches 260; gold runs with the right majority label 252/339
  PRIMARY: product rule (6) against the reference (4)
     accuracy 0.796 -> 0.814, difference +0.018; by document [+0.007, +0.029], sign-flip p 0.0009, documents better/worse 57/20; by segment [+0.008, +0.029], p 0.0005
     switches placed within 16: 178 -> 178 of 259 (gained 12, lost 12; McNemar p 1.000; per-document sign-flip p 1.0000); G1 with tolerance 13: holds; zero-tolerance: holds
     false switches: 147 -> 99 (4.3 -> 2.9 per 1,000, difference by document [-1.9, -1.0], per-document sign-flip p 0.0000); G2 with tolerance 13: holds; zero-tolerance: holds
  reading: start-state decoder on the main reader (5) against the reference (4)
     accuracy 0.796 -> 0.801, difference +0.005; by document [-0.004, +0.014], sign-flip p 0.2978, documents better/worse 52/22; by segment [-0.004, +0.013], p 0.2690
     switches placed within 16: 178 -> 176 of 259 (gained 7, lost 9; McNemar p 0.804; per-document sign-flip p 0.8066); G1 with tolerance 13: holds; zero-tolerance: fails
     false switches: 147 -> 109 (4.3 -> 3.2 per 1,000, difference by document [-1.5, -0.7], per-document sign-flip p 0.0000); G2 with tolerance 13: holds; zero-tolerance: holds
     pre-stated reading, the decoder change alone holds (interval above zero): not supported
  reading: product rule (6) against the main reader in the same decoder (5)
     accuracy 0.801 -> 0.814, difference +0.013; by document [+0.003, +0.024], sign-flip p 0.0137, documents better/worse 31/5; by segment [+0.003, +0.025], p 0.0167
     switches placed within 16: 176 -> 178 of 259 (gained 8, lost 6; McNemar p 0.791; per-document sign-flip p 0.8066); G1 with tolerance 13: holds; zero-tolerance: holds
     false switches: 109 -> 99 (3.2 -> 2.9 per 1,000, difference by document [-0.6, -0.0], per-document sign-flip p 0.0865); G2 with tolerance 13: holds; zero-tolerance: holds
     pre-stated reading, the fresh readers add (interval above zero): supported
  secondary: fresh reading alone (7) against the reference (4)
     accuracy 0.796 -> 0.795, difference -0.001; by document [-0.015, +0.013], sign-flip p 0.9407, documents better/worse 47/31; by segment [-0.017, +0.015], p 0.9487
     switches placed within 16: 178 -> 164 of 259 (gained 13, lost 27; McNemar p 0.038; per-document sign-flip p 0.0340); G1 with tolerance 13: FAILS; zero-tolerance: fails
     false switches: 147 -> 96 (4.3 -> 2.8 per 1,000, difference by document [-2.0, -1.0], per-document sign-flip p 0.0000); G2 with tolerance 13: holds; zero-tolerance: holds
  secondary: product rule (6) against fresh reading alone (7)
     accuracy 0.795 -> 0.814, difference +0.019; by document [+0.008, +0.031], sign-flip p 0.0020, documents better/worse 26/17; by segment [+0.006, +0.033], p 0.0050
     switches placed within 16: 164 -> 178 of 259 (gained 20, lost 6; McNemar p 0.009; per-document sign-flip p 0.0127); G1 with tolerance 13: holds; zero-tolerance: holds
     false switches: 96 -> 99 (2.8 -> 2.9 per 1,000, difference by document [-0.2, +0.3], per-document sign-flip p 0.6536); G2 with tolerance 13: holds; zero-tolerance: fails
  secondary: sentence-placing, (4) against (1)
     accuracy 0.773 -> 0.796, difference +0.023; by document [+0.017, +0.029], sign-flip p 0.0000, documents better/worse 73/5; by segment [+0.017, +0.029], p 0.0000
     switches placed within 16: 166 -> 178 of 259 (gained 17, lost 5; McNemar p 0.017; per-document sign-flip p 0.0273); G1 with tolerance 13: holds; zero-tolerance: holds
     false switches: 170 -> 147 (5.0 -> 4.3 per 1,000, difference by document [-1.0, -0.4], per-document sign-flip p 0.0001); G2 with tolerance 13: holds; zero-tolerance: holds
  confound reading: fresh reading alone (7) against the main reader (5), same decoder
     accuracy 0.801 -> 0.795, difference -0.006; by document [-0.020, +0.009], sign-flip p 0.4496, documents better/worse 32/24; by segment [-0.024, +0.011], p 0.5322
     switches placed within 16: 176 -> 164 of 259 (gained 11, lost 23; McNemar p 0.058; per-document sign-flip p 0.0639); G1 with tolerance 13: holds; zero-tolerance: fails
     false switches: 109 -> 96 (3.2 -> 2.8 per 1,000, difference by document [-0.7, -0.1], per-document sign-flip p 0.0445); G2 with tolerance 13: holds; zero-tolerance: holds
  readings by kind of start
     after a true switch, all: 252 switches in 80 documents; main 0.562, fresh 0.587, fresh minus main +0.025 [+0.005, +0.046]
     after a true switch, background -> objective: 8 switches in 8 documents; main 0.923, fresh 0.840, fresh minus main -0.083 [-0.154, -0.027]
     after a true switch, background -> methods: 23 switches in 23 documents; main 0.769, fresh 0.828, fresh minus main +0.060 [-0.014, +0.137]
     after a true switch, objective -> methods: 52 switches in 52 documents; main 0.780, fresh 0.843, fresh minus main +0.063 [+0.025, +0.100]
     after a true switch, methods -> results: 69 switches in 69 documents; main 0.384, fresh 0.631, fresh minus main +0.247 [+0.198, +0.296]
     after a true switch, results -> conclusions: 72 switches in 72 documents; main 0.654, fresh 0.422, fresh minus main -0.232 [-0.272, -0.192]
     after a true switch, conclusions -> background: 14 switches in 14 documents; main 0.054, fresh 0.135, fresh minus main +0.081 [+0.062, +0.101]
     no switch, inside: fresh minus main probability of the true state: tokens 0-7: -0.229 [-0.263, -0.196] (n 9516); tokens 8-15: -0.065 [-0.092, -0.040] (n 9169); tokens 16-31: +0.004 [-0.017, +0.024] (n 14479); tokens 32-63: +0.010 [-0.011, +0.033] (n 14042)
     no switch, all starts with no switch: fresh minus main probability of the true state: tokens 0-7: -0.229 [-0.260, -0.195] (n 9516); tokens 8-15: -0.065 [-0.093, -0.036] (n 9169); tokens 16-31: +0.004 [-0.016, +0.027] (n 14479); tokens 32-63: +0.010 [-0.012, +0.032] (n 14042)
     P2 (methods -> results above zero): holds; P3 (results -> conclusions below zero): holds
     P4 (no switch, tokens 0-7, fresh minus main below zero): holds

=== articles: 12 documents, 67 segments, 22038 tokens, 55 true switches; guard tolerance m = 3
  (1) main reader                 accuracy 0.748; switches placed 42/55; false switches 99 (4.5 per 1,000); predicted switches 141; gold runs with the right majority label 56/67
  (4) main + placed (reference)   accuracy 0.744; switches placed 46/55; false switches 95 (4.3 per 1,000); predicted switches 141; gold runs with the right majority label 56/67
  (5) start-state decoder, main   accuracy 0.753; switches placed 47/55; false switches 67 (3.0 per 1,000); predicted switches 114; gold runs with the right majority label 57/67
  (6) product rule                accuracy 0.764; switches placed 44/55; false switches 66 (3.0 per 1,000); predicted switches 110; gold runs with the right majority label 57/67
  (7) fresh reading alone         accuracy 0.745; switches placed 44/55; false switches 69 (3.1 per 1,000); predicted switches 113; gold runs with the right majority label 54/67
  PRIMARY: product rule (6) against the reference (4)
     accuracy 0.744 -> 0.764, difference +0.019; by document [+0.003, +0.034], sign-flip p 0.0439, documents better/worse 10/2; by segment [+0.002, +0.037], p 0.0320
     switches placed within 16: 46 -> 44 of 55 (gained 1, lost 3; McNemar p 0.625; per-document sign-flip p 0.6250); G1 with tolerance 3: holds; zero-tolerance: fails
     false switches: 95 -> 66 (4.3 -> 3.0 per 1,000, difference by document [-2.0, -0.5], per-document sign-flip p 0.0166); G2 with tolerance 3: holds; zero-tolerance: holds
  reading: start-state decoder on the main reader (5) against the reference (4)
     accuracy 0.744 -> 0.753, difference +0.008; by document [+0.001, +0.017], sign-flip p 0.0493, documents better/worse 9/3; by segment [+0.001, +0.017], p 0.0480
     switches placed within 16: 46 -> 47 of 55 (gained 1, lost 0; McNemar p 1.000; per-document sign-flip p 1.0000); G1 with tolerance 3: holds; zero-tolerance: holds
     false switches: 95 -> 67 (4.3 -> 3.0 per 1,000, difference by document [-1.8, -0.7], per-document sign-flip p 0.0020); G2 with tolerance 3: holds; zero-tolerance: holds
     pre-stated reading, the decoder change alone holds (interval above zero): supported
  reading: product rule (6) against the main reader in the same decoder (5)
     accuracy 0.753 -> 0.764, difference +0.011; by document [-0.005, +0.026], sign-flip p 0.2246, documents better/worse 7/3; by segment [-0.006, +0.028], p 0.2233
     switches placed within 16: 47 -> 44 of 55 (gained 0, lost 3; McNemar p 0.250; per-document sign-flip p 0.2500); G1 with tolerance 3: holds; zero-tolerance: fails
     false switches: 67 -> 66 (3.0 -> 3.0 per 1,000, difference by document [-0.5, +0.4], per-document sign-flip p 1.0000); G2 with tolerance 3: holds; zero-tolerance: holds
     pre-stated reading, the fresh readers add (interval above zero): not supported
  secondary: fresh reading alone (7) against the reference (4)
     accuracy 0.744 -> 0.745, difference +0.001; by document [-0.025, +0.026], sign-flip p 0.9463, documents better/worse 9/3; by segment [-0.024, +0.023], p 0.9403
     switches placed within 16: 46 -> 44 of 55 (gained 2, lost 4; McNemar p 0.688; per-document sign-flip p 0.7500); G1 with tolerance 3: holds; zero-tolerance: fails
     false switches: 95 -> 69 (4.3 -> 3.1 per 1,000, difference by document [-1.9, -0.4], per-document sign-flip p 0.0210); G2 with tolerance 3: holds; zero-tolerance: holds
  secondary: product rule (6) against fresh reading alone (7)
     accuracy 0.745 -> 0.764, difference +0.018; by document [+0.001, +0.037], sign-flip p 0.0859, documents better/worse 6/3; by segment [+0.003, +0.036], p 0.0404
     switches placed within 16: 44 -> 44 of 55 (gained 1, lost 1; McNemar p 1.000; per-document sign-flip p 1.0000); G1 with tolerance 3: holds; zero-tolerance: holds
     false switches: 69 -> 66 (3.1 -> 3.0 per 1,000, difference by document [-0.8, +0.5], per-document sign-flip p 0.8438); G2 with tolerance 3: holds; zero-tolerance: holds
  secondary: sentence-placing, (4) against (1)
     accuracy 0.748 -> 0.744, difference -0.003; by document [-0.018, +0.008], sign-flip p 0.8589, documents better/worse 7/5; by segment [-0.018, +0.007], p 0.8396
     switches placed within 16: 42 -> 46 of 55 (gained 4, lost 0; McNemar p 0.125; per-document sign-flip p 0.2500); G1 with tolerance 3: holds; zero-tolerance: holds
     false switches: 99 -> 95 (4.5 -> 4.3 per 1,000, difference by document [-0.4, +0.0], per-document sign-flip p 0.2500); G2 with tolerance 3: holds; zero-tolerance: holds
  confound reading: fresh reading alone (7) against the main reader (5), same decoder
     accuracy 0.753 -> 0.745, difference -0.007; by document [-0.033, +0.018], sign-flip p 0.6191, documents better/worse 8/3; by segment [-0.031, +0.015], p 0.5467
     switches placed within 16: 47 -> 44 of 55 (gained 1, lost 4; McNemar p 0.375; per-document sign-flip p 0.5000); G1 with tolerance 3: holds; zero-tolerance: fails
     false switches: 67 -> 69 (3.0 -> 3.1 per 1,000, difference by document [-0.5, +0.6], per-document sign-flip p 0.8848); G2 with tolerance 3: holds; zero-tolerance: fails
  readings by kind of start
     after a true switch, all: 55 switches in 12 documents; main 0.582, fresh 0.612, fresh minus main +0.029 [-0.041, +0.091]
     no switch, inside: fresh minus main probability of the true state: tokens 0-7: -0.369 [-0.430, -0.303] (n 8590); tokens 8-15: -0.205 [-0.254, -0.155] (n 8010); tokens 16-31: -0.163 [-0.212, -0.115] (n 14033); tokens 32-63: -0.138 [-0.177, -0.089] (n 18714)
     no switch, all starts with no switch: fresh minus main probability of the true state: tokens 0-7: -0.369 [-0.430, -0.305] (n 8590); tokens 8-15: -0.205 [-0.259, -0.157] (n 8010); tokens 16-31: -0.163 [-0.213, -0.114] (n 14033); tokens 32-63: -0.138 [-0.177, -0.093] (n 18714)
     P4 (no switch, tokens 0-7, fresh minus main below zero): holds

=== donor: 40 documents, 167 segments, 17043 tokens, 127 true switches; guard tolerance m = 6
  (1) main reader                 accuracy 0.753; switches placed 82/127; false switches 122 (7.2 per 1,000); predicted switches 204; gold runs with the right majority label 120/167
  (4) main + placed (reference)   accuracy 0.770; switches placed 87/127; false switches 114 (6.7 per 1,000); predicted switches 201; gold runs with the right majority label 120/167
  (5) start-state decoder, main   accuracy 0.791; switches placed 81/127; false switches 63 (3.7 per 1,000); predicted switches 144; gold runs with the right majority label 116/167
  (6) product rule                accuracy 0.810; switches placed 87/127; false switches 56 (3.3 per 1,000); predicted switches 143; gold runs with the right majority label 118/167
  (7) fresh reading alone         accuracy 0.804; switches placed 87/127; false switches 53 (3.1 per 1,000); predicted switches 140; gold runs with the right majority label 117/167
  PRIMARY: product rule (6) against the reference (4)
     accuracy 0.770 -> 0.810, difference +0.039; by document [+0.021, +0.056], sign-flip p 0.0001, documents better/worse 32/7; by segment [+0.023, +0.057], p 0.0000
     switches placed within 16: 87 -> 87 of 127 (gained 7, lost 7; McNemar p 1.000; per-document sign-flip p 1.0000); G1 with tolerance 6: holds; zero-tolerance: holds
     false switches: 114 -> 56 (6.7 -> 3.3 per 1,000, difference by document [-4.4, -2.4], per-document sign-flip p 0.0000); G2 with tolerance 6: holds; zero-tolerance: holds
  reading: start-state decoder on the main reader (5) against the reference (4)
     accuracy 0.770 -> 0.791, difference +0.020; by document [+0.007, +0.034], sign-flip p 0.0077, documents better/worse 30/7; by segment [+0.007, +0.035], p 0.0037
     switches placed within 16: 87 -> 81 of 127 (gained 3, lost 9; McNemar p 0.146; per-document sign-flip p 0.1484); G1 with tolerance 6: holds; zero-tolerance: fails
     false switches: 114 -> 63 (6.7 -> 3.7 per 1,000, difference by document [-3.9, -2.1], per-document sign-flip p 0.0000); G2 with tolerance 6: holds; zero-tolerance: holds
     pre-stated reading, the decoder change alone holds (interval above zero): supported
  reading: product rule (6) against the main reader in the same decoder (5)
     accuracy 0.791 -> 0.810, difference +0.019; by document [+0.003, +0.035], sign-flip p 0.0332, documents better/worse 14/6; by segment [+0.004, +0.035], p 0.0164
     switches placed within 16: 81 -> 87 of 127 (gained 7, lost 1; McNemar p 0.070; per-document sign-flip p 0.1094); G1 with tolerance 6: holds; zero-tolerance: holds
     false switches: 63 -> 56 (3.7 -> 3.3 per 1,000, difference by document [-0.9, +0.2], per-document sign-flip p 0.2349); G2 with tolerance 6: holds; zero-tolerance: holds
     pre-stated reading, the fresh readers add (interval above zero): supported
  secondary: fresh reading alone (7) against the reference (4)
     accuracy 0.770 -> 0.804, difference +0.034; by document [+0.013, +0.052], sign-flip p 0.0042, documents better/worse 27/12; by segment [+0.015, +0.051], p 0.0003
     switches placed within 16: 87 -> 87 of 127 (gained 8, lost 8; McNemar p 1.000; per-document sign-flip p 1.0000); G1 with tolerance 6: holds; zero-tolerance: holds
     false switches: 114 -> 53 (6.7 -> 3.1 per 1,000, difference by document [-4.6, -2.5], per-document sign-flip p 0.0000); G2 with tolerance 6: holds; zero-tolerance: holds
  secondary: product rule (6) against fresh reading alone (7)
     accuracy 0.804 -> 0.810, difference +0.006; by document [-0.005, +0.018], sign-flip p 0.3246, documents better/worse 12/10; by segment [-0.006, +0.019], p 0.3797
     switches placed within 16: 87 -> 87 of 127 (gained 3, lost 3; McNemar p 1.000; per-document sign-flip p 1.0000); G1 with tolerance 6: holds; zero-tolerance: holds
     false switches: 53 -> 56 (3.1 -> 3.3 per 1,000, difference by document [-0.2, +0.6], per-document sign-flip p 0.5898); G2 with tolerance 6: holds; zero-tolerance: fails
  secondary: sentence-placing, (4) against (1)
     accuracy 0.753 -> 0.770, difference +0.017; by document [+0.008, +0.027], sign-flip p 0.0003, documents better/worse 29/5; by segment [+0.007, +0.028], p 0.0001
     switches placed within 16: 82 -> 87 of 127 (gained 6, lost 1; McNemar p 0.125; per-document sign-flip p 0.1250); G1 with tolerance 6: holds; zero-tolerance: holds
     false switches: 122 -> 114 (7.2 -> 6.7 per 1,000, difference by document [-0.8, -0.2], per-document sign-flip p 0.0156); G2 with tolerance 6: holds; zero-tolerance: holds
  confound reading: fresh reading alone (7) against the main reader (5), same decoder
     accuracy 0.791 -> 0.804, difference +0.013; by document [-0.009, +0.034], sign-flip p 0.2470, documents better/worse 18/13; by segment [-0.008, +0.034], p 0.2198
     switches placed within 16: 81 -> 87 of 127 (gained 9, lost 3; McNemar p 0.146; per-document sign-flip p 0.2168); G1 with tolerance 6: holds; zero-tolerance: holds
     false switches: 63 -> 53 (3.7 -> 3.1 per 1,000, difference by document [-1.3, +0.1], per-document sign-flip p 0.1697); G2 with tolerance 6: holds; zero-tolerance: holds
  readings by kind of start
     after a true switch, all: 122 switches in 40 documents; main 0.504, fresh 0.609, fresh minus main +0.105 [+0.065, +0.142]
     after a true switch, background -> methods: 12 switches in 12 documents; main 0.706, fresh 0.767, fresh minus main +0.061 [-0.093, +0.185]
     after a true switch, objective -> methods: 23 switches in 23 documents; main 0.683, fresh 0.833, fresh minus main +0.150 [+0.092, +0.211]
     after a true switch, methods -> results: 31 switches in 31 documents; main 0.495, fresh 0.678, fresh minus main +0.183 [+0.120, +0.255]
     after a true switch, results -> conclusions: 35 switches in 35 documents; main 0.353, fresh 0.334, fresh minus main -0.019 [-0.084, +0.045]
     no switch, join: fresh minus main probability of the true state: tokens 0-7: -0.229 [-0.250, -0.205] (n 2583); tokens 8-15: -0.074 [-0.104, -0.048] (n 2529); tokens 16-31: -0.003 [-0.027, +0.019] (n 4417); tokens 32-63: +0.023 [-0.003, +0.048] (n 5541)
     no switch, inside: fresh minus main probability of the true state: tokens 0-7: -0.239 [-0.269, -0.205] (n 2104); tokens 8-15: -0.094 [-0.125, -0.062] (n 1981); tokens 16-31: -0.005 [-0.037, +0.026] (n 2924); tokens 32-63: +0.013 [-0.033, +0.056] (n 2008)
     no switch, all starts with no switch: fresh minus main probability of the true state: tokens 0-7: -0.233 [-0.252, -0.216] (n 4687); tokens 8-15: -0.083 [-0.105, -0.062] (n 4510); tokens 16-31: -0.004 [-0.026, +0.015] (n 7341); tokens 32-63: +0.021 [-0.004, +0.041] (n 7549)
     P4 (no switch, tokens 0-7, fresh minus main below zero): holds

=== primary family: product rule (6) against the reference (4), Holm at 5% across the declared 4 sets; 4 present
  donor     effect +0.039  p 0.0001  threshold 0.0125  established: improvement
  pubmed    effect +0.018  p 0.0009  threshold 0.0167  established: improvement
  news      effect +0.026  p 0.0230  threshold 0.0250  established: improvement
  articles  effect +0.019  p 0.0439  threshold 0.0500  established: improvement

=== confound reading by decode: (7) minus (5) per set: news not separated from zero [-0.019, +0.038]; pubmed not separated from zero [-0.020, +0.009]; articles not separated from zero [-0.033, +0.018]; donor not separated from zero [-0.009, +0.034]
  pattern of 'the earlier text is another document' (news and donor above zero only): not shown; pattern of 'segments are long' (news and articles above zero only): not shown

=== confound reading by reading: main reader's probability of the new state after results -> conclusions: pubmed 0.654 (72 switches), donor 0.353 (35); donor minus pubmed -0.300 [-0.401, -0.189]
  'recognising conclusions needs the same study' (interval below zero): supported; 'the order of the sections is enough' (interval above -0.10 throughout): not supported
