Analysis scripts fixed by a second session before the records of each confirmation were read, copied verbatim from
their scratch directory (they insert /tmp/hos-stats on sys.path, where slib.py lived; run from the repository root).
docs/TEST_SUITE.md cites them by hash: c6b and k3 (combined readouts), k4 (sentence-placed switches), k5 (fresh
readers). SHA256SUMS holds the hashes of these copies; slib.py was not hashed when the scripts were fixed, so its copy
is the version present on 2026-11-28.
