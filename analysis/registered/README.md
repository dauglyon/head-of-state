Analysis scripts fixed by a second session before the records of each confirmation were read. docs/TEST_SUITE.md
cites them by hash: c6b and k3 (combined readouts), k4 (sentence-placed switches), k5 (fresh readers), k6 (the
shuffled-text and decoy controls), k7 (the combined-reader confirmation), k8 (its implementation equivalence
check), k9 (the faster two-reader confirmation); `outputs/` holds k6-k9's registered outputs. Run from the repository root.

The copies differ from the fixed scripts in one place each: the scripts put their scratch directory
(/tmp/hos-stats) first on the import path and slib.py cached decoded labels there, so a file planted in that
world-writable directory would have been imported or read. Here the import path is the script's own directory plus
experiments/, and the cache is .cache/ beside slib.py (not tracked). SHA256SUMS lists the hash of each script as
fixed and of this copy; `diff` against a copy with only that line restored reproduces the fixed hash. slib.py was
not hashed when the scripts were fixed; its file was last modified on 2026-11-26 at 10:20, before any of them was
written.
