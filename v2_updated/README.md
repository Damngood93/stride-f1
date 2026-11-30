# STRIDE v2: updated analysis

This folder holds the updated scripts, results ledger and figures behind the paper
"STRIDE: When Does a Tyre Alert Pay? A Label Audit and a Decision-Value Bound for
Formula 1 Tyre-Degradation Prediction". It supersedes the numbers in the top-level
README and scripts, which describe the preliminary abstract. Several of that
abstract's headline numbers (18-lap reactive gap, p = 0.835, STRIDE-Realism AUC 0.839)
were not reproduced or were withdrawn; STRIDE_RESULTS_LEDGER.md records the status of
every claim.

- STRIDE_RESULTS_LEDGER.md  every result, protocol, null finding and run order
- scripts/                  analysis scripts (LightGBM leakage ablation: stride_ablate_priorlaps.py,
                            stride_ablate_ci.py; TCN ablation: scripts/tcn/)
- figures/                  figures and equation images used in the paper
- results/                  saved outputs
- stride_freeze_manifest.py builds the hashed manifest of code and data

Data are public (FastF1, OpenF1). Seasons 2019-2022 train, 2023-2026 test.
