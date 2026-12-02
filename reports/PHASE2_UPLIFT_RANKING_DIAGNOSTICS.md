# Phase 2 — uplift-ranking and stability diagnostics

This phase calculates out-of-fold (OOF) AUUC/Qini, uplift-by-decile, five-seed
ranking stability, and comparisons with random, recency-first and
historical-spend-first ranking baselines. Diagnostics run separately on the
training and validation partitions. The runner accepts no test argument and
does not materialize the reserved test rows.

## Protocol

- Each train/validation partition is split into three treatment-stratified folds.
- For every fold, all T/S/X/R models and their nuisance models are fitted on
  the other folds and predict only the held-out fold.
- Detailed AUUC/Qini curves and uplift-by-decile tables use the primary-seed
  (11) OOF ranking for each learner and each baseline.
- Five OOF fits (seeds 11, 23, 37, 53 and 71) are run independently on both
  training and validation data for every learner/configuration.
- Ranking stability uses all ten pairwise seed comparisons: Spearman rank
  correlation and top-20%-selection Jaccard overlap.
- AUUC is the area under the cumulative inverse-propensity incremental-gain
  curve. Qini is the area between that curve and the random-targeting line;
  both use the known randomized pooled treatment propensity (2/3).
- Baselines are fixed before outcome scoring: a deterministic random ranking,
  shortest recency first, and highest historical spend first.

## Interpretation limits

Uplift deciles are noisy randomized subgroup contrasts, not individual
treatment-effect calibration. AUUC and Qini are ranking diagnostics, not
proof of profitable targeting. Comparing many learners, configurations,
seeds and baselines can create optimistic patterns even on OOF predictions.
The validation ranking diagnostics should be treated as descriptive evidence,
not a second validation-based promotion criterion.

The sealed historical test partition is not used in this phase. The existing
one-shot randomized holdout result remains immutable. Confirmation requires a
new independent randomized campaign with pre-specified policy, population,
budget, outcome and analysis plan.

## Run

```bash
python scripts/run_phase2_uplift_diagnostics.py
```

The script writes or refreshes `reports/phase2_uplift_diagnostics.json`.
Reported AUUC/Qini values are integrated using the full-resolution curves;
only the serialized curve coordinates are downsampled to at most 101
evenly spaced points (with endpoints retained) to keep the repository report
compact.
