# Results source of truth

## Canonical output

Generate the portfolio-facing results snapshot with python scripts/build_authoritative_results.py. Verify it without rewriting the file using python scripts/build_authoritative_results.py --check. This check compares parsed JSON values, so equivalent number representations do not create false CI failures.

The generated file is `reports/authoritative_results.json`. It is the canonical
machine-readable summary for the current Hillstrom experiment. The generator
checks the ATE/AIPW spend estimates and recomputes the policy-superiority flag
from every reported cross-fit IPW and doubly-robust confidence interval. It
fails rather than silently accepting a contradictory decision.

## Source hierarchy

| Question | Authoritative source | Supporting detail |
|---|---|---|
| Average treatment effect and randomization balance | `reports/advanced_statistics.json` | `reports/full_evaluation.md` |
| Uplift model policy performance | `reports/benchmark_reconciliation.json` | `reports/repeated_seed_benchmark.json`, `reports/crossfit_policy_evaluation.json` |
| Spend prediction versus baseline | `reports/spend_prediction.json` | `reports/spend_prediction_repeated_seed.json` |
| Business decision | `reports/authoritative_results.json` | `docs/DECISION_BRIEF.md` |

The detailed source reports remain available for audit. They are not separate
competing executive summaries. Regenerate the reconciliation before the
authoritative snapshot whenever either the repeated-seed or cross-fit benchmark
is rebuilt.

## Current interpretation

- The pooled randomized email assignment increased average spend by about
  **$0.597 per customer**; the 95% interval is approximately **$0.376 to $0.817**.
- The current uplift policies have **not** established superiority over
  email-everyone at any evaluated contact budget.
- The spend predictor's MAE is modestly lower than its training-mean baseline,
  but RMSE is marginally worse and R-squared is approximately zero. It is not
  a convincing predictive improvement.
- The dataset contains spend, not contribution margin or campaign contact
  cost. No actual-profit claim is supported.

Repeated splits are not independent replications. Cross-fit bootstrap intervals
condition on out-of-fold predictions and do not include complete model-refit or
model-selection uncertainty. Any model or budget selected after inspecting the
reported grid needs prospective randomized confirmation.
