# Phase 1 — Statistical integrity audit

**Scope:** estimator inputs, causal estimands, policy construction, uncertainty, benchmark reconciliation, generated reporting and CI reproducibility.

## Executive finding

The project separates average treatment effects, outcome prediction and uplift-policy evaluation. The audit found correctness and reproducibility gaps that should be fixed before relying on the research outputs. The changes do not invalidate the reported positive average email effect.

## Findings and corrections

| Area | Finding | Correction |
|---|---|---|
| Binary estimator inputs | Integer casting could silently convert fractional treatment labels | Validate finite binary inputs before conversion |
| Mean/proportion inference | Non-finite values and invalid confidence levels were not consistently rejected | Shared validation and explicit degenerate-SE handling |
| AIPW inference | Zero SE returned p=0 for an exactly zero estimate | Return p=1 for zero estimate and zero SE |
| Covariate balance | Zero pooled SD with different means could be reported as SMD=0 | Reject undefined SMD |
| Dataset integrity | Supplied treatment could disagree with randomized segment | Validate treatment/segment mapping |
| Cross-fitted policy | Raw scores from different fold models were pooled and ranked together | Rank within each held-out fold; normalize within-fold ranks for pooled Qini |
| Results registry | Primary estimate/interval relationships and finite values were incompletely checked | Validate ATE arithmetic, CI containment, p-value bounds, spend metrics and conformal coverage |
| CI reproducibility | Byte-level JSON diff failed on equivalent numeric representations | Compare parsed JSON values |
| Test coverage | Edge cases were not tested | Add regression tests |

## Estimands and estimators

The primary estimand remains the intention-to-treat effect of assignment to the pooled mixture of two email creatives versus no email. The unadjusted difference in means is the design-based primary estimate under the experiment's randomization, consistency and no-interference assumptions.

Binary outcomes use a pooled two-proportion z test and unpooled Wald interval. Spend uses Welch difference-in-means and a Satterthwaite interval. AIPW is a cross-fitted sensitivity estimator using the known assignment propensity and out-of-fold outcome regressions. CUPED is a precision sensitivity analysis using pre-treatment historical spend. The primary Holm family remains visit, conversion and spend.

T/S/X/R learners estimate model-implied conditional effects; no individual treatment-effect ground truth exists in the historical experiment. The independent train/holdout benchmark remains a separate policy evaluation. Repeated seeds are split-sensitivity analyses on the same data, not independent replications.

The cross-fitted policy benchmark constructs each fold's top-k policy within that fold. The model and threshold use no outcomes from that held-out fold. Qini diagnostics use within-fold percentile-normalized scores, avoiding raw score comparisons between differently fitted fold models. Intervals remain conditional on fitted out-of-fold models and omit full model-selection uncertainty.

## Interpretation boundaries

- SMD below 0.1 is a diagnostic convention, not proof of random assignment.
- Cross-fitting is not external validation or a new experiment.
- Repeated seeds are not independent replications.
- Model/budget grid inspection can create selection optimism.
- Bootstrap intervals condition on fitted models and fixed scores.
- Subgroup results are exploratory, not customer-level causal effects.
- Spend is not profit; contact costs and contribution margins are absent.
- Prospective randomized policy validation is required before deployment.

## CI and completion gate

The CI workflow compares parsed JSON values, preventing false failures from equivalent numeric formatting while still detecting stale or changed results. Phase 1 is complete only after the test suite and research-rebuild workflow pass and all generated reports agree with the authoritative results.
