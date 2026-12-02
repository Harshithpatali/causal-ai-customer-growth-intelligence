# Identification, validation and limitations note

## Authoritative methodology and results

This note is a limitations-focused companion to the [methodology and results source of truth](SOURCE_OF_TRUTH.md) and [canonical machine-readable results](authoritative_results.json). The README, decision brief, model card, and this note must describe the same implemented pipeline. Regenerate the canonical snapshot after rebuilding its source reports:

```bash
python scripts/run_benchmark_reconciliation.py
python scripts/build_authoritative_results.py
python scripts/update_evaluation_reports.py
```

The canonical JSON is the source for executive numeric summaries. Detailed benchmark JSON files and the full evaluation report remain the audit trail for estimator-specific results.

## Project and estimand

This project analyzes the public Kevin Hillstrom / MineThatData 2008 randomized email experiment (64,000 observations). The primary intention-to-treat estimand compares assignment to the pooled mixture of Mens E-Mail and Womens E-Mail against No E-Mail. Pooling defines a mixture intervention; it does not identify creative-specific effects, the effect of opening an email, or an individual's latent treatment effect.

## Identification assumptions

1. Random assignment / exchangeability under the documented experiment mechanism.
2. Consistency between assigned campaign condition and observed outcome.
3. Positivity: pooled email propensity 2/3 and no-email propensity 1/3.
4. No interference between customers; household/social spillovers are not measured.
5. Correct measurement of visit, conversion, and spend in the experiment window.
6. Only pre-treatment covariates are used as features. Opens, clicks, visits, and conversion are post-assignment and are not adjustment controls for the total assignment effect.

In this randomized design, the unadjusted difference-in-means is the design-based ATE estimator. Balance diagnostics are useful but cannot prove the assignment mechanism or no interference.

## Implemented estimators and models

The current repository implements:
- Welch difference-in-means and confidence intervals for continuous spend.
- Two-proportion inference for binary outcomes.
- A two-part spend/hurdle predictor (purchase occurrence × positive-spend severity), which is outcome prediction, not a causal estimator.
- T-, S-, and X-learner uplift benchmarks, plus an R-learner benchmark and a consensus rank policy.
- Inverse-propensity-weighted (IPW) and doubly-robust (DR) policy-value estimators on randomized holdouts.
- A cross-fitted AIPW estimate for the pooled randomized spend contrast.
- Repeated-seed split-sensitivity diagnostics, paired bootstrap policy contrasts, budget curves, subgroup/creative diagnostics, and exploratory Qini/AUUC ranking diagnostics.
- A contribution-scenario engine with equal-cost sorting and exact 0/1 knapsack allocation for variable costs.

The DR estimator is a doubly robust score/policy-value evaluation with trained outcome nuisance models. It is not evidence of an observational doubly robust learner under arbitrary confounding. No propensity-score matching or causal forest is claimed. Detailed estimator definitions and numerical results are in the [full evaluation report](full_evaluation.md) and underlying benchmark JSONs.

## Canonical randomized results

The current canonical snapshot records:
- Spend ATE: **+$0.596796 per customer**, 95% CI **[+$0.376185, +$0.817407]**.
- Cross-fitted AIPW spend ATE: **+$0.593880 per customer**.
- Conversion ATE: **+0.495457 percentage points**.
- Visit ATE: **+6.088196 percentage points**.
- Largest absolute baseline standardized mean difference: **0.015321**.
- Five repeated seeds and five cross-fitting folds; no tested policy has a positive lower 95% confidence bound versus email-everyone across the evaluated policy grid.

These results concern average spend/response in one historical experiment. They do not establish model superiority, individual causal effects, modern campaign performance, or realized profit.

## Limitations and required validation

- Repeated seeds reuse one dataset and are split-sensitivity checks, not independent experiments or external validation.
- Cross-fit bootstrap intervals condition on out-of-fold predictions and omit full model refitting/model-selection uncertainty.
- Customer-level potential outcomes and individual effects are not observed.
- Subgroup diagnostics are exploratory; multiplicity and effective sample sizes limit confirmatory interpretation.
- Contact cost and contribution margin are assumptions absent from the dataset. Allocations are sensitivity scenarios, not financial recommendations.
- A prospective randomized experiment on a new eligible population is required before operational deployment claims.
- For a future observational deployment, define a DAG and adjustment set before fitting, assess overlap/effective sample size, compare appropriate estimators, and perform explicit unmeasured-confounding sensitivity analysis. The randomized Hillstrom dataset cannot identify those observational biases.

## Summary

The defensible conclusion is that pooled email assignment increased average spend in the historical randomized experiment, while the tested uplift policies have not demonstrated superiority over email-everyone. Individual scores and budget allocations remain exploratory.
