# Model card: two-part spend prediction and exploratory uplift research

## Intended use

This repository is an educational research workflow for analyzing a historical randomized email experiment. The spend prediction model is a cross-sectional outcome predictor. The uplift models are exploratory estimates for ranking policies on a randomized holdout.

**Not approved for live campaign targeting, customer-level causal claims, profit forecasting, or production allocation.**

## Data and target

- Dataset: Hillstrom / MineThatData Email Analytics Challenge (2008), 64,000 randomized observations.
- Treatment: pooled Mens E-Mail and Womens E-Mail versus No E-Mail for the primary binary analysis.
- Predictors: pre-treatment customer attributes only.
- Spend contains a large mass at zero and a right-skewed positive tail.

## Spend model architecture

The spend predictor is a two-part hurdle model:
- Purchase occurrence: HistGradientBoostingClassifier for P(spend > 0 | X).
- Positive-spend severity: HistGradientBoostingRegressor on log1p(spend) for positive observations, with a Duan smearing correction.
- Expected spend: purchase probability × conditional positive-spend mean.
- Evaluation: disjoint train/calibration/test partitions, five random seeds, training-mean baseline, occurrence metrics, positive-severity metrics, overall spend metrics, and arm-stratified split-conformal residual intervals.

The hurdle predictor estimates outcome levels. It is not itself a causal model and does not identify individual treatment effects.

## Uplift models and policy estimators

T-, S-, and X-learners rank customers by model-implied expected-spend differences. Random, recency-first, and historical-spend-first strategies are comparison baselines. Policies are evaluated across multiple contact budgets, with subgroup and creative-specific diagnostics.

Policy values are reported using:
- Horvitz-Thompson inverse-propensity weighting (IPW).
- A doubly-robust (DR) score using outcome nuisance models trained on the training partition and evaluated on the independent randomized holdout.
- Paired bootstrap intervals for policy contrasts against emailing everyone.

The repeated-seed benchmark measures split sensitivity on the same historical data, not independent replication. Bootstrap intervals condition on fitted models and do not capture all model-training or model-selection uncertainty.

## Current evidence

The latest reproducible values are maintained in [the full evaluation report](full_evaluation.md) and the machine-readable reports. The randomized average treatment effect is positive, but the latest global-ranking T-learner policy reliability checkpoint underperforms email-everyone on the historical holdout at its 66.7% reference budget. Model rankings and budget outputs are exploratory. No policy is approved for production.

## Known risks

- Purchase occurrence and positive-spend severity can each be poorly calibrated even when their product appears reasonable.
- Log-scale severity modelling with smearing is an approximation to the conditional arithmetic mean.
- Conformal coverage is marginal under exchangeability and is not a guarantee for each subgroup.
- Individual causal effects are not observable; model-implied scores can be noisy or unstable.
- Policy bootstrap intervals are conditional on the fitted policy and nuisance models.
- The two email creatives are pooled for the primary binary estimand.
- Spend is not profit; costs and contribution margins are not present in the data.

## Required evidence before deployment

1. Freeze the model, policy, contact budget, outcome window, and analysis plan before a prospective test.
2. Compare the candidate policy with email-everyone, email-nobody, and business-rule baselines in a new randomized population.
3. Pre-specify a primary business outcome (preferably incremental contribution margin, not spend alone), guardrails, and stopping rules.
4. Report intention-to-treat effects, policy-value contrasts, uncertainty, subgroup checks, and implementation costs.
5. Require replicated positive incremental value and operational monitoring before any production claim.


## Additional model validation

A known-ground-truth Monte Carlo suite is available at `scripts/run_synthetic_uplift_validation.py`. It tests the implemented meta-learners under a simulated randomized data-generating process with heterogeneous effects, zero inflation and heavy-tailed positive spend. It reports treatment-effect rank correlation and calibration, policy regret against an oracle, IPW bias and optimism from selecting among learners on validation data. These synthetic results are implementation diagnostics, not empirical estimates about Hillstrom customers.

The Hillstrom data do not contain a repeated future-period spend target. The standalone hurdle model is therefore a cross-sectional outcome predictor, not a future-spend forecaster. Purchase occurrence and positive-spend severity must be reported separately; weak occurrence ranking and sparse positive outcomes limit the usefulness of the combined point prediction. No individual score is approved for campaign targeting.
