# Research methodology and validation protocol

## Data and estimand

The Hillstrom / MineThatData public email experiment contains 64,000 customers
randomized among no email, a men's email creative and a women's email creative.
The primary estimand pools both email arms and compares assignment to either
email with assignment to no email. The pooled treatment propensity is 2/3.
This is an intention-to-treat analysis of assignment, not email opening or
engagement.

Pre-treatment features are customer recency, historical spend, historical
product purchase indicators, customer tenure and ZIP/channel descriptors.
Post-treatment outcomes include visit, conversion and spend. Opens and visits
must not be used as covariates for the total assignment effect.

## Statistical pipeline

1. Validate schema, missingness, randomized-arm encoding and outcome ranges.
2. Report arm counts and standardized mean differences for pre-treatment
   covariates.
3. Estimate the pooled average effect with a difference-in-means estimator and
   a design-compatible confidence interval.
4. Cross-check the spend effect with AIPW using cross-fitted or external
   nuisance predictions.
5. Keep average effects, outcome prediction and heterogeneous-effect ranking
   as distinct estimands and tasks.
6. Generate uplift scores out of fold. Construct each fold's top-k policy using
   only that held-out fold's covariates and scores; do not pool raw scores across
   separately fitted fold models.
7. Evaluate fold-specific policies with the known assignment propensity using
   IPW and doubly-robust estimators.
7. Compare policy value with email-everyone using paired row-level uncertainty.
8. Keep repeated split sensitivity separate from independent experimental
   replication.

## Model selection rules

- Split by randomized arm before tuning; all preprocessing belongs inside the
  estimator pipeline.
- Tune only on training folds. Do not use the final holdout to choose features,
  hyperparameters, model family, threshold or contact budget.
- Compare spend predictions with training-mean and appropriate two-part
  baselines on the same untouched test rows.
- Compare uplift rankings with random and transparent business-rule rankings,
  then evaluate policy value against email-everyone and email-nobody.
- Report MAE, RMSE, R-squared, calibration and subgroup errors for spend
  prediction; report policy value, paired uncertainty, Qini/AUUC diagnostics
  and split stability for uplift.
- A complex model is not retained unless it improves a pre-specified primary
  metric without unacceptable degradation in other guardrails.

## Profit model

For customer i, the scenario contribution is:

`expected incremental contribution_i = estimated incremental spend uplift_i × contribution margin_i`

`expected net contribution_i = expected incremental contribution_i − contact cost_i`

The allocator applies the budget and optional contact-capacity constraints.
If a modelled lower confidence bound for uplift is supplied, conservative
eligibility requires its implied net contribution to exceed the threshold.
Margins and contact costs are assumptions because the Hillstrom data does not
provide them. This is not observed profit or validated individual causal
profit.

## Deployment gate

A targeting policy is not approved for live use until it beats the incumbent
policy in a pre-registered randomized policy experiment on an agreed primary
business outcome, with uncertainty and customer-contact guardrails.
