# Decision Brief — Email Experiment and Customer Growth

## Executive decision

**The pooled email assignment increased average customer spend in this historical randomized experiment. The current uplift-targeting policies have not demonstrated superiority to emailing everyone.**

**Decision:** Do not deploy the customer-level ranking as a superior targeting policy. Retain email-everyone as the benchmark and run a pre-registered randomized policy experiment before changing contact allocation.

## The experiment

The 2008 Hillstrom / MineThatData dataset contains `64,000` randomized observations across No E-Mail, Mens E-Mail and Womens E-Mail. The primary intention-to-treat contrast pools the two email creatives against no email. The pooled email assignment propensity is `2/3`; the control propensity is `1/3`.

## Canonical average treatment effects

All numeric values below are rendered from `reports/authoritative_results.json`. Rebuild that JSON before updating this brief; do not edit the figures manually.

| Outcome | Email mean/rate | Control mean/rate | ATE | 95% confidence interval |
|---|---:|---:|---:|---:|
| Visit | 16.7049% | 10.6167% | +6.0882 pp | [+5.5439, +6.6325] pp |
| Conversion | 1.0681% | 0.5726% | +0.4955 pp | [+0.3548, +0.6361] pp |
| Spend per customer | $1.2496 | $0.6528 | +$0.596796 | [+$0.376185, +$0.817407] |

Cross-fitted AIPW spend ATE: **+$0.593880 per customer**. It is close to, but not identical with, the design-based difference-in-means estimate. Both are estimates of average spend, not profit.

## Targeting decision

The canonical registry records five repeated seeds and five cross-fitting folds. Across the evaluated contact-budget and learner grid, no tested policy has a positive lower 95% confidence bound versus email-everyone under either IPW or DR evaluation.

Repeated splits reuse the same experiment. Cross-fit intervals condition on out-of-fold predictions and omit full model-selection uncertainty. They are not external replications.

**Decision:** the current targeting model is not approved as a replacement for email-everyone. A new randomized test is required before operational rollout.

## Spend prediction is not uplift validation

The canonical snapshot records:
- Training-mean baseline MAE: **$2.122388**; hurdle model MAE: **$2.061481** (2.87% lower).
- Baseline RMSE: **$15.475920**; model RMSE: **$15.477362** (marginally worse).
- Model R-squared: **−0.000188**.
- Nominal conformal interval coverage: **90%**; empirical marginal coverage: **90.08%**.

This is weak outcome prediction and does not validate individual treatment effects or uplift ranking.

## Business implications and next action

The data contain no observed email delivery cost or product contribution margin. Any net-contribution figure is a scenario result based on user-supplied assumptions, not realized profit.

1. Keep the ATE and policy-value questions separate.
2. Obtain actual contact costs and contribution-margin data.
3. Pre-register a targeted-policy versus email-everyone versus no-email randomized test.
4. Specify the primary outcome, guardrails, eligibility, sample size and stopping rule before launch.
5. Evaluate the policy on an untouched randomized sample.

## Identification and scope

The primary ATE relies on the upstream randomization, consistency, positivity, no interference and correct outcome measurement. Only pre-treatment covariates are used in uplift features. Individual potential outcomes are not observed. The project does not claim client delivery or production deployment.

**Methodology and limitations:** [Identification, validation and limitations](../reports/IDENTIFICATION_AND_LIMITATIONS.md).  
**Source hierarchy:** [Results source of truth](../reports/SOURCE_OF_TRUTH.md).


## Retail Customer Profit Intelligence product direction

The repository now includes a separate e-commerce retail product built on UCI Online Retail II. It provides observed transaction and refund economics, temporal 90-day repeat-purchase risk, conditional revenue prediction, retention budget scenarios, CAC affordability and discount break-even arithmetic.

The retail results are not mixed with the Hillstrom randomized email experiment. Online Retail II has no COGS, marketing assignment, acquisition spend or randomized offer data. Therefore the retail platform cannot currently report realized profit or causal retention/discount lift. The full assumptions and company data requirements are documented in [Retail Profit Intelligence](../reports/RETAIL_PROFIT_INTELLIGENCE.md) and [Retail Data Requirements](../reports/RETAIL_DATA_REQUIREMENTS.md).
