# Policy reliability and subgroup decision analysis

This report adds a business-facing check that was missing from the earlier
subgroup analysis: the targeting policy is ranked **once across the full
randomized holdout**, then evaluated inside pre-treatment customer groups.
Customers are not re-ranked inside each subgroup. This answers a practical
question: if the business deploys one global targeting rule, how does it behave
for different kinds of customers?

## What is evaluated

- A pooled-email T-learner predicts expected-spend differences using only the
  pre-treatment features already defined in `causal_ai.data.FEATURES`.
- The global policy contacts the highest-scoring fraction of the holdout.
  The default fraction is two-thirds, matching the pooled randomized email
  assignment share.
- The same policy assignments are broken down by recency band, historical
  spend segment, acquisition channel, new-customer status and prior product
  purchase indicators.
- Within each subgroup, policy value is compared with emailing everyone using
  the known randomized assignment probability (2/3).
- A paired row bootstrap provides a 95% interval for each subgroup policy-value
  contrast. Small groups are omitted using a configurable minimum sample size.

## Treatment-effect score stability

The training split is resampled with replacement and the T-learner is refit.
For every holdout customer, the report records the distribution of predicted
uplift scores and how often that customer is selected under the fixed contact
budget. It also summarizes rank correlation and top-budget overlap across
bootstrap refits.

**Important:** these are model-score stability bands, not calibrated
confidence intervals for an individual's causal treatment effect. The
individual treatment effect is never observed in this experiment. A formal
individual CATE interval would require stronger assumptions and a method
designed for that inferential target. The bootstrap does show how sensitive the
model's ranking is to the available training sample.

## Business interpretation

The output is spend per customer, not profit. The Hillstrom data does not
contain email delivery cost, product margin or campaign operating cost. The
existing budget scenario tool can accept those assumptions, but its output
must remain labelled as a scenario rather than realized profit.

The report is exploratory and based on one historical randomized experiment.
It is not external validation or evidence that the policy will generalize to a
new company, campaign or time period.

## Rebuild

```bash
python scripts/run_policy_reliability.py --seed 42 --bootstrap 100
pytest -q
```

The generated file is `reports/policy_reliability.json`.
