# Randomized retention experiment protocol

## Objective and estimand

Estimate whether a specific retention intervention increases 90-day contribution per eligible customer compared with business as usual.

Primary estimand: intention-to-treat (ITT) difference in mean 90-day contribution between all customers assigned to treatment and all customers assigned to control.

```text
ITT = mean(contribution_90d | assigned treatment)
    - mean(contribution_90d | assigned control)
```

The ITT denominator is every eligible randomized unit, not only customers who received, opened, clicked or redeemed an offer.

## Design

1. Define the eligible population before randomization. Record inclusion/exclusion rules and suppressions.
2. Define one treatment: offer, channel, timing, frequency and expiry. Do not combine materially different interventions in one arm.
3. Randomize at the true interference unit (customer, account or household). Keep the assignment immutable.
4. Use business-as-usual/no incremental retention contact for the control arm.
5. Specify the allocation ratio in advance (commonly 50:50) and log assignment timestamp and assignment probability.
6. Stratify or block randomization only on pre-treatment variables such as historical contribution band, recency band or channel. Preserve allocation metadata.
7. Record actual offer delivery/exposure separately from assignment. Analyze original assignment (ITT), not exposure-selected customers.

## Primary outcome

Use a fixed 90-day period beginning at assignment. Calculate contribution after discounts, returns and all agreed variable costs:

```text
net revenue after discounts and refunds
- COGS
- fulfilment
- payment fees
- service costs
- refund-handling costs
- campaign/contact delivery costs
```

A non-purchaser has a zero revenue outcome, not a missing customer. Include every randomized eligible customer. Do not silently drop non-openers, non-redeemers, customers with no orders or customers with negative contribution.

Pre-register the accounting definition for returns, COGS reversals, discounts, payment refunds and campaign costs to avoid double counting. Confirm whether fixed overhead is excluded from incremental contribution.

## Sample size and stopping

Use a historical or pilot estimate of the standard deviation of 90-day contribution and agree a minimum detectable effect in GBP before launch. The codebase includes an equal-arm normal-approximation sample-size helper:

```python
from causal_ai.retail_experiments import calculate_equal_arm_sample_size

plan = calculate_equal_arm_sample_size(
    standard_deviation_gbp=30.0,
    minimum_detectable_effect_gbp=10.0,
    alpha=0.05,
    power=0.80,
)
```

Inflate the estimate for attrition, clustering, multiple comparisons and any planned stratification. Do not stop early based on observed p-values; predefine duration, sample size and any safety stopping rule.

## Analysis and decision

After all 90-day outcomes are complete:
- verify one row per randomized unit and complete outcomes;
- inspect treatment/control counts and sample-ratio mismatch;
- compare mean contribution by original assignment;
- report treatment-minus-control ITT, confidence interval, Welch p-value and arm sizes;
- inspect pre-registered guardrails such as complaints, unsubscribes, refunds and opt-outs;
- describe positive evidence only when the confidence interval and experiment-integrity checks support it.

The reusable analyzer is:

```bash
python scripts/analyze_retention_experiment.py \
  --input /secure/path/retention_experiment.csv \
  --output /secure/path/retention_experiment_itt.json
```

A positive ITT estimate is evidence for the tested intervention, population, channel and time period. It is not automatically transferable to a different customer segment or campaign. Replicate on a later randomized holdout before broad rollout.

## Reporting boundary

Predictive inactivity risk can help define hypotheses or pre-stratification. It is not an individual treatment effect and must not replace randomization. Do not use a predictive churn score to report causal uplift or profit.
