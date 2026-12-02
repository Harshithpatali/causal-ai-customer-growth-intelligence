# Retail company data contract

## Purpose

This contract defines the minimum data needed to calculate customer contribution and estimate the incremental contribution caused by a randomized retention campaign. It is separate from the UCI public-data forecasting pipeline.

## Grain and keys

The experiment analysis file must contain exactly one row per eligible randomized unit, after the full outcome window is observed. For individual customer randomization, `randomization_unit_id` and `customer_id` will usually map one-to-one. For household or account randomization, aggregate outcomes to the assignment unit before analysis.

Required uniqueness:
- one `experiment_id` per analysis file;
- one unique `randomization_unit_id` per row;
- one unique `customer_id` per row for customer-level randomization;
- no missing assignment or financial outcome fields.

The analysis rejects duplicated units, incomplete outcome flags, invalid cost amounts and variable outcome-window lengths.

## Required experiment CSV schema

| Column | Type | Rule |
|---|---|---|
| experiment_id | string | One experiment per file |
| randomization_unit_id | string | Unique assignment unit |
| customer_id | pseudonymous string | Unique customer-level unit |
| eligible | boolean/0/1 | Must be true for every included row |
| assigned_treatment | boolean/0/1 | Immutable original assignment; 1=treatment, 0=control |
| assignment_probability | decimal, optional | Per-unit probability of treatment assignment; when present, used to calculate expected arm counts |
| assignment_timestamp | timestamp | Actual randomization time |
| outcome_start | timestamp | Must equal assignment timestamp |
| outcome_end | timestamp | Exactly 90 days after outcome_start by default |
| net_revenue_gbp | decimal | Net of discounts and refunds |
| cogs_gbp | decimal | Finance-approved cost of goods sold |
| fulfilment_cost_gbp | decimal | Variable fulfilment/delivery cost |
| payment_fee_gbp | decimal | Payment processing cost |
| service_cost_gbp | decimal | Variable support/service cost |
| refund_handling_cost_gbp | decimal | Variable return/refund handling cost |
| campaign_cost_gbp | decimal | Contact/delivery cost; exclude discount already reflected in net revenue |
| outcome_complete | boolean/0/1 | Must be true for every assigned unit |
| offer_exposed | boolean/0/1 | Optional compliance field; never defines analysis arm |

The template is `data/templates/retail_retention_experiment_template.csv`.

## Contribution definition

```text
contribution_90d_gbp =
    net_revenue_gbp
    - cogs_gbp
    - fulfilment_cost_gbp
    - payment_fee_gbp
    - service_cost_gbp
    - refund_handling_cost_gbp
    - campaign_cost_gbp
```

Finance must approve component definitions and confirm that refunds and discounts are reflected exactly once. For a customer with no orders in the 90-day period, set net revenue and applicable transactional costs to zero, but still retain their row and assignment.

## Analysis

Run:

```bash
python scripts/analyze_retention_experiment.py \
  --input /secure/path/retention_experiment.csv \
  --output /secure/path/retention_experiment_itt.json \
  --treatment-share 0.50 \
  --outcome-days 90
```

The analyzer:
- computes contribution per eligible randomized unit;
- estimates treatment-minus-control mean contribution (ITT);
- reports a stratified percentile-bootstrap confidence interval and Welch two-sided p-value;
- checks sample-ratio mismatch against the expected allocation;
- checks minimum arm sizes and flags whether the evidence supports positive incremental contribution.

The analysis does not fix a bad experiment design. A failed sample-ratio check, incomplete outcomes, missing randomized units or contamination must be resolved before interpreting the estimate.

## Privacy

Never commit the filled company CSV, customer identifiers, contribution outcomes or assignment records to a public repository. Keep the analysis input/output in a restricted company environment. The repository contains only the blank schema template and code.
