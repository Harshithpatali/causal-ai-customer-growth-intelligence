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


## Company customer prediction and contribution data

The experiment CSV above is for randomized retention analysis. Customer prediction requires a separate enriched order-line history file. The blank schema is data/templates/company_transaction_lines_template.csv.

### Enriched order-line file (one row per order line)

| Column | Definition |
|---|---|
| customer_id | Stable pseudonymous customer key |
| order_id, order_line_id | Unique order and line identifiers |
| order_timestamp | Actual order event timestamp |
| product_id | Stable product/SKU identifier |
| quantity | Signed quantity; negative values represent returns |
| net_revenue | Line revenue after discounts and refunds, in the stated currency |
| cogs | Signed, finance-approved COGS adjustment for this line |
| fulfilment_cost | Variable fulfilment/pick-pack/delivery cost |
| payment_fee | Variable payment processing cost |
| service_cost | Variable customer support cost allocated to this line |
| refund_handling_cost | Variable return/refund processing cost |
| currency | One currency per uploaded file |

Optional descriptive fields include campaign_cost, acquisition_channel, region and customer_segment. Campaign/contact cost for non-purchasers must not be inferred from order rows; use the randomized experiment file above, which retains zero-purchase customers.

Contribution is calculated as net_revenue minus signed COGS, fulfilment, payment, service and refund-handling cost. Net revenue must already include discount and refund effects. COGS adjustments for returned inventory must follow Finance's signed-cost policy. Do not subtract a refund or discount twice. This is operating contribution under the supplied variable-cost definition, not accounting operating profit or fully loaded profit.

### Temporal model protocol

The company model creates 180-day customer-history features and predicts:
- whether a customer places a positive-net order in the next 90 days;
- that customer's realized 90-day operating contribution, including zero for customers with no future transaction.

Snapshots are spaced by the label horizon. Model choice uses expanding-window development folds. The latest mature snapshot is held out and evaluated once. Customer scores are diagnostics; they must not be used for targeting unless both the purchase-probability and contribution-prediction release gates pass. Passing predictive gates still does not establish the causal value of a retention treatment.

### Inventory snapshot file

The optional blank schema is data/templates/company_inventory_snapshot_template.csv. It requires one latest row per product with snapshot_timestamp, on_hand_units, on_order_units, lead_time_days and safety_stock_units. The first planning release estimates recent daily sales velocity and calculates reorder quantity from inventory position. It is not stock-out-adjusted demand forecasting.

### Privacy and financial governance

Use pseudonymous customer IDs and upload only to a restricted deployment approved by the company. Do not commit filled company data, customer predictions or financial outcomes to GitHub. Confirm cost allocation, currency, refund treatment and contribution definition with Finance before interpreting results.
