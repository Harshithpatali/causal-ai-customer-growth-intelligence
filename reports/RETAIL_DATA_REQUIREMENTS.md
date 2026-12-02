# Retail data requirements for a company deployment

## Current public-data demonstration

UCI Online Retail II supports historical transaction, product, return and customer-history analysis. It does not contain true unit cost, contribution margin, acquisition channels/cost, marketing exposure, randomized offers or inventory-on-hand.

## Minimum company data model

### Orders and items

| Field | Purpose |
|---|---|
| order_id, order_line_id | Stable order/line grain |
| customer_id | Restricted customer join key |
| order_timestamp | Point-in-time features |
| product_id, quantity, unit_price | Product-level sales |
| discount_amount | Net realized price |
| refund_quantity, refund_amount | Return-adjusted economics |
| currency | Currency-safe aggregation |

### Unit economics

| Field | Purpose |
|---|---|
| product_id, effective_from/to | Time-varying cost matching |
| unit_cogs | Product contribution |
| fulfilment_cost | Variable delivery/pick-pack |
| payment_fee | Variable transaction cost |
| return_handling_cost | Net return economics |
| service_cost | Variable customer support cost |
| campaign/contact_cost | Incremental treatment delivery costs |

Use finance-approved accounting definitions. Net revenue must already reflect discounts and refunds; do not subtract these twice. Align COGS reversals and returned-stock recoveries to finance policy. Keep fixed overhead separate from contribution unless the business explicitly defines a fully loaded metric.

### Randomized retention experiment

The analysis input is one row per eligible randomized unit after the fixed outcome window has closed. The required fields are described in `docs/RETAIL_COMPANY_DATA_CONTRACT.md` and the blank template is `data/templates/retail_retention_experiment_template.csv`.

Include:
- experiment ID, randomization-unit ID and pseudonymous customer ID;
- eligibility, immutable assignment arm, assignment timestamp and expected allocation ratio;
- fixed outcome start/end timestamps (90 days from assignment);
- net revenue after discounts/refunds;
- COGS, fulfilment, payment, service, refund-handling and campaign/contact costs;
- outcome completeness, including explicit zero outcomes for non-purchasers;
- actual offer exposure as a separate compliance field, never as a replacement for assigned arm.

The primary analysis is intent to treat (ITT): compare average 90-day contribution by original assignment. Do not drop customers who did not open, receive or redeem the offer; retain them in their assigned group. A missing or incomplete outcome is a data-quality failure, not a customer to silently exclude.

### Acquisition and marketing

Capture channel/source, campaign ID, attributable spend, eligibility, exposure, assignment, send timestamp, per-contact cost and suppression/consent state. CAC requires an agreed attribution method and a defined new-customer denominator.

## Validation requirements

- Use event-time splits, not random row splits, for future customer outcomes.
- Freeze features before each outcome horizon.
- Prevent post-treatment and post-outcome variables from entering predictive features.
- Keep the final temporal forecasting holdout separate from model selection and calibration.
- For randomized tests, preserve the original assignment and include all eligible randomized units.
- Pre-register one primary contribution outcome and the analysis horizon.
- Check sample-ratio mismatch, missing outcomes, contamination and outcome-window completeness.
- Report arm sizes, confidence intervals, p-values, segment results and baseline performance.
- Monitor drift, missing IDs, currency consistency, refunds and cost-data coverage.

## Privacy and deployment

The public demo IDs come from a published research dataset. Real company customer-level data, contribution outcomes and experiment assignment data must never be committed to a public Git repository. Keep identifiers in a restricted environment, use pseudonymous keys in analysis files, apply role-based access and follow company privacy, consent and retention controls.


## Company-specific prediction and contribution modelling

The public UCI source remains the reference business case. For company use, provide a separate cost-enriched transaction-line CSV following data/templates/company_transaction_lines_template.csv.

The company-specific model requires transaction-level customer history plus signed COGS, fulfilment, payment, service and refund-handling costs. It constructs point-in-time customer features, predicts positive-net purchase probability and forward 90-day contribution, and evaluates both models using expanding-window development folds plus a final later holdout.

The contribution target includes customers with no future orders as zero where they have no future transaction lines. It does not include campaign-contact costs for non-buyers; estimate campaign economics with the randomized experiment protocol and retain all assigned customers, including non-purchasers. Never interpret predictive scores as incremental treatment effects.

Optional inventory data follows data/templates/company_inventory_snapshot_template.csv; reorder suggestions include on-hand and on-order quantities and clearly identify their recent-sales-velocity assumption.


## Portfolio financial scenario (public data only)

When company records are unavailable, do not fabricate company-specific finance data or imply that public sales are profit. The portfolio pipeline instead builds deterministic conservative/base/upside cost scenarios from observed UCI order events. See docs/PUBLIC_ECONOMICS_SCENARIO.md for the assumptions and limitations.

The public scenario can exercise the contribution modelling code path, but its contribution labels are assumption-generated. Report the holdout MAE as scenario-model performance only. The operational gate remains false until finance-approved costs and company outcomes are available. Do not synthesize treatment assignment, campaign exposure, marketing costs or inventory-on-hand to create a false appearance of company evidence.
