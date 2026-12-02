# Retail data requirements for a company deployment

## Current public-data demonstration

The public demonstration uses UCI Online Retail II. It supports transaction, product, refund and customer-history analysis. It does not contain true unit cost, contribution margin, acquisition channels/cost, marketing exposure, randomized offers or inventory-on-hand.

## Minimum company data model

### Orders and items

| Field | Purpose |
|---|---|
| order_id, order_line_id | Stable order/line grain |
| customer_id | Secure customer join key |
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

Calculate contribution using the finance-approved accounting definition. Avoid mixing list price with realized price, and avoid subtracting refunds or discounts twice.

### Acquisition and marketing

Capture channel/source, campaign ID, spend, click/exposure, customer eligibility, assignment, send timestamp, per-contact cost and suppression/consent state. CAC needs attributable acquisition spend divided by newly acquired customers under an agreed attribution method.

### Experimental outcomes

For retention or discount optimization, retain randomized assignment and actual exposure separately. Include treatment, control/holdout, eligibility criteria, campaign timestamp, offer/discount, fixed outcome window, net revenue, variable costs and incremental contribution. Keep treatment assignment immutable.

## Validation requirements

- Use event-time splits, not random row splits, for future customer outcomes.
- Freeze feature cutoffs before each outcome horizon.
- Prevent post-treatment and post-outcome variables from entering features.
- Keep a later randomized holdout for final policy evaluation.
- Compare against current business-as-usual and a no-contact policy.
- Report confidence intervals, sample sizes, baseline performance and segment calibration.
- Include margin, contact cost, refund and acquisition-cost uncertainty in scenario sensitivity.
- Monitor drift, missing IDs, currency consistency and return/cancellation rates.

## Privacy and deployment

The public demo's customer IDs come from a published research dataset. Real company customer-level data and scores must never be committed to a public Git repository. Store identifiers in a restricted environment, use pseudonymous keys in analytics outputs, apply role-based access, retention controls and the company's privacy/consent requirements.
