# Customer Profit Intelligence — Product Specification

## Product goal

Help an e-commerce operator improve contribution through better customer selection, retention planning, acquisition affordability and discount economics.

## First release capabilities

1. Observed transaction baseline: gross sales, net sales after returns, refund share, positive invoices, AOV and top products.
2. Customer intelligence: RFM-style point-in-time features, historical repeat share and 90-day behavioural inactivity risk.
3. Revenue prediction: conditional revenue among future repeat purchasers and expected 90-day revenue.
4. Retention budget planner: score × assumed save rate × conditional revenue, margin scenario and contact cost, with budget-constrained allocation.
5. Acquisition planner: contribution-LTV:CAC affordability under an explicit lifetime multiplier.
6. Discount planner: required order-volume lift to preserve unit contribution under an assumed margin.
7. Model governance: chronological split protocol, validation model selection, later test metrics and explicit evidence labels.

## Product principles

- Show observed, predictive, scenario and causal evidence separately.
- Never call net sales profit.
- Never call predicted churn probability an individual treatment effect.
- Never promote a retention or discount policy without randomized evidence.
- Display currency, observation windows, training/test cutoffs and assumptions beside business metrics.
- Keep local customer-level identifiers and scores out of public repositories for company deployments.

## Next commercial milestone

Connect company COGS, acquisition costs, campaign assignment/exposure and randomized offer outcomes. Optimize incremental contribution after all variable costs, validate against business-as-usual on a new randomized holdout, and only then support a production campaign decision.
