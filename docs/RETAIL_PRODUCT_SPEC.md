# Customer Profit Intelligence — Product Specification

## Product goal

Help an e-commerce operator understand historical customer performance, forecast future customer outcomes and eventually improve contribution through measurable incremental interventions.

## Public-data MVP

1. Observed transaction baseline: gross sales, net sales after returns, refund share, invoice metrics and product performance.
2. Customer intelligence: point-in-time history features and 90-day behavioural inactivity target.
3. Rolling-origin validation: expanding-window development folds, matured labels, development-only calibration and a final later untouched temporal holdout.
4. Retention risk: calibrated probability model compared with a recency-only benchmark and prevalence prior.
5. Direct customer revenue forecast: signed 90-day net revenue model compared with mean, median, zero and historical run-rate baselines.
6. Evidence gate: withhold customer targeting outputs unless final-holdout predictive checks pass.
7. Randomized experiment analyzer: company-data intent-to-treat estimate of incremental contribution per eligible randomized customer.

## Product principles

- Show observed, predictive, scenario and causal evidence separately.
- Never call net sales profit.
- Never call predicted inactivity probability an individual treatment effect.
- Never promote a retention policy without randomized evidence.
- Display currency, observation windows, development folds, final holdout dates and assumptions beside metrics.
- Keep company customer identifiers, costs, assignments and outcomes out of the public repository.

## Next commercial milestone

Connect finance-approved COGS and variable costs, complete eligibility and randomized assignment records, actual offer exposure and fixed 90-day customer outcomes. Estimate incremental contribution per eligible randomized customer against business-as-usual, check experiment integrity and replicate on a later holdout before scaling.
