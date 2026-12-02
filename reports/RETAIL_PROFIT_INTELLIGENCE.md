# Retail Customer Profit Intelligence

## Product objective

Turn retail transaction data into an evidence-controlled customer decision workflow. The product separates observed sales, predictive customer forecasts, assumption-based unit economics and randomized causal evidence.

## Public dataset

The public demonstration uses UCI Online Retail II (dataset 502), a two-year UK online-retail transaction dataset. The UCI workbook contains 1,067,371 rows across two worksheets. After customer-ID, date, product and transaction validation, the current build retains 824,293 customer transaction lines and 5,939 customers.

Citation: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C5CG6D. Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii.

The UCI licence is CC BY 4.0. The ingestion script retains returns and cancellation lines as negative net revenue. Gross sales exclude negative quantities. Missing customer IDs are excluded from customer-level modeling and counted in the data profile.

## Transaction economics

- Gross sales = sum of positive quantity × unit price.
- Refund value = absolute value of negative quantity × unit price.
- Net sales = signed quantity × unit price, summed across invoice lines.
- Positive net invoice = invoice whose aggregated net sales are greater than zero.

The dataset does not include COGS, fulfilment, payment fees, contact costs, service costs, acquisition spend or full accounting adjustments. Net sales are not gross profit or contribution.

## Customer snapshots and outcomes

For each snapshot date:
- Features use transactions strictly before the snapshot date.
- The feature window is the previous 180 days.
- Inactivity label window is the following 90 days.
- Inactivity = no positive-net invoice in the next 90 days.
- Repeat purchase = at least one positive-net invoice in the next 90 days.
- The direct revenue target is signed customer net revenue during the same 90-day horizon, including zero-purchase and return-only customers.

The word "churn" in this public dataset means observed inactivity over a defined 90-day window. It is not contractual subscriber churn.

## Rolling-origin evaluation design

Development snapshot origins are:

- 2010-06-01
- 2010-08-30
- 2010-11-28
- 2011-02-26
- 2011-05-27

Each successive origin is separated by at least the 90-day label horizon. The pipeline performs four expanding-window validation folds. For every fold, the training set contains only earlier snapshots whose 90-day labels have fully matured by the validation date.

The final holdout is 2011-09-01. All development labels mature before this date. The final holdout is not used for candidate selection, Platt probability calibration, revenue calibration or customer-score model fitting. The customer-score file is generated from the final-holdout feature snapshot using models fit on development data only.

Retention candidates are a recency-only logistic benchmark, a regularized full-feature logistic model and histogram gradient boosting. Selection uses mean fold average precision, with mean Brier score as a tie-breaker. A Platt calibrator is fit using the selected model's pooled rolling-origin out-of-fold probabilities. The final holdout reports calibrated ranking, probability error, log loss, calibration gap and top-decile concentration, alongside a calibrated recency-only model and a development-prevalence prior.

Revenue candidates include zero, development mean, development median, historical run-rate and two regularized histogram-gradient-boosting regressors. Selection uses mean fold MAE. When a fitted model is selected, a one-dimensional linear calibration step is fit only on its rolling-origin out-of-fold predictions. The final holdout reports raw and calibrated errors against the mean, median, zero and historical run-rate references.

Customers may appear in more than one snapshot. This is a repeated-customer temporal forecasting design, not a claim of unseen-customer generalization. Rolling fold results are development evidence; the later final holdout is the primary final predictive evaluation.

## Predictive recommendation gate

Customer-level predictive recommendations remain disabled unless the final holdout satisfies all benchmark checks:

- Retention average precision exceeds both prevalence ranking and the recency-only benchmark.
- Calibrated retention Brier score beats both the development-prevalence prior and calibrated recency-only comparator.
- Average predicted inactivity probability is within 10 percentage points of observed prevalence.
- The highest-risk decile has inactivity lift above one.
- The direct revenue forecast beats development-mean, development-median, historical run-rate and zero-revenue baselines on MAE.

Passing these checks would establish only a predictive-quality gate. It would not establish campaign incrementality, realized ROI or causal uplift.

## Decision and economics layer

### Retention

A churn-risk probability is not a treatment effect. The prior save-rate × risk × revenue scenario is not a validated retention policy and is no longer presented as a customer-targeting recommendation. Retention decisions require randomized treatment/control assignment and measured incremental contribution after variable campaign costs.

### Customer acquisition

The CAC affordability calculator remains assumption-based. The public data has no channel attribution or acquisition spend and cannot provide observed CAC or lifetime contribution.

### Discounts

The discount calculator is a break-even arithmetic scenario only. The transaction data has no randomized price/discount assignment and cannot identify causal price elasticity.

## Randomized contribution measurement

For a company trial, define contribution per eligible randomized customer over a fixed 90-day outcome window:

```text
contribution_90d =
    net_revenue_after_discounts_and_refunds
    - COGS
    - fulfilment
    - payment fees
    - service costs
    - refund-handling costs
    - campaign/contact costs
```

Estimate the intent-to-treat effect as mean treatment contribution minus mean control contribution, retaining all eligible assigned customers including those with zero purchases. Report the per-eligible-customer difference, confidence interval, p-value, sample-ratio-mismatch diagnostics and both arm sizes.

See:
- `docs/RETAIL_COMPANY_DATA_CONTRACT.md`
- `docs/RETAIL_RANDOMIZED_EXPERIMENT_PROTOCOL.md`
- `data/templates/retail_retention_experiment_template.csv`

Run the analysis with:

```bash
python scripts/analyze_retention_experiment.py \
  --input /secure/path/retention_experiment.csv \
  --output /secure/path/retention_experiment_itt.json
```

Do not place company customer data or experiment outcomes in this public repository.

## What must be added before a company can demonstrate profit

1. Finance-approved time-varying product COGS and variable fulfilment, payment, service and return-handling costs.
2. Complete customer-level net-revenue and cost outcomes over a fixed horizon.
3. Eligibility and immutable randomized treatment assignment, with actual exposure recorded separately.
4. Complete outcomes for every randomized eligible unit, including non-purchasers.
5. A pre-registered primary contribution outcome, sample size, analysis window and stopping rule.
6. A later randomized policy holdout before scaling.

Never describe public-data net sales as profit, assumed scenario outputs as realized ROI, or predictive risk as causal uplift.
