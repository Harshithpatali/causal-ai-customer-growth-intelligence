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

Retention candidates are a recency-only logistic benchmark, a regularized full-feature logistic model and histogram gradient boosting. Selection uses mean fold average precision, with mean Brier score as a tie-breaker. Probability calibration is selected separately: identity/raw probabilities, a prevalence-based logit intercept shift and Platt logistic calibration are compared using forward-chained development folds. For each calibration-validation fold, the calibration map is fit only on earlier out-of-fold predictions and evaluated on a later development fold. The selected map is refit on development OOF predictions only. The final holdout reports ranking, Brier score, log loss, calibration gap, expected calibration error and top-decile concentration, alongside a separately calibrated recency-only benchmark and a development-prevalence prior. Pooled OOF metrics from the final calibrator's own fitting rows are marked as in-sample diagnostics, not independent evidence of calibration transfer.

Revenue candidates include zero, development mean, development median, historical run-rate, a smoothed customer activity-segment median, a segment-adjusted run-rate and two regularized histogram-gradient-boosting regressors. Segment definitions use only pre-snapshot recency and order-frequency features; segment target statistics and adjustments are learned from each training fold only. Revenue-only features add 30-day and 90-day measures, prior-90-day comparisons, momentum, return share, order value and forecast-horizon midpoint seasonality. Retention features remain unchanged. Candidate selection uses mean fold MAE. The final holdout reports baseline comparisons, target-tail diagnostics and segment-level errors after selection; those final-holdout diagnostics are descriptive only and are not fed back into model or feature selection.

Customers may appear in more than one snapshot. This is a repeated-customer temporal forecasting design, not a claim of unseen-customer generalization. Rolling fold results are development evidence; the later final holdout is the primary final predictive evaluation.

### Interpreting the revenue benchmark

The historical run-rate is deliberately difficult to beat: it preserves each customer's own observed 180-day net-revenue level and scales it to the 90-day forecast horizon. The target is heterogeneous across customers and time; aggregate averages can be dominated by a small upper tail, while absolute-error tree loss estimates a conditional median and can shrink forecasts toward lower values. The report therefore describes the proportion of zero/negative/positive outcomes, selected quantiles and top-1% concentration in positive revenue, and compares segment medians and segment-level run-rate corrections before relying on a more complex model. The run-rate remains selected unless a candidate improves MAE across development folds.

## Latest UCI evaluation snapshot — 2 December 2026

The latest full-data build uses the final 1 September 2011 holdout once. The holdout is used for the final report and release gate, not for tuning.

### Probability calibration

Forward-chained development comparisons selected the **identity (raw probability) map**:

| Calibration option | Mean development-fold Brier | Mean log loss |
|---|---:|---:|
| Identity | 0.18984 | 0.56682 |
| Prior logit shift | 0.20057 | 0.59326 |
| Platt logistic | 0.20018 | 0.58673 |

On the final holdout, identity probabilities have Brier 0.18947, expected calibration error 0.08948 and a mean-probability gap of +8.90 percentage points. The earlier pooled Platt approach had Brier 0.20612 and a +14.58 pp gap. The new process did not choose a correction that worsened development Brier/log loss. This is a better transfer decision, not proof that probabilities are perfectly calibrated: the predicted holdout mean is still 0.667 versus observed inactivity prevalence 0.578.

The overall predictive recommendation gate remains **closed** because the revenue candidate does not beat the historical run-rate on the final holdout.

### Revenue forecast

Development-fold mean MAE was £359.28 for the segment-adjusted run-rate, £380.04 for the plain historical run-rate, £389.62 for the segment-median baseline and £416.43 for histogram gradient boosting with absolute-error loss. Therefore, development-only selection chose the segment-adjusted run-rate.

On the untouched final holdout, however, that segment correction did not transfer: its MAE is £364.83 (WAPE 72.97%), compared with £353.55 (WAPE 70.71%) for the plain historical run-rate. The selected forecast's mean prediction is £238.68 against a £499.35 mean actual, so it underpredicts by £260.68 per customer. The basic run-rate underpredicts by £182.88. The segment-median baseline is weaker still (MAE £446.20).

The target is markedly zero-inflated and right-tailed: 57.45% zero outcomes, 0.51% negative outcomes, median £0, and the top 1% of positive-revenue customers account for 28.19% of positive revenue. This explains why a pooled median-style forecast can sit far below the arithmetic mean, while also showing that recency/frequency segment adjustments are not sufficient to fix the large-customer tail or late-period demand shift. Keep the plain run-rate as the honest benchmark; do not claim the segment correction improved final predictive performance.

### Assumption-based contribution sensitivity

For 12 June–9 December 2011, the base scenario contribution is £1,177,605 (22.16% of gross sales). The 27-combination grid (COGS 58–68%, returned-stock recovery 50–85%, fulfilment 0.75–1.25×) ranges from £757,953 to £1,579,745, or 14.27–29.73% of gross sales. Average contribution across the other two factors moves by approximately £507k across the COGS range, £236k across the fulfilment range and £79k across the recovery range. COGS is therefore the dominant assumption in this grid.

All grid cases remain positive under these modeled costs, but this does **not** establish that the retailer was profitable. Actual COGS, fulfilment, service, payment, return costs, marketing spend, overhead and other accounting adjustments are unavailable. The grid is sensitivity to assumptions only.


## Predictive recommendation gate

Customer-level predictive recommendations remain disabled unless the final holdout satisfies all benchmark checks:

- Retention average precision exceeds both prevalence ranking and the recency-only benchmark.
- Calibrated retention Brier score beats both the development-prevalence prior and calibrated recency-only comparator.
- Average predicted inactivity probability is within 10 percentage points of observed prevalence.
- Calibration method is selected using forward-chained development-only Brier/log-loss comparisons; final holdout calibration diagnostics are not used to retune it.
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
