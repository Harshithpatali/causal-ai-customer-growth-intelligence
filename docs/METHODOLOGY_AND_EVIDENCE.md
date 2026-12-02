# Methodology, measurement and evidence policy

## Problem framing

The commercial objective is to improve profitable growth, not maximize a single prediction metric. The project follows the chain: reliable transaction data → commercial measurement → customer/product understanding → temporal forecasts → financially constrained decisions → prospective measurement.

## Data contract and grain

The source grain is invoice line. An invoice may contain multiple products; a customer may place multiple invoices. The source fields include invoice number, stock code, description, quantity, invoice timestamp, unit price, customer ID and country. Invoice IDs beginning with `C` are cancellations. Negative quantities are retained as signed returns/cancellations. Missing customer IDs are excluded from customer-level analyses but must remain visible in source-quality reporting.

Definitions:
- Gross sales: positive quantity × unit price.
- Refund/return value: absolute value of negative quantity × unit price.
- Net sales: signed quantity × unit price, aggregated at the chosen reporting grain.
- Positive order: invoice with positive net line total.
- Repeat customer: customer with at least two positive-net invoices in the defined period.
- Behavioural inactivity: no positive-net purchase in a forward 90-day label window. This is not contractual churn.

## Analytical protocol

### Quality and reconciliation
Preserve source rows and create documented flags. Do not remove high-value orders merely because they are statistical outliers. Report missing identifiers, duplicate lines, invalid dates, zero/negative quantities and invalid prices. Reconcile sales, returns and net sales by month, SKU and market. Avoid double-counting invoice-level costs when a line dataset is used.

### Customer analysis
Features must be computed strictly before a snapshot date. Customer ID is a grouping key, never a model feature. Outcome windows begin at the snapshot date and must not overlap feature windows. Exclude mature labels and late returns according to the chosen target definition. Separate history, validation and final test by time.

### Prediction
Compare against prevalence, mean, run-rate and seasonal baselines. Report PR-AUC/average precision, ROC-AUC, Brier score, calibration, recall/precision at a documented capacity and confusion matrix for classification; report MAE, WAPE, RMSE and signed bias for regression/forecasting. Tune/select/calibrate only on development data. Evaluate a final later holdout once.

A probability is useful only when it is calibrated and improves a business decision under capacity/cost constraints. A high AUC alone does not establish incremental value.

### Forecasting
Use rolling-origin backtests. Every forecast must have a horizon, baseline, validation window and error measure. Report performance by horizon and market/product segment where sample size allows. Do not random-shuffle time-series rows.

### Decision economics
Use realized contribution only when finance supplies COGS and variable operating costs at a consistent grain. Public-data scenario estimates are sensitivity illustrations, never company P&L. Break-even calculations must show assumptions and thresholds, not claim an optimal discount or causal price response.

### Causal measurement
UCI Online Retail II is observational and contains no assigned treatment/control arm. It cannot identify incremental campaign uplift, retention save effect or causal discount elasticity. These require a pre-registered randomized test with all assigned customers retained, including non-purchasers, and net contribution measured over a fixed outcome horizon.

## Action priority

A suggested action is eligible for operational consideration only when:
1. its underlying data definition and denominator are documented;
2. the effect size is material and stable across reasonable segments/time windows;
3. the model beats a meaningful baseline on a later holdout, where prediction is involved;
4. economics use finance-approved costs;
5. implementation capacity, legal/privacy review and owner are identified; and
6. causal claims are supported by a randomized or otherwise defensible identification strategy.

Each dashboard recommendation is labelled as observed, associative, predictive, scenario-based or requiring an experiment.
