# Retail Customer Profit Intelligence

## Product objective

The retail product turns transaction history into a repeat-purchase and customer-value decision workflow. It is designed to answer:
- Which customers show behavioural signs of becoming inactive?
- What revenue might repeat purchasers generate over the next 90 days?
- How much retention budget could be allocated under a stated save-rate and contact-cost scenario?
- What acquisition cost is affordable under a stated lifetime contribution assumption?
- What order-volume increase would a discount need to break even?

It is decision support, not an automated campaign execution system.

## Public dataset

The initial commercial-demo dataset is UCI Online Retail II (dataset 502), a two-year UK online-retail transaction dataset with 1,067,371 rows. It contains invoice number, product code and description, quantity, invoice timestamp, unit price, customer ID and country. The source workbook is 43.5 MB and the UCI licence is CC BY 4.0.

Citation: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C5CG6D. Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii.

The ingestion script accepts the source column aliases used by the UCI workbook and reads both worksheets. It retains negative quantity lines. Invoice numbers beginning with C are normalized to negative quantity, and all refunds reduce net sales. It excludes rows without a usable customer ID, invoice date, product code, non-zero quantity or positive unit price from customer-level analytics. The profile reports these exclusions.

## Transaction economics

- Gross sales = sum of positive quantity × unit price.
- Refund value = absolute value of negative quantity × unit price.
- Net sales = signed quantity × unit price, summed across invoice lines.
- Positive net invoice = invoice whose aggregated net sales are greater than zero.

This data does not include COGS, fulfilment, payment fees, marketing spend or full accounting adjustments. Net sales are not gross profit or contribution.

## Customer snapshot and outcomes

For each snapshot date:
- Features use only transactions strictly before the snapshot date.
- The feature window is the previous 180 days.
- The behavioural label window is the following 90 days.
- Churn proxy = no positive-net purchase in the next 90 days.
- Repeat purchase = at least one positive-net invoice in the next 90 days.
- Conditional revenue = net revenue among customers with positive future net revenue.
- Expected 90-day revenue = predicted repeat probability × predicted conditional future revenue.

The word "churn" here means observed inactivity over a defined 90-day window. It is not contractual subscriber churn.

## Evaluation design

The default snapshot dates are:
- Training: 2010-06-01
- Validation: 2010-09-01
- Test: 2011-01-01
- Customer scoring: 2011-09-01

Two retention classifiers (regularized logistic regression and histogram gradient boosting) are compared on validation average precision. The selected model is refitted on training plus validation and measured on the later test snapshot. The conditional revenue model is trained on positive future-revenue cases and evaluated on later positive cases; the unconditional expected-revenue forecast is compared with a training-period mean baseline.

Customers may recur across time snapshots. This is a rolling operational prediction design, not an unseen-customer generalization experiment. The test snapshot is later in calendar time than training and validation; it is not a randomized treatment test.

## Decision and economics layer

### Retention

For a given customer, the scenario estimates:

~~~text
scenario incremental revenue = churn probability × assumed save rate × predicted revenue if repeat
scenario net contribution = scenario incremental revenue × assumed contribution margin − contact cost
~~~

The save rate is not learned from this dataset. It must be replaced by an experiment-derived estimate before a company acts on it. The allocator selects positive scenario-value contacts under an explicit budget.

### Customer acquisition

The affordability calculator uses predicted 90-day revenue, an assumed contribution margin, a lifetime multiplier and CAC. The lifetime multiplier is not measured lifetime value. The dataset has no paid-acquisition source or acquisition spend.

### Discounts

For contribution margin m and discount d, assuming unchanged per-unit cost, the unit-volume lift needed to preserve pre-discount contribution is:

~~~text
required order lift = d / (m − d), for d < m
~~~

If discount is at least the assumed contribution margin, no finite order-volume lift preserves the original contribution under this simplified unit-economics model. This is a break-even calculation, not an estimated demand curve or causal price elasticity.

## What must be added for company profit

1. Product COGS and variable costs per order.
2. Refund, fulfilment, payment and service costs.
3. Customer acquisition source, spend and campaign attribution.
4. Contact/offer eligibility, assignment, exposure and per-contact cost.
5. Randomized retention and discount experiments.
6. A fixed incremental-contribution outcome and a pre-registered analysis plan.

Do not describe scenario outputs as observed profit, realized ROI or causal uplift. Do not merge retail metrics with the separate Hillstrom experiment results.


## Predictive baseline and recommendation gate

The current pipeline evaluates candidate models without selecting on the final test snapshot.

### Retention

- Validation compares a one-feature recency-only logistic benchmark, a regularized full-feature logistic model and histogram gradient boosting.
- The final test comparison includes average precision against random/prevalence ranking, ROC-AUC, Brier score against the development-prevalence prior, probability calibration gap and top-decile targeting lift. Brier score must also improve on the recency-only comparator.
- A high ranking score alone is insufficient. A material gap between average predicted risk and observed holdout prevalence is a warning that individual probabilities are not reliable enough for value calculations.

### Revenue

- Conditional positive-customer revenue candidates include training-set mean and median baselines, raw-scale histogram gradient boosting and a log-transformed histogram gradient boosting model.
- Candidate selection uses validation MAE among positive-revenue customers; the later test reports every candidate, including the median baseline.
- Unconditional 90-day expected revenue is compared with a development-mean forecast, a zero-revenue forecast and a simple historical run-rate forecast based on the prior feature window.
- MAE, RMSE, WAPE, mean actual and mean predicted values are reported. A model that loses to a simple baseline is not treated as an improvement, even if it has attractive segment-level predictions.

### Release policy

Customer-level retention allocation is withheld unless all predictive checks pass: retention ranking must beat the prevalence and recency-only references, Brier must beat both the development-prevalence prior and the recency-only model, probability calibration gap must be within 10 percentage points, top-decile lift must exceed one, conditional revenue must beat the median baseline, and expected revenue must beat the mean, historical run-rate and zero baselines.

Passing these checks is only a predictive-quality gate. It does not demonstrate incremental campaign contribution, realized ROI or causal uplift. Those require randomized treatment/control assignments, offer exposure and a contribution outcome built from actual variable costs.
