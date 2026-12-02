# Public-data financial scenario methodology

## Why this exists

The portfolio uses UCI Online Retail II because no private company transaction or finance dataset is available. The source provides observed invoice/product/customer/date/quantity/price events and includes returns. It does not provide product cost, fulfilment cost, payment fees, service cost, return-handling cost, stock on hand, marketing exposure or campaign economics.

To demonstrate an end-to-end contribution modelling workflow without inventing company facts, this project adds a deterministic financial scenario layer. It keeps observed public transaction events unchanged and derives illustrative cost columns from documented assumptions.

**These scenario values are not actual company financials, accounting profit or evidence that a model will generalize to a retailer.** They are a controlled demonstration of data engineering, feature construction, temporal model evaluation, financial sensitivity analysis and decision governance.

## Data provenance

| Field family | Provenance | Permitted interpretation |
|---|---|---|
| Customer, invoice, SKU, date, quantity and unit price | Observed UCI Online Retail II | Public historical transaction behaviour |
| Signed net revenue | Observed quantity multiplied by unit price; cancellation and return lines remain negative | Historical net sales, not profit |
| SKU COGS ratio | Deterministic hash-based variation around a scenario assumption | Illustrative cost sensitivity only |
| Returned-stock COGS recovery | Scenario assumption | Illustrative return economics only |
| Fulfilment and service costs | Per-order/per-unit scenario assumptions allocated over positive invoice lines | Illustrative variable cost only |
| Payment fees | Assumed percentage of positive line revenue | Illustrative variable cost only |
| Return handling | Per-return-order and per-return-line assumptions | Illustrative return cost only |
| Marketing cost, treatment assignment and stock on hand | Not present | Not estimated or simulated as company facts |

No fabricated customer or order event is added. No campaign assignment, campaign effect, customer acquisition channel or inventory position is inferred.

## Financial scenarios

The code uses three transparent bundled cases. Values are illustrative GBP parameters. In addition, the report computes an independent 3 × 3 × 3 grid over COGS rate, returned-stock COGS recovery and a fulfilment-cost multiplier; the other base-case assumptions remain fixed in that grid.

| Parameter | Conservative | Base | Upside |
|---|---:|---:|---:|
| COGS as share of sales | 68% | 63% | 58% |
| SKU-level COGS dispersion | ±4 percentage points | ±4 percentage points | ±4 percentage points |
| COGS recovery for returned goods | 50% | 70% | 85% |
| Fulfilment cost per positive order | £4.25 | £3.50 | £2.75 |
| Fulfilment cost per positive unit | £0.18 | £0.14 | £0.11 |
| Payment fee rate | 2.3% | 2.0% | 1.8% |
| Service cost per positive order | £0.60 | £0.40 | £0.30 |
| Return handling per return order | £1.75 | £1.25 | £1.00 |
| Return handling per return line | £0.85 | £0.60 | £0.45 |

SKU-specific COGS rates use a stable SHA-256 digest of the public product code. The same product receives the same assumed rate across runs.

Invoice-level fulfilment and service costs are allocated once across positive-revenue lines by their share of positive invoice revenue. Return handling is allocated across negative-revenue lines. This avoids multiplying an order-level cost by the number of lines.

### Independent assumption sensitivity

The report varies three drivers independently over 27 combinations:

- COGS rate: 58%, 63% and 68%;
- returned-stock COGS recovery: 50%, 70% and 85%;
- fulfilment cost multiplier: 0.75×, 1.00× and 1.25× applied to both base per-order and per-unit fulfilment assumptions.

All other scenario assumptions, including payment fees, service costs, SKU-level dispersion and return handling, remain at their base values. The report provides the minimum/maximum estimated contribution, the base point, a full grid and average one-factor effects. This reveals which chosen inputs drive the scenario output most strongly. It is a deterministic stress test, not a probability distribution, Monte Carlo forecast, confidence interval or demonstration of realized profit. The positive-in-every-grid-case flag means only that all explored combinations remain positive under this specific model and the stated assumptions.

The contribution definition is:

    operating contribution =
        net revenue
        - signed COGS
        - fulfilment cost
        - payment fee
        - service cost
        - return handling cost

Net revenue already reflects signed sales and returns in the source. Discounts/refunds must not be subtracted a second time. A return receives only the assumed fraction of COGS recovery; the remaining cost is not credited back.

## Model evaluation protocol

The base-case scenario is passed through the same company modelling pipeline used by the optional finance-enriched upload pathway:

- 180-day customer history features;
- next 90-day positive-net purchase classification;
- next 90-day scenario-derived operating contribution regression;
- contribution-target distribution diagnostics by development fold, including zero/positive/negative shares and upper-tail concentration;
- non-overlapping mature snapshots;
- expanding-window development folds;
- model selection on development folds only;
- one later final holdout, evaluated once.

Purchase outcomes are derived from observed UCI transaction activity. Contribution outcomes depend on simulated cost assumptions. Therefore:

- purchase holdout metrics are evidence about this public dataset and target definition;
- contribution holdout metrics are evidence about a model's ability to reproduce this specific cost scenario;
- contribution metrics are **not** estimates of real-company financial forecast accuracy;
- a scenario model gate can never activate customer targeting, budget allocation or production recommendations.

The public scenario deliberately keeps operational recommendations disabled. Even a good scenario-model score does not replace finance-approved company costs and a genuine later holdout from company operations.

## What is deliberately not modelled

There is no invented inventory-on-hand, open purchase-order, stockout, supplier lead-time, campaign assignment, contact cost, acquisition spend or marketing lift. Demand forecasts from historical sales are not stockout-adjusted. UCI observational data cannot identify treatment effects, price elasticity or incremental contribution from a marketing action.

For causal retention measurement, use the separate randomized experiment protocol and retain every originally assigned unit, including customers with zero purchases. Do not combine that experiment with the UCI transaction population.

## Reproduce

Run:

    python scripts/run_retail_profit_pipeline.py
    streamlit run app.py

The pipeline stores only aggregate scenario assumptions and evaluation summaries in the public report. It does not publish simulated customer-level contribution scores.

## Professional presentation standard

Describe this as a **public-data portfolio case study with assumption-based financial scenarios**. Do not describe the simulated costs as company-provided, the simulated contribution as actual profit, or the dashboard as a live company deployment. A genuine business release requires finance-approved costs, an inventory snapshot and a randomized holdout for incremental campaign economics.
