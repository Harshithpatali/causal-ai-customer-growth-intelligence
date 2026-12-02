# Retail Growth & Profit Intelligence

A business-first data science case study built on **UCI Online Retail II** (dataset 502). The goal is to turn more than one million historical retail transaction lines into defensible commercial insight: understand what happened, identify revenue leakage, estimate what may happen next, and prioritize decisions that can improve commercial performance.

> **Evidence first:** Online Retail II provides invoice, product, date, quantity, unit price, customer and country fields. It does not provide product costs, inventory positions, campaign exposure, marketing spend or randomized interventions. This project therefore reports observed sales and returns, not company profit; purchase propensity, not treatment uplift; and sales velocity, not stock availability. Financial scenarios are explicitly assumption-based.

## Business questions

| Workstream | Business question | Output |
|---|---|---|
| Commercial performance | Where does revenue come from, and where is it lost? | Gross/net sales, refunds, order value, market and product mix |
| Customer intelligence | Which customers are active, repeat, valuable or becoming inactive? | RFM-style features, cohorts, repeat-purchase/inactivity probability |
| Product intelligence | Which products drive sales and returns? | SKU performance, units, return exposure and demand |
| Forecasting | What level of sales or demand might be expected? | Backtested monthly net-sales and product-demand forecasts |
| Decision science | Which actions are worth investigating first? | Evidence-labelled actions, break-even and scenario calculators |
| Executive communication | How should a decision-maker interpret the results? | Groq-generated management narrative from bounded aggregate evidence |

## Data

The pipeline downloads the official UCI archive and extracts the workbook to `data/raw/online_retail_ii.xlsx`.

Dataset citation: Chen, D. (2012). [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository, dataset 502, [DOI: 10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D), CC BY 4.0.

Raw data, private uploads, customer-level scores and local model binaries are excluded from Git. Only code, tests, documentation and reviewed aggregate evidence belong in the public repository.

## Analytical workflow

1. **Ingest and validate.** Download the source, inspect data types/missingness/duplicates, normalize the schema, retain signed return/cancellation quantities and record exclusions.
2. **Understand the business.** Reconcile gross sales, refund value and net sales; profile order/customer/product/country trends; identify concentration and return exposure.
3. **Build customer features.** Construct point-in-time recency, frequency, monetary, return and product-diversity features. Keep customer identifiers out of model features.
4. **Model responsibly.** Use time-ordered development/validation/test periods, compare against simple baselines, calibrate probabilities on development data only, and report ranking, calibration and error metrics.
5. **Forecast with backtests.** Compare seasonal-naive and statistical/ML candidates using rolling-origin evaluation; report MAE/WAPE/bias and do not claim accuracy without a baseline comparison.
6. **Translate evidence into decisions.** Rank opportunities by observed magnitude, confidence and feasibility. Gate financial/causal decisions on missing company cost and experiment data.
7. **Communicate.** Groq is used only to explain an allow-listed aggregate evidence pack. Python calculations and release gates remain authoritative.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
python scripts/run_retail_profit_pipeline.py
streamlit run app.py
```

The first pipeline run downloads the UCI workbook into `data/raw/`. A full Excel read and modelling run can require substantial memory and time. The command writes aggregate outputs under `reports/generated/` and model artefacts under `artifacts/local/` (both are git-ignored).

## Groq management narrative

Groq is retained for executive-language synthesis only. Set `GROQ_API_KEY` and optionally `GROQ_MODEL` as environment variables or Streamlit secrets. The model receives aggregate summaries and evidence limitations; never raw transactions, customer identifiers or customer prediction rows.

## Repository layout

```text
.
├── app.py
├── configs/
├── data/
│   ├── raw/                 # downloaded UCI workbook (git-ignored)
│   ├── processed/           # local derived data (git-ignored)
│   └── templates/           # empty schemas for future company integrations
├── docs/                    # methodology, data contract and decision policy
├── reports/
│   └── generated/            # local run outputs (git-ignored)
├── scripts/                  # reproducible CLI entry points
├── src/causal_ai/            # ingestion, analytics, modelling and Groq narrative
├── tests/                    # unit and integration checks
└── .github/workflows/        # CI and reproducible public-data build
```

## Decision guardrails

- **Net sales are not profit.** Add finance-approved COGS, fulfilment, payment and service costs before measuring contribution.
- **Prediction is not causation.** No randomized intervention exists in the UCI data. Do not interpret propensity or observational association as campaign uplift.
- **Inactivity is not contractual churn.** A 90-day no-purchase target is a chosen behavioural proxy.
- **Historical demand is not inventory availability.** No stock-on-hand/stockout history is present.
- **Forecasts need baselines.** A model that does not beat a sensible seasonal/run-rate baseline should not be promoted.
- **Do not publish identifiable customer scores.** Generated customer-level outputs are local-only.

## Development quality

```bash
python -m compileall -q app.py src scripts tests
pytest -q
pip check
```

See [methodology and evidence policy](docs/METHODOLOGY_AND_EVIDENCE.md), [company data contract](docs/RETAIL_COMPANY_DATA_CONTRACT.md), and [randomized experiment protocol](docs/RETAIL_RANDOMIZED_EXPERIMENT_PROTOCOL.md).
