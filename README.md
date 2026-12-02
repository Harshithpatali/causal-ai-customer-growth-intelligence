# Retail Growth & Contribution Intelligence

A reproducible, production-inspired **Data Science portfolio case study** built on the public UCI Online Retail II dataset. It demonstrates how a retail analytics team can move from data quality and commercial diagnostics to temporal prediction, unit-economics scenarios, operational planning and evidence-governed recommendations. It is not presented as a live company deployment.

**No private company data is required to run the portfolio.** Observed customer, invoice, product, date, quantity and sales events come from UCI. Because the source has no COGS or operating-cost fields, the portfolio includes a separate, deterministic financial scenario layer with clearly documented assumptions. Simulated contribution is never labelled actual company profit, and its model metrics cannot enable operational recommendations.

## Six-stage business workflow

| Stage | Business question | Current deliverables |
|---|---|---|
| 1. Data understanding & quality | Can we trust the data? | CSV/XLSX upload, schema mapping, missing values, duplicates, data types, IQR outlier flags, invalid dates/revenue and return-line checks |
| 2. Business insights | What happened? | Gross/net sales, refunds, monthly trends, products, markets and repeat-customer profile |
| 3. Statistical analysis | What patterns are present, and how strong is the evidence? | Cohort retention, monthly correlations and monotonic trend tests, with explicit non-causal interpretation |
| 4. Forecasting & prediction | What may happen next? | Three-month net-sales baseline, SKU-level demand forecasts, UCI behavioural model validation, and scenario-conditioned purchase/contribution model evaluation with time-based holdout checks |
| 5. Optimization & planning | What should we plan for? | Conservative/base/upside contribution sensitivity, forecast-based reorder scenario and discount break-even arithmetic; every assumed input is labelled |
| 6. Business action plan | What should happen now? | Prioritized actions, KPIs, evidence labels, limitations and a Groq-generated stakeholder explanation |

The main Streamlit application now opens directly into this six-stage retail workspace. The older Hillstrom research dashboard pages were removed from the main navigation so they do not compete with the UCI retail product.

## Run locally

~~~bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python scripts/run_retail_profit_pipeline.py
streamlit run app.py
~~~

The pipeline downloads the official UCI workbook when it is not already present. It writes:
- reports/retail_profit_intelligence.json — source profile, commercial metrics, model evaluation and evidence gates
- reports/retail_customer_scores.csv — research/demo customer predictions; never sent to Groq
- artifacts/retail_profit_models.joblib — local fitted model bundle; not committed

The public-data workflow builds and validates the same report from GitHub Actions. The raw workbook and model bundle are not committed to the repository.

## Portfolio mode: no company data required

The public-data workflow automatically builds a financial scenario from observed UCI transactions. It creates conservative, base and upside operating-contribution estimates from fixed, deterministic assumptions for SKU COGS, returns recovery, fulfilment, payment, service and return handling. The app labels these as simulated scenarios. The same public customer/order/date/quantity/revenue events are retained; only cost fields are assumed.

The base scenario also exercises the 180-day feature / 90-day outcome customer modelling workflow, expanding-window development folds and a later holdout. Purchase outcomes are observed in the public transactions. Contribution outcomes are calculated using assumed costs, so their holdout metrics measure fit to the scenario—not real-company financial forecast accuracy. The public scenario never enables customer targeting, budget allocation or production actions. See [the scenario methodology](docs/PUBLIC_ECONOMICS_SCENARIO.md).

## Optional private company data integration

In the sidebar, upload a finance-approved CSV or Excel workbook only when you have permission and a restricted environment. Map the transaction date and either:
- a signed net revenue/amount column; or
- quantity and unit price.

Customer ID, product/SKU, order/invoice and country/region are optional but enable richer analysis. The upload is processed in memory for the current Streamlit session. Do not upload confidential records to a publicly accessible deployment.

For an actual company deployment, use the separate private-company contract with product cost, fulfilment/payment/service costs, inventory on hand, supplier lead times, acquisition source, marketing cost and randomized treatment assignment. No populated company data is included in this public repository.

## Groq stakeholder explanation

Groq generates the management narrative only. Python remains the source of truth for calculations, statistical tests, forecasts, prediction metrics and recommendation rules.

Configure secrets in Streamlit Community Cloud or environment variables:

~~~toml
GROQ_API_KEY = "your_groq_api_key"
GROQ_MODEL = "openai/gpt-oss-120b"
~~~

The Groq request is deliberately bounded: it receives an allow-listed aggregate evidence pack, not transaction rows, customer identifiers or individual prediction scores. Monthly history, product/market summaries and action items are capped; prompt context is limited to 7,000 characters and generated output to 850 tokens. The narrative must distinguish observed results, statistical associations, forecasts and assumption-based scenarios. It must state failed predictive gates and missing evidence rather than invent business impact.

## What this portfolio does—and does not—claim

- The UCI transaction events are public observations; the financial cost layer is simulated and assumption-dependent.
- Scenario contribution is not accounting profit, company-verified contribution or actual margin.
- Scenario-model contribution MAE is not a production forecast-accuracy claim.
- Purchase prediction is not treatment uplift. No campaign treatment, spend, contact cost or randomized offer assignment exists in UCI.
- Inventory on hand and open purchase orders are not fabricated. The reorder calculator requires explicit operational inputs.
- No company deployment, business uplift or realized cost saving is claimed.

## Dataset and evidence boundaries

**Dataset:** Chen, D. (2012). [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository, dataset 502, CC BY 4.0. DOI: [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D).

The source contains invoice and product identifiers, descriptions, dates, quantities, unit prices, customer IDs and countries. It includes cancellations and returns. Net sales are signed quantity multiplied by unit price.

Important limitations:
- The source does not contain COGS or fulfilment, payment and service costs. Net sales are not profit.
- There is no acquisition spend, campaign exposure or randomized marketing assignment. The dataset cannot identify incremental campaign effects or price elasticity.
- The 90-day no-purchase target is a behavioural inactivity proxy, not contractual churn.
- Customer-level targeting remains disabled until predictive release checks pass.
- A separate randomized company experiment is required to estimate incremental contribution from retention actions.
- Reorder quantities, discount break-even values and lifetime economics depend on assumptions or company-provided inputs.

See docs/RETAIL_COMPANY_DATA_CONTRACT.md, docs/RETAIL_RANDOMIZED_EXPERIMENT_PROTOCOL.md and reports/RETAIL_PROFIT_INTELLIGENCE.md for measurement requirements and methodology.

## Development checks

~~~bash
python -m compileall -q app.py src scripts tests
pytest -q
pip check
~~~


## Separate historical research archive

The earlier Hillstrom randomized email experiment is retained as a separate historical research archive; it is not part of the active UCI retail workflow. Its raw/processed data and automatic rebuild workflow have been removed from the active data paths. The archival notes are in [archive/hillstrom](archive/hillstrom/README.md); historical benchmark reports and the [authoritative results registry](reports/authoritative_results.json) remain available.


## Company-specific prediction and contribution extension

The UCI Online Retail II case remains the public reference. The company extension uses a separate cost-enriched order-line file at data/templates/company_transaction_lines_template.csv and optional inventory snapshot at data/templates/company_inventory_snapshot_template.csv.

It validates currency, transaction keys and finance cost fields; calculates operating contribution using net revenue after discounts/refunds; creates 180-day point-in-time customer-history features; predicts 90-day repeat purchase and contribution; and evaluates models using expanding-window folds with a final later holdout. Scores remain diagnostic unless both purchase and contribution release gates pass. They are not causal treatment effects.

For randomized retention economics, continue using data/templates/retail_retention_experiment_template.csv, which retains all assigned customers including non-purchasers. See docs/RETAIL_COMPANY_DATA_CONTRACT.md and reports/RETAIL_DATA_REQUIREMENTS.md for finance definitions and privacy requirements. Do not commit populated company files or customer scores to this public repository.
