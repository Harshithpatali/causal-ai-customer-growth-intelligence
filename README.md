# Customer Profit Intelligence Platform

An end-to-end retail analytics and decision-support project built around the **UCI Online Retail II** transaction dataset. The platform follows a realistic company workflow: understand the data, explain business performance, test statistical patterns, forecast outcomes, plan operational decisions and prepare a stakeholder action plan.

## Six-stage business workflow

| Stage | Business question | Current deliverables |
|---|---|---|
| 1. Data understanding & quality | Can we trust the data? | CSV/XLSX upload, schema mapping, missing values, duplicates, data types, IQR outlier flags, invalid dates/revenue and return-line checks |
| 2. Business insights | What happened? | Gross/net sales, refunds, monthly trends, products, markets and repeat-customer profile |
| 3. Statistical analysis | What patterns are present, and how strong is the evidence? | Cohort retention, monthly correlations and monotonic trend tests, with explicit non-causal interpretation |
| 4. Forecasting & prediction | What may happen next? | Three-month net-sales baseline, SKU-level demand forecasts with rolling-origin baseline checks, and UCI customer inactivity/revenue model validation |
| 5. Optimization & planning | What should we plan for? | Forecast-based reorder scenario and discount break-even arithmetic with user-supplied assumptions |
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

## Use company data

In the sidebar, upload a CSV or Excel workbook. Map the transaction date and either:
- a signed net revenue/amount column; or
- quantity and unit price.

Customer ID, product/SKU, order/invoice and country/region are optional but enable richer analysis. The upload is processed in memory for the current Streamlit session. Do not upload confidential records to a publicly accessible deployment.

For an actual company deployment, extend the source contract with product cost, fulfilment/payment/service costs, inventory on hand, supplier lead times, acquisition source, marketing cost and randomized treatment assignment.

## Groq stakeholder explanation

Groq generates the management narrative only. Python remains the source of truth for calculations, statistical tests, forecasts, prediction metrics and recommendation rules.

Configure secrets in Streamlit Community Cloud or environment variables:

~~~toml
GROQ_API_KEY = "your_groq_api_key"
GROQ_MODEL = "openai/gpt-oss-120b"
~~~

The Groq request is deliberately bounded: it receives an allow-listed aggregate evidence pack, not transaction rows, customer identifiers or individual prediction scores. Monthly history, product/market summaries and action items are capped; prompt context is limited to 7,000 characters and generated output to 850 tokens. The narrative must distinguish observed results, statistical associations, forecasts and assumption-based scenarios. It must state failed predictive gates and missing evidence rather than invent business impact.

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

The earlier Hillstrom randomized email experiment is retained as a separate research archive; it is not part of the UCI retail workflow or used to train the retail models. Its canonical metrics and evidence hierarchy remain available in the [authoritative results registry](reports/authoritative_results.json) and [results source of truth](reports/SOURCE_OF_TRUTH.md).


## Company-specific prediction and contribution extension

The UCI Online Retail II case remains the public reference. The company extension uses a separate cost-enriched order-line file at data/templates/company_transaction_lines_template.csv and optional inventory snapshot at data/templates/company_inventory_snapshot_template.csv.

It validates currency, transaction keys and finance cost fields; calculates operating contribution using net revenue after discounts/refunds; creates 180-day point-in-time customer-history features; predicts 90-day repeat purchase and contribution; and evaluates models using expanding-window folds with a final later holdout. Scores remain diagnostic unless both purchase and contribution release gates pass. They are not causal treatment effects.

For randomized retention economics, continue using data/templates/retail_retention_experiment_template.csv, which retains all assigned customers including non-purchasers. See docs/RETAIL_COMPANY_DATA_CONTRACT.md and reports/RETAIL_DATA_REQUIREMENTS.md for finance definitions and privacy requirements. Do not commit populated company files or customer scores to this public repository.
