# Active public retail data

The active project dataset is **UCI Online Retail II** (dataset 502, CC BY 4.0).

The pipeline downloads the official workbook automatically to:

    data/raw/online_retail_ii.xlsx

Run:

    python scripts/run_retail_profit_pipeline.py

The workbook is a local/CI working input and is excluded from Git. Do not commit downloaded raw workbooks or private customer/company records.

The retail pipeline loads and validates the source, then generates its aggregate report, customer modelling outputs and financial sensitivity analysis. See the repository README and `docs/PUBLIC_ECONOMICS_SCENARIO.md` for the dataset boundaries and scenario assumptions.

The earlier Hillstrom email experiment is archived separately under `archive/hillstrom/`. It is not an input to the active retail application.
