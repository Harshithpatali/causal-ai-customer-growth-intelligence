# Generated analysis outputs

The active UCI Online Retail II workflow reads the raw workbook from `data/raw/online_retail_ii.xlsx` and builds its cleaned transaction frame in the pipeline. It does not require a committed, pre-processed CSV in this directory.

Primary retail outputs are written to:

- `reports/retail_profit_intelligence.json` — dataset profile, commercial metrics, temporal model evaluations and evidence gates.
- `reports/retail_customer_scores.csv` — public-data demo customer predictions; these are not company records and are not sent to Groq.
- `artifacts/retail_profit_models.joblib` — local fitted models; not committed.

The legacy Hillstrom processed dataset is not stored here. Its historical notes and profile are retained in `archive/hillstrom/`. Re-created local processed files for that archive are Git-ignored.
