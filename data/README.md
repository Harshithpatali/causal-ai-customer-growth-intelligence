# Data management

The public source is [UCI Online Retail II, dataset 502](https://archive.ics.uci.edu/dataset/502/online+retail+ii), CC BY 4.0.

Run `python scripts/run_retail_profit_pipeline.py`. On first run, the official workbook is downloaded and saved as:

`data/raw/online_retail_ii.xlsx`

The `raw/` and `processed/` directories are intentionally git-ignored. Do not commit raw workbooks, private customer data, uploaded company files or row-level predictions. The downloader validates the ZIP and extracted workbook before saving it.

`templates/` contains empty schemas for a future private-company integration. Populate them only with authorized, anonymized test data in a restricted environment.
