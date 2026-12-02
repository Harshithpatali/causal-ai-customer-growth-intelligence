# Processed Hillstrom dataset

Run from the repository root:

    python scripts/prepare_dataset.py

The script validates data/raw/hillstrom.csv and reproducibly writes hillstrom_processed.csv and dataset_profile.json. The raw source is never overwritten.

## Cleaning

- Numeric fields are converted and checked for finite values.
- Required fields are checked for missing values; the script fails rather than silently dropping or imputing rows.
- Binary flags are validated as 0/1.
- Recency must be 1-12; historical spend and outcome spend must be non-negative.
- Conversion must equal spend > 0; every converted record must also have a visit.
- The source geography typo Surburban is normalized in the processed one-hot feature zip_suburban.
- Exact duplicate rows are retained because there is no unique customer identifier.

## Processed columns

| Column | Meaning |
|---|---|
| recency | Recency in months (1-12) |
| history_segment_ordinal | Ordered historical-spend segment index (1-7) |
| history | Historical customer spend |
| mens, womens | Pre-experiment purchase indicators |
| newbie | New-customer indicator |
| zip_rural, zip_suburban, zip_urban | Fixed-vocabulary one-hot geography |
| channel_phone, channel_web, channel_multichannel | Fixed-vocabulary one-hot acquisition channel |
| recency_band_code | 1=1-3, 2=4-6, 3=7-9, 4=10-12 months |
| history_log1p | Natural log of 1 + historical spend |
| history_per_recency | Historical spend divided by recency + 1 |
| prior_category_breadth | Number of pre-experiment purchase categories (0-2) |
| treatment | 0=No E-Mail; 1=either email creative |
| arm_code | 0=No E-Mail; 1=Mens E-Mail; 2=Womens E-Mail |
| visit, conversion, spend | Outcomes |

## Leakage prevention

Candidate predictors are the pre-treatment columns through prior_category_breadth. Keep treatment and arm_code as assignment variables and visit, conversion, spend as outcomes. Never use assignment or outcome columns as customer predictors.

The fixed one-hot columns use an explicit known category vocabulary rather than categories learned from the full dataset. Any further scaling, feature selection, or data-dependent encoding must be fitted inside training folds only.

The processed table is a compact numeric modeling table. Full original string labels remain in data/raw/hillstrom.csv.
