# Hillstrom email experiment — historical archive

## Status

This is a **legacy, inactive research track**. It is separate from the active Retail Growth & Contribution Intelligence application, and it is not used by the UCI Online Retail II pipeline.

The Hillstrom raw CSV and processed customer-level CSV have been removed from the public repository. The active `data/raw/` and `data/processed/` directories are reserved for the UCI retail workflow.

## Dataset reference

Kevin Hillstrom / MineThatData Email Analytics Challenge (2008), with Mens E-Mail, Womens E-Mail and No E-Mail randomized arms.

Original source information:
https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html

The repository does not mirror the raw source file. Obtain it from the original source and verify applicable terms before use or redistribution.

## What remains archived

- `dataset_profile.json` — aggregate profile from the historical 64,000-row processed dataset.
- `research-rebuild.yml.archived` — the former GitHub Actions workflow, retained as a non-executable archive file.
- Historical research reports and the results registry under `reports/`.
- Reproducible feature engineering and experiment analysis code in `scripts/` and `src/causal_ai/`.

No row-level Hillstrom CSV is retained in this public repository.

## Local reactivation (optional)

The old processing helper now uses these archive-only paths:

    archive/hillstrom/data/raw/hillstrom.csv
    archive/hillstrom/data/processed/hillstrom_processed.csv

The downloaded raw CSV and regenerated processed output are Git-ignored. The old loader defaults to the archive raw path, not `data/raw/`.

The archived workflow is not active because it is stored outside `.github/workflows/`. Do not re-enable it unless you intend to maintain the legacy experiment, have verified source terms, and have reviewed its full rebuild and artifact-publication behavior.

## Separation rule

Do not mix Hillstrom email-experiment rows with UCI retail transaction rows. They have different populations, units, outcomes and research questions.
