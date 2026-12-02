"""Clean and feature-engineer the Hillstrom randomized email experiment.

Run from the repository root:
    python scripts/prepare_dataset.py

The archived raw CSV is never modified. Exact duplicate rows are retained because the
source has no unique customer identifier.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "archive" / "hillstrom" / "data" / "raw" / "hillstrom.csv"
OUTPUT_PATH = ROOT / "archive" / "hillstrom" / "data" / "processed" / "hillstrom_processed.csv"
PROFILE_PATH = ROOT / "archive" / "hillstrom" / "data" / "processed" / "dataset_profile.json"

REQUIRED = [
    "recency", "history_segment", "history", "mens", "womens", "zip_code",
    "newbie", "channel", "segment", "visit", "conversion", "spend",
]
NUMERIC = ["recency", "history", "mens", "womens", "newbie", "visit", "conversion", "spend"]
BINARY = ["mens", "womens", "newbie", "visit", "conversion"]
SEGMENTS = {"No E-Mail", "Mens E-Mail", "Womens E-Mail"}
CHANNELS = {"Phone", "Web", "Multichannel"}
ZIP_CODES = {"Rural", "Surburban", "Urban"}
HISTORY_SEGMENTS = {
    "1) $0 - $100", "2) $100 - $200", "3) $200 - $350",
    "4) $350 - $500", "5) $500 - $750", "6) $750 - $1,000",
    "7) $1,000 +",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    missing_columns = sorted(set(REQUIRED) - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Missing required source columns: {missing_columns}")

    frame = raw[REQUIRED].copy()
    duplicate_rows = int(frame.duplicated().sum())
    for column in ["history_segment", "zip_code", "channel", "segment"]:
        frame[column] = frame[column].astype("string").str.strip()
    for column in NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors="raise")

    if frame[REQUIRED].isna().any().any():
        missing = frame[REQUIRED].isna().sum()
        raise ValueError(
            f"Missing values found; refusing silent deletion/imputation: "
            f"{missing[missing > 0].to_dict()}"
        )
    if not np.isfinite(frame[NUMERIC].to_numpy(dtype=float)).all():
        raise ValueError("Numeric fields contain non-finite values")
    if not frame["recency"].between(1, 12).all():
        raise ValueError("recency must be within 1-12 months")
    if (frame[["history", "spend"]] < 0).any().any():
        raise ValueError("history and spend must be non-negative")
    for column in BINARY:
        if not frame[column].isin([0, 1]).all():
            raise ValueError(f"{column} must contain only 0/1")

    category_checks = {
        "segment": SEGMENTS,
        "channel": CHANNELS,
        "zip_code": ZIP_CODES,
        "history_segment": HISTORY_SEGMENTS,
    }
    for column, allowed in category_checks.items():
        unexpected = set(frame[column].unique()) - allowed
        if unexpected:
            raise ValueError(f"Unexpected {column} categories: {sorted(unexpected)}")

    if not frame["conversion"].eq((frame["spend"] > 0).astype(int)).all():
        raise ValueError("conversion must equal 1 exactly when spend is positive")
    if not frame.loc[frame["conversion"].eq(1), "visit"].eq(1).all():
        raise ValueError("Every converted observation must also have a visit")

    # Deterministic feature engineering using pre-treatment information only.
    frame["history_segment_ordinal"] = (
        frame["history_segment"].str.extract(r"^(\d+)\)", expand=False).astype("int8")
    )
    frame["zip_rural"] = frame["zip_code"].eq("Rural").astype("int8")
    frame["zip_suburban"] = frame["zip_code"].eq("Surburban").astype("int8")
    frame["zip_urban"] = frame["zip_code"].eq("Urban").astype("int8")
    frame["channel_phone"] = frame["channel"].eq("Phone").astype("int8")
    frame["channel_web"] = frame["channel"].eq("Web").astype("int8")
    frame["channel_multichannel"] = frame["channel"].eq("Multichannel").astype("int8")
    frame["recency_band_code"] = (((frame["recency"] - 1) // 3) + 1).astype("int8")
    frame["history_log1p"] = np.log1p(frame["history"]).round(6)
    frame["history_per_recency"] = (frame["history"] / (frame["recency"] + 1)).round(6)
    frame["prior_category_breadth"] = (frame["mens"] + frame["womens"]).astype("int8")

    frame["arm_code"] = frame["segment"].map({
        "No E-Mail": 0, "Mens E-Mail": 1, "Womens E-Mail": 2,
    }).astype("int8")
    frame["treatment"] = frame["arm_code"].ne(0).astype("int8")

    # Store a compact numeric table; source strings remain in the archived raw dataset.
    columns = [
        "recency", "history_segment_ordinal", "history", "mens", "womens", "newbie",
        "zip_rural", "zip_suburban", "zip_urban",
        "channel_phone", "channel_web", "channel_multichannel",
        "recency_band_code", "history_log1p", "history_per_recency",
        "prior_category_breadth", "treatment", "arm_code", "visit", "conversion", "spend",
    ]
    processed = frame[columns].copy()

    if not processed[["zip_rural", "zip_suburban", "zip_urban"]].sum(axis=1).eq(1).all():
        raise ValueError("Geography one-hot features must sum to exactly one per row")
    if not processed[["channel_phone", "channel_web", "channel_multichannel"]].sum(axis=1).eq(1).all():
        raise ValueError("Channel one-hot features must sum to exactly one per row")

    profile = {
        "dataset": "Hillstrom / MineThatData Email Analytics Challenge",
        "rows": int(len(processed)),
        "columns": int(len(processed.columns)),
        "column_names": columns,
        "missing_cells": int(processed.isna().sum().sum()),
        "exact_duplicate_rows_retained": duplicate_rows,
        "treatment_arm_counts": {
            str(key): int(value)
            for key, value in frame["segment"].value_counts().sort_index().items()
        },
        "conversion_counts": {
            str(key): int(value)
            for key, value in frame.groupby("segment", observed=True)["conversion"].sum().items()
        },
        "visit_counts": {
            str(key): int(value)
            for key, value in frame.groupby("segment", observed=True)["visit"].sum().items()
        },
        "mean_spend_by_arm": {
            str(key): round(float(value), 6)
            for key, value in frame.groupby("segment", observed=True)["spend"].mean().items()
        },
        "recency_band_counts": {
            str(key): int(value)
            for key, value in processed["recency_band_code"].value_counts().sort_index().items()
        },
        "zip_code_mapping": {
            "zip_rural": "Rural",
            "zip_suburban": "Surburban (normalized label: Suburban)",
            "zip_urban": "Urban",
        },
        "channel_mapping": {
            "channel_phone": "Phone",
            "channel_web": "Web",
            "channel_multichannel": "Multichannel",
        },
        "recency_band_mapping": {
            "1": "1-3 months", "2": "4-6 months",
            "3": "7-9 months", "4": "10-12 months",
        },
        "arm_code_mapping": {
            "0": "No E-Mail", "1": "Mens E-Mail", "2": "Womens E-Mail",
        },
        "feature_groups": {
            "pre_treatment": columns[:16],
            "assignment": ["treatment", "arm_code"],
            "outcomes": ["visit", "conversion", "spend"],
        },
        "leakage_guardrail": (
            "Use only pre_treatment columns as predictors. treatment and arm_code "
            "are randomized assignment fields; visit, conversion and spend are "
            "post-assignment outcomes. Do not use assignment or outcomes as predictors."
        ),
        "duplicate_policy": (
            "Exact duplicate rows are retained because the source has no unique "
            "customer identifier; row equality does not prove duplicate identity."
        ),
    }
    return processed, profile


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw CSV not found: {RAW_PATH}")
    raw_hash = sha256_file(RAW_PATH)
    raw = pd.read_csv(RAW_PATH)
    processed, profile = prepare_dataset(raw)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_csv = OUTPUT_PATH.with_suffix(".csv.tmp")
    processed.to_csv(temporary_csv, index=False)
    temporary_csv.replace(OUTPUT_PATH)

    profile.update({
        "source_file": str(RAW_PATH.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": raw_hash,
        "processed_file": str(OUTPUT_PATH.relative_to(ROOT)).replace("\\", "/"),
        "processed_sha256": sha256_file(OUTPUT_PATH),
    })
    temporary_json = PROFILE_PATH.with_suffix(".json.tmp")
    temporary_json.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    temporary_json.replace(PROFILE_PATH)

    print(f"Processed {len(processed):,} rows and {len(processed.columns)} columns.")
    print(f"Exact duplicate rows retained: {profile['exact_duplicate_rows_retained']:,}")
    print(f"Dataset: {OUTPUT_PATH.relative_to(ROOT)}")
    print(f"Profile: {PROFILE_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
