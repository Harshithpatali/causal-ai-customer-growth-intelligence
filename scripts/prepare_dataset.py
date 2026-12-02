"""Clean and engineer the Hillstrom randomized email experiment dataset.

Run from the repository root:
    python scripts/prepare_dataset.py

The raw source is never modified. Exact duplicate rows are retained because the
dataset has no unique customer identifier.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "hillstrom.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "hillstrom_processed.csv"
PROFILE_PATH = ROOT / "data" / "processed" / "dataset_profile.json"

REQUIRED_COLUMNS = [
    "recency", "history_segment", "history", "mens", "womens", "zip_code",
    "newbie", "channel", "segment", "visit", "conversion", "spend",
]
NUMERIC_COLUMNS = [
    "recency", "history", "mens", "womens", "newbie", "visit",
    "conversion", "spend",
]
BINARY_COLUMNS = ["mens", "womens", "newbie", "visit", "conversion"]
VALID_SEGMENTS = {"No E-Mail", "Mens E-Mail", "Womens E-Mail"}
VALID_CHANNELS = {"Phone", "Web", "Multichannel"}
VALID_ZIP_CODES = {"Rural", "Surburban", "Urban"}
VALID_HISTORY_SEGMENTS = {
    "1) $0 - $100", "2) $100 - $200", "3) $200 - $350",
    "4) $350 - $500", "5) $500 - $750", "6) $750 - $1,000",
    "7) $1,000 +",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Raw dataset is missing columns: {missing_columns}")

    frame = raw[REQUIRED_COLUMNS].copy()
    duplicate_rows = int(frame.duplicated().sum())

    text_columns = ["history_segment", "zip_code", "channel", "segment"]
    for column in text_columns:
        frame[column] = frame[column].astype("string").str.strip()

    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise")

    if frame[REQUIRED_COLUMNS].isna().any().any():
        missing = frame[REQUIRED_COLUMNS].isna().sum()
        raise ValueError(f"Missing values found; refusing silent row deletion/imputation: {missing[missing > 0].to_dict()}")

    if not np.isfinite(frame[NUMERIC_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Numeric columns contain non-finite values")
    if not frame["recency"].between(1, 12).all():
        raise ValueError("recency must be between 1 and 12")
    if (frame[["history", "spend"]] < 0).any().any():
        raise ValueError("history and spend must be non-negative")
    for column in BINARY_COLUMNS:
        if not frame[column].isin([0, 1]).all():
            raise ValueError(f"{column} must contain only 0/1 values")

    checks = {
        "segment": (set(frame["segment"].unique()), VALID_SEGMENTS),
        "channel": (set(frame["channel"].unique()), VALID_CHANNELS),
        "zip_code": (set(frame["zip_code"].unique()), VALID_ZIP_CODES),
        "history_segment": (set(frame["history_segment"].unique()), VALID_HISTORY_SEGMENTS),
    }
    for column, (observed, allowed) in checks.items():
        unexpected = observed - allowed
        if unexpected:
            raise ValueError(f"Unexpected {column} categories: {sorted(unexpected)}")

    if not frame["conversion"].eq((frame["spend"] > 0).astype(int)).all():
        raise ValueError("conversion must equal 1 exactly when spend is positive")
    if not frame.loc[frame["conversion"].eq(1), "visit"].eq(1).all():
        raise ValueError("Every converted customer must also have a visit")

    # Normalize the source typo while retaining the untouched raw CSV as provenance.
    frame["zip_code"] = frame["zip_code"].replace({"Surburban": "Suburban"})

    arm_code = frame["segment"].map({
        "No E-Mail": 0, "Mens E-Mail": 1, "Womens E-Mail": 2,
    }).astype("int8")
    frame["treatment"] = frame["segment"].ne("No E-Mail").astype("int8")
    frame["treatment_label"] = frame["treatment"].map({0: "No email", 1: "Email"})
    frame["arm_code"] = arm_code

    history_ordinal = frame["history_segment"].str.extract(r"^(\\d+)\\)", expand=False)
    if history_ordinal.isna().any():
        raise ValueError("Could not parse an ordered history-segment index")
    frame["history_segment_ordinal"] = history_ordinal.astype("int8")

    recency_band = pd.cut(
        frame["recency"],
        bins=[0, 3, 6, 9, 12],
        labels=["1-3", "4-6", "7-9", "10-12"],
        include_lowest=True,
    )
    if recency_band.isna().any():
        raise ValueError("Some recency values fall outside the defined bands")
    frame["recency_band"] = recency_band.astype("string")
    frame["history_log1p"] = np.log1p(frame["history"]).round(6)
    frame["history_per_recency"] = (frame["history"] / (frame["recency"] + 1)).round(6)
    frame["prior_category_breadth"] = (frame["mens"] + frame["womens"]).astype("int8")
    frame["prior_category_pattern"] = frame["prior_category_breadth"].map({
        0: "none", 1: "single", 2: "both",
    }).astype("string")

    profile = {
        "dataset": "Hillstrom / MineThatData Email Analytics Challenge",
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "column_names": frame.columns.tolist(),
        "missing_cells": int(frame.isna().sum().sum()),
        "exact_duplicate_rows_retained": duplicate_rows,
        "treatment_arm_counts": {
            str(key): int(value)
            for key, value in frame["segment"].value_counts().sort_index().items()
        },
        "conversion_counts": {
            str(key): int(value)
            for key, value in frame.groupby("segment", observed=True)["conversion"].sum().items()
        },
        "mean_spend_by_arm": {
            str(key): round(float(value), 6)
            for key, value in frame.groupby("segment", observed=True)["spend"].mean().items()
        },
        "recency_band_counts": {
            str(key): int(value)
            for key, value in frame["recency_band"].value_counts(sort=False).items()
        },
        "prior_category_pattern_counts": {
            str(key): int(value)
            for key, value in frame["prior_category_pattern"].value_counts().items()
        },
        "zip_code_normalization": {"Surburban": "Suburban"},
        "derived_features": [
            "treatment", "treatment_label", "arm_code",
            "history_segment_ordinal", "recency_band", "history_log1p",
            "history_per_recency", "prior_category_breadth",
            "prior_category_pattern",
        ],
        "leakage_guardrail": (
            "Candidate pre-treatment features are customer history, recency, "
            "channel, geography, prior purchase indicators and their engineered "
            "variants. Do not use segment, treatment, treatment_label, arm_code, "
            "visit, conversion or spend as predictors. Fit encoders on training "
            "folds only."
        ),
        "duplicate_policy": (
            "Exact duplicates are retained because the source contains no unique "
            "customer identifier; row equality does not establish customer identity."
        ),
    }
    return frame, profile


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_PATH}")

    raw_sha256 = sha256_file(RAW_PATH)
    raw = pd.read_csv(RAW_PATH)
    processed, profile = prepare_dataset(raw)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = OUTPUT_PATH.with_suffix(".csv.tmp")
    processed.to_csv(temporary_output, index=False)
    temporary_output.replace(OUTPUT_PATH)

    profile.update({
        "source_file": str(RAW_PATH.relative_to(ROOT)).replace("\\\\", "/"),
        "source_sha256": raw_sha256,
        "processed_file": str(OUTPUT_PATH.relative_to(ROOT)).replace("\\\\", "/"),
        "processed_sha256": sha256_file(OUTPUT_PATH),
    })
    temporary_profile = PROFILE_PATH.with_suffix(".json.tmp")
    temporary_profile.write_text(json.dumps(profile, indent=2) + "\\n", encoding="utf-8")
    temporary_profile.replace(PROFILE_PATH)

    print(f"Processed {len(processed):,} rows and {len(processed.columns)} columns.")
    print(f"Exact duplicate rows retained: {profile['exact_duplicate_rows_retained']:,}")
    print(f"Saved dataset: {OUTPUT_PATH.relative_to(ROOT)}")
    print(f"Saved profile: {PROFILE_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
