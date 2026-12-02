"""Public retail transaction ingestion with explicit revenue/return semantics."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import requests

UCI_DATASET_URL = "https://archive.ics.uci.edu/static/public/502/online%2Bretail%2Bii.zip"
DATASET_NAME = "UCI Online Retail II"
DATASET_ID = 502
DATASET_LICENSE = "CC BY 4.0"
DATASET_CITATION = (
    "Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. "
    "https://doi.org/10.24432/C5CG6D."
)
REQUIRED_COLUMNS = (
    "invoice_no", "stock_code", "description", "quantity",
    "invoice_date", "unit_price", "customer_id", "country",
)


def download_online_retail_ii(path: str | Path = "data/raw/online_retail_ii.xlsx") -> Path:
    """Download the official UCI archive and extract only its workbook."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 1_000_000:
        return destination

    response = requests.get(
        UCI_DATASET_URL,
        timeout=(20, 240),
        headers={"User-Agent": "Customer-Profit-Intelligence/1.0"},
    )
    response.raise_for_status()
    content = response.content
    if not zipfile.is_zipfile(BytesIO(content)):
        raise ValueError("UCI response is not a valid ZIP archive")

    with zipfile.ZipFile(BytesIO(content)) as archive:
        workbooks = [
            name for name in archive.namelist()
            if name.lower().endswith(".xlsx") and not name.startswith("__MACOSX/")
        ]
        if not workbooks:
            raise FileNotFoundError("UCI archive did not contain an Excel workbook")
        workbook_name = sorted(workbooks)[0]
        workbook = archive.read(workbook_name)

    if len(workbook) < 1_000_000:
        raise ValueError("Extracted UCI workbook is unexpectedly small")
    destination.write_bytes(workbook)
    return destination


def _numeric_outlier_profile(frame: pd.DataFrame) -> list[dict]:
    """Flag positive quantity and price IQR outliers without modifying source rows."""
    results = []
    for column in ("quantity", "unit_price"):
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        values = values.loc[values > 0]
        if len(values) < 4:
            continue
        q1, q3 = float(values.quantile(0.25)), float(values.quantile(0.75))
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((values < lower) | (values > upper)).sum())
        results.append({
            "column": str(column),
            "numeric_values": int(len(values)),
            "lower_fence": float(lower),
            "upper_fence": float(upper),
            "outlier_count": count,
            "outlier_share": float(count / len(values)),
        })
    return results


def _canonicalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "invoice": "invoice_no",
        "invoiceno": "invoice_no",
        "stockcode": "stock_code",
        "description": "description",
        "quantity": "quantity",
        "invoicedate": "invoice_date",
        "price": "unit_price",
        "unitprice": "unit_price",
        "customerid": "customer_id",
        "country": "country",
    }
    rename = {}
    for column in frame.columns:
        key = "".join(character for character in str(column).casefold() if character.isalnum())
        if key in aliases:
            rename[column] = aliases[key]
    return frame.rename(columns=rename)


def load_online_retail_ii(
    path: str | Path = "data/raw/online_retail_ii.xlsx",
    download: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Read both source worksheets and normalize them into transaction lines."""
    source_path = Path(path)
    if not source_path.exists():
        if not download:
            raise FileNotFoundError(source_path)
        download_online_retail_ii(source_path)

    sheets = pd.read_excel(source_path, sheet_name=None, engine="openpyxl")
    if not sheets:
        raise ValueError("The UCI workbook contains no readable worksheets")
    raw = pd.concat(
        [sheet for sheet in sheets.values() if sheet is not None and not sheet.empty],
        ignore_index=True,
    )
    raw = _canonicalize_columns(raw)
    missing = sorted(set(REQUIRED_COLUMNS).difference(raw.columns))
    if missing:
        raise ValueError(f"Online Retail II is missing required columns: {missing}")

    rows_read = int(len(raw))
    customer_missing = int(raw["customer_id"].isna().sum())
    duplicate_source_rows = int(raw.duplicated().sum())
    missing_by_column = {
        str(column): int(count)
        for column, count in raw.isna().sum().items()
    }
    source_dtypes = {
        str(column): str(dtype) for column, dtype in raw.dtypes.items()
    }
    raw["invoice_no"] = raw["invoice_no"].astype("string").str.strip()
    raw["stock_code"] = raw["stock_code"].astype("string").str.strip()
    raw["description"] = raw["description"].astype("string").fillna("Unknown product")
    raw["country"] = raw["country"].astype("string").fillna("Unknown")

    raw["invoice_date"] = pd.to_datetime(raw["invoice_date"], errors="coerce")
    raw["quantity"] = pd.to_numeric(raw["quantity"], errors="coerce")
    raw["unit_price"] = pd.to_numeric(raw["unit_price"], errors="coerce")
    numeric_outlier_profile = _numeric_outlier_profile(raw)

    numeric_customer = pd.to_numeric(raw["customer_id"], errors="coerce")
    integral_customer = numeric_customer.notna() & np.isclose(
        numeric_customer.fillna(0).to_numpy(),
        np.round(numeric_customer.fillna(0).to_numpy()),
    )
    numeric_customer = numeric_customer.where(integral_customer)
    raw["customer_id"] = numeric_customer.round().astype("Int64").astype("string")

    valid = (
        raw["invoice_no"].notna()
        & raw["stock_code"].notna()
        & raw["invoice_date"].notna()
        & raw["quantity"].notna()
        & raw["unit_price"].notna()
        & raw["quantity"].ne(0)
        & raw["unit_price"].gt(0)
        & raw["customer_id"].notna()
    )
    valid_rows = raw.loc[valid].copy()
    cancellation = valid_rows["invoice_no"].str.upper().str.startswith("C", na=False)
    valid_rows.loc[cancellation, "quantity"] = (
        -valid_rows.loc[cancellation, "quantity"].abs()
    )

    valid_rows["line_net_revenue"] = (
        valid_rows["quantity"] * valid_rows["unit_price"]
    )
    valid_rows["line_gross_revenue"] = (
        valid_rows["quantity"].clip(lower=0) * valid_rows["unit_price"]
    )
    valid_rows["line_refund_value"] = (
        -valid_rows["quantity"].clip(upper=0) * valid_rows["unit_price"]
    )
    valid_rows["is_cancellation"] = cancellation.astype(bool)
    valid_rows["is_return_line"] = valid_rows["quantity"].lt(0)

    if valid_rows.empty:
        raise ValueError("No valid customer transaction lines remain after validation")
    if not np.isfinite(valid_rows["line_net_revenue"].to_numpy(dtype=float)).all():
        raise ValueError("Transaction revenue contains non-finite values")

    profile = {
        "dataset": DATASET_NAME,
        "dataset_id": DATASET_ID,
        "license": DATASET_LICENSE,
        "citation": DATASET_CITATION,
        "source_url": "https://archive.ics.uci.edu/dataset/502/online+retail+ii",
        "source_workbook": str(source_path),
        "worksheets": [str(name) for name in sheets],
        "rows_read": rows_read,
        "duplicate_source_rows": duplicate_source_rows,
        "missing_by_column": missing_by_column,
        "source_dtypes": source_dtypes,
        "numeric_outlier_profile": numeric_outlier_profile,
        "valid_customer_transaction_lines": int(len(valid_rows)),
        "rows_missing_customer_id": customer_missing,
        "rows_excluded_by_validation": int(rows_read - len(valid_rows)),
        "unique_customers": int(valid_rows["customer_id"].nunique()),
        "unique_invoices": int(valid_rows["invoice_no"].nunique()),
        "unique_products": int(valid_rows["stock_code"].nunique()),
        "cancellation_lines": int(valid_rows["is_cancellation"].sum()),
        "return_lines": int(valid_rows["is_return_line"].sum()),
        "date_min": valid_rows["invoice_date"].min().date().isoformat(),
        "date_max": valid_rows["invoice_date"].max().date().isoformat(),
        "currency": "GBP",
        "revenue_semantics": (
            "Net sales = signed quantity × unit price; cancellation and return lines "
            "are retained as negative revenue. Gross sales exclude negative quantities."
        ),
        "cost_data_available": False,
        "marketing_treatment_available": False,
        "acquisition_cost_available": False,
    }
    return valid_rows.reset_index(drop=True), profile
