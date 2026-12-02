import numpy as np
import pandas as pd
import pytest

from causal_ai.retail_analytics import (
    forecast_monthly_revenue,
    normalize_uploaded_transactions,
    profile_dataframe,
    suggest_column_mapping,
    summarize_transactions,
)


def sample_upload():
    rows = []
    for month in range(1, 9):
        for customer in ("C1", "C2"):
            rows.append({
                "Order ID": f"{month}-{customer}",
                "Customer ID": customer,
                "Product ID": "SKU-1" if customer == "C1" else "SKU-2",
                "Date": f"2024-{month:02d}-10",
                "Quantity": 2,
                "Unit Price": 15.0 + month,
                "Country": "UK" if customer == "C1" else "France",
            })
    rows.append({
        "Order ID": "RETURN-1",
        "Customer ID": "C1",
        "Product ID": "SKU-1",
        "Date": "2024-08-20",
        "Quantity": -1,
        "Unit Price": 23.0,
        "Country": "UK",
    })
    return pd.DataFrame(rows)


def test_column_mapping_detects_common_retail_headers():
    frame = sample_upload()
    mapping = suggest_column_mapping(frame.columns)
    assert mapping["transaction_date"] == "Date"
    assert mapping["customer_id"] == "Customer ID"
    assert mapping["quantity"] == "Quantity"
    assert mapping["unit_price"] == "Unit Price"
    assert mapping["order_id"] == "Order ID"


def test_profile_dataframe_reports_missing_duplicates_and_schema():
    frame = pd.concat([sample_upload(), sample_upload().iloc[[0]]], ignore_index=True)
    frame.loc[1, "Customer ID"] = None
    profile = profile_dataframe(frame)
    assert profile["rows"] == len(frame)
    assert profile["duplicate_rows"] >= 1
    customer = next(row for row in profile["column_profile"] if row["column"] == "Customer ID")
    assert customer["missing"] == 1


def test_normalize_upload_preserves_negative_revenue_and_reports_exclusions():
    frame = sample_upload()
    frame.loc[len(frame)] = {
        "Order ID": "BAD-DATE",
        "Customer ID": "C3",
        "Product ID": "SKU-3",
        "Date": "not-a-date",
        "Quantity": 1,
        "Unit Price": 10,
        "Country": "UK",
    }
    mapping = suggest_column_mapping(frame.columns)
    normalized, audit = normalize_uploaded_transactions(frame, mapping)
    assert audit["rows_received"] == len(frame)
    assert audit["rows_analysed"] == len(frame) - 1
    assert audit["invalid_dates"] == 1
    assert normalized["line_net_revenue"].min() < 0
    assert normalized["line_refund_value"].sum() == pytest.approx(23.0)


def test_transaction_summaries_include_cohorts_markets_and_returns():
    frame = sample_upload()
    normalized, _ = normalize_uploaded_transactions(frame, suggest_column_mapping(frame.columns))
    result = summarize_transactions(normalized)
    assert result["kpis"]["customers"] == 2
    assert result["kpis"]["invoices"] == len(frame)
    assert result["kpis"]["refund_value"] == pytest.approx(23.0)
    assert result["kpis"]["refund_share"] > 0
    assert result["country_performance"][0]["country"] in {"UK", "France"}
    assert result["cohort_retention"]
    assert result["customer_segments"]
    assert result["monthly_product_demand"]
    assert {row["stock_code"] for row in result["monthly_product_demand"]} == {"SKU-1", "SKU-2"}


def test_monthly_forecast_uses_rolling_origin_validation():
    monthly = pd.DataFrame({
        "month": pd.period_range("2023-01", periods=9, freq="M").astype(str),
        "net_revenue": [100, 110, 120, 115, 130, 145, 150, 160, 170],
    })
    result = forecast_monthly_revenue(monthly, horizon=3)
    assert result["available"] is True
    assert result["validation_periods"] >= 2
    assert len(result["forecast"]) == 3
    assert result["forecast"][0]["month"] == "2023-10"
    assert result["selected_method"] in {"trailing_3_month_mean", "linear_trend"}


def test_monthly_forecast_declines_when_history_is_too_short():
    monthly = pd.DataFrame({
        "month": ["2024-01", "2024-02", "2024-03"],
        "net_revenue": [10, 12, 14],
    })
    result = forecast_monthly_revenue(monthly)
    assert result["available"] is False


def test_profile_dataframe_flags_numeric_outliers_without_modifying_data():
    frame = sample_upload()
    frame.loc[0, "Unit Price"] = 10000.0
    profile = profile_dataframe(frame)
    price = next(row for row in profile["column_profile"] if row["column"] == "Unit Price")
    assert price["outlier_count"] == 1
    assert price["outlier_pct"] > 0
    assert frame.loc[0, "Unit Price"] == 10000.0
