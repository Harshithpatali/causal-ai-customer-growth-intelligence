"""Leakage-aware customer features and forward 90-day outcomes."""
from __future__ import annotations

import numpy as np
import pandas as pd

RETAIL_FEATURES = [
    "recency_days",
    "orders_180d",
    "net_revenue_180d",
    "gross_revenue_180d",
    "refund_value_180d",
    "refund_share_180d",
    "average_order_value_180d",
    "units_sold_180d",
    "unique_products_180d",
    "orders_all_time",
    "net_revenue_all_time",
    "customer_age_days",
]

# Additional point-in-time predictors for the 90-day net-revenue forecast.
# Kept separate so retention model selection remains on its original feature set.
RETAIL_REVENUE_FEATURES = RETAIL_FEATURES + [
    "orders_30d",
    "orders_90d",
    "net_revenue_30d",
    "net_revenue_90d",
    "net_revenue_prior_90d",
    "gross_revenue_90d",
    "refund_value_90d",
    "refund_share_90d",
    "units_sold_90d",
    "average_order_value_90d",
    "revenue_momentum_90d",
    "order_momentum_90d",
    "forecast_midpoint_month_sin",
    "forecast_midpoint_month_cos",
]


def _invoice_rollup(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=[
            "customer_id", "invoice_no", "invoice_date", "net_revenue",
            "gross_revenue", "refund_value",
        ])
    return (
        frame.groupby(["customer_id", "invoice_no"], as_index=False)
        .agg(
            invoice_date=("invoice_date", "min"),
            net_revenue=("line_net_revenue", "sum"),
            gross_revenue=("line_gross_revenue", "sum"),
            refund_value=("line_refund_value", "sum"),
        )
    )


def build_customer_snapshot(
    transactions: pd.DataFrame,
    snapshot_date: str | pd.Timestamp,
    feature_days: int = 180,
    label_days: int = 90,
    include_targets: bool = True,
) -> pd.DataFrame:
    """Build a point-in-time customer panel; labels use only the later horizon.

    Customer features are computed from rows strictly before snapshot_date.
    When include_targets=True, the next label_days are attached as outcomes.
    """
    required = {
        "customer_id", "invoice_no", "stock_code", "invoice_date", "quantity",
        "line_net_revenue", "line_gross_revenue", "line_refund_value",
    }
    missing = sorted(required.difference(transactions.columns))
    if missing:
        raise ValueError(f"Missing transaction columns: {missing}")
    if feature_days <= 0 or label_days <= 0:
        raise ValueError("Feature and label windows must be positive")

    cutoff = pd.Timestamp(snapshot_date).normalize()
    label_end = cutoff + pd.Timedelta(value=int(label_days), unit="D")
    history = transactions.loc[transactions["invoice_date"] < cutoff].copy()
    if history.empty:
        raise ValueError(f"No transaction history exists before {cutoff.date()}")

    customers = pd.Index(history["customer_id"].dropna().unique(), name="customer_id")
    history_orders = _invoice_rollup(history)
    positive_history_orders = history_orders.loc[history_orders["net_revenue"] > 0]

    first_seen = history.groupby("customer_id")["invoice_date"].min()
    last_purchase = positive_history_orders.groupby("customer_id")["invoice_date"].max()
    all_order_counts = positive_history_orders.groupby("customer_id")["invoice_no"].nunique()
    all_net_revenue = history.groupby("customer_id")["line_net_revenue"].sum()

    window_start = cutoff - pd.Timedelta(value=int(feature_days), unit="D")
    window = history.loc[history["invoice_date"] >= window_start].copy()
    window_orders = _invoice_rollup(window)
    positive_window_orders = window_orders.loc[window_orders["net_revenue"] > 0]

    feature = pd.DataFrame(index=customers)
    feature.index = feature.index.astype("string")
    feature["orders_all_time"] = all_order_counts.reindex(feature.index).fillna(0)
    feature["net_revenue_all_time"] = all_net_revenue.reindex(feature.index).fillna(0.0)
    feature["orders_180d"] = (
        positive_window_orders.groupby("customer_id")["invoice_no"].nunique()
        .reindex(feature.index).fillna(0)
    )
    feature["net_revenue_180d"] = (
        window.groupby("customer_id")["line_net_revenue"].sum()
        .reindex(feature.index).fillna(0.0)
    )
    feature["gross_revenue_180d"] = (
        window.groupby("customer_id")["line_gross_revenue"].sum()
        .reindex(feature.index).fillna(0.0)
    )
    feature["refund_value_180d"] = (
        window.groupby("customer_id")["line_refund_value"].sum()
        .reindex(feature.index).fillna(0.0)
    )
    feature["refund_share_180d"] = (
        feature["refund_value_180d"]
        / feature["gross_revenue_180d"].replace(0, pd.NA)
    ).fillna(0.0).clip(lower=0.0, upper=5.0)
    feature["average_order_value_180d"] = (
        positive_window_orders.groupby("customer_id")["net_revenue"].mean()
        .reindex(feature.index).fillna(0.0)
    )
    feature["units_sold_180d"] = (
        window.loc[window["quantity"] > 0]
        .groupby("customer_id")["quantity"].sum()
        .reindex(feature.index).fillna(0.0)
    )
    feature["unique_products_180d"] = (
        window.loc[window["quantity"] > 0]
        .groupby("customer_id")["stock_code"].nunique()
        .reindex(feature.index).fillna(0)
    )

    # Shorter temporal windows expose recent momentum without crossing the
    # snapshot boundary. A prior 90-day window is used only when available.
    recent_30_start = cutoff - pd.Timedelta(days=min(30, feature_days))
    recent_90_start = cutoff - pd.Timedelta(days=min(90, feature_days))
    prior_90_start = cutoff - pd.Timedelta(days=min(180, feature_days))
    recent_30 = history.loc[history["invoice_date"] >= recent_30_start]
    recent_90 = history.loc[history["invoice_date"] >= recent_90_start]
    prior_90 = history.loc[
        (history["invoice_date"] >= prior_90_start)
        & (history["invoice_date"] < recent_90_start)
    ]

    def positive_order_counts(source: pd.DataFrame) -> pd.Series:
        orders = _invoice_rollup(source)
        positive_orders = orders.loc[orders["net_revenue"] > 0]
        return positive_orders.groupby("customer_id")["invoice_no"].nunique()

    orders_30 = positive_order_counts(recent_30).reindex(feature.index).fillna(0.0)
    orders_90 = positive_order_counts(recent_90).reindex(feature.index).fillna(0.0)
    orders_prior_90 = positive_order_counts(prior_90).reindex(feature.index).fillna(0.0)
    net_90 = recent_90.groupby("customer_id")["line_net_revenue"].sum().reindex(feature.index).fillna(0.0)
    net_prior_90 = prior_90.groupby("customer_id")["line_net_revenue"].sum().reindex(feature.index).fillna(0.0)
    feature["orders_30d"] = orders_30
    feature["orders_90d"] = orders_90
    feature["net_revenue_30d"] = (
        recent_30.groupby("customer_id")["line_net_revenue"].sum()
        .reindex(feature.index).fillna(0.0)
    )
    feature["net_revenue_90d"] = net_90
    feature["net_revenue_prior_90d"] = net_prior_90
    feature["gross_revenue_90d"] = (
        recent_90.groupby("customer_id")["line_gross_revenue"].sum()
        .reindex(feature.index).fillna(0.0)
    )
    feature["refund_value_90d"] = (
        recent_90.groupby("customer_id")["line_refund_value"].sum()
        .reindex(feature.index).fillna(0.0)
    )
    feature["refund_share_90d"] = (
        feature["refund_value_90d"]
        / feature["gross_revenue_90d"].replace(0, np.nan)
    ).fillna(0.0).clip(lower=0.0, upper=5.0)
    feature["units_sold_90d"] = (
        recent_90.loc[recent_90["quantity"] > 0]
        .groupby("customer_id")["quantity"].sum()
        .reindex(feature.index).fillna(0.0)
    )
    recent_90_orders = _invoice_rollup(recent_90)
    recent_90_positive_orders = recent_90_orders.loc[recent_90_orders["net_revenue"] > 0]
    feature["average_order_value_90d"] = (
        recent_90_positive_orders.groupby("customer_id")["net_revenue"].mean()
        .reindex(feature.index).fillna(0.0)
    )
    feature["revenue_momentum_90d"] = (
        (net_90 - net_prior_90) / net_prior_90.abs().clip(lower=1.0)
    ).clip(lower=-5.0, upper=5.0)
    feature["order_momentum_90d"] = (
        (orders_90 - orders_prior_90) / orders_prior_90.clip(lower=1.0)
    ).clip(lower=-5.0, upper=5.0)
    forecast_midpoint = cutoff + pd.Timedelta(days=float(label_days) / 2.0)
    month_angle = 2.0 * np.pi * (forecast_midpoint.month - 1) / 12.0
    feature["forecast_midpoint_month_sin"] = float(np.sin(month_angle))
    feature["forecast_midpoint_month_cos"] = float(np.cos(month_angle))

    last = last_purchase.reindex(feature.index)
    first = first_seen.reindex(feature.index)
    feature["recency_days"] = (cutoff - last).dt.days.fillna(feature_days * 2)
    feature["customer_age_days"] = (cutoff - first).dt.days.fillna(0)
    feature = feature.replace([float("inf"), float("-inf")], 0).fillna(0)
    feature = feature.reset_index()
    feature["snapshot_date"] = cutoff

    if not include_targets:
        return feature

    if label_end > transactions["invoice_date"].max() + pd.Timedelta(value=1, unit="D"):
        raise ValueError(
            f"Label horizon ending {label_end.date()} exceeds available data "
            f"ending {transactions['invoice_date'].max().date()}"
        )

    future = transactions.loc[
        (transactions["invoice_date"] >= cutoff)
        & (transactions["invoice_date"] < label_end)
    ].copy()
    future_orders = _invoice_rollup(future)
    future_positive_orders = future_orders.loc[future_orders["net_revenue"] > 0]
    future_count = (
        future_positive_orders.groupby("customer_id")["invoice_no"].nunique()
    )
    future_net = future.groupby("customer_id")["line_net_revenue"].sum()
    future_gross = future.groupby("customer_id")["line_gross_revenue"].sum()

    ids = feature["customer_id"]
    feature["future_order_count_90d"] = ids.map(future_count).fillna(0).astype(int)
    feature["future_net_revenue_90d"] = ids.map(future_net).fillna(0.0).astype(float)
    feature["future_gross_revenue_90d"] = ids.map(future_gross).fillna(0.0).astype(float)
    feature["repeat_purchase_90d"] = feature["future_order_count_90d"].gt(0).astype(int)
    feature["churn_90d"] = feature["future_order_count_90d"].eq(0).astype(int)
    return feature
