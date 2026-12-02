"""Leakage-aware customer features and forward 90-day outcomes."""
from __future__ import annotations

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
