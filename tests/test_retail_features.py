import pandas as pd

from causal_ai.retail_features import build_customer_snapshot


def _transactions():
    rows = [
        ("101", "A1", "P1", "2024-01-15", 2, 10.0),
        ("101", "A2", "P2", "2024-03-01", 1, 200.0),
        ("102", "B1", "P1", "2023-12-01", 1, 30.0),
        ("101", "A3", "P3", "2024-05-01", 1, 50.0),
        ("103", "C1", "P4", "2024-06-29", 1, 5.0),
    ]
    frame = pd.DataFrame(
        rows,
        columns=["customer_id", "invoice_no", "stock_code", "invoice_date", "quantity", "unit_price"],
    )
    frame["invoice_date"] = pd.to_datetime(frame["invoice_date"])
    frame["line_net_revenue"] = frame["quantity"] * frame["unit_price"]
    frame["line_gross_revenue"] = frame["quantity"].clip(lower=0) * frame["unit_price"]
    frame["line_refund_value"] = (-frame["quantity"].clip(upper=0)) * frame["unit_price"]
    return frame


def test_snapshot_uses_only_pre_cutoff_features_and_future_labels():
    transactions = _transactions()
    snapshot = build_customer_snapshot(
        transactions, "2024-04-01", feature_days=180, label_days=90
    ).set_index("customer_id")

    assert snapshot.loc["101", "orders_180d"] == 2
    assert snapshot.loc["101", "net_revenue_180d"] == 220
    assert snapshot.loc["101", "recency_days"] == 31
    assert snapshot.loc["101", "repeat_purchase_90d"] == 1
    assert snapshot.loc["101", "future_net_revenue_90d"] == 50
    assert snapshot.loc["101", "orders_30d"] == 0
    assert snapshot.loc["101", "orders_90d"] == 2
    assert snapshot.loc["101", "net_revenue_90d"] == 220
    assert snapshot.loc["101", "net_revenue_prior_90d"] == 0
    assert snapshot.loc["101", "revenue_momentum_90d"] == 5.0
    assert snapshot["forecast_midpoint_month_sin"].nunique() == 1
    assert snapshot["forecast_midpoint_month_cos"].nunique() == 1
    assert snapshot.loc["102", "churn_90d"] == 1
    assert snapshot.loc["102", "recency_days"] == 122


def test_future_outcome_changes_do_not_change_pre_cutoff_features():
    transactions = _transactions()
    original = build_customer_snapshot(
        transactions, "2024-04-01", feature_days=180, label_days=90
    ).set_index("customer_id")
    changed = transactions.copy()
    changed.loc[changed["invoice_no"] == "A3", "quantity"] = 10
    changed.loc[changed["invoice_no"] == "A3", "line_net_revenue"] = 500
    changed.loc[changed["invoice_no"] == "A3", "line_gross_revenue"] = 500
    altered = build_customer_snapshot(
        changed, "2024-04-01", feature_days=180, label_days=90
    ).set_index("customer_id")

    assert original.loc["101", "net_revenue_180d"] == altered.loc["101", "net_revenue_180d"]
    for column in (
        "orders_30d", "orders_90d", "net_revenue_30d", "net_revenue_90d",
        "net_revenue_prior_90d", "revenue_momentum_90d",
        "forecast_midpoint_month_sin", "forecast_midpoint_month_cos",
    ):
        assert original.loc["101", column] == altered.loc["101", column]
    assert original.loc["101", "future_net_revenue_90d"] != altered.loc["101", "future_net_revenue_90d"]
