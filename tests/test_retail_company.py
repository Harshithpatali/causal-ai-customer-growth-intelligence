import numpy as np
import pandas as pd
import pytest

from causal_ai.retail_company import (
    analyze_company_transactions,
    build_company_customer_snapshot,
    build_company_inventory_plan,
    validate_company_transactions,
)


def _company_transactions(customer_count=180, months=42, seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2021-01-01")
    for customer_index in range(customer_count):
        customer = f"C{customer_index:04d}"
        propensity = 0.30 if customer_index % 3 == 0 else (0.12 if customer_index % 3 == 1 else 0.05)
        ticket = float(rng.uniform(35, 220))
        for month in range(months):
            if rng.random() >= propensity:
                continue
            date = start + pd.DateOffset(months=month) + pd.Timedelta(days=int(rng.integers(0, 26)))
            quantity = int(rng.integers(1, 5))
            revenue = round(ticket * quantity, 2)
            cogs = round(revenue * 0.58, 2)
            rows.append({
                "customer_id": customer, "order_id": f"{customer}-{month}",
                "order_line_id": f"{customer}-{month}-1", "order_timestamp": date,
                "product_id": f"P{(customer_index + month) % 12:02d}",
                "quantity": quantity, "net_revenue": revenue, "cogs": cogs,
                "fulfilment_cost": 2.25, "payment_fee": round(revenue * 0.02, 2),
                "service_cost": 0.5, "refund_handling_cost": 0.0,
                "campaign_cost": 0.0, "currency": "GBP",
                "acquisition_channel": "organic" if customer_index % 2 else "paid_search",
                "region": "UK",
            })
    return pd.DataFrame(rows)


def test_company_validation_calculates_observed_contribution_and_signed_cogs():
    frame = pd.DataFrame([{
        "customer_id": "A", "order_id": "O1", "order_line_id": "1",
        "order_timestamp": "2024-01-01", "product_id": "P1", "quantity": 1,
        "net_revenue": 100, "cogs": 55, "fulfilment_cost": 4,
        "payment_fee": 2, "service_cost": 1, "refund_handling_cost": 0,
        "campaign_cost": 0, "currency": "GBP",
    }, {
        "customer_id": "A", "order_id": "O2", "order_line_id": "2",
        "order_timestamp": "2024-01-02", "product_id": "P1", "quantity": -1,
        "net_revenue": -100, "cogs": -55, "fulfilment_cost": 0,
        "payment_fee": 0, "service_cost": 0, "refund_handling_cost": 3,
        "campaign_cost": 0, "currency": "GBP",
    }])
    normalized, summary = validate_company_transactions(frame)
    assert normalized["line_contribution"].tolist() == pytest.approx([38, -48])
    assert summary["contribution_before_campaign"] == pytest.approx(-10)
    assert summary["currency"] == "GBP"


def test_company_validation_rejects_missing_cost_columns_and_duplicate_order_lines():
    frame = _company_transactions()
    with pytest.raises(ValueError, match="missing required columns"):
        validate_company_transactions(frame.drop(columns=["cogs"]))
    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate order_id"):
        validate_company_transactions(duplicate)


def test_company_snapshot_uses_pre_cutoff_features_and_forward_contribution_labels():
    frame, _ = validate_company_transactions(_company_transactions(customer_count=90, months=16))
    cutoff = pd.Timestamp("2022-01-01")
    snapshot = build_company_customer_snapshot(frame, cutoff, feature_days=180, label_days=90)
    assert {"contribution_180d", "orders_90d", "future_contribution_90d",
            "repeat_purchase_90d", "customer_age_days"}.issubset(snapshot.columns)
    altered = frame.copy()
    post_cutoff = altered["order_timestamp"] >= cutoff
    altered.loc[post_cutoff, "net_revenue"] *= 5
    altered.loc[post_cutoff, "line_contribution"] *= 5
    altered_snapshot = build_company_customer_snapshot(
        altered, cutoff, feature_days=180, label_days=90
    )
    pd.testing.assert_series_equal(snapshot["contribution_180d"], altered_snapshot["contribution_180d"])
    assert not np.allclose(snapshot["future_contribution_90d"], altered_snapshot["future_contribution_90d"])


def test_company_model_pipeline_runs_temporal_validation_and_gated_scores():
    result = analyze_company_transactions(
        _company_transactions(customer_count=180, months=42),
        feature_days=180, label_days=90, max_origins=8,
    )
    report = result["model_report"]
    assert len(report["rolling_origin_folds"]) >= 2
    assert report["final_holdout_used_for_model_selection"] is False
    assert report["purchase_model"]["final_holdout_metrics"]["n"] >= 40
    assert report["contribution_model"]["final_holdout_metrics"]["mae"] >= 0
    assert report["contribution_model"]["final_holdout_target_distribution"]["n"] == report["contribution_model"]["final_holdout_metrics"]["n"]
    assert len(report["contribution_model"]["validation_fold_diagnostics"]) == len(report["rolling_origin_folds"])
    assert result["scores"]["probability_of_purchase_90d"].between(0, 1).all()
    assert result["scores"]["operational_release_gate"].eq(report["recommendations_enabled"]).all()


def test_inventory_reorder_plan_uses_on_hand_and_on_order_stock():
    frame, _ = validate_company_transactions(_company_transactions(customer_count=90, months=18))
    inventory = pd.DataFrame([{
        "product_id": "P00", "snapshot_timestamp": "2024-01-01",
        "on_hand_units": 1, "on_order_units": 2,
        "lead_time_days": 10, "safety_stock_units": 3,
    }])
    plan = build_company_inventory_plan(frame, inventory, lookback_days=90)
    assert plan.loc[0, "inventory_position"] == 3
    assert plan.loc[0, "recommended_reorder_units"] >= 0
    assert plan.loc[0, "evidence_type"] == "recent_observed_sales_velocity_not_stockout_adjusted"
