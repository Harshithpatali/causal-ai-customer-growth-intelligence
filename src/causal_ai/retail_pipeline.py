"""End-to-end rolling-origin retail customer intelligence pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .retail_data import load_online_retail_ii
from .retail_features import build_customer_snapshot
from .retail_models import fit_retail_models
from .retail_analytics import summarize_transactions
from .retail_scenarios import build_public_economics_scenario


DEFAULT_ROLLING_ORIGINS = [
    "2010-06-01",
    "2010-08-30",
    "2010-11-28",
    "2011-02-26",
    "2011-05-27",
]
DEFAULT_FINAL_TEST_DATE = "2011-09-01"


def _money(value):
    result = float(value)
    return result if np.isfinite(result) else None


def _product_performance(transactions: pd.DataFrame, as_of: pd.Timestamp, days: int):
    start = as_of - pd.Timedelta(days=days)
    window = transactions.loc[
        (transactions["invoice_date"] >= start)
        & (transactions["invoice_date"] < as_of)
    ]
    grouped = (
        window.groupby(["stock_code", "description"], dropna=False)
        .agg(
            net_revenue=("line_net_revenue", "sum"),
            gross_revenue=("line_gross_revenue", "sum"),
            refund_value=("line_refund_value", "sum"),
            units_sold=("quantity", lambda values: float(values.clip(lower=0).sum())),
            invoice_count=("invoice_no", "nunique"),
        )
        .reset_index()
        .sort_values("net_revenue", ascending=False)
        .head(15)
    )
    grouped["refund_share"] = np.where(
        grouped["gross_revenue"] > 0,
        grouped["refund_value"] / grouped["gross_revenue"],
        0.0,
    )
    return [
        {
            "stock_code": str(row.stock_code),
            "description": str(row.description),
            "net_revenue": _money(row.net_revenue),
            "gross_revenue": _money(row.gross_revenue),
            "refund_value": _money(row.refund_value),
            "units_sold": float(row.units_sold),
            "invoice_count": int(row.invoice_count),
            "refund_share": float(row.refund_share),
        }
        for row in grouped.itertuples(index=False)
    ]


def _monthly_sales(transactions: pd.DataFrame, as_of: pd.Timestamp, days: int):
    start = as_of - pd.Timedelta(days=days)
    window = transactions.loc[
        (transactions["invoice_date"] >= start)
        & (transactions["invoice_date"] < as_of)
    ].copy()
    window["month"] = window["invoice_date"].dt.to_period("M").astype(str)
    grouped = (
        window.groupby("month")
        .agg(
            net_revenue=("line_net_revenue", "sum"),
            gross_revenue=("line_gross_revenue", "sum"),
            refund_value=("line_refund_value", "sum"),
            invoice_count=("invoice_no", "nunique"),
        )
        .reset_index()
    )
    return [
        {
            "month": str(row.month),
            "net_revenue": _money(row.net_revenue),
            "gross_revenue": _money(row.gross_revenue),
            "refund_value": _money(row.refund_value),
            "invoice_count": int(row.invoice_count),
        }
        for row in grouped.itertuples(index=False)
    ]


def run_retail_profit_pipeline(
    data_path: str | Path = "data/raw/online_retail_ii.xlsx",
    report_path: str | Path = "reports/generated/retail_profit_intelligence.json",
    scores_path: str | Path = "artifacts/local/customer_scores.csv",
    model_path: str | Path = "artifacts/local/retail_profit_models.joblib",
    feature_days: int = 180,
    label_days: int = 90,
    rolling_origin_dates: list[str] | None = None,
    final_test_date: str = DEFAULT_FINAL_TEST_DATE,
    scoring_date: str = DEFAULT_FINAL_TEST_DATE,
    seed: int = 42,
):
    """Build expanding-origin development folds and one untouched later holdout."""
    transactions, source_profile = load_online_retail_ii(data_path, download=True)
    origins = list(DEFAULT_ROLLING_ORIGINS if rolling_origin_dates is None else rolling_origin_dates)
    origins = [pd.Timestamp(value).normalize() for value in origins]
    origins = sorted(origins)
    if len(origins) < 3 or len(set(origins)) != len(origins):
        raise ValueError("At least three unique rolling-origin development dates are required")
    if any(
        (origins[index + 1] - origins[index]).days < label_days
        for index in range(len(origins) - 1)
    ):
        raise ValueError("Development origins must be separated by at least the label horizon")

    final_cutoff = pd.Timestamp(final_test_date).normalize()
    score_cutoff = pd.Timestamp(scoring_date).normalize()
    if score_cutoff != final_cutoff:
        raise ValueError(
            "For a clean final evaluation, scoring_date must equal final_test_date; "
            "scoring forecasts are produced without using final-holdout labels."
        )
    if not all(origin + pd.Timedelta(days=label_days) <= final_cutoff for origin in origins):
        raise ValueError("Every development label horizon must mature before the final test date")
    if final_cutoff <= origins[-1]:
        raise ValueError("Final holdout must be later than every development origin")

    development_cohorts = {
        origin.strftime("%Y-%m-%d"): build_customer_snapshot(
            transactions,
            snapshot_date=origin,
            feature_days=feature_days,
            label_days=label_days,
            include_targets=True,
        )
        for origin in origins
    }
    final_test = build_customer_snapshot(
        transactions,
        snapshot_date=final_cutoff,
        feature_days=feature_days,
        label_days=label_days,
        include_targets=True,
    )
    scoring_snapshot = build_customer_snapshot(
        transactions,
        snapshot_date=score_cutoff,
        feature_days=feature_days,
        label_days=label_days,
        include_targets=False,
    )

    scores, model_report = fit_retail_models(
        development_cohorts,
        final_test,
        scoring_snapshot,
        seed=seed,
        feature_days=feature_days,
        label_days=label_days,
    )

    recent_start = score_cutoff - pd.Timedelta(days=feature_days)
    recent = transactions.loc[
        (transactions["invoice_date"] >= recent_start)
        & (transactions["invoice_date"] < score_cutoff)
    ]
    gross_sales = float(recent["line_gross_revenue"].sum())
    net_sales = float(recent["line_net_revenue"].sum())
    refund_value = float(recent["line_refund_value"].sum())
    recent_orders = (
        recent.groupby(["customer_id", "invoice_no"])["line_net_revenue"]
        .sum()
    )
    positive_order_count = int((recent_orders > 0).sum())
    aov = (
        float(recent_orders.loc[recent_orders > 0].mean())
        if (recent_orders > 0).any() else 0.0
    )
    repeat_rate = float(scores["orders_all_time"].ge(2).mean())
    revenue_by_customer = float(scores["net_revenue_all_time"].mean())
    churn_probability_mean = float(scores["probability_of_churn_90d"].mean())

    first_origin = origins[0].date().isoformat()
    second_origin = origins[1].date().isoformat()
    final_date_text = final_cutoff.date().isoformat()
    public_economics_scenario = build_public_economics_scenario(
        transactions, evaluate_models=True, feature_days=feature_days,
        label_days=label_days, seed=seed,
    )

    report = {
        "schema_version": "2.1",
        "product": "Customer Profit Intelligence Platform",
        "industry": "E-commerce / Retail",
        "dataset": source_profile,
        "temporal_protocol": {
            "feature_window_days": int(feature_days),
            "label_horizon_days": int(label_days),
            "rolling_origin_development_snapshots": [
                origin.date().isoformat() for origin in origins
            ],
            "rolling_origin_validation_snapshots": [
                origin.date().isoformat() for origin in origins[1:]
            ],
            "train_snapshot": first_origin,
            "validation_snapshot": second_origin,
            "test_snapshot": final_date_text,
            "final_holdout_snapshot": final_date_text,
            "scoring_snapshot": score_cutoff.date().isoformat(),
            "final_holdout_is_after_all_development_origins": final_cutoff > origins[-1],
            "all_development_labels_mature_before_final_holdout": True,
            "final_holdout_used_for_model_selection_or_calibration": False,
            "development_origins_are_separated_by_label_horizon": True,
        },
        "commercial_analytics": summarize_transactions(transactions),
        "historical_commercial_baseline": {
            "currency": "GBP",
            "feature_period_start": recent_start.date().isoformat(),
            "feature_period_end_exclusive": score_cutoff.date().isoformat(),
            "gross_sales": _money(gross_sales),
            "net_sales_after_returns": _money(net_sales),
            "refund_value": _money(refund_value),
            "refund_share_of_gross_sales": (
                float(refund_value / gross_sales) if gross_sales > 0 else None
            ),
            "positive_net_invoices": positive_order_count,
            "average_positive_net_invoice_value": _money(aov),
            "customers_scored": int(len(scores)),
            "historical_repeat_customer_share": repeat_rate,
            "mean_all_time_net_revenue_per_scored_customer": _money(revenue_by_customer),
            "mean_predicted_90d_churn_probability": churn_probability_mean,
            "monthly_sales": _monthly_sales(transactions, score_cutoff, 365),
            "top_products_by_net_sales": _product_performance(
                transactions, score_cutoff, feature_days
            ),
        },
        "customer_model_evaluation": model_report,
        "public_economics_scenario": public_economics_scenario,
        "business_capabilities": {
            "customer_value_and_rfm": "historical transaction measures plus calibrated 90-day behavioural inactivity risk",
            "repeat_purchase_and_churn_risk": "expanding-window rolling-origin classification with a final untouched later holdout",
            "customer_revenue": "direct all-customer forecast of signed 90-day net revenue with rolling-origin calibration",
            "retention_budget": "not enabled as a customer targeting policy; requires randomized incremental-contribution evidence",
            "customer_acquisition": "LTV:CAC affordability calculator using an assumed lifetime multiplier",
            "discount_optimization": "break-even order-volume lift calculator; no causal price elasticity is identified",
            "marketing_incrementality": "requires randomized treatment/control assignment and observed contribution outcomes",
        },
        "evidence_boundaries": [
            "Online Retail II has sales prices and signed quantities but no product cost/COGS; net sales are not gross profit.",
            "The dataset has no marketing treatment assignment, offer exposure, channel spend or acquisition cost.",
            "The 90-day no-purchase label is a behavioural inactivity proxy, not contractual churn.",
            "The direct revenue model predicts signed historical net sales; it does not estimate the causal effect of a retention offer.",
            "Contribution margin, retention save rate, contact cost, lifetime multiplier and CAC are not observed.",
            "Discount response and price elasticity cannot be causally identified from observed transaction prices alone.",
            "All monetary fields are GBP as recorded in the UCI source; there is no inflation or currency normalization.",
            "Final holdout labels are excluded from model selection, probability calibration, revenue calibration and customer-score fitting.",
        ],
        "recommended_next_measurements": [
            "Product COGS, fulfilment, payment, refund handling and service costs",
            "Customer acquisition source, campaign spend and first-touch attribution",
            "Offer eligibility, randomized assignment, exposure and per-contact cost",
            "One complete outcome record for every randomized eligible customer, including zero-purchase customers",
            "Fixed 90-day customer contribution outcome after returns and all agreed variable costs",
            "Randomized retention/discount holdouts with a pre-registered primary contribution outcome",
            "Longer observation windows for customer lifetime value and cohort payback",
        ],
    }

    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\\n",
        encoding="utf-8",
    )

    score_file = Path(scores_path)
    score_file.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(score_file, index=False)

    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "report": model_report,
            "customer_scores_modelled_at": score_cutoff.isoformat(),
            "customer_scores": scores,
            "feature_days": feature_days,
            "label_days": label_days,
            "final_holdout_used_for_fitting": False,
        },
        model_file,
    )
    return report, scores


def main():
    """CLI entry point for direct local execution."""
    return run_retail_profit_pipeline()


if __name__ == "__main__":
    main()
