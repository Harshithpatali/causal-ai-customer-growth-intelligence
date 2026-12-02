"""End-to-end public-data retail customer profit intelligence pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .retail_data import load_online_retail_ii
from .retail_features import build_customer_snapshot
from .retail_models import fit_retail_models


DEFAULT_COHORTS = {
    "train": "2010-06-01",
    "validation": "2010-09-01",
    "test": "2011-01-01",
}
DEFAULT_SCORING_DATE = "2011-09-01"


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
    report_path: str | Path = "reports/retail_profit_intelligence.json",
    scores_path: str | Path = "reports/retail_customer_scores.csv",
    model_path: str | Path = "artifacts/retail_profit_models.joblib",
    feature_days: int = 180,
    label_days: int = 90,
    cohort_dates: dict | None = None,
    scoring_date: str = DEFAULT_SCORING_DATE,
    seed: int = 42,
):
    """Build temporal cohorts, evaluate repeat-purchase risk and score customers."""
    transactions, source_profile = load_online_retail_ii(data_path, download=True)
    dates = dict(DEFAULT_COHORTS if cohort_dates is None else cohort_dates)
    if set(dates) != {"train", "validation", "test"}:
        raise ValueError("cohort_dates must define train, validation and test snapshots")
    ordered_dates = [pd.Timestamp(dates[name]).normalize() for name in ("train", "validation", "test")]
    score_cutoff = pd.Timestamp(scoring_date).normalize()
    if not (ordered_dates[0] < ordered_dates[1] < ordered_dates[2] < score_cutoff):
        raise ValueError("Train, validation, test and scoring snapshots must be strictly chronological")

    cohorts = {
        name: build_customer_snapshot(
            transactions,
            snapshot_date=date,
            feature_days=feature_days,
            label_days=label_days,
            include_targets=True,
        )
        for name, date in dates.items()
    }
    scoring_snapshot = build_customer_snapshot(
        transactions,
        snapshot_date=scoring_date,
        feature_days=feature_days,
        label_days=label_days,
        include_targets=False,
    )
    scores, model_report = fit_retail_models(
        cohorts["train"],
        cohorts["validation"],
        cohorts["test"],
        scoring_snapshot,
        seed=seed,
        feature_days=feature_days,
        label_days=label_days,
    )

    score_date = pd.Timestamp(scoring_date).normalize()
    recent_start = score_date - pd.Timedelta(days=feature_days)
    recent = transactions.loc[
        (transactions["invoice_date"] >= recent_start)
        & (transactions["invoice_date"] < score_date)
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

    report = {
        "schema_version": "1.0",
        "product": "Customer Profit Intelligence Platform",
        "industry": "E-commerce / Retail",
        "dataset": source_profile,
        "temporal_protocol": {
            "feature_window_days": int(feature_days),
            "label_horizon_days": int(label_days),
            "train_snapshot": str(dates["train"]),
            "validation_snapshot": str(dates["validation"]),
            "test_snapshot": str(dates["test"]),
            "scoring_snapshot": score_date.date().isoformat(),
            "test_is_later_than_train_and_validation": (
                pd.Timestamp(dates["train"]) < pd.Timestamp(dates["validation"])
                < pd.Timestamp(dates["test"])
            ),
            "scoring_snapshot_is_after_test": score_date > pd.Timestamp(dates["test"]),
        },
        "historical_commercial_baseline": {
            "currency": "GBP",
            "feature_period_start": recent_start.date().isoformat(),
            "feature_period_end_exclusive": score_date.date().isoformat(),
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
            "monthly_sales": _monthly_sales(transactions, score_date, 365),
            "top_products_by_net_sales": _product_performance(
                transactions, score_date, feature_days
            ),
        },
        "customer_model_evaluation": model_report,
        "business_capabilities": {
            "customer_value_and_rfm": "historical transaction measures plus a 90-day conditional revenue proxy",
            "repeat_purchase_and_churn_risk": "temporal 90-day no-purchase classification",
            "retention_budget": "scenario allocator; save rate and contact cost are user assumptions",
            "customer_acquisition": "LTV:CAC affordability calculator using an assumed lifetime multiplier",
            "discount_optimization": "break-even order-volume lift calculator; no causal price elasticity is identified",
            "marketing_incrementality": "requires a future randomized treatment/control campaign dataset",
        },
        "evidence_boundaries": [
            "Online Retail II has sales prices and signed quantities but no product cost/COGS; net sales are not gross profit.",
            "The dataset has no marketing treatment assignment, offer exposure, channel spend or acquisition cost.",
            "The 90-day no-purchase label is a behavioural inactivity proxy, not contractual churn.",
            "The conditional revenue model is predictive and does not estimate the causal effect of a retention offer.",
            "Contribution margin, retention save rate, contact cost, lifetime multiplier and CAC are scenario assumptions.",
            "Discount response and price elasticity cannot be causally identified from observed transaction prices alone.",
            "All monetary fields are GBP as recorded in the UCI source; there is no inflation or currency normalization.",
        ],
        "recommended_next_measurements": [
            "Product COGS, fulfilment, payment, refund handling and service costs",
            "Customer acquisition source, campaign spend and first-touch attribution",
            "Offer eligibility, treatment assignment, exposure and contact cost",
            "Randomized retention/discount holdouts with a fixed 90-day contribution outcome",
            "Longer observation windows for customer lifetime value and cohort payback",
        ],
    }

    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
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
            "customer_scores_modelled_at": score_date.isoformat(),
            "customer_scores": scores,
            "feature_days": feature_days,
            "label_days": label_days,
        },
        model_file,
    )
    return report, scores


def main():
    """CLI entry point for direct local execution."""
    return run_retail_profit_pipeline()


if __name__ == "__main__":
    main()
