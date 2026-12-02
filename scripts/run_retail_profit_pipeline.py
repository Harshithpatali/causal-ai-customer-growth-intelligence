"""Run the public-data Customer Profit Intelligence pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causal_ai.retail_pipeline import run_retail_profit_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Build a retail customer value, retention and profit-scenario report."
    )
    parser.add_argument("--data", default="data/raw/online_retail_ii.xlsx")
    parser.add_argument("--report", default="reports/retail_profit_intelligence.json")
    parser.add_argument("--scores", default="reports/retail_customer_scores.csv")
    parser.add_argument("--model", default="artifacts/retail_profit_models.joblib")
    parser.add_argument("--feature-days", type=int, default=180)
    parser.add_argument("--label-days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report, scores = run_retail_profit_pipeline(
        data_path=args.data,
        report_path=args.report,
        scores_path=args.scores,
        model_path=args.model,
        feature_days=args.feature_days,
        label_days=args.label_days,
        seed=args.seed,
    )
    print(json.dumps({
        "report": args.report,
        "customer_scores": args.scores,
        "customers_scored": int(len(scores)),
        "retention_model": report["customer_model_evaluation"]["temporal_evaluation"]["selected_retention_model"],
        "test_average_precision": report["customer_model_evaluation"]["temporal_evaluation"]["test_retention_metrics"]["average_precision"],
        "test_revenue_mae": report["customer_model_evaluation"]["temporal_evaluation"]["test_expected_revenue_metrics"]["mae"],
        "net_sales_180d_gbp": report["historical_commercial_baseline"]["net_sales_after_returns"],
    }, indent=2))


if __name__ == "__main__":
    main()
