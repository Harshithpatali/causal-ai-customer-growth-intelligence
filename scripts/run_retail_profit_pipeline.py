"""Run the reproducible UCI Online Retail II intelligence pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causal_ai.retail_pipeline import run_retail_profit_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build observed retail analytics and leakage-safe customer diagnostics."
    )
    parser.add_argument("--data", default="data/raw/online_retail_ii.xlsx")
    parser.add_argument("--report", default="reports/generated/retail_profit_intelligence.json")
    parser.add_argument("--scores", default="artifacts/local/customer_scores.csv")
    parser.add_argument("--model", default="artifacts/local/retail_models.joblib")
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
    evaluation = report["customer_model_evaluation"]["temporal_evaluation"]
    print(json.dumps({
        "dataset": report["dataset"]["dataset"],
        "rows_read": report["dataset"]["rows_read"],
        "valid_customer_transaction_lines": report["dataset"]["valid_customer_transaction_lines"],
        "customers_scored": int(len(scores)),
        "report": args.report,
        "scores_local_only": args.scores,
        "model_local_only": args.model,
        "test_average_precision": evaluation["test_retention_metrics"]["average_precision"],
        "test_revenue_mae": evaluation["test_expected_revenue_metrics"]["mae"],
        "evidence_boundary": "Observed sales are not profit; predictions are not causal uplift.",
    }, indent=2))


if __name__ == "__main__":
    main()
