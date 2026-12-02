"""Run the profit-oriented learner-selection and one-shot holdout pipeline."""
from __future__ import annotations
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pathlib import Path
from causal_ai.data import load_data, validate_data
from causal_ai.profit_pipeline import run_profit_oriented_pipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/hillstrom.csv")
    parser.add_argument("--campaign-budget", type=float, required=True)
    parser.add_argument("--contribution-margin", type=float, required=True)
    parser.add_argument("--contact-cost", type=float, required=True)
    parser.add_argument("--eligible-population", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--estimators", type=int, default=100)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--report", default="reports/profit_policy_evaluation.json")
    parser.add_argument("--model", default="artifacts/profit_policy.joblib")
    args = parser.parse_args()
    report = Path(args.report)
    model_output = Path(args.model)
    if model_output.exists():
        raise FileExistsError(
            f"{model_output} already exists; refusing to overwrite an existing candidate or approved artifact."
        )
    if report.exists():
        raise FileExistsError(
            f"{report} already exists. The randomized test holdout has already been exposed. "
            "Do not rerun this evaluation on the same holdout to tune or select another policy."
        )
    data = load_data(args.data)
    validation = validate_data(data)
    if not validation["valid"]:
        raise ValueError(f"Dataset validation failed: {validation['issues']}")
    result = run_profit_oriented_pipeline(
        data, campaign_budget=args.campaign_budget,
        contribution_margin=args.contribution_margin, contact_cost=args.contact_cost,
        eligible_population=args.eligible_population, seed=args.seed,
        n_estimators=args.estimators, n_bootstrap=args.bootstrap,
        report_path=args.report, model_path=args.model,
    )
    print("Selection status:", result["model_development"]["selection_status"])
    print("Selected candidate:", result["model_development"]["selected_candidate"])
    print("Final promotion:", result["final_randomized_test"]["promotion"])
    print("Evaluation report:", args.report)
    if Path(args.model).exists():
        print("Prospective-experiment candidate artifact:", args.model)

if __name__ == "__main__":
    main()
