"""Run cross-fitted policy-value evaluation for the Hillstrom experiment."""
from __future__ import annotations

import argparse
import json

from causal_ai.crossfit_policy import run_crossfit_policy_evaluation
from causal_ai.data import load_data, validate_data


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate uplift policies with stratified out-of-fold predictions."
    )
    parser.add_argument("--data", default="data/raw/hillstrom.csv")
    parser.add_argument("--output", default="reports/crossfit_policy_evaluation.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--estimators", type=int, default=160)
    parser.add_argument(
        "--budgets", default="0.10,0.25,0.50,0.6666666667,0.75,1.0",
        help="Comma-separated contact fractions in (0, 1].",
    )
    args = parser.parse_args()

    frame = load_data(args.data)
    validation = validate_data(frame)
    if not validation["valid"]:
        raise ValueError(f"Dataset validation failed: {validation['issues']}")
    budgets = tuple(float(value) for value in args.budgets.split(","))
    result = run_crossfit_policy_evaluation(
        frame,
        n_splits=args.folds,
        seed=args.seed,
        n_bootstrap=args.bootstrap,
        budgets=budgets,
        n_estimators=args.estimators,
        artifact_path=args.output,
    )
    print(json.dumps({
        "design": result["design"],
        "ranking_diagnostics": result["ranking_diagnostics"],
        "learner_policy_curves": {
            learner: [
                {
                    "contact_budget": row["contact_budget"],
                    "policy_value_ipw": row["policy_value_ipw"],
                    "policy_value_dr": row["policy_value_dr"],
                    "dr_difference_vs_email_everyone": row[
                        "dr_difference_vs_email_everyone"
                    ],
                }
                for row in rows
            ]
            for learner, rows in result["learner_policy_curves"].items()
        },
    }, indent=2))
    print(f"Full cross-fitted evaluation written to {args.output}")


if __name__ == "__main__":
    main()
