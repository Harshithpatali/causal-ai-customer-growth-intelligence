"""Run Phase 2 model tuning on training and validation partitions only."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from causal_ai.data import load_data
from causal_ai.profit_pipeline import run_validation_only_model_improvement


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit and select uplift models on train/validation only; reserve the test partition."
    )
    parser.add_argument("--data", default="data/raw/hillstrom.csv")
    parser.add_argument("--campaign-budget", type=float, default=320.0)
    parser.add_argument("--contribution-margin", type=float, default=0.40)
    parser.add_argument("--contact-cost", type=float, default=0.01)
    parser.add_argument("--eligible-population", type=int, default=64000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--estimators", type=int, default=100)
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--report", default="reports/phase2_model_improvement.json")
    parser.add_argument("--model", default="artifacts/phase2_validation_candidate.joblib")
    args = parser.parse_args()

    report_path = Path(args.report)
    model_path = Path(args.model)
    if report_path.exists():
        raise FileExistsError(
            f"{report_path} already exists; refusing to overwrite the Phase 2 validation report."
        )
    if model_path.exists():
        raise FileExistsError(
            f"{model_path} already exists; refusing to overwrite a validation-only candidate."
        )

    # Do not run validate_data() here: it inspects outcome columns across the
    # entire dataset. The validation-only runner checks spend only in train/val.
    data = load_data(args.data, download=False)
    result = run_validation_only_model_improvement(
        data,
        campaign_budget=args.campaign_budget,
        contribution_margin=args.contribution_margin,
        contact_cost=args.contact_cost,
        eligible_population=args.eligible_population,
        seed=args.seed,
        n_estimators=args.estimators,
        n_bootstrap=args.bootstrap,
        report_path=report_path,
        model_path=model_path,
    )
    print("Phase 2 selection status:", result["model_development"]["selection_status"])
    print("Selected validation candidate:", result["model_development"]["selected_candidate"])
    print("Sealed test partition:", result["sealed_test_partition"])
    print("Validation report:", report_path)
    if model_path.exists():
        print("Validation-only candidate artifact:", model_path)


if __name__ == "__main__":
    main()
