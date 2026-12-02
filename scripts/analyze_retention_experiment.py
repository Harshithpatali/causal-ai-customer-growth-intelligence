"""Analyze a completed randomized retention experiment from a CSV."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causal_ai.retail_experiments import analyze_randomized_retention_experiment


def main():
    parser = argparse.ArgumentParser(
        description="Estimate intent-to-treat incremental 90-day customer contribution."
    )
    parser.add_argument("--input", required=True, help="One row per eligible randomized customer")
    parser.add_argument("--output", default="reports/retention_experiment_itt.json")
    parser.add_argument("--treatment-share", type=float, default=0.50)
    parser.add_argument("--outcome-days", type=int, default=90)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    result = analyze_randomized_retention_experiment(
        frame,
        expected_treatment_share=args.treatment_share,
        outcome_days=args.outcome_days,
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "eligible_randomized_units": result["sample"]["eligible_randomized_units"],
        "incremental_contribution_per_eligible_customer_gbp":
            result["incremental_contribution_per_eligible_customer_gbp"],
        "confidence_interval": result["incremental_contribution_confidence_interval"],
        "decision_checks": result["decision_checks"],
    }, indent=2))


if __name__ == "__main__":
    main()
