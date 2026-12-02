"""Repeated-seed cross-sectional spend prediction and conformal diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from causal_ai.data import load_data, validate_data
from causal_ai.forecasting import run_spend_prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/hillstrom.csv")
    parser.add_argument("--seeds", default="21,42,63,84,105")
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--output", default="reports/spend_prediction_repeated_seed.json")
    parser.add_argument("--model-output", default="artifacts/spend_forecaster.joblib")
    args = parser.parse_args()

    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least two distinct seeds.")

    frame = load_data(args.data)
    validation = validate_data(frame)
    if not validation["valid"]:
        raise ValueError(f"Dataset validation failed: {validation['issues']}")

    runs = []
    selected_model = None
    selected_report = None
    for seed in seeds:
        print(f"Spend prediction evaluation seed={seed}", flush=True)
        report, model = run_spend_prediction(
            frame, seed=seed, alpha=args.alpha, permutation_repeats=3
        )
        runs.append({
            "seed": seed,
            "baseline": report["baseline"],
            "model_metrics": report["model_metrics"],
            "by_randomized_arm": report["by_randomized_arm"],
            "split": report["split"],
        })
        if seed == 42 or selected_model is None:
            selected_model, selected_report = model, report

    metric_names = ("mae", "rmse", "r2")
    summary = {}
    for source in ("baseline", "model_metrics"):
        summary[source] = {}
        for metric in metric_names:
            values = [run[source][metric] for run in runs]
            summary[source][metric] = {
                "mean": float(sum(values) / len(values)),
                "minimum": float(min(values)),
                "maximum": float(max(values)),
                "values_by_seed": values,
            }
    coverage = [
        run["model_metrics"]["conformal_interval"]["empirical_coverage"]
        for run in runs
    ]
    summary["conformal_coverage"] = {
        "nominal": float(1 - args.alpha),
        "mean": float(sum(coverage) / len(coverage)),
        "minimum": float(min(coverage)),
        "maximum": float(max(coverage)),
        "values_by_seed": coverage,
    }

    payload = {
        "study": "Repeated-seed Hillstrom cross-sectional spend prediction",
        "seeds": seeds,
        "n_rows": int(len(frame)),
        "summary": summary,
        "per_seed": runs,
        "interpretation": [
            "Seeds are repeated partitions of the same randomized dataset, not independent replications.",
            "Compare each model metric with the matched baseline on the same seed.",
            "Conformal coverage is assessed on held-out observations; arm-level coverage is reported per seed.",
            "A spend predictor is not evidence of heterogeneous treatment-effect ranking or policy superiority.",
        ],
        "selected_model_seed": 42 if 42 in seeds else seeds[0],
        "selected_seed_report": selected_report,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\\n", encoding="utf-8")
    model_path = Path(args.model_output)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, model_path)
    print(json.dumps(summary, indent=2))
    print(f"Repeated-seed report: {output}")
    print(f"Selected model: {model_path}")


if __name__ == "__main__":
    main()
