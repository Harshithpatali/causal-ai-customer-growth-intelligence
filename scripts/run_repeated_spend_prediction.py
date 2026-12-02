"""Repeated-seed hurdle spend prediction and conformal diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from causal_ai.data import load_data, validate_data
from causal_ai.forecasting import run_spend_prediction


def _summary(values):
    return {
        "mean": float(sum(values) / len(values)),
        "minimum": float(min(values)),
        "maximum": float(max(values)),
        "values_by_seed": values,
    }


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

    runs, selected_model, selected_report = [], None, None
    for seed in seeds:
        print(f"Hurdle spend prediction evaluation seed={seed}", flush=True)
        report, model = run_spend_prediction(frame, seed=seed, alpha=args.alpha, permutation_repeats=3)
        runs.append({
            "seed": seed, "baseline": report["baseline"],
            "model_metrics": report["model_metrics"],
            "purchase_occurrence_metrics": report["purchase_occurrence_metrics"],
            "positive_spend_metrics": report["positive_spend_metrics"],
            "by_randomized_arm": report["by_randomized_arm"], "split": report["split"],
        })
        if seed == 42 or selected_model is None:
            selected_model, selected_report = model, report

    metrics = ("mae", "rmse", "r2")
    summary = {
        "baseline": {metric: _summary([r["baseline"][metric] for r in runs]) for metric in metrics},
        "model_metrics": {metric: _summary([r["model_metrics"][metric] for r in runs]) for metric in metrics},
        "purchase_occurrence": {
            metric: _summary([r["purchase_occurrence_metrics"][metric] for r in runs])
            for metric in ("brier_score", "roc_auc", "average_precision")
        },
        "positive_spend": {
            metric: _summary([r["positive_spend_metrics"][metric] for r in runs])
            for metric in ("mae", "rmse", "r2")
        },
    }
    coverage = [r["model_metrics"]["conformal_interval"]["empirical_coverage"] for r in runs]
    summary["conformal_coverage"] = {
        "nominal": float(1-args.alpha), "mean": float(sum(coverage)/len(coverage)),
        "minimum": float(min(coverage)), "maximum": float(max(coverage)),
        "values_by_seed": coverage,
    }
    payload = {
        "study": "Repeated-seed Hillstrom two-part hurdle spend prediction",
        "model": "purchase occurrence classifier × positive-spend severity regressor",
        "seeds": seeds, "n_rows": int(len(frame)), "summary": summary,
        "per_seed": runs, "selected_model_seed": 42 if 42 in seeds else seeds[0],
        "selected_seed_report": selected_report,
        "interpretation": [
            "Seeds are repeated partitions of the same randomized dataset, not independent replications.",
            "The occurrence and positive-spend severity tasks are evaluated separately.",
            "The combined expected-spend prediction is evaluated against a training-mean baseline.",
            "Conformal coverage is held-out marginal coverage, not a subgroup guarantee.",
            "A better spend predictor does not establish heterogeneous treatment-effect ranking or policy superiority.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    model_path = Path(args.model_output)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, model_path)
    print(json.dumps(summary, indent=2))
    print(f"Repeated-seed report: {output}")
    print(f"Selected model: {model_path}")


if __name__ == "__main__":
    main()
