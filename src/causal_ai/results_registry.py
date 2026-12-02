"""Build a single validated portfolio-facing results snapshot."""
from __future__ import annotations
import json
from pathlib import Path

SOURCE_FILES = {
    "average_treatment_effect": "reports/advanced_statistics.json",
    "uplift_repeated_seed": "reports/repeated_seed_benchmark.json",
    "uplift_crossfit": "reports/benchmark_reconciliation.json",
    "spend_prediction": "reports/spend_prediction.json",
}


def _read_json(root, relative_path):
    path = Path(root) / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Required source report not found: {relative_path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_authoritative_results(root=".", output_path="reports/authoritative_results.json"):
    """Consolidate ATE, uplift and spend results; fail on contradictory evidence."""
    root = Path(root)
    ate = _read_json(root, SOURCE_FILES["average_treatment_effect"])
    repeated = _read_json(root, SOURCE_FILES["uplift_repeated_seed"])
    reconciliation = _read_json(root, SOURCE_FILES["uplift_crossfit"])
    spend = _read_json(root, SOURCE_FILES["spend_prediction"])
    required = {"visit", "conversion", "spend", "spend_aipw", "randomization_balance", "design"}
    if not required.issubset(ate):
        raise ValueError(f"Advanced-statistics report missing: {sorted(required - set(ate))}")
    if not {"summary", "per_seed_results"}.issubset(repeated):
        raise ValueError("Repeated-seed report has an unexpected schema")
    if not {"decision", "cross_fitted", "repeated_seed"}.issubset(reconciliation):
        raise ValueError("Benchmark reconciliation has an unexpected schema")
    if not {"baseline", "model_metrics", "split", "model"}.issubset(spend):
        raise ValueError("Spend-prediction report has an unexpected schema")
    spend_ate, aipw_ate = float(ate["spend"]["ate"]), float(ate["spend_aipw"]["ate"])
    if abs(spend_ate - aipw_ate) > 0.05:
        raise ValueError("Difference-in-means and AIPW spend estimates diverge beyond tolerance")
    crossfit = reconciliation["cross_fitted"]
    policy_curves = crossfit["policy_curves"]
    positive = [
        float(row[f"{estimator}_difference_vs_email_everyone"]["ci_lower"]) > 0
        for rows in policy_curves.values() for row in rows for estimator in ("ipw", "dr")
    ]
    observed_flag = any(positive)
    declared_flag = bool(reconciliation["decision"]["any_policy_with_positive_95ci_vs_email_everyone"])
    if observed_flag != declared_flag:
        raise ValueError("Reconciliation decision flag disagrees with its underlying confidence intervals")
    baseline, model = spend["baseline"], spend["model_metrics"]
    result = {
        "schema_version": "1.0",
        "dataset": "Hillstrom / MineThatData randomized email experiment",
        "sample_size": int(ate["design"]["n"]),
        "randomization": {
            "pooled_email_propensity": float(ate["design"]["pooled_email_propensity"]),
            "max_absolute_standardized_mean_difference": float(ate["randomization_balance"]["max_abs_smd"]),
            "balance_threshold_0_1_passed": bool(float(ate["randomization_balance"]["max_abs_smd"]) < 0.1),
        },
        "average_treatment_effect": {
            outcome: {key: ate[outcome][key] for key in keys}
            for outcome, keys in {
                "visit": ("treated_rate", "control_rate", "ate", "ci_lower", "ci_upper", "p_value"),
                "conversion": ("treated_rate", "control_rate", "ate", "ci_lower", "ci_upper", "p_value"),
                "spend": ("treated_mean", "control_mean", "ate", "ci_lower", "ci_upper", "p_value"),
            }.items()
        } | {
            "aipw_spend_ate": aipw_ate,
            "aipw_spend": {
                "ate": aipw_ate,
                "standard_error": float(ate["spend_aipw"]["standard_error"]),
                "ci_lower": float(ate["spend_aipw"]["ci_lower"]),
                "ci_upper": float(ate["spend_aipw"]["ci_upper"]),
                "p_value": float(ate["spend_aipw"]["p_value"]),
                "n": int(ate["spend_aipw"]["n"]),
                "estimator": str(ate["spend_aipw"]["estimator"]),
            },
            "interpretation": "Pooled email assignment increased average spend in this historical randomized experiment; this is not profit.",
        },
        "uplift_policy_evaluation": {
            "repeated_seed_count": len(repeated["summary"]["seeds"]),
            "crossfit_folds": int(crossfit["folds"]),
            "contact_budgets_evaluated": crossfit["budgets"],
            "any_policy_with_positive_95ci_vs_email_everyone": observed_flag,
            "decision": "No tested targeting policy demonstrated superiority to email-everyone." if not observed_flag else "An exploratory policy contrast has a positive lower confidence bound; confirm prospectively.",
            "important_caveat": "Repeated splits reuse one experiment. Cross-fit bootstrap intervals condition on out-of-fold predictions and omit full model-selection uncertainty.",
        },
        "spend_prediction": {
            "baseline_mae": float(baseline["mae"]), "model_mae": float(model["mae"]),
            "mae_improvement_fraction": float((baseline["mae"] - model["mae"]) / baseline["mae"]),
            "baseline_rmse": float(baseline["rmse"]), "model_rmse": float(model["rmse"]),
            "rmse_improvement_fraction": float((baseline["rmse"] - model["rmse"]) / baseline["rmse"]),
            "model_r2": float(model["r2"]),
            "conformal_nominal_coverage": float(model["conformal_interval"]["nominal_coverage"]),
            "conformal_empirical_coverage": float(model["conformal_interval"]["empirical_coverage"]),
        },
        "profitability": {
            "observed_contact_cost_available": False, "observed_contribution_margin_available": False,
            "profit_claim_permitted": False,
            "interpretation": "Profit outputs are scenario calculations using explicit user-supplied assumptions.",
        },
        "source_reports": SOURCE_FILES,
        "validation": {
            "ate_estimators_within_0_05": True,
            "policy_flag_matches_reported_intervals": True,
            "max_abs_smd_below_0_1": bool(float(ate["randomization_balance"]["max_abs_smd"]) < 0.1),
        },
    }
    output = Path(output_path)
    if not output.is_absolute():
        output = root / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result
