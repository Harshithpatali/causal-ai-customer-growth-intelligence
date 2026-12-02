"""Reconcile repeated-seed holdouts with full-population cross-fitted policy results."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def build_reconciliation(
    repeated_path="reports/repeated_seed_benchmark.json",
    crossfit_path="reports/crossfit_policy_evaluation.json",
    output_path="reports/benchmark_reconciliation.json",
):
    repeated = json.loads(Path(repeated_path).read_text(encoding="utf-8"))
    crossfit = json.loads(Path(crossfit_path).read_text(encoding="utf-8"))
    summary = repeated["summary"]
    metrics = summary["metric_summary"]
    learners = ("T-learner", "S-learner", "X-learner", "R-learner", "Consensus rank ensemble")
    missing = [name for name in learners if name not in metrics]
    if missing:
        raise ValueError(f"Repeated-seed report is missing learners: {missing}")

    seed_contrasts = {}
    for learner in learners:
        estimates, lower, upper = [], [], []
        for run in repeated["per_seed_results"]:
            contrast = run["bootstrap_policy_contrasts_vs_email_everyone"][
                learner + " vs Email everyone"
            ]
            estimates.append(float(contrast["estimate"]))
            lower.append(float(contrast["bootstrap_ci_lower"]))
            upper.append(float(contrast["bootstrap_ci_upper"]))
        seed_contrasts[learner] = {
            "mean_difference_ipw": float(np.mean(estimates)),
            "split_sd_difference_ipw": float(np.std(estimates, ddof=1)),
            "splits_with_ci_above_zero": int(sum(lo > 0 for lo in lower)),
            "splits_with_ci_below_zero": int(sum(hi < 0 for hi in upper)),
            "splits_with_ci_crossing_zero": int(sum(lo <= 0 <= hi for lo, hi in zip(lower, upper))),
            "interpretation": "Across-seed split sensitivity; seed intervals are not independent replications.",
        }

    crossfit_rows = {}
    all_positive = []
    for learner in learners:
        rows = crossfit["learner_policy_curves"][learner]
        crossfit_rows[learner] = []
        for row in rows:
            ipw = row["ipw_difference_vs_email_everyone"]
            dr = row["dr_difference_vs_email_everyone"]
            result = {
                "contact_budget": float(row["contact_budget"]),
                "policy_value_ipw": float(row["policy_value_ipw"]),
                "policy_value_dr": float(row["policy_value_dr"]),
                "ipw_difference_vs_email_everyone": ipw,
                "dr_difference_vs_email_everyone": dr,
                "beats_email_everyone_on_ipw_95ci": bool(ipw["ci_lower"] > 0),
                "beats_email_everyone_on_dr_95ci": bool(dr["ci_lower"] > 0),
            }
            all_positive.append(
                result["beats_email_everyone_on_ipw_95ci"]
                or result["beats_email_everyone_on_dr_95ci"]
            )
            crossfit_rows[learner].append(result)

    ranking = crossfit["ranking_diagnostics"]
    result = {
        "purpose": "Compare repeated 75/25 holdout split sensitivity with pooled five-fold out-of-fold policy evaluation.",
        "repeated_seed": {
            "seeds": summary["seeds"],
            "metrics": {
                learner: {
                    metric: metrics[learner][metric]
                    for metric in ("policy_value_ipw", "policy_value_dr", "auuc_ht", "qini_ht")
                }
                for learner in learners
            },
            "paired_ipw_contrasts_vs_email_everyone": seed_contrasts,
            "winner_counts": summary["winner_counts"],
            "ranking_stability": {
                learner: summary["ranking_stability"][learner]
                for learner in learners
            },
        },
        "cross_fitted": {
            "n": crossfit["design"]["n"],
            "folds": crossfit["design"]["n_splits"],
            "budgets": crossfit["design"]["budgets"],
            "policy_curves": crossfit_rows,
            "ranking_diagnostics": ranking,
        },
        "decision": {
            "any_policy_with_positive_95ci_vs_email_everyone": bool(any(all_positive)),
            "conclusion": (
                "At least one tested learner/budget has a positive 95% interval versus email-everyone; treat this as exploratory because the budget/model grid was inspected."
                if any(all_positive) else
                "No tested learner at any tested budget has a positive 95% interval versus email-everyone in the cross-fitted IPW or DR evaluation. Retain email-everyone as the evidence-supported benchmark; do not claim targeting superiority."
            ),
        },
        "why_auuc_qini_and_policy_value_can_disagree": [
            "AUUC integrates the ranking curve across all contact fractions; a high full-curve area does not imply that the selected 66.7% cutoff has higher value than emailing everyone.",
            "Qini/AUUC are computed from noisy inverse-propensity pseudo-outcomes and are ranking diagnostics, not direct estimates of incremental value at a particular operating budget.",
            "The full-budget policy is exactly email-everyone, so its policy-value difference is identically zero by construction.",
            "A learner can order the top of the ranking somewhat better than random while still mis-ranking enough customers, or ranking the wrong segment of the curve, to lose value at the chosen budget.",
            "The repeated-seed and cross-fitted evaluations differ in split design, sample coverage, and bootstrap conditioning; compare directions and uncertainty, not point estimates as if they were the same experiment.",
        ],
        "limitations": [
            "All results reuse the same 64,000-row historical randomized experiment.",
            "Repeated seeds are partitions of one dataset, not independent experimental replications.",
            "Cross-fitted bootstrap intervals condition on out-of-fold predictions and omit model-refit and model-selection uncertainty.",
            "The budget/model grid is exploratory and creates selection optimism if used to select a winner.",
            "Outcome is spend, not contribution margin or profit.",
        ],
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    report = build_reconciliation()
    print(json.dumps(report["decision"], indent=2))
