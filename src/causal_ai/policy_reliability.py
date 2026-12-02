"""Policy reliability checks for the Hillstrom email experiment.

The global policy is ranked once across the full holdout. Subgroup results then
show how that same policy behaves inside each customer group; customers are not
re-ranked within each subgroup.

Bootstrap score bands describe training-sample sensitivity of model predictions.
They are not formal confidence intervals for an individual's CATE.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from .benchmarking import _regressor, _top_fraction_policy
from .data import FEATURES


def _fit_t_learner(
    train: pd.DataFrame, score_frame: pd.DataFrame, seed: int,
    n_estimators: int = 160,
):
    """Fit separate spend models and return predicted treatment effects."""
    x = train[FEATURES]
    treatment = (train["segment"] != "No E-Mail").to_numpy()
    spend = train["spend"].astype(float).to_numpy()

    control_model = _regressor(seed, n_estimators=n_estimators)
    email_model = _regressor(seed + 1, n_estimators=n_estimators)
    control_model.fit(x.loc[~treatment], spend[~treatment])
    email_model.fit(x.loc[treatment], spend[treatment])

    x_score = score_frame[FEATURES]
    return email_model.predict(x_score) - control_model.predict(x_score)


def _bootstrap_policy_difference(y, treatment, policy, propensity, rng, draws=500):
    """Percentile interval for a policy-versus-email-everyone IPW contrast."""
    y = np.asarray(y, dtype=float)
    treatment = np.asarray(treatment, dtype=int)
    policy = np.asarray(policy, dtype=int)
    everyone = np.ones(len(y), dtype=int)

    def contribution(a, outcome, assigned):
        probability = np.where(assigned == 1, propensity, 1 - propensity)
        return (a == assigned) * outcome / probability

    difference = contribution(treatment, y, policy) - contribution(
        treatment, y, everyone
    )
    estimates = np.empty(draws)
    for i in range(draws):
        idx = rng.integers(0, len(y), len(y))
        estimates[i] = difference[idx].mean()
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return {
        "difference_per_customer": float(difference.mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "bootstrap_replicates": int(draws),
        "method": "paired percentile bootstrap of holdout IPW contribution differences",
    }


def run_policy_reliability(
    df: pd.DataFrame,
    test_size: float = 0.25,
    seed: int = 42,
    n_bootstrap: int = 100,
    contact_fraction: float = 2 / 3,
    subgroup_min_n: int = 50,
    artifact_path: str | Path | None = None,
):
    """Evaluate a globally ranked policy by subgroup and bootstrap score stability."""
    required = set(FEATURES) | {"segment", "spend"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if not set(df["segment"].dropna().unique()).issubset(
        {"No E-Mail", "Mens E-Mail", "Womens E-Mail"}
    ):
        raise ValueError("segment contains an unknown randomized arm")
    if not 0 < test_size < 1 or not 0 < contact_fraction <= 1:
        raise ValueError("test_size and contact_fraction must be between 0 and 1")
    if n_bootstrap < 20:
        raise ValueError("Use at least 20 bootstrap replicates")

    data = df.reset_index(drop=True).copy()
    train_idx, test_idx = train_test_split(
        np.arange(len(data)),
        test_size=test_size,
        random_state=seed,
        stratify=data["segment"],
    )
    train, holdout = data.iloc[train_idx].copy(), data.iloc[test_idx].copy()

    point_scores = _fit_t_learner(train, holdout, seed)
    global_policy = _top_fraction_policy(point_scores, contact_fraction)
    treatment = (holdout["segment"] != "No E-Mail").astype(int).to_numpy()
    outcome = holdout["spend"].astype(float).to_numpy()
    propensity = 2 / 3
    rng = np.random.default_rng(seed + 7000)

    subgroup_columns = {
        "recency_band": pd.cut(
            holdout["recency"], [-np.inf, 4, 8, np.inf],
            labels=["1-4 months", "5-8 months", "9-12 months"],
        ).astype(str),
        "history_segment": holdout["history_segment"].astype(str),
        "channel": holdout["channel"].astype(str),
        "newbie": holdout["newbie"].map({0: "Returning", 1: "New"}).astype(str),
        "prior_mens_purchase": holdout["mens"].map({0: "No", 1: "Yes"}).astype(str),
        "prior_womens_purchase": holdout["womens"].map({0: "No", 1: "Yes"}).astype(str),
    }

    subgroup_results = {}
    for dimension, labels in subgroup_columns.items():
        subgroup_results[dimension] = {}
        for label in sorted(pd.Series(labels).dropna().unique()):
            mask = np.asarray(labels == label)
            n = int(mask.sum())
            if n < subgroup_min_n:
                continue
            group_policy = global_policy[mask]
            group_treatment = treatment[mask]
            group_outcome = outcome[mask]
            selected_probability = np.where(
                group_policy == 1, propensity, 1 - propensity
            )
            policy_rows = (
                (group_treatment == group_policy) * group_outcome
                / selected_probability
            )
            comparison = _bootstrap_policy_difference(
                group_outcome, group_treatment, group_policy,
                propensity, rng, draws=min(500, max(200, n_bootstrap * 2)),
            )
            subgroup_results[dimension][label] = {
                "n": n,
                "contact_share": float(group_policy.mean()),
                "global_policy_value_ipw": float(policy_rows.mean()),
                "email_everyone_value_ipw": float(
                    (group_treatment * group_outcome / propensity).mean()
                ),
                "global_policy_minus_email_everyone": comparison,
                "interpretation": (
                    "The policy was ranked on the full holdout before this subgroup "
                    "was inspected; this is a subgroup breakdown, not subgroup-specific re-ranking."
                ),
            }

    # Refit on bootstrap training samples, keeping the holdout fixed so every
    # customer's score can be compared across fits.
    bootstrap_scores = np.empty((n_bootstrap, len(holdout)), dtype=float)
    for draw in range(n_bootstrap):
        sampled_rows = rng.integers(0, len(train), len(train))
        bootstrap_train = train.iloc[sampled_rows]
        bootstrap_scores[draw] = _fit_t_learner(
            bootstrap_train, holdout, seed + 1, n_estimators=30
        )

    lower, median, upper = np.quantile(
        bootstrap_scores, [0.025, 0.5, 0.975], axis=0
    )
    top_n = max(1, int(np.ceil(len(holdout) * contact_fraction)))
    top_membership = np.zeros_like(bootstrap_scores, dtype=bool)
    for draw, scores in enumerate(bootstrap_scores):
        top_membership[draw, np.argsort(-scores, kind="stable")[:top_n]] = True

    point_top = np.argsort(-point_scores, kind="stable")[:top_n]
    top_overlap = []
    for draw in range(n_bootstrap):
        boot_top = set(np.flatnonzero(top_membership[draw]))
        intersection = len(set(point_top) & boot_top)
        union = len(set(point_top) | boot_top)
        top_overlap.append(intersection / union if union else 1.0)

    correlations = []
    for draw in range(n_bootstrap):
        corr = spearmanr(point_scores, bootstrap_scores[draw]).statistic
        if np.isfinite(corr):
            correlations.append(float(corr))

    customer_rows = pd.DataFrame({
        "holdout_row": test_idx,
        "estimated_uplift": point_scores,
        "bootstrap_median": median,
        "bootstrap_lower_95": lower,
        "bootstrap_upper_95": upper,
        "bootstrap_positive_share": (bootstrap_scores > 0).mean(axis=0),
        "top_budget_selection_frequency": top_membership.mean(axis=0),
        "selected_by_point_policy": global_policy.astype(bool),
    })
    stability = {
        "n_bootstrap": int(n_bootstrap),
        "bootstrap_refit_estimators_per_arm": 30,
        "point_model_estimators_per_arm": 160,
        "contact_fraction": float(contact_fraction),
        "mean_spearman_with_point_ranking": float(np.mean(correlations)),
        "spearman_p10": float(np.quantile(correlations, 0.10)),
        "spearman_p90": float(np.quantile(correlations, 0.90)),
        "mean_top_budget_jaccard": float(np.mean(top_overlap)),
        "top_budget_jaccard_p10": float(np.quantile(top_overlap, 0.10)),
        "share_with_bootstrap_interval_crossing_zero": float(
            np.mean((lower <= 0) & (upper >= 0))
        ),
        "median_customer_score_band_width": float(np.median(upper - lower)),
        "interpretation": (
            "These are training-resample stability summaries for model scores. "
            "They are not calibrated confidence intervals for individual causal effects."
        ),
    }

    email_everyone_value = float(np.mean(treatment * outcome / propensity))

    # Evaluate one common ranking at pre-specified contact budgets. The
    # policy is ranked globally once; each budget is a different top-k cutoff.
    contact_budgets = (0.10, 0.25, 0.50, 2.0 / 3.0, 0.75)
    budget_evaluations = []
    for budget in contact_budgets:
        budget_policy = _top_fraction_policy(point_scores, budget)
        budget_probability = np.where(
            budget_policy == 1, propensity, 1 - propensity
        )
        budget_value = float(np.mean(
            (treatment == budget_policy) * outcome / budget_probability
        ))
        contrast = _bootstrap_policy_difference(
            outcome, treatment, budget_policy, propensity, rng,
            draws=min(1000, max(500, n_bootstrap * 5)),
        )
        budget_top_n = max(1, int(np.ceil(len(holdout) * budget)))
        point_top = set(np.flatnonzero(budget_policy))
        jaccards = []
        selection_frequency = np.zeros(len(holdout), dtype=float)
        for draw_scores in bootstrap_scores:
            boot_indices = np.argsort(-draw_scores, kind="stable")[:budget_top_n]
            boot_top = set(boot_indices)
            selection_frequency[boot_indices] += 1
            union = len(point_top | boot_top)
            jaccards.append(len(point_top & boot_top) / union if union else 1.0)
        selection_frequency /= n_bootstrap
        point_selected_indices = np.flatnonzero(budget_policy)
        budget_evaluations.append({
            "contact_budget": float(budget),
            "realized_contact_share": float(budget_policy.mean()),
            "policy_value_ipw": budget_value,
            "email_everyone_value_ipw": email_everyone_value,
            "difference_vs_email_everyone": contrast,
            "ranking_stability": {
                "mean_top_budget_jaccard": float(np.mean(jaccards)),
                "jaccard_p10": float(np.quantile(jaccards, 0.10)),
                "jaccard_p90": float(np.quantile(jaccards, 0.90)),
                "mean_selection_frequency_selected": float(
                    selection_frequency[point_selected_indices].mean()
                ) if len(point_selected_indices) else 0.0,
            },
        })

    overall_comparison = _bootstrap_policy_difference(
        outcome, treatment, global_policy, propensity, rng,
        draws=min(1000, max(500, n_bootstrap * 5)),
    )
    overall_policy_value = float(np.mean(
        (treatment == global_policy) * outcome
        / np.where(global_policy == 1, propensity, 1 - propensity)
    ))
    email_everyone_value = float(np.mean(treatment * outcome / propensity))
    if overall_comparison["ci_lower"] > 0:
        overall_decision = (
            "Promising in this historical holdout; validate prospectively before deployment."
        )
        overall_status = "promising_not_validated"
    elif overall_comparison["ci_upper"] < 0:
        overall_decision = (
            "The candidate policy underperforms emailing everyone on this holdout; do not select it."
        )
        overall_status = "underperforms"
    else:
        overall_decision = (
            "Evidence is inconclusive versus emailing everyone; retain the simpler baseline."
        )
        overall_status = "inconclusive"

    result = {
        "overall_policy_comparison": {
            "contact_share": float(global_policy.mean()),
            "global_policy_value_ipw": overall_policy_value,
            "email_everyone_value_ipw": email_everyone_value,
            "difference": overall_comparison,
            "decision_status": overall_status,
            "business_interpretation": overall_decision,
            "unit": "estimated spend per eligible customer",
        },
        "design": {
            "dataset": "Hillstrom / MineThatData randomized email experiment",
            "n_total": int(len(data)),
            "n_train": int(len(train)),
            "n_holdout": int(len(holdout)),
            "seed": int(seed),
            "contact_fraction": float(contact_fraction),
            "policy": "T-learner ranking selected once over the complete holdout",
            "subgroup_min_n": int(subgroup_min_n),
        },
        "budget_evaluation": {
            "budgets": [row["contact_budget"] for row in budget_evaluations],
            "ranking_method": "One globally ranked T-learner score; top-k cutoff changes by budget",
            "results": budget_evaluations,
            "comparison": "IPW policy value and paired bootstrap contrast versus email-everyone",
            "interpretation": "Historical holdout spend estimates only; budget selection is exploratory and must be confirmed prospectively.",
        },
        "global_policy_by_subgroup": subgroup_results,
        "ranking_stability": stability,
        "customer_score_stability": customer_rows.to_dict(orient="records"),
        "limitations": [
            "The global policy is ranked on the full holdout; subgroup rows are diagnostic breakdowns, not independently optimized subgroup policies.",
            "Bootstrap refits measure training-sample sensitivity conditional on this dataset and model specification.",
            "Bootstrap score bands are not formal individual treatment-effect confidence intervals.",
            "The same historical randomized experiment is used for development and evaluation; no external validation is claimed.",
            "Contact cost and contribution margin are not present in the dataset, so policy value is spend per customer rather than profit.",
        ],
    }

    if artifact_path is not None:
        path = Path(artifact_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result
