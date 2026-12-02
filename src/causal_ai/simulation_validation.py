"""Monte Carlo validation of uplift learners against known synthetic treatment effects.

This is a methodology check, not evidence about the historical Hillstrom customers.
Each replication creates a new randomized, zero-inflated, heavy-tailed experiment,
then uses the repository's production T/S/X/R learner fitting functions.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import train_test_split

from .benchmarking import SEGMENTS
from .data import FEATURES
from .modeling import qini_curve
from .profit_pipeline import (
    PROPENSITY,
    _fit_candidate_learners,
    _policy_from_score,
    _predict_policy_inputs,
)


def generate_known_effect_experiment(n: int = 4000, seed: int = 2026):
    """Generate a three-arm randomized experiment with a known heterogeneous CATE.

    Spend has a large zero mass and a log-normal positive tail. Treatment effects
    vary with pre-treatment history, recency and new-customer status.
    """
    if not isinstance(n, int) or n < 300:
        raise ValueError("n must be an integer of at least 300")

    rng = np.random.default_rng(seed)
    history = rng.gamma(shape=2.2, scale=120.0, size=n)
    recency = rng.integers(1, 13, size=n)
    newbie = rng.binomial(1, 0.25, size=n)
    segment = rng.choice(SEGMENTS, size=n, p=[1 / 3, 1 / 3, 1 / 3])
    treatment = (segment != "No E-Mail").astype(int)

    # Baseline purchase propensity and known heterogeneous treatment response.
    baseline_logit = (
        -2.1
        + 0.45 * np.log1p(history / 100.0)
        + 0.12 * (6.5 - recency)
        - 0.25 * newbie
    )
    treatment_log_odds = (
        -0.45
        + 0.95 * (history > 300.0).astype(float)
        + 0.35 * (recency <= 3).astype(float)
        - 0.75 * newbie
    )
    p0 = expit(baseline_logit)
    p1 = expit(baseline_logit + treatment_log_odds)

    # Conditional arithmetic mean is known; the realized positive amount is
    # log-normal with sigma 0.85, creating realistic right-tail variability.
    positive_mean = 4.0 + 0.015 * history
    log_sigma = 0.85
    positive_spend = rng.lognormal(
        mean=np.log(positive_mean) - 0.5 * log_sigma**2,
        sigma=log_sigma,
        size=n,
    )
    purchase_probability = np.where(treatment == 1, p1, p0)
    purchased = rng.random(n) < purchase_probability
    spend = np.where(purchased, positive_spend, 0.0)

    history_segment = pd.cut(
        history,
        bins=[-np.inf, 100.0, 250.0, np.inf],
        labels=["low", "medium", "high"],
    ).astype(str)

    frame = pd.DataFrame({
        "recency": recency,
        "history_segment": history_segment,
        "history": history,
        "mens": rng.binomial(1, 0.22, size=n),
        "womens": rng.binomial(1, 0.22, size=n),
        "zip_code": rng.choice(["Urban", "Suburban", "Rural"], size=n),
        "newbie": newbie,
        "channel": rng.choice(["Web", "Phone", "Multichannel"], size=n),
        "segment": segment,
        "spend": spend.astype(float),
        "conversion": purchased.astype(int),
        "visit": purchased.astype(int),
    })
    truth = {
        "purchase_probability_control": p0,
        "purchase_probability_treatment": p1,
        "positive_spend_mean": positive_mean,
        "expected_spend_control": p0 * positive_mean,
        "expected_spend_treatment": p1 * positive_mean,
        "true_cate": (p1 - p0) * positive_mean,
    }
    return frame, truth


def _split_three_ways(frame: pd.DataFrame, seed: int):
    """Create disjoint 60/20/20 train, validation and test row positions."""
    positions = np.arange(len(frame))
    train_validation, test = train_test_split(
        positions,
        test_size=0.20,
        random_state=seed,
        stratify=frame["segment"],
    )
    train, validation = train_test_split(
        train_validation,
        test_size=0.25,
        random_state=seed + 1,
        stratify=frame.iloc[train_validation]["segment"],
    )
    if (
        set(train) & set(validation)
        or set(train) & set(test)
        or set(validation) & set(test)
        or len(train) + len(validation) + len(test) != len(frame)
    ):
        raise RuntimeError("Synthetic train/validation/test partitions are not disjoint and exhaustive")
    return train, validation, test


def _policy_net_estimate(frame, score, contact_fraction, margin, contact_cost):
    """IPW net-contribution estimate versus email-nobody on a randomized sample."""
    threshold = contact_cost / margin if margin > 0 else math.inf
    policy = _policy_from_score(score, contact_fraction, threshold)
    y = frame["spend"].to_numpy(dtype=float)
    treatment = (frame["segment"] != "No E-Mail").to_numpy(dtype=int)
    probability = np.where(policy == 1, PROPENSITY, 1.0 - PROPENSITY)
    policy_value_contribution = (treatment == policy).astype(float) * y / probability
    no_email_contribution = (treatment == 0).astype(float) * y / (1.0 - PROPENSITY)
    row_values = (
        (policy_value_contribution - no_email_contribution) * margin
        - policy * contact_cost
    )
    estimate = float(np.mean(row_values))
    standard_error = float(np.std(row_values, ddof=1) / np.sqrt(len(row_values)))
    return {
        "policy": policy,
        "estimate": estimate,
        "standard_error": standard_error,
        "ci_lower": estimate - 1.96 * standard_error,
        "ci_upper": estimate + 1.96 * standard_error,
    }


def _cate_calibration(score, true_cate):
    score = np.asarray(score, dtype=float)
    truth = np.asarray(true_cate, dtype=float)
    rho = spearmanr(score, truth).statistic if np.std(score) > 1e-12 else np.nan
    if np.std(score) > 1e-12:
        calibration_slope, calibration_intercept = np.polyfit(score, truth, deg=1)
    else:
        calibration_slope, calibration_intercept = np.nan, np.nan

    ranks = rankdata(score, method="average")
    decile = np.minimum(((ranks - 1) * 10 / len(score)).astype(int), 9)
    errors = []
    for bucket in range(10):
        mask = decile == bucket
        if mask.any():
            errors.append((float(np.mean(score[mask])) - float(np.mean(truth[mask]))) ** 2)
    calibration_rmse = float(np.sqrt(np.mean(errors))) if errors else None
    return {
        "cate_rmse": float(np.sqrt(np.mean((score - truth) ** 2))),
        "spearman_rank_correlation": float(rho) if np.isfinite(rho) else None,
        "calibration_slope": float(calibration_slope) if np.isfinite(calibration_slope) else None,
        "calibration_intercept": float(calibration_intercept) if np.isfinite(calibration_intercept) else None,
        "decile_mean_calibration_rmse": calibration_rmse,
    }


def _summary(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"mean": None, "standard_deviation": None, "p05": None, "p95": None}
    return {
        "mean": float(np.mean(values)),
        "standard_deviation": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "p05": float(np.quantile(values, 0.05)),
        "p95": float(np.quantile(values, 0.95)),
    }


def run_synthetic_uplift_validation(
    n: int = 4000,
    replications: int = 5,
    n_estimators: int = 60,
    seed: int = 2026,
    contact_fraction: float = 0.20,
    contribution_margin: float = 0.40,
    contact_cost: float = 0.10,
):
    """Validate T/S/X/R recovery, ranking and policy selection over fresh DGP runs.

    Candidate selection occurs on validation data only. Every selected policy is
    assessed on a separate test partition. Variation across independent Monte
    Carlo replications captures sampling, fitting and validation-selection
    variability; each per-replication test interval remains conditional on its
    fitted and selected policy.
    """
    if replications < 2:
        raise ValueError("At least two independent Monte Carlo replications are required")
    if n_estimators < 20:
        raise ValueError("Use at least 20 estimators")
    if not 0 < contact_fraction <= 1:
        raise ValueError("contact_fraction must be in (0, 1]")
    if not 0 < contribution_margin <= 1 or contact_cost < 0:
        raise ValueError("contribution_margin must be in (0, 1] and contact_cost non-negative")

    learner_names = ("T-learner", "S-learner", "X-learner", "R-learner")
    replication_rows = []
    selected_counts = {name: 0 for name in learner_names}

    for replication in range(replications):
        run_seed = seed + replication * 1009
        frame, truth = generate_known_effect_experiment(n=n, seed=run_seed)
        train_idx, validation_idx, test_idx = _split_three_ways(frame, run_seed + 17)
        train = frame.iloc[train_idx].copy()
        validation = frame.iloc[validation_idx].copy()
        test = frame.iloc[test_idx].copy()

        fitted = _fit_candidate_learners(
            train, seed=run_seed + 31, n_estimators=n_estimators
        )
        validation_predictions = _predict_policy_inputs(fitted, validation)
        test_predictions = _predict_policy_inputs(fitted, test)

        validation_candidates = {}
        for learner in learner_names:
            score = validation_predictions[learner][0]
            result = _policy_net_estimate(
                validation, score, contact_fraction, contribution_margin, contact_cost
            )
            validation_candidates[learner] = {
                "validation_net_contribution_estimate": result["estimate"],
                "validation_contact_share": float(result["policy"].mean()),
            }

        selected_learner = max(
            learner_names,
            key=lambda name: validation_candidates[name]["validation_net_contribution_estimate"],
        )
        selected_counts[selected_learner] += 1

        test_positions = np.asarray(test_idx, dtype=int)
        test_truth = truth["true_cate"][test_positions]
        selected_score, _, _ = test_predictions[selected_learner]
        test_evaluation = _policy_net_estimate(
            test, selected_score, contact_fraction, contribution_margin, contact_cost
        )
        selected_policy = test_evaluation["policy"]
        selected_true_net = float(np.mean(
            selected_policy * (test_truth * contribution_margin - contact_cost)
        ))

        oracle_policy = _policy_from_score(
            test_truth,
            contact_fraction,
            contact_cost / contribution_margin,
        )
        oracle_true_net = float(np.mean(
            oracle_policy * (test_truth * contribution_margin - contact_cost)
        ))
        all_email_true_net = float(np.mean(
            test_truth * contribution_margin - contact_cost
        ))

        random_order = np.random.default_rng(run_seed + 71).permutation(len(test))
        random_policy = np.zeros(len(test), dtype=int)
        random_count = int(np.floor(len(test) * contact_fraction))
        random_policy[random_order[:random_count]] = 1
        random_true_net = float(np.mean(
            random_policy * (test_truth * contribution_margin - contact_cost)
        ))

        cate_metrics = _cate_calibration(selected_score, test_truth)
        curve = qini_curve(
            test["spend"].to_numpy(dtype=float),
            (test["segment"] != "No E-Mail").to_numpy(dtype=int),
            selected_score,
            propensity=PROPENSITY,
        )
        true_ate = float(np.mean(test_truth))
        y_test = test["spend"].to_numpy(dtype=float)
        treatment_test = (test["segment"] != "No E-Mail").to_numpy(dtype=int)
        ate_pseudo_outcome = (
            treatment_test * y_test / PROPENSITY
            - (1 - treatment_test) * y_test / (1 - PROPENSITY)
        )
        ate_estimate = float(np.mean(ate_pseudo_outcome))
        ate_se = float(np.std(ate_pseudo_outcome, ddof=1) / np.sqrt(len(ate_pseudo_outcome)))

        oracle_overlap = (
            float(np.sum(selected_policy & oracle_policy) / np.sum(selected_policy | oracle_policy))
            if np.sum(selected_policy | oracle_policy) else 1.0
        )
        replication_rows.append({
            "replication": replication + 1,
            "seed": int(run_seed),
            "selected_learner": selected_learner,
            "validation_candidates": validation_candidates,
            "selected_validation_estimate": float(
                validation_candidates[selected_learner]["validation_net_contribution_estimate"]
            ),
            "test_ipw_net_contribution": test_evaluation["estimate"],
            "test_ipw_standard_error": test_evaluation["standard_error"],
            "test_ipw_ci_lower": test_evaluation["ci_lower"],
            "test_ipw_ci_upper": test_evaluation["ci_upper"],
            "test_true_net_contribution": selected_true_net,
            "oracle_true_net_contribution": oracle_true_net,
            "random_true_net_contribution": random_true_net,
            "email_everyone_true_net_contribution": all_email_true_net,
            "oracle_regret": float(oracle_true_net - selected_true_net),
            "selected_contact_share": float(selected_policy.mean()),
            "oracle_contact_share": float(oracle_policy.mean()),
            "selected_vs_oracle_top_set_jaccard": oracle_overlap,
            "test_true_ate": true_ate,
            "test_ipw_ate": ate_estimate,
            "test_ipw_ate_ci_lower": ate_estimate - 1.96 * ate_se,
            "test_ipw_ate_ci_upper": ate_estimate + 1.96 * ate_se,
            "ate_ci_covers_true_ate": bool(
                ate_estimate - 1.96 * ate_se <= true_ate <= ate_estimate + 1.96 * ate_se
            ),
            "uplift_qini": float(curve["qini"]),
            "uplift_auuc": float(curve["auuc"]),
            **cate_metrics,
        })

    numeric_fields = (
        "test_ipw_net_contribution",
        "test_true_net_contribution",
        "oracle_true_net_contribution",
        "random_true_net_contribution",
        "email_everyone_true_net_contribution",
        "oracle_regret",
        "selected_contact_share",
        "selected_vs_oracle_top_set_jaccard",
        "test_true_ate",
        "test_ipw_ate",
        "uplift_qini",
        "uplift_auuc",
        "cate_rmse",
        "spearman_rank_correlation",
        "calibration_slope",
        "calibration_intercept",
        "decile_mean_calibration_rmse",
    )
    summary = {field: _summary([row[field] for row in replication_rows]) for field in numeric_fields}
    summary["test_ipw_net_contribution_bias"] = _summary([
        row["test_ipw_net_contribution"] - row["test_true_net_contribution"]
        for row in replication_rows
    ])
    summary["selection_optimism_validation_minus_test"] = _summary([
        row["selected_validation_estimate"] - row["test_ipw_net_contribution"]
        for row in replication_rows
    ])
    summary["ate_ci_coverage_rate"] = float(np.mean([
        row["ate_ci_covers_true_ate"] for row in replication_rows
    ]))

    return {
        "schema_version": "1.0",
        "protocol": "known_ground_truth_randomized_uplift_monte_carlo",
        "dataset": "Synthetic three-arm randomized experiment; not Hillstrom observations",
        "design": {
            "n_per_replication": int(n),
            "replications": int(replications),
            "train_validation_test_split": [0.60, 0.20, 0.20],
            "pooled_email_assignment_probability": PROPENSITY,
            "learners": list(learner_names),
            "selection": "Choose the learner with the highest validation IPW net contribution at the fixed budget; evaluate once on the independent test partition.",
            "policy_contact_fraction_cap": float(contact_fraction),
            "contribution_margin_assumption": float(contribution_margin),
            "contact_cost_assumption": float(contact_cost),
            "break_even_incremental_spend": float(contact_cost / contribution_margin),
            "n_estimators": int(n_estimators),
            "seed_start": int(seed),
            "fresh_randomized_dataset_each_replication": True,
        },
        "data_generating_process": {
            "zero_inflation": "Bernoulli purchase occurrence; non-purchasers have exactly zero spend.",
            "positive_spend": "Log-normal positive spend with sigma 0.85 and known conditional arithmetic mean.",
            "heterogeneous_effect_drivers": [
                "pre-treatment historical spend",
                "pre-treatment recency",
                "new-customer indicator",
            ],
            "true_conditional_average_treatment_effect": (
                "(P(purchase|email,X)-P(purchase|no email,X)) "
                "times the known conditional positive-spend mean"
            ),
            "identification": "Random treatment assignment with known pooled propensity 2/3; consistency and no interference hold by construction.",
        },
        "selection_frequency": selected_counts,
        "summary_across_independent_replications": summary,
        "replications": replication_rows,
        "interpretation": [
            "Monte Carlo variation across fresh datasets includes sampling, model-fitting and validation-selection variability.",
            "Per-replication test intervals condition on that replication's fitted and validation-selected policy.",
            "CATE calibration and oracle-policy regret are measurable here only because the synthetic ground truth is known.",
            "Synthetic recovery does not prove that individual treatment effects are identifiable in the historical Hillstrom sample.",
            "A prospective randomized policy experiment is still required before deployment.",
        ],
    }
