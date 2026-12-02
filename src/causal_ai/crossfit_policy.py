"""Out-of-fold policy evaluation for randomized Hillstrom data.

Every customer's uplift score and potential-outcome nuisance predictions are
produced by models that did not train on that customer. Policies are then ranked
from these out-of-fold scores and evaluated with design-based IPW and cross-fitted
doubly-robust scores. Bootstrap intervals condition on the out-of-fold predictions;
they do not include uncertainty from repeating the entire model-fitting procedure.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

from .benchmarking import (
    SEGMENTS,
    _check_frame,
    _dr_policy_contributions,
    _fit_binary_learners,
    _regressor,
    _rank_consensus,
    _top_fraction_policy,
)
from .modeling import qini_curve


def _fit_r_learner(train: pd.DataFrame, valid: pd.DataFrame, seed: int,
                   n_estimators: int) -> np.ndarray:
    """Fit an R-learner with cross-fitted outcome regression and known propensity."""
    from .data import FEATURES

    x_train = train[FEATURES]
    x_valid = valid[FEATURES]
    y = train["spend"].astype(float).to_numpy()
    treatment = (train["segment"] != "No E-Mail").astype(int).to_numpy()
    propensity = 2.0 / 3.0

    outcome_oof = cross_val_predict(
        _regressor(seed, n_estimators=n_estimators),
        x_train,
        y,
        cv=KFold(n_splits=3, shuffle=True, random_state=seed + 1),
        n_jobs=1,
    )
    residual_outcome = y - outcome_oof
    residual_treatment = treatment - propensity
    pseudo_outcome = residual_outcome / residual_treatment
    sample_weight = residual_treatment ** 2

    effect_model = _regressor(seed + 2, n_estimators=n_estimators)
    effect_model.fit(
        x_train, pseudo_outcome,
        model__sample_weight=sample_weight,
    )
    return effect_model.predict(x_valid)


def _ipw_contributions(y, treatment, policy, propensity):
    probability = np.where(policy == 1, propensity, 1.0 - propensity)
    return (treatment == policy).astype(float) * y / probability


def _bootstrap_interval(values, n_bootstrap, seed):
    """Percentile interval for the mean of paired row-level contributions."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Bootstrap values must be a finite one-dimensional sample")
    if n_bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap replicates")
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_bootstrap, dtype=float)
    for draw in range(n_bootstrap):
        estimates[draw] = values[rng.integers(0, len(values), len(values))].mean()
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return {
        "estimate": float(values.mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "bootstrap_standard_error": float(estimates.std(ddof=1)),
        "bootstrap_replicates": int(n_bootstrap),
        "method": "paired percentile bootstrap of out-of-fold row contributions",
    }


def run_crossfit_policy_evaluation(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    n_bootstrap: int = 1000,
    budgets=(0.10, 0.25, 0.50, 2.0 / 3.0, 0.75, 1.0),
    n_estimators: int = 160,
    artifact_path: str | Path | None = None,
) -> dict:
    """Evaluate T/S/X learner policies using stratified out-of-fold predictions."""
    _check_frame(df)
    if n_splits < 3:
        raise ValueError("Use at least three cross-fitting folds")
    if n_splits > len(df):
        raise ValueError("n_splits cannot exceed the number of observations")
    arm_counts = df["segment"].value_counts()
    if len(arm_counts) != len(SEGMENTS) or int(arm_counts.min()) < n_splits:
        raise ValueError("Every randomized arm must contain at least n_splits observations")
    if n_estimators < 20:
        raise ValueError("Use at least 20 ExtraTrees estimators")
    if n_bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap replicates")

    budget_values = tuple(float(value) for value in budgets)
    if not budget_values or any(not 0 < value <= 1 for value in budget_values):
        raise ValueError("Every contact budget must be in (0, 1]")
    if len(set(budget_values)) != len(budget_values):
        raise ValueError("Contact budgets must be unique")

    data = df.reset_index(drop=True).copy()
    treatment = (data["segment"] != "No E-Mail").astype(int).to_numpy()
    outcome = data["spend"].astype(float).to_numpy()
    propensity = 2.0 / 3.0
    learner_names = ("T-learner", "S-learner", "X-learner", "R-learner", "Consensus rank ensemble")

    scores = {
        name: np.full(len(data), np.nan, dtype=float)
        for name in learner_names
    }
    percentile_scores = {name: np.full(len(data), np.nan, dtype=float) for name in learner_names}
    mu0 = {name: np.full(len(data), np.nan, dtype=float) for name in learner_names}
    mu1 = {name: np.full(len(data), np.nan, dtype=float) for name in learner_names}
    fold_id = np.full(len(data), -1, dtype=int)

    splitter = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(data, data["segment"])
    ):
        train = data.iloc[train_idx]
        valid = data.iloc[valid_idx]
        fold_scores, _, fold_potential = _fit_binary_learners(
            train, valid, seed + 100 * fold, n_estimators=n_estimators
        )
        fold_scores["R-learner"] = _fit_r_learner(
            train, valid, seed + 100 * fold + 50, n_estimators
        )
        fold_scores["Consensus rank ensemble"] = _rank_consensus({
            name: fold_scores[name]
            for name in ("T-learner", "S-learner", "X-learner", "R-learner")
        })
        for name in learner_names:
            score = np.asarray(fold_scores[name], dtype=float)
            # Use cross-fitted T-learner outcome regressions as the nuisance
            # functions for the R-learner policy's DR value estimate.
            nuisance_name = "T-learner" if name in {"R-learner", "Consensus rank ensemble"} else name
            control_prediction, email_prediction = fold_potential[nuisance_name]
            scores[name][valid_idx] = score
            percentile_scores[name][valid_idx] = pd.Series(score).rank(pct=True, method="average").to_numpy(dtype=float)
            mu0[name][valid_idx] = np.maximum(
                0.0, np.asarray(control_prediction, dtype=float)
            )
            mu1[name][valid_idx] = np.maximum(
                0.0, np.asarray(email_prediction, dtype=float)
            )
        fold_id[valid_idx] = fold

    for name in learner_names:
        if not (
            np.isfinite(scores[name]).all()
            and np.isfinite(mu0[name]).all()
            and np.isfinite(mu1[name]).all()
        ):
            raise RuntimeError(f"Cross-fitting did not produce complete predictions for {name}")

    email_everyone = np.ones(len(data), dtype=int)
    email_nobody = np.zeros(len(data), dtype=int)
    baseline_ipw = {
        "email_everyone": float(_ipw_contributions(
            outcome, treatment, email_everyone, propensity
        ).mean()),
        "email_nobody": float(_ipw_contributions(
            outcome, treatment, email_nobody, propensity
        ).mean()),
    }
    baseline_dr = {
        name: {
            "email_everyone": float(np.mean(_dr_policy_contributions(
                outcome, treatment, email_everyone, mu0[name], mu1[name], propensity
            ))),
            "email_nobody": float(np.mean(_dr_policy_contributions(
                outcome, treatment, email_nobody, mu0[name], mu1[name], propensity
            ))),
        }
        for name in learner_names
    }

    results = {}
    curves = {}
    for learner_index, name in enumerate(learner_names):
        rows = []
        curves[name] = qini_curve(outcome, treatment, percentile_scores[name], propensity=propensity)
        for budget_index, budget in enumerate(budget_values):
            policy = np.zeros(len(data), dtype=int)
            fold_contact_counts, fold_sizes = [], []
            for fold in range(n_splits):
                fold_rows = np.flatnonzero(fold_id == fold)
                fold_policy = _top_fraction_policy(scores[name][fold_rows], budget)
                policy[fold_rows] = fold_policy
                fold_contact_counts.append(int(fold_policy.sum()))
                fold_sizes.append(int(len(fold_rows)))
            ipw = _ipw_contributions(outcome, treatment, policy, propensity)
            dr = _dr_policy_contributions(
                outcome, treatment, policy, mu0[name], mu1[name], propensity
            )
            ipw_email_delta = ipw - _ipw_contributions(
                outcome, treatment, email_everyone, propensity
            )
            ipw_none_delta = ipw - _ipw_contributions(
                outcome, treatment, email_nobody, propensity
            )
            dr_email_delta = dr - _dr_policy_contributions(
                outcome, treatment, email_everyone, mu0[name], mu1[name], propensity
            )
            dr_none_delta = dr - _dr_policy_contributions(
                outcome, treatment, email_nobody, mu0[name], mu1[name], propensity
            )
            bootstrap_seed = seed + learner_index * 10000 + budget_index * 100
            rows.append({
                "contact_budget": budget,
                "realized_contact_share": float(policy.mean()),
                "fold_contact_counts": fold_contact_counts,
                "fold_contact_shares": [float(c/s) for c,s in zip(fold_contact_counts,fold_sizes)],
                "policy_value_ipw": float(ipw.mean()),
                "policy_value_dr": float(dr.mean()),
                "ipw_difference_vs_email_everyone": _bootstrap_interval(
                    ipw_email_delta, n_bootstrap, bootstrap_seed + 1
                ),
                "dr_difference_vs_email_everyone": _bootstrap_interval(
                    dr_email_delta, n_bootstrap, bootstrap_seed + 2
                ),
                "ipw_difference_vs_email_nobody": _bootstrap_interval(
                    ipw_none_delta, n_bootstrap, bootstrap_seed + 3
                ),
                "dr_difference_vs_email_nobody": _bootstrap_interval(
                    dr_none_delta, n_bootstrap, bootstrap_seed + 4
                ),
            })
        results[name] = rows

    payload = {
        "design": {
            "dataset": "Hillstrom / MineThatData randomized email experiment",
            "n": int(len(data)),
            "n_splits": int(n_splits),
            "seed": int(seed),
            "pooled_email_propensity": propensity,
            "randomized_arms": list(SEGMENTS),
            "n_estimators_per_extra_trees_model": int(n_estimators),
            "budgets": list(budget_values),
            "fold_sizes": [
                int(np.sum(fold_id == fold)) for fold in range(n_splits)
            ],
            "fold_assignment_complete": bool(np.all(fold_id >= 0)),
        },
        "estimand": (
            "Expected spend per eligible observation under a deterministic "
            "treatment policy, compared with email-everyone and email-nobody."
        ),
        "method": {
            "cross_fitting": (
                "Stratified K-fold cross-fitting by original three-arm randomized "
                "segment. For each fold, T/S/X/R learners are trained on the other "
                "K-1 folds and score only the held-out fold; the consensus score is "
                "the mean within-fold percentile rank of those four learner scores."
            ),
            "policy_construction": (
                "Within each held-out fold, rank only that fold's out-of-fold scores and select "
                "the top ceil(n_fold * contact_budget) customers. The fold model and cutoff use "
                "no outcomes from that held-out fold. This avoids raw-score comparisons across "
                "different fold models and prevents within-fold outcome leakage into policy construction."
            ),
            "ipw": (
                "Horvitz-Thompson policy value: mean[I(A=pi(X))*Y / "
                "P(A=pi(X))], using the known pooled randomized propensity 2/3."
            ),
            "doubly_robust": (
                "Cross-fitted policy score using out-of-fold mu0(X) and mu1(X), "
                "the known randomized propensity, and the observed randomized outcome."
            ),
            "uncertainty": (
                "Paired row bootstrap of out-of-fold policy-score contributions. "
                "Intervals condition on the generated out-of-fold scores and do "
                "not include variability from re-running model fitting, model "
                "selection, or choosing among budgets."
            ),
            "qini_auuc": (
                "HT pseudo-outcome ranking diagnostics computed from within-fold percentile-normalized "
                "out-of-fold scores; neither is a profit metric or a calibrated-CATE guarantee."
            ),
        },
        "baseline_policy_values": {
            "ipw": baseline_ipw,
            "dr_by_learner": baseline_dr,
        },
        "learner_policy_curves": results,
        "ranking_diagnostics": {
            name: {
                "auuc_ht": float(curves[name]["auuc"]),
                "qini_ht": float(curves[name]["qini"]),
                "total_ipw_gain": float(curves[name]["total_ipw_gain"]),
            }
            for name in learner_names
        },
        "limitations": [
            "All observations come from one historical randomized experiment; cross-fitting is not external validation.",
            "The R-learner uses inner cross-fitting for the marginal outcome nuisance and known randomized propensity; its DR policy-value nuisance functions are the cross-fitted T-learner outcome predictions.",
            "Bootstrap intervals condition on out-of-fold model predictions and do not include model-refitting or model-selection uncertainty.",
            "Fold-specific policies are evaluated on their corresponding held-out outcomes; cross-fitting is not independent external validation.",
            "The budget grid is exploratory; selecting the best budget after inspecting results introduces selection optimism.",
            "Spend is not profit; the dataset contains no contribution margin or campaign delivery costs.",
            "Model-implied individual uplift scores are not individually observed causal effects.",
        ],
    }
    if artifact_path is not None:
        path = Path(artifact_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return payload
