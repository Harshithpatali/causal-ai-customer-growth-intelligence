"""Profit-oriented model selection with an untouched randomized test holdout."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from .benchmarking import SEGMENTS, _check_frame, _dr_policy_contributions, _regressor
from .data import FEATURES

PROPENSITY = 2.0 / 3.0
DEFAULT_CONTACT_FRACTIONS = (0.05, 0.10, 0.15, 0.20, 0.25, 1.0 / 3.0, 0.50, 2.0 / 3.0, 0.75, 1.0)
LEARNERS = ("T-learner", "S-learner", "X-learner", "R-learner")
# Small, predeclared validation grid: the existing forest and a more
# regularized alternative. The randomized test split is not used for tuning.
MODEL_CONFIGS = (
    {"name": "extra_trees_baseline", "min_samples_leaf": 8, "max_features": 0.9},
    {"name": "extra_trees_regularized", "min_samples_leaf": 20, "max_features": 0.8},
)


def _split_indices(data: pd.DataFrame, seed: int):
    """Create disjoint 60/20/20 splits stratified by the original three arms."""
    indices = np.arange(len(data))
    train_val, test = train_test_split(
        indices, test_size=0.20, random_state=seed, stratify=data["segment"]
    )
    train, validation = train_test_split(
        train_val, test_size=0.25, random_state=seed + 1,
        stratify=data.iloc[train_val]["segment"],
    )
    if set(train) & set(validation) or set(train) & set(test) or set(validation) & set(test):
        raise RuntimeError("Train, validation and test partitions overlap")
    if len(train) + len(validation) + len(test) != len(data):
        raise RuntimeError("Train, validation and test partitions do not cover all rows")
    return train, validation, test


def _fit_candidate_learners(
    train: pd.DataFrame, seed: int, n_estimators: int, model_config: dict | None = None
):
    """Fit T/S/X/R learners on training rows only with one fixed forest config."""
    config = model_config or MODEL_CONFIGS[0]
    min_samples_leaf = int(config["min_samples_leaf"])
    max_features = float(config["max_features"])
    if min_samples_leaf < 2 or not 0 < max_features <= 1:
        raise ValueError("Invalid ExtraTrees model configuration")

    def make_regressor(model_seed, include_treatment=False):
        return _regressor(
            model_seed, include_treatment=include_treatment, n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf, max_features=max_features,
        )
    x = train[FEATURES].copy()
    y = train["spend"].astype(float).to_numpy()
    treatment = (train["segment"] != "No E-Mail").astype(int).to_numpy()
    control_mask, treated_mask = treatment == 0, treatment == 1
    if control_mask.sum() < 10 or treated_mask.sum() < 10:
        raise ValueError("Training split needs at least 10 pooled control and treated rows")

    m0 = make_regressor(seed)
    m1 = make_regressor(seed + 1)
    m0.fit(x.loc[control_mask], y[control_mask])
    m1.fit(x.loc[treated_mask], y[treated_mask])

    xs = x.copy()
    xs["__treatment"] = treatment
    s_model = make_regressor(seed + 2, include_treatment=True)
    s_model.fit(xs, y)

    tau_treated = y[treated_mask] - m0.predict(x.loc[treated_mask])
    tau_control = m1.predict(x.loc[control_mask]) - y[control_mask]
    tau1_model = make_regressor(seed + 3)
    tau0_model = make_regressor(seed + 4)
    tau1_model.fit(x.loc[treated_mask], tau_treated)
    tau0_model.fit(x.loc[control_mask], tau_control)

    # Preserve the randomized pooled-arm ratio in every nuisance-model fold.
    treatment_folds = list(StratifiedKFold(
        n_splits=3, shuffle=True, random_state=seed + 6
    ).split(x, treatment))
    outcome_oof = cross_val_predict(
        make_regressor(seed + 5), x, y, cv=treatment_folds, n_jobs=1,
    )
    residual_treatment = treatment - PROPENSITY
    pseudo_outcome = (y - outcome_oof) / residual_treatment
    r_model = make_regressor(seed + 7)
    r_model.fit(x, pseudo_outcome, model__sample_weight=residual_treatment ** 2)

    return {
        "T-learner": {"m0": m0, "m1": m1},
        "S-learner": {"outcome": s_model},
        "X-learner": {"m0": m0, "m1": m1, "tau_control": tau0_model, "tau_treated": tau1_model},
        "R-learner": {"m0": m0, "m1": m1, "effect": r_model},
    }


def _predict_policy_inputs(models, frame: pd.DataFrame):
    """Return uplift scores and cross-arm outcome nuisance predictions."""
    x = frame[FEATURES].copy()
    outputs = {}
    for name, fitted in models.items():
        mu0 = np.asarray(fitted["m0"].predict(x), dtype=float) if "m0" in fitted else None
        mu1 = np.asarray(fitted["m1"].predict(x), dtype=float) if "m1" in fitted else None
        if name == "S-learner":
            x0, x1 = x.copy(), x.copy()
            x0["__treatment"], x1["__treatment"] = 0, 1
            mu0 = np.asarray(fitted["outcome"].predict(x0), dtype=float)
            mu1 = np.asarray(fitted["outcome"].predict(x1), dtype=float)
            score = mu1 - mu0
        elif name == "X-learner":
            score = PROPENSITY * fitted["tau_control"].predict(x) + (1.0 - PROPENSITY) * fitted["tau_treated"].predict(x)
        elif name == "R-learner":
            score = fitted["effect"].predict(x)
        else:
            score = mu1 - mu0
        score, mu0, mu1 = map(lambda z: np.asarray(z, dtype=float), (score, mu0, mu1))
        if not (np.isfinite(score).all() and np.isfinite(mu0).all() and np.isfinite(mu1).all()):
            raise RuntimeError(f"{name} produced non-finite predictions")
        outputs[name] = (score, mu0, mu1)
    return outputs


def _policy_from_score(score, contact_fraction, break_even_spend):
    """Contact top-ranked customers above the economic break-even threshold."""
    score = np.asarray(score, dtype=float)
    if score.ndim != 1 or not np.isfinite(score).all():
        raise ValueError("Uplift scores must be a finite one-dimensional array")
    if not 0 <= contact_fraction <= 1:
        raise ValueError("contact_fraction must be between zero and one")
    eligible = np.flatnonzero(score > break_even_spend)
    n_select = min(int(math.floor(len(score) * contact_fraction + 1e-12)), len(eligible))
    policy = np.zeros(len(score), dtype=int)
    if n_select:
        chosen = eligible[np.argsort(-score[eligible], kind="stable")[:n_select]]
        policy[chosen] = 1
    return policy


def _ipw_contributions(y, treatment, policy):
    probability = np.where(policy == 1, PROPENSITY, 1.0 - PROPENSITY)
    return (treatment == policy).astype(float) * y / probability


def _bootstrap_mean_interval(values, n_bootstrap, seed):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Bootstrap contributions must be a finite sample of at least two rows")
    if n_bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap replicates")
    rng = np.random.default_rng(seed)
    draws = np.empty(n_bootstrap, dtype=float)
    batch_size = max(1, min(64, n_bootstrap))
    for start in range(0, n_bootstrap, batch_size):
        stop = min(start + batch_size, n_bootstrap)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        draws[start:stop] = values[indices].mean(axis=1)
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return {
        "estimate": float(values.mean()), "ci_lower": float(lower), "ci_upper": float(upper),
        "bootstrap_standard_error": float(draws.std(ddof=1)),
        "bootstrap_replicates": int(n_bootstrap),
        "method": "paired percentile bootstrap of row-level doubly-robust net-contribution differences",
    }


def _evaluate_policy(frame, score, mu0, mu1, contact_fraction, margin, contact_cost, n_bootstrap, seed):
    y = frame["spend"].astype(float).to_numpy()
    treatment = (frame["segment"] != "No E-Mail").astype(int).to_numpy()
    break_even = contact_cost / margin if margin > 0 else np.inf
    policy = _policy_from_score(score, contact_fraction, break_even)
    everyone, nobody = np.ones(len(frame), dtype=int), np.zeros(len(frame), dtype=int)
    dr_policy = _dr_policy_contributions(y, treatment, policy, mu0, mu1, PROPENSITY)
    dr_all = _dr_policy_contributions(y, treatment, everyone, mu0, mu1, PROPENSITY)
    dr_none = _dr_policy_contributions(y, treatment, nobody, mu0, mu1, PROPENSITY)
    net_vs_none = (dr_policy - dr_none) * margin - policy * contact_cost
    net_vs_all = (dr_policy - dr_all) * margin + (1 - policy) * contact_cost
    ipw_policy = _ipw_contributions(y, treatment, policy)
    ipw_all = _ipw_contributions(y, treatment, everyone)
    ipw_none = _ipw_contributions(y, treatment, nobody)
    return {
        "contact_share": float(policy.mean()),
        "customers_contacted_in_evaluation_sample": int(policy.sum()),
        "policy_value_spend_ipw": float(ipw_policy.mean()),
        "policy_value_spend_dr": float(dr_policy.mean()),
        "incremental_net_contribution_vs_email_nobody": _bootstrap_mean_interval(net_vs_none, n_bootstrap, seed + 1),
        "incremental_net_contribution_vs_email_everyone": _bootstrap_mean_interval(net_vs_all, n_bootstrap, seed + 2),
        "email_everyone_spend_value_ipw": float(ipw_all.mean()),
        "email_nobody_spend_value_ipw": float(ipw_none.mean()),
        "policy_rule": {
            "economic_break_even_uplift_spend": float(break_even) if np.isfinite(break_even) else None,
            "contact_fraction_cap": float(contact_fraction),
            "selection": "predicted incremental spend must exceed contact_cost / contribution_margin; rank eligible customers by uplift and apply the fixed contact-share cap",
        },
    }


def run_validation_only_model_improvement(
    df: pd.DataFrame,
    campaign_budget: float,
    contribution_margin: float,
    contact_cost: float,
    eligible_population: int | None = None,
    seed: int = 42,
    n_estimators: int = 100,
    n_bootstrap: int = 500,
    contact_fractions=DEFAULT_CONTACT_FRACTIONS,
    report_path: str | Path | None = None,
    model_path: str | Path | None = None,
) -> dict:
    """Tune models on train/validation only; reserve but never read test outcomes."""
    required = set(FEATURES) | {"segment", "spend", "conversion", "visit"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if len(df) < 60 or df["segment"].isna().any():
        raise ValueError("At least 60 rows and non-missing assignment labels are required")
    if not set(df["segment"].unique()).issubset(set(SEGMENTS)):
        raise ValueError("segment contains an unknown randomized arm")

    campaign_budget, contribution_margin, contact_cost = map(
        float, (campaign_budget, contribution_margin, contact_cost)
    )
    if not np.isfinite([campaign_budget, contribution_margin, contact_cost]).all():
        raise ValueError("Budget, margin and contact cost must be finite")
    if campaign_budget < 0 or contact_cost < 0:
        raise ValueError("Campaign budget and contact cost must be non-negative")
    if not 0 <= contribution_margin <= 1:
        raise ValueError("Contribution margin must be between zero and one")
    if n_estimators < 20 or n_bootstrap < 100:
        raise ValueError("Use at least 20 estimators and 100 bootstrap replicates")

    population = int(eligible_population if eligible_population is not None else len(df))
    if population <= 0:
        raise ValueError("eligible_population must be positive")
    budget_cap = (
        1.0 if contact_cost == 0
        else min(1.0, math.floor((campaign_budget + 1e-12) / contact_cost) / population)
    )
    fractions = sorted(set(float(v) for v in contact_fractions))
    if not fractions or any(not 0 < v <= 1 for v in fractions):
        raise ValueError("Contact fractions must be values in (0, 1]")
    fractions = [v for v in fractions if v <= budget_cap + 1e-12]
    if budget_cap > 0 and not any(math.isclose(v, budget_cap, abs_tol=1e-12) for v in fractions):
        fractions.append(budget_cap)
    fractions = sorted(set(fractions))

    data = df.reset_index(drop=True).copy()
    train_idx, validation_idx, reserved_test_idx = _split_indices(data, seed)
    # Deliberately do not materialize data.iloc[reserved_test_idx]. Its spend and
    # other outcomes are not read by this validation-only phase.
    train = data.iloc[train_idx].copy()
    validation = data.iloc[validation_idx].copy()
    for name, part in (("training", train), ("validation", validation)):
        spend = part["spend"].astype(float).to_numpy()
        if not np.isfinite(spend).all() or (spend < 0).any():
            raise ValueError(f"{name} spend must contain finite, non-negative values")
        counts = part["segment"].value_counts()
        if any(counts.get(segment, 0) < 10 for segment in SEGMENTS):
            raise ValueError(f"{name} split needs at least 10 observations from every randomized arm")

    arm_counts = {
        name: part["segment"].value_counts().to_dict()
        for name, part in (("train", train), ("validation", validation))
    }
    models_by_config = {}
    for config_index, config in enumerate(MODEL_CONFIGS):
        models_by_config[config["name"]] = _fit_candidate_learners(
            train, seed + config_index * 1000, n_estimators, model_config=config
        )

    candidates = []
    for config_index, config in enumerate(MODEL_CONFIGS):
        config_name = config["name"]
        predictions = _predict_policy_inputs(models_by_config[config_name], validation)
        for learner_index, learner in enumerate(LEARNERS):
            score, mu0, mu1 = predictions[learner]
            for fraction_index, fraction in enumerate(fractions):
                evaluation = _evaluate_policy(
                    validation, score, mu0, mu1, fraction,
                    contribution_margin, contact_cost, n_bootstrap,
                    seed + config_index * 100000 + learner_index * 10000 + fraction_index * 100,
                )
                candidates.append({
                    "learner": learner, "model_config": config_name,
                    "contact_fraction_cap": fraction, **evaluation,
                })

    viable = [
        row for row in candidates
        if row["incremental_net_contribution_vs_email_nobody"]["ci_lower"] > 0
    ]
    if viable:
        selected = max(viable, key=lambda row: (
            row["incremental_net_contribution_vs_email_nobody"]["ci_lower"],
            row["incremental_net_contribution_vs_email_nobody"]["estimate"],
            -row["contact_fraction_cap"],
        ))
        selected_learner = selected["learner"]
        selected_config = selected["model_config"]
        selected_fraction = selected["contact_fraction_cap"]
        selection_status = "validation_selected_candidate"
    else:
        selected = None
        selected_learner = selected_config = None
        selected_fraction = 0.0
        selection_status = "validation_rejected_all_targeting_policies"

    candidate_artifact = None
    if selected is not None and model_path is not None:
        selected_models = models_by_config[selected_config]
        candidate_artifact = {
            "policy_version": "phase2-validation-candidate-v1",
            "candidate_status": "validation_only_candidate_not_tested",
            "learner": selected_learner,
            "models": selected_models[selected_learner],
            "model_config": next(config for config in MODEL_CONFIGS if config["name"] == selected_config),
            "features": list(FEATURES),
            "contact_fraction_cap": selected_fraction,
            "economic_break_even_uplift_spend": (
                contact_cost / contribution_margin if contribution_margin > 0 else None
            ),
            "contribution_margin_assumption": contribution_margin,
            "contact_cost_assumption": contact_cost,
            "campaign_budget": campaign_budget,
            "eligible_population": population,
            "seed": int(seed),
            "selection_method": "training-only fit; validation-only selection by positive lower bootstrap bound versus email-nobody",
            "production_approved": False,
        }
        path = Path(model_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(candidate_artifact, path)

    payload = {
        "schema_version": "1.0",
        "protocol": "phase2_validation_only_model_improvement",
        "dataset": "Hillstrom / MineThatData randomized three-arm email experiment",
        "design": {
            "n": int(len(data)),
            "train_n": int(len(train)),
            "validation_n": int(len(validation)),
            "reserved_test_n": int(len(reserved_test_idx)),
            "split_proportions": {"train": 0.60, "validation": 0.20, "reserved_test": 0.20},
            "split_seed": int(seed),
            "randomized_arm_counts_train_validation": arm_counts,
            "pooled_email_propensity": PROPENSITY,
            "test_partition_used_only_for_split_reservation": True,
            "test_outcomes_used_for_fitting_or_selection": False,
            "test_predictions_generated": False,
            "test_evaluated": False,
        },
        "economics": {
            "campaign_budget": campaign_budget,
            "contribution_margin_assumption": contribution_margin,
            "contact_cost_assumption": contact_cost,
            "eligible_population": population,
            "budget_contact_fraction_cap": budget_cap,
            "break_even_incremental_spend_per_contact": (
                contact_cost / contribution_margin if contribution_margin > 0 else None
            ),
            "note": "Hillstrom has spend but no observed contribution margin or delivery cost; all economics are scenario assumptions.",
        },
        "model_development": {
            "learners": list(LEARNERS),
            "training_rows_only": int(len(train)),
            "features": list(FEATURES),
            "model_configurations": [dict(config) for config in MODEL_CONFIGS],
            "selected_model_config": selected_config,
            "selected_learner": selected_learner,
            "selected_candidate": selected,
            "selection_status": selection_status,
            "selection_method": "Fit on training only; select the budget-feasible model/configuration/contact fraction with the largest validation 95% lower bootstrap bound versus email-nobody. This is a tuning criterion, not confirmatory inference.",
            "validation_candidates": candidates,
            "r_learner": "inner 3-fold treatment-stratified cross-fitted outcome regression; known-propensity Robinson residualization",
            "candidate_artifact": str(model_path) if candidate_artifact is not None else None,
            "candidate_artifact_status": (
                "validation_only_candidate_not_tested" if candidate_artifact is not None else None
            ),
        },
        "sealed_test_partition": {
            "status": "reserved_not_accessed",
            "test_outcomes_used_for_fitting_or_selection": False,
            "test_predictions_generated": False,
            "test_evaluated": False,
            "note": "Only the randomized-arm assignment label was used to stratify the split. No test outcome was used for model fitting, validation scoring, prediction or model selection.",
        },
        "limitations": [
            "The validation winner is selected from multiple learner/configuration/budget candidates and may be optimistic; its validation interval is not a confirmatory confidence interval.",
            "The reserved historical test split was not accessed by this Phase 2 run and must remain sealed.",
            "A new independent randomized experiment is required for confirmation; do not evaluate this candidate on the previously used historical test split.",
            "Spend is not profit. Contribution margin, contact cost and budget are supplied scenario assumptions.",
            "No claim of production readiness or improved out-of-sample business value is made.",
        ],
    }
    if report_path is not None:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def run_profit_oriented_pipeline(
    df: pd.DataFrame,
    campaign_budget: float,
    contribution_margin: float,
    contact_cost: float,
    eligible_population: int | None = None,
    seed: int = 42,
    n_estimators: int = 100,
    n_bootstrap: int = 1000,
    contact_fractions=DEFAULT_CONTACT_FRACTIONS,
    report_path: str | Path | None = None,
    model_path: str | Path | None = None,
) -> dict:
    """Select on validation, then evaluate the frozen policy once on test."""
    _check_frame(df)
    campaign_budget, contribution_margin, contact_cost = map(float, (campaign_budget, contribution_margin, contact_cost))
    if not np.isfinite([campaign_budget, contribution_margin, contact_cost]).all():
        raise ValueError("Budget, margin and contact cost must be finite")
    if campaign_budget < 0 or contact_cost < 0:
        raise ValueError("Campaign budget and contact cost must be non-negative")
    if not 0 <= contribution_margin <= 1:
        raise ValueError("Contribution margin must be between zero and one")
    if n_estimators < 20 or n_bootstrap < 100:
        raise ValueError("Use at least 20 estimators and 100 bootstrap replicates")

    population = int(eligible_population if eligible_population is not None else len(df))
    if population <= 0:
        raise ValueError("eligible_population must be positive")
    budget_cap = 1.0 if contact_cost == 0 else min(1.0, math.floor((campaign_budget + 1e-12) / contact_cost) / population)

    fractions = sorted(set(float(v) for v in contact_fractions))
    if not fractions or any(not 0 < v <= 1 for v in fractions):
        raise ValueError("Contact fractions must be values in (0, 1]")
    fractions = [v for v in fractions if v <= budget_cap + 1e-12]
    if budget_cap > 0 and not any(math.isclose(v, budget_cap, abs_tol=1e-12) for v in fractions):
        fractions.append(budget_cap)
    fractions = sorted(set(fractions))

    data = df.reset_index(drop=True).copy()
    train_idx, validation_idx, test_idx = _split_indices(data, seed)
    train, validation, test = data.iloc[train_idx].copy(), data.iloc[validation_idx].copy(), data.iloc[test_idx].copy()
    counts = {name: part["segment"].value_counts().to_dict() for name, part in (
        ("train", train), ("validation", validation), ("test", test)
    )}
    if any(min(values.get(segment, 0) for segment in SEGMENTS) < 10 for values in counts.values()):
        raise ValueError("Every split needs at least 10 observations from every randomized arm")

    models_by_config = {}
    for config_index, config in enumerate(MODEL_CONFIGS):
        models_by_config[config["name"]] = _fit_candidate_learners(
            train, seed + config_index * 1000, n_estimators, model_config=config
        )

    candidates = []
    for config_index, config in enumerate(MODEL_CONFIGS):
        model_config_name = config["name"]
        validation_predictions = _predict_policy_inputs(models_by_config[model_config_name], validation)
        for learner_index, learner in enumerate(LEARNERS):
            score, mu0, mu1 = validation_predictions[learner]
            for fraction_index, fraction in enumerate(fractions):
                evaluation = _evaluate_policy(
                    validation, score, mu0, mu1, fraction, contribution_margin, contact_cost,
                    n_bootstrap, seed + config_index * 100000 + learner_index * 10000 + fraction_index * 100,
                )
                candidates.append({
                    "learner": learner, "model_config": model_config_name,
                    "contact_fraction_cap": fraction, **evaluation,
                })

    viable = [row for row in candidates if row["incremental_net_contribution_vs_email_nobody"]["ci_lower"] > 0]
    if viable:
        selected = max(viable, key=lambda row: (
            row["incremental_net_contribution_vs_email_nobody"]["ci_lower"],
            row["incremental_net_contribution_vs_email_nobody"]["estimate"],
            -row["contact_fraction_cap"],
        ))
        selected_learner = selected["learner"]
        selected_model_config = selected["model_config"]
        selected_fraction = selected["contact_fraction_cap"]
        selection_status = "validation_selected_candidate"
    else:
        selected = None
        selected_learner, selected_model_config, selected_fraction = None, None, 0.0
        selection_status = "validation_rejected_all_targeting_policies"

    # Test outcomes are not read until learner, threshold and budget fraction are frozen.
    if selected_learner is None:
        test_y = test["spend"].astype(float).to_numpy()
        test_a = (test["segment"] != "No E-Mail").astype(int).to_numpy()
        test_evaluation = {
            "contact_share": 0.0, "customers_contacted_in_evaluation_sample": 0,
            "policy_value_spend_ipw": float(_ipw_contributions(test_y, test_a, np.zeros(len(test), dtype=int)).mean()),
            "incremental_net_contribution_vs_email_nobody": {
                "estimate": 0.0, "ci_lower": 0.0, "ci_upper": 0.0,
                "bootstrap_replicates": int(n_bootstrap), "method": "identity contrast for email-nobody fallback",
            },
            "incremental_net_contribution_vs_email_everyone": None,
            "policy_rule": {"selection": "email nobody; no candidate passed validation"},
        }
        promotion = {
            "status": "not_promoted",
            "reason": "No candidate had a positive validation 95% lower confidence bound versus email-nobody.",
        }
    else:
        selected_models = models_by_config[selected_model_config]
        test_score, test_mu0, test_mu1 = _predict_policy_inputs(selected_models, test)[selected_learner]
        test_evaluation = _evaluate_policy(
            test, test_score, test_mu0, test_mu1, selected_fraction,
            contribution_margin, contact_cost, n_bootstrap, seed + 900000,
        )
        passed_none = test_evaluation["incremental_net_contribution_vs_email_nobody"]["ci_lower"] > 0
        passed_all = test_evaluation["incremental_net_contribution_vs_email_everyone"]["ci_lower"] > 0
        if passed_none and passed_all:
            promotion = {
                "status": "approved_for_prospective_experiment_only",
                "reason": "Untouched randomized test holdout supports positive net contribution versus both baselines at the 95% interval level. This is not production approval.",
            }
            if model_path is not None:
                artifact = {
                    "policy_version": "profit-oriented-hillstrom-v1",
                    "learner": selected_learner,
                    "models": selected_models[selected_learner],
                    "model_config": next(c for c in MODEL_CONFIGS if c["name"] == selected_model_config),
                    "features": list(FEATURES),
                    "contact_fraction_cap": selected_fraction,
                    "economic_break_even_uplift_spend": contact_cost / contribution_margin if contribution_margin > 0 else None,
                    "contribution_margin_assumption": contribution_margin,
                    "contact_cost_assumption": contact_cost,
                    "campaign_budget": campaign_budget,
                    "eligible_population": population,
                    "seed": int(seed),
                    "selection_method": "validation-selected learner and budget-constrained threshold; independent test passed both promotion comparisons",
                }
                path = Path(model_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(artifact, path)
                promotion["model_artifact"] = str(path)
                promotion["model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            promotion = {
                "status": "not_promoted",
                "reason": "The untouched randomized test holdout did not establish positive net contribution versus both email-nobody and email-everyone.",
            }

    payload = {
        "schema_version": "1.0",
        "dataset": "Hillstrom / MineThatData randomized three-arm email experiment",
        "design": {
            "n": int(len(data)), "train_n": int(len(train)), "validation_n": int(len(validation)), "test_n": int(len(test)),
            "split_proportions": {"train": 0.60, "validation": 0.20, "test": 0.20},
            "split_seed": int(seed), "randomized_arm_counts": counts,
            "split_indices_sha256": {
                "train": hashlib.sha256(np.asarray(train_idx, dtype=np.int64).tobytes()).hexdigest(),
                "validation": hashlib.sha256(np.asarray(validation_idx, dtype=np.int64).tobytes()).hexdigest(),
                "test": hashlib.sha256(np.asarray(test_idx, dtype=np.int64).tobytes()).hexdigest(),
            },
            "pooled_email_propensity": PROPENSITY,
            "test_touched_for_selection": False, "test_evaluated_once": True,
        },
        "economics": {
            "campaign_budget": campaign_budget, "contribution_margin_assumption": contribution_margin,
            "contact_cost_assumption": contact_cost, "eligible_population": population,
            "budget_contact_fraction_cap": budget_cap,
            "break_even_incremental_spend_per_contact": contact_cost / contribution_margin if contribution_margin > 0 else None,
            "note": "Hillstrom has spend but no observed contribution margin or delivery cost; economic values are assumptions.",
        },
        "model_development": {
            "learners": list(LEARNERS), "training_rows_only": int(len(train)),
            "model_configurations": [dict(config) for config in MODEL_CONFIGS],
            "selected_model_config": selected_model_config,
            "features": list(FEATURES),
            "r_learner": "inner 3-fold treatment-stratified cross-fitted outcome regression and known-propensity Robinson residualization, fitted only inside training split",
            "validation_selection": "Select the budget-feasible learner/contact fraction with the largest validation 95% lower confidence bound versus email-nobody; reject all if no lower bound is positive.",
            "validation_candidates": candidates, "selected_candidate": selected, "selection_status": selection_status,
        },
        "final_randomized_test": {
            "test_touched_for_selection": False, "evaluated_policy": selected_learner or "email-nobody fallback",
            "contact_fraction_cap": selected_fraction, "evaluation": test_evaluation, "promotion": promotion,
        },
        "limitations": [
            "A random split of one historical experiment is internal validation, not a new prospective experiment.",
            "Test intervals condition on fitted models and the validation-selected policy; they do not include all model-training uncertainty.",
            "Failure to pass the promotion gate is not proof of no effect; it means evidence is insufficient.",
            "Spend is not profit. Margin and contact cost are supplied assumptions.",
            "An approved artifact is only a candidate for a prospective randomized test, not unrestricted production use.",
        ],
    }
    if report_path is not None:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def score_frozen_profit_policy(customers: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Apply a previously frozen candidate to a complete eligible-customer batch.

    Pass the complete campaign population in one call so the fixed contact-share
    cap is applied globally, rather than independently to arbitrary batches.
    """
    missing = sorted(set(FEATURES).difference(customers.columns))
    if missing:
        raise ValueError(f"Missing pre-treatment features: {missing}")
    learner = artifact.get("learner")
    if learner not in LEARNERS:
        raise ValueError("Unknown frozen learner")
    models = artifact.get("models")
    if not isinstance(models, dict):
        raise ValueError("Frozen model artifact is missing fitted estimators")
    predictions = _predict_policy_inputs({learner: models}, customers)[learner]
    score, _, _ = predictions
    contact_fraction = float(artifact["contact_fraction_cap"])
    if "campaign_budget" in artifact and "contact_cost_assumption" in artifact and len(customers):
        cost_for_budget = float(artifact["contact_cost_assumption"])
        current_budget_cap = (
            1.0 if cost_for_budget == 0
            else min(1.0, math.floor((float(artifact["campaign_budget"]) + 1e-12) / cost_for_budget) / len(customers))
        )
        contact_fraction = min(contact_fraction, current_budget_cap)
    policy = _policy_from_score(
        score,
        contact_fraction,
        float(artifact["economic_break_even_uplift_spend"])
        if artifact.get("economic_break_even_uplift_spend") is not None
        else np.inf,
    )
    result = customers.copy()
    margin = float(artifact["contribution_margin_assumption"])
    cost = float(artifact["contact_cost_assumption"])
    result["predicted_incremental_spend"] = score
    result["predicted_incremental_contribution"] = score * margin
    result["expected_net_contribution_if_contacted"] = score * margin - cost
    result["recommended_action"] = np.where(policy == 1, "CONTACT", "DO_NOT_CONTACT")
    result["policy_contact_share"] = float(policy.mean())
    result["policy_version"] = artifact.get("policy_version", "unknown")
    return result
