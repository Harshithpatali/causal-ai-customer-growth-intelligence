"""Meta-learner and targeting benchmark on the randomized Hillstrom experiment.

All learners are evaluated on the same stratified holdout. Policy comparisons use
the known pooled assignment probability (2/3). Qini/AUUC use the Horvitz-
Thompson pseudo-outcome and a straight-line random-ranking reference. The
multi-treatment analysis preserves the original three randomized arms.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import FEATURES
from .modeling import compare_policy_ipw, evaluate_policy_ipw, qini_curve

SEGMENTS = ("No E-Mail", "Mens E-Mail", "Womens E-Mail")


def _regressor(seed: int, include_treatment=False, n_estimators: int = 160):
    numeric = ["recency", "history", "mens", "womens", "newbie"]
    if include_treatment:
        numeric.append("__treatment")
    categorical = ["history_segment", "zip_code", "channel"]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("model", ExtraTreesRegressor(
            n_estimators=n_estimators, min_samples_leaf=8, max_features=0.9,
            random_state=seed, n_jobs=-1,
        )),
    ])


def _check_frame(df):
    required = set(FEATURES) | {"segment", "spend", "conversion", "visit"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if not set(df["segment"].dropna().unique()).issubset(set(SEGMENTS)):
        raise ValueError("segment must contain only No E-Mail, Mens E-Mail, and Womens E-Mail")
    if df["segment"].isna().any() or df["spend"].isna().any():
        raise ValueError("segment and spend cannot contain missing values")
    spend_values=pd.to_numeric(df["spend"],errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(spend_values).all() or np.any(spend_values<0):
        raise ValueError("spend must contain finite non-negative numeric values")
    for outcome in ("conversion","visit"):
        values=pd.to_numeric(df[outcome],errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.isin(values,[0,1]).all():
            raise ValueError(f"{outcome} must contain only finite binary values (0/1)")
    if len(df) < 60:
        raise ValueError("At least 60 rows are required for train/holdout benchmarking")


def _aggregate_feature_importance(model):
    """Aggregate one-hot encoded ExtraTrees importances back to source features."""
    names = model.named_steps["prep"].get_feature_names_out()
    values = model.named_steps["model"].feature_importances_
    aggregated = {feature: 0.0 for feature in FEATURES}
    for name, value in zip(names, values):
        raw = name.split("__", 1)[-1]
        matched = next((feature for feature in FEATURES
                        if raw == feature or raw.startswith(feature + "_")), None)
        if matched is not None:
            aggregated[matched] += float(value)
        elif raw in {"treatment", "__treatment"}:
            # ColumnTransformer names this input "num__treatment"; after
            # removing the transformer prefix, the raw feature is "treatment".
            # Keep it visible rather than silently dropping it from S-learner
            # importance and renormalizing only the customer covariates.
            aggregated["treatment"] = aggregated.get("treatment", 0.0) + float(value)
    total = sum(aggregated.values())
    return {key: value / total for key, value in aggregated.items()} if total else aggregated


def _fit_binary_learners(
    train: pd.DataFrame, test: pd.DataFrame, seed: int, n_estimators: int = 160
):
    x_train = train[FEATURES].copy()
    x_eval = test[FEATURES].copy()
    y = train["spend"].astype(float).to_numpy()
    a = (train["segment"] != "No E-Mail").astype(int).to_numpy()
    m0 = _regressor(seed, n_estimators=n_estimators)
    m1 = _regressor(seed + 1, n_estimators=n_estimators)
    m0.fit(x_train.loc[a == 0], y[a == 0])
    m1.fit(x_train.loc[a == 1], y[a == 1])

    # S-learner: one outcome model with randomized treatment as an input.
    xs = x_train.copy()
    xs["__treatment"] = a
    s_model = _regressor(seed + 2, include_treatment=True, n_estimators=n_estimators)
    s_model.fit(xs, y)
    x0, x1 = x_eval.copy(), x_eval.copy()
    x0["__treatment"] = 0
    x1["__treatment"] = 1
    s_uplift = s_model.predict(x1) - s_model.predict(x0)

    # X-learner: impute treatment effects in each arm, fit effect models,
    # then combine with the known treatment propensity.
    tau_treated = y[a == 1] - m0.predict(x_train.loc[a == 1])
    tau_control = m1.predict(x_train.loc[a == 0]) - y[a == 0]
    tau1_model = _regressor(seed + 3, n_estimators=n_estimators)
    tau0_model = _regressor(seed + 4, n_estimators=n_estimators)
    tau1_model.fit(x_train.loc[a == 1], tau_treated)
    tau0_model.fit(x_train.loc[a == 0], tau_control)
    e = 2.0 / 3.0
    x_uplift = e * tau0_model.predict(x_eval) + (1.0 - e) * tau1_model.predict(x_eval)

    scores = {
        "T-learner": m1.predict(x_eval) - m0.predict(x_eval),
        "S-learner": s_uplift,
        "X-learner": x_uplift,
    }
    importances = {
        "T-learner": _aggregate_feature_importance(m0),
        "S-learner": _aggregate_feature_importance(s_model),
        "X-learner": _aggregate_feature_importance(tau0_model),
    }
    t_importance = _aggregate_feature_importance(m1)
    x_importance = _aggregate_feature_importance(tau1_model)
    for feature in importances["T-learner"]:
        importances["T-learner"][feature] = (
            importances["T-learner"][feature] + t_importance[feature]
        ) / 2
        importances["X-learner"][feature] = (
            importances["X-learner"][feature] + x_importance[feature]
        ) / 2
    potential_outcomes = {
        "T-learner": (m0.predict(x_eval), m1.predict(x_eval)),
        "S-learner": (s_model.predict(x0), s_model.predict(x1)),
        "X-learner": (m0.predict(x_eval), m1.predict(x_eval)),
    }
    return scores, importances, potential_outcomes


def _dr_policy_contributions(y, treatment, policy, mu0, mu1, propensity):
    """Doubly-robust score for a deterministic policy on a randomized holdout."""
    y,raw_t,raw_policy=np.asarray(y,dtype=float),np.asarray(treatment,dtype=float),np.asarray(policy,dtype=float)
    mu0,mu1=np.asarray(mu0,dtype=float),np.asarray(mu1,dtype=float)
    arrays=(y,raw_t,raw_policy,mu0,mu1)
    if any(v.ndim!=1 for v in arrays) or len({len(v) for v in arrays})!=1:
        raise ValueError("DR policy inputs must be equal-length one-dimensional arrays")
    if any(not np.isfinite(v).all() for v in arrays):
        raise ValueError("DR policy inputs must contain only finite values")
    if not np.isin(raw_t,[0,1]).all() or not np.isin(raw_policy,[0,1]).all():
        raise ValueError("Treatment and policy must be binary (0/1)")
    propensity=float(propensity)
    if not np.isfinite(propensity) or not 0<propensity<1:
        raise ValueError("propensity must be finite and strictly between zero and one")
    treatment,policy=raw_t.astype(int),raw_policy.astype(int)
    observed_mu = np.where(treatment == 1, mu1, mu0)
    policy_mu = np.where(policy == 1, mu1, mu0)
    policy_p = np.where(policy == 1, propensity, 1.0-propensity)
    return policy_mu + (treatment == policy) * (y-observed_mu) / policy_p


def _bootstrap_dr_difference(y, treatment, policy_a, policy_b, mu0, mu1,
                             propensity, n_bootstrap=1000, seed=2026):
    contributions = (
        _dr_policy_contributions(y, treatment, policy_a, mu0, mu1, propensity)
        - _dr_policy_contributions(y, treatment, policy_b, mu0, mu1, propensity)
    )
    rng = np.random.default_rng(seed)
    n = len(contributions)
    draws = np.asarray([
        np.mean(contributions[rng.integers(0, n, n)])
        for _ in range(n_bootstrap)
    ])
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return {
        "estimate": float(np.mean(contributions)),
        "bootstrap_ci_lower": float(lower),
        "bootstrap_ci_upper": float(upper),
        "bootstrap_standard_error": float(np.std(draws, ddof=1)),
        "bootstrap_replicates": int(n_bootstrap),
        "method": "paired percentile bootstrap of held-out DR policy-score differences; nuisance models fitted on the independent training split",
    }


def _bootstrap_difference(y, treatment, policy_a, policy_b, propensity,
                          n_bootstrap=1000, seed=2026):
    """Paired nonparametric row bootstrap of the IPW policy-value contrast."""
    y = np.asarray(y, dtype=float)
    treatment = np.asarray(treatment, dtype=int)
    policy_a = np.asarray(policy_a, dtype=int)
    policy_b = np.asarray(policy_b, dtype=int)
    if n_bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap replicates")
    point = compare_policy_ipw(y, treatment, policy_a, policy_b, propensity)
    rng = np.random.default_rng(seed)
    n = len(y)
    estimates = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        try:
            estimates.append(compare_policy_ipw(
                y[idx], treatment[idx], policy_a[idx], policy_b[idx], propensity
            )["difference"])
        except ValueError:
            continue
    if len(estimates) < 0.9 * n_bootstrap:
        raise RuntimeError("Too many invalid bootstrap replicates")
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return {
        "estimate": float(point["difference"]),
        "bootstrap_ci_lower": float(lower),
        "bootstrap_ci_upper": float(upper),
        "bootstrap_replicates": int(len(estimates)),
        "bootstrap_standard_error": float(np.std(estimates, ddof=1)),
        "method": "paired nonparametric bootstrap of holdout rows; percentile 95% interval",
    }


def _rank_consensus(scores):
    """Average percentile ranks so differently scaled uplift learners can be combined."""
    if not scores:
        raise ValueError("At least one learner score is required for rank consensus")
    ranked = [
        pd.Series(np.asarray(score, dtype=float)).rank(pct=True, method="average").to_numpy()
        for score in scores.values()
    ]
    return np.mean(np.vstack(ranked), axis=0)


def _top_fraction_policy(score, fraction):
    score,fraction=np.asarray(score,dtype=float),float(fraction)
    if score.ndim!=1 or not np.isfinite(score).all():
        raise ValueError("Policy scores must be a finite one-dimensional array")
    if not np.isfinite(fraction) or not 0<fraction<=1:
        raise ValueError("Contact fraction must be finite and in (0, 1]")
    n_select=int(np.ceil(len(score)*fraction))
    policy = np.zeros(len(score), dtype=int)
    if n_select:
        chosen = np.argsort(-score, kind="stable")[:n_select]
        policy[chosen] = 1
    return policy


def _creative_effect_models(train, test, seed):
    """Three-arm T-learner for expected spend under each randomized creative."""
    models = {}
    for offset, segment in enumerate(SEGMENTS):
        subset = train.loc[train["segment"] == segment]
        if len(subset) < 10:
            raise ValueError(f"Insufficient training observations in arm: {segment}")
        model = _regressor(seed + offset)
        model.fit(subset[FEATURES], subset["spend"].astype(float))
        models[segment] = model
    predictions = {segment: model.predict(test[FEATURES]) for segment, model in models.items()}
    return models, predictions


def _welch_difference_ci(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    difference = float(a.mean() - b.mean())
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se2 = va / len(a) + vb / len(b)
    se = float(np.sqrt(se2))
    df = se2**2 / ((va / len(a))**2 / (len(a) - 1) +
                   (vb / len(b))**2 / (len(b) - 1))
    critical = float(student_t.ppf(0.975, df))
    return {
        "difference": difference,
        "standard_error": se,
        "ci_lower": float(difference - critical * se),
        "ci_upper": float(difference + critical * se),
        "n_a": int(len(a)), "n_b": int(len(b)),
        "estimator": "unadjusted randomized-arm difference in means; Welch 95% CI",
    }


def run_uplift_benchmark(
    df: pd.DataFrame,
    test_size=0.25,
    seed=42,
    n_bootstrap=1000,
    artifact_path=None,
):
    """Run meta-learner, heuristic-ranking, bootstrap and three-arm comparisons."""
    _check_frame(df)
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if n_bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap replicates")

    data = df.reset_index(drop=True).copy()
    train_idx, test_idx = train_test_split(
        np.arange(len(data)), test_size=test_size, random_state=seed,
        stratify=data["segment"],
    )
    train, test = data.iloc[train_idx].copy(), data.iloc[test_idx].copy()
    uplift_scores, feature_importance, potential_outcomes = _fit_binary_learners(train, test, seed)
    # Include the R-learner in the same repeated-seed holdout benchmark so its
    # split sensitivity is directly comparable with T/S/X and simple policies.
    from .crossfit_policy import _fit_r_learner
    uplift_scores["R-learner"] = _fit_r_learner(
        train, test, seed + 50, n_estimators=160
    )
    uplift_scores["Consensus rank ensemble"] = _rank_consensus({
        name: uplift_scores[name]
        for name in ("T-learner", "S-learner", "X-learner", "R-learner")
    })
    y = test["spend"].astype(float).to_numpy()
    a = (test["segment"] != "No E-Mail").astype(int).to_numpy()
    propensity = 2.0 / 3.0

    # All ranking strategies receive the same contact budget: top 2/3,
    # matching the pooled randomized email allocation.
    rankings = dict(uplift_scores)
    rankings["Random (seeded)"] = np.random.default_rng(seed).random(len(test))
    rankings["Recency (more recent first)"] = -pd.to_numeric(test["recency"]).to_numpy()
    rankings["Historical spend (highest first)"] = pd.to_numeric(test["history"]).to_numpy()

    ranking_results = {}
    policies = {}
    dr_policy_contrasts = {}
    dr_mu0, dr_mu1 = potential_outcomes["T-learner"]
    for name, score in rankings.items():
        policy = _top_fraction_policy(score, propensity)
        policies[name] = policy
        value = evaluate_policy_ipw(y, a, policy, propensity)
        dr_value = float(np.mean(_dr_policy_contributions(
            y, a, policy, dr_mu0, dr_mu1, propensity
        )))
        dr_policy_contrasts[name + " vs Email everyone"] = _bootstrap_dr_difference(
            y, a, policy, np.ones(len(y), dtype=int), dr_mu0, dr_mu1,
            propensity, n_bootstrap=n_bootstrap, seed=seed+1900
        )
        curve = qini_curve(y, a, score, propensity=propensity)
        ranking_results[name] = {
            "cumulative_curve": {
                "fraction": curve["fraction"],
                "gain": curve["gain"],
                "random_gain": curve["random_gain"],
            },
            "contact_share": float(policy.mean()),
            "policy_value_ipw": value,
            "policy_value_dr": {
                "value": dr_value,
                "estimator": "doubly-robust held-out policy value; nuisance outcome models trained on the independent training split",
            },
            "auuc_ht": curve["auuc"],
            "qini_ht": curve["qini"],
            "qini_definition": (
                "Trapezoidal area between cumulative Horvitz-Thompson pseudo-outcome "
                "gain sorted by score and the straight-line random-ranking gain."
            ),
            "auuc_definition": (
                "Trapezoidal area under cumulative Horvitz-Thompson pseudo-outcome "
                "gain, with x equal to the fraction of holdout customers targeted."
            ),
        }

    # Fixed-budget policy curves, with uncertainty against emailing everyone.
    budget_fractions = (0.10, 0.25, 0.50, 2.0/3.0, 0.75, 1.0)
    budget_policy_results = {}
    email_everyone = np.ones(len(test), dtype=int)
    for name, score in rankings.items():
        rows = []
        for budget in budget_fractions:
            policy = _top_fraction_policy(score, budget)
            rows.append({
                "budget_fraction": float(budget),
                "realized_contact_share": float(policy.mean()),
                "policy_value_ipw": evaluate_policy_ipw(y, a, policy, propensity),
                "policy_value_dr": float(np.mean(_dr_policy_contributions(
                    y, a, policy, dr_mu0, dr_mu1, propensity))),
                "dr_difference_vs_email_everyone": _bootstrap_dr_difference(
                    y, a, policy, email_everyone, dr_mu0, dr_mu1, propensity,
                    n_bootstrap=min(n_bootstrap, 200),
                    seed=seed+3100+int(budget*1000)),
            })
        budget_policy_results[name] = rows

    # Re-rank within pre-treatment subgroups and estimate values at several
    # contact shares. These subgroup-specific policies are exploratory.
    subgroup_specs = {
        "recency_band": pd.cut(test["recency"], [-np.inf, 4, 8, np.inf],
                               labels=["1-4", "5-8", "9-12"]).astype(str),
        "history_segment": test["history_segment"].astype(str),
        "zip_code": test["zip_code"].astype(str),
        "channel": test["channel"].astype(str),
        "newbie": test["newbie"].astype(str),
    }
    subgroup_policy_results = {}
    for dimension, labels in subgroup_specs.items():
        subgroup_policy_results[dimension] = {}
        for label in sorted(pd.Series(labels).dropna().unique()):
            mask = np.asarray(labels == label)
            if int(mask.sum()) < 30:
                continue
            gy, ga = y[mask], a[mask]
            gm0, gm1 = dr_mu0[mask], dr_mu1[mask]
            gs = np.asarray(rankings["S-learner"])[mask]
            geveryone = np.ones(int(mask.sum()), dtype=int)
            rows = []
            for budget in (0.25, 0.50, 2.0/3.0, 1.0):
                gp = _top_fraction_policy(gs, budget)
                rows.append({
                    "budget_fraction": float(budget), "n": int(mask.sum()),
                    "realized_contact_share": float(gp.mean()),
                    "policy_value_ipw": evaluate_policy_ipw(gy, ga, gp, propensity),
                    "policy_value_dr": float(np.mean(_dr_policy_contributions(
                        gy, ga, gp, gm0, gm1, propensity))),
                    "dr_difference_vs_subgroup_email_everyone": _bootstrap_dr_difference(
                        gy, ga, gp, geveryone, gm0, gm1, propensity,
                        n_bootstrap=min(n_bootstrap, 200),
                        seed=seed+5100+int(budget*1000)+len(label)),
                })
            subgroup_policy_results[dimension][label] = rows

    ranking_stability_inputs = {
        name: {"row_positions": test_idx.astype(int).tolist(),
               "scores": np.asarray(score, dtype=float).tolist()}
        for name, score in uplift_scores.items()
    }

    # Descriptive diagnostics: score distributions and HT pseudo-outcome
    # heterogeneity by predicted-uplift rank. These are not CATE calibration.
    pseudo_outcome = (a * y / propensity) - ((1 - a) * y / (1 - propensity))
    score_diagnostics = {}
    heterogeneity = {}
    for name, score in uplift_scores.items():
        score = np.asarray(score, dtype=float)
        edges = np.unique(np.quantile(score, np.linspace(0, 1, 41)))
        if len(edges) < 2:
            edges = np.array([score[0] - 1e-9, score[0] + 1e-9])
        counts, edges = np.histogram(score, bins=edges)
        quantiles = np.quantile(score, [0, .1, .25, .5, .75, .9, 1])
        score_diagnostics[name] = {
            "mean": float(np.mean(score)),
            "standard_deviation": float(np.std(score, ddof=1)),
            "positive_share": float(np.mean(score > 0)),
            "quantiles": {
                "min": float(quantiles[0]), "p10": float(quantiles[1]),
                "p25": float(quantiles[2]), "p50": float(quantiles[3]),
                "p75": float(quantiles[4]), "p90": float(quantiles[5]),
                "max": float(quantiles[6]),
            },
            "spearman_correlation_with_history": float(
                pd.Series(score).corr(pd.Series(test["history"].to_numpy()), method="spearman")
            ),
            "histogram": {
                "bin_edges": edges.astype(float).tolist(),
                "counts": counts.astype(int).tolist(),
            },
        }
        decile = pd.Series(score).rank(method="first").pipe(
            lambda values: pd.qcut(values, 10, labels=False) + 1
        )
        rows = []
        for decile_id in range(1, 11):
            mask = decile.to_numpy() == decile_id
            rows.append({
                "decile": decile_id,
                "n": int(mask.sum()),
                "mean_predicted_uplift": float(np.mean(score[mask])),
                "mean_ht_pseudo_outcome": float(np.mean(pseudo_outcome[mask])),
                "mean_history": float(np.mean(test["history"].to_numpy()[mask])),
            })
        heterogeneity[name] = rows

    bootstrap = {}
    for name, policy in policies.items():
        if name == "Email everyone":
            continue
        bootstrap[name + " vs Email everyone"] = _bootstrap_difference(
            y, a, policy, np.ones(len(test), dtype=int), propensity,
            n_bootstrap=n_bootstrap, seed=seed + 900,
        )

    pairwise_ranking_bootstrap = {}
    ranking_names = list(policies)
    for i, first_name in enumerate(ranking_names):
        for second_name in ranking_names[i + 1:]:
            pairwise_ranking_bootstrap[first_name + " vs " + second_name] = _bootstrap_difference(
                y, a, policies[first_name], policies[second_name], propensity,
                n_bootstrap=n_bootstrap, seed=seed + 1200 + i * 31 + ranking_names.index(second_name),
            )

    # Creative-specific randomized-arm estimates and model-implied effects.
    creative_models, creative_predictions = _creative_effect_models(train, test, seed + 100)
    creative_effects = {}
    pairwise = [
        ("Mens E-Mail", "No E-Mail"),
        ("Womens E-Mail", "No E-Mail"),
        ("Mens E-Mail", "Womens E-Mail"),
    ]
    for first, second in pairwise:
        first_mask = test["segment"].to_numpy() == first
        second_mask = test["segment"].to_numpy() == second
        observed = _welch_difference_ci(
            y[first_mask], y[second_mask]
        )
        model_effect = creative_predictions[first] - creative_predictions[second]
        creative_effects[first + " vs " + second] = {
            "randomized_arm_spend_effect": observed,
            "mean_model_implied_spend_effect": float(np.mean(model_effect)),
            "model_implied_positive_effect_share": float(np.mean(model_effect > 0)),
            "interpretation": (
                "Observed contrast is a randomized-arm average effect; model-implied "
                "customer-level effects are exploratory and are not individually observed."
            ),
        }

    # Pairwise targeting policies compare each creative against control among
    # the two relevant arms. Within each pair the assignment probability is 1/2.
    creative_policy = {}
    for creative in ("Mens E-Mail", "Womens E-Mail"):
        pair = test[test["segment"].isin([creative, "No E-Mail"])].copy()
        score = (
            creative_predictions[creative][test.index.get_indexer(pair.index)]
            - creative_predictions["No E-Mail"][test.index.get_indexer(pair.index)]
        )
        pair_y = pair["spend"].to_numpy(dtype=float)
        pair_t = (pair["segment"].to_numpy() == creative).astype(int)
        pair_mu0 = creative_predictions["No E-Mail"][test.index.get_indexer(pair.index)]
        pair_mu1 = creative_predictions[creative][test.index.get_indexer(pair.index)]
        pair_everyone = np.ones(len(pair), dtype=int)
        curve = []
        for budget in (0.25, 0.50, 0.75, 1.0):
            pair_policy = _top_fraction_policy(score, budget)
            curve.append({
                "budget_fraction": float(budget),
                "realized_contact_share_within_pair": float(pair_policy.mean()),
                "policy_value_ipw": evaluate_policy_ipw(pair_y, pair_t, pair_policy, 0.5),
                "policy_value_dr": float(np.mean(_dr_policy_contributions(
                    pair_y, pair_t, pair_policy, pair_mu0, pair_mu1, 0.5))),
                "dr_difference_vs_creative_email_everyone": _bootstrap_dr_difference(
                    pair_y, pair_t, pair_policy, pair_everyone, pair_mu0, pair_mu1,
                    0.5, n_bootstrap=min(n_bootstrap, 200),
                    seed=seed+(5111 if creative.startswith("Mens") else 5222)+int(budget*1000)),
            })
        creative_policy[creative + " vs No E-Mail"] = {
            "budget_policy_curve": curve,
            "propensity_within_pair": 0.5,
            "interpretation": "Estimates use only the randomized creative-versus-control pair; the other creative arm is excluded.",
        }

    payload = {
        "design": {
            "dataset": "Hillstrom / MineThatData Email Analytics Challenge",
            "n_total": int(len(data)), "n_train": int(len(train)), "n_holdout": int(len(test)),
            "seed": int(seed), "test_size": float(test_size),
            "randomized_arms": list(SEGMENTS),
            "pooled_email_propensity": 2.0 / 3.0,
            "within_creative_pair_propensity": 0.5,
            "policy_budget_fraction": 2.0 / 3.0,
            "policy_budget_grid": [0.10, 0.25, 0.50, 2.0/3.0, 0.75, 1.0],
        },
        "estimators": {
            "T-learner": "Separate ExtraTrees expected-spend outcome models in pooled email and control arms; uplift = mu1(x)-mu0(x).",
            "S-learner": "One ExtraTrees expected-spend model with treatment indicator; predict each row under treatment=1 and treatment=0, then subtract.",
            "X-learner": "T-learner outcome models impute treated and control conditional effects; separate ExtraTrees effect models are combined using known pooled propensity e=2/3.",
            "R-learner": "Robinson residualization with a three-fold cross-fitted marginal outcome nuisance and known randomized propensity; a weighted ExtraTrees effect model estimates the residual treatment response. DR values use the T-learner outcome nuisance models.",
            "Consensus rank ensemble": "Mean percentile rank of the T-, S-, X- and R-learner scores. This rank aggregation avoids mixing incompatible raw score scales and is evaluated as a candidate policy, not treated as a separate causal estimator.",
            "policy_value": "Holdout Horvitz-Thompson IPW and doubly-robust policy values. DR outcome nuisance models are trained on the independent training split and evaluated on the randomized holdout.",
            "policy_contrast": "Paired difference of per-row IPW contributions on the same randomized holdout.",
            "bootstrap": "Paired nonparametric bootstrap resampling holdout rows; percentile 95% interval. This quantifies holdout sampling uncertainty conditional on the fitted policies, not model-training uncertainty.",
            "qini": "Area between sorted cumulative HT pseudo-outcome gain and the straight-line random-ranking reference.",
            "auuc": "Area under sorted cumulative HT pseudo-outcome gain. Both are ranking diagnostics, not monetary profit or proof of CATE calibration.",
        },
        "binary_uplift_benchmark": ranking_results,
        "budget_policy_curves": budget_policy_results,
        "subgroup_policy_value": subgroup_policy_results,
        "ranking_stability_inputs": ranking_stability_inputs,
        "model_feature_importance": feature_importance,
        "uplift_score_diagnostics": score_diagnostics,
        "uplift_score_heterogeneity_deciles": heterogeneity,
        "diagnostic_interpretation": {
            "feature_importance": "ExtraTrees impurity importance aggregated over one-hot encoded source features. T/X values average their two arm-specific models; these are predictive importances, not causal effect explanations.",
            "score_histograms": "Distributions of model-implied expected-spend differences on the holdout; these scores are not individually observed treatment effects.",
            "heterogeneity_deciles": "Holdout rows grouped by predicted uplift rank. Mean HT pseudo-outcome is a noisy descriptive check, not a calibrated CATE estimate or confirmatory subgroup effect.",
            "history_correlation": "Spearman association between predicted uplift score and pre-treatment historical spend; association does not establish why a policy ranks customers well.",
        },
        "bootstrap_policy_contrasts_vs_email_everyone": bootstrap,
        "doubly_robust_policy_contrasts_vs_email_everyone": dr_policy_contrasts,
        "pairwise_ranking_policy_bootstrap_contrasts": pairwise_ranking_bootstrap,
        "multi_treatment_average_effects": creative_effects,
        "multi_treatment_targeting": creative_policy,
        "limitations": [
            "All binary meta-learners are trained on pooled email versus control; creative-specific effects are separately modelled in a three-arm analysis.",
            "The holdout is one random partition of the same historical experiment; no external validation is claimed.",
            "Bootstrap intervals condition on fitted models and do not include training-sample or model-selection uncertainty.",
            "Random ranking is one seeded realization; repeat seeds for a distribution of random-policy performance.",
            "Recency uses lower numeric values as more recent; verify source coding before operational interpretation.",
            "Customer-level effects are model-implied and not individually observed.",
            "No contact costs or contribution margins are available; policy value is spend, not profit.",
        ],
    }
    if artifact_path is not None:
        path = Path(artifact_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2))
    return payload
