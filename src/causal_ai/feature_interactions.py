"""Pre-treatment effect-modifier and interaction diagnostics for randomized Hillstrom data.

Fits a single saturated-in-main-effects linear model with treatment-by-feature
interactions and HC3 robust covariance. Interaction p-values are Holm-adjusted.
This is a transparent diagnostic, not a flexible causal forest or confirmatory
subgroup claim; spend is zero-inflated and heavy-tailed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, t as student_t
from sklearn.preprocessing import StandardScaler

from .data import FEATURES


NUMERIC = ("recency", "history", "mens", "womens", "newbie")
CATEGORICAL = ("history_segment", "zip_code", "channel")


def _holm(p_values):
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def _hc3_ols(x, y):
    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ (x.T @ y)
    residual = y - x @ beta
    leverage = np.sum((x @ xtx_inv) * x, axis=1)
    adjusted = residual / np.maximum(1.0 - leverage, 1e-8)
    meat = x.T @ (x * (adjusted ** 2)[:, None])
    covariance = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    z = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    p = 2 * norm.sf(np.abs(z))
    return beta, se, covariance, p


def run_feature_interactions(
    df: pd.DataFrame,
    artifact_path: str | Path | None = None,
) -> dict:
    required = set(FEATURES) | {"segment", "spend"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    data = df.copy().reset_index(drop=True)
    if data[list(required)].isna().any().any():
        raise ValueError("Interaction analysis requires complete feature, treatment and spend rows")
    data["treatment"] = (data["segment"] != "No E-Mail").astype(float)
    treatment = data["treatment"].to_numpy()
    y = data["spend"].astype(float).to_numpy()

    columns = [np.ones(len(data))]
    names = ["intercept"]
    feature_columns = []
    for feature in NUMERIC:
        values = data[feature].astype(float).to_numpy()
        mean, scale = float(values.mean()), float(values.std(ddof=0))
        scale = scale if scale > 0 else 1.0
        encoded = (values - mean) / scale
        columns.append(encoded)
        names.append(feature)
        feature_columns.append((feature, [(feature, encoded)]))
    for feature in CATEGORICAL:
        dummies = pd.get_dummies(data[feature].astype(str), prefix=feature, drop_first=True, dtype=float)
        encoded_columns = []
        for dummy_name in dummies.columns:
            values = dummies[dummy_name].to_numpy(dtype=float)
            columns.append(values)
            names.append(dummy_name)
            encoded_columns.append((dummy_name, values))
        feature_columns.append((feature, encoded_columns))

    for feature, encoded_columns in feature_columns:
        for term_name, values in encoded_columns:
            columns.append(treatment * values)
            names.append(f"treatment:{term_name}")

    x = np.column_stack(columns)
    beta, se, covariance, p_values = _hc3_ols(x, y)
    interaction_indices = [i for i, name in enumerate(names) if name.startswith("treatment:")]
    interaction_p = p_values[interaction_indices]
    adjusted = _holm(interaction_p)
    interaction_rows = []
    for index, p_adj in zip(interaction_indices, adjusted):
        interaction_rows.append({
            "term": names[index],
            "coefficient_per_sd_or_category": float(beta[index]),
            "hc3_standard_error": float(se[index]),
            "p_value": float(p_values[index]),
            "holm_adjusted_p_value": float(p_adj),
            "ci_lower_95": float(beta[index] - 1.96 * se[index]),
            "ci_upper_95": float(beta[index] + 1.96 * se[index]),
        })

    # Joint robust Wald test for all treatment interactions.
    b = beta[interaction_indices]
    v = covariance[np.ix_(interaction_indices, interaction_indices)]
    joint_stat = float(b @ np.linalg.pinv(v) @ b)
    joint_df = len(interaction_indices)
    joint_p = float(chi2.sf(joint_stat, joint_df))

    subgroup_effects = {}
    specs = {
        "recency_band": pd.cut(data["recency"], [-np.inf, 4, 8, np.inf],
                               labels=["1-4", "5-8", "9-12"]),
        "history_band": pd.qcut(data["history"].rank(method="first"), 4,
                                labels=["Q1", "Q2", "Q3", "Q4"]),
        "newbie": data["newbie"].map({0: "Returning", 1: "New"}),
        "channel": data["channel"].astype(str),
        "history_segment": data["history_segment"].astype(str),
    }
    for dimension, labels in specs.items():
        subgroup_effects[dimension] = {}
        for label in sorted(pd.Series(labels).dropna().unique(), key=str):
            mask = np.asarray(labels == label)
            treated = y[mask & (treatment == 1)]
            control = y[mask & (treatment == 0)]
            if len(treated) < 2 or len(control) < 2:
                continue
            diff = float(treated.mean() - control.mean())
            va, vb = treated.var(ddof=1), control.var(ddof=1)
            se_diff = float(np.sqrt(va / len(treated) + vb / len(control)))
            denom = ((va / len(treated)) ** 2 / (len(treated) - 1)
                     + (vb / len(control)) ** 2 / (len(control) - 1))
            dof = ((va / len(treated) + vb / len(control)) ** 2 / denom
                   if denom > 0 else 1)
            critical = float(student_t.ppf(0.975, dof))
            subgroup_effects[dimension][str(label)] = {
                "n": int(mask.sum()), "treated_n": int(len(treated)),
                "control_n": int(len(control)), "spend_difference": diff,
                "welch_ci_lower": float(diff - critical * se_diff),
                "welch_ci_upper": float(diff + critical * se_diff),
                "interpretation": "Descriptive randomized subgroup contrast; exploratory, not a personalized targeting rule.",
            }

    result = {
        "design": {
            "n": int(len(data)), "outcome": "spend",
            "treatment": "pooled Mens/Womens email assignment",
            "features": list(FEATURES),
            "model": "OLS with treatment-by-feature interactions; HC3 sandwich covariance",
            "multiple_testing": "Holm correction across all individual treatment interaction terms",
        },
        "joint_interaction_test": {
            "wald_chi_square": joint_stat, "degrees_of_freedom": joint_df,
            "p_value": joint_p,
            "interpretation": "Tests whether all included treatment interactions are jointly zero in this linear specification.",
        },
        "interaction_terms": interaction_rows,
        "subgroup_randomized_contrasts": subgroup_effects,
        "limitations": [
            "Spend is zero-inflated and heavy-tailed; HC3 protects standard errors against heteroskedasticity but does not make the linear conditional-mean model correctly specified.",
            "Interaction and subgroup analyses are exploratory; multiplicity correction does not eliminate researcher degrees of freedom.",
            "A significant interaction does not establish useful out-of-sample ranking or policy value.",
            "No individual treatment effect is observed; subgroup contrasts estimate average effects within groups.",
        ],
    }
    if artifact_path is not None:
        path = Path(artifact_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result
