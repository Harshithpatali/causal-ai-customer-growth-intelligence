"""Out-of-fold uplift ranking diagnostics for randomized Hillstrom data.

All predictions used to calculate AUUC/Qini are generated out-of-fold within
training or validation partitions. The sealed historical test partition is
never loaded here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .data import FEATURES
from .profit_pipeline import (
    LEARNERS,
    MODEL_CONFIGS,
    _fit_candidate_learners,
    _predict_policy_inputs,
)

TREATMENT_PROPENSITY = 2.0 / 3.0


def _treatment_vector(frame: pd.DataFrame) -> np.ndarray:
    return (frame["segment"] != "No E-Mail").astype(int).to_numpy()


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """Portable trapezoidal integration for cumulative gain curves."""
    return float(np.sum((y[1:] + y[:-1]) * 0.5 * np.diff(x)))


def _sample_curve(x: np.ndarray, *curves: np.ndarray, max_points: int = 101):
    """Downsample report-only curve coordinates while preserving endpoints."""
    if max_points < 2:
        raise ValueError("max_points must be at least 2")
    indices = np.unique(np.linspace(0, len(x) - 1, num=min(max_points, len(x)), dtype=int))
    return (x[indices], *(curve[indices] for curve in curves))


def _rank_auc(scores: np.ndarray, treatment: np.ndarray, outcome: np.ndarray,
              propensity: float) -> dict:
    """Compute AUUC and Qini from an inverse-propensity cumulative gain curve.

    Sorting the randomized-trial pseudo-outcome T*Y/e - (1-T)*Y/(1-e)
    by an OOF uplift score estimates incremental outcome from targeting each
    prefix of the population.
    """
    scores = np.asarray(scores, dtype=float)
    treatment = np.asarray(treatment, dtype=int)
    outcome = np.asarray(outcome, dtype=float)
    n = len(scores)
    if n == 0 or not (len(treatment) == n and len(outcome) == n):
        raise ValueError("Ranking inputs must be non-empty and aligned")
    if not (np.isfinite(scores).all() and np.isfinite(outcome).all()):
        raise ValueError("Ranking inputs must be finite")
    if not 0 < propensity < 1 or not np.isin(treatment, [0, 1]).all():
        raise ValueError("Invalid randomized propensity or treatment vector")
    if treatment.sum() == 0 or treatment.sum() == n:
        raise ValueError("Ranking sample must include both randomized arms")

    order = np.argsort(-scores, kind="mergesort")
    a, y = treatment[order], outcome[order]
    pseudo_uplift = a * y / propensity - (1 - a) * y / (1 - propensity)
    cumulative_gain = np.concatenate(([0.0], np.cumsum(pseudo_uplift) / n))
    x = np.concatenate(([0.0], np.arange(1, n + 1, dtype=float) / n))

    overall_ate = float(pseudo_uplift.mean())
    random_gain = x * overall_ate
    qini_curve = cumulative_gain - random_gain
    auuc = _trapezoid(cumulative_gain, x)
    qini_area = _trapezoid(qini_curve, x)
    random_auuc = float(overall_ate / 2.0)
    report_x, report_gain, report_qini = _sample_curve(x, cumulative_gain, qini_curve)
    return {
        "auuc": float(auuc),
        "qini": float(qini_area),
        "overall_randomized_ate_ipw": overall_ate,
        "random_policy_auuc_reference": random_auuc,
        "auuc_above_random_reference": float(auuc - random_auuc),
        "curve_full_resolution_points": int(len(x)),
        "curve_report_points": int(len(report_x)),
        "curve_sampling": "at most 101 evenly spaced points; areas integrated on full-resolution curves",
        "population_fraction": report_x.tolist(),
        "cumulative_incremental_gain_curve": report_gain.tolist(),
        "qini_curve": report_qini.tolist(),
    }


def _uplift_deciles(scores, treatment, outcome, propensity):
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    n = len(order)
    rows = []
    for decile in range(10):
        lo = int(np.floor(decile*n/10))
        hi = int(np.floor((decile+1)*n/10))
        idx = order[lo:hi]
        a, y = treatment[idx], outcome[idx]
        nt, nc = int(a.sum()), int((1-a).sum())
        uplift = float(y[a==1].mean()-y[a==0].mean()) if nt and nc else None
        rows.append({
            "decile": decile+1, "rank_order": "highest_uplift_first",
            "customers": int(len(idx)), "treated": nt, "control": nc,
            "observed_spend_uplift": uplift,
            "treated_mean_spend": float(y[a==1].mean()) if nt else None,
            "control_mean_spend": float(y[a==0].mean()) if nc else None,
        })
    return rows


def _rank_stability(score_a, score_b, contact_fraction=0.2):
    a, b = np.asarray(score_a), np.asarray(score_b)
    if len(a) != len(b):
        raise ValueError("Seed score arrays must align")
    ra = pd.Series(a).rank(method="average").to_numpy()
    rb = pd.Series(b).rank(method="average").to_numpy()
    corr = float(np.corrcoef(ra, rb)[0, 1]) if np.std(ra) and np.std(rb) else 0.0
    k = max(1, int(np.ceil(len(a)*contact_fraction)))
    top_a = set(np.argsort(-a, kind="stable")[:k])
    top_b = set(np.argsort(-b, kind="stable")[:k])
    union = top_a | top_b
    return {"spearman_rank_correlation": corr, "top_k": k,
            "top_k_jaccard": len(top_a & top_b)/len(union) if union else 1.0}


def _baseline_scores(frame):
    return {
        "recency_first": -frame["recency"].astype(float).to_numpy(),
        "historical_spend_first": frame["history"].astype(float).to_numpy(),
    }


def _oof_scores(frame, model_config, seed, n_estimators, folds=3):
    x = frame[FEATURES]
    a = _treatment_vector(frame)
    split = list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(x, a))
    scores = {name: np.full(len(frame), np.nan) for name in LEARNERS}
    for fold_id, (fit_idx, hold_idx) in enumerate(split):
        models = _fit_candidate_learners(
            frame.iloc[fit_idx].copy(), seed+fold_id*100, n_estimators, model_config
        )
        pred = _predict_policy_inputs(models, frame.iloc[hold_idx].copy())
        for name in LEARNERS:
            scores[name][hold_idx] = pred[name][0]
    if any(not np.isfinite(value).all() for value in scores.values()):
        raise RuntimeError("OOF uplift score generation left missing values")
    return scores


def _oof_scores_one_seed(frame, model_config, seed, n_estimators, folds=3):
    """Fast OOF fit for seed-stability diagnostics on validation only."""
    return _oof_scores(frame, model_config, seed, n_estimators, folds)


def run_uplift_diagnostics(train, validation, seed_list=(11,23,37,53,71),
                           n_estimators=100, folds=3):
    """OOF rankings on training and validation only; does not accept or read test data."""
    for label, frame in (("train", train), ("validation", validation)):
        required = set(FEATURES) | {"segment", "spend", "recency", "history"}
        missing = sorted(required.difference(frame.columns))
        if missing or frame[list(required)].isna().any().any():
            raise ValueError(f"{label} missing or null diagnostic inputs: {missing}")
    results = {}
    for split_index, (split_name, frame) in enumerate((
        ("train", train.reset_index(drop=True)),
        ("validation", validation.reset_index(drop=True)),
    )):
        a, y = _treatment_vector(frame), frame["spend"].astype(float).to_numpy()
        random_score = np.random.default_rng(90210 + split_index).normal(size=len(frame))
        split_result = {}
        for config in MODEL_CONFIGS:
            seed_scores = []
            seed_results = []
            # Full OOF score metrics on the primary seed; additional seeds
            # quantify rank stability on validation only.
            primary_seed = int(seed_list[0])
            primary_oof = _oof_scores(frame, config, primary_seed, n_estimators, folds)
            seed_scores.append(primary_oof)
            metric_results = {}
            for learner, score in primary_oof.items():
                metric_results[learner] = {
                    "ranking": _rank_auc(score, a, y, TREATMENT_PROPENSITY),
                    "uplift_deciles": _uplift_deciles(score, a, y, TREATMENT_PROPENSITY),
                }
            for baseline_name, baseline_score in _baseline_scores(frame).items():
                metric_results["baseline:"+baseline_name] = {
                    "ranking": _rank_auc(baseline_score, a, y, TREATMENT_PROPENSITY),
                    "uplift_deciles": _uplift_deciles(baseline_score, a, y, TREATMENT_PROPENSITY),
                }
            metric_results["baseline:random"] = {
                "ranking": _rank_auc(random_score, a, y, TREATMENT_PROPENSITY),
                "uplift_deciles": _uplift_deciles(random_score, a, y, TREATMENT_PROPENSITY),
            }
            seed_results.append({"seed": primary_seed, "results": metric_results})
            stability_seeds = list(seed_list)
            for seed in stability_seeds:
                if int(seed) == primary_seed:
                    continue
                seed_scores.append(_oof_scores_one_seed(
                    frame, config, int(seed), n_estimators, folds
                ))
            stability = {}
            for learner in LEARNERS:
                pairwise = [
                    _rank_stability(seed_scores[i][learner], seed_scores[j][learner], .2)
                    for i in range(len(seed_scores)) for j in range(i+1, len(seed_scores))
                ]
                stability[learner] = {
                    "pairwise_seed_comparisons": len(pairwise),
                    "mean_spearman_rank_correlation": (
                        float(np.mean([v["spearman_rank_correlation"] for v in pairwise]))
                        if pairwise else None
                    ),
                    "mean_top_20pct_jaccard": (
                        float(np.mean([v["top_k_jaccard"] for v in pairwise]))
                        if pairwise else None
                    ),
                }
            split_result[config["name"]] = {
                "detailed_metrics_seed": primary_seed,
                "stability_seeds": [int(v) for v in seed_list],
                "seed_results": seed_results,
                "ranking_stability": stability,
            }
        results[split_name] = split_result
    return {
        "protocol": "training_and_validation_only_oof_uplift_diagnostics",
        "train_n": int(len(train)), "validation_n": int(len(validation)),
        "test_touched": False, "seed_list": [int(v) for v in seed_list],
        "oof_folds": int(folds), "results": results,
        "metrics_note": (
            "AUUC/Qini describe ranking from out-of-fold randomized outcomes. "
            "Decile uplift is a noisy subgroup contrast, not individual-effect calibration."
        ),
    }
