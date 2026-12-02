"""Bootstrap ranking stability for all uplift learners on a fixed holdout.

This is a model-refit sensitivity analysis, not a confidence interval for CATE.
Training resamples preserve randomized-arm counts; the holdout is never resampled
or used to fit any model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from .benchmarking import _fit_binary_learners, _rank_consensus, _top_fraction_policy
from .crossfit_policy import _fit_r_learner
from .data import FEATURES


def _stratified_bootstrap(train: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    parts = []
    for _, group in train.groupby("segment", sort=True):
        positions = rng.integers(0, len(group), len(group))
        parts.append(group.iloc[positions])
    return pd.concat(parts, ignore_index=True)


def run_rank_stability(
    df: pd.DataFrame,
    test_size: float = 0.25,
    seed: int = 42,
    n_bootstrap: int = 25,
    n_estimators: int = 40,
    contact_fraction: float = 2 / 3,
    artifact_path: str | Path | None = None,
) -> dict:
    """Refit T/S/X/R learners on stratified bootstrap samples and compare ranks."""
    from .benchmarking import _check_frame

    _check_frame(df)
    if n_bootstrap < 10:
        raise ValueError("Use at least 10 bootstrap refits")
    if n_estimators < 20:
        raise ValueError("Use at least 20 trees per ExtraTrees model")
    if not 0 < contact_fraction <= 1:
        raise ValueError("contact_fraction must be in (0, 1]")

    data = df.reset_index(drop=True).copy()
    train_idx, holdout_idx = train_test_split(
        np.arange(len(data)), test_size=test_size, random_state=seed,
        stratify=data["segment"],
    )
    train, holdout = data.iloc[train_idx].copy(), data.iloc[holdout_idx].copy()
    point_scores, _, _ = _fit_binary_learners(
        train, holdout, seed, n_estimators=n_estimators
    )
    point_scores["R-learner"] = _fit_r_learner(
        train, holdout, seed + 50, n_estimators
    )
    point_scores["Consensus rank ensemble"] = _rank_consensus({
        name: point_scores[name]
        for name in ("T-learner", "S-learner", "X-learner", "R-learner")
    })

    learners = tuple(point_scores)
    score_draws = {name: [] for name in learners}
    rng = np.random.default_rng(seed + 9100)
    for draw in range(n_bootstrap):
        sampled = _stratified_bootstrap(train, rng)
        scores, _, _ = _fit_binary_learners(
            sampled, holdout, seed + 1000 + draw * 17,
            n_estimators=n_estimators,
        )
        scores["R-learner"] = _fit_r_learner(
            sampled, holdout, seed + 1001 + draw * 17, n_estimators
        )
        scores["Consensus rank ensemble"] = _rank_consensus({
            name: scores[name]
            for name in ("T-learner", "S-learner", "X-learner", "R-learner")
        })
        for name in learners:
            score_draws[name].append(np.asarray(scores[name], dtype=float))

    summaries = {}
    for name in learners:
        point = np.asarray(point_scores[name], dtype=float)
        draws = np.asarray(score_draws[name], dtype=float)
        point_top = set(np.argsort(-point, kind="stable")[
            :int(np.ceil(len(point) * contact_fraction))
        ])
        correlations, jaccards = [], []
        selection = np.zeros(len(point), dtype=float)
        for draw_scores in draws:
            corr = spearmanr(point, draw_scores).statistic
            if np.isfinite(corr):
                correlations.append(float(corr))
            chosen = np.argsort(-draw_scores, kind="stable")[
                :int(np.ceil(len(point) * contact_fraction))
            ]
            chosen_set = set(chosen)
            selection[chosen] += 1
            union = len(point_top | chosen_set)
            jaccards.append(len(point_top & chosen_set) / union if union else 1.0)
        selection /= n_bootstrap
        summaries[name] = {
            "mean_spearman_vs_point_ranking": float(np.mean(correlations)),
            "spearman_p10": float(np.quantile(correlations, 0.10)),
            "spearman_p90": float(np.quantile(correlations, 0.90)),
            "mean_top_budget_jaccard": float(np.mean(jaccards)),
            "jaccard_p10": float(np.quantile(jaccards, 0.10)),
            "jaccard_p90": float(np.quantile(jaccards, 0.90)),
            "selected_customer_mean_frequency": float(selection[list(point_top)].mean()),
            "top_budget_selection_frequency_p10": float(np.quantile(selection[list(point_top)], 0.10)),
            "top_budget_selection_frequency_median": float(np.median(selection[list(point_top)])),
            "bootstrap_positive_score_share_mean": float(np.mean(draws > 0)),
        }

    result = {
        "design": {
            "n": int(len(data)), "n_train": int(len(train)),
            "n_holdout": int(len(holdout)), "seed": int(seed),
            "n_bootstrap_refits": int(n_bootstrap),
            "n_estimators_per_model": int(n_estimators),
            "contact_fraction": float(contact_fraction),
            "bootstrap": "stratified within randomized arm; fixed untouched holdout",
        },
        "learners": summaries,
        "interpretation": (
            "Refit stability measures sensitivity of model-implied rankings to "
            "training resampling. It is not CATE calibration, individual-effect "
            "uncertainty, or external validation."
        ),
    }
    if artifact_path is not None:
        path = Path(artifact_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result
