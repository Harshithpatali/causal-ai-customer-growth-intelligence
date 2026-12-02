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


def _rank_auc(scores: np.ndarray, treatment: np.ndarray, outcome: np.ndarray,
              propensity: float) -> dict:
    """Compute normalized cumulative uplift AUUC and Qini on one OOF sample."""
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
    order = np.argsort(-scores, kind="mergesort")
    a, y = treatment[order], outcome[order]
    treat_total = max(int(a.sum()), 1)
    control_total = max(int((1-a).sum()), 1)
    cumulative_treat = np.cumsum(a * y / propensity)
    cumulative_control = np.cumsum((1-a) * y / (1-propensity))
    k = np.arange(1, n+1, dtype=float)
    treated_fraction = np.cumsum(a) / k
    control_fraction = 1.0 - treated_fraction
    # Inverse-propensity cumulative response-per-contact lift.
    treated_mean = cumulative_treat / np.maximum(np.cumsum(a), 1)
    control_mean = cumulative_control / np.maximum(np.cumsum(1-a), 1)
    uplift_curve = treated_mean - control_mean
    uplift_curve[np.cumsum(a) == 0] = 0.0
    uplift_curve[np.cumsum(1-a) == 0] = 0.0

    # Random-policy reference at each population fraction is the overall ATE.
    overall_ate = (
        (a*y).sum()/max(a.sum(),1) - ((1-a)*y).sum()/max((1-a).sum(),1)
    )
    x = k / n
    auuc = float(np.trapezoid(uplift_curve, x))
    random_area = float(overall_ate * x[-1])
    qini_curve = cumulative_treat - (np.cumsum(a)/n) * (y[a==1].sum()/propensity if a.sum() else 0)
    qini_area = float(np.trapezoid(qini_curve / n, x))
    return {
        "auuc": auuc,
        "qini": qini_area,
        "overall_randomized_ate": float(overall_ate),
        "random_policy_auuc_reference": random_area,
        "auuc_above_random_reference": float(auuc-random_area),
        "population_fraction": x.tolist(),
        "uplift_curve": uplift_curve.tolist(),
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
        if nt == 0 or nc == 0:
            uplift = None
        else:
            uplift = float(y[a==1].mean()-y[a==0].mean())
        rows.append({
            "decile": decile+1,
            "rank_order": "highest_uplift_first",
            "customers": int(len(idx)),
            "treated": nt,
            "control": nc,
            "observed_spend_uplift": uplift,
            "treated_mean_spend": float(y[a==1].mean()) if nt else None,
            "control_mean_spend": float(y[a==0].mean()) if nc else None,
        })
    return rows


def _rank_stability(score_a, score_b, contact_fraction=0.2):
    """Spearman rank correlation and top-k Jaccard overlap across seeds."""
    a, b = np.asarray(score_a), np.asarray(score_b)
    if len(a) != len(b):
        raise ValueError("Seed score arrays must align")
    ra = pd.Series(a).rank(method="average").to_numpy()
    rb = pd.Series(b).rank(method="average").to_numpy()
    corr = float(np.corrcoef(ra,rb)[0,1]) if np.std(ra) and np.std(rb) else 0.0
    k = max(1,int(np.ceil(len(a)*contact_fraction)))
    top_a, top_b = set(np.argsort(-a,kind="stable")[:k]), set(np.argsort(-b,kind="stable")[:k])
    union = top_a | top_b
    jaccard = len(top_a & top_b)/len(union) if union else 1.0
    return {"spearman_rank_correlation":corr,"top_k":k,"top_k_jaccard":float(jaccard)}


def _baseline_scores(frame):
    """Simple non-causal ranking baselines; direction is fixed before outcome evaluation."""
    return {
        "recency_first": -frame["recency"].astype(float).to_numpy(),
        "historical_spend_first": frame["history"].astype(float).to_numpy(),
        "random": None,
    }


def _oof_scores(frame, model_config, seed, n_estimators, folds=3):
    x = frame[FEATURES]
    a = _treatment_vector(frame)
    split = list(StratifiedKFold(n_splits=folds,shuffle=True,random_state=seed).split(x,a))
    scores = {name:np.full(len(frame),np.nan) for name in LEARNERS}
    for fold_id,(fit_idx,hold_idx) in enumerate(split):
        models = _fit_candidate_learners(
            frame.iloc[fit_idx].copy(),seed+fold_id*100, n_estimators,model_config
        )
        pred = _predict_policy_inputs(models,frame.iloc[hold_idx].copy())
        for name in LEARNERS:
            scores[name][hold_idx] = pred[name][0]
    if any(not np.isfinite(v).all() for v in scores.values()):
        raise RuntimeError("OOF uplift score generation left missing values")
    return scores


def run_uplift_diagnostics(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    seed_list=(11, 23, 37, 53, 71),
    n_estimators=100,
    folds=3,
) -> dict:
    """Compute OOF ranking diagnostics on train and validation only.

    OOF folds produce the rankings. Learner/config selection is not performed
    here; results are diagnostic and cannot authorize production promotion.
    """
    for label, frame in (("train",train),("validation",validation)):
        required = set(FEATURES)|{"segment","spend","recency","history"}
        missing=sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"{label} is missing columns: {missing}")
        if frame[list(required)].isna().any().any():
            raise ValueError(f"{label} contains missing diagnostic inputs")
    results={}
    baseline_rng=np.random.default_rng(90210)
    for split_name, frame in (("train",train.reset_index(drop=True)),
                              ("validation",validation.reset_index(drop=True))):
        a,y=_treatment_vector(frame),frame["spend"].astype(float).to_numpy()
        split_results={}
        for config in MODEL_CONFIGS:
            seed_results=[]
            score_by_seed=[]
            for seed in seed_list:
                oof=_oof_scores(frame,config,seed,n_estimators,folds)
                score_by_seed.append(oof)
                learner_result={}
                for learner,score in oof.items():
                    learner_result[learner]={
                        "ranking":_rank_auc(score,a,y,TREATMENT_PROPENSITY),
                        "uplift_deciles":_uplift_deciles(score,a,y,TREATMENT_PROPENSITY),
                    }
                baselines=_baseline_scores(frame)
                baselines["random"]=baseline_rng.normal(size=len(frame))
                for name,score in baselines.items():
                    learner_result["baseline:"+name]={
                        "ranking":_rank_auc(score,a,y,TREATMENT_PROPENSITY),
                        "uplift_deciles":_uplift_deciles(score,a,y,TREATMENT_PROPENSITY),
                    }
                seed_results.append({"seed":int(seed),"results":learner_result})
            stability={}
            for learner in LEARNERS:
                correlations=[]
                jaccards=[]
                for left in range(len(score_by_seed)):
                    for right in range(left+1,len(score_by_seed)):
                        item=_rank_stability(score_by_seed[left][learner],
                                             score_by_seed[right][learner],0.2)
                        correlations.append(item["spearman_rank_correlation"])
                        jaccards.append(item["top_k_jaccard"])
                stability[learner]={
                    "pairwise_seed_comparisons":len(correlations),
                    "mean_spearman_rank_correlation":float(np.mean(correlations)),
                    "mean_top_20pct_jaccard":float(np.mean(jaccards)),
                }
            split_results[config["name"]]={"seed_results":seed_results,"ranking_stability":stability}
        results[split_name]=split_results
    return {
        "protocol":"training_and_validation_only_oof_uplift_diagnostics",
        "train_n":len(train),
        "validation_n":len(validation),
        "test_touched":False,
        "seed_list":[int(s) for s in seed_list],
        "oof_folds":int(folds),
        "metrics_note":"AUUC and Qini are descriptive ranking diagnostics derived from randomized arm outcomes; decile differences are noisy subgroup summaries, not individual treatment-effect calibration.",
        "results":results,
    }
