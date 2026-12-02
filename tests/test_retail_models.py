import numpy as np
import pandas as pd

from causal_ai.retail_features import RETAIL_FEATURES
from causal_ai.retail_models import fit_retail_models


DEVELOPMENT_DATES = [
    "2010-06-01",
    "2010-08-30",
    "2010-11-28",
    "2011-02-26",
    "2011-05-27",
]


def _cohort(n, seed, snapshot_date, churn_shift=0.0):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({
        feature: rng.gamma(2.0, 2.0, size=n)
        for feature in RETAIL_FEATURES
    })
    data["recency_days"] = rng.uniform(0, 180, size=n)
    probability = np.clip(
        0.12 + 0.68 * (data["recency_days"] / 180) + churn_shift,
        0.03,
        0.95,
    )
    churn = (rng.random(n) < probability).astype(int)
    revenue = np.where(churn == 0, rng.gamma(2.0, 55.0, size=n), 0.0)
    revenue[rng.random(n) < 0.025] = -rng.uniform(1.0, 80.0, size=(rng.random(n) < 0.025).sum())
    data["customer_id"] = [f"{seed}-{i}" for i in range(n)]
    data["snapshot_date"] = pd.Timestamp(snapshot_date)
    data["churn_90d"] = churn
    data["repeat_purchase_90d"] = 1 - churn
    data["future_net_revenue_90d"] = revenue
    return data


def test_rolling_origin_pipeline_calibrates_and_keeps_final_holdout_out_of_fitting():
    development = {
        date: _cohort(180, 100 + index, date, churn_shift=index * 0.01)
        for index, date in enumerate(DEVELOPMENT_DATES)
    }
    final_test = _cohort(220, 777, "2011-09-01", churn_shift=0.05)
    scoring_columns = ["customer_id", "snapshot_date", *RETAIL_FEATURES]
    scoring = final_test[scoring_columns].copy()

    scores, report = fit_retail_models(
        development,
        final_test,
        scoring,
        seed=17,
        feature_days=180,
        label_days=90,
    )
    evaluation = report["temporal_evaluation"]
    rolling = evaluation["rolling_origin_validation"]

    assert rolling["fold_count"] == 4
    assert rolling["folds"][0]["training_snapshots"] == ["2010-06-01"]
    assert rolling["folds"][-1]["training_snapshots"] == DEVELOPMENT_DATES[:-1]
    assert evaluation["final_holdout_snapshot"] == "2011-09-01"
    assert evaluation["test_cohort_n"] == 220
    assert report["scoring_model"]["final_holdout_used_for_fitting"] is False
    assert evaluation["retention_calibrator_fit_rows"] > 0
    assert evaluation["test_retention_metrics"]["brier_score"] >= 0
    assert evaluation["test_expected_revenue_metrics"]["mae"] >= 0
    assert set(evaluation["baseline_checks"]) >= {
        "retention_brier_beats_development_prevalence",
        "retention_brier_beats_recency_baseline",
        "retention_probability_calibration_gap_within_10pp",
        "expected_revenue_beats_historical_run_rate_baseline",
        "expected_revenue_beats_zero_baseline",
    }
    assert len(scores) == len(scoring)
    assert scores["probability_of_churn_90d"].between(0, 1).all()
    assert np.isfinite(scores["predicted_net_revenue_90d"]).all()
    assert "future_net_revenue_90d" not in scores.columns


def test_rolling_origin_rejects_development_labels_that_overlap_final_holdout():
    development = {
        date: _cohort(120, 200 + index, date)
        for index, date in enumerate(DEVELOPMENT_DATES)
    }
    development["2011-05-27"] = _cohort(120, 299, "2011-06-15")
    final_test = _cohort(140, 333, "2011-09-01")
    scoring = final_test[["customer_id", "snapshot_date", *RETAIL_FEATURES]].copy()

    try:
        fit_retail_models(development, final_test, scoring, label_days=90)
    except ValueError as exc:
        assert "mature before the final holdout" in str(exc)
    else:
        raise AssertionError("Expected an overlapping development outcome window to be rejected")
