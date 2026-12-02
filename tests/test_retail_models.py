import numpy as np
import pandas as pd

from causal_ai.retail_features import RETAIL_FEATURES
from causal_ai.retail_models import fit_retail_models


def _cohort(n, seed, churn_bias=0.0):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({
        feature: rng.gamma(2.0, 2.0, size=n)
        for feature in RETAIL_FEATURES
    })
    risk = 0.25 + 0.25 * (data["recency_days"] > data["recency_days"].median())
    risk = np.clip(risk + churn_bias, 0.05, 0.9)
    churn = (rng.random(n) < risk).astype(int)
    revenue = np.where(
        churn == 0,
        rng.gamma(2.0, 25.0, size=n),
        0.0,
    )
    data["customer_id"] = [str(seed * 10000 + i) for i in range(n)]
    data["snapshot_date"] = pd.Timestamp("2024-01-01")
    data["churn_90d"] = churn
    data["repeat_purchase_90d"] = 1 - churn
    data["future_net_revenue_90d"] = revenue
    return data


def test_temporal_model_pipeline_selects_on_validation_and_scores_later_customers():
    train = _cohort(400, 11)
    validation = _cohort(300, 22, churn_bias=0.05)
    test = _cohort(300, 33, churn_bias=0.10)
    scoring = _cohort(120, 44)
    scores, report = fit_retail_models(train, validation, test, scoring, seed=7)

    evaluation = report["temporal_evaluation"]
    assert evaluation["selected_retention_model"] in {
        "recency_logistic", "regularized_logistic", "hist_gradient_boosting"
    }
    assert set(evaluation["validation_candidates"]) == {
        "recency_logistic", "regularized_logistic", "hist_gradient_boosting"
    }
    assert 0 <= evaluation["test_retention_metrics"]["average_precision"] <= 1
    assert 0 <= evaluation["test_prior_baseline_metrics"]["brier_score"] <= 1
    assert 0 <= evaluation["test_recency_baseline_metrics"]["roc_auc"] <= 1
    assert isinstance(evaluation["baseline_checks"], dict)
    assert "expected_revenue_beats_historical_run_rate_baseline" in evaluation["baseline_checks"]
    assert "expected_revenue_beats_zero_baseline" in evaluation["baseline_checks"]
    assert "retention_probability_calibration_gap_within_10pp" in evaluation["baseline_checks"]
    assert "retention_brier_beats_recency_baseline" in evaluation["baseline_checks"]
    assert evaluation["test_cohort_n"] == 300
    assert len(scores) == 120
    assert scores["probability_of_churn_90d"].between(0, 1).all()
    assert (scores["predicted_revenue_if_repeat_90d"] >= 0).all()
    assert np.allclose(
        scores["predicted_unconditional_revenue_90d"],
        scores["probability_of_repeat_purchase_90d"] * scores["predicted_revenue_if_repeat_90d"],
    )
    assert evaluation["positive_revenue_model"] in {
        "conditional_mean_baseline",
        "conditional_median_baseline",
        "hist_gradient_boosting",
        "hist_gradient_boosting_log1p",
    }
    assert "conditional_median_baseline" in evaluation["test_conditional_revenue_candidate_metrics"]
