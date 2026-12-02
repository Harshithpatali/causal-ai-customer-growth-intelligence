"""Temporal retention and conditional-value modelling for retail customers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor

from .retail_features import RETAIL_FEATURES


def _matrix(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame[RETAIL_FEATURES].apply(pd.to_numeric, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)


def _classifier(name: str, seed: int):
    if name == "regularized_logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.2,
                class_weight="balanced",
                max_iter=1200,
                random_state=seed,
            ),
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=180,
            max_leaf_nodes=15,
            min_samples_leaf=25,
            l2_regularization=2.0,
            class_weight="balanced",
            random_state=seed,
        )
    raise ValueError(f"Unknown retention model: {name}")


def _classification_metrics(y_true, probability):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    if len(np.unique(y)) != 2:
        raise ValueError("Retention evaluation needs both churn classes")
    prevalence = float(y.mean())
    top_n = max(1, int(np.ceil(len(y) * 0.10)))
    top_idx = np.argsort(-p, kind="stable")[:top_n]
    top_rate = float(y[top_idx].mean())
    return {
        "n": int(len(y)),
        "churn_prevalence": prevalence,
        "average_precision_baseline": prevalence,
        "average_precision_lift_vs_prevalence": (
            float(average_precision_score(y, p) / prevalence) if prevalence > 0 else None
        ),
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "top_decile_churn_rate": top_rate,
        "top_decile_lift": float(top_rate / prevalence) if prevalence > 0 else None,
        "top_decile_capture_rate": float(y[top_idx].sum() / max(1, y.sum())),
    }


def _regression_metrics(y_true, prediction):
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(prediction, dtype=float)
    absolute_error = np.abs(actual - pred)
    denominator = float(np.abs(actual).sum())
    return {
        "n": int(len(actual)),
        "mae": float(mean_absolute_error(actual, pred)),
        "rmse": float(np.sqrt(mean_squared_error(actual, pred))),
        "wape": float(absolute_error.sum() / denominator) if denominator > 0 else None,
        "mean_actual": float(actual.mean()),
        "mean_predicted": float(pred.mean()),
    }


def fit_retail_models(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    scoring_frame: pd.DataFrame,
    seed: int = 42,
):
    """Select retention model on validation, evaluate once on later test, then refit.

    The conditional revenue model estimates revenue among customers who do
    repurchase. Expected revenue is repeat probability times conditional value.
    """
    required = set(RETAIL_FEATURES) | {
        "churn_90d", "repeat_purchase_90d", "future_net_revenue_90d"
    }
    for name, frame in (("train", train), ("validation", validation), ("test", test)):
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"{name} cohort is missing columns: {missing}")
        if frame.empty or frame["churn_90d"].nunique() != 2:
            raise ValueError(f"{name} cohort must be non-empty and contain both churn classes")

    x_train, x_validation, x_test = map(_matrix, (train, validation, test))
    y_train = train["churn_90d"].to_numpy(dtype=int)
    y_validation = validation["churn_90d"].to_numpy(dtype=int)
    y_test = test["churn_90d"].to_numpy(dtype=int)

    candidate_results = {}
    for name in ("regularized_logistic", "hist_gradient_boosting"):
        model = _classifier(name, seed)
        model.fit(x_train, y_train)
        validation_probability = model.predict_proba(x_validation)[:, 1]
        candidate_results[name] = _classification_metrics(
            y_validation, validation_probability
        )
    selected_name = max(
        candidate_results,
        key=lambda key: (
            candidate_results[key]["average_precision"],
            -candidate_results[key]["brier_score"],
        ),
    )

    development_x = pd.concat([x_train, x_validation], ignore_index=True)
    development_y = np.concatenate([y_train, y_validation])
    test_model = _classifier(selected_name, seed)
    test_model.fit(development_x, development_y)
    test_churn_probability = test_model.predict_proba(x_test)[:, 1]
    retention_test_metrics = _classification_metrics(y_test, test_churn_probability)

    def fit_value_model(frame):
        positive = frame["future_net_revenue_90d"].to_numpy(dtype=float) > 0
        positive_x = _matrix(frame.loc[positive])
        positive_y = frame.loc[positive, "future_net_revenue_90d"].to_numpy(dtype=float)
        if len(positive_y) == 0:
            fallback = DummyRegressor(strategy="constant", constant=0.0)
            fallback.fit(_matrix(frame), np.zeros(len(frame), dtype=float))
            return fallback, "zero_conditional_revenue_fallback", 0
        if len(positive_y) < 30:
            fallback = DummyRegressor(strategy="mean")
            fallback.fit(positive_x, positive_y)
            return fallback, "positive_revenue_mean_fallback", int(len(positive_y))
        model = HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.05,
            max_iter=180,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=seed + 101,
        )
        model.fit(positive_x, positive_y)
        return model, "positive_future_revenue_conditional", int(len(positive_y))

    development = pd.concat([train, validation], ignore_index=True)
    value_model, value_target, positive_train_n = fit_value_model(development)
    test_positive = test["future_net_revenue_90d"].to_numpy(dtype=float) > 0
    if value_target == "positive_future_revenue_conditional":
        conditional_test_prediction = np.maximum(
            0.0, value_model.predict(x_test)
        )
        conditional_metrics = (
            _regression_metrics(
                test.loc[test_positive, "future_net_revenue_90d"],
                conditional_test_prediction[test_positive],
            )
            if test_positive.any() else None
        )
    else:
        conditional_test_prediction = np.maximum(0.0, value_model.predict(x_test))
        conditional_metrics = (
            _regression_metrics(
                test.loc[test_positive, "future_net_revenue_90d"],
                conditional_test_prediction[test_positive],
            )
            if test_positive.any() else None
        )

    expected_test_revenue = (
        (1.0 - test_churn_probability) * conditional_test_prediction
    )
    baseline_revenue = np.repeat(
        float(development["future_net_revenue_90d"].mean()), len(test)
    )
    expected_revenue_metrics = _regression_metrics(
        test["future_net_revenue_90d"], expected_test_revenue
    )
    baseline_revenue_metrics = _regression_metrics(
        test["future_net_revenue_90d"], baseline_revenue
    )

    full_history = pd.concat([train, validation, test], ignore_index=True)
    full_x = _matrix(full_history)
    full_y = full_history["churn_90d"].to_numpy(dtype=int)
    scoring_model = _classifier(selected_name, seed)
    scoring_model.fit(full_x, full_y)
    scoring_value_model, scoring_value_target, positive_full_n = fit_value_model(full_history)

    x_scoring = _matrix(scoring_frame)
    churn_probability = scoring_model.predict_proba(x_scoring)[:, 1]
    if scoring_value_target == "positive_future_revenue_conditional":
        revenue_if_repeat = np.maximum(0.0, scoring_value_model.predict(x_scoring))
    else:
        revenue_if_repeat = np.maximum(0.0, scoring_value_model.predict(x_scoring))

    scores = scoring_frame[["customer_id", "snapshot_date"]].copy()
    scores["probability_of_churn_90d"] = churn_probability
    scores["probability_of_repeat_purchase_90d"] = 1.0 - churn_probability
    scores["predicted_revenue_if_repeat_90d"] = revenue_if_repeat
    scores["predicted_unconditional_revenue_90d"] = (
        (1.0 - churn_probability) * revenue_if_repeat
    )
    scores["recency_days"] = scoring_frame["recency_days"].to_numpy()
    scores["orders_180d"] = scoring_frame["orders_180d"].to_numpy()
    scores["net_revenue_180d"] = scoring_frame["net_revenue_180d"].to_numpy()
    scores["orders_all_time"] = scoring_frame["orders_all_time"].to_numpy()
    scores["net_revenue_all_time"] = scoring_frame["net_revenue_all_time"].to_numpy()
    scores["customer_age_days"] = scoring_frame["customer_age_days"].to_numpy()

    report = {
        "temporal_evaluation": {
            "retention_model_selection_metric": "validation average precision for 90-day no-purchase label",
            "selected_retention_model": selected_name,
            "validation_candidates": candidate_results,
            "test_retention_metrics": retention_test_metrics,
            "positive_revenue_model": value_target,
            "positive_revenue_training_rows": int(positive_train_n),
            "positive_revenue_test_rows": int(test_positive.sum()),
            "test_conditional_revenue_metrics": conditional_metrics,
            "test_expected_revenue_metrics": expected_revenue_metrics,
            "test_mean_baseline_revenue_metrics": baseline_revenue_metrics,
            "test_forecast_mae_improvement_vs_mean_baseline": float(
                baseline_revenue_metrics["mae"] - expected_revenue_metrics["mae"]
            ),
            "test_cohort_n": int(len(test)),
            "feature_count": int(len(RETAIL_FEATURES)),
            "feature_columns": list(RETAIL_FEATURES),
            "outcome_definition": (
                "churn_90d=1 when a customer with prior history makes no positive-net "
                "purchase in the following 90 days; this is a behavioural inactivity label, "
                "not contractual subscription churn."
            ),
            "evaluation_design": (
                "Chronological point-in-time snapshots. Retention candidate selection uses "
                "the validation snapshot; final reported metrics use the later untouched "
                "test snapshot. Customers may recur across snapshots as in a real temporal scoring process."
            ),
        },
        "scoring_model": {
            "retention_model": selected_name,
            "conditional_revenue_model": scoring_value_target,
            "positive_revenue_training_rows": int(positive_full_n),
            "training_snapshots": 3,
        },
    }
    return scores, report
