"""Temporal retention and conditional-value modelling with explicit baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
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

from .retail_features import RETAIL_FEATURES


def _matrix(frame: pd.DataFrame, columns=None) -> pd.DataFrame:
    selected = RETAIL_FEATURES if columns is None else list(columns)
    values = frame[selected].apply(pd.to_numeric, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)


def _classifier_features(name: str) -> list[str]:
    if name == "recency_logistic":
        return ["recency_days"]
    if name in {"regularized_logistic", "hist_gradient_boosting"}:
        return RETAIL_FEATURES
    raise ValueError(f"Unknown retention model: {name}")


def _classifier(name: str, seed: int):
    """Return an unweighted probability model; scores remain prevalence-aware."""
    if name in {"regularized_logistic", "recency_logistic"}:
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.2,
                class_weight=None,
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
            class_weight=None,
            random_state=seed,
        )
    raise ValueError(f"Unknown retention model: {name}")


def _classification_metrics(y_true, probability):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    if len(np.unique(y)) != 2:
        raise ValueError("Retention evaluation needs both churn classes")
    if len(y) != len(p) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Retention probabilities must be finite, aligned and in [0, 1]")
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
        "mean_predicted_churn_probability": float(p.mean()),
        "predicted_minus_observed_prevalence": float(p.mean() - prevalence),
        "top_decile_churn_rate": top_rate,
        "top_decile_lift": float(top_rate / prevalence) if prevalence > 0 else None,
        "top_decile_capture_rate": float(y[top_idx].sum() / max(1, y.sum())),
    }


def _constant_probability_baseline(y_true, probability: float) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = float(np.clip(probability, 0.0, 1.0))
    prevalence = float(y.mean())
    return {
        "baseline": "development_prevalence_constant_probability",
        "predicted_churn_probability": p,
        "average_precision": prevalence,
        "roc_auc": 0.5,
        "brier_score": float(brier_score_loss(y, np.repeat(p, len(y)))),
    }


def _regression_metrics(y_true, prediction):
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(prediction, dtype=float)
    if len(actual) == 0 or len(actual) != len(pred):
        raise ValueError("Regression evaluation requires non-empty aligned arrays")
    if not (np.isfinite(actual).all() and np.isfinite(pred).all()):
        raise ValueError("Regression values and predictions must be finite")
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


def _candidate_value_models(positive_rows: int) -> list[str]:
    names = ["conditional_mean_baseline", "conditional_median_baseline"]
    if positive_rows >= 30:
        names.extend(["hist_gradient_boosting", "hist_gradient_boosting_log1p"])
    return names


def _fit_value_model(frame: pd.DataFrame, name: str, seed: int):
    positive = frame["future_net_revenue_90d"].to_numpy(dtype=float) > 0
    positive_x = _matrix(frame.loc[positive])
    positive_y = frame.loc[positive, "future_net_revenue_90d"].to_numpy(dtype=float)
    if len(positive_y) == 0:
        model = DummyRegressor(strategy="constant", constant=0.0)
        model.fit(_matrix(frame), np.zeros(len(frame), dtype=float))
        return model, 0

    if name == "conditional_mean_baseline":
        model = DummyRegressor(strategy="mean")
    elif name == "conditional_median_baseline":
        model = DummyRegressor(strategy="median")
    elif name == "hist_gradient_boosting":
        model = HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.05,
            max_iter=180,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=seed + 101,
        )
    elif name == "hist_gradient_boosting_log1p":
        regressor = HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.05,
            max_iter=180,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=seed + 202,
        )
        model = TransformedTargetRegressor(
            regressor=regressor,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=False,
        )
    else:
        raise ValueError(f"Unknown conditional revenue model: {name}")
    model.fit(positive_x, positive_y)
    return model, int(len(positive_y))


def _nonnegative_prediction(model, features: pd.DataFrame) -> np.ndarray:
    prediction = np.asarray(model.predict(features), dtype=float)
    return np.maximum(
        0.0,
        np.nan_to_num(prediction, nan=0.0, posinf=0.0, neginf=0.0),
    )


def fit_retail_models(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    scoring_frame: pd.DataFrame,
    seed: int = 42,
    feature_days: int = 180,
    label_days: int = 90,
):
    """Select on validation, report on a later test, and refit for live scoring.

    Retention is benchmarked against a one-feature recency logistic model and a
    development-prevalence prior. Conditional revenue is selected against mean,
    median and transformed-gradient-boosting baselines on validation. Test data
    is not used for model selection.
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
    if feature_days <= 0 or label_days <= 0:
        raise ValueError("Feature and label windows must be positive")

    y_train = train["churn_90d"].to_numpy(dtype=int)
    y_validation = validation["churn_90d"].to_numpy(dtype=int)
    y_test = test["churn_90d"].to_numpy(dtype=int)

    # Retention candidates are fitted on train only and selected on validation.
    candidate_results = {}
    for name in ("recency_logistic", "regularized_logistic", "hist_gradient_boosting"):
        columns = _classifier_features(name)
        model = _classifier(name, seed)
        model.fit(_matrix(train, columns), y_train)
        validation_probability = model.predict_proba(_matrix(validation, columns))[:, 1]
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

    development = pd.concat([train, validation], ignore_index=True)
    development_y = np.concatenate([y_train, y_validation])
    development_prevalence = float(development_y.mean())
    test_prior_baseline = _constant_probability_baseline(
        y_test, development_prevalence
    )
    validation_prior_baseline = _constant_probability_baseline(
        y_validation, float(y_train.mean())
    )

    selected_columns = _classifier_features(selected_name)
    test_model = _classifier(selected_name, seed)
    test_model.fit(_matrix(development, selected_columns), development_y)
    test_churn_probability = test_model.predict_proba(
        _matrix(test, selected_columns)
    )[:, 1]
    retention_test_metrics = _classification_metrics(y_test, test_churn_probability)

    # Score the simple recency-only comparator on the same untouched test rows.
    recency_model = _classifier("recency_logistic", seed)
    recency_model.fit(_matrix(development, ["recency_days"]), development_y)
    recency_test_probability = recency_model.predict_proba(
        _matrix(test, ["recency_days"])
    )[:, 1]
    recency_test_metrics = _classification_metrics(y_test, recency_test_probability)

    # Select the conditional-value model on positive-revenue validation customers.
    train_positive_n = int(train["future_net_revenue_90d"].gt(0).sum())
    value_candidates = _candidate_value_models(train_positive_n)
    validation_positive = validation["future_net_revenue_90d"].to_numpy(dtype=float) > 0
    value_validation_results = {}
    if validation_positive.any():
        validation_x = _matrix(validation)
        validation_y_positive = validation.loc[
            validation_positive, "future_net_revenue_90d"
        ].to_numpy(dtype=float)
        for name in value_candidates:
            candidate, _ = _fit_value_model(train, name, seed)
            prediction = _nonnegative_prediction(candidate, validation_x)
            value_validation_results[name] = _regression_metrics(
                validation_y_positive, prediction[validation_positive]
            )
        selected_value_name = min(
            value_validation_results,
            key=lambda key: (
                value_validation_results[key]["mae"],
                value_validation_results[key]["wape"] or float("inf"),
            ),
        )
    else:
        selected_value_name = "conditional_median_baseline"
        value_validation_results["conditional_median_baseline"] = {
            "n": 0, "mae": None, "rmse": None, "wape": None,
            "mean_actual": None, "mean_predicted": None,
        }

    # Refit candidate value models on development data and evaluate once on test.
    development_value_candidates = _candidate_value_models(
        int(development["future_net_revenue_90d"].gt(0).sum())
    )
    test_positive = test["future_net_revenue_90d"].to_numpy(dtype=float) > 0
    test_value_results = {}
    development_value_models = {}
    test_x = _matrix(test)
    if test_positive.any():
        test_positive_actual = test.loc[
            test_positive, "future_net_revenue_90d"
        ].to_numpy(dtype=float)
    else:
        test_positive_actual = np.asarray([], dtype=float)

    for name in development_value_candidates:
        candidate, positive_count = _fit_value_model(development, name, seed)
        development_value_models[name] = candidate
        if test_positive.any():
            prediction = _nonnegative_prediction(candidate, test_x)
            test_value_results[name] = _regression_metrics(
                test_positive_actual, prediction[test_positive]
            )

    if selected_value_name not in development_value_models:
        selected_value_name = "conditional_median_baseline"
        selected_model, positive_development_n = _fit_value_model(
            development, selected_value_name, seed
        )
    else:
        selected_model = development_value_models[selected_value_name]
        positive_development_n = int(
            development["future_net_revenue_90d"].gt(0).sum()
        )

    conditional_test_prediction = _nonnegative_prediction(selected_model, test_x)
    conditional_metrics = (
        _regression_metrics(
            test_positive_actual,
            conditional_test_prediction[test_positive],
        )
        if test_positive.any() else None
    )

    # Convert repeat probability and conditional value to unconditional revenue.
    expected_test_revenue = (
        (1.0 - test_churn_probability) * conditional_test_prediction
    )
    test_actual_revenue = test["future_net_revenue_90d"].to_numpy(dtype=float)
    mean_baseline_prediction = np.repeat(
        float(development["future_net_revenue_90d"].mean()), len(test)
    )
    run_rate_prediction = np.maximum(
        0.0,
        _matrix(test)["net_revenue_180d"].to_numpy(dtype=float)
        * float(label_days) / float(feature_days),
    )
    zero_baseline_prediction = np.zeros(len(test), dtype=float)

    expected_revenue_metrics = _regression_metrics(
        test_actual_revenue, expected_test_revenue
    )
    mean_baseline_metrics = _regression_metrics(
        test_actual_revenue, mean_baseline_prediction
    )
    run_rate_baseline_metrics = _regression_metrics(
        test_actual_revenue, run_rate_prediction
    )
    zero_baseline_metrics = _regression_metrics(
        test_actual_revenue, zero_baseline_prediction
    )

    # The scoring models may use all completed historical labels before scoring.
    full_history = pd.concat([train, validation, test], ignore_index=True)
    full_y = full_history["churn_90d"].to_numpy(dtype=int)
    scoring_model = _classifier(selected_name, seed)
    scoring_model.fit(_matrix(full_history, selected_columns), full_y)
    scoring_value_model, scoring_positive_n = _fit_value_model(
        full_history, selected_value_name, seed
    )

    scoring_x = _matrix(scoring_frame)
    churn_probability = scoring_model.predict_proba(
        _matrix(scoring_frame, selected_columns)
    )[:, 1]
    revenue_if_repeat = _nonnegative_prediction(scoring_value_model, scoring_x)

    scores = scoring_frame[["customer_id", "snapshot_date"]].copy()
    scores["probability_of_churn_90d"] = churn_probability
    scores["probability_of_repeat_purchase_90d"] = 1.0 - churn_probability
    scores["predicted_revenue_if_repeat_90d"] = revenue_if_repeat
    scores["predicted_unconditional_revenue_90d"] = (
        (1.0 - churn_probability) * revenue_if_repeat
    )
    for column in (
        "recency_days",
        "orders_180d",
        "net_revenue_180d",
        "orders_all_time",
        "net_revenue_all_time",
        "customer_age_days",
    ):
        scores[column] = scoring_frame[column].to_numpy()

    benchmark_checks = {
        "retention_average_precision_beats_random_prevalence": (
            retention_test_metrics["average_precision"]
            > retention_test_metrics["churn_prevalence"]
        ),
        "retention_average_precision_beats_recency_baseline": (
            retention_test_metrics["average_precision"]
            > recency_test_metrics["average_precision"]
        ),
        "retention_brier_beats_development_prevalence": (
            retention_test_metrics["brier_score"] < test_prior_baseline["brier_score"]
        ),
        "retention_brier_beats_recency_baseline": (
            retention_test_metrics["brier_score"] < recency_test_metrics["brier_score"]
        ),
        "retention_probability_calibration_gap_within_10pp": (
            abs(retention_test_metrics["predicted_minus_observed_prevalence"]) <= 0.10
        ),
        "retention_top_decile_lift_above_one": (
            retention_test_metrics["top_decile_lift"] > 1.0
        ),
        "conditional_revenue_beats_median_baseline": (
            bool(
                conditional_metrics
                and "conditional_median_baseline" in test_value_results
                and conditional_metrics["mae"]
                < test_value_results["conditional_median_baseline"]["mae"]
            )
        ),
        "expected_revenue_beats_development_mean_baseline": (
            expected_revenue_metrics["mae"] < mean_baseline_metrics["mae"]
        ),
        "expected_revenue_beats_historical_run_rate_baseline": (
            expected_revenue_metrics["mae"] < run_rate_baseline_metrics["mae"]
        ),
        "expected_revenue_beats_zero_baseline": (
            expected_revenue_metrics["mae"] < zero_baseline_metrics["mae"]
        ),
    }

    report = {
        "temporal_evaluation": {
            "retention_model_selection_metric": (
                "validation average precision; Brier score is used as the tie-breaker"
            ),
            "selected_retention_model": selected_name,
            "validation_candidates": candidate_results,
            "validation_prior_baseline_metrics": validation_prior_baseline,
            "test_retention_metrics": retention_test_metrics,
            "test_prior_baseline_metrics": test_prior_baseline,
            "test_recency_baseline_metrics": recency_test_metrics,
            "test_brier_improvement_vs_development_prevalence": float(
                test_prior_baseline["brier_score"] - retention_test_metrics["brier_score"]
            ),
            "positive_revenue_model_selection_metric": (
                "validation conditional MAE among customers with positive future net revenue"
            ),
            "positive_revenue_model": selected_value_name,
            "positive_revenue_validation_candidates": value_validation_results,
            "positive_revenue_training_rows": int(positive_development_n),
            "positive_revenue_test_rows": int(test_positive.sum()),
            "test_conditional_revenue_metrics": conditional_metrics,
            "test_conditional_revenue_candidate_metrics": test_value_results,
            "test_expected_revenue_metrics": expected_revenue_metrics,
            "test_mean_baseline_revenue_metrics": mean_baseline_metrics,
            "test_historical_run_rate_baseline_revenue_metrics": run_rate_baseline_metrics,
            "test_zero_baseline_revenue_metrics": zero_baseline_metrics,
            "test_forecast_mae_improvement_vs_mean_baseline": float(
                mean_baseline_metrics["mae"] - expected_revenue_metrics["mae"]
            ),
            "test_forecast_mae_improvement_vs_run_rate_baseline": float(
                run_rate_baseline_metrics["mae"] - expected_revenue_metrics["mae"]
            ),
            "test_forecast_mae_improvement_vs_zero_baseline": float(
                zero_baseline_metrics["mae"] - expected_revenue_metrics["mae"]
            ),
            "baseline_checks": benchmark_checks,
            "recommendations_pass_predictive_benchmarks": bool(all(benchmark_checks.values())),
            "test_cohort_n": int(len(test)),
            "feature_count": int(len(RETAIL_FEATURES)),
            "feature_columns": list(RETAIL_FEATURES),
            "outcome_definition": (
                "churn_90d=1 when a customer with prior history makes no positive-net "
                "purchase in the following 90 days; this is a behavioural inactivity label, "
                "not contractual subscription churn."
            ),
            "evaluation_design": (
                "Chronological point-in-time snapshots. Retention candidate selection and "
                "conditional-revenue candidate selection use the validation snapshot; final "
                "reported metrics use the later untouched test snapshot. Customers may recur "
                "across snapshots as in a real temporal scoring process."
            ),
            "probability_note": (
                "Unweighted classifiers are used so probability estimates are not deliberately "
                "distorted by class balancing. Brier score is compared with a constant "
                "development-prevalence prior."
            ),
            "historical_run_rate_baseline_definition": (
                "max(0, net_revenue_180d × label_days / feature_days)"
            ),
        },
        "scoring_model": {
            "retention_model": selected_name,
            "conditional_revenue_model": selected_value_name,
            "positive_revenue_training_rows": int(scoring_positive_n),
            "training_snapshots": 3,
        },
    }
    return scores, report
