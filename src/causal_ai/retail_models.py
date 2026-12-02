"""Rolling-origin, calibrated retention and direct customer revenue forecasting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .retail_features import RETAIL_FEATURES, RETAIL_REVENUE_FEATURES


CLASSIFIER_CANDIDATES = (
    "recency_logistic",
    "regularized_logistic",
    "hist_gradient_boosting",
)
REVENUE_CANDIDATES = (
    "zero_baseline",
    "mean_baseline",
    "median_baseline",
    "historical_run_rate",
    "segment_median_baseline",
    "segment_adjusted_run_rate",
    "hist_gradient_boosting_absolute",
    "hist_gradient_boosting_squared",
)


def _matrix(frame: pd.DataFrame, columns=None) -> pd.DataFrame:
    selected = RETAIL_FEATURES if columns is None else list(columns)
    values = frame[selected].apply(pd.to_numeric, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)


def _revenue_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    return _matrix(frame, RETAIL_REVENUE_FEATURES)


def _classifier_features(name: str) -> list[str]:
    if name == "recency_logistic":
        return ["recency_days"]
    if name in {"regularized_logistic", "hist_gradient_boosting"}:
        return RETAIL_FEATURES
    raise ValueError(f"Unknown retention model: {name}")


def _classifier(name: str, seed: int):
    """Use unweighted classifiers so predicted risks retain prevalence meaning."""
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
    if len(y) == 0 or len(y) != len(p) or len(np.unique(y)) != 2:
        raise ValueError("Retention evaluation requires aligned rows and both classes")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Retention probabilities must be finite and in [0, 1]")
    prevalence = float(y.mean())
    top_n = max(1, int(np.ceil(len(y) * 0.10)))
    top_idx = np.argsort(-p, kind="stable")[:top_n]
    top_rate = float(y[top_idx].mean())
    bins = _calibration_bins(y, p)
    expected_calibration_error = float(sum(
        item["n"] / len(y)
        * abs(item["mean_predicted_probability"] - item["observed_inactivity_rate"])
        for item in bins
    ))
    return {
        "n": int(len(y)),
        "churn_prevalence": prevalence,
        "average_precision_baseline": prevalence,
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "expected_calibration_error": expected_calibration_error,
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "mean_predicted_churn_probability": float(p.mean()),
        "predicted_minus_observed_prevalence": float(p.mean() - prevalence),
        "top_decile_churn_rate": top_rate,
        "top_decile_lift": float(top_rate / prevalence) if prevalence > 0 else None,
        "top_decile_capture_rate": float(y[top_idx].sum() / max(1, y.sum())),
    }


def _calibration_bins(y_true, probability, bins: int = 10):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = []
    for index in range(bins):
        mask = (p >= edges[index]) & (
            p <= edges[index + 1] if index == bins - 1 else p < edges[index + 1]
        )
        if mask.any():
            result.append({
                "bin_lower": float(edges[index]),
                "bin_upper": float(edges[index + 1]),
                "n": int(mask.sum()),
                "mean_predicted_probability": float(p[mask].mean()),
                "observed_inactivity_rate": float(y[mask].mean()),
            })
    return result


def _fit_probability_calibrator(raw_probability, outcomes, method: str = "platt"):
    """Fit a calibration map using development-only predictions."""
    raw = np.asarray(raw_probability, dtype=float)
    y = np.asarray(outcomes, dtype=int)
    if len(raw) != len(y) or len(raw) == 0 or len(np.unique(y)) != 2:
        raise ValueError("Probability calibration requires aligned predictions and both classes")
    if method == "identity":
        return None
    clipped = np.clip(raw, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped))
    if method == "prior_logit_shift":
        target_prevalence = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
        lower, upper = -20.0, 20.0
        for _ in range(80):
            offset = (lower + upper) / 2.0
            fitted_mean = float(
                (1.0 / (1.0 + np.exp(-np.clip(logits + offset, -35.0, 35.0)))).mean()
            )
            if fitted_mean < target_prevalence:
                lower = offset
            else:
                upper = offset
        return {"offset": float((lower + upper) / 2.0)}
    if method != "platt":
        raise ValueError(f"Unknown calibration method: {method}")
    calibrator = LogisticRegression(C=1.0, max_iter=1000, random_state=0)
    calibrator.fit(logits.reshape(-1, 1), y)
    return calibrator


def _apply_probability_calibrator(calibrator, raw_probability, method: str = "platt"):
    raw = np.clip(np.asarray(raw_probability, dtype=float), 1e-6, 1 - 1e-6)
    if method == "identity" or calibrator is None:
        return raw
    logits = np.log(raw / (1 - raw))
    if method == "prior_logit_shift":
        offset = float(calibrator["offset"])
        return 1.0 / (1.0 + np.exp(-np.clip(logits + offset, -35.0, 35.0)))
    if method == "platt":
        return calibrator.predict_proba(logits.reshape(-1, 1))[:, 1]
    raise ValueError(f"Unknown calibration method: {method}")


def _forward_chained_calibration_selection(outcomes_by_fold, probabilities_by_fold, fold_reports):
    """Choose calibration from earlier-fold fits evaluated only on later folds."""
    methods = ("identity", "prior_logit_shift", "platt")
    fold_results = {method: [] for method in methods}
    for validation_index in range(1, len(outcomes_by_fold)):
        train_y = np.concatenate(outcomes_by_fold[:validation_index])
        train_p = np.concatenate(probabilities_by_fold[:validation_index])
        validation_y = np.asarray(outcomes_by_fold[validation_index], dtype=int)
        validation_p = np.asarray(probabilities_by_fold[validation_index], dtype=float)
        if len(np.unique(train_y)) != 2:
            continue
        for method in methods:
            fitted = _fit_probability_calibrator(train_p, train_y, method=method)
            calibrated = _apply_probability_calibrator(fitted, validation_p, method=method)
            metrics = _classification_metrics(validation_y, calibrated)
            fold_results[method].append({
                "validation_snapshot": fold_reports[validation_index]["validation_snapshot"],
                **metrics,
            })

    summaries = {}
    for method, rows in fold_results.items():
        if rows:
            summaries[method] = {
                "folds": rows,
                "mean_fold_brier_score": float(np.mean([row["brier_score"] for row in rows])),
                "mean_fold_log_loss": float(np.mean([row["log_loss"] for row in rows])),
                "mean_absolute_prevalence_gap": float(np.mean([
                    abs(row["predicted_minus_observed_prevalence"]) for row in rows
                ])),
                "validation_fold_count": int(len(rows)),
                "validation_rows": int(sum(row["n"] for row in rows)),
            }
    if not summaries:
        return {
            "selected_method": "identity",
            "selection_metric": "no eligible earlier-fold calibration evaluation; use raw probabilities",
            "candidates": {},
        }
    priority = {"identity": 0, "prior_logit_shift": 1, "platt": 2}
    selected = min(
        summaries,
        key=lambda method: (
            summaries[method]["mean_fold_brier_score"],
            summaries[method]["mean_fold_log_loss"],
            priority[method],
        ),
    )
    return {
        "selected_method": selected,
        "selection_metric": "lowest mean forward-chained development Brier score, then log loss",
        "candidates": summaries,
    }


def _constant_probability_baseline(y_true, probability: float) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = float(np.clip(probability, 0.0, 1.0))
    predictions = np.repeat(p, len(y))
    return {
        "baseline": "development_prevalence_constant_probability",
        "predicted_churn_probability": p,
        "average_precision": float(y.mean()),
        "roc_auc": 0.5,
        "brier_score": float(brier_score_loss(y, predictions)),
        "log_loss": float(log_loss(y, predictions, labels=[0, 1])),
    }


def _regression_metrics(y_true, prediction):
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(prediction, dtype=float)
    if len(actual) == 0 or len(actual) != len(pred):
        raise ValueError("Revenue evaluation requires non-empty aligned arrays")
    if not (np.isfinite(actual).all() and np.isfinite(pred).all()):
        raise ValueError("Revenue values and predictions must be finite")
    errors = np.abs(actual - pred)
    denominator = float(np.abs(actual).sum())
    return {
        "n": int(len(actual)),
        "mae": float(mean_absolute_error(actual, pred)),
        "rmse": float(np.sqrt(mean_squared_error(actual, pred))),
        "wape": float(errors.sum() / denominator) if denominator > 0 else None,
        "mean_actual": float(actual.mean()),
        "mean_predicted": float(pred.mean()),
        "bias": float(pred.mean() - actual.mean()),
    }


def _activity_segments(frame: pd.DataFrame) -> pd.Series:
    orders = pd.to_numeric(frame["orders_180d"], errors="coerce").fillna(0).to_numpy(float)
    recency = pd.to_numeric(frame["recency_days"], errors="coerce").fillna(360).to_numpy(float)
    recency_band = np.select(
        [recency <= 30, recency <= 90, recency <= 180],
        ["active_0_30d", "warm_31_90d", "lapsed_91_180d"],
        default="inactive_180d_plus",
    )
    order_band = np.select(
        [orders <= 0, orders <= 2, orders <= 5],
        ["no_orders", "low_frequency", "medium_frequency"],
        default="high_frequency",
    )
    return pd.Series(
        [f"{recency_band[i]}__{order_band[i]}" for i in range(len(frame))],
        index=frame.index,
        dtype="string",
    )


def _segment_stat_prediction(train, evaluation, statistic: str, shrinkage: float = 30.0):
    y = train["future_net_revenue_90d"].to_numpy(dtype=float)
    global_value = float(np.median(y) if statistic == "median" else np.mean(y))
    keys = _activity_segments(train)
    stats = pd.DataFrame({"segment": keys.to_numpy(), "target": y}).groupby("segment")["target"].agg(
        statistic=statistic, count="size"
    )
    weights = stats["count"] / (stats["count"] + float(shrinkage))
    smoothed = weights * stats["statistic"] + (1.0 - weights) * global_value
    evaluation_keys = _activity_segments(evaluation)
    return evaluation_keys.map(smoothed).fillna(global_value).to_numpy(dtype=float)


def _segment_adjusted_run_rate_prediction(train, evaluation, feature_days, label_days, shrinkage: float = 30.0):
    scale = float(label_days) / float(feature_days)
    train_run_rate = _revenue_matrix(train)["net_revenue_180d"].to_numpy(dtype=float) * scale
    residual = train["future_net_revenue_90d"].to_numpy(dtype=float) - train_run_rate
    global_residual = float(np.median(residual))
    stats = pd.DataFrame({
        "segment": _activity_segments(train).to_numpy(),
        "residual": residual,
    }).groupby("segment")["residual"].agg(median="median", count="size")
    weights = stats["count"] / (stats["count"] + float(shrinkage))
    adjustment = weights * stats["median"] + (1.0 - weights) * global_residual
    evaluation_run_rate = _revenue_matrix(evaluation)["net_revenue_180d"].to_numpy(dtype=float) * scale
    evaluation_adjustment = _activity_segments(evaluation).map(adjustment).fillna(global_residual).to_numpy(dtype=float)
    return evaluation_run_rate + evaluation_adjustment


def _revenue_target_distribution(actual):
    values = np.asarray(actual, dtype=float)
    positive = values[values > 0]
    positive_total = float(positive.sum())
    top_count = max(1, int(np.ceil(len(positive) * 0.01))) if len(positive) else 0
    top_share = (
        float(np.sort(positive)[-top_count:].sum() / positive_total)
        if positive_total > 0 else None
    )
    return {
        "n": int(len(values)),
        "zero_share": float(np.mean(values == 0)),
        "positive_share": float(np.mean(values > 0)),
        "negative_share": float(np.mean(values < 0)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "top_one_percent_positive_revenue_share": top_share,
    }


def _revenue_segment_error_summary(frame, actual, prediction):
    data = pd.DataFrame({
        "segment": _activity_segments(frame).to_numpy(),
        "actual": np.asarray(actual, dtype=float),
        "prediction": np.asarray(prediction, dtype=float),
    })
    rows = []
    for segment, group in data.groupby("segment", sort=True):
        metrics = _regression_metrics(group["actual"], group["prediction"])
        rows.append({
            "activity_segment": str(segment),
            "positive_target_share": float((group["actual"] > 0).mean()),
            "zero_target_share": float((group["actual"] == 0).mean()),
            **metrics,
        })
    return rows


def _new_revenue_model(name: str, seed: int):
    if name == "hist_gradient_boosting_absolute":
        return HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.05,
            max_iter=140,
            max_leaf_nodes=7,
            min_samples_leaf=60,
            l2_regularization=5.0,
            random_state=seed + 101,
        )
    if name == "hist_gradient_boosting_squared":
        return HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.03,
            max_iter=120,
            max_leaf_nodes=7,
            min_samples_leaf=60,
            l2_regularization=10.0,
            random_state=seed + 202,
        )
    raise ValueError(f"Unknown fitted revenue model: {name}")


def _predict_revenue_candidate(
    name: str,
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    seed: int,
    feature_days: int,
    label_days: int,
):
    y_train = train["future_net_revenue_90d"].to_numpy(dtype=float)
    if name == "zero_baseline":
        return np.zeros(len(evaluation), dtype=float), None
    if name == "mean_baseline":
        return np.repeat(float(y_train.mean()), len(evaluation)), None
    if name == "median_baseline":
        return np.repeat(float(np.median(y_train)), len(evaluation)), None
    if name == "historical_run_rate":
        history = _revenue_matrix(evaluation)["net_revenue_180d"].to_numpy(dtype=float)
        return history * (float(label_days) / float(feature_days)), None
    if name == "segment_median_baseline":
        return _segment_stat_prediction(train, evaluation, "median"), None
    if name == "segment_adjusted_run_rate":
        return _segment_adjusted_run_rate_prediction(
            train, evaluation, feature_days, label_days
        ), None
    model = _new_revenue_model(name, seed)
    model.fit(_revenue_matrix(train), y_train)
    predictions = np.asarray(model.predict(_revenue_matrix(evaluation)), dtype=float)
    return np.nan_to_num(predictions, nan=0.0, posinf=0.0, neginf=0.0), model


def _fit_linear_revenue_calibrator(raw_prediction, outcomes):
    raw = np.asarray(raw_prediction, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    if len(raw) != len(y) or len(raw) < 30 or float(np.std(raw)) < 1e-8:
        return None
    calibrator = LinearRegression()
    calibrator.fit(raw.reshape(-1, 1), y)
    return calibrator


def _matured_training_dates(origin_dates, validation_date, label_days):
    cutoff = pd.Timestamp(validation_date)
    return [
        date for date in origin_dates
        if pd.Timestamp(date) + pd.Timedelta(value=int(label_days), unit="D") <= cutoff
    ]


def fit_retail_models(
    development_cohorts: dict[str, pd.DataFrame],
    final_test: pd.DataFrame,
    scoring_frame: pd.DataFrame,
    seed: int = 42,
    feature_days: int = 180,
    label_days: int = 90,
):
    """Run expanding-window validation, calibrate on OOF development scores, test once.

    Development origins must be separated by at least the outcome horizon. For
    each validation origin, only earlier cohorts whose labels have fully matured
    by that origin are eligible for training. The later final holdout is never
    used for model selection, calibration, or scoring-model fitting.
    """
    if feature_days <= 0 or label_days <= 0:
        raise ValueError("Feature and label windows must be positive")
    origin_dates = sorted(pd.Timestamp(date).strftime("%Y-%m-%d") for date in development_cohorts)
    if len(origin_dates) < 3:
        raise ValueError("At least three development origins are required for rolling evaluation")
    if len(set(origin_dates)) != len(origin_dates):
        raise ValueError("Development origins must be unique")
    final_date = pd.Timestamp(final_test["snapshot_date"].iloc[0]).normalize()
    if any(pd.Timestamp(date) + pd.Timedelta(value=int(label_days), unit="D") > final_date for date in origin_dates):
        raise ValueError("A development label horizon is not mature before the final holdout")
    if not (final_test["snapshot_date"].nunique() == 1 and scoring_frame["snapshot_date"].nunique() == 1):
        raise ValueError("Final test and scoring frames must each represent one snapshot date")

    required = set(RETAIL_FEATURES) | set(RETAIL_REVENUE_FEATURES) | {
        "churn_90d", "repeat_purchase_90d", "future_net_revenue_90d"
    }
    for date, frame in development_cohorts.items():
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"Development cohort {date} is missing columns: {missing}")
        if frame.empty or frame["churn_90d"].nunique() != 2:
            raise ValueError(f"Development cohort {date} must contain both inactivity classes")
    missing_test = sorted(required.difference(final_test.columns))
    if missing_test:
        raise ValueError(f"Final holdout is missing columns: {missing_test}")
    score_missing = sorted((set(RETAIL_FEATURES) | set(RETAIL_REVENUE_FEATURES) | {"customer_id", "snapshot_date"}).difference(scoring_frame.columns))
    if score_missing:
        raise ValueError(f"Scoring frame is missing columns: {score_missing}")
    if final_test.empty or final_test["churn_90d"].nunique() != 2:
        raise ValueError("Final holdout must be non-empty and contain both inactivity classes")

    # Each rolling fold produces genuinely out-of-origin predictions.
    classifier_oof = {
        name: {"outcomes": [], "probabilities": [], "folds": []}
        for name in CLASSIFIER_CANDIDATES
    }
    revenue_oof = {
        name: {"outcomes": [], "predictions": [], "folds": []}
        for name in REVENUE_CANDIDATES
    }
    fold_reports = []

    for validation_index in range(1, len(origin_dates)):
        validation_date = origin_dates[validation_index]
        training_dates = _matured_training_dates(
            origin_dates[:validation_index], validation_date, label_days
        )
        if not training_dates:
            continue
        train = pd.concat(
            [development_cohorts[date] for date in training_dates],
            ignore_index=True,
        )
        validation = development_cohorts[validation_date]
        y_train = train["churn_90d"].to_numpy(dtype=int)
        y_validation = validation["churn_90d"].to_numpy(dtype=int)
        if len(np.unique(y_train)) != 2 or len(np.unique(y_validation)) != 2:
            raise ValueError(f"Both inactivity classes are required in fold {validation_date}")

        fold_report = {
            "validation_snapshot": validation_date,
            "training_snapshots": training_dates,
            "training_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "retention_candidates": {},
            "revenue_candidates": {},
        }
        for name in CLASSIFIER_CANDIDATES:
            columns = _classifier_features(name)
            model = _classifier(name, seed)
            model.fit(_matrix(train, columns), y_train)
            probability = model.predict_proba(_matrix(validation, columns))[:, 1]
            metrics = _classification_metrics(y_validation, probability)
            classifier_oof[name]["outcomes"].append(y_validation)
            classifier_oof[name]["probabilities"].append(probability)
            classifier_oof[name]["folds"].append({
                "validation_snapshot": validation_date,
                **metrics,
            })
            fold_report["retention_candidates"][name] = metrics

        y_validation_revenue = validation["future_net_revenue_90d"].to_numpy(dtype=float)
        for name in REVENUE_CANDIDATES:
            prediction, _ = _predict_revenue_candidate(
                name, train, validation, seed, feature_days, label_days
            )
            metrics = _regression_metrics(y_validation_revenue, prediction)
            revenue_oof[name]["outcomes"].append(y_validation_revenue)
            revenue_oof[name]["predictions"].append(prediction)
            revenue_oof[name]["folds"].append({
                "validation_snapshot": validation_date,
                **metrics,
            })
            fold_report["revenue_candidates"][name] = metrics
        fold_report["revenue_target_distribution"] = _revenue_target_distribution(
            y_validation_revenue
        )
        fold_reports.append(fold_report)

    if len(fold_reports) < 2:
        raise ValueError("At least two valid rolling-origin validation folds are required")

    retention_validation_summary = {}
    for name, values in classifier_oof.items():
        folds = values["folds"]
        if not folds:
            continue
        retention_validation_summary[name] = {
            "folds": folds,
            "mean_fold_average_precision": float(np.mean([item["average_precision"] for item in folds])),
            "mean_fold_brier_score": float(np.mean([item["brier_score"] for item in folds])),
            "mean_fold_roc_auc": float(np.mean([item["roc_auc"] for item in folds])),
            "validation_rows": int(sum(item["n"] for item in folds)),
        }
    selected_retention_name = max(
        retention_validation_summary,
        key=lambda name: (
            retention_validation_summary[name]["mean_fold_average_precision"],
            -retention_validation_summary[name]["mean_fold_brier_score"],
        ),
    )

    revenue_validation_summary = {}
    for name, values in revenue_oof.items():
        folds = values["folds"]
        if not folds:
            continue
        revenue_validation_summary[name] = {
            "folds": folds,
            "mean_fold_mae": float(np.mean([item["mae"] for item in folds])),
            "mean_fold_rmse": float(np.mean([item["rmse"] for item in folds])),
            "mean_fold_wape": float(np.nanmean([
                item["wape"] if item["wape"] is not None else np.nan for item in folds
            ])),
            "mean_fold_bias": float(np.mean([item["bias"] for item in folds])),
            "validation_rows": int(sum(item["n"] for item in folds)),
        }
    selected_revenue_name = min(
        revenue_validation_summary,
        key=lambda name: (
            revenue_validation_summary[name]["mean_fold_mae"],
            REVENUE_CANDIDATES.index(name),
        ),
    )

    # Compare calibration methods using forward-chained development folds. Each
    # validation fold is calibrated only by predictions from earlier folds.
    selected_oof = classifier_oof[selected_retention_name]
    selected_oof_y = np.concatenate(selected_oof["outcomes"])
    selected_oof_p = np.concatenate(selected_oof["probabilities"])
    retention_calibration_selection = _forward_chained_calibration_selection(
        selected_oof["outcomes"], selected_oof["probabilities"], selected_oof["folds"]
    )
    retention_calibration_method = retention_calibration_selection["selected_method"]
    retention_calibrator = _fit_probability_calibrator(
        selected_oof_p, selected_oof_y, method=retention_calibration_method
    )

    recency_oof = classifier_oof["recency_logistic"]
    recency_oof_y = np.concatenate(recency_oof["outcomes"])
    recency_oof_p = np.concatenate(recency_oof["probabilities"])
    recency_calibration_selection = _forward_chained_calibration_selection(
        recency_oof["outcomes"], recency_oof["probabilities"], recency_oof["folds"]
    )
    recency_calibration_method = recency_calibration_selection["selected_method"]
    recency_calibrator = _fit_probability_calibrator(
        recency_oof_p, recency_oof_y, method=recency_calibration_method
    )

    # Final development set contains only snapshots whose labels matured before
    # the final holdout date. The final holdout never enters any fitted object.
    mature_final_dates = _matured_training_dates(
        origin_dates, final_date, label_days
    )
    if len(mature_final_dates) != len(origin_dates):
        raise ValueError("All configured development origins must mature before final holdout")
    development = pd.concat(
        [development_cohorts[date] for date in mature_final_dates],
        ignore_index=True,
    )
    development_y = development["churn_90d"].to_numpy(dtype=int)
    development_prevalence = float(development_y.mean())

    selected_columns = _classifier_features(selected_retention_name)
    final_retention_model = _classifier(selected_retention_name, seed)
    final_retention_model.fit(_matrix(development, selected_columns), development_y)
    final_test_raw_probability = final_retention_model.predict_proba(
        _matrix(final_test, selected_columns)
    )[:, 1]
    final_test_probability = _apply_probability_calibrator(
        retention_calibrator, final_test_raw_probability, method=retention_calibration_method
    )

    final_recency_model = _classifier("recency_logistic", seed)
    final_recency_model.fit(_matrix(development, ["recency_days"]), development_y)
    final_recency_raw = final_recency_model.predict_proba(
        _matrix(final_test, ["recency_days"])
    )[:, 1]
    final_recency_probability = _apply_probability_calibrator(
        recency_calibrator, final_recency_raw, method=recency_calibration_method
    )

    y_test = final_test["churn_90d"].to_numpy(dtype=int)
    retention_raw_metrics = _classification_metrics(y_test, final_test_raw_probability)
    retention_test_metrics = _classification_metrics(y_test, final_test_probability)
    recency_test_metrics = _classification_metrics(y_test, final_recency_probability)
    prior_baseline_metrics = _constant_probability_baseline(y_test, development_prevalence)
    selected_oof_calibrated = _apply_probability_calibrator(
        retention_calibrator, selected_oof_p, method=retention_calibration_method
    )
    selected_oof_calibration_metrics = _classification_metrics(
        selected_oof_y, selected_oof_calibrated
    )

    # Directly forecast signed customer net revenue for all customers. This
    # avoids multiplying an inactivity probability by an unstable conditional
    # positive-revenue estimate and retains negative return-only outcomes.
    revenue_values = revenue_oof[selected_revenue_name]
    revenue_oof_y = np.concatenate(revenue_values["outcomes"])
    revenue_oof_prediction = np.concatenate(revenue_values["predictions"])
    revenue_calibrator = None
    if selected_revenue_name.startswith("hist_gradient_boosting_"):
        revenue_calibrator = _fit_linear_revenue_calibrator(
            revenue_oof_prediction, revenue_oof_y
        )

    final_test_revenue_raw, final_revenue_model = _predict_revenue_candidate(
        selected_revenue_name,
        development,
        final_test,
        seed,
        feature_days,
        label_days,
    )
    scoring_revenue_raw, scoring_revenue_model = _predict_revenue_candidate(
        selected_revenue_name,
        development,
        scoring_frame,
        seed,
        feature_days,
        label_days,
    )
    if revenue_calibrator is not None:
        final_test_revenue = revenue_calibrator.predict(
            final_test_revenue_raw.reshape(-1, 1)
        )
        scoring_revenue = revenue_calibrator.predict(
            scoring_revenue_raw.reshape(-1, 1)
        )
        revenue_calibration_report = {
            "method": "linear calibration fitted on selected model rolling-origin OOF forecasts",
            "slope": float(revenue_calibrator.coef_[0]),
            "intercept": float(revenue_calibrator.intercept_),
            "fit_rows": int(len(revenue_oof_y)),
        }
    else:
        final_test_revenue = final_test_revenue_raw
        scoring_revenue = scoring_revenue_raw
        revenue_calibration_report = {
            "method": "not applied; selected model is a simple baseline",
            "slope": None,
            "intercept": None,
            "fit_rows": int(len(revenue_oof_y)),
        }

    actual_test_revenue = final_test["future_net_revenue_90d"].to_numpy(dtype=float)
    revenue_test_raw_metrics = _regression_metrics(actual_test_revenue, final_test_revenue_raw)
    revenue_test_metrics = _regression_metrics(actual_test_revenue, final_test_revenue)
    mean_baseline_prediction = np.repeat(
        float(development["future_net_revenue_90d"].mean()), len(final_test)
    )
    median_baseline_prediction = np.repeat(
        float(development["future_net_revenue_90d"].median()), len(final_test)
    )
    zero_baseline_prediction = np.zeros(len(final_test), dtype=float)
    run_rate_baseline_prediction = (
        _matrix(final_test)["net_revenue_180d"].to_numpy(dtype=float)
        * (float(label_days) / float(feature_days))
    )
    mean_baseline_metrics = _regression_metrics(actual_test_revenue, mean_baseline_prediction)
    median_baseline_metrics = _regression_metrics(actual_test_revenue, median_baseline_prediction)
    zero_baseline_metrics = _regression_metrics(actual_test_revenue, zero_baseline_prediction)
    run_rate_baseline_metrics = _regression_metrics(actual_test_revenue, run_rate_baseline_prediction)
    segment_median_prediction, _ = _predict_revenue_candidate(
        "segment_median_baseline", development, final_test, seed, feature_days, label_days
    )
    segment_adjusted_run_rate_prediction, _ = _predict_revenue_candidate(
        "segment_adjusted_run_rate", development, final_test, seed, feature_days, label_days
    )
    segment_median_metrics = _regression_metrics(actual_test_revenue, segment_median_prediction)
    segment_adjusted_run_rate_metrics = _regression_metrics(
        actual_test_revenue, segment_adjusted_run_rate_prediction
    )

    # Final customer scores use development data only; no final-holdout labels.
    scoring_columns = _classifier_features(selected_retention_name)
    score_raw_probability = final_retention_model.predict_proba(
        _matrix(scoring_frame, scoring_columns)
    )[:, 1]
    score_probability = _apply_probability_calibrator(
        retention_calibrator, score_raw_probability, method=retention_calibration_method
    )
    scores = scoring_frame[["customer_id", "snapshot_date"]].copy()
    scores["probability_of_churn_90d"] = score_probability
    scores["probability_of_repeat_purchase_90d"] = 1.0 - score_probability
    scores["predicted_net_revenue_90d"] = np.asarray(scoring_revenue, dtype=float)
    # Compatibility alias: this is a direct all-customer net-revenue forecast,
    # not a conditional value among repeat purchasers.
    scores["predicted_unconditional_revenue_90d"] = scores["predicted_net_revenue_90d"]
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
            retention_test_metrics["average_precision"] > retention_test_metrics["churn_prevalence"]
        ),
        "retention_average_precision_beats_recency_baseline": (
            retention_test_metrics["average_precision"] > recency_test_metrics["average_precision"]
        ),
        "retention_brier_beats_development_prevalence": (
            retention_test_metrics["brier_score"] < prior_baseline_metrics["brier_score"]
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
        "expected_revenue_beats_development_mean_baseline": (
            revenue_test_metrics["mae"] < mean_baseline_metrics["mae"]
        ),
        "expected_revenue_beats_development_median_baseline": (
            revenue_test_metrics["mae"] < median_baseline_metrics["mae"]
        ),
        "expected_revenue_beats_historical_run_rate_baseline": (
            revenue_test_metrics["mae"] < run_rate_baseline_metrics["mae"]
        ),
        "expected_revenue_beats_zero_baseline": (
            revenue_test_metrics["mae"] < zero_baseline_metrics["mae"]
        ),
    }

    final_holdout_revenue_diagnostics = {
        "used_for_model_selection_or_calibration": False,
        "target_distribution": _revenue_target_distribution(actual_test_revenue),
        "activity_segment_errors_for_selected_forecast": _revenue_segment_error_summary(
            final_test, actual_test_revenue, final_test_revenue
        ),
        "segment_median_baseline_metrics": segment_median_metrics,
        "segment_adjusted_run_rate_baseline_metrics": segment_adjusted_run_rate_metrics,
        "interpretation": (
            "Descriptive post-selection holdout diagnosis only; not used to select features, "
            "models, segment definitions or calibration."
        ),
    }

    report = {
        "temporal_evaluation": {
            "evaluation_design": (
                "Expanding-window rolling-origin validation with non-overlapping 90-day label "
                "horizons. Each validation fold trains only on earlier snapshots whose labels "
                "were fully observed by that fold's origin. The final later holdout is evaluated "
                "once and excluded from selection, calibration and scoring-model fitting."
            ),
            "rolling_origin_validation": {
                "fold_count": int(len(fold_reports)),
                "folds": fold_reports,
                "retention_candidate_summary": retention_validation_summary,
                "revenue_candidate_summary": revenue_validation_summary,
                "selected_retention_model": selected_retention_name,
                "selected_revenue_model": selected_revenue_name,
                "retention_calibrator_fit_rows": int(len(selected_oof_y)),
                "retention_calibrator_method": retention_calibration_method,
                "retention_calibration_selection": retention_calibration_selection,
                "recency_calibration_selection": recency_calibration_selection,
                "retention_oof_calibration_metrics_in_fit_sample": selected_oof_calibration_metrics,
                "retention_oof_metrics_warning": (
                    "The pooled OOF metric above is in-sample with respect to the final calibrator; "
                    "forward-chained candidate results are the calibration-selection evidence."
                ),
            },
            "selected_retention_model": selected_retention_name,
            "retention_model_selection_metric": "mean fold average precision across expanding-window validation origins; mean Brier is tie-breaker",
            "validation_candidates": retention_validation_summary,
            "selected_revenue_model": selected_revenue_name,
            "revenue_model_selection_metric": "mean fold MAE across expanding-window validation origins",
            "revenue_validation_candidates": revenue_validation_summary,
            "final_holdout_snapshot": str(final_date.date()),
            "test_cohort_n": int(len(final_test)),
            "test_retention_raw_metrics": retention_raw_metrics,
            "test_retention_metrics": retention_test_metrics,
            "test_prior_baseline_metrics": prior_baseline_metrics,
            "test_recency_baseline_metrics": recency_test_metrics,
            "test_retention_calibration_bins": _calibration_bins(y_test, final_test_probability),
            "test_revenue_raw_metrics": revenue_test_raw_metrics,
            "test_expected_revenue_metrics": revenue_test_metrics,
            "test_mean_baseline_revenue_metrics": mean_baseline_metrics,
            "test_median_baseline_revenue_metrics": median_baseline_metrics,
            "test_zero_baseline_revenue_metrics": zero_baseline_metrics,
            "test_historical_run_rate_baseline_revenue_metrics": run_rate_baseline_metrics,
            "test_segment_median_baseline_revenue_metrics": segment_median_metrics,
            "test_segment_adjusted_run_rate_baseline_revenue_metrics": segment_adjusted_run_rate_metrics,
            "revenue_calibration": revenue_calibration_report,
            "final_holdout_revenue_diagnostics": final_holdout_revenue_diagnostics,
            "test_forecast_mae_improvement_vs_mean_baseline": float(mean_baseline_metrics["mae"] - revenue_test_metrics["mae"]),
            "test_forecast_mae_improvement_vs_median_baseline": float(median_baseline_metrics["mae"] - revenue_test_metrics["mae"]),
            "test_forecast_mae_improvement_vs_run_rate_baseline": float(run_rate_baseline_metrics["mae"] - revenue_test_metrics["mae"]),
            "test_forecast_mae_improvement_vs_zero_baseline": float(zero_baseline_metrics["mae"] - revenue_test_metrics["mae"]),
            "baseline_checks": benchmark_checks,
            "recommendations_pass_predictive_benchmarks": bool(all(benchmark_checks.values())),
            "feature_count": int(len(RETAIL_FEATURES)),
            "feature_columns": list(RETAIL_FEATURES),
            "revenue_feature_count": int(len(RETAIL_REVENUE_FEATURES)),
            "revenue_feature_columns": list(RETAIL_REVENUE_FEATURES),
            "outcome_definition": (
                "churn_90d=1 when a customer with prior history makes no positive-net "
                "purchase in the following 90 days. Revenue target is signed customer net "
                "revenue over the same 90-day horizon, including return-only outcomes."
            ),
            "probability_note": (
                "Calibration method selection uses forward-chained development OOF folds: "
                "each calibration map is trained on earlier OOF folds and evaluated on a later "
                "development fold. The final calibrator, when selected, is refit on development "
                "OOF predictions only; the final holdout is excluded."
            ),
            "revenue_target_note": (
                "The primary revenue forecast directly predicts signed 90-day net revenue for "
                "all customers. Customer-level segment baselines and short-window momentum/"
                "forecast-seasonality features are evaluated on rolling-origin folds before "
                "the existing regularized tree candidates."
            ),
        },
        "scoring_model": {
            "retention_model": selected_retention_name,
            "retention_calibrator": retention_calibration_method,
            "revenue_model": selected_revenue_name,
            "revenue_calibrator": revenue_calibration_report["method"],
            "development_snapshots": mature_final_dates,
            "final_holdout_used_for_fitting": False,
        },
    }
    return scores, report
