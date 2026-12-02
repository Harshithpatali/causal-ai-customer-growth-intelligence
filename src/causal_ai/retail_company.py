"""Company-specific customer contribution modelling from costed retail transactions."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COMPANY_TRANSACTION_REQUIRED = (
    "customer_id", "order_id", "order_line_id", "order_timestamp", "product_id",
    "quantity", "net_revenue", "cogs", "fulfilment_cost", "payment_fee",
    "service_cost", "refund_handling_cost", "currency",
)
COMPANY_COST_COLUMNS = (
    "cogs", "fulfilment_cost", "payment_fee", "service_cost", "refund_handling_cost",
)
COMPANY_FEATURES = [
    "recency_days", "customer_age_days", "orders_90d", "orders_180d",
    "orders_all_time", "net_revenue_90d", "net_revenue_180d",
    "contribution_90d", "contribution_180d", "gross_revenue_180d",
    "refund_value_180d", "return_lines_180d", "units_180d",
    "unique_products_180d", "average_order_value_180d",
    "average_contribution_per_order_180d", "average_order_gap_days",
]
INVENTORY_REQUIRED = (
    "product_id", "snapshot_timestamp", "on_hand_units", "on_order_units",
    "lead_time_days", "safety_stock_units",
)


def validate_company_transactions(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate enriched order lines and calculate finance-defined contribution."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Upload a non-empty company transaction-line CSV.")
    missing = sorted(set(COMPANY_TRANSACTION_REQUIRED).difference(frame.columns))
    if missing:
        raise ValueError(f"Company transaction data is missing required columns: {missing}")
    data = frame.copy()
    for column in ("customer_id", "order_id", "order_line_id", "product_id", "currency"):
        data[column] = data[column].astype("string").str.strip()
        if data[column].isna().any() or data[column].eq("").any():
            raise ValueError(f"{column} contains missing or blank values.")
    if data[["order_id", "order_line_id"]].duplicated().any():
        raise ValueError("Duplicate order_id + order_line_id keys were found.")
    data["order_timestamp"] = pd.to_datetime(data["order_timestamp"], errors="coerce")
    if data["order_timestamp"].isna().any():
        raise ValueError("order_timestamp contains missing or invalid dates.")
    if data["currency"].nunique(dropna=True) != 1:
        raise ValueError("Use one currency per upload. Convert currencies before modelling.")

    numeric_columns = ["quantity", "net_revenue", *COMPANY_COST_COLUMNS]
    if "campaign_cost" in data.columns:
        numeric_columns.append("campaign_cost")
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if not np.isfinite(data[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} contains missing, non-numeric or non-finite values.")
    for column in ("fulfilment_cost", "payment_fee", "service_cost", "refund_handling_cost", "campaign_cost"):
        if column in data.columns and (data[column] < 0).any():
            raise ValueError(f"{column} must be non-negative.")
    if "campaign_cost" not in data.columns:
        data["campaign_cost"] = 0.0
    if (data["quantity"] == 0).any():
        raise ValueError("Zero-quantity transaction lines must be resolved before analysis.")

    # Net revenue is already after discounts/refunds. COGS is signed so a
    # finance-approved returned-stock recovery may be represented as negative.
    data["line_contribution"] = (
        data["net_revenue"] - data["cogs"] - data["fulfilment_cost"]
        - data["payment_fee"] - data["service_cost"] - data["refund_handling_cost"]
    )
    data["line_contribution_after_campaign"] = (
        data["line_contribution"] - data["campaign_cost"]
    )
    if not np.isfinite(data["line_contribution"].to_numpy(dtype=float)).all():
        raise ValueError("Calculated contribution contains non-finite values.")
    data = data.sort_values(
        ["order_timestamp", "order_id", "order_line_id"]
    ).reset_index(drop=True)
    positive_orders = (
        data.groupby(["customer_id", "order_id"], as_index=False)
        .agg(net_revenue=("net_revenue", "sum"))
        .loc[lambda part: part["net_revenue"] > 0]
    )
    summary = {
        "rows_received": int(len(frame)),
        "rows_analysed": int(len(data)),
        "duplicate_order_lines": int(frame.duplicated(["order_id", "order_line_id"]).sum()),
        "customers": int(data["customer_id"].nunique()),
        "orders": int(data["order_id"].nunique()),
        "products": int(data["product_id"].nunique()),
        "currency": str(data["currency"].iloc[0]),
        "date_start": data["order_timestamp"].min().date().isoformat(),
        "date_end": data["order_timestamp"].max().date().isoformat(),
        "net_revenue": float(data["net_revenue"].sum()),
        "signed_cogs": float(data["cogs"].sum()),
        "contribution_before_campaign": float(data["line_contribution"].sum()),
        "campaign_cost_on_order_lines": float(data["campaign_cost"].sum()),
        "contribution_after_line_campaign_cost": float(data["line_contribution_after_campaign"].sum()),
        "positive_order_customers": int(positive_orders["customer_id"].nunique()),
        "campaign_cost_complete_for_non_buyers": False,
        "contribution_definition": (
            "net_revenue - signed COGS - fulfilment - payment - service - refund handling; "
            "net_revenue is already net of discounts/refunds"
        ),
    }
    return data, summary


def build_company_customer_snapshot(
    transactions: pd.DataFrame,
    snapshot_date: str | pd.Timestamp,
    feature_days: int = 180,
    label_days: int = 90,
    include_targets: bool = True,
) -> pd.DataFrame:
    """Build pre-cutoff customer features and later purchase/contribution outcomes."""
    required = set(COMPANY_TRANSACTION_REQUIRED) | {"line_contribution"}
    missing = sorted(required.difference(transactions.columns))
    if missing:
        raise ValueError(f"Validated company data is missing columns: {missing}")
    if feature_days <= 0 or label_days <= 0:
        raise ValueError("Feature and label horizons must be positive.")
    cutoff = pd.Timestamp(snapshot_date).normalize()
    label_end = cutoff + pd.Timedelta(days=int(label_days))
    history = transactions.loc[transactions["order_timestamp"] < cutoff].copy()
    if history.empty:
        raise ValueError(f"No transaction history exists before {cutoff.date()}.")
    customer_ids = pd.Index(history["customer_id"].dropna().unique(), name="customer_id")
    orders = (
        history.groupby(["customer_id", "order_id"], as_index=False)
        .agg(
            order_timestamp=("order_timestamp", "min"),
            net_revenue=("net_revenue", "sum"),
            contribution=("line_contribution", "sum"),
        )
    )
    positive_orders = orders.loc[orders["net_revenue"] > 0].copy()
    first_seen = history.groupby("customer_id")["order_timestamp"].min()
    last_seen = positive_orders.groupby("customer_id")["order_timestamp"].max()
    all_order_count = positive_orders.groupby("customer_id")["order_id"].nunique()

    start_180 = cutoff - pd.Timedelta(days=int(feature_days))
    start_90 = cutoff - pd.Timedelta(days=min(90, int(feature_days)))
    window = history.loc[history["order_timestamp"] >= start_180].copy()
    window_90 = history.loc[history["order_timestamp"] >= start_90].copy()
    feature = pd.DataFrame(index=customer_ids)
    feature.index = feature.index.astype("string")

    def sum_by_customer(source: pd.DataFrame, column: str) -> pd.Series:
        return source.groupby("customer_id")[column].sum().reindex(feature.index).fillna(0.0)

    def count_orders(source: pd.DataFrame) -> pd.Series:
        order_summary = (
            source.groupby(["customer_id", "order_id"], as_index=False)
            .agg(net_revenue=("net_revenue", "sum"))
            .loc[lambda part: part["net_revenue"] > 0]
        )
        return order_summary.groupby("customer_id")["order_id"].nunique().reindex(feature.index).fillna(0)

    feature["orders_all_time"] = all_order_count.reindex(feature.index).fillna(0)
    feature["orders_90d"] = count_orders(window_90)
    feature["orders_180d"] = count_orders(window)
    feature["net_revenue_90d"] = sum_by_customer(window_90, "net_revenue")
    feature["net_revenue_180d"] = sum_by_customer(window, "net_revenue")
    feature["contribution_90d"] = sum_by_customer(window_90, "line_contribution")
    feature["contribution_180d"] = sum_by_customer(window, "line_contribution")
    feature["gross_revenue_180d"] = (
        window.loc[window["net_revenue"] > 0].groupby("customer_id")["net_revenue"]
        .sum().reindex(feature.index).fillna(0.0)
    )
    feature["refund_value_180d"] = (
        -window.loc[window["net_revenue"] < 0].groupby("customer_id")["net_revenue"]
        .sum().reindex(feature.index).fillna(0.0)
    )
    feature["return_lines_180d"] = (
        window.loc[window["quantity"] < 0].groupby("customer_id")["order_line_id"]
        .count().reindex(feature.index).fillna(0)
    )
    feature["units_180d"] = (
        window.loc[window["quantity"] > 0].groupby("customer_id")["quantity"]
        .sum().reindex(feature.index).fillna(0.0)
    )
    feature["unique_products_180d"] = (
        window.loc[window["quantity"] > 0].groupby("customer_id")["product_id"]
        .nunique().reindex(feature.index).fillna(0)
    )
    positive_window_orders = (
        window.groupby(["customer_id", "order_id"], as_index=False)
        .agg(net_revenue=("net_revenue", "sum"), contribution=("line_contribution", "sum"))
        .loc[lambda part: part["net_revenue"] > 0]
    )
    feature["average_order_value_180d"] = (
        positive_window_orders.groupby("customer_id")["net_revenue"]
        .mean().reindex(feature.index).fillna(0.0)
    )
    feature["average_contribution_per_order_180d"] = (
        positive_window_orders.groupby("customer_id")["contribution"]
        .mean().reindex(feature.index).fillna(0.0)
    )
    gaps = (
        positive_orders.sort_values(["customer_id", "order_timestamp"])
        .groupby("customer_id")["order_timestamp"]
        .apply(lambda values: values.diff().dt.total_seconds().div(86400).dropna().mean())
    )
    feature["average_order_gap_days"] = gaps.reindex(feature.index).fillna(float(feature_days))
    feature["recency_days"] = (
        cutoff - last_seen.reindex(feature.index)
    ).dt.days.fillna(float(feature_days * 2))
    feature["customer_age_days"] = (
        cutoff - first_seen.reindex(feature.index)
    ).dt.days.fillna(0)
    feature = feature.replace([np.inf, -np.inf], 0).fillna(0).reset_index()
    feature["snapshot_date"] = cutoff

    # Optional customer descriptors are taken only from pre-cutoff history and
    # are reporting fields, not predictors in this first release.
    for column in ("acquisition_channel", "region", "customer_segment"):
        if column in history.columns:
            descriptors = (
                history.dropna(subset=[column]).sort_values("order_timestamp")
                .groupby("customer_id")[column].last()
            )
            feature[column] = feature["customer_id"].map(descriptors).fillna("Unknown").astype(str)

    if not include_targets:
        return feature
    max_timestamp = pd.to_datetime(transactions["order_timestamp"]).max()
    if label_end - pd.Timedelta(days=1) > max_timestamp.normalize():
        raise ValueError(
            f"The {label_days}-day label horizon ending {label_end.date()} is not fully observed; "
            f"last company transaction is {max_timestamp.date()}."
        )
    future = transactions.loc[
        (transactions["order_timestamp"] >= cutoff)
        & (transactions["order_timestamp"] < label_end)
    ].copy()
    future_orders = (
        future.groupby(["customer_id", "order_id"], as_index=False)
        .agg(net_revenue=("net_revenue", "sum"))
    )
    future_positive = future_orders.loc[future_orders["net_revenue"] > 0]
    future_count = future_positive.groupby("customer_id")["order_id"].nunique()
    future_contribution = future.groupby("customer_id")["line_contribution"].sum()
    future_revenue = future.groupby("customer_id")["net_revenue"].sum()
    feature["future_order_count_90d"] = feature["customer_id"].map(future_count).fillna(0).astype(int)
    feature["repeat_purchase_90d"] = feature["customer_id"].isin(
        set(future_positive["customer_id"].astype(str))
    ).astype(int)
    feature["future_contribution_90d"] = feature["customer_id"].map(
        future_contribution
    ).fillna(0.0).astype(float)
    feature["future_net_revenue_90d"] = feature["customer_id"].map(
        future_revenue
    ).fillna(0.0).astype(float)
    return feature


def build_company_cohorts(
    transactions: pd.DataFrame,
    feature_days: int = 180,
    label_days: int = 90,
    max_origins: int = 8,
) -> dict[str, pd.DataFrame]:
    """Generate non-overlapping, mature, equally spaced point-in-time snapshots."""
    if max_origins < 4:
        raise ValueError("max_origins must be at least four.")
    minimum = pd.to_datetime(transactions["order_timestamp"]).min().normalize()
    maximum = pd.to_datetime(transactions["order_timestamp"]).max().normalize()
    start = minimum + pd.Timedelta(days=int(feature_days))
    end = maximum - pd.Timedelta(days=int(label_days) - 1)
    if start > end:
        raise ValueError("Company data does not span the requested feature and label windows.")
    origins = list(pd.date_range(start=start, end=end, freq=f"{int(label_days)}D"))[-max_origins:]
    cohorts = {}
    for origin in origins:
        key = origin.date().isoformat()
        cohort = build_company_customer_snapshot(
            transactions, origin, feature_days=feature_days,
            label_days=label_days, include_targets=True,
        )
        if cohort["repeat_purchase_90d"].nunique() == 2 and len(cohort) >= 40:
            cohorts[key] = cohort
    if len(cohorts) < 4:
        raise ValueError(
            "At least four mature snapshots with both purchase classes and 40+ customers "
            "each are required. Provide longer transaction history."
        )
    return cohorts


def _feature_matrix(frame: pd.DataFrame) -> np.ndarray:
    values = frame[COMPANY_FEATURES].apply(pd.to_numeric, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)


def _classifier(name: str, seed: int):
    if name == "regularized_logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.2, max_iter=1200, class_weight=None, random_state=seed),
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=120, max_leaf_nodes=9,
            min_samples_leaf=25, l2_regularization=3.0, random_state=seed,
        )
    raise ValueError(f"Unknown purchase model: {name}")


def _regressor(seed: int):
    return HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.05, max_iter=120,
        max_leaf_nodes=9, min_samples_leaf=25, l2_regularization=3.0,
        random_state=seed + 101,
    )


def _classification_metrics(actual, probability):
    y = np.asarray(actual, dtype=int)
    p = np.clip(np.asarray(probability, dtype=float), 0, 1)
    prevalence = float(y.mean())
    return {
        "n": int(len(y)),
        "purchase_prevalence": prevalence,
        "average_precision": float(average_precision_score(y, p)),
        "average_precision_baseline": prevalence,
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "brier_score": float(brier_score_loss(y, p)),
        "brier_prevalence_baseline": float(brier_score_loss(y, np.repeat(prevalence, len(y)))),
        "calibration_gap": float(p.mean() - prevalence),
    }


def _regression_metrics(actual, prediction):
    y = np.asarray(actual, dtype=float)
    p = np.asarray(prediction, dtype=float)
    return {
        "n": int(len(y)),
        "mae": float(mean_absolute_error(y, p)),
        "mean_actual": float(y.mean()),
        "mean_predicted": float(p.mean()),
        "bias": float(p.mean() - y.mean()),
    }


def _contribution_target_distribution(values):
    """Describe zero mass, tail shape and negative contribution outcomes."""
    target = np.asarray(values, dtype=float)
    positive = target[target > 0]
    positive_total = float(positive.sum())
    top_count = max(1, int(np.ceil(len(positive) * 0.01))) if len(positive) else 0
    top_share = (
        float(np.sort(positive)[-top_count:].sum() / positive_total)
        if positive_total > 0 else None
    )
    return {
        "n": int(len(target)),
        "zero_share": float(np.mean(target == 0)),
        "positive_share": float(np.mean(target > 0)),
        "negative_share": float(np.mean(target < 0)),
        "mean": float(target.mean()),
        "median": float(np.median(target)),
        "p10": float(np.quantile(target, 0.10)),
        "p90": float(np.quantile(target, 0.90)),
        "p95": float(np.quantile(target, 0.95)),
        "p99": float(np.quantile(target, 0.99)),
        "top_one_percent_positive_contribution_share": top_share,
    }


def fit_company_customer_models(
    cohorts: dict[str, pd.DataFrame],
    feature_days: int = 180,
    label_days: int = 90,
    seed: int = 42,
) -> dict[str, Any]:
    """Select using development folds and evaluate the final later snapshot once."""
    dates = sorted(pd.Timestamp(value).strftime("%Y-%m-%d") for value in cohorts)
    if len(dates) < 4:
        raise ValueError("At least four customer snapshots are required.")
    holdout_date = dates[-1]
    development_dates = dates[:-1]
    holdout = cohorts[holdout_date].copy()
    purchase_oof = {"regularized_logistic": [], "hist_gradient_boosting": []}
    contribution_oof = {
        "zero_baseline": [], "mean_baseline": [],
        "historical_run_rate": [], "hist_gradient_boosting": [],
    }
    fold_reports = []

    for validation_index in range(1, len(development_dates)):
        validation_date = development_dates[validation_index]
        training_dates = [
            date for date in development_dates[:validation_index]
            if pd.Timestamp(date) + pd.Timedelta(days=label_days) <= pd.Timestamp(validation_date)
        ]
        if not training_dates:
            continue
        train = pd.concat([cohorts[date] for date in training_dates], ignore_index=True)
        validation = cohorts[validation_date]
        y_train = train["repeat_purchase_90d"].to_numpy(dtype=int)
        y_validation = validation["repeat_purchase_90d"].to_numpy(dtype=int)
        if len(np.unique(y_train)) != 2 or len(np.unique(y_validation)) != 2:
            continue
        fold = {
            "validation_snapshot": validation_date,
            "training_snapshots": training_dates,
            "training_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "purchase_models": {},
            "contribution_models": {},
        }
        for name in purchase_oof:
            model = _classifier(name, seed)
            model.fit(_feature_matrix(train), y_train)
            probability = model.predict_proba(_feature_matrix(validation))[:, 1]
            metrics = _classification_metrics(y_validation, probability)
            purchase_oof[name].append(metrics)
            fold["purchase_models"][name] = metrics

        y_contribution = validation["future_contribution_90d"].to_numpy(dtype=float)
        mean_prediction = float(train["future_contribution_90d"].mean())
        predictions = {
            "zero_baseline": np.zeros(len(validation), dtype=float),
            "mean_baseline": np.repeat(mean_prediction, len(validation)),
            "historical_run_rate": (
                validation["contribution_180d"].to_numpy(dtype=float)
                * float(label_days) / float(feature_days)
            ),
        }
        regressor = _regressor(seed)
        regressor.fit(_feature_matrix(train), train["future_contribution_90d"].to_numpy(dtype=float))
        predictions["hist_gradient_boosting"] = regressor.predict(_feature_matrix(validation))
        for name, prediction in predictions.items():
            metrics = _regression_metrics(y_contribution, prediction)
            contribution_oof[name].append(metrics)
            fold["contribution_models"][name] = metrics
        fold["contribution_target_distribution"] = _contribution_target_distribution(
            y_contribution
        )
        fold_reports.append(fold)

    if len(fold_reports) < 2:
        raise ValueError("Not enough valid rolling-origin folds. Supply more transaction history.")
    purchase_summary = {
        name: {
            "mean_fold_average_precision": float(np.mean([item["average_precision"] for item in folds])),
            "mean_fold_brier_score": float(np.mean([item["brier_score"] for item in folds])),
            "fold_count": int(len(folds)),
        }
        for name, folds in purchase_oof.items()
    }
    selected_purchase = max(
        purchase_summary,
        key=lambda name: (
            purchase_summary[name]["mean_fold_average_precision"],
            -purchase_summary[name]["mean_fold_brier_score"],
        ),
    )
    contribution_summary = {
        name: {
            "mean_fold_mae": float(np.mean([item["mae"] for item in folds])),
            "fold_count": int(len(folds)),
        }
        for name, folds in contribution_oof.items()
    }
    baseline_order = ["zero_baseline", "mean_baseline", "historical_run_rate", "hist_gradient_boosting"]
    selected_contribution = min(
        contribution_summary,
        key=lambda name: (contribution_summary[name]["mean_fold_mae"], baseline_order.index(name)),
    )

    development = pd.concat([cohorts[date] for date in development_dates], ignore_index=True)
    holdout_matrix = _feature_matrix(holdout)
    y_holdout_purchase = holdout["repeat_purchase_90d"].to_numpy(dtype=int)
    purchase_model = _classifier(selected_purchase, seed)
    purchase_model.fit(_feature_matrix(development), development["repeat_purchase_90d"].to_numpy(dtype=int))
    purchase_probability = purchase_model.predict_proba(holdout_matrix)[:, 1]
    purchase_metrics = _classification_metrics(y_holdout_purchase, purchase_probability)
    positive_count = int(y_holdout_purchase.sum())
    sample_gate = (
        len(holdout) >= 100 and positive_count >= 20
        and (len(holdout) - positive_count) >= 20
    )
    purchase_gate = bool(
        sample_gate
        and purchase_metrics["average_precision"] > purchase_metrics["average_precision_baseline"]
        and purchase_metrics["brier_score"] < purchase_metrics["brier_prevalence_baseline"]
        and abs(purchase_metrics["calibration_gap"]) <= 0.10
    )

    y_holdout_contribution = holdout["future_contribution_90d"].to_numpy(dtype=float)
    mean_value = float(development["future_contribution_90d"].mean())
    contribution_baselines = {
        "zero_baseline": np.zeros(len(holdout), dtype=float),
        "mean_baseline": np.repeat(mean_value, len(holdout)),
        "historical_run_rate": (
            holdout["contribution_180d"].to_numpy(dtype=float)
            * float(label_days) / float(feature_days)
        ),
    }
    if selected_contribution == "hist_gradient_boosting":
        contribution_model = _regressor(seed)
        contribution_model.fit(
            _feature_matrix(development),
            development["future_contribution_90d"].to_numpy(dtype=float),
        )
        contribution_prediction = contribution_model.predict(holdout_matrix)
    else:
        contribution_prediction = contribution_baselines[selected_contribution]
    contribution_metrics = _regression_metrics(y_holdout_contribution, contribution_prediction)
    contribution_baseline_metrics = {
        name: _regression_metrics(y_holdout_contribution, prediction)
        for name, prediction in contribution_baselines.items()
    }
    contribution_gate = bool(
        selected_contribution == "hist_gradient_boosting"
        and contribution_metrics["mae"] < contribution_baseline_metrics["historical_run_rate"]["mae"]
        and contribution_metrics["mae"] < contribution_baseline_metrics["mean_baseline"]["mae"]
    )
    contribution_validation_diagnostics = [
        {
            "validation_snapshot": fold["validation_snapshot"],
            "target_distribution": fold["contribution_target_distribution"],
            "historical_run_rate": fold["contribution_models"]["historical_run_rate"],
            "hist_gradient_boosting": fold["contribution_models"]["hist_gradient_boosting"],
        }
        for fold in fold_reports
    ]
    return {
        "development_snapshots": development_dates,
        "final_holdout_snapshot": holdout_date,
        "final_holdout_used_for_model_selection": False,
        "rolling_origin_folds": fold_reports,
        "purchase_model": {
            "selected": selected_purchase,
            "validation": purchase_summary,
            "final_holdout_metrics": purchase_metrics,
            "minimum_holdout_size_passed": bool(sample_gate),
            "release_gate_passed": purchase_gate,
        },
        "contribution_model": {
            "selected": selected_contribution,
            "validation": contribution_summary,
            "validation_fold_diagnostics": contribution_validation_diagnostics,
            "final_holdout_target_distribution": _contribution_target_distribution(
                y_holdout_contribution
            ),
            "final_holdout_metrics": contribution_metrics,
            "baselines": contribution_baseline_metrics,
            "model_selection_explanation": (
                "Historical run-rate carries forward each customer's own recent observed "
                "contribution at the horizon scaling factor. The gradient-boosting regressor "
                "uses absolute-error loss, which targets a conditional median and can be "
                "conservative for a right-tailed customer contribution distribution. The "
                "development-fold target distributions and candidate errors are reported "
                "to test whether this explains the observed selection; the final holdout "
                "distribution is descriptive only."
            ),
            "beats_historical_run_rate": bool(
                contribution_metrics["mae"] < contribution_baseline_metrics["historical_run_rate"]["mae"]
            ),
            "beats_development_mean": bool(
                contribution_metrics["mae"] < contribution_baseline_metrics["mean_baseline"]["mae"]
            ),
            "release_gate_passed": contribution_gate,
        },
        "recommendations_enabled": bool(purchase_gate and contribution_gate),
        "feature_days": int(feature_days),
        "label_days": int(label_days),
        "score_snapshot": None,
    }


def score_company_customers(
    transactions: pd.DataFrame,
    cohorts: dict[str, pd.DataFrame],
    model_report: dict[str, Any],
    feature_days: int = 180,
    label_days: int = 90,
    seed: int = 42,
) -> pd.DataFrame:
    """Fit development-only models and score customers at the latest data cutoff."""
    development = pd.concat(
        [cohorts[date] for date in model_report["development_snapshots"]],
        ignore_index=True,
    )
    latest = pd.to_datetime(transactions["order_timestamp"]).max().normalize()
    scoring_date = latest + pd.Timedelta(days=1)
    scoring = build_company_customer_snapshot(
        transactions, scoring_date, feature_days=feature_days,
        label_days=label_days, include_targets=False,
    )
    purchase_model = _classifier(model_report["purchase_model"]["selected"], seed)
    purchase_model.fit(
        _feature_matrix(development),
        development["repeat_purchase_90d"].to_numpy(dtype=int),
    )
    contribution_choice = model_report["contribution_model"]["selected"]
    if contribution_choice == "hist_gradient_boosting":
        contribution_model = _regressor(seed)
        contribution_model.fit(
            _feature_matrix(development),
            development["future_contribution_90d"].to_numpy(dtype=float),
        )
        contribution_prediction = contribution_model.predict(_feature_matrix(scoring))
    elif contribution_choice == "historical_run_rate":
        contribution_prediction = (
            scoring["contribution_180d"].to_numpy(dtype=float)
            * float(label_days) / float(feature_days)
        )
    elif contribution_choice == "mean_baseline":
        contribution_prediction = np.repeat(
            float(development["future_contribution_90d"].mean()), len(scoring)
        )
    else:
        contribution_prediction = np.zeros(len(scoring), dtype=float)
    result = scoring[["customer_id", "snapshot_date"]].copy()
    result["probability_of_purchase_90d"] = purchase_model.predict_proba(_feature_matrix(scoring))[:, 1]
    result["predicted_contribution_90d"] = np.asarray(contribution_prediction, dtype=float)
    result["operational_release_gate"] = bool(model_report["recommendations_enabled"])
    model_report["score_snapshot"] = scoring_date.date().isoformat()
    return result


def analyze_company_transactions(
    frame: pd.DataFrame,
    feature_days: int = 180,
    label_days: int = 90,
    max_origins: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate company data, fit temporal models and create current diagnostic scores."""
    transactions, data_summary = validate_company_transactions(frame)
    cohorts = build_company_cohorts(
        transactions, feature_days=feature_days, label_days=label_days,
        max_origins=max_origins,
    )
    model_report = fit_company_customer_models(
        cohorts, feature_days=feature_days, label_days=label_days, seed=seed
    )
    scores = score_company_customers(
        transactions, cohorts, model_report,
        feature_days=feature_days, label_days=label_days, seed=seed,
    )
    positive_revenue = float(transactions["net_revenue"].clip(lower=0).sum())
    data_summary.update({
        "contribution_margin_on_positive_revenue": (
            float(transactions["line_contribution"].sum() / positive_revenue)
            if positive_revenue > 0 else None
        ),
        "return_line_share": float(transactions["quantity"].lt(0).mean()),
    })
    return {"transactions": transactions, "data_summary": data_summary, "model_report": model_report, "scores": scores}


def validate_inventory_snapshot(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the latest product-level on-hand inventory snapshot."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Upload a non-empty inventory snapshot CSV.")
    missing = sorted(set(INVENTORY_REQUIRED).difference(frame.columns))
    if missing:
        raise ValueError(f"Inventory data is missing required columns: {missing}")
    data = frame.copy()
    data["product_id"] = data["product_id"].astype("string").str.strip()
    data["snapshot_timestamp"] = pd.to_datetime(data["snapshot_timestamp"], errors="coerce")
    if data["product_id"].isna().any() or data["snapshot_timestamp"].isna().any():
        raise ValueError("Inventory product IDs and snapshot timestamps must be present.")
    for column in ("on_hand_units", "on_order_units", "lead_time_days", "safety_stock_units"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        values = data[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Inventory {column} must be finite and non-negative.")
    latest = data["snapshot_timestamp"].max()
    data = data.loc[data["snapshot_timestamp"] == latest].copy()
    if data["product_id"].duplicated().any():
        raise ValueError("Inventory has multiple rows per product at its latest snapshot.")
    return data


def build_company_inventory_plan(
    transactions: pd.DataFrame,
    inventory_frame: pd.DataFrame,
    lookback_days: int = 90,
) -> pd.DataFrame:
    """Suggest reorder quantities from recent positive sales and current stock."""
    if lookback_days <= 0:
        raise ValueError("lookback_days must be positive.")
    inventory = validate_inventory_snapshot(inventory_frame)
    latest = pd.to_datetime(transactions["order_timestamp"]).max()
    start = latest - pd.Timedelta(days=lookback_days)
    recent = transactions.loc[
        (transactions["order_timestamp"] > start)
        & (transactions["order_timestamp"] <= latest)
        & (transactions["quantity"] > 0)
    ]
    demand = recent.groupby("product_id")["quantity"].sum()
    plan = inventory.copy()
    plan["units_sold_lookback"] = plan["product_id"].map(demand).fillna(0.0)
    plan["daily_demand_rate"] = plan["units_sold_lookback"] / float(lookback_days)
    plan["lead_time_demand"] = plan["daily_demand_rate"] * plan["lead_time_days"]
    plan["reorder_point_units"] = plan["lead_time_demand"] + plan["safety_stock_units"]
    plan["inventory_position"] = plan["on_hand_units"] + plan["on_order_units"]
    plan["recommended_reorder_units"] = np.maximum(
        0, np.ceil(plan["reorder_point_units"] - plan["inventory_position"])
    ).astype(int)
    plan["evidence_type"] = "recent_observed_sales_velocity_not_stockout_adjusted"
    return plan.sort_values("recommended_reorder_units", ascending=False).reset_index(drop=True)
