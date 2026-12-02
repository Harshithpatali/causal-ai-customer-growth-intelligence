"""Retail transaction profiling, commercial summaries and baseline forecasting."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


FIELD_ALIASES = {
    "transaction_date": ("invoicedate", "orderdate", "transactiondate", "date", "timestamp", "createdat"),
    "revenue": ("linenetrevenue", "netrevenue", "revenue", "salesamount", "sales", "amount", "totalamount", "transactionvalue"),
    "quantity": ("quantity", "qty", "units", "unitssold", "quantitysold"),
    "unit_price": ("unitprice", "price", "sellingprice", "salesprice", "itemprice"),
    "customer_id": ("customerid", "customer", "clientid", "userid", "accountid"),
    "product_id": ("stockcode", "productid", "sku", "itemid", "productcode", "product"),
    "order_id": ("invoiceno", "invoice", "orderid", "orderno", "transactionid", "receiptid"),
    "country": ("country", "region", "market", "territory", "location"),
}


def _key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def suggest_column_mapping(columns) -> dict[str, str | None]:
    """Suggest source columns for common transaction fields without forcing matches."""
    normalized = {_key(column): column for column in columns}
    result: dict[str, str | None] = {}
    for field, aliases in FIELD_ALIASES.items():
        match = next((normalized[alias] for alias in aliases if alias in normalized), None)
        result[field] = str(match) if match is not None else None
    return result


def profile_dataframe(frame: pd.DataFrame) -> dict[str, Any]:
    """Return a compact quality profile; IQR outliers are review flags, not deletions."""
    columns = []
    for name in frame.columns:
        series = frame[name]
        row = {
            "column": str(name),
            "dtype": str(series.dtype),
            "missing": int(series.isna().sum()),
            "missing_pct": float(series.isna().mean()) if len(series) else 0.0,
            "distinct": int(series.nunique(dropna=True)),
            "outlier_count": None,
            "outlier_pct": None,
        }
        key = re.sub(r"[^a-z0-9]", "", str(name).casefold())
        is_identifier = key.endswith("id") or key in {"id", "sku", "stockcode", "productcode"}
        if pd.api.types.is_numeric_dtype(series) and not is_identifier:
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if key in {"quantity", "qty", "units", "unitssold", "quantitysold"} or "price" in key:
                numeric = numeric.loc[numeric > 0]
            if len(numeric) >= 4:
                q1 = float(numeric.quantile(0.25))
                q3 = float(numeric.quantile(0.75))
                iqr = q3 - q1
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                outlier_count = int(((numeric < lower) | (numeric > upper)).sum())
                row["outlier_count"] = outlier_count
                row["outlier_pct"] = float(outlier_count / len(numeric))
        columns.append(row)
    return {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "duplicate_rows": int(frame.duplicated().sum()),
        "memory_mb": float(frame.memory_usage(deep=True).sum() / (1024 ** 2)),
        "numeric_columns": int(len(frame.select_dtypes(include="number").columns)),
        "categorical_columns": int(len(frame.select_dtypes(exclude="number").columns)),
        "column_profile": columns,
    }

def normalize_uploaded_transactions(
    frame: pd.DataFrame,
    mapping: dict[str, str | None],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Map an uploaded table to the internal transaction-line contract.

    A revenue column is preferred when supplied. Otherwise revenue is quantity
    multiplied by unit price. Negative amounts and quantities are retained as
    returns/cancellations rather than silently discarded.
    """
    date_column = mapping.get("transaction_date")
    revenue_column = mapping.get("revenue")
    quantity_column = mapping.get("quantity")
    price_column = mapping.get("unit_price")
    if not date_column or date_column not in frame.columns:
        raise ValueError("Map a transaction date column before analysing the file.")
    if revenue_column and revenue_column in frame.columns:
        revenue = pd.to_numeric(frame[revenue_column], errors="coerce")
    elif (
        quantity_column in frame.columns if quantity_column else False
    ) and (
        price_column in frame.columns if price_column else False
    ):
        quantity_values = pd.to_numeric(frame[quantity_column], errors="coerce")
        price_values = pd.to_numeric(frame[price_column], errors="coerce")
        revenue = quantity_values * price_values
    else:
        raise ValueError(
            "Map a revenue/amount column, or map both quantity and unit price."
        )

    normalized = pd.DataFrame(index=frame.index)
    normalized["invoice_date"] = pd.to_datetime(frame[date_column], errors="coerce")
    normalized["line_net_revenue"] = pd.to_numeric(revenue, errors="coerce")
    if quantity_column and quantity_column in frame.columns:
        normalized["quantity"] = pd.to_numeric(frame[quantity_column], errors="coerce")
    else:
        normalized["quantity"] = 1.0
    if price_column and price_column in frame.columns:
        normalized["unit_price"] = pd.to_numeric(frame[price_column], errors="coerce")
    else:
        normalized["unit_price"] = normalized["line_net_revenue"].abs()

    order_column = mapping.get("order_id")
    product_column = mapping.get("product_id")
    customer_column = mapping.get("customer_id")
    country_column = mapping.get("country")
    normalized["invoice_no"] = (
        frame[order_column].astype("string").fillna("Unknown order")
        if order_column and order_column in frame.columns
        else pd.Series([f"ROW-{i}" for i in range(len(frame))], index=frame.index, dtype="string")
    )
    normalized["stock_code"] = (
        frame[product_column].astype("string").fillna("Unknown product")
        if product_column and product_column in frame.columns
        else "All products"
    )
    normalized["description"] = normalized["stock_code"].astype("string")
    normalized["customer_id"] = (
        frame[customer_column].astype("string")
        if customer_column and customer_column in frame.columns
        else pd.Series(pd.NA, index=frame.index, dtype="string")
    )
    normalized["country"] = (
        frame[country_column].astype("string").fillna("Unknown")
        if country_column and country_column in frame.columns
        else "Unknown"
    )
    normalized["line_gross_revenue"] = normalized["line_net_revenue"].clip(lower=0)
    normalized["line_refund_value"] = -normalized["line_net_revenue"].clip(upper=0)

    valid = (
        normalized["invoice_date"].notna()
        & normalized["line_net_revenue"].notna()
        & np.isfinite(normalized["line_net_revenue"].fillna(0).to_numpy(dtype=float))
    )
    invalid_dates = int(normalized["invoice_date"].isna().sum())
    invalid_revenue = int(normalized["line_net_revenue"].isna().sum())
    result = normalized.loc[valid].copy().reset_index(drop=True)
    if result.empty:
        raise ValueError("No valid rows remain after date and revenue checks.")
    result["quantity"] = pd.to_numeric(result["quantity"], errors="coerce").fillna(0.0)
    result["unit_price"] = pd.to_numeric(result["unit_price"], errors="coerce").fillna(0.0)
    audit = {
        "rows_received": int(len(frame)),
        "rows_analysed": int(len(result)),
        "rows_excluded": int(len(frame) - len(result)),
        "invalid_dates": invalid_dates,
        "invalid_revenue": invalid_revenue,
        "negative_revenue_lines": int(result["line_net_revenue"].lt(0).sum()),
    }
    return result, audit


def summarize_transactions(transactions: pd.DataFrame) -> dict[str, Any]:
    """Create aggregate summaries for a normalized transaction-line table."""
    required = {
        "invoice_no", "stock_code", "description", "quantity", "invoice_date",
        "customer_id", "country", "line_net_revenue", "line_gross_revenue",
        "line_refund_value",
    }
    missing = required.difference(transactions.columns)
    if missing:
        raise ValueError(f"Normalized transactions are missing columns: {sorted(missing)}")

    frame = transactions.copy()
    frame["month"] = pd.to_datetime(frame["invoice_date"]).dt.to_period("M").astype(str)
    monthly = (
        frame.groupby("month", as_index=False)
        .agg(
            net_revenue=("line_net_revenue", "sum"),
            gross_revenue=("line_gross_revenue", "sum"),
            refund_value=("line_refund_value", "sum"),
            invoice_count=("invoice_no", "nunique"),
            units_sold=("quantity", lambda values: float(values.clip(lower=0).sum())),
        )
        .sort_values("month")
    )
    products = (
        frame.groupby(["stock_code", "description"], dropna=False, as_index=False)
        .agg(
            net_revenue=("line_net_revenue", "sum"),
            gross_revenue=("line_gross_revenue", "sum"),
            refund_value=("line_refund_value", "sum"),
            units_sold=("quantity", lambda values: float(values.clip(lower=0).sum())),
            invoice_count=("invoice_no", "nunique"),
        )
        .sort_values("net_revenue", ascending=False)
        .head(15)
    )
    products["refund_share"] = np.where(
        products["gross_revenue"] > 0,
        products["refund_value"] / products["gross_revenue"],
        0.0,
    )
    top_product_codes = products.head(10)["stock_code"].tolist()
    demand_rows = frame.loc[
        frame["stock_code"].isin(top_product_codes) & frame["quantity"].gt(0)
    ].copy()
    product_monthly_demand = (
        demand_rows.groupby(["stock_code", "description", "month"], as_index=False)
        .agg(units_sold=("quantity", "sum"))
        .sort_values(["stock_code", "month"])
    )
    countries = (
        frame.groupby("country", dropna=False, as_index=False)
        .agg(
            net_revenue=("line_net_revenue", "sum"),
            gross_revenue=("line_gross_revenue", "sum"),
            refund_value=("line_refund_value", "sum"),
            invoice_count=("invoice_no", "nunique"),
            customers=("customer_id", "nunique"),
        )
        .sort_values("net_revenue", ascending=False)
        .head(12)
    )
    countries["refund_share"] = np.where(
        countries["gross_revenue"] > 0,
        countries["refund_value"] / countries["gross_revenue"],
        0.0,
    )

    positive_orders = (
        frame.groupby(["customer_id", "invoice_no"], dropna=True, as_index=False)
        .agg(
            invoice_date=("invoice_date", "min"),
            net_revenue=("line_net_revenue", "sum"),
        )
    )
    positive_orders = positive_orders.loc[positive_orders["net_revenue"] > 0].copy()
    customer_summary = (
        positive_orders.groupby("customer_id", as_index=False)
        .agg(
            order_count=("invoice_no", "nunique"),
            net_revenue=("net_revenue", "sum"),
            last_purchase=("invoice_date", "max"),
            first_purchase=("invoice_date", "min"),
        )
    )
    if not customer_summary.empty:
        customer_summary["segment"] = np.where(
            customer_summary["order_count"] >= 2, "Repeat customers", "One-time customers"
        )
        segments = (
            customer_summary.groupby("segment", as_index=False)
            .agg(
                customers=("customer_id", "nunique"),
                net_revenue=("net_revenue", "sum"),
                average_orders=("order_count", "mean"),
            )
        )
        total_revenue = float(customer_summary["net_revenue"].sum())
        segments["revenue_share"] = (
            segments["net_revenue"] / total_revenue if total_revenue else 0.0
        )
        customer_count = int(customer_summary["customer_id"].nunique())
        repeat_share = float(customer_summary["order_count"].ge(2).mean())
        average_customer_revenue = float(customer_summary["net_revenue"].mean())
    else:
        segments = pd.DataFrame(columns=[
            "segment", "customers", "net_revenue", "average_orders", "revenue_share"
        ])
        customer_count = 0
        repeat_share = None
        average_customer_revenue = None

    cohort_rows: list[dict[str, Any]] = []
    if not positive_orders.empty:
        positive_orders["order_month"] = pd.to_datetime(
            positive_orders["invoice_date"]
        ).dt.to_period("M")
        first_month = positive_orders.groupby("customer_id")["order_month"].min()
        positive_orders["cohort_month"] = positive_orders["customer_id"].map(first_month)
        positive_orders["cohort_period"] = (
            (positive_orders["order_month"].dt.year - positive_orders["cohort_month"].dt.year) * 12
            + positive_orders["order_month"].dt.month
            - positive_orders["cohort_month"].dt.month
        )
        cohort_counts = positive_orders.pivot_table(
            index="cohort_month",
            columns="cohort_period",
            values="customer_id",
            aggfunc="nunique",
        ).fillna(0)
        cohort_sizes = cohort_counts[0].replace(0, np.nan)
        retention = cohort_counts.div(cohort_sizes, axis=0)
        for cohort, values in retention.tail(12).iterrows():
            row = {"cohort_month": str(cohort), "customers": int(cohort_counts.loc[cohort, 0])}
            for period in range(min(6, retention.shape[1])):
                row[f"month_{period}"] = (
                    float(values.get(period, np.nan))
                    if pd.notna(values.get(period, np.nan)) else None
                )
            cohort_rows.append(row)

    gross = float(frame["line_gross_revenue"].sum())
    net = float(frame["line_net_revenue"].sum())
    refunds = float(frame["line_refund_value"].sum())
    positive_invoice_values = (
        frame.groupby("invoice_no")["line_net_revenue"].sum()
    )
    positive_invoice_values = positive_invoice_values[positive_invoice_values > 0]
    start = pd.to_datetime(frame["invoice_date"]).min().normalize()
    end = pd.to_datetime(frame["invoice_date"]).max().normalize()
    period_days = max(1, int((end - start).days) + 1)

    if len(monthly) >= 6:
        rho, p_value = spearmanr(
            np.arange(len(monthly), dtype=float),
            monthly["net_revenue"].to_numpy(dtype=float),
        )
        trend = {
            "spearman_rho": float(rho) if np.isfinite(rho) else None,
            "p_value": float(p_value) if np.isfinite(p_value) else None,
            "months": int(len(monthly)),
        }
        correlation = monthly[["net_revenue", "invoice_count", "units_sold"]].corr().round(3)
        correlation_rows = [
            {"metric": str(index), **{str(column): float(correlation.loc[index, column]) for column in correlation.columns}}
            for index in correlation.index
        ]
    else:
        trend = {"spearman_rho": None, "p_value": None, "months": int(len(monthly))}
        correlation_rows = []

    kpis = {
        "rows": int(len(frame)),
        "customers": customer_count,
        "invoices": int(frame["invoice_no"].nunique()),
        "products": int(frame["stock_code"].nunique()),
        "gross_sales": gross,
        "net_sales": net,
        "refund_value": refunds,
        "refund_share": float(refunds / gross) if gross > 0 else None,
        "average_positive_invoice": float(positive_invoice_values.mean()) if len(positive_invoice_values) else None,
        "repeat_customer_share": repeat_share,
        "average_customer_net_revenue": average_customer_revenue,
        "date_start": start.date().isoformat(),
        "date_end": end.date().isoformat(),
        "period_days": period_days,
    }
    return {
        "kpis": kpis,
        "monthly_sales": monthly.to_dict(orient="records"),
        "top_products_by_net_sales": products.to_dict(orient="records"),
        "monthly_product_demand": product_monthly_demand.to_dict(orient="records"),
        "country_performance": countries.to_dict(orient="records"),
        "customer_segments": segments.to_dict(orient="records"),
        "cohort_retention": cohort_rows,
        "monthly_trend_test": trend,
        "monthly_correlations": correlation_rows,
    }


def forecast_monthly_revenue(monthly_sales, horizon: int = 3) -> dict[str, Any]:
    """Select a simple monthly forecast using a small rolling-origin backtest.

    Candidate methods are a trailing-three-month mean and a linear trend. This
    transparent baseline is not a causal model and should not be extrapolated
    indefinitely.
    """
    monthly = pd.DataFrame(monthly_sales)
    if not {"month", "net_revenue"}.issubset(monthly.columns):
        return {"available": False, "reason": "Monthly revenue history is unavailable."}
    if horizon < 1:
        raise ValueError("Forecast horizon must be positive")
    try:
        periods = pd.PeriodIndex(pd.to_datetime(monthly["month"]).dt.to_period("M"), freq="M")
        values = pd.to_numeric(monthly["net_revenue"], errors="coerce").to_numpy(dtype=float)
    except (TypeError, ValueError):
        return {"available": False, "reason": "Monthly revenue history is not usable."}
    series = pd.Series(values, index=periods).groupby(level=0).sum().sort_index()
    if len(series) == 0:
        return {"available": False, "reason": "Monthly revenue history is empty."}
    full_index = pd.period_range(series.index.min(), series.index.max(), freq="M")
    series = series.reindex(full_index, fill_value=0.0)
    values = series.to_numpy(dtype=float)
    if len(values) < 6 or not np.isfinite(values).all():
        return {
            "available": False,
            "reason": "At least six complete months are required for a basic time-based backtest.",
            "months_available": int(len(values)),
        }

    errors = {"trailing_3_month_mean": [], "linear_trend": []}
    start = max(4, len(values) - 3)
    for origin in range(start, len(values)):
        train = values[:origin]
        actual = values[origin]
        mean_prediction = float(np.mean(train[-3:]))
        trend_prediction = float(np.polyval(np.polyfit(np.arange(len(train)), train, 1), len(train)))
        errors["trailing_3_month_mean"].append(actual - mean_prediction)
        errors["linear_trend"].append(actual - trend_prediction)
    mae = {
        name: float(np.mean(np.abs(np.asarray(residuals, dtype=float))))
        for name, residuals in errors.items()
    }
    selected = min(mae, key=mae.get)
    residuals = np.asarray(errors[selected], dtype=float)
    spread = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else float(abs(residuals[0]))
    spread = max(spread, 0.0)

    forecasts = []
    last_period = series.index[-1]
    for step in range(1, horizon + 1):
        if selected == "trailing_3_month_mean":
            point = float(np.mean(values[-3:]))
        else:
            point = float(np.polyval(np.polyfit(np.arange(len(values)), values, 1), len(values) - 1 + step))
        width = 1.28 * spread
        future_period = last_period + step
        forecasts.append({
            "month": str(future_period),
            "forecast_net_revenue": point,
            "lower_80": point - width,
            "upper_80": point + width,
        })
    return {
        "available": True,
        "selected_method": selected,
        "validation_mae": mae[selected],
        "validation_periods": int(len(residuals)),
        "candidate_mae": mae,
        "residual_std": spread,
        "forecast": forecasts,
        "history_months": int(len(values)),
        "interval_note": "Indicative 80% residual band from a very small rolling-origin backtest; not a calibrated prediction interval.",
    }


def forecast_product_demand(monthly_product_demand, horizon: int = 3) -> list[dict[str, Any]]:
    """Forecast next-month SKU demand using small rolling-origin baseline tests.

    Only positive quantities are treated as demand. The selected method is the
    lower-MAE option between a trailing-three-month mean and a linear trend.
    Results are short-horizon planning estimates, not a stock-out-adjusted model.
    """
    frame = pd.DataFrame(monthly_product_demand)
    required = {"stock_code", "description", "month", "units_sold"}
    if not required.issubset(frame.columns) or frame.empty:
        return []
    if horizon < 1:
        raise ValueError("Forecast horizon must be positive")

    results = []
    for (stock_code, description), group in frame.groupby(
        ["stock_code", "description"], dropna=False
    ):
        try:
            periods = pd.PeriodIndex(
                pd.to_datetime(group["month"]).dt.to_period("M"), freq="M"
            )
            units = pd.to_numeric(group["units_sold"], errors="coerce").to_numpy(float)
        except (TypeError, ValueError):
            continue
        series = pd.Series(units, index=periods).groupby(level=0).sum().sort_index()
        if len(series) == 0:
            continue
        full_index = pd.period_range(series.index.min(), series.index.max(), freq="M")
        series = series.reindex(full_index, fill_value=0.0)
        values = series.to_numpy(dtype=float)
        if len(values) < 6 or not np.isfinite(values).all():
            continue

        errors = {"trailing_3_month_mean": [], "linear_trend": []}
        for origin in range(max(4, len(values) - 3), len(values)):
            train = values[:origin]
            actual = values[origin]
            errors["trailing_3_month_mean"].append(actual - float(np.mean(train[-3:])))
            trend = np.polyfit(np.arange(len(train)), train, 1)
            errors["linear_trend"].append(actual - float(np.polyval(trend, len(train))))
        candidate_mae = {
            name: float(np.mean(np.abs(np.asarray(residuals, dtype=float))))
            for name, residuals in errors.items()
        }
        selected = min(candidate_mae, key=candidate_mae.get)
        residuals = np.asarray(errors[selected], dtype=float)
        spread = (
            float(np.std(residuals, ddof=1))
            if len(residuals) > 1 else float(abs(residuals[0]))
        )

        forecast = []
        last = series.index[-1]
        for step in range(1, horizon + 1):
            if selected == "trailing_3_month_mean":
                point = float(np.mean(values[-3:]))
            else:
                trend = np.polyfit(np.arange(len(values)), values, 1)
                point = float(np.polyval(trend, len(values) - 1 + step))
            point = max(0.0, point)
            width = 1.28 * spread
            forecast.append({
                "month": str(last + step),
                "forecast_units": point,
                "lower_80": max(0.0, point - width),
                "upper_80": max(0.0, point + width),
            })
        results.append({
            "stock_code": str(stock_code),
            "description": str(description),
            "selected_method": selected,
            "validation_mae_units": candidate_mae[selected],
            "validation_periods": int(len(residuals)),
            "forecast": forecast,
            "interval_note": "Indicative residual band from a small rolling-origin backtest; not a stock-out-adjusted or calibrated prediction interval.",
        })
    return results
