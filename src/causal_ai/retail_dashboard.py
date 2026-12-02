"""Six-stage retail business intelligence and decision workspace."""
from __future__ import annotations

import json
import math
import os
import sys
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from causal_ai.retail_analytics import (
    forecast_monthly_revenue,
    forecast_product_demand,
    normalize_uploaded_transactions,
    profile_dataframe,
    suggest_column_mapping,
    summarize_transactions,
)
from causal_ai.retail_stakeholder import (
    build_stakeholder_context,
    generate_stakeholder_explanation,
)
from causal_ai.retail_company import (
    analyze_company_transactions,
    validate_company_transactions,
    build_company_inventory_plan,
)


REPORT_PATH = ROOT / "reports" / "retail_profit_intelligence.json"
SCORES_PATH = ROOT / "reports" / "retail_customer_scores.csv"

STAGES = [
    "1. Data understanding & quality",
    "2. Business insights",
    "3. Statistical analysis",
    "4. Forecasting & prediction",
    "5. Optimization & planning",
    "6. Business action plan",
]


def _money(value, currency="GBP"):
    if value is None or pd.isna(value):
        return "—"
    formatted = format(float(value), ",.2f")
    symbols = {"GBP": "£", "USD": "$", "EUR": "€", "INR": "₹", "CAD": "C$", "AUD": "A$"}
    if currency == "Source currency":
        return f"{formatted} (source currency)"
    return symbols.get(currency, currency + " ") + formatted



def _pct(value):
    return "—" if value is None or pd.isna(value) else format(float(value), ".1%")


def _num(value):
    return "—" if value is None or pd.isna(value) else format(float(value), ",.0f")


def _load_report():
    if not REPORT_PATH.exists():
        return None
    try:
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_upload(uploaded_file):
    payload = BytesIO(uploaded_file.getvalue())
    suffix = Path(uploaded_file.name).suffix.casefold()
    if suffix == ".csv":
        return pd.read_csv(payload, low_memory=False)
    sheets = pd.read_excel(payload, sheet_name=None, engine="openpyxl")
    usable = [sheet for sheet in sheets.values() if sheet is not None and not sheet.empty]
    if not usable:
        raise ValueError("No non-empty worksheet was found in the workbook.")
    return pd.concat(usable, ignore_index=True)


@st.cache_data(show_spinner=False, max_entries=3)
def _cached_company_analysis(payload: bytes):
    company_frame = pd.read_csv(BytesIO(payload), low_memory=False)
    return analyze_company_transactions(company_frame)


@st.cache_data(show_spinner=False, max_entries=3)
def _cached_company_inventory_plan(transaction_payload: bytes, inventory_payload: bytes):
    transaction_frame = pd.read_csv(BytesIO(transaction_payload), low_memory=False)
    inventory_frame = pd.read_csv(BytesIO(inventory_payload), low_memory=False)
    transactions, _ = validate_company_transactions(transaction_frame)
    return build_company_inventory_plan(transactions, inventory_frame, lookback_days=90)


def _reference_analytics(report):
    baseline = report["historical_commercial_baseline"]
    commercial = report.get("commercial_analytics", {})
    source = report["dataset"]
    # The headline KPIs and monthly/product charts all use the same full-history
    # transaction aggregation. The 180-day model window remains separate in the
    # model-validation section of Stage 4.
    kpis = dict(commercial.get("kpis", {}))
    kpis.update({
        "rows": source.get("valid_customer_transaction_lines"),
        "invoices": source.get("unique_invoices"),
        "products": source.get("unique_products"),
        "date_start": source.get("date_min"),
        "date_end": source.get("date_max"),
    })
    kpis.setdefault("gross_sales", baseline.get("gross_sales"))
    kpis.setdefault("net_sales", baseline.get("net_sales_after_returns"))
    kpis.setdefault("refund_value", baseline.get("refund_value"))
    kpis.setdefault("refund_share", baseline.get("refund_share_of_gross_sales"))
    kpis.setdefault("average_positive_invoice", baseline.get("average_positive_net_invoice_value"))
    kpis.setdefault("repeat_customer_share", baseline.get("historical_repeat_customer_share"))
    kpis.setdefault("average_customer_net_revenue", baseline.get("mean_all_time_net_revenue_per_scored_customer"))
    kpis.setdefault(
        "period_days",
        max(1, (pd.Timestamp(source.get("date_max")) - pd.Timestamp(source.get("date_min"))).days + 1),
    )
    return {
        "kpis": kpis,
        "monthly_sales": commercial.get("monthly_sales") or baseline.get("monthly_sales", []),
        "top_products_by_net_sales": commercial.get("top_products_by_net_sales") or baseline.get("top_products_by_net_sales", []),
        "monthly_product_demand": commercial.get("monthly_product_demand", []),
        "country_performance": commercial.get("country_performance", []),
        "customer_segments": commercial.get("customer_segments", []),
        "cohort_retention": commercial.get("cohort_retention", []),
        "monthly_trend_test": commercial.get("monthly_trend_test", {}),
        "monthly_correlations": commercial.get("monthly_correlations", []),
    }



def _action_plan(analytics, forecast, model_evidence, currency):
    kpis = analytics["kpis"]
    actions = []
    refund_share = kpis.get("refund_share")
    if refund_share is not None and refund_share >= 0.05:
        actions.append({
            "priority": "High",
            "finding": f"Returns/refunds are {float(refund_share):.1%} of gross sales.",
            "action": "Review return reasons, product descriptions, fulfilment damage and refund-heavy SKUs before increasing promotion.",
            "kpi": "Refund value / gross sales",
            "evidence": "Observed transactions",
        })
    products = analytics.get("top_products_by_net_sales", [])
    if products:
        top = products[0]
        actions.append({
            "priority": "Medium",
            "finding": f"{top.get('description', top.get('stock_code', 'The leading product'))} is the highest net-sales product in the analysed window.",
            "action": "Review its availability, supplier reliability and product-level margin before expanding stock or promotion.",
            "kpi": "Net sales, units sold and contribution margin by SKU",
            "evidence": "Observed net sales; margin not available",
        })
    countries = analytics.get("country_performance", [])
    if countries:
        market = countries[0]
        actions.append({
            "priority": "Medium",
            "finding": f"{market.get('country', 'The leading market')} is the largest market by net sales.",
            "action": "Validate market-level fulfilment cost, returns and repeat purchase before shifting commercial resources.",
            "kpi": "Net sales and contribution by market",
            "evidence": "Observed net sales; cost data not available",
        })
    trend = analytics.get("monthly_trend_test", {})
    rho = trend.get("spearman_rho")
    if rho is not None and abs(float(rho)) >= 0.5:
        direction = "upward" if float(rho) > 0 else "downward"
        actions.append({
            "priority": "Medium",
            "finding": f"Monthly revenue has a {direction} monotonic association over the observed window (Spearman ρ={float(rho):.2f}).",
            "action": "Investigate the periods and products contributing most to the trend; do not assume the pattern will persist.",
            "kpi": "Monthly net revenue and order count",
            "evidence": "Descriptive time-series association",
        })
    if forecast.get("available"):
        actions.append({
            "priority": "Medium",
            "finding": f"The selected baseline forecast is {forecast.get('selected_method')} with rolling-origin MAE {_money(forecast.get('validation_mae'), currency)}.",
            "action": "Use the short-horizon forecast for capacity discussion only; compare it with actuals monthly and refresh the backtest.",
            "kpi": "Monthly forecast MAE and forecast bias",
            "evidence": "Baseline forecast with small backtest",
        })
    if model_evidence:
        if not model_evidence.get("recommendations_pass_predictive_benchmarks", False):
            actions.append({
                "priority": "High",
                "finding": "The customer prediction release gate is not passed.",
                "action": "Do not use current customer probabilities to allocate retention spend. Improve calibration and beat the historical run-rate revenue baseline, then retest on a later untouched period.",
                "kpi": "Calibration gap, Brier score and revenue MAE vs run-rate baseline",
                "evidence": "Final temporal holdout checks",
            })
        else:
            actions.append({
                "priority": "Medium",
                "finding": "The predictive checks passed, but the data still contains no randomized campaign assignment or contribution costs.",
                "action": "Run a randomized holdout before using predicted risk to select customers for a campaign.",
                "kpi": "Incremental contribution per eligible randomized customer",
                "evidence": "Predictive evidence only; not causal",
            })
    if not actions:
        actions.append({
            "priority": "High",
            "finding": "The uploaded data needs more business context before an operating recommendation is justified.",
            "action": "Confirm data definitions, identify a business owner and add cost, inventory or experiment fields relevant to the decision.",
            "kpi": "Data completeness and agreed business outcome",
            "evidence": "Data readiness",
        })
    return actions


def _render_data_stage(report, uploaded, raw_frame, profile, analytics):
    st.header("1. Data understanding & quality")
    st.write(
        "Start with the source, schema and quality checks. Resolve data issues before interpreting KPIs or fitting models."
    )
    if uploaded is None:
        source = report["dataset"]
        columns = [
            ("Invoice", "Invoice identifier; cancellation invoices may have a C prefix"),
            ("StockCode", "Product identifier"),
            ("Description", "Product description"),
            ("Quantity", "Units; negative values identify returns/cancellations"),
            ("InvoiceDate", "Transaction timestamp"),
            ("Price", "Unit price in GBP"),
            ("Customer ID", "Customer key; missing for a material share of source rows"),
            ("Country", "Customer market"),
        ]
        a, b, c, d, e = st.columns(5)
        a.metric("Source rows", _num(source.get("rows_read")))
        b.metric("Valid customer lines", _num(source.get("valid_customer_transaction_lines")))
        c.metric("Missing customer IDs", _num(source.get("rows_missing_customer_id")))
        d.metric("Duplicate source rows", _num(source.get("duplicate_source_rows", 0)))
        e.metric("Excluded rows", _num(source.get("rows_excluded_by_validation")))
        st.caption(
            f"Source period {source.get('date_min')} to {source.get('date_max')} · "
            f"{source.get('worksheets', [])} · currency {source.get('currency')}"
        )
        st.subheader("Source schema")
        st.dataframe(
            pd.DataFrame(columns, columns=["Field", "Business meaning"]),
            use_container_width=True,
            hide_index=True,
        )
        missing_share = (
            source.get("rows_missing_customer_id", 0) / max(1, source.get("rows_read", 1))
        )
        if missing_share:
            st.warning(
                f"{missing_share:.1%} of source rows have no customer ID. They cannot contribute to customer-level modelling."
            )
        missing_profile = source.get("missing_by_column", {})
        if missing_profile:
            st.subheader("Missing-value profile")
            missing_frame = pd.DataFrame([
                {"Source column": name, "Missing values": count,
                 "Missing share": count / max(1, source.get("rows_read", 1))}
                for name, count in missing_profile.items()
            ]).sort_values("Missing values", ascending=False)
            st.dataframe(missing_frame, use_container_width=True, hide_index=True)
        outlier_profile = pd.DataFrame(source.get("numeric_outlier_profile", []))
        if not outlier_profile.empty:
            st.subheader("Potential numeric outliers — IQR rule")
            st.dataframe(outlier_profile, use_container_width=True, hide_index=True)
            st.caption("Outliers are review flags, not deleted rows. The quantity/price rule checks positive values; negative quantities remain identified as returns or cancellations rather than being treated as demand anomalies.")
        st.subheader("Source data types")
        dtype_profile = pd.DataFrame(
            [{"Column": name, "Source type": dtype}
             for name, dtype in source.get("source_dtypes", {}).items()]
        )
        if not dtype_profile.empty:
            st.dataframe(dtype_profile, use_container_width=True, hide_index=True)
        st.info(
            "Returns are retained as negative net sales. Do not discard them or treat net sales as profit."
        )
    else:
        st.subheader("Uploaded file profile")
        a, b, c, d = st.columns(4)
        a.metric("Rows", _num(profile["rows"]))
        b.metric("Columns", _num(profile["columns"]))
        c.metric("Exact duplicates", _num(profile["duplicate_rows"]))
        d.metric("Memory", f"{profile['memory_mb']:.1f} MB")
        st.dataframe(
            pd.DataFrame(profile["column_profile"]),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("The uploaded file is analysed in memory for this session; it is not committed to the public repository.")
        st.subheader("Normalized transaction checks")
        st.json(profile.get("transaction_audit", {}))
        if raw_frame is not None:
            st.write("Source preview")
            st.dataframe(raw_frame.head(8), use_container_width=True, hide_index=True)


def _render_company_data_quality(company_result):
    st.header("Company cost and customer-history data")
    summary = company_result["data_summary"]
    a, b, c, d = st.columns(4)
    a.metric("Costed customers", _num(summary.get("customers")))
    b.metric("Orders", _num(summary.get("orders")))
    c.metric("Transaction lines", _num(summary.get("rows_analysed")))
    d.metric("Currency", summary.get("currency", "—"))
    e, f, g = st.columns(3)
    e.metric("Net revenue", _money(summary.get("net_revenue"), summary.get("currency", "GBP")))
    f.metric("Operating contribution", _money(summary.get("contribution_before_campaign"), summary.get("currency", "GBP")))
    g.metric("Return-line share", _pct(summary.get("return_line_share")))
    st.caption(
        "Contribution is net revenue minus signed COGS, fulfilment, payment, service and refund-handling costs. "
        "Campaign/contact cost for customers with no orders is not present in order-line data."
    )


def _render_company_model_evidence(company_result):
    st.header("Company-specific customer prediction and contribution")
    report = company_result["model_report"]
    purchase = report["purchase_model"]
    contribution = report["contribution_model"]
    left, right = st.columns(2)
    with left:
        st.markdown("**90-day purchase probability**")
        metrics = purchase["final_holdout_metrics"]
        a, b = st.columns(2)
        a.metric("Average precision", f"{metrics['average_precision']:.3f}")
        b.metric("Prevalence baseline", f"{metrics['average_precision_baseline']:.3f}")
        a, b = st.columns(2)
        a.metric("Brier score", f"{metrics['brier_score']:.3f}")
        b.metric("Calibration gap", f"{metrics['calibration_gap']:+.1%}")
        st.caption(f"Selected model: {purchase['selected']} · final holdout: {report['final_holdout_snapshot']}")
        if purchase["release_gate_passed"]:
            st.success("Purchase model passed its holdout checks.")
        else:
            st.warning("Purchase model failed its release gate. Do not use these probabilities for targeting.")
    with right:
        st.markdown("**90-day operating contribution**")
        metrics = contribution["final_holdout_metrics"]
        currency = company_result["data_summary"]["currency"]
        st.metric("Contribution MAE", _money(metrics["mae"], currency))
        baselines = contribution["baselines"]
        a, b = st.columns(2)
        a.metric("Run-rate baseline MAE", _money(baselines["historical_run_rate"]["mae"], currency))
        b.metric("Mean baseline MAE", _money(baselines["mean_baseline"]["mae"], currency))
        st.caption(f"Selected model: {contribution['selected']} · holdout rows: {metrics['n']:,}")
        if contribution["release_gate_passed"]:
            st.success("Contribution model beat both required baselines.")
        else:
            st.warning("Contribution model did not beat both baselines. Do not use predicted contribution for spend allocation.")
    st.caption(
        f"Development snapshots: {len(report['development_snapshots'])} · "
        f"rolling-origin validation folds: {len(report['rolling_origin_folds'])} · "
        f"current diagnostic score snapshot: {report.get('score_snapshot')}"
    )
    if report["recommendations_enabled"]:
        st.success(
            "Both predictive release gates passed. Scores are still predictive, not treatment effects; "
            "run a randomized holdout before claiming incremental retention value."
        )
    else:
        st.error(
            "Operational customer recommendations remain disabled unless both purchase probability "
            "and contribution prediction pass their independent final-holdout gates."
        )


def _render_company_inventory_plan(inventory_plan):
    st.header("Company inventory reorder plan")
    if inventory_plan is None or inventory_plan.empty:
        st.info("No valid inventory recommendations are available yet.")
        return
    st.dataframe(
        inventory_plan[[
            "product_id", "on_hand_units", "on_order_units", "daily_demand_rate",
            "lead_time_days", "safety_stock_units", "recommended_reorder_units",
        ]],
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Based on recent positive sales velocity and latest inventory position. "
        "This is not adjusted for stock-out periods, seasonality, supplier constraints or safety-service targets."
    )


def _render_insights(analytics, currency):
    st.header("2. Business insights")
    st.write("Understand performance before asking a model to explain or predict it.")
    kpis = analytics["kpis"]
    cols = st.columns(4)
    cols[0].metric("Gross sales", _money(kpis.get("gross_sales"), currency))
    cols[1].metric("Net sales", _money(kpis.get("net_sales"), currency))
    cols[2].metric("Refund share", _pct(kpis.get("refund_share")))
    cols[3].metric("Orders", _num(kpis.get("invoices")))
    cols2 = st.columns(4)
    cols2[0].metric("Customers", _num(kpis.get("customers")))
    cols2[1].metric("Products", _num(kpis.get("products")))
    cols2[2].metric("Average positive order", _money(kpis.get("average_positive_invoice"), currency))
    cols2[3].metric("Repeat customer share", _pct(kpis.get("repeat_customer_share")))
    st.metric(
        "Historical positive-order spend per customer",
        _money(kpis.get("average_customer_net_revenue"), currency),
    )
    st.caption("Calculated from net-positive invoices only. It is a historical sales measure, not lifetime contribution value or a forecast of future customer profit.")

    monthly = pd.DataFrame(analytics.get("monthly_sales", []))
    st.subheader("Monthly revenue and order trend")
    if not monthly.empty:
        st.line_chart(monthly.set_index("month")[["net_revenue", "gross_revenue"]])
        st.dataframe(monthly, use_container_width=True, hide_index=True)
    else:
        st.info("Map a date and revenue field to build monthly trends.")
    left, right = st.columns(2)
    with left:
        st.subheader("Top products by net sales")
        products = pd.DataFrame(analytics.get("top_products_by_net_sales", []))
        if products.empty:
            st.info("Product-level analysis requires a product/SKU column.")
        else:
            display = products.copy()
            for col in ("net_revenue", "gross_revenue", "refund_value"):
                if col in display:
                    display[col] = display[col].map(lambda v: _money(v, currency))
            if "refund_share" in display:
                display["refund_share"] = display["refund_share"].map(_pct)
            st.dataframe(display, use_container_width=True, hide_index=True)
    with right:
        st.subheader("Market performance")
        countries = pd.DataFrame(analytics.get("country_performance", []))
        if countries.empty:
            st.info("Map a country/region field to compare markets.")
        else:
            st.dataframe(countries, use_container_width=True, hide_index=True)
    segments = pd.DataFrame(analytics.get("customer_segments", []))
    if not segments.empty:
        st.subheader("Customer repeat-purchase profile")
        st.dataframe(segments, use_container_width=True, hide_index=True)
        st.caption("Segment customer counts and sales use customers with at least one positive-net invoice; return-only customer histories are excluded from this behavioural segmentation.")



def _render_statistics(analytics):
    st.header("3. Statistical analysis")
    st.write("Separate descriptive patterns and statistical associations from claims about what caused a business outcome.")
    trend = analytics.get("monthly_trend_test", {})
    a, b, c = st.columns(3)
    a.metric("Months analysed", _num(trend.get("months")))
    a_value = trend.get("spearman_rho")
    b.metric("Revenue trend Spearman ρ", "—" if a_value is None else f"{float(a_value):.3f}")
    p_value = trend.get("p_value")
    c.metric("Trend p-value", "—" if p_value is None else f"{float(p_value):.4f}")
    correlations = pd.DataFrame(analytics.get("monthly_correlations", []))
    st.subheader("Monthly metric correlations")
    if correlations.empty:
        st.info("At least six months of data are required for the current correlation summary.")
    else:
        st.dataframe(correlations, use_container_width=True, hide_index=True)
    cohorts = pd.DataFrame(analytics.get("cohort_retention", []))
    st.subheader("Customer cohort repeat-purchase pattern")
    if cohorts.empty:
        st.info("Cohort analysis requires both customer ID and transaction date fields.")
    else:
        st.dataframe(cohorts, use_container_width=True, hide_index=True)
    st.warning(
        "Correlation, cohort behaviour and trend tests are observational. They do not prove that a campaign, discount or product change caused the outcome. The UCI dataset has no randomized marketing treatment."
    )


def _render_forecasting(analytics, forecast, model_evidence, currency, is_reference):
    st.header("4. Forecasting & prediction")
    st.write("Forecasts are estimates with measurable error, not guaranteed outcomes.")
    if forecast.get("available"):
        a, b, c = st.columns(3)
        a.metric("Selected revenue baseline", forecast["selected_method"].replace("_", " ").title())
        b.metric("Rolling-origin MAE", _money(forecast.get("validation_mae"), currency))
        c.metric("Validation periods", _num(forecast.get("validation_periods")))
        forecast_frame = pd.DataFrame(forecast["forecast"])
        st.subheader("Next three monthly net-sales estimates")
        st.dataframe(forecast_frame, use_container_width=True, hide_index=True)
        st.line_chart(forecast_frame.set_index("month")[["forecast_net_revenue", "lower_80", "upper_80"]])
        st.caption(forecast.get("interval_note", ""))
    else:
        st.info(forecast.get("reason", "Not enough history to produce a monthly forecast."))

    product_forecasts = forecast.get("product_demand", [])
    st.subheader("SKU-level demand forecast")
    if product_forecasts:
        rows = []
        for item in product_forecasts:
            first = item["forecast"][0]
            rows.append({
                "SKU": item["stock_code"],
                "Product": item["description"],
                "Method": item["selected_method"],
                "Rolling-origin MAE (units)": item["validation_mae_units"],
                "Next month": first["month"],
                "Forecast units": first["forecast_units"],
                "Indicative lower": first["lower_80"],
                "Indicative upper": first["upper_80"],
            })
        demand_frame = pd.DataFrame(rows)
        st.dataframe(demand_frame, use_container_width=True, hide_index=True)
        st.bar_chart(demand_frame.set_index("SKU")["Forecast units"])
        st.caption(product_forecasts[0].get("interval_note", ""))
    else:
        st.info("SKU-level demand forecasts need a product field and at least six months of monthly unit history.")

    if is_reference and model_evidence:
        st.divider()
        st.subheader("Customer inactivity and revenue model validation")
        ret = model_evidence.get("retention", {})
        rev = model_evidence.get("revenue", {})
        a, b, c, d = st.columns(4)
        a.metric("Inactivity average precision", f"{ret.get('average_precision', float('nan')):.3f}")
        b.metric("Inactivity ROC-AUC", f"{ret.get('roc_auc', float('nan')):.3f}")
        c.metric("Probability calibration gap", _pct(ret.get("calibration_gap")))
        d.metric("Revenue MAE", _money(rev.get("mae"), currency))
        st.caption(
            "The 90-day target is no positive-net purchase in the next 90 days: a behavioural inactivity proxy, not contractual churn. Revenue is signed net sales, not contribution or profit. Actual customer lifetime value cannot be inferred without costs and longer, complete customer histories."
        )
        if not model_evidence.get("recommendations_pass_predictive_benchmarks", False):
            st.error(
                "Customer-level targeting is disabled because the predictive release gate failed. Use these models as validation evidence, not as an operational customer list."
            )
        else:
            st.success(
                "The predictive benchmarks passed. A separate randomized campaign test is still required before claiming incremental retention impact."
            )
    else:
        st.info(
            "For uploaded company data, this version produces revenue and SKU-demand baseline forecasts. Customer purchase/churn models need customer history, a defined future label and separate time-based validation. Customer lifetime value also needs cost and longer-term contribution data."
        )




def _render_public_economics_scenario(report):
    scenario = report.get("public_economics_scenario")
    if not scenario or scenario.get("status") != "available":
        return
    st.divider()
    st.subheader("Public-data contribution scenario")
    st.warning(
        "The transaction events are observed UCI data; COGS, fulfilment, payment, service and return-handling costs are assumptions. "
        "These are scenario estimates, not actual company profit. This portfolio demonstration never enables operational targeting."
    )
    provenance = scenario.get("data_provenance", {})
    left, middle, right = st.columns(3)
    left.metric("Actual company finance data", "No")
    middle.metric("Scenario cases", str(len(scenario.get("recent_180_day_sensitivity", []))))
    right.metric("Operational recommendation gate", "Disabled")

    rows = []
    for item in scenario.get("recent_180_day_sensitivity", []):
        rows.append({
            "Scenario": item.get("scenario", "").title(),
            "Gross revenue": _money(item.get("gross_revenue"), "GBP"),
            "Net revenue": _money(item.get("net_revenue_after_returns"), "GBP"),
            "Estimated contribution": _money(item.get("estimated_operating_contribution"), "GBP"),
            "Contribution margin": _pct(item.get("estimated_contribution_margin_on_gross_revenue")),
            "Assumed COGS rate": _pct(item.get("assumed_cogs_rate")),
            "Return COGS recovery": _pct(item.get("assumed_return_cogs_recovery_rate")),
        })
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption(
            "Sensitivity period: trailing 180 days. Conservative/base/upside cases vary cost assumptions against the same observed transactions. "
            "They are not confidence intervals or probabilistic forecasts."
        )

    evaluation = scenario.get("base_case_model_evaluation", {})
    st.markdown("**Base-case temporal model evaluation**")
    if evaluation.get("status") != "evaluated":
        st.info(evaluation.get("reason", "The scenario model evaluation is unavailable for this dataset."))
        return
    purchase = evaluation.get("purchase", {})
    contribution = evaluation.get("contribution", {})
    purchase_metrics = purchase.get("holdout_metrics", {})
    contribution_metrics = contribution.get("holdout_metrics", {})
    baseline_metrics = contribution.get("baseline_metrics", {})
    a, b, c, d = st.columns(4)
    a.metric("Purchase AP", f"{float(purchase_metrics.get('average_precision', 0.0)):.3f}")
    b.metric("Purchase prevalence baseline", f"{float(purchase_metrics.get('average_precision_baseline', 0.0)):.3f}")
    c.metric("Contribution MAE (scenario)", _money(contribution_metrics.get("mae"), "GBP"))
    run_rate = baseline_metrics.get("historical_run_rate", {}).get("mae")
    d.metric("Run-rate baseline MAE", _money(run_rate, "GBP"))
    st.caption(
        f"Final holdout: {evaluation.get('final_holdout_snapshot')} · "
        f"Purchase model: {purchase.get('selected_model')} · "
        f"Contribution model: {contribution.get('selected_model')}"
    )
    st.info(
        "Interpretation: purchase labels are observed public transaction behaviour, while contribution labels are generated using the base cost assumptions. "
        "Contribution MAE therefore evaluates the scenario target only. Operational customer targeting, campaign budgeting and inventory decisions remain disabled."
    )
    st.caption(
        "Data provenance: "
        + str(provenance.get("transaction_events", "public data"))
        + "; financial costs: "
        + str(provenance.get("cogs_fulfilment_payment_service_and_return_handling_costs", "assumptions"))
        + "."
    )


def _render_optimization(analytics, forecast, currency, company_result=None, inventory_plan=None):
    st.header("5. Optimization & planning")
    st.write("Use forecast demand and transparent operational inputs. Scenario outputs are not observed profit or causal campaign effects.")
    products = pd.DataFrame(analytics.get("top_products_by_net_sales", []))
    kpis = analytics["kpis"]
    if not products.empty and "units_sold" in products:
        names = products["description"].astype(str).tolist()
        selected = st.selectbox("Product for reorder scenario", names)
        product = products.loc[products["description"].astype(str).eq(selected)].iloc[0]
        period_days = max(1, int(kpis.get("period_days") or 1))
        historical_daily_demand = float(product.get("units_sold", 0) or 0) / period_days
        item_forecast = next(
            (item for item in forecast.get("product_demand", [])
             if str(item.get("stock_code")) == str(product.get("stock_code"))),
            None,
        )
        if item_forecast and item_forecast.get("forecast"):
            first = item_forecast["forecast"][0]
            forecast_month_days = pd.Period(first["month"], freq="M").days_in_month
            daily_demand = float(first["forecast_units"]) / max(1, forecast_month_days)
            demand_basis = f"SKU forecast for {first['month']}"
        else:
            daily_demand = historical_daily_demand
            demand_basis = f"historical average over {period_days} days"
        left, middle, right = st.columns(3)
        lead_days = left.number_input("Supplier lead time (days)", min_value=1, max_value=180, value=14)
        safety_days = middle.number_input("Safety stock (days)", min_value=0, max_value=90, value=7)
        on_hand = right.number_input("Current on-hand units", min_value=0, value=0, step=1)
        reorder_point = daily_demand * (lead_days + safety_days)
        suggested = max(0, int(math.ceil(reorder_point)) - int(on_hand))
        st.metric("Indicative reorder quantity", _num(suggested))
        st.caption(
            f"Demand basis: {demand_basis} ({daily_demand:.2f} units/day). Excludes stock-outs, open purchase orders, supplier minimums, demand seasonality, service-level targets and lead-time uncertainty."
        )
    else:
        st.info("Product demand planning requires product and quantity fields.")
    st.divider()
    st.subheader("Discount break-even scenario")
    margin = st.slider("Assumed contribution margin before discount", 0.05, 0.90, 0.35, 0.05)
    discount = st.slider("Proposed discount rate", 0.0, 0.80, 0.10, 0.01)
    if discount >= margin:
        st.error("The discount consumes the assumed unit contribution margin; no finite order-volume lift can preserve the original contribution.")
    else:
        required_lift = discount / (margin - discount)
        st.metric("Required order-volume lift to break even", f"{required_lift:.1%}")
    st.caption("This is unit-economics arithmetic under assumptions, not an estimate of price elasticity.")
    st.divider()
    if company_result is not None:
        _render_company_inventory_plan(inventory_plan)
    st.subheader("Marketing budget allocation")
    if company_result is None:
        st.warning(
            "Do not allocate retention or discount budgets from UCI inactivity scores. The public data has no treatment assignment or contribution costs. Collect company cost data and run a randomized holdout first."
        )
    else:
        st.warning(
            "Company transaction data supports predictive purchase/contribution estimates, not causal treatment uplift. Use a randomized retention holdout to estimate incremental contribution after campaign-contact costs, including non-purchasers."
        )



def _render_action_plan(analytics, forecast, model_evidence, dataset_name, currency, company_result=None, inventory_plan=None, public_economics_scenario=None):
    st.header("6. Business action plan")
    st.write("Prioritize actions by the quality of the evidence, the business risk and the next measurement needed.")
    limits = [
        "UCI Online Retail II is observational transaction data, not a randomized campaign experiment.",
        "The public UCI source has no product cost or marketing assignment; its net sales must not be described as profit.",
        "The 90-day no-purchase target is a behavioural inactivity proxy, not contractual churn.",
        "Customer repeat-purchase segments are based on positive-net invoices; historical customer spend is not contribution LTV.",
    ]
    actions = _action_plan(analytics, forecast, model_evidence, currency)
    if company_result is not None:
        company_report = company_result["model_report"]
        if not company_report["recommendations_enabled"]:
            actions.append({
                "priority": "High",
                "finding": "Company customer purchase/contribution release gates are not both passed.",
                "action": "Do not allocate retention budget from customer scores. Improve out-of-time probability calibration and contribution MAE against historical baselines, then retest on a later untouched period.",
                "kpi": "Purchase AP, Brier/calibration gap and contribution MAE vs run-rate baseline",
                "evidence": "Company temporal holdout",
            })
        else:
            actions.append({
                "priority": "Medium",
                "finding": "Both company predictive gates passed, but predictive scores do not identify incremental campaign effects.",
                "action": "Run a randomized retention holdout to estimate incremental 90-day contribution, including all assigned non-purchasers and campaign-contact costs.",
                "kpi": "ITT contribution per eligible randomized customer",
                "evidence": "Predictive model pass; causal effect not yet measured",
            })
        limits.extend([
            "Company contribution is calculated only from supplied and finance-approved variable costs.",
            "Campaign-contact costs for non-purchasers are not included in transaction-line contribution; use the randomized experiment file for this.",
            "Purchase and contribution predictions are not causal treatment effects.",
        ])
    if inventory_plan is not None and not inventory_plan.empty:
        reorder_count = int(inventory_plan["recommended_reorder_units"].gt(0).sum())
        actions.append({
            "priority": "Medium" if reorder_count else "Low",
            "finding": f"{reorder_count} products have positive reorder suggestions at the latest inventory snapshot.",
            "action": "Validate open purchase orders, stock-out periods and supplier constraints before approving replenishment.",
            "kpi": "Stock-out rate, fill rate and inventory days of supply",
            "evidence": "Recent sales velocity and submitted inventory snapshot",
        })
    action_frame = pd.DataFrame(actions)
    st.dataframe(action_frame, use_container_width=True, hide_index=True)
    with st.expander("Evidence boundaries and data required for better decisions"):
        for item in limits:
            st.write("• " + item)
        st.write(
            "Next company data to add: product COGS; fulfilment/payment/refund handling cost; stock on hand and open purchase orders; acquisition source and campaign spend; randomized offer assignment and exposure; complete 90-day outcomes including customers with zero purchases."
        )

    st.divider()
    st.subheader("Groq stakeholder explanation")
    st.write(
        "Groq turns the verified aggregate evidence into a management-ready narrative. Python remains responsible for metrics, statistical tests, forecasts and business rules."
    )
    st.info(
        "Only aggregate KPIs, short monthly summaries, top product/market summaries, model validation metrics, clearly labelled public-data cost scenarios and the action plan are sent to Groq. Raw transaction rows, customer identifiers and customer-level prediction scores are not included."
    )
    try:
        configured_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        configured_key = ""
    api_key = configured_key or os.getenv("GROQ_API_KEY", "")
    try:
        configured_model = st.secrets.get("GROQ_MODEL", "openai/gpt-oss-120b")
    except Exception:
        configured_model = "openai/gpt-oss-120b"
    model = str(configured_model or os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b").strip()
    st.caption(f"Configured Groq model: {model} · compact evidence budget: 7,000 characters · response cap: 850 tokens")
    with st.expander("What the stakeholder report explains"):
        st.markdown(
            "- Executive summary and most important business findings\n"
            "- What happened in sales, returns, products and customer behaviour\n"
            "- What the short-horizon forecast does and does not say\n"
            "- Operational actions and measurable KPIs\n"
            "- Failed model gates, assumption-based contribution scenarios and missing company data\n"
            "- What management should measure next"
        )
    if not api_key:
        st.warning("Add GROQ_API_KEY to Streamlit Community Cloud → App settings → Secrets, or set it as an environment variable.")
    if st.button("Generate stakeholder explanation with Groq", type="primary", disabled=not bool(api_key)):
        st.session_state.pop("retail_stakeholder_report", None)
        context = build_stakeholder_context(
            dataset_name=dataset_name,
            kpis=analytics["kpis"],
            monthly_sales=analytics.get("monthly_sales", []),
            top_products=analytics.get("top_products_by_net_sales", []),
            country_performance=analytics.get("country_performance", []),
            forecast=forecast,
            model_evidence=model_evidence,
            action_plan=actions,
            evidence_limits=limits,
            product_demand_forecast=forecast.get('product_demand', []),
            company_evidence=company_result,
            public_economics_scenario=public_economics_scenario,
        )
        with st.spinner("Writing the stakeholder explanation from aggregate evidence..."):
            try:
                explanation = generate_stakeholder_explanation(context, api_key=api_key, model=model)
                st.session_state["retail_stakeholder_report"] = explanation
            except Exception as exc:
                message = str(exc)
                st.error("Groq could not generate the report: " + message[:500])
                st.caption(
                    "The request is deliberately compact: monthly values are limited, product/market lists are capped, raw rows are excluded and completion output is capped. Check the model ID, API key, account limits and available tokens."
                )
    explanation = st.session_state.get("retail_stakeholder_report")
    if explanation:
        st.markdown(explanation)
        st.download_button(
            "Download stakeholder report",
            data=explanation,
            file_name="retail_stakeholder_explanation.md",
            mime="text/markdown",
        )


def run_dashboard():
    st.set_page_config(
        page_title="Retail Business Intelligence",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .stApp {background:#0b1220;color:#e7edf7;}
        section[data-testid="stSidebar"] {background:#101a2b;}
        div[data-testid="stMetric"] {background:#142238;border:1px solid #273a55;padding:14px;border-radius:12px;}
        h1,h2,h3 {color:#f4f7ff;}
        .block-container {max-width:1500px;padding-top:1.5rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    report = _load_report()
    if report is None:
        st.title("Retail Business Intelligence")
        st.error("The published UCI Online Retail II report is not available. Run the retail public-data build workflow.")
        return

    st.sidebar.title("Retail Decision Workspace")
    stage = st.sidebar.radio("Business workflow", STAGES, index=0)
    uploaded_file = st.sidebar.file_uploader(
        "Use company data instead",
        type=["csv", "xlsx"],
        help="CSV or Excel transaction data. Data is analysed in memory for this session.",
    )
    with st.sidebar.expander("Company contribution and inventory data", expanded=False):
        st.caption("Optional private-data pathway. The public portfolio scenario runs without company records.")
        company_file = st.file_uploader(
            "Cost-enriched customer transaction lines (CSV)",
            type=["csv"],
            key="retail_company_costed_transactions",
            help="Requires pseudonymous customer/order IDs, timestamps, net revenue, signed COGS and allocated variable costs.",
        )
        inventory_file = st.file_uploader(
            "Inventory snapshot (CSV, optional)",
            type=["csv"],
            key="retail_company_inventory",
        )
        transaction_template_path = ROOT / "data" / "templates" / "company_transaction_lines_template.csv"
        inventory_template_path = ROOT / "data" / "templates" / "company_inventory_snapshot_template.csv"
        if transaction_template_path.exists():
            st.download_button(
                "Download company transaction template",
                transaction_template_path.read_bytes(),
                file_name="company_transaction_lines_template.csv",
                mime="text/csv",
                key="download_company_transactions_template",
            )
        if inventory_template_path.exists():
            st.download_button(
                "Download inventory template",
                inventory_template_path.read_bytes(),
                file_name="company_inventory_snapshot_template.csv",
                mime="text/csv",
                key="download_company_inventory_template",
            )
    currency = "GBP"
    if uploaded_file is not None:
        currency = st.sidebar.selectbox(
            "Currency displayed",
            ["Source currency", "GBP", "USD", "EUR", "INR"],
            index=0,
            key="retail_upload_currency",
        )
    raw_frame = None
    profile = None
    company_result = None
    company_error = None
    inventory_plan = None
    inventory_error = None
    if company_file is not None:
        try:
            with st.spinner("Validating company costs and fitting time-based customer models..."):
                company_result = _cached_company_analysis(company_file.getvalue())
            if inventory_file is not None:
                inventory_plan = _cached_company_inventory_plan(
                    company_file.getvalue(), inventory_file.getvalue()
                )
        except Exception as exc:
            company_error = str(exc)
    elif inventory_file is not None:
        inventory_error = "Upload the cost-enriched company transaction file before adding inventory."
    if uploaded_file is not None:
        try:
            raw_frame = _read_upload(uploaded_file)
            profile = profile_dataframe(raw_frame)
            suggested = suggest_column_mapping(raw_frame.columns)
            with st.sidebar.expander("Map your transaction columns", expanded=True):
                options = ["— Not mapped —"] + [str(column) for column in raw_frame.columns]
                current = {}
                for field, label in (
                    ("transaction_date", "Transaction date"),
                    ("revenue", "Net revenue / amount"),
                    ("quantity", "Quantity"),
                    ("unit_price", "Unit price"),
                    ("customer_id", "Customer ID"),
                    ("product_id", "Product / SKU"),
                    ("order_id", "Order / invoice ID"),
                    ("country", "Country / region"),
                ):
                    preferred = suggested.get(field)
                    index = options.index(preferred) if preferred in options else 0
                    value = st.selectbox(
                        label,
                        options,
                        index=index,
                        key=f"retail_mapping_{field}_{uploaded_file.name}",
                    )
                    current[field] = None if value == options[0] else value
                mapping = current
            normalized, audit = normalize_uploaded_transactions(raw_frame, mapping)
            profile["transaction_audit"] = audit
            analytics = summarize_transactions(normalized)
            dataset_name = uploaded_file.name
            is_reference = False
            model_evidence = {}
        except Exception as exc:
            st.title("Retail Business Intelligence")
            st.error("The uploaded file is not ready for analysis: " + str(exc))
            st.info("Map a transaction date and either a net revenue field or both quantity and unit price.")
            return
    else:
        analytics = _reference_analytics(report)
        dataset_name = report["dataset"]["dataset"]
        currency = report["dataset"].get("currency", "GBP")
        is_reference = True
        evaluation = report["customer_model_evaluation"]["temporal_evaluation"]
        retention = evaluation.get("test_retention_metrics", {})
        revenue = evaluation.get("test_expected_revenue_metrics", {})
        model_evidence = {
            "retention": {
                "average_precision": retention.get("average_precision"),
                "roc_auc": retention.get("roc_auc"),
                "calibration_gap": retention.get("predicted_minus_observed_prevalence"),
            },
            "revenue": {"mae": revenue.get("mae")},
            "recommendations_pass_predictive_benchmarks": bool(
                evaluation.get("recommendations_pass_predictive_benchmarks", False)
            ),
            "revenue_beats_run_rate": bool(
                evaluation.get("baseline_checks", {}).get(
                    "expected_revenue_beats_historical_run_rate_baseline", False
                )
            ),
        }
    forecast = forecast_monthly_revenue(analytics.get("monthly_sales", []), horizon=3)
    forecast["product_demand"] = forecast_product_demand(
        analytics.get("monthly_product_demand", []), horizon=3
    )
    st.title("Customer Profit Intelligence")
    if company_error:
        st.error("Company contribution analysis could not run: " + company_error)
        st.caption("Check the required schema, finance cost fields and minimum mature history in the company data contract.")
    if inventory_error:
        st.warning("Inventory planning could not run: " + inventory_error)
    st.caption(
        f"{dataset_name} · {STAGES.index(stage) + 1}/6 · "
        + ("Uploaded company data" if uploaded_file is not None else "UCI public reference case")
    )
    if stage == STAGES[0]:
        _render_data_stage(report, uploaded_file, raw_frame, profile, analytics)
        if company_result is not None:
            _render_company_data_quality(company_result)
    elif stage == STAGES[1]:
        _render_insights(analytics, currency)
        if company_result is not None:
            _render_company_data_quality(company_result)
    elif stage == STAGES[2]:
        _render_statistics(analytics)
    elif stage == STAGES[3]:
        _render_forecasting(analytics, forecast, model_evidence, currency, is_reference)
        if company_result is not None:
            _render_company_model_evidence(company_result)
        if is_reference:
            _render_public_economics_scenario(report)
    elif stage == STAGES[4]:
        _render_optimization(analytics, forecast, currency, company_result, inventory_plan)
    elif stage == STAGES[5]:
        _render_action_plan(
            analytics, forecast, model_evidence, dataset_name, currency,
            company_result, inventory_plan,
            report.get("public_economics_scenario") if is_reference and company_result is None else None,
        )

    if uploaded_file is not None and stage != STAGES[0]:
        with st.expander("Uploaded dataset profile and column mapping"):
            _render_data_stage(report, uploaded_file, raw_frame, profile, analytics)


if __name__ == "__main__":
    run_dashboard()
