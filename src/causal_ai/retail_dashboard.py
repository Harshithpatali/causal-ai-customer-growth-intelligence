"""Retail business intelligence dashboard with evidence-aware decision support."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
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
from causal_ai.retail_data import load_online_retail_ii
from causal_ai.retail_stakeholder import (
    build_stakeholder_context,
    generate_stakeholder_explanation,
)

st.set_page_config(
    page_title="Retail Growth Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

REPORT_PATH = ROOT / "reports" / "generated" / "retail_profit_intelligence.json"



def _reference_analytics(report):
    """Return a stable analytics view for a previously generated aggregate report."""
    baseline = report.get("historical_commercial_baseline", {})
    commercial = report.get("commercial_analytics", {})
    source = report.get("dataset", {})
    kpis = dict(commercial.get("kpis", {}))
    kpis.update({
        "rows": source.get("valid_customer_transaction_lines"),
        "invoices": source.get("unique_invoices"),
        "products": source.get("unique_products"),
        "date_start": source.get("date_min"),
        "date_end": source.get("date_max"),
    })
    fallbacks = {
        "gross_sales": baseline.get("gross_sales"),
        "net_sales": baseline.get("net_sales_after_returns"),
        "refund_value": baseline.get("refund_value"),
        "refund_share": baseline.get("refund_share_of_gross_sales"),
        "average_positive_invoice": baseline.get("average_positive_net_invoice_value"),
        "repeat_customer_share": baseline.get("historical_repeat_customer_share"),
        "average_customer_net_revenue": baseline.get("mean_all_time_net_revenue_per_scored_customer"),
    }
    for key, value in fallbacks.items():
        kpis.setdefault(key, value)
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

def money(value: float | None, currency: str = "GBP") -> str:
    if value is None or pd.isna(value):
        return "—"
    symbols = {"GBP": "£", "USD": "$", "EUR": "€", "INR": "₹"}
    return f"{symbols.get(currency, currency + ' ')}{float(value):,.2f}"


def pct(value: float | None) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value):.1%}"


def load_reference():
    if not REPORT_PATH.exists():
        return None
    try:
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_data(show_spinner="Loading and validating UCI Online Retail II…", max_entries=2)
def load_public_data(path: str):
    frame, profile = load_online_retail_ii(path=path, download=True)
    return frame, profile


def parse_upload(uploaded):
    suffix = Path(uploaded.name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(uploaded, low_memory=False)
    book = pd.read_excel(uploaded, sheet_name=None, engine="openpyxl")
    usable = [frame for frame in book.values() if frame is not None and not frame.empty]
    if not usable:
        raise ValueError("The workbook contains no non-empty worksheets.")
    return pd.concat(usable, ignore_index=True)


def action_plan(analytics: dict, forecast: dict) -> list[dict]:
    kpis = analytics["kpis"]
    actions = []
    refund_share = kpis.get("refund_share")
    if refund_share is not None and refund_share > 0.05:
        actions.append({
            "priority": "High",
            "finding": f"Returns/refunds account for {refund_share:.1%} of gross sales.",
            "action": "Inspect return reasons and high-refund SKUs; validate descriptions, quality and fulfilment handling before increasing promotion.",
            "kpi": "Refund value / gross sales",
            "evidence": "Observed transaction records",
        })
    products = analytics.get("top_products_by_net_sales", [])
    if products:
        row = products[0]
        actions.append({
            "priority": "Medium",
            "finding": f"{row.get('description', row.get('stock_code'))} leads the selected period by net sales.",
            "action": "Review SKU-level availability, unit economics and supplier risk before expanding exposure.",
            "kpi": "SKU net sales, return rate and contribution margin",
            "evidence": "Observed sales; margin unavailable",
        })
    segments = analytics.get("customer_segments", [])
    if segments:
        top = max(segments, key=lambda item: item.get("net_revenue", 0))
        actions.append({
            "priority": "Medium",
            "finding": f"{top.get('segment', 'A customer segment')} contributes the largest observed segment revenue.",
            "action": "Examine cohort retention and order cadence; test any retention intervention with a randomized control group.",
            "kpi": "90-day repeat purchase and incremental contribution",
            "evidence": "Descriptive customer history; causal effect not identified",
        })
    if forecast.get("available"):
        actions.append({
            "priority": "Medium",
            "finding": f"The selected monthly forecast is {forecast.get('selected_method')} (backtest MAE {money(forecast.get('validation_mae'))}).",
            "action": "Use as a planning reference only; review forecast bias and compare against actuals each month.",
            "kpi": "Monthly WAPE and signed forecast bias",
            "evidence": "Time-ordered forecast backtest",
        })
    if not actions:
        actions.append({
            "priority": "High",
            "finding": "No sufficiently supported commercial opportunity was identified automatically.",
            "action": "Confirm source definitions and add product cost, fulfilment and operational context before financial prioritization.",
            "kpi": "Data completeness and finance-approved contribution",
            "evidence": "Evidence readiness",
        })
    return actions


def render_overview(transactions: pd.DataFrame, profile: dict, analytics: dict):
    st.header("Executive overview")
    st.caption(
        f"{profile['dataset']} · dataset {profile['dataset_id']} · "
        f"{profile['date_min']} to {profile['date_max']} · currency {profile['currency']}"
    )
    kpis = analytics["kpis"]
    a, b, c, d, e = st.columns(5)
    a.metric("Net sales", money(kpis["net_sales"]))
    b.metric("Gross sales", money(kpis["gross_sales"]))
    c.metric("Refund share", pct(kpis["refund_share"]))
    d.metric("Invoices", f"{kpis['invoices']:,}")
    e.metric("Customers", f"{kpis['customers']:,}")
    st.info(
        "Observed transaction data supports sales and return analysis. It does not contain "
        "COGS, operating costs or campaign assignment, so this dashboard does not label net "
        "sales as profit or predictive scores as incremental campaign lift."
    )
    left, right = st.columns([1.6, 1])
    monthly = pd.DataFrame(analytics["monthly_sales"])
    with left:
        st.subheader("Monthly commercial performance")
        if not monthly.empty:
            fig = px.line(
                monthly, x="month",
                y=["gross_revenue", "net_revenue"],
                markers=True,
                labels={"value": "GBP", "month": "Month", "variable": "Measure"},
            )
            st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Source quality")
        quality = pd.DataFrame([
            {"Check": "Source rows", "Count": profile["rows_read"]},
            {"Check": "Valid customer lines", "Count": profile["valid_customer_transaction_lines"]},
            {"Check": "Missing customer IDs", "Count": profile["rows_missing_customer_id"]},
            {"Check": "Duplicate source rows", "Count": profile["duplicate_source_rows"]},
            {"Check": "Excluded rows", "Count": profile["rows_excluded_by_validation"]},
        ])
        st.dataframe(quality, use_container_width=True, hide_index=True)
    st.caption(
        "Returns and cancellation lines are retained as signed negative sales. "
        "Outliers are diagnostic flags and are not automatically deleted."
    )


def render_products(analytics: dict):
    st.header("Product and market intelligence")
    left, right = st.columns(2)
    products = pd.DataFrame(analytics["top_products_by_net_sales"])
    countries = pd.DataFrame(analytics["country_performance"])
    with left:
        st.subheader("Top products by net sales")
        if not products.empty:
            fig = px.bar(
                products.head(12).sort_values("net_revenue"),
                x="net_revenue", y="description", orientation="h",
                color="refund_share",
                labels={"net_revenue": "Net sales (GBP)", "description": "Product", "refund_share": "Refund share"},
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(products.head(12), use_container_width=True, hide_index=True)
    with right:
        st.subheader("Country performance")
        if not countries.empty:
            fig = px.bar(
                countries.head(10).sort_values("net_revenue"),
                x="net_revenue", y="country", orientation="h",
                labels={"net_revenue": "Net sales (GBP)", "country": "Market"},
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(countries.head(10), use_container_width=True, hide_index=True)


def render_customer(analytics: dict):
    st.header("Customer behaviour")
    segments = pd.DataFrame(analytics.get("customer_segments", []))
    cohorts = pd.DataFrame(analytics.get("cohort_retention", []))
    left, right = st.columns(2)
    with left:
        st.subheader("Historical customer segments")
        if not segments.empty:
            st.dataframe(segments, use_container_width=True, hide_index=True)
        else:
            st.caption("Customer segment summaries are not available for this data view.")
    with right:
        st.subheader("Cohort retention")
        if not cohorts.empty:
            st.dataframe(cohorts, use_container_width=True, hide_index=True)
        else:
            st.caption("Cohort retention could not be estimated from the selected inputs.")
    st.warning(
        "A no-purchase window is a behavioural inactivity proxy, not a contractual churn "
        "label. Customer propensity estimates cannot establish the effect of contacting a customer."
    )


def render_forecasting(transactions: pd.DataFrame):
    st.header("Forecasting and model validation")
    st.write(
        "Forecasts should be compared with simple baselines using time-ordered backtests. "
        "A sophisticated model is not useful unless it improves on the baseline and remains stable."
    )
    horizon = st.slider("Forecast horizon (months)", 1, 6, 3)
    result = forecast_monthly_revenue(transactions, horizon_months=horizon)
    if result.get("available"):
        a, b, c = st.columns(3)
        a.metric("Method", result.get("selected_method", "—"))
        b.metric("Validation MAE", money(result.get("validation_mae")))
        c.metric("Validation WAPE", pct(result.get("validation_wape")))
        history = pd.DataFrame(result.get("history", []))
        future = pd.DataFrame(result.get("forecast", []))
        if not history.empty:
            history["series"] = "Observed history"
        if not future.empty:
            future["series"] = "Forecast"
        plot = pd.concat([history, future], ignore_index=True)
        if not plot.empty:
            fig = px.line(plot, x="month", y="net_revenue", color="series", markers=True)
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(future, use_container_width=True, hide_index=True)
    else:
        st.warning(result.get("reason", "Insufficient history to forecast."))

    st.subheader("Top-SKU demand outlook")
    demand = forecast_product_demand(transactions, horizon_months=3)
    if demand:
        demand_frame = pd.DataFrame(demand)
        st.dataframe(demand_frame, use_container_width=True, hide_index=True)
    else:
        st.caption("Not enough history is available to produce SKU demand forecasts.")


def render_economics(analytics: dict):
    st.header("Profitability: what is known and what must be collected")
    st.write(
        "The public source contains selling prices and quantities, but no cost of goods sold "
        "or variable operating expense. The following tool is a scenario calculator, not "
        "an estimate of actual company profit."
    )
    kpis = analytics["kpis"]
    gross = float(kpis.get("gross_sales") or 0.0)
    refunds = float(kpis.get("refund_value") or 0.0)
    net = float(kpis.get("net_sales") or 0.0)
    cogs_rate = st.slider("Illustrative COGS rate", 0.30, 0.90, 0.63, 0.01)
    fulfilment = st.number_input("Illustrative fulfilment cost per positive invoice (GBP)", 0.0, 100.0, 3.50, 0.25)
    payment_rate = st.slider("Illustrative payment fee rate", 0.0, 0.08, 0.02, 0.005)
    positive_invoices = int(kpis.get("positive_invoices", 0))
    scenario_contribution = net - (gross * cogs_rate) - positive_invoices * fulfilment - gross * payment_rate
    st.metric("Illustrative contribution scenario", money(scenario_contribution))
    st.caption(
        "Scenario arithmetic only: net sales minus assumed COGS on gross sales, "
        "assumed fulfilment on positive invoices, and assumed payment fees. "
        "It excludes tax, overhead, financing and any finance-approved cost ledger."
    )
    st.subheader("Break-even discount sensitivity")
    current_aov = float(kpis.get("average_positive_invoice") or 0.0)
    discount = st.slider("Illustrative discount rate", 0.0, 0.40, 0.10, 0.01)
    price_after_discount = current_aov * (1 - discount)
    margin_per_order_before_discount = current_aov * (1 - cogs_rate) - fulfilment - current_aov * payment_rate
    margin_per_order_after_discount = price_after_discount * (1 - cogs_rate) - fulfilment - price_after_discount * payment_rate
    if margin_per_order_after_discount > 0 and margin_per_order_before_discount > 0:
        break_even_lift = margin_per_order_before_discount / margin_per_order_after_discount - 1
        st.metric("Required order-volume lift to preserve scenario contribution", pct(break_even_lift))
    else:
        st.warning("The current assumptions produce non-positive scenario contribution per order.")
    st.info(
        "This calculator does not estimate price elasticity, customer response or an optimal "
        "discount. Estimate response using a randomized price/offer experiment and finance-approved costs."
    )


def render_actions(analytics: dict, forecast: dict):
    st.header("Decision brief")
    actions = action_plan(analytics, forecast)
    for item in sorted(actions, key=lambda row: {"High": 0, "Medium": 1, "Low": 2}.get(row["priority"], 3)):
        with st.container(border=True):
            st.caption(f"{item['priority']} priority · {item['evidence']}")
            st.markdown(f"**Finding:** {item['finding']}")
            st.markdown(f"**Proposed action:** {item['action']}")
            st.markdown(f"**Measure:** {item['kpi']}")
    st.subheader("Data required for decisions about incremental profit")
    st.markdown(
        "- SKU-level COGS and returns recovery\n"
        "- Fulfilment, payment, service and return-processing costs\n"
        "- Inventory on-hand, open purchase orders and stockout periods\n"
        "- Customer acquisition channel, campaign spend and contact cost\n"
        "- Randomized offer assignment and outcomes for every eligible customer"
    )


def render_groq(analytics: dict, forecast: dict, profile: dict):
    st.header("AI-assisted executive narrative")
    st.caption("Groq is used for summarization only. Python-derived metrics remain the source of truth.")
    if st.button("Generate management brief with Groq", type="primary"):
        try:
            monthly = analytics["monthly_sales"]
            products = analytics["top_products_by_net_sales"]
            markets = analytics["country_performance"]
            actions = action_plan(analytics, forecast)
            context = build_stakeholder_context(
                dataset_name=profile["dataset"],
                kpis=analytics["kpis"],
                monthly_sales=monthly,
                top_products=products,
                country_performance=markets,
                forecast=forecast,
                model_evidence={
                    "customer_model_available": False,
                    "causal_uplift_available": False,
                    "reason": "This dashboard run contains no randomized intervention data.",
                },
                action_plan=actions,
                evidence_limits=[
                    "UCI Online Retail II contains no COGS or operating-cost ledger; net sales are not profit.",
                    "No randomized marketing assignment, offer exposure or acquisition costs are present.",
                    "Forecasts are conditional on historical recorded sales and are not stockout adjusted.",
                    "A 90-day no-purchase target is a behavioural proxy, not contractual churn.",
                ],
            )
            st.session_state["groq_management_brief"] = generate_stakeholder_explanation(context)
        except Exception as exc:
            st.error(f"Could not generate the Groq brief: {exc}")
    if st.session_state.get("groq_management_brief"):
        st.markdown(st.session_state["groq_management_brief"])


def main():
    st.title("Retail Growth & Profit Intelligence")
    st.caption("From a million-row transaction ledger to commercial evidence, forecasts and decisions.")
    with st.sidebar:
        st.header("Analysis source")
        source_mode = st.radio("Dataset", ["UCI Online Retail II", "Upload transactions"], index=0)
        uploaded = None
        if source_mode == "Upload transactions":
            uploaded = st.file_uploader("CSV or Excel transaction data", type=["csv", "xlsx", "xls"])
        st.divider()
        st.caption("Public source: UCI dataset 502 · CC BY 4.0")
        st.caption("Currency: GBP for the reference dataset")

    try:
        if source_mode == "UCI Online Retail II":
            path = str(ROOT / "data" / "raw" / "online_retail_ii.xlsx")
            transactions, profile = load_public_data(path)
            profile = {**profile, "rows": profile["valid_customer_transaction_lines"]}
            transactions = transactions.copy()
        else:
            if uploaded is None:
                st.info("Upload a transaction file to begin. The file is analysed in memory.")
                return
            raw = parse_upload(uploaded)
            mapping = suggest_column_mapping(raw.columns)
            st.subheader("Review source-field mapping")
            mapping_cols = st.columns(3)
            mapping_options = ["(not available)", *[str(column) for column in raw.columns]]
            for i, field in enumerate(mapping):
                default = mapping_options.index(mapping[field]) if mapping[field] in mapping_options else 0
                selection = mapping_cols[i % 3].selectbox(field.replace("_", " ").title(), mapping_options, index=default, key=f"map_{field}")
                mapping[field] = None if selection == "(not available)" else selection
            transactions, audit = normalize_uploaded_transactions(raw, mapping)
            profile = {
                "dataset": uploaded.name,
                "dataset_id": "user_upload",
                "currency": "Source currency",
                "rows_read": len(raw),
                "valid_customer_transaction_lines": len(transactions),
                "rows_missing_customer_id": int(transactions["customer_id"].isna().sum()),
                "duplicate_source_rows": int(raw.duplicated().sum()),
                "rows_excluded_by_validation": audit["rows_excluded"],
                "date_min": transactions["invoice_date"].min().date().isoformat(),
                "date_max": transactions["invoice_date"].max().date().isoformat(),
            }
            st.subheader("Upload data-quality profile")
            st.dataframe(pd.DataFrame(profile_dataframe(raw)["column_profile"]), use_container_width=True, hide_index=True)
            st.json(audit)
            if transactions["customer_id"].notna().sum() == 0:
                st.warning("No customer identifier is mapped: customer-level analysis is unavailable.")

        analytics = summarize_transactions(transactions)
        currency = profile.get("currency", "GBP")
        pages = st.tabs([
            "Executive overview",
            "Products & markets",
            "Customers",
            "Forecasts",
            "Profit scenarios",
            "Decision brief",
            "Groq narrative",
        ])
        with pages[0]:
            render_overview(transactions, profile, analytics)
        with pages[1]:
            render_products(analytics)
        with pages[2]:
            render_customer(analytics)
        with pages[3]:
            render_forecasting(transactions)
        with pages[4]:
            render_economics(analytics)
        with pages[5]:
            forecast = forecast_monthly_revenue(transactions, horizon_months=3)
            render_actions(analytics, forecast)
        with pages[6]:
            forecast = forecast_monthly_revenue(transactions, horizon_months=3)
            render_groq(analytics, forecast, profile)
    except Exception as exc:
        st.error(f"Analysis could not be completed: {exc}")
        st.exception(exc)


if __name__ == "__main__":
    main()
