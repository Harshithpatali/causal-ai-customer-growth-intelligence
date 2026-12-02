"""Retail customer intelligence with separate predictive and causal evidence."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "retail_profit_intelligence.json"
SCORES_PATH = ROOT / "reports" / "retail_customer_scores.csv"

st.set_page_config(
    page_title="Retail Profit Intelligence",
    page_icon="🛍️",
    layout="wide",
)
st.title("Customer Profit Intelligence")
st.caption(
    "Observed transaction performance and temporally validated customer forecasts. "
    "Actual contribution and retention impact require company cost data and randomized experiments."
)


def money(value):
    if value is None or pd.isna(value):
        return "—"
    return "£" + format(float(value), ",.2f")


def load_report():
    if not REPORT_PATH.exists():
        return None
    try:
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        st.error("The retail report could not be read: " + str(exc))
        return None


report = load_report()
customer_scores = None
if SCORES_PATH.exists():
    try:
        customer_scores = pd.read_csv(SCORES_PATH, dtype={"customer_id": "string"})
    except Exception as exc:
        st.warning("Customer scores could not be loaded: " + str(exc))

if report is None:
    st.info(
        "The public retail pipeline has not been run in this repository yet. "
        "Run the local pipeline or launch the Retail Profit Intelligence public-data build workflow."
    )
    st.code(
        "pip install -r requirements-dev.txt\n"
        "python scripts/run_retail_profit_pipeline.py",
        language="bash",
    )

if report is not None:
    baseline = report["historical_commercial_baseline"]
    evaluation = report["customer_model_evaluation"]["temporal_evaluation"]
    source = report["dataset"]

    st.subheader("Observed commercial baseline")
    st.caption(
        "Observed transaction window: "
        + baseline["feature_period_start"]
        + " to "
        + baseline["feature_period_end_exclusive"]
        + " (end exclusive). Currency: GBP."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Net sales after returns", money(baseline["net_sales_after_returns"]))
    c2.metric("Gross sales", money(baseline["gross_sales"]))
    c3.metric("Refund share", format(baseline["refund_share_of_gross_sales"] or 0, ".1%"))
    c4.metric("Customers scored", format(baseline["customers_scored"], ","))

    c5, c6, c7 = st.columns(3)
    c5.metric("Positive net invoices", format(baseline["positive_net_invoices"], ","))
    c6.metric("Average positive invoice", money(baseline["average_positive_net_invoice_value"]))
    c7.metric("Historical repeat-customer share", format(baseline["historical_repeat_customer_share"], ".1%"))

    st.subheader("Sales and product performance")
    monthly = pd.DataFrame(baseline.get("monthly_sales", []))
    if not monthly.empty:
        st.line_chart(monthly.set_index("month")[["net_revenue", "gross_revenue"]])
    product_frame = pd.DataFrame(baseline.get("top_products_by_net_sales", []))
    if not product_frame.empty:
        st.write("Top products by net sales in the feature window")
        st.dataframe(product_frame, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Rolling-origin model development")
    rolling = evaluation.get("rolling_origin_validation", {})
    fold_rows = rolling.get("folds", [])
    r1, r2, r3 = st.columns(3)
    r1.metric("Expanding-window folds", format(rolling.get("fold_count", len(fold_rows)), ","))
    r2.metric("Selected retention model", evaluation.get("selected_retention_model", "—"))
    r3.metric("Selected net-revenue model", evaluation.get("selected_revenue_model", "—"))
    if fold_rows:
        selected_retention = evaluation.get("selected_retention_model")
        selected_revenue = evaluation.get("selected_revenue_model")
        compact_folds = []
        for fold in fold_rows:
            retention_fold = fold.get("retention_candidates", {}).get(selected_retention, {})
            revenue_fold = fold.get("revenue_candidates", {}).get(selected_revenue, {})
            compact_folds.append({
                "Validation origin": fold.get("validation_snapshot"),
                "Training snapshots": len(fold.get("training_snapshots", [])),
                "Training rows": fold.get("training_rows"),
                "Validation rows": fold.get("validation_rows"),
                "Retention AP": retention_fold.get("average_precision"),
                "Retention Brier": retention_fold.get("brier_score"),
                "Revenue MAE (GBP)": revenue_fold.get("mae"),
            })
        st.dataframe(pd.DataFrame(compact_folds), use_container_width=True, hide_index=True)
    st.caption(
        "Every fold trains only on earlier snapshots whose 90-day labels have matured. "
        "Candidate selection and calibration use development folds; the final later holdout is never used to fit them."
    )

    st.divider()
    st.subheader("Final untouched temporal holdout")
    retention = evaluation["test_retention_metrics"]
    a, b, c, d = st.columns(4)
    a.metric("Holdout ROC-AUC", format(retention["roc_auc"], ".3f"))
    b.metric("Holdout average precision", format(retention["average_precision"], ".3f"))
    c.metric("Holdout Brier score", format(retention["brier_score"], ".4f"))
    d.metric("Top-decile inactivity lift", format(retention["top_decile_lift"], ".2f") + "×")
    st.caption(
        "Holdout snapshot: "
        + str(evaluation.get("final_holdout_snapshot", report["temporal_protocol"].get("test_snapshot", "—")))
        + " · "
        + format(evaluation.get("test_cohort_n", 0), ",")
        + " customers. The target is no positive-net purchase in the following 90 days; it is a behavioural inactivity proxy, not contractual churn."
    )

    prior_baseline = evaluation.get("test_prior_baseline_metrics", {})
    recency_baseline = evaluation.get("test_recency_baseline_metrics", {})
    expected_revenue = evaluation["test_expected_revenue_metrics"]
    mean_baseline = evaluation["test_mean_baseline_revenue_metrics"]
    run_rate_baseline = evaluation.get("test_historical_run_rate_baseline_revenue_metrics", {})
    zero_baseline = evaluation.get("test_zero_baseline_revenue_metrics", {})
    median_baseline = evaluation.get("test_median_baseline_revenue_metrics", {})
    st.subheader("Direct 90-day net-revenue forecast")
    st.caption(
        "This model directly predicts signed future net revenue for every customer, including return-only outcomes. "
        "It does not multiply a repeat probability by an unstable conditional-value estimate."
    )
    rv1, rv2, rv3 = st.columns(3)
    rv1.metric("Selected model MAE", money(expected_revenue["mae"]))
    rv2.metric("Development-mean MAE", money(mean_baseline["mae"]))
    rv3.metric("Historical run-rate MAE", money(run_rate_baseline.get("mae")))
    rv4, rv5, rv6 = st.columns(3)
    rv4.metric("Zero-revenue MAE", money(zero_baseline.get("mae")))
    rv5.metric("Development-median MAE", money(median_baseline.get("mae")))
    rv6.metric(
        "MAE improvement vs run-rate",
        money(evaluation.get("test_forecast_mae_improvement_vs_run_rate_baseline")),
    )
    st.caption(
        "A lower MAE is better. Net revenue is not contribution margin or profit; all forecast metrics are evaluated on the final time-based holdout."
    )

    st.subheader("Predictive release checks")
    gate_checks = evaluation.get("baseline_checks", {})
    benchmark_labels = {
        "retention_average_precision_beats_random_prevalence": "Retention ranking beats prevalence reference",
        "retention_average_precision_beats_recency_baseline": "Retention ranking beats recency-only model",
        "retention_brier_beats_development_prevalence": "Retention Brier beats development-prior baseline",
        "retention_brier_beats_recency_baseline": "Retention Brier beats recency-only model",
        "retention_probability_calibration_gap_within_10pp": "Retention calibration gap is within 10 percentage points",
        "retention_top_decile_lift_above_one": "Retention top-decile lift exceeds 1.0",
        "expected_revenue_beats_development_mean_baseline": "Revenue forecast beats development-mean baseline",
        "expected_revenue_beats_development_median_baseline": "Revenue forecast beats development-median baseline",
        "expected_revenue_beats_historical_run_rate_baseline": "Revenue forecast beats historical run-rate baseline",
        "expected_revenue_beats_zero_baseline": "Revenue forecast beats zero-revenue baseline",
    }
    failed_checks = [
        label for key, label in benchmark_labels.items()
        if not gate_checks.get(key, False)
    ]
    checks_frame = pd.DataFrame([
        {"Predictive check": label, "Passed": bool(gate_checks.get(key, False))}
        for key, label in benchmark_labels.items()
    ])
    st.dataframe(checks_frame, use_container_width=True, hide_index=True)
    if evaluation.get("recommendations_pass_predictive_benchmarks", False):
        st.success(
            "Predictive benchmark checks passed. This is not evidence of incremental campaign contribution or causal uplift."
        )
    else:
        st.warning(
            "Predictive release gate NOT PASSED. Customer-level retention and revenue recommendations remain disabled. "
            "Failed checks: " + "; ".join(failed_checks)
        )

    st.divider()
    st.subheader("Randomized retention experiment")
    st.write(
        "The public transaction dataset cannot tell us which customers were offered retention campaigns or what those offers changed. "
        "Do not convert inactivity probabilities into treatment effects or campaign ROI."
    )
    st.markdown(
        "The company experiment analysis estimates **incremental 90-day contribution per eligible randomized customer** "
        "using original treatment assignment (intent to treat), including customers with zero purchases."
    )
    st.code(
        "python scripts/analyze_retention_experiment.py "
        "--input /secure/path/retention_experiment.csv "
        "--output /secure/path/retention_experiment_itt.json",
        language="bash",
    )
    st.caption(
        "The input is one row per eligible randomized customer and includes net revenue after discounts/returns, "
        "COGS, fulfilment, payment, service, refund-handling and campaign costs. Keep company data and identifiers out of this public repository."
    )

    st.divider()
    st.subheader("Customer acquisition affordability — assumption only")
    if not evaluation.get("recommendations_pass_predictive_benchmarks", False):
        st.warning(
            "The revenue model has not passed all predictive benchmarks. Treat this calculator as illustrative arithmetic, not an acquisition bid."
        )
    default_revenue = (
        max(0.0, float(customer_scores["predicted_unconditional_revenue_90d"].mean()))
        if customer_scores is not None
        and "predicted_unconditional_revenue_90d" in customer_scores.columns
        else 25.0
    )
    with st.form("acquisition_scenario"):
        typical_revenue = st.number_input(
            "Expected revenue per acquired customer over 90 days (GBP)",
            min_value=0.0, value=default_revenue, step=5.0,
        )
        acquisition_margin = st.slider(
            "Contribution margin assumption",
            min_value=0.05, max_value=0.90, value=0.35, step=0.05,
            key="acquisition_margin",
        )
        lifetime_multiplier = st.number_input(
            "Assumed lifetime-to-90-day contribution multiplier",
            min_value=1.0, value=4.0, step=0.5,
        )
        acquisition_cost = st.number_input(
            "Assumed customer acquisition cost (GBP)",
            min_value=0.0, value=15.0, step=1.0,
        )
        target_ltv_cac = st.number_input(
            "Target contribution LTV:CAC ratio",
            min_value=0.5, value=3.0, step=0.5,
        )
        st.form_submit_button("Calculate CAC affordability")
    from causal_ai.retail_economics import acquisition_unit_economics

    acquisition = acquisition_unit_economics(
        predicted_90d_revenue=typical_revenue,
        contribution_margin=acquisition_margin,
        lifetime_multiplier=lifetime_multiplier,
        acquisition_cost=acquisition_cost,
        target_ltv_cac=target_ltv_cac,
    )
    a1, a2, a3 = st.columns(3)
    a1.metric("Scenario lifetime contribution", money(acquisition["scenario_lifetime_contribution"]))
    a2.metric("Allowable CAC at target ratio", money(acquisition["allowable_cac_under_assumptions"]))
    a3.metric(
        "Scenario LTV:CAC",
        format(acquisition["scenario_ltv_cac"], ".2f") + "×"
        if acquisition["scenario_ltv_cac"] is not None else "—",
    )
    st.caption(
        "The source has no acquisition channel, acquisition spend or long-run customer history. "
        "This is an affordability calculator using assumptions, not observed CAC or LTV."
    )

    st.divider()
    st.subheader("Discount break-even calculator — assumption only")
    with st.form("discount_scenario"):
        discount_margin = st.slider(
            "Assumed contribution margin before discount",
            min_value=0.05, max_value=0.90, value=0.35, step=0.05,
            key="discount_margin",
        )
        discount_rate = st.slider(
            "Proposed discount",
            min_value=0.0, max_value=0.80, value=0.10, step=0.01,
        )
        st.form_submit_button("Calculate required order lift")
    from causal_ai.retail_economics import discount_break_even

    discount_result = discount_break_even(discount_margin, discount_rate)
    if discount_result["feasible"]:
        st.metric(
            "Required order-volume lift to preserve contribution",
            format(discount_result["required_order_lift"], ".1%"),
        )
    else:
        st.error(discount_result["interpretation"])
    st.caption(
        "This is unit-economics arithmetic, not estimated price elasticity. The transaction dataset has no randomized price assignment."
    )

    st.divider()
    st.subheader("Data governance and evidence limits")
    st.write(
        "Dataset: **" + str(source["dataset"]) + "** · Licence: **"
        + str(source["license"]) + "** · Currency: **GBP**"
    )
    st.markdown(
        "- [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii)\n"
        "- [Rolling-origin model evaluation](../reports/RETAIL_PROFIT_INTELLIGENCE.md)\n"
        "- [Company data contract](../docs/RETAIL_COMPANY_DATA_CONTRACT.md)\n"
        "- [Randomized experiment protocol](../docs/RETAIL_RANDOMIZED_EXPERIMENT_PROTOCOL.md)\n"
        "- [Commercial data requirements](../reports/RETAIL_DATA_REQUIREMENTS.md)"
    )

else:
    st.subheader("Business capabilities")
    st.markdown(
        "- Observed customer, product, sales and return analytics\n"
        "- Expanding-window retention risk validation and calibration\n"
        "- Direct 90-day net-revenue forecasting with baseline comparisons\n"
        "- Randomized retention experiment analysis for company data\n"
        "- CAC affordability and discount break-even arithmetic"
    )
    st.warning(
        "The public dataset has no COGS, acquisition costs, randomized campaign assignments or offer outcomes. "
        "Actual contribution and causal retention impact require company data."
    )
