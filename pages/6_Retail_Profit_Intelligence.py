"""Retail customer profit intelligence: value, retention and scenario planning."""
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
    "E-commerce decision support built on public transaction data. "
    "Historical sales are observed; contribution, retention impact and acquisition economics are scenarios."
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
        "Run the local pipeline or launch the Retail Profit Intelligence public-data build workflow in GitHub Actions."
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

    st.subheader("Commercial baseline")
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
    st.subheader("90-day retention risk — temporal holdout")
    retention = evaluation["test_retention_metrics"]
    a, b, c, d = st.columns(4)
    a.metric("Test ROC-AUC", format(retention["roc_auc"], ".3f"))
    b.metric("Test average precision", format(retention["average_precision"], ".3f"))
    c.metric("Test Brier score", format(retention["brier_score"], ".4f"))
    d.metric("Top-decile churn lift", format(retention["top_decile_lift"], ".2f") + "×")
    st.write(
        "Selected model: **"
        + evaluation["selected_retention_model"]
        + "** · Selection metric: validation average precision · "
        + format(evaluation["test_cohort_n"], ",")
        + " customers in the later test snapshot."
    )
    st.caption(
        "The target is no positive-net purchase in the next 90 days. This is a behavioural "
        "inactivity proxy, not contractual churn. Predicting inactivity is not the same as "
        "proving that a retention offer will change a customer's behaviour."
    )

    expected_revenue = evaluation["test_expected_revenue_metrics"]
    mean_baseline = evaluation["test_mean_baseline_revenue_metrics"]
    r1, r2, r3 = st.columns(3)
    r1.metric("90-day expected-revenue MAE", money(expected_revenue["mae"]))
    r2.metric("Mean baseline MAE", money(mean_baseline["mae"]))
    r3.metric(
        "MAE improvement vs baseline",
        money(evaluation["test_forecast_mae_improvement_vs_mean_baseline"]),
    )
    st.caption(
        "Revenue is a predictive target that includes signed returns. It is not contribution "
        "margin, profit, or a causal estimate."
    )

    st.subheader("Simple-baseline checks")
    prior_baseline = evaluation.get("test_prior_baseline_metrics", {})
    recency_baseline = evaluation.get("test_recency_baseline_metrics", {})
    conditional_metrics = evaluation.get("test_conditional_revenue_metrics") or {}
    conditional_baselines = evaluation.get("test_conditional_revenue_candidate_metrics", {})
    median_conditional = conditional_baselines.get("conditional_median_baseline", {})
    run_rate_baseline = evaluation.get("test_historical_run_rate_baseline_revenue_metrics", {})
    gate_checks = evaluation.get("baseline_checks", {})
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Prior Brier baseline", format(prior_baseline.get("brier_score", float("nan")), ".4f"))
    q2.metric("Recency-only AP", format(recency_baseline.get("average_precision", float("nan")), ".3f"))
    q3.metric("Conditional revenue MAE", money(conditional_metrics.get("mae")))
    q4.metric("Median conditional MAE", money(median_conditional.get("mae")))
    zero_baseline = evaluation.get("test_zero_baseline_revenue_metrics", {})
    q5, q6, q7 = st.columns(3)
    q5.metric("Expected-revenue run-rate MAE", money(run_rate_baseline.get("mae")))
    q6.metric("Zero-revenue baseline MAE", money(zero_baseline.get("mae")))
    q7.metric(
        "MAE improvement vs run-rate",
        money(evaluation.get("test_forecast_mae_improvement_vs_run_rate_baseline")),
    )
    benchmark_labels = {
        "retention_average_precision_beats_random_prevalence": "Retention ranking beats prevalence baseline",
        "retention_average_precision_beats_recency_baseline": "Retention ranking beats recency-only model",
        "retention_brier_beats_development_prevalence": "Retention Brier beats development-prior baseline",
        "retention_brier_beats_recency_baseline": "Retention Brier beats recency-only model",
        "retention_probability_calibration_gap_within_10pp": "Retention probability calibration gap is within 10 percentage points",
        "retention_top_decile_lift_above_one": "Retention top-decile lift exceeds 1.0",
        "conditional_revenue_beats_median_baseline": "Conditional revenue beats median baseline",
        "expected_revenue_beats_development_mean_baseline": "Expected revenue beats development-mean baseline",
        "expected_revenue_beats_historical_run_rate_baseline": "Expected revenue beats historical run-rate baseline",
        "expected_revenue_beats_zero_baseline": "Expected revenue beats zero-revenue baseline",
    }
    failed_checks = [
        label for key, label in benchmark_labels.items()
        if not gate_checks.get(key, False)
    ]
    if evaluation.get("recommendations_pass_predictive_benchmarks", False):
        st.success(
            "All predictive benchmark checks passed on the historical holdout. "
            "This still does not establish incremental campaign contribution or causal uplift."
        )
    else:
        st.warning(
            "Predictive benchmark gate NOT PASSED. Customer-level retention allocations are "
            "withheld. Failed checks: " + "; ".join(failed_checks)
        )

    st.divider()
    st.subheader("Retention campaign budget planner")
    if customer_scores is not None and not customer_scores.empty:
        with st.form("retention_scenario"):
            left, right = st.columns(2)
            with left:
                margin = st.slider(
                    "Contribution margin assumption",
                    min_value=0.05, max_value=0.90, value=0.35, step=0.05,
                )
                save_rate = st.slider(
                    "Assumed save rate among contacted at-risk customers",
                    min_value=0.0, max_value=0.50, value=0.10, step=0.01,
                )
            with right:
                contact_cost = st.number_input(
                    "Cost per retention contact (GBP)",
                    min_value=0.0, value=0.25, step=0.05,
                )
                budget = st.number_input(
                    "Retention campaign budget (GBP)",
                    min_value=0.0, value=1000.0, step=100.0,
                )
            st.form_submit_button("Calculate scenario allocation")

        from causal_ai.retail_economics import allocate_retention_budget

        if not evaluation.get("recommendations_pass_predictive_benchmarks", False):
            st.warning(
                "Allocation output is withheld because the predictive models have not passed "
                "all simple-baseline checks. This panel is not currently a customer targeting recommendation."
            )
        else:
            allocation = allocate_retention_budget(
                customer_scores,
                budget=budget,
                contribution_margin=margin,
                assumed_save_rate=save_rate,
                contact_cost=contact_cost,
            )
            roi = (
                allocation["expected_net_contribution"] / allocation["marketing_cost"]
                if allocation["marketing_cost"] > 0 else None
            )
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Customers selected", format(allocation["customers_targeted"], ","))
            s2.metric("Campaign spend", money(allocation["marketing_cost"]))
            s3.metric("Scenario net contribution", money(allocation["expected_net_contribution"]))
            s4.metric("Scenario contribution ROI", format(roi, ".2f") + "×" if roi is not None else "—")
            selected = allocation["selected"]
            selected_columns = [
                "customer_id",
                "probability_of_churn_90d",
                "predicted_revenue_if_repeat_90d",
                "scenario_incremental_revenue",
                "expected_net_contribution",
            ]
            st.dataframe(
                selected[selected_columns].head(25),
                use_container_width=True,
                hide_index=True,
            )
            st.warning(
                "This is a scenario allocator, not an experimentally validated retention policy. "
                "The save rate is an input assumption. Do not send offers based on these scores "
                "until a randomized retention test measures incremental contribution."
            )
        st.caption(
            "The saved customer-score file is generated from the public UCI sample. "
            "Never commit or publicly expose real company customer-level scores or identifiers."
        )
    else:
        st.info(
            "Customer-level scores are not available. Run the public-data pipeline locally "
            "to generate the customer-score file for scenario allocation."
        )

    st.divider()
    st.subheader("Customer acquisition affordability")
    if not evaluation.get("recommendations_pass_predictive_benchmarks", False):
        st.warning(
            "The predictive revenue model has not passed all simple-baseline checks. "
            "Treat CAC affordability figures below as illustrative arithmetic, not an acquisition bid."
        )
    default_revenue = (
        float(customer_scores["predicted_unconditional_revenue_90d"].mean())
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
            "Contribution margin for acquisition scenario",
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
        "This is an affordability calculator using explicit assumptions, not observed CAC or LTV."
    )

    st.divider()
    st.subheader("Discount break-even calculator")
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
        "This is unit-economics arithmetic, not estimated price elasticity. The transaction "
        "dataset has no randomized price or discount assignment."
    )

    st.divider()
    st.subheader("Data governance and evidence limits")
    st.write(
        "Dataset: **" + str(source["dataset"]) + "** · Licence: **"
        + str(source["license"]) + "** · Currency: **GBP**"
    )
    st.markdown(
        "- [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii)\n"
        "- [Research and model limitations](../reports/RETAIL_PROFIT_INTELLIGENCE.md)\n"
        "- [Commercial data requirements](../reports/RETAIL_DATA_REQUIREMENTS.md)"
    )

else:
    st.subheader("Business capabilities")
    st.markdown(
        "- Customer value and RFM analytics\n"
        "- 90-day repeat-purchase and behavioural churn risk\n"
        "- Budget-constrained retention scenarios\n"
        "- CAC affordability and payback scenarios\n"
        "- Discount break-even analysis\n"
        "- Product and return performance"
    )
    st.warning(
        "COGS, acquisition costs, marketing exposure and randomized offer outcomes are not in "
        "the public dataset. The commercial profit layer must remain scenario-based until those "
        "inputs are supplied."
    )
