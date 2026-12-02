"""Subgroup policy and ranking reliability report."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

REPORT_PATH = Path("reports/policy_reliability.json")


@st.cache_data
def load_report():
    if not REPORT_PATH.exists():
        return None
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


st.set_page_config(page_title="Policy reliability", page_icon="📊", layout="wide")
st.title("Policy reliability")
st.caption(
    "How one globally ranked targeting policy behaves across customer groups, "
    "and how sensitive its customer rankings are to the training sample."
)

report = load_report()
if report is None:
    st.info(
        "The reliability report has not been generated yet. Run "
        "`python scripts/run_policy_reliability.py --bootstrap 100`."
    )
    st.stop()

design = report["design"]
st.caption(
    f"{design['n_total']:,} records · {design['n_train']:,} train · "
    f"{design['n_holdout']:,} holdout · {design['contact_fraction']:.0%} contact budget"
)

overall = report.get("overall_policy_comparison")
if overall:
    st.subheader("Business decision")
    delta = overall["difference"]
    left, right = st.columns([1, 2])
    left.metric(
        "Policy vs email everyone",
        f"${delta['difference_per_customer']:.3f} / customer",
        help="Estimated incremental spend per eligible customer at the selected contact budget.",
    )
    left.caption(
        f"95% bootstrap interval: ${delta['ci_lower']:.3f} to ${delta['ci_upper']:.3f}"
    )
    right.info(overall["business_interpretation"])
    st.caption(
        f"Policy value: ${overall['global_policy_value_ipw']:.3f} per customer · "
        f"Email everyone: ${overall['email_everyone_value_ipw']:.3f} per customer · "
        f"Contact share: {overall['contact_share']:.1%}. "
        "These are estimated spend values, not profit."
    )
else:
    st.warning(
        "This report predates the overall policy comparison. Re-run "
        "`python scripts/run_policy_reliability.py --bootstrap 100`."
    )

st.subheader("Policy value across contact budgets")
budget_report = report.get("budget_evaluation", {})
budget_rows = budget_report.get("results", [])
if budget_rows:
    budget_frame = pd.DataFrame([{
        "Contact budget": row["contact_budget"],
        "Realized contact share": row["realized_contact_share"],
        "Policy value ($/eligible customer)": row["policy_value_ipw"],
        "Email everyone ($/eligible customer)": row["email_everyone_value_ipw"],
        "Difference ($/eligible customer)": row["difference_vs_email_everyone"]["difference_per_customer"],
        "95% CI lower": row["difference_vs_email_everyone"]["ci_lower"],
        "95% CI upper": row["difference_vs_email_everyone"]["ci_upper"],
        "Top-budget Jaccard": row["ranking_stability"]["mean_top_budget_jaccard"],
    } for row in budget_rows])
    st.dataframe(budget_frame.round(4), use_container_width=True, hide_index=True)
    st.plotly_chart(
        px.line(
            budget_frame,
            x="Contact budget",
            y="Difference ($/eligible customer)",
            markers=True,
            title="Policy minus email-everyone by contact budget",
        ),
        use_container_width=True,
    )
    st.caption(
        "Each row applies a different top-k cutoff to the same globally trained ranking. "
        "Intervals are paired bootstrap intervals for historical IPW spend contrasts; "
        "they do not establish contribution-margin improvement."
    )
else:
    st.warning("Budget evaluations are missing. Re-run the policy reliability pipeline.")

st.subheader("Ranking stability")
stability = report["ranking_stability"]
a, b, c, d = st.columns(4)
a.metric("Mean rank correlation", f"{stability['mean_spearman_with_point_ranking']:.3f}")
b.metric("Top-budget overlap", f"{stability['mean_top_budget_jaccard']:.1%}")
c.metric("Median score-band width", f"${stability['median_customer_score_band_width']:.3f}")
d.metric("Intervals crossing zero", f"{stability['share_with_bootstrap_interval_crossing_zero']:.1%}")
st.caption(stability["interpretation"])

st.subheader("Global policy by customer subgroup")
dimension = st.selectbox(
    "Customer grouping",
    list(report["global_policy_by_subgroup"]),
)
rows = []
for label, values in report["global_policy_by_subgroup"][dimension].items():
    contrast = values["global_policy_minus_email_everyone"]
    rows.append({
        "Customer group": label,
        "Customers": values["n"],
        "Global policy contact share": values["contact_share"],
        "Global policy value ($/customer)": values["global_policy_value_ipw"],
        "Email everyone value ($/customer)": values["email_everyone_value_ipw"],
        "Difference ($/customer)": contrast["difference_per_customer"],
        "95% CI lower": contrast["ci_lower"],
        "95% CI upper": contrast["ci_upper"],
        "Decision signal": (
            "Promising; prospective test needed"
            if contrast["ci_lower"] > 0
            else "Underperforms email everyone"
            if contrast["ci_upper"] < 0
            else "Inconclusive; retain baseline"
        ),
    })

if rows:
    frame = pd.DataFrame(rows).sort_values("Difference ($/customer)")
    st.dataframe(frame.round(4), use_container_width=True, hide_index=True)
    st.caption(
        "Decision signals are exploratory subgroup diagnostics. They are not "
        "deployment permissions and have not been adjusted for multiple comparisons."
    )
    st.plotly_chart(
        px.bar(
            frame,
            x="Difference ($/customer)",
            y="Customer group",
            orientation="h",
            error_x=frame["95% CI upper"] - frame["Difference ($/customer)"],
            error_x_minus=frame["Difference ($/customer)"] - frame["95% CI lower"],
            title="Global policy minus emailing everyone",
        ),
        use_container_width=True,
    )
else:
    st.info("No groups met the minimum sample-size requirement.")

with st.expander("How to read this page"):
    st.markdown(
        "- The policy is ranked once across the complete holdout; it is not re-ranked within each subgroup.\n"
        "- Values are estimated spend per eligible customer using the known randomized assignment probability.\n"
        "- If the interval includes zero, the result is inconclusive; prefer the simpler email-everyone baseline.\n"
        "- A positive subgroup result is a hypothesis for a prospective randomized test, not a targeting rule.\n"
        "- Subgroup comparisons are exploratory and have no multiple-comparison correction.\n"
        "- Bootstrap score bands measure training-sample sensitivity, not formal individual causal-effect confidence intervals.\n"
        "- Delivery costs and contribution margins are not in the dataset, so these are not profit estimates."
    )
