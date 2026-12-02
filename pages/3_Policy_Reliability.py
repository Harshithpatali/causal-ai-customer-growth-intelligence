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
    })

if rows:
    frame = pd.DataFrame(rows).sort_values("Difference ($/customer)")
    st.dataframe(frame.round(4), use_container_width=True, hide_index=True)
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
        "- Values are estimated spend per customer using the known randomized assignment probability.\n"
        "- A confidence interval crossing zero does not establish a policy advantage.\n"
        "- Bootstrap score bands measure model-training sensitivity, not formal individual causal-effect confidence intervals.\n"
        "- Delivery costs and contribution margins are not in the dataset, so these are not profit estimates."
    )
