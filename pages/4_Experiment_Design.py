"""Frozen candidate policy and prospective experiment design dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

SPEC_PATH = Path("reports/frozen_policy_spec.json")
DESIGN_PATH = Path("reports/policy_experiment_design.json")
PROTOCOL_PATH = Path("reports/prospective_policy_experiment_protocol.md")


@st.cache_data
def read_json(path: str):
    file = Path(path)
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else None


st.set_page_config(page_title="Experiment Design", page_icon="🧪", layout="wide")
st.title("Frozen policy & prospective experiment")
st.caption(
    "Versioned candidate targeting policy, randomized test design and business "
    "measurement requirements. This page does not imply production approval."
)

spec = read_json(str(SPEC_PATH))
design = read_json(str(DESIGN_PATH))
if spec is None or design is None:
    st.warning(
        "Experiment-design artifacts are not available yet. Run "
        "python scripts/run_policy_experiment_design.py after the policy reliability report."
    )
    st.stop()

st.subheader("Candidate policy freeze")
a, b, c = st.columns(3)
a.metric("Policy version", spec["policy_version"])
b.metric("Contact budget", f"{spec['decision_rule']['contact_fraction']:.1%}")
c.metric("Training rows", f"{spec['training_rows']:,}")
st.info(
    "Frozen as a candidate for prospective evaluation only. It has not been "
    "validated on a new campaign or approved for production targeting."
)
st.write("**Model:**", spec["model"]["type"])
st.write("**Features:**", ", ".join(spec["model"]["features"]))
st.write("**Score:**", spec["decision_rule"]["selection"])
st.code(spec["model_sha256"], language="text")
st.caption(
    f"Historical data fingerprint: {spec['historical_dataset_sha256']} · "
    f"Source commit: {spec['source_commit']}"
)

with st.expander("Frozen model and decision configuration"):
    st.json(spec)

st.subheader("Three-arm randomized experiment")
arms = pd.DataFrame([
    {"Arm": arm["id"], "Group": arm["name"], "Assignment": arm["assignment"]}
    for arm in design["arms"]
])
st.dataframe(arms, use_container_width=True, hide_index=True)
st.write("**Primary outcome:**", design["primary_outcome"]["name"])
st.write(design["primary_outcome"]["definition"])
st.write("**Primary comparisons:**")
for contrast in design["primary_contrasts"]:
    st.markdown(f"- {contrast}")
st.write("**Randomization:**", design["randomization"]["allocation"])
st.write("**Analysis:**", design["randomization"]["analysis"])

st.subheader("Illustrative power scenarios")
power = design["power_scenarios"]
st.warning(
    "These sample sizes use historical spend variability, not contribution-margin "
    "variability. They are illustrative only and must not be used as the final "
    "campaign sample-size calculation."
)
power_frame = pd.DataFrame(power["scenarios"])[[
    "illustrative_mde_per_customer",
    "historical_spend_sd_proxy",
    "approx_n_per_arm",
    "approx_total_n_three_arms",
]]
st.dataframe(power_frame, use_container_width=True, hide_index=True)
st.caption(power["method"])

st.subheader("Contribution-margin measurement")
st.markdown(
    "The historical dataset does not contain product costs, contribution margin, "
    "discount leakage or campaign delivery costs. A real test must measure these "
    "inputs before launch."
)
for item in design["economics"]["required_inputs"]:
    st.markdown(f"- {item}")
st.code(design["economics"]["formula"], language="text")

st.subheader("Pre-launch governance")
for item in [
    "Finance approves the contribution-margin definition and cost attribution.",
    "Business owner defines the minimum worthwhile effect and campaign economics.",
    "Power is recalculated using contribution-margin standard deviation.",
    "Eligibility, identity resolution and randomization are validated.",
    "Primary contrasts, multiplicity adjustment, guardrails and stopping rules are registered.",
    "Model, features, contact budget, creative and attribution window are frozen.",
]:
    st.markdown(f"- [ ] {item}")

if PROTOCOL_PATH.exists():
    st.download_button(
        "Download prospective experiment protocol",
        data=PROTOCOL_PATH.read_text(encoding="utf-8"),
        file_name="prospective_policy_experiment_protocol.md",
        mime="text/markdown",
    )
