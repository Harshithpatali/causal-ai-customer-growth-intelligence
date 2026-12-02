"""Executive-facing decision view: predictive diagnostics, policy evidence and economics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import streamlit as st

from causal_ai.economic_sensitivity import build_economic_sensitivity

st.set_page_config(page_title="Decision Intelligence | Causal AI", page_icon="📈", layout="wide")
st.title("Decision Intelligence")
st.caption(
    "Separate prediction quality, randomized policy evidence and finance assumptions. "
    "Every economic output on this page is a scenario, not realized profit."
)

REPORTS = ROOT / "reports"


def load_report(name: str):
    path = REPORTS / name
    if not path.exists():
        return None, f"Missing {path.relative_to(ROOT)}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, str(exc)
    if not isinstance(payload, dict):
        return None, "Expected a JSON object"
    return payload, None


canonical, canonical_error = load_report("authoritative_results.json")
spend, spend_error = load_report("spend_prediction.json")
policy_report, policy_error = load_report("profit_policy_evaluation.json")
simulation, simulation_error = load_report("synthetic_uplift_validation.json")

if canonical_error:
    st.error(f"Canonical experiment registry unavailable: {canonical_error}")
    st.stop()

ate = canonical.get("average_treatment_effect", {}).get("spend", {})
if ate:
    st.subheader("Historical randomized experiment")
    a, b, c = st.columns(3)
    a.metric("Pooled email spend ATE", "$" + f"{ate.get('ate', float('nan')):.3f}")
    b.metric("95% CI lower", "$" + f"{ate.get('ci_lower', float('nan')):.3f}")
    c.metric("95% CI upper", "$" + f"{ate.get('ci_upper', float('nan')):.3f}")
    st.caption(
        "This is the average intention-to-treat effect of assignment to the pooled email mixture "
        "in the 2008 Hillstrom experiment. It is not an individual causal effect or profit."
    )

st.divider()
st.subheader("Spend prediction: diagnose the two parts")
if spend_error:
    st.warning(f"Spend report unavailable: {spend_error}")
else:
    baseline = spend.get("baseline", {})
    model = spend.get("model_metrics", spend.get("model", {}))
    occurrence = spend.get("purchase_occurrence_metrics", spend.get("purchase", {}))
    severity = spend.get("positive_spend_metrics", spend.get("severity", {}))
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Holdout MAE", "$" + f"{model.get('mae', float('nan')):.3f}",
              delta=f"{model.get('mae', 0) - baseline.get('mae', 0):+.3f} vs mean baseline")
    k2.metric("Holdout RMSE", "$" + f"{model.get('rmse', float('nan')):.3f}",
              delta=f"{model.get('rmse', 0) - baseline.get('rmse', 0):+.3f} vs mean baseline")
    k3.metric("Spend R²", f"{model.get('r2', float('nan')):.4f}")
    k4.metric("Purchase prevalence", f"{occurrence.get('prevalence', float('nan')):.2%}")
    prevalence = occurrence.get("prevalence")
    brier = occurrence.get("brier_score")
    brier_skill = None
    if prevalence is not None and brier is not None and 0 < prevalence < 1:
        null_brier = prevalence * (1.0 - prevalence)
        brier_skill = 1.0 - brier / null_brier
    rows = [
        {"Task": "Purchase occurrence", "Sample size": occurrence.get("n"),
         "Diagnostic": "ROC-AUC", "Value": occurrence.get("roc_auc"),
         "Reference": "0.5 = random ranking"},
        {"Task": "Purchase occurrence", "Sample size": occurrence.get("n"),
         "Diagnostic": "Average precision", "Value": occurrence.get("average_precision"),
         "Reference": f"Prevalence = {prevalence:.2%}" if prevalence is not None else "Prevalence unavailable"},
        {"Task": "Purchase occurrence", "Sample size": occurrence.get("n"),
         "Diagnostic": "Brier skill vs prevalence-only", "Value": brier_skill,
         "Reference": "0 = no improvement over prevalence-only"},
        {"Task": "Positive-spend severity", "Sample size": severity.get("n"),
         "Diagnostic": "R²", "Value": severity.get("r2"),
         "Reference": "Positive purchasers only"},
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    interval = model.get("conformal_interval", {})
    if interval:
        st.caption(
            f"Split-conformal marginal coverage: {interval.get('empirical_coverage', float('nan')):.1%} "
            f"(nominal {interval.get('nominal_coverage', float('nan')):.0%}). "
            "Coverage does not imply accurate rankings or useful conditional estimates."
        )
    st.warning(
        "The source has one campaign-window spend outcome and no repeated customer-time history. "
        "It cannot establish whether historical spend predicts future incremental spend. "
        "Treat this as cross-sectional outcome prediction, not future-spend forecasting."
    )

    importance = spend.get("feature_permutation_importance", spend.get("importance", []))
    if isinstance(importance, list) and importance:
        st.write("**Permutation importance for spend MAE**")
        st.dataframe(
            pd.DataFrame(importance).head(5),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Historical spend is the strongest baseline feature in this run, but its holdout MAE "
            "increase is small. It predicts observed campaign-window spend, not future incremental spend."
        )

st.divider()
st.subheader("Randomized-holdout policy evidence")
if policy_error:
    st.warning(f"One-shot policy report unavailable: {policy_error}")
else:
    design = policy_report.get("design", {})
    final_test = policy_report.get("final_randomized_test", {})
    evaluation = final_test.get("evaluation", {})
    promotion = final_test.get("promotion", {})
    status = promotion.get("status", "unknown")
    if status == "not_promoted":
        st.error("The frozen targeting policy was not promoted: superiority was not established.")
    else:
        st.warning(f"Policy promotion status: {status}")
    st.write(
        f"Selected policy: **{final_test.get('evaluated_policy', '—')}** · "
        f"contact cap: **{final_test.get('contact_fraction_cap', float('nan')):.1%}**"
    )
    st.caption(
        f"Test partition evaluated once: {design.get('test_evaluated_once')} · "
        f"test used for selection: {design.get('test_touched_for_selection')}"
    )
    if evaluation:
        evidence = pd.DataFrame([
            {"Policy": "Frozen targeting policy",
             "IPW spend value": evaluation.get("policy_value_spend_ipw"),
             "Contact rate": evaluation.get("contact_share")},
            {"Policy": "Email everyone",
             "IPW spend value": evaluation.get("email_everyone_spend_value_ipw"),
             "Contact rate": 1.0},
            {"Policy": "Email nobody",
             "IPW spend value": evaluation.get("email_nobody_spend_value_ipw"),
             "Contact rate": 0.0},
        ])
        st.dataframe(evidence, use_container_width=True, hide_index=True)
        contrast = evaluation.get("incremental_net_contribution_vs_email_everyone", {})
        st.write(
            "**Model minus email-everyone, under the stored economic assumptions:** "
            + "$" + f"{contrast.get('estimate', float('nan')):.4f} per eligible customer "
            + "(95% interval " + "$" + f"{contrast.get('ci_lower', float('nan')):.4f} to "
            + "$" + f"{contrast.get('ci_upper', float('nan')):.4f})."
        )
        st.caption(
            "The contrast is conditional on supplied margin and contact-cost assumptions. "
            "The interval does not include uncertainty in those assumptions or full model-selection uncertainty."
        )

    st.markdown("### Sensitivity to financial assumptions")
    margin = st.slider("Contribution margin assumption", 0.05, 1.00, 0.40, 0.05)
    contact_cost = st.number_input(
        "Contact cost per email (same currency as spend)", min_value=0.0,
        max_value=2.0, value=0.01, step=0.01, format="%.2f",
    )
    if evaluation:
        policy_value = float(evaluation["policy_value_spend_ipw"])
        everyone_value = float(evaluation["email_everyone_spend_value_ipw"])
        nobody_value = float(evaluation["email_nobody_spend_value_ipw"])
        contact_rate = float(evaluation["contact_share"])
        grid = build_economic_sensitivity(
            policy_spend_value=policy_value,
            email_everyone_spend_value=everyone_value,
            email_nobody_spend_value=nobody_value,
            policy_contact_rate=contact_rate,
            margins=(margin,),
            contact_costs=(contact_cost,),
        )
        scenario = grid["rows"][0]
        left, right = st.columns(2)
        left.metric("Targeting net contribution vs no-email",
                    "$" + f"{scenario['model_net_contribution_vs_no_email']:.4f}")
        right.metric("Email-everyone net contribution vs no-email",
                     "$" + f"{scenario['email_everyone_net_contribution_vs_no_email']:.4f}")
        delta = scenario["model_minus_email_everyone"]
        st.metric("Targeting minus email-everyone (point scenario)", "$" + f"{delta:.4f}")
        st.caption(
            "Point estimate only. A favourable scenario is not evidence of policy superiority; "
            "review the randomized-holdout interval above and obtain finance-approved inputs."
        )
        margins = (0.20, 0.30, 0.40, 0.50, 0.60)
        costs = (0.00, 0.01, 0.02, 0.05, 0.10, 0.20)
        sensitivity = build_economic_sensitivity(
            policy_spend_value=policy_value,
            email_everyone_spend_value=everyone_value,
            email_nobody_spend_value=nobody_value,
            policy_contact_rate=contact_rate,
            margins=margins,
            contact_costs=costs,
        )
        surface = pd.DataFrame(sensitivity["rows"])
        st.write("**Full assumption grid — targeting minus email-everyone**")
        pivot = surface.pivot(
            index="contribution_margin",
            columns="contact_cost_per_email",
            values="model_minus_email_everyone",
        )
        st.dataframe(pivot.style.format("$" + "{:+.3f}"), use_container_width=True)
        st.caption(
            "Each cell is an assumption-based point scenario derived from the same randomized-holdout "
            "IPW spend values. No cell is realized profit or a confidence interval."
        )

st.divider()
st.subheader("Known-ground-truth uplift validation")
if simulation is None:
    st.info(
        "The simulation report is generated by the dedicated GitHub Actions workflow. "
        "It tests learner recovery and policy selection on fresh synthetic experiments with known CATE; "
        "it does not replace the Hillstrom evidence."
    )
    st.caption("Run locally: python scripts/run_synthetic_uplift_validation.py --n 4000 --replications 5 --estimators 60")
else:
    summary = simulation.get("summary_across_independent_replications", {})
    cols = st.columns(5)
    fields = [
        ("Spearman rank correlation", "spearman_rank_correlation"),
        ("CATE RMSE", "cate_rmse"),
        ("Oracle regret", "oracle_regret"),
        ("IPW net-contribution bias", "test_ipw_net_contribution_bias"),
        ("Validation–test optimism", "selection_optimism_validation_minus_test"),
    ]
    for col, (label, key) in zip(cols, fields):
        item = summary.get(key, {})
        value = item.get("mean")
        col.metric(label, "—" if value is None else f"{value:.3f}")
    st.dataframe(
        pd.DataFrame([
            {"Learner": learner, "Validation selections": count}
            for learner, count in simulation.get("selection_frequency", {}).items()
        ]),
        use_container_width=True, hide_index=True,
    )
    st.caption(
        "Monte Carlo replications use newly generated data. The variation across replications "
        "includes sampling, fitting and validation-selection variability. Synthetic recovery "
        "does not establish real-world individual-effect identifiability."
    )
    interval_crossings = sum(
        row.get("test_ipw_ci_lower", 0) <= 0 <= row.get("test_ipw_ci_upper", 0)
        for row in simulation.get("replications", [])
    )
    replication_n = len(simulation.get("replications", []))
    rank_mean = summary.get("spearman_rank_correlation", {}).get("mean")
    st.caption(
        f"Current run: mean CATE rank correlation {rank_mean:.3f}; "
        f"{interval_crossings}/{replication_n} test policy intervals include zero. "
        "This is a diagnostic of limited recovery under this declared DGP, not evidence of model superiority."
    )

st.divider()
st.subheader("Evidence and reproducibility")
st.markdown(
    "- [Identification and limitations](../reports/IDENTIFICATION_AND_LIMITATIONS.md)\n"
    "- [Phase 2 model improvement protocol](../reports/PHASE2_MODEL_IMPROVEMENT.md)\n"
    "- [Phase 2 OOF uplift diagnostics](../reports/PHASE2_UPLIFT_RANKING_DIAGNOSTICS.md)\n"
    "- [Canonical results registry](../reports/authoritative_results.json)\n"
    "- [Research integrity audit runner](../scripts/audit_research_integrity.py)"
)
