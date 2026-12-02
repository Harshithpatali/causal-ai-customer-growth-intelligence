"""Frozen candidate policy and prospective experiment planning utilities.

The frozen model is a historical-data candidate for a prospective test, not a
validated production targeting system. Contribution-margin inputs must come
from the future campaign's finance and operations systems.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm

from .benchmarking import _regressor
from .data import FEATURES


def _dataset_fingerprint(df) -> str:
    hashed = pd.util.hash_pandas_object(df, index=True).values
    return hashlib.sha256(
        ("|".join(df.columns) + "|").encode("utf-8") + hashed.tobytes()
    ).hexdigest()


def _sample_size_per_arm(sd: float, mde: float, alpha: float = 0.025,
                          power: float = 0.80) -> int:
    """Normal-approximation sample size for two equal-sized independent arms."""
    if sd <= 0 or mde <= 0 or not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("sd, mde, alpha and power must be valid positive inputs")
    z_alpha = norm.ppf(1 - alpha / 2)
    z_power = norm.ppf(power)
    return int(np.ceil(2 * (z_alpha + z_power) ** 2 * sd**2 / mde**2))


def freeze_candidate_policy(
    df,
    model_path: str | Path = "artifacts/frozen_targeting_policy.joblib",
    spec_path: str | Path = "reports/frozen_policy_spec.json",
    seed: int = 42,
    contact_fraction: float = 2 / 3,
) -> dict:
    """Fit and persist the pre-specified T-learner policy on all historical rows."""
    if not 0 < contact_fraction <= 1:
        raise ValueError("contact_fraction must be in (0, 1]")
    if not set(FEATURES).issubset(df.columns):
        raise ValueError("Dataset does not contain all pre-treatment model features")
    treatment = (df["segment"] != "No E-Mail").to_numpy()
    spend = df["spend"].astype(float).to_numpy()
    if treatment.sum() < 10 or (~treatment).sum() < 10:
        raise ValueError("Insufficient observations in one randomized arm")

    control_model = _regressor(seed, n_estimators=160)
    email_model = _regressor(seed + 1, n_estimators=160)
    control_model.fit(df.loc[~treatment, FEATURES], spend[~treatment])
    email_model.fit(df.loc[treatment, FEATURES], spend[treatment])

    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "control_model": control_model,
        "email_model": email_model,
        "features": list(FEATURES),
        "policy_version": "hillstrom-t-learner-v1.0.0",
        "seed": int(seed),
        "contact_fraction": float(contact_fraction),
        "score_definition": "predicted expected spend with email minus predicted expected spend without email",
    }, model_file)
    model_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()

    spec = {
        "policy_version": "hillstrom-t-learner-v1.0.0",
        "status": "frozen_candidate_for_prospective_evaluation_not_production_approved",
        "freeze_level": "serialized model weights, preprocessing pipelines, feature list, seed and decision threshold are versioned",
        "model_artifact": str(model_file),
        "model_sha256": model_sha,
        "source_commit": os.getenv("GITHUB_SHA", "local-uncommitted"),
        "historical_dataset_sha256": _dataset_fingerprint(df),
        "training_rows": int(len(df)),
        "training_seed": int(seed),
        "model": {
            "type": "T-learner with separate ExtraTreesRegressor outcome models",
            "estimators_per_arm": 160,
            "min_samples_leaf": 8,
            "max_features": 0.9,
            "random_state_control": int(seed),
            "random_state_email": int(seed + 1),
            "features": list(FEATURES),
            "feature_timing": "pre-treatment only",
        },
        "decision_rule": {
            "contact_fraction": float(contact_fraction),
            "selection": "rank all eligible customers by predicted spend uplift and contact the top ceil(N * contact_fraction)",
            "tie_breaking": "stable descending sort preserving input order for exact score ties",
            "treatment_propensity_in_historical_evaluation": 2 / 3,
            "budget_rationale": "Reference candidate budget aligned with the historical pooled-email assignment share; not selected as an empirically optimal budget.",
        },
        "prohibited_changes_during_test": [
            "Do not refit or recalibrate the model after prospective enrollment begins.",
            "Do not change features, preprocessing, contact fraction, eligibility, tie-breaking or outcome definitions mid-test.",
            "Do not use prospective outcomes to alter the candidate policy.",
        ],
        "limitations": [
            "Trained on the historical Hillstrom experiment; transportability to a new business and campaign is unknown.",
            "The historical outcome is spend, not contribution margin.",
            "This candidate must be tested prospectively against randomized business-as-usual and no-contact controls.",
        ],
    }
    spec_file = Path(spec_path)
    spec_file.parent.mkdir(parents=True, exist_ok=True)
    spec_file.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return spec


def build_experiment_design(
    df,
    spec: dict,
    json_path: str | Path = "reports/policy_experiment_design.json",
    protocol_path: str | Path = "reports/prospective_policy_experiment_protocol.md",
) -> dict:
    """Create a three-arm experiment protocol and explicitly qualified power scenarios."""
    spend_sd = float(df["spend"].astype(float).std(ddof=1))
    # Two primary contrasts (targeting vs each comparator): Bonferroni alpha=.025
    # per two-sided contrast gives family-wise alpha no greater than .05.
    mdes = (0.25, 0.50, 1.00)
    scenarios = []
    for mde in mdes:
        n_arm = _sample_size_per_arm(spend_sd, mde, alpha=0.025, power=0.80)
        scenarios.append({
            "illustrative_mde_per_customer": mde,
            "historical_spend_sd_proxy": spend_sd,
            "alpha_per_comparison": 0.025,
            "power": 0.80,
            "approx_n_per_arm": n_arm,
            "approx_total_n_three_arms": 3 * n_arm,
        })

    design = {
        "protocol_version": "policy-experiment-v1.0.0",
        "status": "design_template_not_a_registered_or_executed_experiment",
        "candidate_policy_version": spec["policy_version"],
        "candidate_model_sha256": spec["model_sha256"],
        "arms": [
            {"id": "A", "name": "Frozen model targeting", "assignment": "Apply frozen model and contact top 66.7% of eligible customers."},
            {"id": "B", "name": "Email everyone", "assignment": "Contact all eligible customers under the same campaign and creative policy."},
            {"id": "C", "name": "Email nobody", "assignment": "Do not send the campaign during the measurement window."},
        ],
        "randomization": {
            "unit": "customer or household, using a stable identity key",
            "allocation": {"A": 1/3, "B": 1/3, "C": 1/3},
            "stratification": "Pre-specify strata such as prior spend, recency and channel if operationally important; randomize within strata.",
            "analysis": "Intention-to-treat by randomized assignment; preserve assignment even when delivery fails.",
            "interference": "Assess household/account spillovers and use household-level randomization where customer identities are linked.",
        },
        "primary_outcome": {
            "name": "Incremental contribution margin per eligible customer",
            "definition": "Net contribution margin during a pre-specified attribution window, including product margin and variable campaign costs, divided by all eligible randomized customers in the arm.",
            "attribution_window": "Set before launch based on the normal purchase cycle; do not choose after inspecting results.",
        },
        "primary_contrasts": [
            "A minus B: does model targeting outperform email-everyone?",
            "A minus C: does model targeting create incremental contribution margin versus no campaign?",
        ],
        "secondary_contrast": "B minus C: effect of emailing everyone versus no campaign.",
        "guardrails": [
            "Unsubscribe and complaint rates",
            "Refunds, returns and discount leakage",
            "Delivery failures and operational cost",
            "Customer-level contact frequency and fatigue",
        ],
        "analysis_plan": {
            "estimand": "Intention-to-treat difference in mean contribution margin per eligible randomized customer.",
            "confidence_intervals": "Two-sided 95% confidence intervals for each pre-specified contrast; control family-wise type-I error across the two primary contrasts (e.g. Holm or Bonferroni).",
            "missing_data": "Pre-specify treatment of missing financial outcomes; do not silently drop randomized customers.",
            "heterogeneity": "Subgroup analyses are secondary and exploratory unless hypotheses and multiplicity control are pre-registered.",
            "stopping": "No unplanned significance peeking; use pre-specified duration and stopping boundaries if interim monitoring is required.",
        },
        "power_scenarios": {
            "status": "illustrative_only_not_valid_for_contribution_margin_power",
            "method": "Normal approximation for two independent equal-sized arms, two-sided alpha=.025 per primary comparison, 80% power.",
            "proxy_sd": "Historical Hillstrom spend standard deviation; it is not contribution-margin standard deviation.",
            "scenarios": scenarios,
            "required_before_final_sample_size": [
                "Finance-approved contribution-margin outcome definition",
                "Historical standard deviation of contribution margin per eligible customer",
                "Business-agreed minimum detectable effect",
                "Expected eligible population and campaign duration",
                "Expected delivery and data-loss rates",
            ],
        },
        "economics": {
            "required_inputs": [
                "Net revenue by customer in the attribution window",
                "Variable product cost / contribution margin rate",
                "Discount and promotion costs",
                "Email platform and delivery cost",
                "Incremental fulfilment, service and campaign operating costs",
            ],
            "formula": "Incremental contribution margin per eligible customer = mean net contribution margin in policy arm minus mean net contribution margin in comparator arm.",
            "historical_dataset_limitation": "Hillstrom spend cannot be converted to contribution margin without product-level margin and campaign-cost data.",
        },
    }
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(json.dumps(design, indent=2), encoding="utf-8")

    lines = [
        "# Prospective randomized policy experiment protocol",
        "",
        "Protocol: " + design["protocol_version"],
        "Candidate policy: " + spec["policy_version"],
        "Candidate model SHA-256: " + spec["model_sha256"],
        "Status: Design template only; not registered, launched or validated.",
        "",
        "## Objective",
        "",
        "Estimate whether a frozen model-targeting policy creates incremental contribution margin relative to emailing everyone and emailing nobody.",
        "",
        "## Randomized arms",
        "",
        "| Arm | Policy |",
        "|---|---|",
        "| A | Frozen T-learner targets the top 66.7% of eligible customers |",
        "| B | Email every eligible customer |",
        "| C | Email nobody |",
        "",
        "## Population, eligibility and randomization",
        "",
        "Define eligibility before randomization. Exclude customers without valid contact permission, invalid contact details, recent opt-outs and pre-specified suppression categories. Use a persistent customer/account identity key to prevent repeat randomization and cross-arm contamination; the historical Hillstrom data has no stable customer ID.",
        "",
        "Randomize customers (or households where spillovers are plausible) in equal proportions, preferably within pre-specified strata such as recency, prior spend and channel. Use the same creative policy, send window, offer, frequency cap and downstream experience across arms wherever the targeting policy does not intentionally differ. Record assignment, delivery, opens, clicks, bounces, opt-outs and campaign costs.",
        "",
        "Analyze by intention to treat. Delivery failures and non-openers remain in their randomized arms. Assess household/account spillovers and use cluster-level randomization where linked identities make interference plausible.",
        "",
        "## Outcomes and estimands",
        "",
        "Primary outcome: incremental contribution margin per eligible randomized customer over a pre-specified attribution window.",
        "",
        "- A vs B: targeting-policy value relative to email-everyone.",
        "- A vs C: incremental value of the targeting policy relative to no campaign.",
        "- B vs C: overall campaign effect.",
        "",
        "Contribution margin must deduct variable product costs, discounts, email delivery/platform charges and attributable operating costs. The Hillstrom dataset contains spend but not these inputs, so historical spend is not a profit proxy.",
        "",
        "## Freeze and governance",
        "",
        "- Policy version: " + spec["policy_version"],
        "- Serialized model: " + spec["model_artifact"],
        "- Model SHA-256: " + spec["model_sha256"],
        "- Historical dataset SHA-256: " + spec["historical_dataset_sha256"],
        "- Do not change model weights, features, eligibility, contact threshold, creative, attribution window or outcome definition after enrollment begins.",
        "- Keep assignment logs and delivery logs separately; delivery failures remain in the assigned arm for the primary ITT analysis.",
        "",
        "## Power and sample size",
        "",
        "The following are illustrative spend-based scenarios only. They use the historical spend standard deviation as a proxy, not contribution-margin variability, and therefore must not be used as the final campaign sample-size decision.",
        "",
        "| Illustrative MDE per customer | Approx. customers per arm | Approx. total (3 arms) |",
        "|---:|---:|---:|",
        *[
            "| $" + format(x["illustrative_mde_per_customer"], ".2f") + " | "
            + format(x["approx_n_per_arm"], ",") + " | "
            + format(x["approx_total_n_three_arms"], ",") + " |"
            for x in scenarios
        ],
        "",
        "Planning assumptions: two primary contrasts, Bonferroni-adjusted two-sided alpha 0.025 per contrast, 80% power, equal arm sizes, normal approximation. Recalculate using finance-approved contribution-margin standard deviation, minimum detectable effect, expected data loss and allocation constraints.",
        "",
        "## Analysis, monitoring and decision rules",
        "",
        "Report enrollment, assignment balance, exclusions and delivery by randomized arm. Estimate unadjusted ITT differences in mean contribution margin with two-sided confidence intervals; a pre-specified covariate-adjusted estimate may be a precision sensitivity analysis using pre-treatment covariates only. Use customer/account-clustered uncertainty when required by the randomization or outcome structure.",
        "",
        "Report revenue/spend, conversion, visits, opt-outs, complaints and each cost component separately. Subgroup effects are secondary; pre-specify subgroup hypotheses and multiplicity-aware intervals or label all unplanned patterns exploratory. Do not treat model-imputed individual effects as observed ground truth.",
        "",
        "Pre-specify pause thresholds for deliverability, opt-outs, spam complaints, customer support contacts and technical failures. Avoid unplanned significance peeking; use a sequential design if interim efficacy looks are required.",
        "",
        "Roll out only if the policy demonstrates statistically and commercially meaningful positive incremental contribution margin per eligible customer without unacceptable guardrail deterioration. Confirm in a second time period or population before making a broad production claim.",
        "",
        "## Pre-launch checklist",
        "",
        "- [ ] Finance approves the customer-level contribution-margin calculation.",
        "- [ ] Business owner specifies the minimum worthwhile effect and campaign costs.",
        "- [ ] Analyst calculates power and sample size using contribution-margin variability.",
        "- [ ] Eligibility, identity resolution, household spillovers and randomization are tested.",
        "- [ ] Creative, contact frequency, attribution window and campaign dates are frozen.",
        "- [ ] Primary contrasts, multiplicity adjustment, guardrails and stopping rules are registered.",
        "- [ ] Assignment, delivery, outcome and cost data pipelines pass an end-to-end dry run.",
        "",
        "## Interpretation",
        "",
        "A positive point estimate alone is insufficient. Report effect estimates, confidence intervals, absolute contribution margin, costs, guardrails and operational feasibility. Do not deploy unless the pre-specified evidence supports a positive and practically meaningful incremental contribution margin.",
        "",
    ]
    Path(protocol_path).write_text("\n".join(lines), encoding="utf-8")
    return design
