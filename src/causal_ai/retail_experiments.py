"""Intent-to-treat analysis for randomized retail retention experiments."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, t as student_t, ttest_ind


COST_COMPONENTS = (
    "cogs_gbp",
    "fulfilment_cost_gbp",
    "payment_fee_gbp",
    "service_cost_gbp",
    "refund_handling_cost_gbp",
    "campaign_cost_gbp",
)
REQUIRED_COLUMNS = (
    "experiment_id",
    "randomization_unit_id",
    "customer_id",
    "eligible",
    "assigned_treatment",
    "assignment_timestamp",
    "outcome_start",
    "outcome_end",
    "net_revenue_gbp",
    *COST_COMPONENTS,
    "outcome_complete",
)


def _binary_column(series: pd.Series, name: str) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    normalized = series.astype("string").str.strip().str.casefold()
    mapping = {
        "true": 1, "false": 0, "1": 1, "0": 0,
        "yes": 1, "no": 0, "y": 1, "n": 0,
    }
    values = normalized.map(mapping)
    if values.isna().any():
        raise ValueError(f"{name} must contain only boolean or 0/1 values")
    return values.to_numpy(dtype=int).astype(bool)


def calculate_equal_arm_sample_size(
    standard_deviation_gbp: float,
    minimum_detectable_effect_gbp: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict:
    """Approximate balanced two-arm sample size for a two-sided mean comparison."""
    sd = float(standard_deviation_gbp)
    effect = float(minimum_detectable_effect_gbp)
    alpha = float(alpha)
    power = float(power)
    if not np.isfinite([sd, effect, alpha, power]).all():
        raise ValueError("Sample-size inputs must be finite")
    if sd <= 0 or effect <= 0:
        raise ValueError("Standard deviation and detectable effect must be positive")
    if not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("alpha and power must be strictly between zero and one")
    z_alpha = float(norm.ppf(1 - alpha / 2))
    z_power = float(norm.ppf(power))
    n = int(np.ceil(2 * ((z_alpha + z_power) ** 2) * (sd ** 2) / (effect ** 2)))
    return {
        "design": "balanced two-arm randomized experiment",
        "alpha_two_sided": alpha,
        "target_power": power,
        "standard_deviation_gbp": sd,
        "minimum_detectable_effect_gbp": effect,
        "minimum_sample_size_per_arm": n,
        "minimum_total_sample_size": 2 * n,
        "approximation": "normal approximation for independent means; inflate for attrition and clustering",
    }


def analyze_randomized_retention_experiment(
    frame: pd.DataFrame,
    *,
    expected_treatment_share: float = 0.50,
    outcome_days: int = 90,
    bootstrap_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
    minimum_arm_size: int = 30,
    sample_ratio_mismatch_alpha: float = 0.001,
) -> dict:
    """Estimate ITT contribution lift using one row per eligible randomized unit.

    Control and treatment cohorts must both retain every assigned eligible unit,
    including those with no purchases. Treatment exposure is not used to define
    groups: analysis follows original assignment (intent to treat).
    """
    missing = sorted(set(REQUIRED_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"Experiment data is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Experiment data must not be empty")
    if not 0 < expected_treatment_share < 1:
        raise ValueError("expected_treatment_share must be strictly between zero and one")
    if outcome_days <= 0 or bootstrap_resamples < 200:
        raise ValueError("outcome_days must be positive and bootstrap_resamples at least 200")
    if not 0.5 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0.5 and 1")
    if minimum_arm_size < 2 or not 0 < sample_ratio_mismatch_alpha < 0.1:
        raise ValueError("Invalid arm-size or sample-ratio-mismatch threshold")

    data = frame.copy()
    for column in ("experiment_id", "randomization_unit_id", "customer_id"):
        if data[column].isna().any() or data[column].astype("string").str.strip().eq("").any():
            raise ValueError(f"{column} must be populated for every eligible unit")
        data[column] = data[column].astype("string").str.strip()

    if data["experiment_id"].nunique() != 1:
        raise ValueError("Analyze exactly one experiment_id per call")
    if data["randomization_unit_id"].duplicated().any():
        raise ValueError("Expected one row per randomization_unit_id; aggregate order lines first")
    if data["customer_id"].duplicated().any():
        raise ValueError("Expected one row per customer; aggregate to the randomization unit first")

    eligible = _binary_column(data["eligible"], "eligible")
    if not eligible.all():
        raise ValueError("Input must include only eligible randomized customers")
    treatment = _binary_column(data["assigned_treatment"], "assigned_treatment")
    complete = _binary_column(data["outcome_complete"], "outcome_complete")
    if not complete.all():
        raise ValueError(
            "Outcome window is incomplete for one or more assigned units; do not drop "
            "zero-purchase or missing-outcome customers from the intent-to-treat cohort"
        )

    assignment = pd.to_datetime(data["assignment_timestamp"], errors="coerce", utc=True)
    outcome_start = pd.to_datetime(data["outcome_start"], errors="coerce", utc=True)
    outcome_end = pd.to_datetime(data["outcome_end"], errors="coerce", utc=True)
    if assignment.isna().any() or outcome_start.isna().any() or outcome_end.isna().any():
        raise ValueError("Assignment and outcome timestamps must be valid")
    if outcome_start.ne(assignment).any():
        raise ValueError("The fixed outcome window must start at the randomized assignment timestamp")
    durations = (outcome_end - outcome_start).dt.total_seconds() / 86400
    if not np.isclose(durations.to_numpy(dtype=float), float(outcome_days)).all():
        raise ValueError(f"Every customer must have the same fixed {outcome_days}-day outcome window")

    money_columns = ["net_revenue_gbp", *COST_COMPONENTS]
    for column in money_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        values = data[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{column} must be finite for every eligible unit")
        if column != "net_revenue_gbp" and np.any(values < 0):
            raise ValueError(f"{column} cannot be negative")
    # Net revenue is already after discounts and refunds. Refund handling is a
    # separate variable cost; the refund amount must not be subtracted twice.
    data["contribution_90d_gbp"] = data["net_revenue_gbp"] - data[list(COST_COMPONENTS)].sum(axis=1)

    treatment_values = data.loc[treatment, "contribution_90d_gbp"].to_numpy(dtype=float)
    control_values = data.loc[~treatment, "contribution_90d_gbp"].to_numpy(dtype=float)
    n_treatment = int(len(treatment_values))
    n_control = int(len(control_values))
    if n_treatment < 2 or n_control < 2:
        raise ValueError("At least two randomized units are required in each arm")
    if not (np.isfinite(treatment_values).all() and np.isfinite(control_values).all()):
        raise ValueError("Contribution outcomes must be finite")

    treatment_mean = float(treatment_values.mean())
    control_mean = float(control_values.mean())
    effect = treatment_mean - control_mean
    treatment_variance = float(treatment_values.var(ddof=1))
    control_variance = float(control_values.var(ddof=1))
    standard_error = float(np.sqrt(
        treatment_variance / n_treatment + control_variance / n_control
    ))
    if standard_error == 0:
        welch_df = float("inf")
        welch_statistic = float("inf") if effect != 0 else 0.0
        p_value = 0.0 if effect != 0 else 1.0
        critical = 0.0
    else:
        numerator = (treatment_variance / n_treatment + control_variance / n_control) ** 2
        denominator = (
            (treatment_variance / n_treatment) ** 2 / (n_treatment - 1)
            + (control_variance / n_control) ** 2 / (n_control - 1)
        )
        welch_df = float(numerator / denominator) if denominator > 0 else float("inf")
        welch_statistic = float(effect / standard_error)
        p_value = float(ttest_ind(
            treatment_values, control_values, equal_var=False, alternative="two-sided"
        ).pvalue)
        critical = float(student_t.ppf(0.5 + confidence_level / 2, welch_df))
    welch_lower = float(effect - critical * standard_error)
    welch_upper = float(effect + critical * standard_error)

    # Percentile bootstrap resamples independent randomized units within arm.
    rng = np.random.default_rng(seed)
    bootstrap_effects = np.empty(bootstrap_resamples, dtype=float)
    batch_size = 32
    offset = 0
    while offset < bootstrap_resamples:
        batch = min(batch_size, bootstrap_resamples - offset)
        treatment_indices = rng.integers(0, n_treatment, size=(batch, n_treatment))
        control_indices = rng.integers(0, n_control, size=(batch, n_control))
        bootstrap_effects[offset:offset + batch] = (
            treatment_values[treatment_indices].mean(axis=1)
            - control_values[control_indices].mean(axis=1)
        )
        offset += batch
    tail = (1 - confidence_level) / 2
    bootstrap_lower, bootstrap_upper = np.quantile(
        bootstrap_effects, [tail, 1 - tail]
    ).astype(float)

    if "assignment_probability" in data.columns:
        assignment_probability = pd.to_numeric(
            data["assignment_probability"], errors="coerce"
        ).to_numpy(dtype=float)
        if (
            not np.isfinite(assignment_probability).all()
            or np.any((assignment_probability <= 0) | (assignment_probability >= 1))
        ):
            raise ValueError("assignment_probability must be finite and strictly between zero and one")
        expected_share_reported = float(assignment_probability.mean())
        sample_ratio_source = "per-customer assignment probabilities"
    else:
        assignment_probability = np.repeat(
            float(expected_treatment_share), len(data)
        )
        expected_share_reported = float(expected_treatment_share)
        sample_ratio_source = "configured expected_treatment_share"

    # Exact binomial SRM when each unit has the same assignment probability.
    # With heterogeneous assignment probabilities, the treatment count follows
    # a Poisson-binomial distribution; use a variance-corrected normal score.
    expected_treatment_count = float(assignment_probability.sum())
    treatment_count_variance = float(
        np.sum(assignment_probability * (1.0 - assignment_probability))
    )
    if np.allclose(assignment_probability, assignment_probability[0], rtol=0.0, atol=1e-12):
        srm_probability = float(assignment_probability[0])
        srm_result = binomtest(
            n_treatment, n=len(data), p=srm_probability, alternative="two-sided"
        )
        srm_statistic = (
            float((n_treatment - expected_treatment_count) / np.sqrt(treatment_count_variance))
            if treatment_count_variance > 0 else 0.0
        )
        srm_p_value = float(srm_result.pvalue)
        srm_method = "exact_two_sided_binomial"
    else:
        if treatment_count_variance <= 0:
            raise ValueError("Assignment probabilities imply zero treatment-count variance")
        standard_deviation = float(np.sqrt(treatment_count_variance))
        deviation = float(n_treatment - expected_treatment_count)
        # Continuity correction for an integer-valued treatment count.
        corrected_deviation = (
            deviation - 0.5 if deviation > 0
            else deviation + 0.5 if deviation < 0
            else 0.0
        )
        srm_statistic = float(corrected_deviation / standard_deviation)
        srm_p_value = float(2.0 * norm.sf(abs(srm_statistic)))
        srm_method = "poisson_binomial_normal_approximation_with_continuity_correction"
    sample_ratio_mismatch = bool(srm_p_value < sample_ratio_mismatch_alpha)
    sufficiently_sized = bool(
        n_treatment >= minimum_arm_size and n_control >= minimum_arm_size
    )
    ci_excludes_zero = bool(bootstrap_lower > 0 or bootstrap_upper < 0)
    evidence_of_positive_contribution = bool(
        bootstrap_lower > 0 and not sample_ratio_mismatch and sufficiently_sized
    )

    return {
        "experiment_id": str(data["experiment_id"].iloc[0]),
        "analysis_type": "intent_to_treat",
        "randomization_unit": "one customer-level randomization_unit_id per row",
        "outcome_name": "90-day contribution after all listed variable costs",
        "outcome_days": int(outcome_days),
        "contribution_formula": (
            "net_revenue_gbp - cogs_gbp - fulfilment_cost_gbp - payment_fee_gbp "
            "- service_cost_gbp - refund_handling_cost_gbp - campaign_cost_gbp"
        ),
        "currency": "GBP",
        "sample": {
            "eligible_randomized_units": int(len(data)),
            "treatment_units": n_treatment,
            "control_units": n_control,
            "treatment_share_observed": float(n_treatment / len(data)),
            "treatment_share_expected": expected_share_reported,
            "sample_ratio_expected_count_source": sample_ratio_source,
            "minimum_arm_size": int(minimum_arm_size),
        },
        "arm_means": {
            "treatment_contribution_per_eligible_customer_gbp": treatment_mean,
            "control_contribution_per_eligible_customer_gbp": control_mean,
        },
        "incremental_contribution_per_eligible_customer_gbp": effect,
        "incremental_contribution_confidence_interval": {
            "confidence_level": float(confidence_level),
            "method": "stratified percentile bootstrap resampling within randomized arms",
            "lower_gbp": float(bootstrap_lower),
            "upper_gbp": float(bootstrap_upper),
            "welch_lower_gbp": welch_lower,
            "welch_upper_gbp": welch_upper,
        },
        "inference": {
            "welch_t_statistic": welch_statistic,
            "welch_degrees_of_freedom": welch_df,
            "welch_two_sided_p_value": p_value,
            "sample_ratio_mismatch_statistic": float(srm_statistic),
            "sample_ratio_mismatch_method": srm_method,
            "sample_ratio_mismatch_p_value": float(srm_p_value),
            "sample_ratio_mismatch": sample_ratio_mismatch,
            "bootstrap_interval_excludes_zero": ci_excludes_zero,
            "statistically_significant_welch_5pct": bool(p_value < 0.05),
        },
        "decision_checks": {
            "both_arms_meet_minimum_sample_size": sufficiently_sized,
            "sample_ratio_mismatch_absent": not sample_ratio_mismatch,
            "evidence_of_positive_incremental_contribution": evidence_of_positive_contribution,
        },
        "interpretation": (
            "The estimate is the intention-to-treat difference in mean 90-day contribution "
            "per eligible randomized customer. It is not a per-protocol effect or a guarantee "
            "of future campaign profitability. Interpret only after checking randomization, "
            "outcome completeness, protocol adherence and the pre-registered analysis plan."
        ),
        "analysis_parameters": {
            "bootstrap_resamples": int(bootstrap_resamples),
            "seed": int(seed),
            "sample_ratio_mismatch_alpha": float(sample_ratio_mismatch_alpha),
        },
    }
