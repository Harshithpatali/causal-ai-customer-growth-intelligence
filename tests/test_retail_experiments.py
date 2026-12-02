import numpy as np
import pandas as pd
import pytest

from causal_ai.retail_experiments import (
    analyze_randomized_retention_experiment,
    calculate_equal_arm_sample_size,
)


def _experiment(n=200, treatment_share=0.5, seed=42):
    rng = np.random.default_rng(seed)
    treatment = np.zeros(n, dtype=int)
    treatment[: int(n * treatment_share)] = 1
    rng.shuffle(treatment)
    revenue = rng.normal(100 + 50 * treatment, 25, size=n)
    # Retain non-purchasers in the assigned cohort.
    revenue[rng.random(n) < 0.12] = 0.0
    return pd.DataFrame({
        "experiment_id": "retention-2026-01",
        "randomization_unit_id": [f"unit-{i}" for i in range(n)],
        "customer_id": [f"customer-{i}" for i in range(n)],
        "eligible": True,
        "assigned_treatment": treatment,
        "assignment_probability": 0.5,
        "assignment_timestamp": "2026-01-01",
        "outcome_start": "2026-01-01",
        "outcome_end": "2026-04-01",
        "net_revenue_gbp": revenue,
        "cogs_gbp": 40.0,
        "fulfilment_cost_gbp": 5.0,
        "payment_fee_gbp": 3.0,
        "service_cost_gbp": 2.0,
        "refund_handling_cost_gbp": 1.0,
        "campaign_cost_gbp": 4.0 * treatment,
        "outcome_complete": True,
        "offer_exposed": treatment.astype(bool),
    })


def test_randomized_itt_uses_all_eligible_units_and_estimates_contribution_lift():
    data = _experiment()
    result = analyze_randomized_retention_experiment(
        data,
        bootstrap_resamples=400,
        seed=7,
        minimum_arm_size=30,
    )
    assert result["analysis_type"] == "intent_to_treat"
    assert result["sample"]["eligible_randomized_units"] == 200
    assert result["sample"]["treatment_units"] == 100
    assert result["sample"]["control_units"] == 100
    assert result["incremental_contribution_per_eligible_customer_gbp"] > 0
    assert result["incremental_contribution_confidence_interval"]["lower_gbp"] > 0
    assert result["decision_checks"]["sample_ratio_mismatch_absent"] is True
    assert result["decision_checks"]["both_arms_meet_minimum_sample_size"] is True


def test_randomized_itt_rejects_incomplete_outcomes_instead_of_dropping_customers():
    data = _experiment()
    data.loc[0, "outcome_complete"] = False
    with pytest.raises(ValueError, match="do not drop"):
        analyze_randomized_retention_experiment(data, bootstrap_resamples=400)


def test_randomized_itt_flags_sample_ratio_mismatch():
    data = _experiment(n=200, treatment_share=0.9)
    result = analyze_randomized_retention_experiment(
        data,
        bootstrap_resamples=400,
        expected_treatment_share=0.5,
    )
    assert result["inference"]["sample_ratio_mismatch"] is True
    assert result["decision_checks"]["sample_ratio_mismatch_absent"] is False


def test_randomized_itt_requires_one_row_per_randomization_unit_and_fixed_horizon():
    data = _experiment()
    data.loc[1, "randomization_unit_id"] = data.loc[0, "randomization_unit_id"]
    with pytest.raises(ValueError, match="one row per randomization_unit_id"):
        analyze_randomized_retention_experiment(data, bootstrap_resamples=400)

    data = _experiment()
    data.loc[0, "outcome_end"] = "2026-03-31"
    with pytest.raises(ValueError, match="fixed 90-day"):
        analyze_randomized_retention_experiment(data, bootstrap_resamples=400)


def test_randomized_itt_uses_poisson_binomial_variance_for_unequal_assignment_probabilities():
    data = _experiment()
    data["assignment_probability"] = np.linspace(0.2, 0.8, len(data))
    result = analyze_randomized_retention_experiment(
        data,
        bootstrap_resamples=400,
        expected_treatment_share=0.5,
    )
    assert result["sample"]["treatment_share_expected"] == pytest.approx(0.5)
    assert result["inference"]["sample_ratio_mismatch_method"] == (
        "poisson_binomial_normal_approximation_with_continuity_correction"
    )
    assert np.isfinite(result["inference"]["sample_ratio_mismatch_statistic"])
    assert np.isfinite(result["inference"]["sample_ratio_mismatch_p_value"])


def test_equal_arm_sample_size_calculator_returns_balanced_design():
    result = calculate_equal_arm_sample_size(
        standard_deviation_gbp=30,
        minimum_detectable_effect_gbp=10,
        alpha=0.05,
        power=0.80,
    )
    assert result["minimum_sample_size_per_arm"] > 0
    assert result["minimum_total_sample_size"] == 2 * result["minimum_sample_size_per_arm"]
