import pandas as pd
import pytest

from causal_ai.retail_economics import (
    acquisition_unit_economics,
    allocate_retention_budget,
    build_retention_scenarios,
    discount_break_even,
)


def _scores():
    return pd.DataFrame({
        "customer_id": ["A", "B", "C"],
        "probability_of_churn_90d": [0.9, 0.5, 0.1],
        "predicted_revenue_if_repeat_90d": [100.0, 80.0, 100.0],
    })


def test_retention_scenario_is_explicitly_assumption_based():
    result = build_retention_scenarios(
        _scores(), contribution_margin=0.4, assumed_save_rate=0.2, contact_cost=1.0
    )
    assert result.loc[0, "scenario_incremental_revenue"] == pytest.approx(18.0)
    assert result.loc[0, "scenario_net_contribution"] == pytest.approx(6.2)
    assert result.loc[0, "evidence_type"] == "assumption_based_retention_scenario_not_causal_uplift"


def test_retention_budget_selects_only_positive_scenario_value():
    result = allocate_retention_budget(
        _scores(), budget=2.0, contribution_margin=0.4,
        assumed_save_rate=0.2, contact_cost=1.0,
    )
    assert result["customers_targeted"] == 2
    assert result["marketing_cost"] == pytest.approx(2.0)
    assert set(result["selected"]["customer_id"]) == {"A", "B"}


def test_discount_break_even_detects_impossible_discounts():
    feasible = discount_break_even(0.30, 0.10)
    assert feasible["feasible"] is True
    assert feasible["required_order_lift"] == pytest.approx(0.5)
    impossible = discount_break_even(0.30, 0.35)
    assert impossible["feasible"] is False
    assert impossible["required_order_lift"] is None


def test_acquisition_calculator_labels_ltv_and_cac_as_scenarios():
    result = acquisition_unit_economics(
        predicted_90d_revenue=100,
        contribution_margin=0.4,
        lifetime_multiplier=4,
        acquisition_cost=20,
        target_ltv_cac=3,
    )
    assert result["scenario_lifetime_contribution"] == pytest.approx(160)
    assert result["allowable_cac_under_assumptions"] == pytest.approx(160 / 3)
    assert result["scenario_ltv_cac"] == pytest.approx(8)
    assert result["evidence_type"] == "scenario_not_observed_customer_lifetime_value_or_cac"
