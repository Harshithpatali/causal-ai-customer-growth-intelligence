import pandas as pd
import pytest

from causal_ai.profit_optimization import (
    allocate_contribution_budget,
    estimate_customer_contribution,
)


def test_customer_contribution_uses_margin_and_cost():
    frame = pd.DataFrame({"estimated_incremental_spend": [10.0, 2.0, -1.0], "lo": [8.0, 1.0, -2.0]})
    result = estimate_customer_contribution(frame, contribution_margin=0.5, contact_cost=0.25, uplift_lower_col="lo")
    assert result["expected_net_contribution"].tolist() == pytest.approx([4.75, 0.75, -0.75])
    assert result["lower_bound_net_contribution"].tolist() == pytest.approx([3.75, 0.25, -1.25])


def test_equal_cost_allocation_is_budget_feasible_and_conservative():
    frame = pd.DataFrame({"estimated_incremental_spend": [10.0, 5.0, 2.0, -1.0], "lo": [8.0, 4.0, -1.0, -2.0]})
    scored = estimate_customer_contribution(frame, contribution_margin=0.5, contact_cost=1.0, uplift_lower_col="lo")
    result = allocate_contribution_budget(scored, budget=2.0, conservative=True)
    assert result["customers_targeted"] == 2
    assert result["marketing_cost"] <= 2.0
    assert result["expected_net_contribution"] == pytest.approx(5.5)
    assert result["allocation_strategy"] == "exact_sort_equal_cost"


def test_variable_cost_knapsack_is_globally_optimal_not_greedy():
    # Density-greedy chooses item 1 ($8 net / $4 cost); exact selection takes items 2+3 ($9 net).
    frame = pd.DataFrame({
        "estimated_incremental_spend": [12.0, 7.0, 6.0],
        "margin": [1.0, 1.0, 1.0],
        "cost": [4.0, 2.0, 2.0],
    })
    scored = estimate_customer_contribution(
        frame, contribution_margin="margin", contact_cost="cost"
    )
    result = allocate_contribution_budget(scored, budget=4.0, conservative=False)
    assert result["allocation_strategy"] == "exact_0_1_knapsack_cents"
    assert result["selected"]["estimated_incremental_spend"].tolist() == [7.0, 6.0]
    assert result["expected_net_contribution"] == pytest.approx(9.0)


def test_variable_cost_knapsack_honours_contact_cap():
    frame = pd.DataFrame({
        "estimated_incremental_spend": [10.0, 8.0, 7.0],
        "margin": [1.0, 1.0, 1.0],
        "cost": [3.0, 2.0, 2.0],
    })
    scored = estimate_customer_contribution(frame, contribution_margin="margin", contact_cost="cost")
    result = allocate_contribution_budget(scored, budget=4.0, max_contacts=1, conservative=False)
    assert result["customers_targeted"] == 1
    assert result["selected"]["estimated_incremental_spend"].tolist() == [10.0]


def test_fractional_cent_costs_rejected_for_exact_cents_mode():
    frame = pd.DataFrame({"estimated_incremental_spend": [2.0, 1.0], "cost": [0.015, 0.02]})
    scored = estimate_customer_contribution(
        frame, contribution_margin=1.0, contact_cost="cost"
    )
    with pytest.raises(ValueError, match="two decimal places"):
        allocate_contribution_budget(scored, budget=1.0, conservative=False)


def test_invalid_margin_and_budget_rejected():
    with pytest.raises(ValueError):
        estimate_customer_contribution(pd.DataFrame({"estimated_incremental_spend": [1]}), contribution_margin=1.2)
    scored = estimate_customer_contribution(pd.DataFrame({"estimated_incremental_spend": [1]}))
    with pytest.raises(ValueError):
        allocate_contribution_budget(scored, budget=-1)


def test_no_customer_selected_if_lower_bound_is_unprofitable():
    scored = estimate_customer_contribution(
        pd.DataFrame({"estimated_incremental_spend": [10.0], "lo": [-2.0]}),
        uplift_lower_col="lo",
    )
    result = allocate_contribution_budget(scored, budget=100.0, conservative=True)
    assert result["customers_targeted"] == 0


def test_holdout_net_contribution_uses_no_email_as_incremental_baseline():
    from causal_ai.profit_optimization import evaluate_policy_net_contribution

    result = evaluate_policy_net_contribution(
        policy_values={"value": 1.14},
        all_email_values={"value": 1.31},
        all_control_values={"value": 0.67},
        policy_vs_all_email={"ci_lower": -0.43, "ci_upper": 0.09},
        contribution_margin=0.40,
        contact_cost=0.05,
        policy_contact_rate=0.80,
    )
    assert result["model_policy_incremental_net_contribution"] == pytest.approx(0.148)
    assert result["email_everyone_incremental_net_contribution"] == pytest.approx(0.206)
    assert result["email_nobody_incremental_net_contribution"] == 0.0
    assert result["model_minus_email_everyone"] == pytest.approx(-0.058)
    assert result["model_minus_email_everyone_ci_lower"] == pytest.approx(-0.162)
    assert result["model_minus_email_everyone_ci_upper"] == pytest.approx(0.046)
