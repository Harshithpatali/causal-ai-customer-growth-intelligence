import pandas as pd
import pytest
from causal_ai.profit_optimization import estimate_customer_contribution, allocate_contribution_budget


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


def test_variable_cost_allocation_respects_budget():
    frame = pd.DataFrame({"estimated_incremental_spend": [10.0, 6.0, 3.0], "margin": [0.5, 0.5, 0.5], "cost": [4.0, 1.0, 1.0]})
    scored = estimate_customer_contribution(frame, contribution_margin="margin", contact_cost="cost")
    result = allocate_contribution_budget(scored, budget=2.0, conservative=False)
    assert result["marketing_cost"] <= 2.0
    assert result["allocation_strategy"] == "greedy_net_contribution_per_cost"


def test_invalid_margin_and_budget_rejected():
    with pytest.raises(ValueError):
        estimate_customer_contribution(pd.DataFrame({"estimated_incremental_spend": [1]}), contribution_margin=1.2)
    scored = estimate_customer_contribution(pd.DataFrame({"estimated_incremental_spend": [1]}))
    with pytest.raises(ValueError):
        allocate_contribution_budget(scored, budget=-1)


def test_no_customer_selected_if_lower_bound_is_unprofitable():
    scored = estimate_customer_contribution(pd.DataFrame({"estimated_incremental_spend": [10.0], "lo": [-2.0]}), uplift_lower_col="lo")
    result = allocate_contribution_budget(scored, budget=100.0, conservative=True)
    assert result["customers_targeted"] == 0
