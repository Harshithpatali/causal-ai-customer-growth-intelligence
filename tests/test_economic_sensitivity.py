import pytest

from causal_ai.economic_sensitivity import build_economic_sensitivity


def test_economic_sensitivity_uses_one_common_policy_value_scale():
    result = build_economic_sensitivity(
        policy_spend_value=0.8,
        email_everyone_spend_value=1.2,
        email_nobody_spend_value=0.6,
        policy_contact_rate=0.25,
        margins=(0.4,),
        contact_costs=(0.1,),
    )
    row = result["rows"][0]
    assert row["model_net_contribution_vs_no_email"] == pytest.approx(0.055)
    assert row["email_everyone_net_contribution_vs_no_email"] == pytest.approx(0.14)
    assert row["model_minus_email_everyone"] == pytest.approx(-0.085)
    assert row["model_point_estimate_superior"] is False


def test_economic_sensitivity_rejects_invalid_assumptions():
    with pytest.raises(ValueError, match="margins"):
        build_economic_sensitivity(1.0, 1.0, 0.0, 0.5, margins=(0.0,))
    with pytest.raises(ValueError, match="contact_rate"):
        build_economic_sensitivity(1.0, 1.0, 0.0, 1.2)


def test_break_even_contact_cost_is_reported_for_targeting_policy():
    result = build_economic_sensitivity(
        policy_spend_value=0.9,
        email_everyone_spend_value=1.1,
        email_nobody_spend_value=0.5,
        policy_contact_rate=0.5,
        margins=(0.4, 0.6),
        contact_costs=(0.01,),
    )
    assert result["break_even_contact_cost_at_median_margin"] == pytest.approx(0.2)
