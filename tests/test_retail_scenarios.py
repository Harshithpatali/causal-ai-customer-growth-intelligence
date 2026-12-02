import pandas as pd
import pytest

from causal_ai.retail_scenarios import (
    SCENARIO_ASSUMPTIONS,
    _scenario_financial_summary,
    build_assumption_costed_transactions,
    build_contribution_factorial_sensitivity,
    build_public_economics_scenario,
)


def _public_transactions():
    rows = []
    start = pd.Timestamp("2022-01-01")
    for customer in range(8):
        for month in range(6):
            date = start + pd.DateOffset(months=month * 2)
            revenue = 100.0 + customer * 7 + month * 3
            rows.append({
                "customer_id": str(customer),
                "invoice_no": f"I-{customer}-{month}",
                "stock_code": f"P-{month % 3}",
                "invoice_date": date,
                "quantity": 2,
                "line_net_revenue": revenue,
            })
        rows.append({
            "customer_id": str(customer),
            "invoice_no": f"C-{customer}",
            "stock_code": "P-1",
            "invoice_date": start + pd.DateOffset(months=11),
            "quantity": -1,
            "line_net_revenue": -35.0,
        })
    return pd.DataFrame(rows)


def test_public_scenario_preserves_public_events_and_adds_only_cost_assumptions():
    source = _public_transactions()
    base = build_assumption_costed_transactions(source, "base")
    assert len(base) == len(source)
    assert base["customer_id"].tolist() == source["customer_id"].tolist()
    assert base["order_id"].tolist() == source["invoice_no"].tolist()
    assert base["net_revenue"].tolist() == source["line_net_revenue"].tolist()
    assert base["quantity"].tolist() == source["quantity"].tolist()
    assert base["order_timestamp"].tolist() == list(pd.to_datetime(source["invoice_date"]))
    assert (base[["fulfilment_cost", "payment_fee", "service_cost", "refund_handling_cost"]] >= 0).all().all()
    assert (base.loc[base["net_revenue"] < 0, "cogs"] <= 0).all()
    assert "campaign_cost" not in base.columns


def test_public_scenario_cost_assumptions_are_deterministic_and_separate():
    source = _public_transactions()
    first = build_assumption_costed_transactions(source, "base")
    second = build_assumption_costed_transactions(source, "base")
    pd.testing.assert_frame_equal(first, second)
    assert set(SCENARIO_ASSUMPTIONS) == {"conservative", "base", "upside"}


def test_public_scenario_financial_sensitivity_is_labelled_and_never_operational():
    source = _public_transactions()
    result = build_public_economics_scenario(source, evaluate_models=False)
    assert result["status"] == "available"
    assert len(result["recent_180_day_sensitivity"]) == 3
    assert result["factorial_robustness_sensitivity"]["scenario_count"] == 27
    assert result["data_provenance"]["actual_company_finance_data_available"] is False
    assert result["decision_policy"]["customer_targeting_enabled"] is False
    assert result["decision_policy"]["budget_allocation_enabled"] is False
    assert result["base_case_model_evaluation"]["status"] == "not_requested"
    by_name = {row["scenario"]: row for row in result["recent_180_day_sensitivity"]}
    assert (
        by_name["conservative"]["estimated_operating_contribution"]
        < by_name["upside"]["estimated_operating_contribution"]
    )


def test_public_scenario_rejects_unrecognized_scenario():
    with pytest.raises(ValueError, match="Unknown financial scenario"):
        build_assumption_costed_transactions(_public_transactions(), "invented")


def test_factorial_contribution_sensitivity_varies_assumptions_independently():
    source = _public_transactions()
    result = build_contribution_factorial_sensitivity(source)
    assert result["scenario_count"] == 27
    assert len(result["rows"]) == 27
    base_costed = build_assumption_costed_transactions(source, "base")
    base_summary = _scenario_financial_summary(base_costed, "base")
    assert result["base_case_contribution"] == pytest.approx(
        base_summary["estimated_operating_contribution"], abs=1e-8
    )
    assert result["minimum_contribution_in_grid"] <= result["base_case_contribution"]
    assert result["base_case_contribution"] <= result["maximum_contribution_in_grid"]

    effects = result["factor_effects"]
    cogs = effects["cogs_rate"]
    recovery = effects["return_cogs_recovery_rate"]
    fulfilment = effects["fulfilment_cost_multiplier"]
    assert cogs[0]["mean_contribution_across_other_factors"] > cogs[-1]["mean_contribution_across_other_factors"]
    assert recovery[0]["mean_contribution_across_other_factors"] < recovery[-1]["mean_contribution_across_other_factors"]
    assert fulfilment[0]["mean_contribution_across_other_factors"] > fulfilment[-1]["mean_contribution_across_other_factors"]


def test_scenario_cost_overrides_are_validated():
    source = _public_transactions()
    with pytest.raises(ValueError, match="Unknown financial assumption"):
        build_assumption_costed_transactions(
            source, "base", assumption_overrides={"unknown_factor": 1.0}
        )
    with pytest.raises(ValueError, match="return_cogs_recovery_rate"):
        build_assumption_costed_transactions(
            source, "base", assumption_overrides={"return_cogs_recovery_rate": 1.2}
        )
