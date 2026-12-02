import json

import pytest

from causal_ai.retail_stakeholder import (
    MAX_CONTEXT_CHARS,
    build_stakeholder_context,
    generate_stakeholder_explanation,
)


def test_stakeholder_context_is_compact_and_aggregate_only():
    context = build_stakeholder_context(
        dataset_name="Retail demo",
        kpis={"rows": 100, "customers": 12, "net_sales": 900.0, "refund_share": 0.04},
        monthly_sales=[{"month": "2024-01", "net_revenue": 100.0, "invoice_count": 5}],
        top_products=[{"description": "Widget", "net_revenue": 75.0, "refund_share": 0.01}],
        country_performance=[{"country": "UK", "net_revenue": 90.0, "refund_share": 0.02}],
        forecast={"available": True, "selected_method": "linear_trend", "forecast": []},
        model_evidence={"recommendations_pass_predictive_benchmarks": False},
        action_plan=[{
            "priority": "High",
            "finding": "Calibration gate failed",
            "action": "Do not target customers",
            "kpi": "Calibration gap",
            "evidence": "Holdout",
        }],
        evidence_limits=["No COGS"],
        product_demand_forecast=[{
            "stock_code": "SKU-1",
            "description": "Widget",
            "selected_method": "trailing_3_month_mean",
            "validation_mae_units": 2.0,
            "forecast": [{"month": "2024-02", "forecast_units": 8.0}],
        }],
    )
    serialized = json.dumps(context)
    assert len(serialized) <= MAX_CONTEXT_CHARS
    assert "customer_id" not in serialized
    assert "customer_scores" not in serialized
    assert "Widget" in serialized
    assert "product_demand_forecast" in serialized


def test_groq_explanation_requires_an_api_key():
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        generate_stakeholder_explanation({"dataset": "demo"}, api_key="")


def test_company_evidence_sent_to_groq_is_aggregate_only():
    context = build_stakeholder_context(
        dataset_name="Company case",
        kpis={"rows": 10, "customers": 2, "net_sales": 100},
        monthly_sales=[],
        top_products=[],
        country_performance=[],
        forecast={"available": False},
        model_evidence={},
        action_plan=[],
        evidence_limits=["No campaign control group"],
        company_evidence={
            "data_summary": {
                "rows_analysed": 30,
                "customers": 12,
                "orders": 40,
                "products": 5,
                "currency": "GBP",
                "net_revenue": 1500.0,
                "signed_cogs": 700.0,
                "contribution_before_campaign": 500.0,
                "campaign_cost_complete_for_non_buyers": False,
            },
            "model_report": {
                "purchase_model": {
                    "selected": "regularized_logistic",
                    "final_holdout_metrics": {"average_precision": 0.7},
                    "release_gate_passed": False,
                },
                "contribution_model": {
                    "selected": "historical_run_rate",
                    "final_holdout_metrics": {"mae": 20.0},
                    "baselines": {"historical_run_rate": {"mae": 20.0}},
                    "release_gate_passed": False,
                },
                "recommendations_enabled": False,
                "final_holdout_snapshot": "2024-01-01",
                "score_snapshot": "2024-03-31",
            },
            "scores": [{"customer_id": "PRIVATE-CUSTOMER", "predicted_contribution_90d": 99}],
            "transactions": [{"customer_id": "PRIVATE-CUSTOMER", "net_revenue": 100}],
        },
    )
    serialized = json.dumps(context)
    assert "company_customer_prediction_and_contribution" in context
    assert "PRIVATE-CUSTOMER" not in serialized
    assert "transactions" not in context["company_customer_prediction_and_contribution"]
    assert "scores" not in context["company_customer_prediction_and_contribution"]
    assert context["company_customer_prediction_and_contribution"]["recommendations_enabled"] is False


def test_public_economics_scenario_is_explained_as_assumption_based_and_aggregate_only():
    context = build_stakeholder_context(
        dataset_name="UCI Online Retail II",
        kpis={"rows": 100, "customers": 20, "net_sales": 1000.0},
        monthly_sales=[],
        top_products=[],
        country_performance=[],
        forecast={"available": False},
        model_evidence={},
        action_plan=[],
        evidence_limits=["No finance cost fields in the source"],
        public_economics_scenario={
            "status": "available",
            "data_provenance": {
                "transaction_events": "Observed UCI transactions",
                "cogs_fulfilment_payment_service_and_return_handling_costs": "Scenario assumptions",
                "actual_company_finance_data_available": False,
            },
            "recent_180_day_sensitivity": [{
                "scenario": "base",
                "gross_revenue": 1000.0,
                "net_revenue_after_returns": 950.0,
                "estimated_operating_contribution": 250.0,
                "estimated_contribution_margin_on_gross_revenue": 0.25,
                "assumed_cogs_rate": 0.63,
                "assumed_return_cogs_recovery_rate": 0.70,
                "currency": "GBP",
                "customer_id": "MUST_NOT_BE_PASSED",
            }],
            "base_case_model_evaluation": {
                "status": "evaluated",
                "final_holdout_snapshot": "2011-09-01",
                "purchase": {
                    "selected_model": "regularized_logistic",
                    "holdout_metrics": {"average_precision": 0.25, "average_precision_baseline": 0.20},
                },
                "contribution": {
                    "selected_model": "hist_gradient_boosting",
                    "holdout_metrics": {"mae": 30.0},
                    "baseline_metrics": {
                        "historical_run_rate": {"mae": 40.0},
                        "mean_baseline": {"mae": 45.0},
                    },
                },
                "financial_target_provenance": "assumption_generated",
            },
        },
    )
    serialized = json.dumps(context)
    scenario = context["public_data_economics_scenario"]
    assert scenario["actual_company_finance_data_available"] is False
    assert scenario["operational_recommendations_enabled"] is False
    assert scenario["recent_180_day_sensitivity"][0]["estimated_operating_contribution"] == 250.0
    assert scenario["base_case_model_evaluation"]["financial_target_provenance"] == "assumption_generated"
    assert "MUST_NOT_BE_PASSED" not in serialized
    assert len(serialized) <= MAX_CONTEXT_CHARS
