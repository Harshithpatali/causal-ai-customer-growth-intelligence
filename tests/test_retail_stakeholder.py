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
