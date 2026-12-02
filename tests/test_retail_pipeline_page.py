import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from causal_ai.retail_dashboard import _reference_analytics


def test_all_six_retail_workflow_stages_render_without_exceptions():
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(root / "app.py", default_timeout=30).run()
    assert not app.exception
    stages = [
        "1. Data understanding & quality",
        "2. Business insights",
        "3. Statistical analysis",
        "4. Forecasting & prediction",
        "5. Optimization & planning",
        "6. Business action plan",
    ]
    for stage in stages:
        app.sidebar.radio[0].set_value(stage)
        app.run()
        assert not app.exception, f"Dashboard stage failed: {stage}"


def test_reference_dashboard_kpis_and_charts_share_full_history_window():
    root = Path(__file__).resolve().parents[1]
    report = json.loads(
        (root / "reports" / "retail_profit_intelligence.json").read_text(encoding="utf-8")
    )
    analytics = _reference_analytics(report)
    commercial = report["commercial_analytics"]
    assert analytics["kpis"]["net_sales"] == commercial["kpis"]["net_sales"]
    assert analytics["kpis"]["gross_sales"] == commercial["kpis"]["gross_sales"]
    assert analytics["kpis"]["customers"] == commercial["kpis"]["customers"]
    assert analytics["kpis"]["customers"] == sum(
        segment["customers"] for segment in analytics["customer_segments"]
    )
    assert analytics["monthly_sales"] == commercial["monthly_sales"]
    assert analytics["monthly_product_demand"] == commercial.get("monthly_product_demand", [])
