from pathlib import Path

from streamlit.testing.v1 import AppTest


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
