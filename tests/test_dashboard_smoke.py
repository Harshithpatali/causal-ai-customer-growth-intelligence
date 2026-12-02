from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_main_dashboard_loads_as_retail_business_intelligence():
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(root / "app.py", default_timeout=30).run()
    assert not app.exception
    assert any("Customer Profit Intelligence" in str(item.value) for item in app.title)
