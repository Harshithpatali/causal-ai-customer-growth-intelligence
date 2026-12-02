from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_retail_profit_intelligence_page_renders_without_generated_reports():
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(
        root / "pages" / "6_Retail_Profit_Intelligence.py",
        default_timeout=30,
    ).run()
    assert not app.exception
