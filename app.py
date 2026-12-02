"""Retail Business Intelligence application entry point."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from causal_ai.retail_dashboard import run_dashboard

run_dashboard()
