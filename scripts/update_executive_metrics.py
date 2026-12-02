"""Synchronize executive-facing AIPW figures from the canonical results registry."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- AIPW_RESULT_START -->"
END = "<!-- AIPW_RESULT_END -->"
TARGETS = ("README.md", "docs/DECISION_BRIEF.md")


def render_aipw_statement(snapshot: dict) -> str:
    """Render the AIPW estimate and interval using only canonical registry fields."""
    result = snapshot["average_treatment_effect"]["aipw_spend"]
    return (
        f"The cross-fitted AIPW spend ATE is **+${result['ate']:.4f} per customer** "
        f"(95% CI +${result['ci_lower']:.4f} to +${result['ci_upper']:.4f}; "
        f"p = {result['p_value']:.3g})."
    )


def sync_document(path: Path, statement: str) -> None:
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"Missing AIPW result markers in {path.relative_to(ROOT)}")
    before, remainder = text.split(START, 1)
    _, after = remainder.split(END, 1)
    path.write_text(before + START + "\n" + statement + "\n" + END + after, encoding="utf-8")


def main() -> None:
    snapshot = json.loads((ROOT / "reports/authoritative_results.json").read_text(encoding="utf-8"))
    statement = render_aipw_statement(snapshot)
    for relative in TARGETS:
        sync_document(ROOT / relative, statement)
        print(f"Updated {relative} from reports/authoritative_results.json")


if __name__ == "__main__":
    main()
