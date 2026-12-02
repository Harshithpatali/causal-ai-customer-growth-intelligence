"""Run training/validation-only OOF uplift diagnostics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from causal_ai.data import load_data
from causal_ai.profit_pipeline import _split_indices
from causal_ai.uplift_diagnostics import run_uplift_diagnostics


def main():
    data = load_data("data/raw/hillstrom.csv", download=False).reset_index(drop=True)
    train_idx, validation_idx, _ = _split_indices(data, 42)
    # Only materialize train and validation rows. Do not read test outcomes.
    train = data.iloc[train_idx].copy()
    validation = data.iloc[validation_idx].copy()
    report = Path("reports/phase2_uplift_diagnostics.json")
    if report.exists():
        raise FileExistsError(f"{report} exists; refusing to overwrite the diagnostics artifact.")
    result = run_uplift_diagnostics(
        train, validation, seed_list=(11,23,37,53,71), n_estimators=100, folds=3
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Training and validation OOF diagnostics saved:", report)
    print("test_touched:", result["test_touched"])


if __name__ == "__main__":
    main()
