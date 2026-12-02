import numpy as np
import pandas as pd

from causal_ai.feature_interactions import run_feature_interactions


def _frame(n=900, seed=31):
    rng = np.random.default_rng(seed)
    arms = np.resize(["No E-Mail", "Mens E-Mail", "Womens E-Mail"], n)
    rng.shuffle(arms)
    history = rng.uniform(0, 300, n)
    treatment = (np.array(arms) != "No E-Mail").astype(int)
    spend = 0.5 + 0.002 * history + treatment * (0.2 + 1.2 * (history > 180))
    spend += rng.normal(0, 0.8, n)
    spend = np.maximum(0, spend)
    return pd.DataFrame({
        "recency": rng.integers(1, 13, n),
        "history_segment": np.where(history > 180, "high", "low"),
        "history": history, "mens": rng.integers(0, 2, n),
        "womens": rng.integers(0, 2, n),
        "zip_code": rng.choice(["Urban", "Rural"], n),
        "newbie": rng.integers(0, 2, n),
        "channel": rng.choice(["Web", "Phone"], n),
        "segment": arms, "spend": spend,
    })


def test_interaction_analysis_reports_joint_test_and_holm_terms(tmp_path):
    output = tmp_path / "interactions.json"
    result = run_feature_interactions(_frame(), artifact_path=output)
    assert result["design"]["n"] == 900
    assert result["joint_interaction_test"]["degrees_of_freedom"] > 0
    assert result["joint_interaction_test"]["p_value"] >= 0
    assert any(row["term"] == "treatment:history" for row in result["interaction_terms"])
    assert all(0 <= row["holm_adjusted_p_value"] <= 1 for row in result["interaction_terms"])
    assert "history_band" in result["subgroup_randomized_contrasts"]
    assert output.exists()
