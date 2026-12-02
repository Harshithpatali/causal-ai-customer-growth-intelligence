import numpy as np
import pandas as pd

from causal_ai.rank_stability import run_rank_stability


def _frame(n=360, seed=12):
    rng = np.random.default_rng(seed)
    arms = np.resize(["No E-Mail", "Mens E-Mail", "Womens E-Mail"], n)
    rng.shuffle(arms)
    history = rng.gamma(2, 70, n)
    recency = rng.integers(1, 13, n)
    spend = np.maximum(0, 0.4 + 0.004 * history + (arms != "No E-Mail") * (history > 120) * 0.4 + rng.normal(0, 1, n))
    spend[rng.random(n) < 0.55] = 0
    conv = (spend > 0).astype(int)
    return pd.DataFrame({
        "recency": recency, "history_segment": rng.choice(["low", "mid", "high"], n),
        "history": history, "mens": rng.integers(0, 2, n), "womens": rng.integers(0, 2, n),
        "zip_code": rng.choice(["Urban", "Rural"], n), "newbie": rng.integers(0, 2, n),
        "channel": rng.choice(["Web", "Phone"], n), "segment": arms,
        "spend": spend, "conversion": conv, "visit": conv,
    })


def test_rank_stability_covers_all_learners_and_valid_ranges(tmp_path):
    output = tmp_path / "stability.json"
    result = run_rank_stability(
        _frame(), n_bootstrap=10, n_estimators=20, artifact_path=output
    )
    assert set(result["learners"]) == {"T-learner", "S-learner", "X-learner", "R-learner", "Consensus rank ensemble"}
    for row in result["learners"].values():
        assert -1 <= row["mean_spearman_vs_point_ranking"] <= 1
        assert 0 <= row["mean_top_budget_jaccard"] <= 1
    assert output.exists()
