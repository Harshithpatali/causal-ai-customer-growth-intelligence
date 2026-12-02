import numpy as np

from scripts.run_repeated_seed_diagnostics import _aggregate


def _run(seed, offset=0.0):
    names = ["S-learner"]
    learners = ("T-learner", "S-learner", "X-learner")
    return {
        "binary_uplift_benchmark": {
            name: {
                "policy_value_ipw": {"value": 1.0 + offset},
                "policy_value_dr": {"value": 1.1 + offset},
                "auuc_ht": 2.0 + offset,
                "qini_ht": 0.5 + offset,
            } for name in names
        },
        "model_feature_importance": {
            learner: {"recency": 1.0} for learner in learners
        },
        "uplift_score_diagnostics": {
            learner: {"quantiles": {
                q: float(i + offset) for i, q in enumerate(("p10", "p25", "p50", "p75", "p90"))
            }} for learner in learners
        },
        "ranking_stability_inputs": {
            learner: {
                "row_positions": list(range(100)),
                "scores": (np.arange(100, dtype=float) + offset).tolist(),
            } for learner in learners
        },
    }


def test_aggregate_measures_rank_stability_only_on_overlapping_rows():
    summary = _aggregate([_run(1), _run(2, 0.01)], [1, 2])
    stability = summary["ranking_stability"]["S-learner"]
    assert len(stability["pairwise_comparisons"]) == 1
    assert stability["pairwise_comparisons"][0]["common_rows"] == 100
    assert stability["mean_spearman_rank_correlation"] > 0.99
    assert stability["mean_top_25pct_jaccard"] == 1.0
