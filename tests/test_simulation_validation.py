import numpy as np

from causal_ai.simulation_validation import (
    generate_known_effect_experiment,
    run_synthetic_uplift_validation,
)


def test_synthetic_dgp_has_zero_inflation_heavy_tail_and_known_heterogeneity():
    frame, truth = generate_known_effect_experiment(n=1800, seed=91)
    assert len(frame) == 1800
    assert set(frame["segment"].unique()) == {
        "No E-Mail", "Mens E-Mail", "Womens E-Mail"
    }
    assert np.mean(frame["spend"].to_numpy() == 0) > 0.2
    assert np.std(truth["true_cate"]) > 0
    assert np.allclose(
        truth["expected_spend_treatment"] - truth["expected_spend_control"],
        truth["true_cate"],
    )
    assert np.isfinite(truth["true_cate"]).all()


def test_monte_carlo_uses_validation_selection_and_independent_test_metrics():
    result = run_synthetic_uplift_validation(
        n=1800,
        replications=2,
        n_estimators=20,
        seed=1337,
    )
    assert result["protocol"] == "known_ground_truth_randomized_uplift_monte_carlo"
    assert result["design"]["fresh_randomized_dataset_each_replication"] is True
    assert sum(result["selection_frequency"].values()) == 2
    assert len(result["replications"]) == 2
    for row in result["replications"]:
        assert row["selected_learner"] in {"T-learner", "S-learner", "X-learner", "R-learner"}
        assert row["test_ipw_ci_lower"] <= row["test_ipw_net_contribution"] <= row["test_ipw_ci_upper"]
        assert 0 <= row["selected_contact_share"] <= 0.20 + 1e-12
        assert row["cate_rmse"] >= 0
        assert row["selected_vs_oracle_top_set_jaccard"] >= 0
