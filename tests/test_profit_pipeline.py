import numpy as np
import pandas as pd
import pytest

from causal_ai.profit_pipeline import (
    _policy_from_score,
    _split_indices,
    run_profit_oriented_pipeline,
    score_frozen_profit_policy,
    run_validation_only_model_improvement,
)


def _fixture(n=900, seed=2026):
    rng = np.random.default_rng(seed)
    segments = np.tile(["No E-Mail", "Mens E-Mail", "Womens E-Mail"], n // 3)
    rng.shuffle(segments)
    history = rng.gamma(2.5, 90, n)
    recency = rng.integers(1, 13, n)
    email = (segments != "No E-Mail").astype(int)
    heterogeneity = (history > 250).astype(float) * 0.8 + (recency < 5) * 0.3
    spend = np.maximum(0, 0.7 + 0.003 * history + email * (0.2 + heterogeneity) + rng.normal(0, 1.2, n))
    spend[rng.random(n) < 0.55] = 0.0
    conversion = (spend > 0).astype(int)
    return pd.DataFrame({
        "recency": recency, "history_segment": rng.choice(["low", "medium", "high"], n),
        "history": history, "mens": rng.integers(0, 2, n), "womens": rng.integers(0, 2, n),
        "zip_code": rng.choice(["Urban", "Rural", "Suburban"], n), "newbie": rng.integers(0, 2, n),
        "channel": rng.choice(["Web", "Phone", "Multichannel"], n), "segment": segments,
        "spend": spend, "conversion": conversion, "visit": conversion,
    })


def test_splits_are_disjoint_and_cover_all_rows():
    frame = _fixture()
    train, validation, test = _split_indices(frame, seed=17)
    assert (len(train), len(validation), len(test)) == (540, 180, 180)
    assert not set(train) & set(validation)
    assert not set(train) & set(test)
    assert not set(validation) & set(test)
    assert sorted(np.concatenate([train, validation, test]).tolist()) == list(range(len(frame)))


def test_policy_respects_break_even_threshold_and_contact_cap():
    scores = np.array([0.9, 0.8, 0.7, 0.4, 0.1])
    policy = _policy_from_score(scores, contact_fraction=0.4, break_even_spend=0.5)
    assert policy.tolist() == [1, 1, 0, 0, 0]


def test_profit_pipeline_selects_on_validation_and_writes_one_shot_report(tmp_path):
    report, artifact = tmp_path / "profit_eval.json", tmp_path / "profit_policy.joblib"
    result = run_profit_oriented_pipeline(
        _fixture(), campaign_budget=1000, contribution_margin=0.5, contact_cost=0.05,
        eligible_population=900, seed=13, n_estimators=24, n_bootstrap=100,
        contact_fractions=(0.10, 0.25, 0.50, 1.0), report_path=report, model_path=artifact,
    )
    assert result["design"]["test_touched_for_selection"] is False
    assert result["design"]["test_evaluated_once"] is True
    assert (result["design"]["train_n"], result["design"]["validation_n"], result["design"]["test_n"]) == (540, 180, 180)
    assert result["economics"]["budget_contact_fraction_cap"] <= 1
    assert result["model_development"]["learners"] == ["T-learner", "S-learner", "X-learner", "R-learner"]
    configs = result["model_development"]["model_configurations"]
    assert [item["name"] for item in configs] == [
        "extra_trees_baseline", "extra_trees_regularized"
    ]
    assert result["model_development"]["selected_model_config"] in {
        "extra_trees_baseline", "extra_trees_regularized", None
    }
    assert {row["model_config"] for row in result["model_development"]["validation_candidates"]} == {
        "extra_trees_baseline", "extra_trees_regularized"
    }
    assert result["final_randomized_test"]["evaluation"]["contact_share"] <= result["economics"]["budget_contact_fraction_cap"] + 1e-12
    assert report.exists()
    if result["final_randomized_test"]["promotion"]["status"] == "approved_for_prospective_experiment_only":
        assert artifact.exists()
    else:
        assert not artifact.exists()


def test_invalid_economics_rejected():
    with pytest.raises(ValueError, match="margin"):
        run_profit_oriented_pipeline(_fixture(), campaign_budget=100, contribution_margin=1.5, contact_cost=0.05, n_estimators=20, n_bootstrap=100)


def test_frozen_policy_scores_full_batch_and_respects_economic_rule():
    class ConstantModel:
        def __init__(self, value):
            self.value = value

        def predict(self, frame):
            return np.full(len(frame), self.value, dtype=float)

    customers = _fixture(n=30)
    artifact = {
        "learner": "T-learner",
        "models": {"m0": ConstantModel(0.1), "m1": ConstantModel(0.8)},
        "contact_fraction_cap": 0.2,
        "economic_break_even_uplift_spend": 0.5,
        "contribution_margin_assumption": 0.5,
        "contact_cost_assumption": 0.05,
        "campaign_budget": 0.15,
        "policy_version": "test-v1",
    }
    scored = score_frozen_profit_policy(customers, artifact)
    assert scored["recommended_action"].eq("CONTACT").sum() == 3
    assert np.allclose(scored["predicted_incremental_spend"].to_numpy(), 0.7)
    assert np.allclose(scored["expected_net_contribution_if_contacted"].to_numpy(), 0.30)


def test_phase2_runner_uses_validation_only_and_seals_test_outcomes(tmp_path):
    report = tmp_path / "phase2_report.json"
    artifact = tmp_path / "phase2_candidate.joblib"
    result = run_validation_only_model_improvement(
        _fixture(), campaign_budget=1000, contribution_margin=0.5, contact_cost=0.05,
        eligible_population=900, seed=13, n_estimators=24, n_bootstrap=100,
        contact_fractions=(0.10, 0.25, 0.50, 1.0),
        report_path=report, model_path=artifact,
    )
    design = result["design"]
    assert design["test_outcomes_used_for_fitting_or_selection"] is False
    assert design["test_predictions_generated"] is False
    assert design["test_evaluated"] is False
    assert "final_randomized_test" not in result
    assert result["sealed_test_partition"]["status"] == "reserved_not_accessed"
    assert result["model_development"]["model_configurations"][1]["name"] == "extra_trees_regularized"
    assert report.exists()
    if result["model_development"]["selected_candidate"] is not None:
        assert artifact.exists()
        assert result["model_development"]["candidate_artifact_status"] == "validation_only_candidate_not_tested"
    else:
        assert not artifact.exists()


def test_rank_metrics_and_deciles_are_finite_and_ordered():
    from causal_ai.uplift_diagnostics import _rank_auc, _uplift_deciles, _rank_stability

    treatment = np.array([1,0,1,0,1,0,1,0,1,0])
    outcome = np.array([3,0,2,0,1,0,1,0,0,0], dtype=float)
    scores = np.array([0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1,0.0])
    result = _rank_auc(scores,treatment,outcome,2/3)
    assert np.isfinite(result["auuc"])
    assert np.isfinite(result["qini"])
    assert result["random_policy_auuc_reference"] == pytest.approx(
        result["overall_randomized_ate_ipw"] / 2.0
    )
    assert result["auuc_above_random_reference"] == pytest.approx(result["qini"])
    assert result["cumulative_incremental_gain_curve"][0] == 0.0
    assert result["qini_curve"][0] == 0.0
    assert result["qini_curve"][-1] == pytest.approx(0.0, abs=1e-10)
    assert result["curve_report_points"] == len(scores) + 1
    assert result["curve_report_points"] <= 101
    large = _rank_auc(
        np.arange(1000, dtype=float),
        np.tile([1, 0], 500),
        np.ones(1000, dtype=float),
        2/3,
    )
    assert large["curve_full_resolution_points"] == 1001
    assert large["curve_report_points"] == 101
    assert large["population_fraction"][0] == 0.0
    assert large["population_fraction"][-1] == 1.0
    deciles = _uplift_deciles(scores,treatment,outcome,2/3)
    assert [row["decile"] for row in deciles] == list(range(1,11))
    stability = _rank_stability(scores,scores,0.2)
    assert stability["spearman_rank_correlation"] == pytest.approx(1.0)
    assert stability["top_k_jaccard"] == pytest.approx(1.0)
