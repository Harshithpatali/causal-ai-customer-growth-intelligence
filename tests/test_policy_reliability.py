import numpy as np
import pandas as pd
import pytest

from causal_ai.policy_reliability import run_policy_reliability


def _small_hillstrom(n=600, seed=18):
    rng = np.random.default_rng(seed)
    arms = np.resize(["No E-Mail", "Mens E-Mail", "Womens E-Mail"], n)
    rng.shuffle(arms)
    history = rng.gamma(2, 80, n)
    recency = rng.integers(1, 13, n)
    spend = rng.gamma(1.5, 2, n)
    spend[rng.random(n) < 0.65] = 0
    spend += ((arms == "Mens E-Mail") & (history > 150)) * 0.4
    return pd.DataFrame({
        "recency": recency,
        "history_segment": rng.choice(["1) 0-100", "2) 100-200", "3) 200+"], n),
        "history": history,
        "mens": rng.integers(0, 2, n),
        "womens": rng.integers(0, 2, n),
        "zip_code": rng.choice(["Urban", "Rural", "Suburban"], n),
        "newbie": rng.integers(0, 2, n),
        "channel": rng.choice(["Web", "Phone", "Multichannel"], n),
        "segment": arms,
        "spend": spend,
    })


def test_policy_reliability_reports_global_subgroups_and_rank_stability(tmp_path):
    report_path = tmp_path / "policy_reliability.json"
    result = run_policy_reliability(
        _small_hillstrom(), seed=11, n_bootstrap=20,
        subgroup_min_n=10, artifact_path=report_path,
    )

    assert result["design"]["policy"].startswith("T-learner ranking selected once")
    assert result["overall_policy_comparison"]["decision_status"] in {
        "promising_not_validated", "underperforms", "inconclusive"
    }
    assert result["overall_policy_comparison"]["difference"]["ci_lower"] <= result[
        "overall_policy_comparison"
    ]["difference"]["ci_upper"]
    assert "recency_band" in result["global_policy_by_subgroup"]
    assert result["ranking_stability"]["n_bootstrap"] == 20
    budget = result["budget_evaluation"]
    assert budget["budgets"] == pytest.approx([0.10, 0.25, 0.50, 2 / 3, 0.75])
    assert len(budget["results"]) == 5
    for row in budget["results"]:
        assert row["difference_vs_email_everyone"]["ci_lower"] <= row[
            "difference_vs_email_everyone"
        ]["ci_upper"]
        assert 0 <= row["ranking_stability"]["mean_top_budget_jaccard"] <= 1
    assert 0 <= result["ranking_stability"]["mean_top_budget_jaccard"] <= 1
    assert len(result["customer_score_stability"]) == result["design"]["n_holdout"]
    assert report_path.exists()
    subgroup = result["global_policy_by_subgroup"]["newbie"]
    assert subgroup
    first = next(iter(subgroup.values()))
    assert 0 <= first["contact_share"] <= 1
    contrast = first["global_policy_minus_email_everyone"]
    assert contrast["ci_lower"] <= contrast["ci_upper"]


def test_policy_reliability_rejects_small_bootstrap():
    with pytest.raises(ValueError, match="20"):
        run_policy_reliability(_small_hillstrom(), n_bootstrap=10)


def test_policy_reliability_rejects_unknown_arm():
    frame = _small_hillstrom()
    frame.loc[0, "segment"] = "Unknown"
    with pytest.raises(ValueError, match="unknown"):
        run_policy_reliability(frame, n_bootstrap=20)
