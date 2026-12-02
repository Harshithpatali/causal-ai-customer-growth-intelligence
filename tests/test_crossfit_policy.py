import numpy as np
import pandas as pd
import pytest

from causal_ai.crossfit_policy import run_crossfit_policy_evaluation


def _hillstrom_fixture(n=600, seed=91):
    rng = np.random.default_rng(seed)
    segments = np.resize(
        ["No E-Mail", "Mens E-Mail", "Womens E-Mail"], n
    )
    rng.shuffle(segments)
    history = rng.gamma(2.5, 90, n)
    recency = rng.integers(1, 13, n)
    treatment = (segments != "No E-Mail").astype(int)
    effect = np.select(
        [segments == "Mens E-Mail", segments == "Womens E-Mail"],
        [0.25 + (history > 250) * 0.2, 0.1 + (recency < 5) * 0.15],
        default=0.0,
    )
    spend = np.maximum(0, 0.8 + history * 0.002 + effect
                       + rng.normal(0, 1.5, n))
    spend[rng.random(n) < 0.65] = 0.0
    conversion = (spend > 0).astype(int)
    return pd.DataFrame({
        "recency": recency,
        "history_segment": rng.choice(["low", "medium", "high"], n),
        "history": history,
        "mens": rng.integers(0, 2, n),
        "womens": rng.integers(0, 2, n),
        "zip_code": rng.choice(["Urban", "Rural", "Suburban"], n),
        "newbie": rng.integers(0, 2, n),
        "channel": rng.choice(["Web", "Phone", "Multichannel"], n),
        "segment": segments,
        "spend": spend,
        "conversion": conversion,
        "visit": conversion,
    })


def test_crossfit_policy_evaluation_uses_complete_out_of_fold_predictions(tmp_path):
    output = tmp_path / "crossfit.json"
    result = run_crossfit_policy_evaluation(
        _hillstrom_fixture(),
        n_splits=3,
        seed=13,
        n_bootstrap=100,
        budgets=(0.5, 1.0),
        n_estimators=24,
        artifact_path=output,
    )

    assert result["design"]["fold_assignment_complete"] is True
    assert "within each held-out fold" in result["method"]["policy_construction"].lower()
    assert result["design"]["fold_sizes"] == [200, 200, 200]
    assert set(result["learner_policy_curves"]) == {
        "T-learner", "S-learner", "X-learner", "R-learner", "Consensus rank ensemble"
    }
    assert set(result["ranking_diagnostics"]) == {
        "T-learner", "S-learner", "X-learner", "R-learner", "Consensus rank ensemble"
    }
    for learner, rows in result["learner_policy_curves"].items():
        assert [row["contact_budget"] for row in rows] == [0.5, 1.0]
        assert rows[0]["realized_contact_share"] == pytest.approx(0.5)
        assert rows[1]["realized_contact_share"] == pytest.approx(1.0)
        assert rows[1]["ipw_difference_vs_email_everyone"]["estimate"] == pytest.approx(0)
        assert rows[1]["dr_difference_vs_email_everyone"]["estimate"] == pytest.approx(0)
        assert rows[0]["dr_difference_vs_email_everyone"]["ci_lower"] <= rows[0][
            "dr_difference_vs_email_everyone"
        ]["ci_upper"]
        assert np.isfinite(rows[0]["policy_value_dr"])
    assert output.exists()


def test_crossfit_policy_evaluation_rejects_invalid_budget():
    with pytest.raises(ValueError, match="budget"):
        run_crossfit_policy_evaluation(
            _hillstrom_fixture(), n_splits=3, n_bootstrap=100,
            budgets=(0.0,), n_estimators=20,
        )


def test_crossfit_policy_evaluation_rejects_too_few_folds():
    with pytest.raises(ValueError, match="three"):
        run_crossfit_policy_evaluation(
            _hillstrom_fixture(), n_splits=2, n_bootstrap=100,
            n_estimators=20,
        )
