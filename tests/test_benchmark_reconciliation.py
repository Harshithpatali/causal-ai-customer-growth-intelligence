import json

from causal_ai.benchmark_reconciliation import build_reconciliation


def test_reconciliation_detects_no_superior_policy(tmp_path):
    repeated = {
        "summary": {
            "seeds": [21, 42, 63, 84, 105],
            "metric_summary": {
                name: {metric: {"mean": 1.0, "standard_deviation": 0.1}
                       for metric in ("policy_value_ipw", "policy_value_dr", "auuc_ht", "qini_ht")}
                for name in ("T-learner", "S-learner", "X-learner", "R-learner", "Consensus rank ensemble")
            },
            "winner_counts": {},
            "ranking_stability": {
                name: {} for name in ("T-learner", "S-learner", "X-learner", "R-learner", "Consensus rank ensemble")
            },
        },
        "per_seed_results": [
            {"bootstrap_policy_contrasts_vs_email_everyone": {
                name + " vs Email everyone": {
                    "estimate": -0.1, "bootstrap_ci_lower": -0.2, "bootstrap_ci_upper": -0.01
                } for name in ("T-learner", "S-learner", "X-learner", "R-learner", "Consensus rank ensemble")
            }} for _ in range(5)
        ],
    }
    crossfit = {
        "design": {"n": 600, "n_splits": 5, "budgets": [0.5, 1.0]},
        "learner_policy_curves": {
            name: [
                {"contact_budget": 0.5, "policy_value_ipw": 0.8, "policy_value_dr": 0.8,
                 "ipw_difference_vs_email_everyone": {"estimate": -0.2, "ci_lower": -0.3, "ci_upper": -0.1},
                 "dr_difference_vs_email_everyone": {"estimate": -0.2, "ci_lower": -0.3, "ci_upper": -0.1}},
                {"contact_budget": 1.0, "policy_value_ipw": 1.0, "policy_value_dr": 1.0,
                 "ipw_difference_vs_email_everyone": {"estimate": 0, "ci_lower": 0, "ci_upper": 0},
                 "dr_difference_vs_email_everyone": {"estimate": 0, "ci_lower": 0, "ci_upper": 0}},
            ] for name in ("T-learner", "S-learner", "X-learner", "R-learner", "Consensus rank ensemble")
        },
        "ranking_diagnostics": {},
    }
    rp, cp, op = tmp_path / "repeat.json", tmp_path / "crossfit.json", tmp_path / "out.json"
    rp.write_text(json.dumps(repeated))
    cp.write_text(json.dumps(crossfit))
    result = build_reconciliation(rp, cp, op)
    assert result["decision"]["any_policy_with_positive_95ci_vs_email_everyone"] is False
    assert op.exists()
