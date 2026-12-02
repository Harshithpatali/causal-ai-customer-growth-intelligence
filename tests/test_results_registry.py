import json
import pytest
from causal_ai.results_registry import build_authoritative_results


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_registry_rejects_policy_flag_inconsistent_with_intervals(tmp_path):
    outcome = {"treated_rate": 0.2, "control_rate": 0.1, "ate": 0.1,
               "ci_lower": 0.05, "ci_upper": 0.15, "p_value": 0.01}
    spend = {"treated_mean": 2.0, "control_mean": 1.0, "ate": 1.0,
             "ci_lower": 0.5, "ci_upper": 1.5, "p_value": 0.01}
    write_json(tmp_path / "reports/advanced_statistics.json", {
        "visit": outcome, "conversion": outcome, "spend": spend,
        "spend_aipw": {"ate": 1.0}, "randomization_balance": {"max_abs_smd": 0.01},
        "design": {"n": 100, "pooled_email_propensity": 0.5},
    })
    write_json(tmp_path / "reports/repeated_seed_benchmark.json", {"summary": {"seeds": [1]}, "per_seed_results": []})
    write_json(tmp_path / "reports/benchmark_reconciliation.json", {
        "decision": {"any_policy_with_positive_95ci_vs_email_everyone": False},
        "repeated_seed": {},
        "cross_fitted": {"folds": 2, "budgets": [1.0], "policy_curves": {
            "T": [{"ipw_difference_vs_email_everyone": {"estimate": 0.2, "ci_lower": 0.1, "ci_upper": 0.3},
                   "dr_difference_vs_email_everyone": {"estimate": 0.2, "ci_lower": 0.1, "ci_upper": 0.3}}]
        }},
    })
    write_json(tmp_path / "reports/spend_prediction.json", {
        "baseline": {"mae": 2.0, "rmse": 3.0},
        "model_metrics": {"mae": 1.0, "rmse": 3.0, "r2": 0.0,
                          "conformal_interval": {"nominal_coverage": 0.9, "empirical_coverage": 0.9}},
        "split": {}, "model": "test",
    })
    with pytest.raises(ValueError, match="decision flag"):
        build_authoritative_results(tmp_path)


def test_registry_rejects_non_finite_primary_metric(tmp_path):
    outcome={"treated_rate":.2,"control_rate":.1,"ate":.1,"ci_lower":.05,"ci_upper":.15,"p_value":.01}
    spend={"treated_mean":2.,"control_mean":1.,"ate":1.,"ci_lower":.5,"ci_upper":1.5,"p_value":.01}
    write_json(tmp_path/"reports/advanced_statistics.json",{"visit":outcome,"conversion":outcome,
        "spend":{**spend,"ci_lower":float("nan")},"spend_aipw":{"ate":1.},
        "randomization_balance":{"max_abs_smd":.01},"design":{"n":100,"pooled_email_propensity":.5}})
    write_json(tmp_path/"reports/repeated_seed_benchmark.json",{"summary":{"seeds":[1]},"per_seed_results":[]})
    write_json(tmp_path/"reports/benchmark_reconciliation.json",{"decision":{"any_policy_with_positive_95ci_vs_email_everyone":False},
        "repeated_seed":{},"cross_fitted":{"folds":2,"budgets":[1.],"policy_curves":{"T":[
        {"ipw_difference_vs_email_everyone":{"estimate":0.,"ci_lower":-1.,"ci_upper":1.},
         "dr_difference_vs_email_everyone":{"estimate":0.,"ci_lower":-1.,"ci_upper":1.}}]}}})
    write_json(tmp_path/"reports/spend_prediction.json",{"baseline":{"mae":2.,"rmse":3.},
        "model_metrics":{"mae":1.,"rmse":3.,"r2":0.,"conformal_interval":{"nominal_coverage":.9,"empirical_coverage":.9}},
        "split":{},"model":"test"})
    with pytest.raises(ValueError,match="finite"):
        build_authoritative_results(tmp_path)
