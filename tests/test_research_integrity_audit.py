import json

from scripts.audit_research_integrity import run_research_integrity_audit


def _write(root, path, payload):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload), encoding="utf-8")


def test_research_integrity_audit_passes_consistent_evidence(tmp_path):
    reports = tmp_path / "reports"
    _write(reports, "authoritative_results.json", {
        "average_treatment_effect": {"spend": {"ate": 0.5}, "aipw_spend_ate": 0.49},
        "profitability": {"profit_claim_permitted": False},
    })
    _write(reports, "advanced_statistics.json", {
        "spend": {"ate": 0.5}, "spend_aipw": {"ate": 0.49},
    })
    _write(reports, "profit_policy_evaluation.json", {
        "design": {"test_touched_for_selection": False, "test_evaluated_once": True},
        "final_randomized_test": {"promotion": {"status": "not_promoted"}},
    })
    _write(reports, "phase2_model_improvement.json", {
        "design": {
            "test_outcomes_used_for_fitting_or_selection": False,
            "test_predictions_generated": False, "test_evaluated": False,
        },
        "sealed_test_partition": {"status": "reserved_not_accessed"},
    })
    _write(reports, "phase2_uplift_diagnostics.json", {
        "test_touched": False, "results": {"train": {}, "validation": {}},
    })
    _write(reports, "spend_prediction.json", {"model_metrics": {"r2": 0.0}})
    (reports / "model_card.md").write_text("Not approved for production use.", encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "The canonical source of truth is authoritative_results.json.", encoding="utf-8"
    )

    result = run_research_integrity_audit(tmp_path)
    assert result["passed"] is True
    assert result["failed_count"] == 0


def test_research_integrity_audit_detects_nonfinite_values_and_test_leakage(tmp_path):
    reports = tmp_path / "reports"
    _write(reports, "authoritative_results.json", {
        "average_treatment_effect": {"spend": {"ate": float("nan")}},
        "profitability": {"profit_claim_permitted": True},
    })
    _write(reports, "advanced_statistics.json", {
        "spend": {"ate": 0.5}, "spend_aipw": {"ate": 0.4},
    })
    _write(reports, "profit_policy_evaluation.json", {
        "design": {"test_touched_for_selection": True, "test_evaluated_once": False},
        "final_randomized_test": {"promotion": {"status": "not_promoted"}},
    })
    _write(reports, "phase2_model_improvement.json", {
        "design": {
            "test_outcomes_used_for_fitting_or_selection": True,
            "test_predictions_generated": False, "test_evaluated": False,
        },
        "sealed_test_partition": {"status": "reserved_not_accessed"},
    })
    _write(reports, "phase2_uplift_diagnostics.json", {
        "test_touched": True, "results": {"train": {}, "test": {}},
    })
    _write(reports, "spend_prediction.json", {})
    (reports / "model_card.md").write_text("Not approved for production.", encoding="utf-8")
    (tmp_path / "README.md").write_text("source of truth", encoding="utf-8")

    result = run_research_integrity_audit(tmp_path)
    assert result["passed"] is False
    assert result["failed_count"] >= 5
