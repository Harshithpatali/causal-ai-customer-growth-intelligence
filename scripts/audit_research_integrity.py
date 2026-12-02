"""Validate report consistency and explicit holdout/evidence-governance contracts."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


REQUIRED_JSON = (
    "authoritative_results.json",
    "advanced_statistics.json",
    "profit_policy_evaluation.json",
    "phase2_model_improvement.json",
    "phase2_uplift_diagnostics.json",
    "spend_prediction.json",
)


def _finite_tree(value, path="$"):
    issues = []
    if isinstance(value, dict):
        for key, child in value.items():
            issues.extend(_finite_tree(child, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            issues.extend(_finite_tree(child, f"{path}[{index}]"))
    elif isinstance(value, float) and not math.isfinite(value):
        issues.append(f"{path} is non-finite")
    return issues


def run_research_integrity_audit(root: str | Path = ".") -> dict:
    root = Path(root)
    reports = root / "reports"
    checks = []
    payloads = {}

    def check(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": str(detail)})

    for filename in REQUIRED_JSON:
        path = reports / filename
        if not path.exists():
            check(f"exists:{filename}", False, f"Missing report: {path}")
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            payloads[filename] = payload
            finite_issues = _finite_tree(payload)
            check(
                f"valid_json:{filename}",
                not finite_issues,
                "JSON parsed and all numeric values are finite"
                if not finite_issues else "; ".join(finite_issues[:5]),
            )
        except (OSError, json.JSONDecodeError) as exc:
            check(f"valid_json:{filename}", False, exc)

    canonical = payloads.get("authoritative_results.json", {})
    advanced = payloads.get("advanced_statistics.json", {})
    if canonical and advanced:
        canonical_spend = canonical.get("average_treatment_effect", {}).get("spend", {}).get("ate")
        advanced_spend = advanced.get("spend", {}).get("ate")
        spend_ok = (
            isinstance(canonical_spend, (int, float))
            and isinstance(advanced_spend, (int, float))
            and math.isclose(canonical_spend, advanced_spend, rel_tol=0, abs_tol=1e-8)
        )
        check(
            "canonical_spend_ate_matches_advanced_statistics",
            spend_ok,
            f"canonical={canonical_spend}; advanced={advanced_spend}",
        )

        canonical_aipw = canonical.get("average_treatment_effect", {}).get("aipw_spend_ate")
        advanced_aipw = advanced.get("spend_aipw", {}).get("ate")
        aipw_ok = (
            isinstance(canonical_aipw, (int, float))
            and isinstance(advanced_aipw, (int, float))
            and math.isclose(canonical_aipw, advanced_aipw, rel_tol=0, abs_tol=1e-8)
        )
        check(
            "canonical_aipw_matches_advanced_statistics",
            aipw_ok,
            f"canonical={canonical_aipw}; advanced={advanced_aipw}",
        )

    profit = payloads.get("profit_policy_evaluation.json", {})
    if profit:
        design = profit.get("design", {})
        check(
            "historical_test_not_used_for_selection",
            design.get("test_touched_for_selection") is False,
            f"test_touched_for_selection={design.get('test_touched_for_selection')}",
        )
        check(
            "historical_test_evaluated_once",
            design.get("test_evaluated_once") is True,
            f"test_evaluated_once={design.get('test_evaluated_once')}",
        )
        test = profit.get("final_randomized_test", {})
        promotion = test.get("promotion", {})
        status = promotion.get("status")
        check(
            "promotion_gate_is_explicit",
            status in {"not_promoted", "approved_for_prospective_experiment_only"},
            f"promotion_status={status}",
        )
        if status == "approved_for_prospective_experiment_only":
            evaluation = test.get("evaluation", {})
            against_none = evaluation.get("incremental_net_contribution_vs_email_nobody", {})
            against_all = evaluation.get("incremental_net_contribution_vs_email_everyone", {})
            positive = (
                against_none.get("ci_lower", -math.inf) > 0
                and against_all.get("ci_lower", -math.inf) > 0
            )
            check(
                "promotion_requires_both_positive_lower_bounds",
                positive,
                f"vs_no_email lower={against_none.get('ci_lower')}; vs_everyone lower={against_all.get('ci_lower')}",
            )

    phase2 = payloads.get("phase2_model_improvement.json", {})
    if phase2:
        design = phase2.get("design", {})
        sealed = phase2.get("sealed_test_partition", {})
        flags_ok = (
            design.get("test_outcomes_used_for_fitting_or_selection") is False
            and design.get("test_predictions_generated") is False
            and design.get("test_evaluated") is False
            and sealed.get("status") == "reserved_not_accessed"
        )
        check(
            "phase2_model_selection_keeps_test_sealed",
            flags_ok,
            f"design={design}; sealed_status={sealed.get('status')}",
        )

    diagnostics = payloads.get("phase2_uplift_diagnostics.json", {})
    if diagnostics:
        diagnostics_ok = (
            diagnostics.get("test_touched") is False
            and set(diagnostics.get("results", {})) == {"train", "validation"}
        )
        check(
            "phase2_oof_diagnostics_exclude_test",
            diagnostics_ok,
            f"test_touched={diagnostics.get('test_touched')}; partitions={list(diagnostics.get('results', {}))}",
        )

    canonical_profit = canonical.get("profitability", {})
    check(
        "profit_not_misrepresented_as_observed",
        canonical_profit.get("profit_claim_permitted") is False,
        f"profit_claim_permitted={canonical_profit.get('profit_claim_permitted')}",
    )

    model_card = reports / "model_card.md"
    if model_card.exists():
        text = model_card.read_text(encoding="utf-8").lower()
        check(
            "model_card_discloses_nonproduction_status",
            "not approved" in text and "production" in text,
            "Model card contains an explicit production-use restriction",
        )
    else:
        check("model_card_discloses_nonproduction_status", False, "reports/model_card.md is missing")

    readme = root / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8").lower()
        check(
            "readme_identifies_canonical_results",
            "authoritative_results.json" in text and "source of truth" in text,
            "README links the canonical results registry and source hierarchy",
        )
    else:
        check("readme_identifies_canonical_results", False, "README.md is missing")

    return {
        "schema_version": "1.0",
        "audit": "research_integrity_and_evidence_governance",
        "passed": bool(checks) and all(item["passed"] for item in checks),
        "checks": checks,
        "check_count": len(checks),
        "failed_count": sum(not item["passed"] for item in checks),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", default="reports/research_integrity_audit.json")
    args = parser.parse_args()
    result = run_research_integrity_audit(args.root)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
