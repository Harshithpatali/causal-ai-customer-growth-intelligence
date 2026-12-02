"""Refresh the narrative evaluation documents from generated, machine-readable reports."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- AUTO-GENERATED RESEARCH SNAPSHOT START -->"
END = "<!-- AUTO-GENERATED RESEARCH SNAPSHOT END -->"


def read_report(name: str) -> dict:
    path = ROOT / "reports" / name
    return json.loads(path.read_text(encoding="utf-8"))


def money(value) -> str:
    return f"${float(value):,.4f}"


def build_section() -> str:
    spend = read_report("spend_prediction.json")
    uplift = read_report("uplift_benchmark.json")
    repeated = read_report("repeated_seed_benchmark.json")
    advanced = read_report("advanced_statistics.json")

    baseline = spend["baseline"]
    model = spend["model_metrics"]
    interval = model["conformal_interval"]
    arm_lines = []
    for arm, values in spend["by_randomized_arm"].items():
        arm_lines.append(
            f"| {arm} | {values['n']} | {values['conformal_coverage']:.3f} "
            f"| {values['conformal_mean_width']:.3f} |"
        )

    repeated_metrics = repeated["summary"]["metric_summary"]
    uplift_lines = []
    for strategy, values in repeated_metrics.items():
        policy = values["policy_value_ipw"]
        uplift_lines.append(
            f"| {strategy} | {money(policy['mean'])} | "
            f"{money(policy['standard_deviation'])} |"
        )

    policy = uplift["binary_uplift_benchmark"]
    contrast = uplift["bootstrap_policy_contrasts_vs_email_everyone"]
    contrast_lines = []
    for strategy, values in contrast.items():
        contrast_lines.append(
            f"| {strategy} | {money(values['estimate'])} | "
            f"[{money(values['bootstrap_ci_lower'])}, "
            f"{money(values['bootstrap_ci_upper'])}] |"
        )

    ate = advanced["spend"]
    section = f"""## Latest reproducible model and policy evaluation

> This section is generated from the latest full-data rebuild. Repeated seeds are
> different partitions of the same historical randomized experiment, not
> independent replications or external validation.

### Spend prediction (cross-sectional, not time-series forecasting)

| Metric | Baseline (training mean) | Model |
|---|---:|---:|
| MAE | {baseline['mae']:.4f} | {model['mae']:.4f} |
| RMSE | {baseline['rmse']:.4f} | {model['rmse']:.4f} |
| R² | {baseline['r2']:.4f} | {model['r2']:.4f} |

The 90% split-conformal interval achieved {interval['empirical_coverage']:.3f}
overall held-out coverage (nominal {interval['nominal_coverage']:.2f}); mean
interval width was {interval['mean_width']:.3f}. Calibration is stratified by
randomized assignment arm, with a transparent pooled fallback for small
calibration strata.

| Randomized arm | Test rows | Empirical interval coverage | Mean interval width |
|---|---:|---:|---:|
{chr(10).join(arm_lines)}

### Repeated-seed uplift policy values

| Strategy | Mean holdout policy value | Across-seed SD |
|---|---:|---:|
{chr(10).join(uplift_lines)}

### Paired policy contrasts against emailing everyone

| Strategy | Difference per customer | Paired bootstrap 95% CI |
|---|---:|---:|
{chr(10).join(contrast_lines)}

The confidence interval, rather than point-estimate rank alone, determines
whether a targeting policy has demonstrated superiority. Do not claim a
targeting win when its paired interval includes zero.

### Randomized average treatment effect

The design-based pooled email-minus-control spend estimate is
{money(ate['ate'])} per customer (95% CI
[{money(ate['ci_lower'])}, {money(ate['ci_upper'])}]). This is an average
assignment effect and is distinct from the harder customer-level uplift
ranking problem.

### Interpretation guardrails

- A predictive improvement does not establish causal uplift or policy value.
- Repeated random seeds measure split sensitivity on this one dataset.
- Marginal conformal coverage is not a guarantee for every subgroup.
- The randomized holdout policy evaluation remains the decision criterion;
  the spend prediction model is not a targeting validation.
"""
    return f"{START}\n{section}\n{END}"


def replace_section(path: Path, block: str) -> None:
    current = path.read_text(encoding="utf-8")
    if START in current and END in current:
        before = current.split(START, 1)[0].rstrip()
        after = current.split(END, 1)[1].lstrip()
        updated = f"{before}\n\n{block}\n"
        if after:
            updated += f"\n{after}"
    else:
        updated = current.rstrip() + "\n\n" + block + "\n"
    path.write_text(updated, encoding="utf-8")


def main() -> None:
    block = build_section()
    replace_section(ROOT / "reports" / "full_evaluation.md", block)
    replace_section(ROOT / "reports" / "model_card.md", block)
    print("Updated reports/full_evaluation.md and reports/model_card.md")


if __name__ == "__main__":
    main()
