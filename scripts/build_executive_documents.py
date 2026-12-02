"""Regenerate executive documents from the canonical JSON result registry.

Detailed benchmark tables remain generated from their detailed source reports.
This module is deliberately small: it only formats top-level portfolio metrics.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _money(value: float, digits: int = 6) -> str:
    return f"${float(value):,.{digits}f}"


def build_executive_documents(root: Path = ROOT) -> None:
    root = Path(root)
    result_path = root / "reports" / "authoritative_results.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))

    ate = result["average_treatment_effect"]
    spend = ate["spend"]
    conversion = ate["conversion"]
    visit = ate["visit"]
    prediction = result["spend_prediction"]
    uplift = result["uplift_policy_evaluation"]
    smd = result["randomization"]["max_absolute_standardized_mean_difference"]

    decision = f"""# Decision Brief — Email Experiment and Customer Growth

## Executive decision

**The pooled email assignment increased average customer spend in this historical randomized experiment. The current uplift-targeting policies have not demonstrated superiority to emailing everyone.**

**Decision:** Do not deploy the customer-level ranking as a superior targeting policy. Retain email-everyone as the benchmark and run a pre-registered randomized policy experiment before changing contact allocation.

## The experiment

The 2008 Hillstrom / MineThatData dataset contains **{result['sample_size']:,}** randomized observations across No E-Mail, Mens E-Mail and Womens E-Mail. The primary intention-to-treat contrast pools the two email creatives against no email. The pooled email assignment propensity is **{result['randomization']['pooled_email_propensity']:.6f}**.

## Canonical average treatment effects

These figures are rendered from `reports/authoritative_results.json`. Do not edit values manually.

| Outcome | Email mean/rate | Control mean/rate | ATE | 95% confidence interval |
|---|---:|---:|---:|---:|
| Visit | {visit['treated_rate']:.4%} | {visit['control_rate']:.4%} | {visit['ate'] * 100:+.4f} pp | [{visit['ci_lower'] * 100:+.4f}, {visit['ci_upper'] * 100:+.4f}] pp |
| Conversion | {conversion['treated_rate']:.4%} | {conversion['control_rate']:.4%} | {conversion['ate'] * 100:+.4f} pp | [{conversion['ci_lower'] * 100:+.4f}, {conversion['ci_upper'] * 100:+.4f}] pp |
| Spend per customer | {_money(spend['treated_mean'], 4)} | {_money(spend['control_mean'], 4)} | {_money(spend['ate'])} | [{_money(spend['ci_lower'])}, {_money(spend['ci_upper'])}] |

Cross-fitted AIPW spend ATE: **{_money(ate['aipw_spend_ate'])} per customer**. It is close to, but not identical with, the design-based difference-in-means estimate. Both estimate average spend, not profit.

## Targeting decision

The canonical registry records **{uplift['repeated_seed_count']} repeated seeds** and **{uplift['crossfit_folds']} cross-fitting folds**. Across the evaluated contact-budget and learner grid, the registry decision is: **{uplift['decision']}**

Repeated splits reuse the same experiment. Cross-fit intervals condition on out-of-fold predictions and omit full model-selection uncertainty; they are not external replications.

## Spend prediction is not uplift validation

- Training-mean baseline MAE: **{_money(prediction['baseline_mae'])}**; hurdle model MAE: **{_money(prediction['model_mae'])}** ({prediction['mae_improvement_fraction']:.2%} lower).
- Baseline RMSE: **{_money(prediction['baseline_rmse'])}**; model RMSE: **{_money(prediction['model_rmse'])}**.
- Model R-squared: **{prediction['model_r2']:.6f}**.
- Nominal conformal coverage: **{prediction['conformal_nominal_coverage']:.0%}**; empirical marginal coverage: **{prediction['conformal_empirical_coverage']:.2%}**.

This is weak outcome prediction and does not validate individual treatment effects or uplift ranking.

## Business implications and next action

The data contain no observed email delivery cost or product contribution margin. Any net-contribution figure is a scenario result based on user-supplied assumptions, not realized profit.

1. Keep the ATE and policy-value questions separate.
2. Obtain actual contact costs and contribution-margin data.
3. Pre-register a targeted-policy versus email-everyone versus no-email randomized test.
4. Specify the primary outcome, guardrails, eligibility, sample size and stopping rule before launch.
5. Evaluate the policy on an untouched randomized sample.

## Identification and scope

The primary ATE relies on the upstream randomization, consistency, positivity, no interference and correct outcome measurement. Only pre-treatment covariates are used in uplift features. The largest absolute baseline standardized mean difference is **{smd:.6f}**; balance diagnostics do not prove the assignment mechanism. Individual potential outcomes are not observed. The project does not claim client delivery or production deployment.

**Methodology and limitations:** [Identification, validation and limitations](../reports/IDENTIFICATION_AND_LIMITATIONS.md).  
**Source hierarchy:** [Results source of truth](../reports/SOURCE_OF_TRUTH.md).
"""

    model_card = f"""# Model card: spend prediction, uplift benchmarking and contribution scenarios

## Intended use

Educational research on the historical Hillstrom / MineThatData randomized email experiment. Outcome prediction, uplift ranking, policy-value estimation and contribution scenarios are separate tasks.

**Not approved for live campaign targeting, customer-level causal claims, profit forecasting or production allocation.**

## Data and estimand

- Dataset: {result['sample_size']:,} observations from the 2008 Hillstrom randomized experiment.
- Primary estimand: intention-to-treat effect of pooled email assignment versus no email.
- Features: pre-treatment customer attributes only.
- Outcomes: visit, conversion and one-period spend.

## Implemented model and estimator scope

### Outcome prediction
A two-part hurdle model estimates purchase occurrence and positive spend severity; expected spend is their product. Evaluation uses disjoint train/calibration/test partitions, repeated random splits, a training-mean baseline and arm-stratified split-conformal residual intervals. This is outcome prediction, not a causal estimator.

### Uplift learners and policy evaluation
- T-, S- and X-learners, plus an R-learner benchmark and consensus rank policy.
- Random, recency-first and historical-spend-first comparison policies.
- IPW and doubly-robust policy-value evaluation on randomized holdouts.
- Cross-fitted AIPW for the pooled randomized spend contrast.
- Paired bootstrap policy contrasts, repeated-seed split sensitivity, policy-budget curves, subgroup/creative diagnostics and exploratory Qini/AUUC ranking diagnostics.

The DR score uses outcome nuisance models and randomized holdout evaluation. It must not be represented as proof of robustness to arbitrary unmeasured confounding in an observational deployment. No propensity-score matching or causal forest is claimed.

## Canonical evidence

All executive metrics below are read from `reports/authoritative_results.json`; detailed estimator outputs are in the linked machine-readable source reports and [full evaluation](full_evaluation.md).

- Spend ATE: **{_money(spend['ate'])}** per customer (95% CI **[{_money(spend['ci_lower'])}, {_money(spend['ci_upper'])}]**).
- Cross-fitted AIPW spend ATE: **{_money(ate['aipw_spend_ate'])}**.
- Repeated split count: **{uplift['repeated_seed_count']}**; cross-fitting folds: **{uplift['crossfit_folds']}**.
- Policy decision: **{uplift['decision']}**
- Spend model MAE: **{_money(prediction['model_mae'])}** versus **{_money(prediction['baseline_mae'])}** baseline; RMSE is **{_money(prediction['model_rmse'])}** versus **{_money(prediction['baseline_rmse'])}** baseline; R-squared is **{prediction['model_r2']:.6f}**.
 
## Known limitations and risks

- Repeated splits reuse one historical experiment; they are not independent replications.
- Cross-fit bootstrap intervals condition on out-of-fold predictions and omit full model-refit/model-selection uncertainty.
- Individual treatment effects are not directly observed; scores can be noisy and unstable.
- Conformal coverage is marginal, not guaranteed within every subgroup.
- Subgroup diagnostics are exploratory and require multiplicity-aware prospective validation.
- Contact cost and contribution margin are absent from the source data. Optimizer output is assumption-based scenario contribution, never realized profit.

## Evidence required before deployment

1. Freeze candidate model, policy, eligible population, contact budget and analysis plan.
2. Run a new randomized test against email-everyone and email-nobody.
3. Use incremental contribution margin per eligible customer as the primary outcome where observed cost and margin data are available.
4. Pre-specify guardrails, power, stopping rules and subgroup analyses.
5. Require replicated positive incremental value and monitoring before production use.
"""

    (root / "docs" / "DECISION_BRIEF.md").write_text(decision, encoding="utf-8")
    (root / "reports" / "model_card.md").write_text(model_card, encoding="utf-8")
    print("Regenerated docs/DECISION_BRIEF.md and reports/model_card.md from reports/authoritative_results.json")


if __name__ == "__main__":
    build_executive_documents()
