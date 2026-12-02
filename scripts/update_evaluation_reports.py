"""Regenerate the evaluation report and model card from current machine-readable results.

The generated documents are complete replacements, not appended snapshots. This
prevents old benchmark values from remaining beside current metrics.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_report(name):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def money(value):
    return f"${float(value):,.4f}"


def metric(summary, name):
    item = summary[name]
    return f"{item['mean']:.4f} (range {item['minimum']:.4f}–{item['maximum']:.4f})"


def build_documents():
    repeated_spend = read_report("spend_prediction_repeated_seed.json")
    repeated_uplift = read_report("repeated_seed_benchmark.json")
    uplift = read_report("uplift_benchmark.json")
    advanced = read_report("advanced_statistics.json")
    policy_reliability = read_report("policy_reliability.json")
    profile = read_report("dataset_profile.json") if (ROOT / "reports" / "dataset_profile.json").exists() else None

    spend = repeated_spend["summary"]
    baseline, model = spend["baseline"], spend["model_metrics"]
    occurrence, severity = spend["purchase_occurrence"], spend["positive_spend"]
    coverage = spend["conformal_coverage"]
    uplift_metrics = repeated_uplift["summary"]["metric_summary"]
    strategies = []
    for name, values in uplift_metrics.items():
        ipw = values["policy_value_ipw"]
        dr = values.get("policy_value_dr", {})
        strategies.append(
            f"| {name} | {money(ipw['mean'])} ± {money(ipw['standard_deviation'])} "
            f"| {money(dr['mean']) if dr else 'n/a'} |"
        )

    ipw_contrasts = uplift.get("bootstrap_policy_contrasts_vs_email_everyone", {})
    dr_contrasts = uplift.get("doubly_robust_policy_contrasts_vs_email_everyone", {})
    contrast_rows = []
    for learner in ("T-learner", "S-learner", "X-learner"):
        key = learner + " vs Email everyone"
        ipw = ipw_contrasts.get(key)
        dr = dr_contrasts.get(key)
        if ipw and dr:
            contrast_rows.append(
                f"| {learner} | {money(ipw['estimate'])} "
                f"[{money(ipw['bootstrap_ci_lower'])}, {money(ipw['bootstrap_ci_upper'])}] "
                f"| {money(dr['estimate'])} "
                f"[{money(dr['bootstrap_ci_lower'])}, {money(dr['bootstrap_ci_upper'])}] |"
            )

    s_curve = uplift["budget_policy_curves"]["S-learner"]
    budget_rows = [
        f"| {row['budget_fraction']:.1%} | {money(row['policy_value_ipw']['value'])} | {money(row['policy_value_dr'])} | {money(row['dr_difference_vs_email_everyone']['estimate'])} [{money(row['dr_difference_vs_email_everyone']['bootstrap_ci_lower'])}, {money(row['dr_difference_vs_email_everyone']['bootstrap_ci_upper'])}] |"
        for row in s_curve
    ]
    subgroup_rows = []
    for dimension, groups in uplift["subgroup_policy_value"].items():
        for label, rows in groups.items():
            for row in rows:
                contrast = row["dr_difference_vs_subgroup_email_everyone"]
                subgroup_rows.append(
                    f"| {dimension} | {label} | {row['budget_fraction']:.1%} | {row['n']} | {money(row['policy_value_dr'])} | {money(contrast['estimate'])} [{money(contrast['bootstrap_ci_lower'])}, {money(contrast['bootstrap_ci_upper'])}] |"
                )
    creative_rows = []
    for name, values in uplift["multi_treatment_targeting"].items():
        for row in values["budget_policy_curve"]:
            contrast = row["dr_difference_vs_creative_email_everyone"]
            creative_rows.append(
                f"| {name} | {row['budget_fraction']:.1%} | {money(row['policy_value_dr'])} | {money(contrast['estimate'])} [{money(contrast['bootstrap_ci_lower'])}, {money(contrast['bootstrap_ci_upper'])}] |"
            )
    rank_rows = []
    for learner, values in repeated_uplift["summary"]["ranking_stability"].items():
        rho, jaccard = values["mean_spearman_rank_correlation"], values["mean_top_25pct_jaccard"]
        rank_rows.append(
            f"| {learner} | {rho:.3f} | {jaccard:.3f} | {len(values['pairwise_comparisons'])} |"
            if rho is not None and jaccard is not None
            else f"| {learner} | n/a | n/a | {len(values['pairwise_comparisons'])} |"
        )

    ate = advanced["spend"]
    reliability_overall = policy_reliability["overall_policy_comparison"]
    reliability_stability = policy_reliability["ranking_stability"]
    reliability_budget_rows = []
    for row in policy_reliability["budget_evaluation"]["results"]:
        contrast = row["difference_vs_email_everyone"]
        stability = row["ranking_stability"]
        reliability_budget_rows.append(
            f"| {row['contact_budget']:.1%} | {money(row['policy_value_ipw'])} "
            f"| {money(row['email_everyone_value_ipw'])} "
            f"| {money(contrast['difference_per_customer'])} "
            f"[{money(contrast['ci_lower'])}, {money(contrast['ci_upper'])}] "
            f"| {stability['mean_top_budget_jaccard']:.3f} |"
        )
    reliability_subgroup_rows = []
    for dimension, groups in policy_reliability["global_policy_by_subgroup"].items():
        for label, values in groups.items():
            contrast = values["global_policy_minus_email_everyone"]
            reliability_subgroup_rows.append(
                f"| {dimension} | {label} | {values['n']:,} "
                f"| {money(contrast['difference_per_customer'])} "
                f"[{money(contrast['ci_lower'])}, {money(contrast['ci_upper'])}] |"
            )
    reliability_section = f"""## Global-ranking T-learner policy reliability checkpoint

This is a separate, pre-specified policy reliability analysis. It ranks the holdout once using a T-learner and changes only the top-k contact cutoff across budgets. Subgroup values below evaluate this same global ranking; they are not subgroup-specific re-ranking. All values are historical spend per eligible customer, not contribution margin.

- Candidate decision at the reference 66.7% budget: **{reliability_overall['decision_status']}**.
- Global policy value: {money(reliability_overall['global_policy_value_ipw'])} per eligible customer.
- Email-everyone value: {money(reliability_overall['email_everyone_value_ipw'])} per eligible customer.
- Difference: {money(reliability_overall['difference']['difference_per_customer'])} [{money(reliability_overall['difference']['ci_lower'])}, {money(reliability_overall['difference']['ci_upper'])}].
- Interpretation: {reliability_overall['business_interpretation']}

| Contact budget | Policy IPW value | Email-everyone IPW value | Difference (95% paired bootstrap CI) | Top-budget Jaccard |
|---:|---:|---:|---:|---:|
{chr(10).join(reliability_budget_rows)}

### Bootstrap ranking stability

- Mean Spearman correlation with point ranking: {reliability_stability['mean_spearman_with_point_ranking']:.3f} (10th–90th percentile: {reliability_stability['spearman_p10']:.3f}–{reliability_stability['spearman_p90']:.3f}).
- Mean top-66.7% Jaccard overlap: {reliability_stability['mean_top_budget_jaccard']:.3f}.
- {reliability_stability['share_with_bootstrap_interval_crossing_zero']:.1%} of customer score bootstrap bands cross zero. These are training-resample score-stability bands, **not calibrated individual CATE confidence intervals**.

### Subgroup breakdown of the global ranking

These are exploratory subgroup contrasts without multiplicity correction. Do not treat them as established heterogeneous effects or customer eligibility rules.

| Subgroup dimension | Level | Holdout n | Global policy minus email-everyone (95% paired bootstrap CI) |
|---|---|---:|---:|
{chr(10).join(reliability_subgroup_rows)}

"""
    full = f"""# Full evaluation report

## Research conclusion

The Hillstrom randomized experiment supports a positive average effect of the pooled email assignment on spend. The current customer-level targeting models have **not demonstrated superiority to emailing everyone**. All uplift scores and budget allocations remain exploratory; this project is not a production-ready targeting system.

## Dataset and estimand

- Source: Kevin Hillstrom / MineThatData Email Analytics Challenge (2008).
- Raw observations: 64,000, with three randomized arms: No E-Mail, Mens E-Mail, and Womens E-Mail.
- Primary causal contrast: intention-to-treat effect of assignment to the pooled email-creative mixture versus no email.
- Features: pre-treatment customer attributes only.
- Outcomes: visit, conversion, and one-period spend.
- The source has no stable customer identifier. Exact row equality is not enough to infer duplicate customer identities; raw observations are retained.

## Design-based randomized result

The pooled email-minus-control spend ATE is **{money(ate['ate'])} per customer** (95% CI {money(ate['ci_lower'])} to {money(ate['ci_upper'])}). This is an average assignment effect identified by the upstream randomized design. It does not establish that a model can identify which individuals benefit.

## Two-part spend prediction

The stand-alone spend prediction task now uses a hurdle model:

1. A purchase-occurrence classifier estimates P(spend > 0 | X).
2. A positive-spend severity regressor estimates E(spend | spend > 0, X), using log1p targets and a Duan smearing correction.
3. Expected spend is the product of the two predictions.

Five seeds are different partitions of the same 64,000 observations, not independent replications.

| Overall held-out spend metric | Training-mean baseline | Hurdle model |
|---|---:|---:|
| MAE | {metric(baseline, 'mae')} | {metric(model, 'mae')} |
| RMSE | {metric(baseline, 'rmse')} | {metric(model, 'rmse')} |
| R² | {metric(baseline, 'r2')} | {metric(model, 'r2')} |

Purchase-occurrence classification across seeds:
- Brier score: {metric(occurrence, 'brier_score')}
- ROC-AUC: {metric(occurrence, 'roc_auc')}
- Average precision: {metric(occurrence, 'average_precision')}

Positive-spend severity among actual purchasers:
- MAE: {metric(severity, 'mae')}
- RMSE: {metric(severity, 'rmse')}
- R²: {metric(severity, 'r2')}

The nominal {coverage['nominal']:.0%} split-conformal interval had mean held-out coverage {coverage['mean']:.3f} (range {coverage['minimum']:.3f}–{coverage['maximum']:.3f}) across seeds. This is marginal coverage under exchangeability, not a conditional guarantee for every customer or subgroup.

## Uplift and policy validation

Policies are evaluated at multiple contact budgets. Models are trained on a separate training partition and evaluated on the randomized holdout. Repeated-seed values describe split sensitivity on this one experiment.

| Strategy | Mean IPW value ± across-seed SD | Mean DR value |
|---|---:|---:|
{chr(10).join(strategies)}

Seed-42 paired contrasts against emailing everyone:

| Learner | IPW difference per customer (95% paired bootstrap CI) | DR difference per customer (95% paired bootstrap CI) |
|---|---:|---:|
{chr(10).join(contrast_rows)}

A confidence interval that includes zero does not establish superiority. IPW and doubly-robust estimates are complementary estimators, not independent experiments. The DR outcome nuisance models are trained on the training split and evaluated on the held-out randomized sample; bootstrap intervals condition on the fitted models and do not capture model-selection uncertainty.

## Policy value across contact budgets

The S-learner is shown as an illustrative ranking, not a selected production policy. Contact fractions vary on the same randomized holdout. Values are per eligible customer.

| Contact budget | IPW policy value | DR policy value | DR difference vs email everyone (95% paired bootstrap CI) |
|---:|---:|---:|---:|
{chr(10).join(budget_rows)}

## Subgroup policy diagnostics

The S-learner is re-ranked within each pre-treatment subgroup at each budget. These exploratory estimates have noisy intervals, no multiplicity adjustment, and are not customer eligibility rules.

| Subgroup dimension | Level | Contact budget | Holdout n | DR policy value | DR difference vs subgroup email-everyone (95% CI) |
|---|---|---:|---:|---:|---:|
{chr(10).join(subgroup_rows)}

## Creative-specific policy diagnostics

Each creative is compared with no-email control using only the corresponding randomized two-arm subset (conditional propensity 0.5).

| Creative comparison | Contact budget within pair | DR policy value | DR difference vs creative email-everyone (95% CI) |
|---|---:|---:|---:|
{chr(10).join(creative_rows)}

## Ranking stability across repeated fits

Ranking agreement is measured on source-row positions common to two holdouts. The dataset has no persistent customer identifier; row positions are dataset-internal keys only. Top-quartile Jaccard is the overlap of the top-ranked quarter among common rows.

| Learner | Mean Spearman rank correlation | Mean top-25% Jaccard | Seed-pair comparisons |
|---|---:|---:|---:|
{chr(10).join(rank_rows)}

These measures assess split sensitivity, not the truth of individual treatment effects. Bootstrap intervals condition on fitted models and do not include all training or model-selection uncertainty.

{reliability_section}
## Limitations and decision guardrails

- Repeated seeds reuse the same historical randomized experiment; they are not external validation.
- A better purchase or spend predictor does not establish heterogeneous treatment-effect ranking.
- Customer-level potential outcomes and individual treatment effects are not directly observed.
- IPW and DR policy estimates have sampling uncertainty; model training and selection uncertainty are not fully represented by the paired holdout bootstrap.
- Contact costs, product margins, delivery costs, and long-term customer value are absent. Policy value is spend per eligible customer, not profit.
- The pooled treatment is a mixture of two creatives; creative-specific effects should be considered separately.
- A prospective randomized policy experiment on a new eligible population is required before operational targeting.

## Reproducibility

The raw CSV in `data/raw/hillstrom.csv` is the source of truth. The GitHub Actions research rebuild regenerates processed data, models, benchmarks, reports, and tests. See `reports/spend_prediction_repeated_seed.json`, `reports/repeated_seed_benchmark.json`, and `reports/uplift_benchmark.json` for machine-readable results.
"""

    model_card = f"""# Model card: two-part spend prediction and exploratory uplift research

## Intended use

This repository is an educational research workflow for analyzing a historical randomized email experiment. The spend prediction model is a cross-sectional outcome predictor. The uplift models are exploratory estimates for ranking policies on a randomized holdout.

**Not approved for live campaign targeting, customer-level causal claims, profit forecasting, or production allocation.**

## Data and target

- Dataset: Hillstrom / MineThatData Email Analytics Challenge (2008), 64,000 randomized observations.
- Treatment: pooled Mens E-Mail and Womens E-Mail versus No E-Mail for the primary binary analysis.
- Predictors: pre-treatment customer attributes only.
- Spend contains a large mass at zero and a right-skewed positive tail.

## Spend model architecture

The spend predictor is a two-part hurdle model:
- Purchase occurrence: HistGradientBoostingClassifier for P(spend > 0 | X).
- Positive-spend severity: HistGradientBoostingRegressor on log1p(spend) for positive observations, with a Duan smearing correction.
- Expected spend: purchase probability × conditional positive-spend mean.
- Evaluation: disjoint train/calibration/test partitions, five random seeds, training-mean baseline, occurrence metrics, positive-severity metrics, overall spend metrics, and arm-stratified split-conformal residual intervals.

The hurdle predictor estimates outcome levels. It is not itself a causal model and does not identify individual treatment effects.

## Uplift models and policy estimators

T-, S-, X- and R-learners, plus a rank-consensus ensemble, produce model-implied expected-spend uplift scores. Random, recency-first, and historical-spend-first strategies are comparison baselines. The cross-fitted policy analysis constructs top-k decisions separately within each held-out fold; the independent train/holdout benchmark remains a separate evaluation. Subgroup and creative-specific diagnostics are exploratory.

Policy values are reported using:
- Horvitz-Thompson inverse-propensity weighting (IPW).
- A doubly-robust (DR) score using outcome nuisance models trained on the training partition and evaluated on the independent randomized holdout.
- Paired bootstrap intervals for policy contrasts against emailing everyone.

The repeated-seed benchmark measures split sensitivity on the same historical data, not independent replication. Cross-fitted Qini diagnostics use within-fold percentile ranks because raw score scales differ across fold-specific models. Bootstrap intervals condition on fitted models and do not capture all model-training or model-selection uncertainty.

## Current evidence

The latest reproducible values are maintained in [the full evaluation report](full_evaluation.md) and the machine-readable reports. The randomized average treatment effect is positive, but the latest global-ranking T-learner policy reliability checkpoint underperforms email-everyone on the historical holdout at its 66.7% reference budget. Model rankings and budget outputs are exploratory. No policy is approved for production.

## Known risks

- Purchase occurrence and positive-spend severity can each be poorly calibrated even when their product appears reasonable.
- Log-scale severity modelling with smearing is an approximation to the conditional arithmetic mean.
- Conformal coverage is marginal under exchangeability and is not a guarantee for each subgroup.
- Individual causal effects are not observable; model-implied scores can be noisy or unstable.
- Policy bootstrap intervals are conditional on the fitted policy and nuisance models.
- The two email creatives are pooled for the primary binary estimand.
- Spend is not profit; costs and contribution margins are not present in the data.

## Required evidence before deployment

1. Freeze the model, policy, contact budget, outcome window, and analysis plan before a prospective test.
2. Compare the candidate policy with email-everyone, email-nobody, and business-rule baselines in a new randomized population.
3. Pre-specify a primary business outcome (preferably incremental contribution margin, not spend alone), guardrails, and stopping rules.
4. Report intention-to-treat effects, policy-value contrasts, uncertainty, subgroup checks, and implementation costs.
5. Require replicated positive incremental value and operational monitoring before any production claim.
"""

    return full, model_card


def main():
    full, card = build_documents()
    (ROOT / "reports" / "full_evaluation.md").write_text(full.rstrip() + "\n", encoding="utf-8")
    (ROOT / "reports" / "model_card.md").write_text(card.rstrip() + "\n", encoding="utf-8")
    print("Replaced full_evaluation.md and model_card.md with current generated evidence.")


if __name__ == "__main__":
    main()
