# Identification, validation and limitations

## Authoritative methodology and results

This document records the estimand, identification assumptions, implemented estimators, canonical evidence and limits of interpretation. It is the authoritative methodological companion to the machine-readable results registry at [`reports/authoritative_results.json`](authoritative_results.json). The source hierarchy and reproducible build sequence are documented in [`reports/SOURCE_OF_TRUTH.md`](SOURCE_OF_TRUTH.md).

The README, decision brief and model card should link here rather than reproduce competing descriptions of the methodology. Executive numeric summaries must come from the canonical JSON. Rebuild upstream benchmark outputs before regenerating that snapshot:

```bash
python scripts/run_benchmark_reconciliation.py
python scripts/build_authoritative_results.py
python scripts/build_executive_documents.py
python scripts/update_evaluation_reports.py
```

Detailed estimator-specific outputs remain in the benchmark JSON files and [full evaluation report](full_evaluation.md).

## Project, dataset and estimand

This project analyzes the Kevin Hillstrom / MineThatData 2008 randomized email experiment (64,000 observations). The primary intention-to-treat estimand compares assignment to the pooled mixture of Mens E-Mail and Womens E-Mail against No E-Mail. Pooling defines a mixture intervention; it does not identify creative-specific effects, the effect of opening an email, or an individual's latent treatment effect.

## Identification assumptions

1. Random assignment / exchangeability under the documented experiment mechanism.
2. Consistency between assigned campaign condition and observed outcome.
3. Positivity: pooled email propensity 2/3 and no-email propensity 1/3.
4. No interference between customers; household/social spillovers are not measured.
5. Correct measurement of visit, conversion and spend in the experiment window.
6. Only pre-treatment covariates are used as features. Opens, clicks, visits and conversion are post-assignment and are not adjustment controls for the total assignment effect.

In this randomized design, the unadjusted difference-in-means is the design-based ATE estimator. Balance diagnostics are useful but cannot prove the assignment mechanism or no interference.

## Implemented estimators and models

The current repository implements:

- Welch difference-in-means and confidence intervals for continuous spend.
- Two-proportion inference for binary outcomes.
- A two-part spend/hurdle predictor (purchase occurrence × positive-spend severity), which is outcome prediction, not a causal estimator.
- T-, S- and X-learner uplift benchmarks, plus an R-learner benchmark and a consensus rank policy.
- Inverse-propensity-weighted (IPW) and doubly robust (DR) policy-value estimators on randomized holdouts.
- A cross-fitted AIPW estimate for the pooled randomized spend contrast.
- Repeated-seed split-sensitivity diagnostics, paired bootstrap policy contrasts, budget curves, subgroup/creative diagnostics and exploratory Qini/AUUC ranking diagnostics.
- A customer contribution-scenario engine with exact descending-value sorting for equal contact costs and exact 0/1 knapsack dynamic programming for variable contact costs.

The DR estimator is a doubly robust score/policy-value evaluation with trained outcome nuisance models. It is not evidence of an observational doubly robust learner under arbitrary confounding. No propensity-score matching or causal forest is claimed. Detailed estimator definitions and numerical results are in the [full evaluation report](full_evaluation.md) and underlying benchmark JSONs.

## Canonical randomized results

The current canonical snapshot records:

- Spend ATE: **+$0.596796 per customer**, 95% CI **[+$0.376185, +$0.817407]**.
- Cross-fitted AIPW spend ATE: **+$0.5938800402 per customer**.
- Conversion ATE: **+0.495457 percentage points**.
- Visit ATE: **+6.088196 percentage points**.
- Largest absolute baseline standardized mean difference: **0.015321**.
- Five repeated seeds and five cross-fitting folds; no tested policy has a positive lower 95% confidence bound versus email-everyone across the evaluated policy grid.

These results concern average spend/response in one historical experiment. They do not establish model superiority, individual causal effects, modern campaign performance or realized profit.

## Allocation engine interpretation

The dashboard imports `estimate_customer_contribution` and `allocate_contribution_budget` from `src/causal_ai/profit_optimization.py`. The older `src/causal_ai/optimization.py` module is a compatibility wrapper for historical callers; it delegates to the newer engine and preserves legacy result keys.

For equal contact costs, selecting eligible customers in descending expected net contribution is exact under the engine's eligibility rule. For variable contact costs, the engine uses a 0/1 knapsack dynamic program with costs and budget represented in integer cents. It maximizes the sum of modelled expected net contribution subject to the budget and optional contact-count cap. Costs with more than two decimal places are rejected in this exact-cent mode rather than silently rounded.

The mathematical allocation is exact for the supplied point estimates and cent-denominated inputs. That does **not** make the objective or the resulting customer ranking causally validated: uplift scores, contribution margins and contact costs are uncertain or assumed. The default dashboard scenario is an exploratory point-estimate scenario; conservative eligibility can instead require a positive lower-bound net contribution when a defensible uplift interval is supplied.

## Profitability evaluation and decision rule

The campaign planner now reports a separate randomized-holdout contribution scenario. It uses the holdout IPW policy values for model targeting, email-everyone and email-nobody. Email-nobody is the incremental-spend baseline:

- Model policy net contribution per eligible customer = (model-policy spend value − email-nobody spend value) × assumed contribution margin − model-policy contact rate × assumed contact cost.
- Email-everyone net contribution per eligible customer = (email-everyone spend value − email-nobody spend value) × assumed contribution margin − assumed contact cost.
- Model-minus-email-everyone uncertainty interval = paired IPW spend-contrast interval × assumed margin + contact-cost savings from the model policy's lower contact rate.

The contact rate is saved directly by newly trained model artifacts. For older artifacts it is inferred from the IPW match rate using the known pooled treatment propensity of 2/3. The transformed interval conditions on the supplied margin, cost and contact-rate assumptions; it does not include uncertainty in those assumptions or in the estimated contact rate.

This is a scenario translation of randomized-holdout spend evidence, not observed accounting profit. It excludes costs not represented in the supplied contact-cost and contribution-margin assumptions, and it does not establish that the model policy is better than email-everyone. A policy should only be called commercially superior when a pre-specified randomized evaluation supports positive incremental net contribution against the relevant comparator.

## Limitations and required validation

- Repeated seeds reuse one dataset and are split-sensitivity checks, not independent experiments or external validation.
- Cross-fit bootstrap intervals condition on out-of-fold predictions and omit full model refitting/model-selection uncertainty.
- Customer-level potential outcomes and individual effects are not observed.
- Subgroup diagnostics are exploratory; multiplicity and effective sample sizes limit confirmatory interpretation.
- Contact cost and contribution margin are assumptions absent from the dataset. Allocations are sensitivity scenarios, not financial recommendations.
- A prospective randomized experiment on a new eligible population is required before operational deployment claims.
- For a future observational deployment, define a DAG and adjustment set before fitting, assess overlap/effective sample size, compare appropriate estimators and perform explicit unmeasured-confounding sensitivity analysis. The randomized Hillstrom dataset cannot identify those observational biases.

## Summary

The defensible conclusion is that pooled email assignment increased average spend in the historical randomized experiment, while the tested uplift policies have not demonstrated superiority over email-everyone. Customer-level scores and budget allocations remain exploratory, even though the variable-cost allocation algorithm is an exact solution to its stated discrete optimization problem.
