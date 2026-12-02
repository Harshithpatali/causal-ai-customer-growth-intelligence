# Model card: spend prediction, uplift benchmarking and contribution scenarios

## Intended use

Educational research on the historical Hillstrom / MineThatData randomized email experiment. Outcome prediction, uplift ranking, policy-value estimation and contribution scenarios are presented as separate tasks.

**Not approved for live campaign targeting, customer-level causal claims, profit forecasting or production allocation.**

The authoritative estimand and methodological interpretation are defined in [Identification, validation and limitations](IDENTIFICATION_AND_LIMITATIONS.md). The authoritative numeric snapshot is [`authoritative_results.json`](authoritative_results.json); document-generation and source hierarchy are described in [`SOURCE_OF_TRUTH.md`](SOURCE_OF_TRUTH.md).

## Data and estimand

- Dataset: 64,000 observations from the 2008 Hillstrom randomized experiment.
- Primary estimand: intention-to-treat effect of pooled email assignment versus no email.
- Features: pre-treatment customer attributes only.
- Outcomes: visit, conversion and one-period spend.

## Implemented model and estimator scope

### Outcome prediction

A two-part hurdle model estimates purchase occurrence and positive spend severity; expected spend is their product. Evaluation uses disjoint train/calibration/test partitions, repeated random splits, a training-mean baseline and arm-stratified split-conformal residual intervals. This is an outcome prediction task, not a causal estimator.

### Uplift learners and policy evaluation

- T-, S- and X-learners, plus an R-learner benchmark and consensus rank policy.
- Random, recency-first and historical-spend-first comparison policies.
- IPW and doubly robust (DR) policy-value evaluation on randomized holdouts.
- Cross-fitted AIPW for the pooled randomized spend contrast.
- Paired bootstrap policy contrasts, repeated-seed split sensitivity, policy-budget curves, subgroup/creative diagnostics and exploratory Qini/AUUC ranking diagnostics.

The DR score uses outcome nuisance models and randomized holdout evaluation. It must not be represented as proof of robustness to arbitrary unmeasured confounding in an observational deployment. No propensity-score matching or causal forest is claimed.

## Contribution allocation

The dashboard uses the `profit_optimization` engine. Equal-cost allocation uses exact descending-value sorting; variable-cost allocation uses exact 0/1 knapsack dynamic programming on cent-denominated contact costs and budget. The solution is optimal for the supplied discrete objective and assumptions, not proof that customer-level model scores are true causal effects. The compatibility module `optimization.py` delegates to this engine for existing callers.

## Commercial decision support

The campaign planner translates randomized-holdout IPW spend policy values into assumption-based incremental net contribution against email-nobody. It applies user-supplied contribution margin and contact cost, and compares the frozen model policy with email-everyone. This does not establish realized profit or policy superiority; the transformed interval excludes uncertainty in the commercial assumptions. The identification and limitations note documents the formula and caveats.

## Canonical evidence

The canonical numeric summary is [`authoritative_results.json`](authoritative_results.json); detailed estimator outputs are in the linked machine-readable source reports and [full evaluation](full_evaluation.md).

- Spend ATE: **+$0.5967960667** per customer (95% CI **[+$0.3761852702, +$0.8174068633]**).
- Cross-fitted AIPW spend ATE: **+$0.5938800402** per customer.
- The evaluated cross-fitted policy grid has no policy whose lower 95% confidence bound is above email-everyone under IPW or DR.
- Spend model MAE is **$2.061481** versus **$2.122388** baseline; RMSE is marginally worse and R-squared is approximately zero.
- The separate global-ranking T-learner reliability checkpoint underperforms email-everyone at the 66.7% reference budget.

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
