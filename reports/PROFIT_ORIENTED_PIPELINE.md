# Profit-oriented modelling and policy evaluation

## Decision objective

The pipeline selects a customer-contact policy to maximize incremental net contribution under a campaign budget:

\[
\text{Incremental net contribution}
=
\text{incremental spend}\times\text{contribution margin}
-
\text{contact share}\times\text{contact cost}.
\]

Hillstrom records spend and randomized email assignment; it does not contain observed contribution margin or delivery cost. Those values must be supplied as finance-approved assumptions. The resulting historical analysis is a contribution scenario, not realized business profit.

## Leakage-safe design

The historical randomized data is split once, stratified by the original three randomized arms:

- 60% training: fit T-, S-, X- and R-learners and outcome nuisance models.
- 20% validation: choose the learner and contact fraction.
- 20% untouched randomized test: evaluate the one frozen validation-selected policy once.

The R-learner outcome nuisance is itself cross-fitted inside the training partition. The pooled email propensity is known from the design (2/3). The two email creative arms are pooled only for the pre-specified pooled-email estimand.

## Economic policy construction

The break-even uplift threshold is contact cost divided by contribution margin. Customers must have predicted incremental spend above this threshold. Because the current pipeline assumes one common per-email contact cost, selecting the highest predicted-uplift customers among economically eligible customers is the exact equal-cost allocation under the contact-share cap. It contacts no more than the pre-specified budget-feasible fraction. Customer-specific delivery costs would require a variable-cost knapsack extension.

Validation compares the candidate learner/contact-fraction combinations using paired doubly-robust net-contribution differences versus email-nobody. A candidate is selected only when its validation 95% lower confidence bound is positive. Otherwise the policy falls back to email-nobody.

## Final test and promotion gate

The selected learner and contact fraction are frozen before the test split is scored. The final test estimates paired doubly-robust net contribution against both email-nobody and email-everyone, with paired bootstrap intervals. A candidate is approved only for a prospective randomized experiment if both 95% lower confidence bounds are above zero. Failure to pass is not proof of no effect; it means the available evidence is insufficient to promote.

The test is not a new experiment. A prospective randomized campaign remains necessary before unrestricted production use. The one-shot runner refuses to overwrite an existing evaluation report to reduce repeated holdout peeking.

## Run

Use finance-approved values, not defaults copied from the illustrative dashboard:

~~~bash
python scripts/run_profit_oriented_pipeline.py \
  --campaign-budget 1000 \
  --contribution-margin 0.40 \
  --contact-cost 0.05 \
  --eligible-population 64000
~~~

The workflow file at .github/workflows/profit-policy.yml provides a manual, one-shot execution on the main branch. It commits the evaluation report and commits a model artifact only if the strict prospective-experiment promotion gate passes.

## Interpretation

- Policy selection uncertainty is addressed by separating validation from the final test.
- The bootstrap interval conditions on fitted models and the selected policy; it does not include all model-training uncertainty.
- The test result is specific to the historical Hillstrom population and spend outcome.
- Margin, contact cost, budget and target population must reflect the intended business.
- An approved artifact is a candidate for a prospective randomized test, not automatic production approval.
