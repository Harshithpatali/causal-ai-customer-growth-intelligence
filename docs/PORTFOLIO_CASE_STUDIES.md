# Portfolio case studies

## Case study 1 — Randomized campaign impact

**Business question:** Did assignment to a pooled email campaign change
customer visit, conversion and spend?

**Method:** Intention-to-treat analysis of the three-arm Hillstrom experiment,
pooling the two email creatives against no email. Baseline balance, difference
in means and AIPW are reported separately.

**Finding:** Average spend increased by approximately $0.597 per customer
(95% CI $0.376 to $0.817). This is a historical experimental spend effect,
not profit or a forecast of current campaign performance.

## Case study 2 — Can uplift targeting beat email-everyone?

**Business question:** Can customer-level treatment-effect ranking improve
policy value under a limited contact budget?

**Method:** T-, S-, X- and R-learners plus a rank ensemble are evaluated using
repeated stratified holdouts and five-fold out-of-fold predictions. Policy
value is compared with email-everyone using known-propensity IPW and
doubly-robust estimators with paired bootstrap intervals.

**Finding:** The current evaluated policies have not established superiority
to email-everyone. The evidence-backed recommendation is to retain the
incumbent as the benchmark and run a prospective randomized policy test before
changing allocation.

## Case study 3 — From uplift to contribution scenarios

**Business question:** Under stated contribution-margin and contact-cost
assumptions, which customers would be eligible for contact within a budget?

**Method:** Convert estimated incremental spend to contribution, subtract
contact cost, optionally gate on a modelled lower bound, then allocate budget.
Equal-cost selection is optimal by sorting net contribution; variable-cost
selection uses a transparent greedy value-per-cost heuristic.

**Finding:** The output is a sensitivity/scenario analysis. It is not an
observed-profit result because the source dataset does not contain actual
contribution margin or contact cost. The business case must be recalculated
with real company economics and validated in a new experiment.
