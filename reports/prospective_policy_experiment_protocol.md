# Prospective randomized policy experiment protocol

Protocol: policy-experiment-v1.0.0
Candidate policy: hillstrom-t-learner-v1.0.0
Candidate model SHA-256: b199af7410363ef5dc5e7693602ee232300a092beaca8dfff1ba5e8a287570b4
Status: Design template only; not registered, launched or validated.

## Objective

Estimate whether a frozen model-targeting policy creates incremental contribution margin relative to emailing everyone and emailing nobody.

## Randomized arms

| Arm | Policy |
|---|---|
| A | Frozen T-learner targets the top 66.7% of eligible customers |
| B | Email every eligible customer |
| C | Email nobody |

## Population, eligibility and randomization

Define eligibility before randomization. Exclude customers without valid contact permission, invalid contact details, recent opt-outs and pre-specified suppression categories. Use a persistent customer/account identity key to prevent repeat randomization and cross-arm contamination; the historical Hillstrom data has no stable customer ID.

Randomize customers (or households where spillovers are plausible) in equal proportions, preferably within pre-specified strata such as recency, prior spend and channel. Use the same creative policy, send window, offer, frequency cap and downstream experience across arms wherever the targeting policy does not intentionally differ. Record assignment, delivery, opens, clicks, bounces, opt-outs and campaign costs.

Analyze by intention to treat. Delivery failures and non-openers remain in their randomized arms. Assess household/account spillovers and use cluster-level randomization where linked identities make interference plausible.

## Outcomes and estimands

Primary outcome: incremental contribution margin per eligible randomized customer over a pre-specified attribution window.

- A vs B: targeting-policy value relative to email-everyone.
- A vs C: incremental value of the targeting policy relative to no campaign.
- B vs C: overall campaign effect.

Contribution margin must deduct variable product costs, discounts, email delivery/platform charges and attributable operating costs. The Hillstrom dataset contains spend but not these inputs, so historical spend is not a profit proxy.

## Freeze and governance

- Policy version: hillstrom-t-learner-v1.0.0
- Serialized model: artifacts/frozen_targeting_policy.joblib
- Model SHA-256: b199af7410363ef5dc5e7693602ee232300a092beaca8dfff1ba5e8a287570b4
- Historical dataset SHA-256: f3f505665173dd50ee5652502a7d1bd568c5690d1760780bb43236e17cd362d3
- Do not change model weights, features, eligibility, contact threshold, creative, attribution window or outcome definition after enrollment begins.
- Keep assignment logs and delivery logs separately; delivery failures remain in the assigned arm for the primary ITT analysis.

## Power and sample size

The following are illustrative spend-based scenarios only. They use the historical spend standard deviation as a proxy, not contribution-margin variability, and therefore must not be used as the final campaign sample-size decision.

| Illustrative MDE per customer | Approx. customers per arm | Approx. total (3 arms) |
|---:|---:|---:|
| $0.25 | 68,770 | 206,310 |
| $0.50 | 17,193 | 51,579 |
| $1.00 | 4,299 | 12,897 |

Planning assumptions: two primary contrasts, Bonferroni-adjusted two-sided alpha 0.025 per contrast, 80% power, equal arm sizes, normal approximation. Recalculate using finance-approved contribution-margin standard deviation, minimum detectable effect, expected data loss and allocation constraints.

## Analysis, monitoring and decision rules

Report enrollment, assignment balance, exclusions and delivery by randomized arm. Estimate unadjusted ITT differences in mean contribution margin with two-sided confidence intervals; a pre-specified covariate-adjusted estimate may be a precision sensitivity analysis using pre-treatment covariates only. Use customer/account-clustered uncertainty when required by the randomization or outcome structure.

Report revenue/spend, conversion, visits, opt-outs, complaints and each cost component separately. Subgroup effects are secondary; pre-specify subgroup hypotheses and multiplicity-aware intervals or label all unplanned patterns exploratory. Do not treat model-imputed individual effects as observed ground truth.

Pre-specify pause thresholds for deliverability, opt-outs, spam complaints, customer support contacts and technical failures. Avoid unplanned significance peeking; use a sequential design if interim efficacy looks are required.

Roll out only if the policy demonstrates statistically and commercially meaningful positive incremental contribution margin per eligible customer without unacceptable guardrail deterioration. Confirm in a second time period or population before making a broad production claim.

## Pre-launch checklist

- [ ] Finance approves the customer-level contribution-margin calculation.
- [ ] Business owner specifies the minimum worthwhile effect and campaign costs.
- [ ] Analyst calculates power and sample size using contribution-margin variability.
- [ ] Eligibility, identity resolution, household spillovers and randomization are tested.
- [ ] Creative, contact frequency, attribution window and campaign dates are frozen.
- [ ] Primary contrasts, multiplicity adjustment, guardrails and stopping rules are registered.
- [ ] Assignment, delivery, outcome and cost data pipelines pass an end-to-end dry run.

## Interpretation

A positive point estimate alone is insufficient. Report effect estimates, confidence intervals, absolute contribution margin, costs, guardrails and operational feasibility. Do not deploy unless the pre-specified evidence supports a positive and practically meaningful incremental contribution margin.
