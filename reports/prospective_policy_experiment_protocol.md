# Prospective randomized policy experiment protocol

## Status

**Protocol template only — not an executed experiment and not evidence of policy effectiveness.** The historical Hillstrom dataset is used for method development. The policy must be frozen and evaluated on a new eligible population before operational use.

## Objective and primary estimand

Compare a frozen customer-targeting policy with an email-everyone policy on incremental business value.

- **Primary estimand:** intention-to-treat difference in mean incremental contribution margin per eligible customer between assignment to the frozen targeting policy and assignment to email-everyone.
- **Primary outcome:** contribution margin over a pre-specified attribution window, net of campaign delivery, discount, returns and other variable costs.
- **Secondary outcomes:** revenue/spend, purchase conversion, visit rate, unsubscribe/complaint rate, and contact frequency.
- Do not substitute historical spend or gross revenue for contribution margin if costs can be measured.

## Population and unit

Define eligibility before randomization. Exclude customers without valid contact permission, invalid contact details, recent opt-outs, and any pre-specified suppression categories. Use a persistent customer/account identifier in the live system to prevent repeat randomization and cross-arm contamination. The historical Hillstrom source has no such stable identifier.

The randomization unit should be the customer/account, not an email send or individual event. If customers can share accounts or household identities, define a cluster-level unit to reduce interference.

## Freeze the candidate policy

Before enrollment, archive and hash:

1. Feature definitions and point-in-time data extraction logic.
2. Trained model artifact and software environment.
3. Ranking score, contact budget, tie-breaking rule and eligibility filters.
4. Selected creative assignment rule.
5. Attribution window, primary outcome, exclusions and analysis code.

Choose one budget in advance. Do not select the best contact rate after examining prospective outcomes. If several budgets are scientifically important, pre-register them as a multiplicity-controlled family or use a separate discovery experiment followed by a confirmatory experiment.

The candidate policy should specify exactly who is contacted and which creative is sent. No online learning, threshold changes, model retraining or manual overrides during the confirmatory test except for documented safety or compliance stops.

## Randomization and comparison arms

Randomize eligible customers 1:1, stratified by pre-specified high-value baseline factors (for example, recency band, historical spend band and acquisition channel):

- **Arm A — Frozen targeting policy:** apply the archived ranking and contact the top pre-specified fraction. The remaining eligible customers receive no campaign email during the test window.
- **Arm B — Email everyone:** send the pre-specified campaign email to every eligible customer, using the same creative policy and send window.

Keep campaign content, offer, send timing, frequency caps, attribution window and downstream experience identical wherever the targeting policy does not intentionally differ. Record assignment, delivery, opens, clicks, bounces, opt-outs and actual campaign costs.

This design compares two operational policies, including their different contact rates. Analyze by randomized assignment (intention-to-treat), not by successful delivery or opens.

## Sample size and power

Do not copy the historical sample size blindly. Estimate the variance of the primary contribution-margin outcome and the smallest business-relevant effect using a recent, representative pilot or historical operational data. Pre-specify:

- two-sided alpha (normally 0.05);
- target power (normally at least 80%, preferably 90% for a costly rollout);
- minimum detectable incremental contribution margin per eligible customer;
- expected attrition, undelivered email rate and any cluster design effect;
- a single primary comparison and any multiplicity correction for secondary outcomes.

Document the calculation and assumptions before randomization. If the business-relevant margin effect is not known, run a blinded variance-estimation pilot rather than inventing an MDE.

## Analysis plan

1. Report enrollment counts, assignment balance, exclusions and delivery by randomized arm.
2. Estimate the unadjusted ITT difference in mean contribution margin with a two-sided 95% confidence interval.
3. Report a pre-specified covariate-adjusted estimate using only pre-treatment covariates as a precision sensitivity analysis.
4. Use customer/account-clustered uncertainty if the randomization or outcome structure requires it.
5. Report spend, conversion, visits, unsubscribes, complaints and cost components separately.
6. Report subgroup effects only for pre-specified subgroups, with interaction estimates and multiplicity-aware intervals. Treat unplanned subgroup patterns as exploratory.
7. Report policy assignment effects even if a customer did not receive or open the email.
8. Publish the analysis code, frozen policy hash, randomization seed/service record and a reproducible aggregate results table.

Do not use model-imputed individual treatment effects as observed ground truth. AIPW/DR estimates can be secondary diagnostics, but the randomized ITT policy comparison is the primary decision evidence.

## Monitoring, safety and stopping

Pre-specify monitoring for deliverability, opt-outs, spam complaints, customer support contacts, and technical failures. Define immediate pause thresholds with the email/compliance owner before launch. Avoid unplanned repeated significance testing; use a pre-specified sequential design if interim efficacy looks are required.

## Decision rule

Roll out only if the candidate policy demonstrates a statistically and commercially meaningful positive incremental contribution margin per eligible customer, with no unacceptable deterioration in customer-protection guardrails. Confirm the result in a second time period or population before making a broad production claim.

If the interval includes zero, the effect is too small to meet the business threshold, or guardrails worsen, retain email-everyone or the existing approved policy and continue research. Do not promote a policy based solely on higher spend, AUUC/Qini, a favorable subgroup, or a single historical holdout.
