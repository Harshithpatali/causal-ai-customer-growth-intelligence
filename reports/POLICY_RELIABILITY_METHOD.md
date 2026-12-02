# Policy reliability, budget evaluation and subgroup diagnostics

## Research objective

Evaluate whether one globally ranked T-learner targeting policy is robust to the contact budget, training-sample variation and customer composition. These are historical randomized-holdout diagnostics, not prospective validation.

## Contact-budget evaluation

The report evaluates five pre-specified contact fractions: 10%, 25%, 50%, 66.7% and 75%. A single T-learner ranking is produced on the holdout; each budget changes only the top-k cutoff. Customers are not re-ranked for each budget.

For every budget, the artifact reports:
- Realized contact share and IPW policy value (estimated spend per eligible customer).
- Paired percentile-bootstrap 95% interval for the difference versus email-everyone.
- Bootstrap top-budget Jaccard overlap and mean selection frequency among customers selected by the point policy.

The point-model ranking is held fixed while the training split is resampled and the T-learner is refit. This isolates sensitivity to the available training sample, conditional on the model specification. These score bands are not formal individual CATE confidence intervals.

## Subgroup diagnostics

The policy is ranked globally once. Its decisions and IPW value are then examined within pre-treatment recency, history segment, channel, new-customer and prior-purchase groups. This is a subgroup breakdown of one common policy, not subgroup-specific optimization.

Subgroup intervals are exploratory, small groups are suppressed by a minimum sample size, and the analysis has no multiplicity correction. A positive subgroup point estimate is not evidence of a reliably different treatment effect.

## Frozen candidate policy

The experiment-design runner fits the pre-specified T-learner on all historical rows after the holdout policy diagnostics, then persists both outcome pipelines as artifacts/frozen_targeting_policy.joblib. The associated reports/frozen_policy_spec.json records the model hash, dataset fingerprint, feature list, seed, hyperparameters, score definition and top-66.7% decision rule.

This is a versioned candidate for a prospective experiment, not production approval. The model is trained on the Hillstrom experiment; transportability to another business, population or campaign remains unknown. Do not change the candidate after prospective enrollment starts.

## Prospective experiment design

The generated protocol compares three randomized arms:
1. Frozen model targeting (top 66.7%).
2. Email everyone.
3. Email nobody.

The primary outcome is incremental contribution margin per eligible randomized customer. Analyze by intention to treat. The two primary contrasts are targeting versus email-everyone and targeting versus email-nobody; multiplicity control, guardrails, missing-data handling and stopping rules must be specified before launch.

The generated sample-size scenarios use historical Hillstrom spend variability only as an illustrative proxy. They are explicitly not valid final power calculations for contribution margin. A business must supply finance-approved contribution-margin variability, a minimum detectable effect, campaign cost assumptions, eligible population size and expected data loss before final sample-size approval.

## Economic limitation

Hillstrom contains spend, not product-level costs, contribution margin, discount leakage or email delivery/platform costs. Historical IPW values and intervals are therefore spend-based. They must not be described as profit or incremental contribution margin.

For a live campaign, compute the customer-level net contribution margin in a pre-specified attribution window, deduct variable product and promotion costs plus campaign costs, and compare randomized-arm means per eligible customer.

## Rebuild

~~~bash
python scripts/run_policy_reliability.py --seed 42 --bootstrap 100
python scripts/run_policy_experiment_design.py --seed 42 --contact-fraction 0.6666666667
pytest -q
~~~

Generated outputs:
- reports/policy_reliability.json
- artifacts/frozen_targeting_policy.joblib
- reports/frozen_policy_spec.json
- reports/policy_experiment_design.json
- reports/prospective_policy_experiment_protocol.md
