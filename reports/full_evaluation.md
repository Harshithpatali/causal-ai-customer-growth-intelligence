# Full evaluation report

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

The pooled email-minus-control spend ATE is **$0.5968 per customer** (95% CI $0.3762 to $0.8174). This is an average assignment effect identified by the upstream randomized design. It does not establish that a model can identify which individuals benefit.

## Two-part spend prediction

The stand-alone spend prediction task now uses a hurdle model:

1. A purchase-occurrence classifier estimates P(spend > 0 | X).
2. A positive-spend severity regressor estimates E(spend | spend > 0, X), using log1p targets and a Duan smearing correction.
3. Expected spend is the product of the two predictions.

Five seeds are different partitions of the same 64,000 observations, not independent replications.

| Overall held-out spend metric | Training-mean baseline | Hurdle model |
|---|---:|---:|
| MAE | 2.0532 (range 1.9370–2.1513) | 1.9733 (range 1.8678–2.0678) |
| RMSE | 14.2716 (range 12.2286–16.3025) | 14.2729 (range 12.2300–16.3068) |
| R² | -0.0001 (range -0.0003–-0.0000) | -0.0003 (range -0.0006–0.0001) |

Purchase-occurrence classification across seeds:
- Brier score: 0.0089 (range 0.0089–0.0089)
- ROC-AUC: 0.5843 (range 0.5252–0.6189)
- Average precision: 0.0129 (range 0.0107–0.0147)

Positive-spend severity among actual purchasers:
- MAE: 78.2730 (range 65.7050–89.8437)
- RMSE: 105.9702 (range 90.7463–120.6052)
- R²: -0.1238 (range -0.2192–-0.0617)

The nominal 90% split-conformal interval had mean held-out coverage 0.900 (range 0.891–0.905) across seeds. This is marginal coverage under exchangeability, not a conditional guarantee for every customer or subgroup.

## Uplift and policy validation

Each policy is evaluated at a fixed contact share matching the pooled randomized email allocation. The policy rankings are generated from models trained on a separate training partition; values are evaluated on the randomized holdout. Repeated-seed values below describe sensitivity to partition choice on this one experiment.

| Strategy | Mean IPW value ± across-seed SD | Mean DR value |
|---|---:|---:|
| T-learner | $1.1362 ± $0.1808 | $1.1443 |
| S-learner | $1.2492 ± $0.1432 | $1.2590 |
| X-learner | $1.1739 ± $0.2355 | $1.1814 |
| Random (seeded) | $1.1700 ± $0.0982 | $1.1738 |
| Recency (more recent first) | $1.0316 ± $0.1045 | $1.0460 |
| Historical spend (highest first) | $1.1170 ± $0.1083 | $1.1232 |

Seed-42 paired contrasts against emailing everyone:

| Learner | IPW difference per customer (95% paired bootstrap CI) | DR difference per customer (95% paired bootstrap CI) |
|---|---:|---:|
| T-learner | $-0.2465 [$-0.4730, $-0.0357] | $-0.2219 [$-0.4734, $0.0334] |
| S-learner | $-0.0775 [$-0.3757, $0.2721] | $-0.0534 [$-0.3807, $0.3003] |
| X-learner | $-0.1637 [$-0.3952, $0.0607] | $-0.1417 [$-0.4195, $0.1057] |

A confidence interval that includes zero does not establish superiority. IPW and doubly-robust estimates are complementary estimators, not independent experiments. The DR outcome nuisance models are trained on the training split and evaluated on the held-out randomized sample; bootstrap intervals condition on the fitted models and do not capture model-selection uncertainty.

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
