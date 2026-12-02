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

Policies are evaluated at multiple contact budgets. Models are trained on a separate training partition and evaluated on the randomized holdout. Repeated-seed values describe split sensitivity on this one experiment.

| Strategy | Mean IPW value ± across-seed SD | Mean DR value |
|---|---:|---:|
| T-learner | $1.1362 ± $0.1808 | $1.1443 |
| S-learner | $1.2492 ± $0.1432 | $1.2590 |
| X-learner | $1.1690 ± $0.2447 | $1.1776 |
| R-learner | $1.1769 ± $0.1240 | $1.1861 |
| Consensus rank ensemble | $1.1744 ± $0.2013 | $1.1846 |
| Random (seeded) | $1.1700 ± $0.0982 | $1.1738 |
| Recency (more recent first) | $1.0316 ± $0.1045 | $1.0460 |
| Historical spend (highest first) | $1.1170 ± $0.1083 | $1.1232 |

Seed-42 paired contrasts against emailing everyone:

| Learner | IPW difference per customer (95% paired bootstrap CI) | DR difference per customer (95% paired bootstrap CI) |
|---|---:|---:|
| T-learner | $-0.2465 [$-0.4730, $-0.0357] | $-0.2219 [$-0.4734, $0.0334] |
| S-learner | $-0.0775 [$-0.3757, $0.2721] | $-0.0534 [$-0.3807, $0.3003] |
| X-learner | $-0.1564 [$-0.3883, $0.0671] | $-0.1361 [$-0.4173, $0.1080] |

A confidence interval that includes zero does not establish superiority. IPW and doubly-robust estimates are complementary estimators, not independent experiments. The DR outcome nuisance models are trained on the training split and evaluated on the held-out randomized sample; bootstrap intervals condition on the fitted models and do not capture model-selection uncertainty.

## Policy value across contact budgets

The S-learner is shown as an illustrative ranking, not a selected production policy. Contact fractions vary on the same randomized holdout. Values are per eligible customer.

| Contact budget | IPW policy value | DR policy value | DR difference vs email everyone (95% paired bootstrap CI) |
|---:|---:|---:|---:|
| 10.0% | $0.8861 | $0.9151 | $-0.2818 [$-0.6818, $0.1380] |
| 25.0% | $0.8608 | $0.8920 | $-0.3049 [$-0.6840, $0.1247] |
| 50.0% | $1.0144 | $1.0479 | $-0.1490 [$-0.4630, $0.1714] |
| 66.7% | $1.1108 | $1.1435 | $-0.0534 [$-0.3543, $0.2386] |
| 75.0% | $1.1415 | $1.1740 | $-0.0229 [$-0.2922, $0.2447] |
| 100.0% | $1.1883 | $1.1969 | $0.0000 [$0.0000, $0.0000] |

## Subgroup policy diagnostics

The S-learner is re-ranked within each pre-treatment subgroup at each budget. These exploratory estimates have noisy intervals, no multiplicity adjustment, and are not customer eligibility rules.

| Subgroup dimension | Level | Contact budget | Holdout n | DR policy value | DR difference vs subgroup email-everyone (95% CI) |
|---|---|---:|---:|---:|---:|
| recency_band | 1-4 | 25.0% | 6903 | $1.3661 | $-0.2500 [$-0.9503, $0.5866] |
| recency_band | 1-4 | 50.0% | 6903 | $1.5473 | $-0.0689 [$-0.8069, $0.5775] |
| recency_band | 1-4 | 66.7% | 6903 | $1.6287 | $0.0125 [$-0.5357, $0.7665] |
| recency_band | 1-4 | 100.0% | 6903 | $1.6162 | $0.0000 [$0.0000, $0.0000] |
| recency_band | 5-8 | 25.0% | 4134 | $1.0075 | $-0.0018 [$-0.6615, $0.5918] |
| recency_band | 5-8 | 50.0% | 4134 | $0.9606 | $-0.0487 [$-0.6332, $0.4628] |
| recency_band | 5-8 | 66.7% | 4134 | $1.0408 | $0.0315 [$-0.4530, $0.4382] |
| recency_band | 5-8 | 100.0% | 4134 | $1.0093 | $0.0000 [$0.0000, $0.0000] |
| recency_band | 9-12 | 25.0% | 4963 | $0.2822 | $-0.4877 [$-0.8697, $-0.1503] |
| recency_band | 9-12 | 50.0% | 4963 | $0.4264 | $-0.3436 [$-0.6736, $-0.0627] |
| recency_band | 9-12 | 66.7% | 4963 | $0.5463 | $-0.2236 [$-0.4813, $0.0523] |
| recency_band | 9-12 | 100.0% | 4963 | $0.7700 | $0.0000 [$0.0000, $0.0000] |
| history_segment | 1) $0 - $100 | 25.0% | 5726 | $0.9290 | $-0.0361 [$-0.4228, $0.2942] |
| history_segment | 1) $0 - $100 | 50.0% | 5726 | $0.9766 | $0.0115 [$-0.3390, $0.2997] |
| history_segment | 1) $0 - $100 | 66.7% | 5726 | $1.0661 | $0.1010 [$-0.1247, $0.3570] |
| history_segment | 1) $0 - $100 | 100.0% | 5726 | $0.9651 | $0.0000 [$0.0000, $0.0000] |
| history_segment | 2) $100 - $200 | 25.0% | 3606 | $0.4999 | $-0.3305 [$-0.8278, $0.3182] |
| history_segment | 2) $100 - $200 | 50.0% | 3606 | $0.6616 | $-0.1688 [$-0.7457, $0.4930] |
| history_segment | 2) $100 - $200 | 66.7% | 3606 | $0.8480 | $0.0176 [$-0.4355, $0.5304] |
| history_segment | 2) $100 - $200 | 100.0% | 3606 | $0.8304 | $0.0000 [$0.0000, $0.0000] |
| history_segment | 3) $200 - $350 | 25.0% | 3044 | $0.9078 | $-0.2183 [$-0.9199, $0.6462] |
| history_segment | 3) $200 - $350 | 50.0% | 3044 | $1.0211 | $-0.1051 [$-0.8845, $0.6059] |
| history_segment | 3) $200 - $350 | 66.7% | 3044 | $1.1449 | $0.0187 [$-0.7268, $0.6750] |
| history_segment | 3) $200 - $350 | 100.0% | 3044 | $1.1261 | $0.0000 [$0.0000, $0.0000] |
| history_segment | 4) $350 - $500 | 25.0% | 1600 | $1.2906 | $-0.5178 [$-2.0224, $1.1914] |
| history_segment | 4) $350 - $500 | 50.0% | 1600 | $1.3133 | $-0.4952 [$-1.7583, $0.8321] |
| history_segment | 4) $350 - $500 | 66.7% | 1600 | $1.3324 | $-0.4760 [$-1.9670, $0.7197] |
| history_segment | 4) $350 - $500 | 100.0% | 1600 | $1.8084 | $0.0000 [$0.0000, $0.0000] |
| history_segment | 5) $500 - $750 | 25.0% | 1246 | $0.7088 | $-1.0694 [$-2.5369, $0.0921] |
| history_segment | 5) $500 - $750 | 50.0% | 1246 | $0.7020 | $-1.0762 [$-2.3055, $-0.0803] |
| history_segment | 5) $500 - $750 | 66.7% | 1246 | $0.8718 | $-0.9063 [$-2.5189, $-0.0488] |
| history_segment | 5) $500 - $750 | 100.0% | 1246 | $1.7782 | $0.0000 [$0.0000, $0.0000] |
| history_segment | 6) $750 - $1,000 | 25.0% | 468 | $0.4038 | $-1.9752 [$-4.1667, $-0.5207] |
| history_segment | 6) $750 - $1,000 | 50.0% | 468 | $1.1160 | $-1.2630 [$-2.8897, $-0.0044] |
| history_segment | 6) $750 - $1,000 | 66.7% | 468 | $1.4527 | $-0.9263 [$-2.5883, $0.1389] |
| history_segment | 6) $750 - $1,000 | 100.0% | 468 | $2.3790 | $0.0000 [$0.0000, $0.0000] |
| history_segment | 7) $1,000 + | 25.0% | 310 | $5.8451 | $2.6845 [$-4.7366, $12.9855] |
| history_segment | 7) $1,000 + | 50.0% | 310 | $6.4756 | $3.3150 [$-3.4884, $12.6411] |
| history_segment | 7) $1,000 + | 66.7% | 310 | $6.4728 | $3.3122 [$-3.5638, $13.9659] |
| history_segment | 7) $1,000 + | 100.0% | 310 | $3.1606 | $0.0000 [$0.0000, $0.0000] |
| zip_code | Rural | 25.0% | 2398 | $1.3828 | $0.1886 [$-0.6419, $1.0127] |
| zip_code | Rural | 50.0% | 2398 | $0.9290 | $-0.2652 [$-0.9578, $0.3551] |
| zip_code | Rural | 66.7% | 2398 | $1.1481 | $-0.0461 [$-0.5117, $0.3856] |
| zip_code | Rural | 100.0% | 2398 | $1.1942 | $0.0000 [$0.0000, $0.0000] |
| zip_code | Surburban | 25.0% | 7270 | $0.8642 | $0.1839 [$-0.3608, $0.8831] |
| zip_code | Surburban | 50.0% | 7270 | $0.9426 | $0.2623 [$-0.3074, $0.7469] |
| zip_code | Surburban | 66.7% | 7270 | $0.9773 | $0.2970 [$-0.1573, $0.8808] |
| zip_code | Surburban | 100.0% | 7270 | $0.6803 | $0.0000 [$0.0000, $0.0000] |
| zip_code | Urban | 25.0% | 6332 | $1.0008 | $-0.7903 [$-1.4142, $-0.2453] |
| zip_code | Urban | 50.0% | 6332 | $1.1812 | $-0.6099 [$-1.1006, $-0.1510] |
| zip_code | Urban | 66.7% | 6332 | $1.3322 | $-0.4589 [$-0.9724, $-0.0127] |
| zip_code | Urban | 100.0% | 6332 | $1.7911 | $0.0000 [$0.0000, $0.0000] |
| channel | Multichannel | 25.0% | 2006 | $0.9591 | $-0.8419 [$-2.0321, $0.4233] |
| channel | Multichannel | 50.0% | 2006 | $1.2713 | $-0.5298 [$-1.4389, $0.3481] |
| channel | Multichannel | 66.7% | 2006 | $1.2223 | $-0.5788 [$-1.5990, $0.4519] |
| channel | Multichannel | 100.0% | 2006 | $1.8010 | $0.0000 [$0.0000, $0.0000] |
| channel | Phone | 25.0% | 7007 | $1.0012 | $-0.0805 [$-0.6420, $0.4937] |
| channel | Phone | 50.0% | 7007 | $1.1539 | $0.0721 [$-0.4611, $0.7062] |
| channel | Phone | 66.7% | 7007 | $1.3702 | $0.2884 [$-0.2336, $0.7913] |
| channel | Phone | 100.0% | 7007 | $1.0818 | $0.0000 [$0.0000, $0.0000] |
| channel | Web | 25.0% | 6987 | $0.7353 | $-0.4037 [$-0.8941, $0.1032] |
| channel | Web | 50.0% | 6987 | $0.7917 | $-0.3473 [$-0.7607, $0.0683] |
| channel | Web | 66.7% | 6987 | $0.8850 | $-0.2540 [$-0.5762, $0.1489] |
| channel | Web | 100.0% | 6987 | $1.1389 | $0.0000 [$0.0000, $0.0000] |
| newbie | 0 | 25.0% | 7981 | $0.9752 | $-0.3053 [$-0.8741, $0.2083] |
| newbie | 0 | 50.0% | 7981 | $1.0677 | $-0.2128 [$-0.6450, $0.2186] |
| newbie | 0 | 66.7% | 7981 | $1.1075 | $-0.1730 [$-0.6038, $0.1982] |
| newbie | 0 | 100.0% | 7981 | $1.2805 | $0.0000 [$0.0000, $0.0000] |
| newbie | 1 | 25.0% | 8019 | $0.8604 | $-0.2533 [$-0.7928, $0.1985] |
| newbie | 1 | 50.0% | 8019 | $1.0108 | $-0.1029 [$-0.5236, $0.3532] |
| newbie | 1 | 66.7% | 8019 | $1.1049 | $-0.0088 [$-0.4364, $0.4702] |
| newbie | 1 | 100.0% | 8019 | $1.1137 | $0.0000 [$0.0000, $0.0000] |

## Creative-specific policy diagnostics

Each creative is compared with no-email control using only the corresponding randomized two-arm subset (conditional propensity 0.5).

| Creative comparison | Contact budget within pair | DR policy value | DR difference vs creative email-everyone (95% CI) |
|---|---:|---:|---:|
| Mens E-Mail vs No E-Mail | 25.0% | $1.0525 | $-0.1411 [$-0.5357, $0.2747] |
| Mens E-Mail vs No E-Mail | 50.0% | $1.0977 | $-0.0959 [$-0.4635, $0.2678] |
| Mens E-Mail vs No E-Mail | 75.0% | $1.1898 | $-0.0038 [$-0.3163, $0.3137] |
| Mens E-Mail vs No E-Mail | 100.0% | $1.1936 | $0.0000 [$0.0000, $0.0000] |
| Womens E-Mail vs No E-Mail | 25.0% | $0.8305 | $-0.3662 [$-0.8571, $0.0231] |
| Womens E-Mail vs No E-Mail | 50.0% | $1.1028 | $-0.0939 [$-0.3970, $0.1940] |
| Womens E-Mail vs No E-Mail | 75.0% | $1.1127 | $-0.0839 [$-0.3287, $0.1313] |
| Womens E-Mail vs No E-Mail | 100.0% | $1.1967 | $0.0000 [$0.0000, $0.0000] |

## Ranking stability across repeated fits

Ranking agreement is measured on source-row positions common to two holdouts. The dataset has no persistent customer identifier; row positions are dataset-internal keys only. Top-quartile Jaccard is the overlap of the top-ranked quarter among common rows.

| Learner | Mean Spearman rank correlation | Mean top-25% Jaccard | Seed-pair comparisons |
|---|---:|---:|---:|
| T-learner | 0.608 | 0.519 | 10 |
| S-learner | 0.608 | 0.521 | 10 |
| X-learner | 0.639 | 0.525 | 10 |
| R-learner | 0.513 | 0.477 | 10 |
| Consensus rank ensemble | 0.635 | 0.522 | 10 |

These measures assess split sensitivity, not the truth of individual treatment effects. Bootstrap intervals condition on fitted models and do not include all training or model-selection uncertainty.

## Global-ranking T-learner policy reliability checkpoint

This is a separate, pre-specified policy reliability analysis. It ranks the holdout once using a T-learner and changes only the top-k contact cutoff across budgets. Subgroup values below evaluate this same global ranking; they are not subgroup-specific re-ranking. All values are historical spend per eligible customer, not contribution margin.

- Candidate decision at the reference 66.7% budget: **underperforms**.
- Global policy value: $0.9418 per eligible customer.
- Email-everyone value: $1.1883 per eligible customer.
- Difference: $-0.2465 [$-0.4788, $-0.0244].
- Interpretation: The candidate policy underperforms emailing everyone on this holdout; do not select it.

| Contact budget | Policy IPW value | Email-everyone IPW value | Difference (95% paired bootstrap CI) | Top-budget Jaccard |
|---:|---:|---:|---:|---:|
| 10.0% | $0.9163 | $1.1883 | $-0.2719 [$-0.6261, $0.1711] | 0.425 |
| 25.0% | $0.8605 | $1.1883 | $-0.3278 [$-0.6464, $0.0172] | 0.482 |
| 50.0% | $0.9434 | $1.1883 | $-0.2449 [$-0.5473, $0.0622] | 0.541 |
| 66.7% | $0.9418 | $1.1883 | $-0.2465 [$-0.4860, $-0.0317] | 0.637 |
| 75.0% | $0.9663 | $1.1883 | $-0.2220 [$-0.4208, $-0.0335] | 0.743 |

### Bootstrap ranking stability

- Mean Spearman correlation with point ranking: 0.587 (10th–90th percentile: 0.550–0.622).
- Mean top-66.7% Jaccard overlap: 0.637.
- 99.2% of customer score bootstrap bands cross zero. These are training-resample score-stability bands, **not calibrated individual CATE confidence intervals**.

### Subgroup breakdown of the global ranking

These are exploratory subgroup contrasts without multiplicity correction. Do not treat them as established heterogeneous effects or customer eligibility rules.

| Subgroup dimension | Level | Holdout n | Global policy minus email-everyone (95% paired bootstrap CI) |
|---|---|---:|---:|
| recency_band | 1-4 months | 6,903 | $-0.3962 [$-0.8762, $0.1137] |
| recency_band | 5-8 months | 4,134 | $-0.0860 [$-0.4787, $0.2225] |
| recency_band | 9-12 months | 4,963 | $-0.1720 [$-0.3324, $-0.0392] |
| history_segment | 1) $0 - $100 | 5,726 | $-0.0803 [$-0.3963, $0.2030] |
| history_segment | 2) $100 - $200 | 3,606 | $-0.1749 [$-0.6500, $0.2248] |
| history_segment | 3) $200 - $350 | 3,044 | $-0.0233 [$-0.8229, $0.6788] |
| history_segment | 4) $350 - $500 | 1,600 | $-0.8560 [$-2.2645, $0.0288] |
| history_segment | 5) $500 - $750 | 1,246 | $-0.3580 [$-0.9447, $0.0000] |
| history_segment | 6) $750 - $1,000 | 468 | $-1.0817 [$-2.7020, $0.0000] |
| history_segment | 7) $1,000 + | 310 | $-1.4851 [$-4.9246, $0.0000] |
| channel | Multichannel | 2,006 | $-0.6430 [$-1.4549, $-0.0897] |
| channel | Phone | 7,007 | $-0.1471 [$-0.4941, $0.2106] |
| channel | Web | 6,987 | $-0.2323 [$-0.5289, $0.0142] |
| newbie | New | 8,019 | $-0.2459 [$-0.4830, $0.0122] |
| newbie | Returning | 7,981 | $-0.2471 [$-0.5886, $0.1673] |
| prior_mens_purchase | No | 7,145 | $-0.0831 [$-0.3900, $0.2658] |
| prior_mens_purchase | Yes | 8,855 | $-0.3783 [$-0.7646, $-0.0271] |
| prior_womens_purchase | No | 7,205 | $-0.3306 [$-0.7665, $0.0963] |
| prior_womens_purchase | Yes | 8,795 | $-0.1775 [$-0.4398, $0.0947] |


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
