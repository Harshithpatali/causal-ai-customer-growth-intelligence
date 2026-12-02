# Known-ground-truth uplift validation

## Purpose

The simulation suite tests whether the implemented T/S/X/R learners can recover heterogeneous treatment effects when the data-generating process is known. It is an implementation and estimator-behaviour check, not evidence about customer-level effects in Hillstrom or a live campaign.

## Data-generating process

Each replication creates a fresh randomized three-arm experiment with:
- Bernoulli purchase occurrence and a mass of exact zero spend;
- log-normal positive spend with a heavy right tail;
- known treatment-effect heterogeneity driven by pre-treatment historical spend, recency and new-customer status;
- known pooled email assignment propensity of 2/3.

The true conditional effect is known by construction as the difference in purchase probabilities times the conditional positive-spend mean.

## Evaluation protocol

Each fresh experiment is split 60/20/20 into training, validation and test. T/S/X/R learners are fit on training rows. The learner is chosen using validation policy net contribution under declared contribution-margin/contact-cost assumptions. Only the chosen learner is evaluated on that replication's independent test partition.

Metrics include CATE RMSE, rank correlation, decile calibration, policy regret relative to a ground-truth oracle, selected-vs-oracle targeting overlap, IPW net-contribution bias, validation-selection optimism and coverage of a randomized ATE interval.

Use:

~~~bash
python scripts/run_synthetic_uplift_validation.py --n 4000 --replications 5 --estimators 60
~~~

The generated JSON is a separate synthetic evidence stream. It must not be merged into the canonical Hillstrom results registry. Per-replication confidence intervals condition on the fitted and validation-selected policy; variation across independent Monte Carlo replications additionally reflects sampling, fitting and selection variability. Increase replications and sample size for research-grade Monte Carlo precision.
