# Cross-fitted uplift policy evaluation

## Why this analysis was added

The existing single holdout benchmark is useful, but its policy estimates depend on one train/holdout partition. This complementary analysis uses stratified K-fold cross-fitting so every row receives predictions from models that did not train on that row.

## Procedure

1. Preserve the original three randomized arms and stratify folds by the original arm label.
2. For each fold, fit the T-, S- and X-learners on the other folds.
3. Predict each held-out observation's uplift score and potential outcomes under no email and pooled email.
4. Pool the out-of-fold predictions and rank observations separately for each learner.
5. Evaluate top-k policies at 10%, 25%, 50%, 66.7%, 75% and 100% contact budgets.
6. Estimate policy value using both the known-propensity Horvitz-Thompson estimator and a cross-fitted doubly-robust score.
7. Compare each policy with email-everyone and email-nobody using paired row-level bootstrap intervals.

## Estimators

For a deterministic policy $\pi(X_i) \in \{0,1\}$ and known pooled assignment propensity $e=2/3$, the IPW value estimator is

$$
\widehat V_{IPW}(\pi)=\frac{1}{n}\sum_{i=1}^n
\frac{\mathbb{1}(A_i=\pi(X_i))Y_i}
{e^{\pi(X_i)}(1-e)^{1-\pi(X_i)}}.
$$

The doubly-robust policy score is

$$
\widehat V_{DR}(\pi)=\frac{1}{n}\sum_{i=1}^n
\left[
\widehat\mu_{\pi(X_i)}(X_i)+
\frac{\mathbb{1}(A_i=\pi(X_i))}
{p_{\pi(X_i)}}\{Y_i-\widehat\mu_{A_i}(X_i)\}
\right],
$$

where $\widehat\mu_0$ and $\widehat\mu_1$ are generated out of fold and $p_1=e$, $p_0=1-e$.

The paired contrast is computed from row-level policy-score differences, preserving covariance between policies evaluated on the same randomized observations.

## Interpretation guardrails

- Cross-fitting reduces own-observation overfitting in nuisance and uplift predictions; it does not create a new experiment.
- The bootstrap intervals condition on the generated out-of-fold predictions. They do not capture uncertainty from re-running the entire training and model-selection procedure.
- Selecting the best model or contact budget after inspecting this report creates selection optimism. Treat the grid as exploratory.
- The historical outcome is spend, not contribution margin or profit.
- Individual uplift scores are model-implied and are not observed individual treatment effects.

## Reproduction

```bash
python scripts/run_crossfit_policy_evaluation.py --folds 5 --bootstrap 1000
pytest -q tests/test_crossfit_policy.py
```

The generated machine-readable report is `reports/crossfit_policy_evaluation.json`.
