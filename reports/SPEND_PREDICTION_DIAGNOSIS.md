# Spend-prediction diagnostic note

## Target and data limitation

Hillstrom contains one campaign-window spend outcome and pre-treatment customer covariates. It does not contain repeated customer-time observations or a later-period outcome. The current analysis is therefore cross-sectional expected-spend prediction; it cannot answer whether historical spend predicts future incremental spend. That requires a longitudinal dataset or a new campaign with pre-period history and a defined future outcome window.

## Two-part diagnostic

The hurdle decomposition estimates purchase occurrence and positive-spend severity separately, then combines them as:

~~~text
E[spend | X] = P(spend > 0 | X) × E(spend | spend > 0, X)
~~~

The committed holdout snapshot reports approximately 0.90% purchase prevalence, ROC-AUC 0.525 and average precision 0.0107 for purchase occurrence. The severity model is evaluated on 115 positive-spend customers in the holdout and has negative R-squared. Overall spend MAE is modestly lower than the training-mean baseline, while RMSE is marginally worse and R-squared is approximately zero. These values do not support a strong customer-level spend forecast.

Five split seeds are useful as split-sensitivity diagnostics, not independent experiments. Their mean overall spend MAE favours the hurdle model, but mean RMSE is effectively tied and R-squared remains approximately zero. Positive-spend severity remains difficult to estimate due to the sparse positive sample and long right tail.

## Decision

Do not select models by R-squared alone or claim future-spend prediction. Keep purchase occurrence, severity, expected spend and uplift/policy validation separate. For a genuine future outcome, collect multiple customer-period observations with a chronological split and prevent post-campaign information leakage. For treatment-effect ranking, evaluate a frozen policy on new randomized data.
