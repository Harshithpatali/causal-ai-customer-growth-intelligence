"""Two-part hurdle spend prediction with arm-stratified split-conformal intervals."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from .data import FEATURES


def _preprocessor():
    numeric = ["recency", "history", "mens", "womens", "newbie"]
    categorical = ["history_segment", "zip_code", "channel"]
    return ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
    ], remainder="drop")


class TwoPartSpendModel(RegressorMixin, BaseEstimator):
    """Estimate P(spend>0|X) and E(spend|spend>0,X) separately."""
    def __init__(self, seed=42):
        self.seed = int(seed)
        self.purchase_model = Pipeline([
            ("preprocess", _preprocessor()),
            ("model", HistGradientBoostingClassifier(loss="log_loss", learning_rate=.05,
                max_iter=180, max_leaf_nodes=12, min_samples_leaf=40,
                l2_regularization=3.0, random_state=self.seed)),
        ])
        self.positive_spend_model = Pipeline([
            ("preprocess", _preprocessor()),
            ("model", HistGradientBoostingRegressor(loss="squared_error", learning_rate=.04,
                max_iter=220, max_leaf_nodes=12, min_samples_leaf=25,
                l2_regularization=3.0, random_state=self.seed+1)),
        ])
        self.smearing_factor_ = 1.0

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        purchase = (y > 0).astype(int)
        if len(np.unique(purchase)) != 2:
            raise ValueError("Training data must contain both zero and positive spend")
        self.purchase_model.fit(X, purchase)
        positive = y > 0
        if positive.sum() < 5:
            raise ValueError("At least 5 positive-spend training rows are required")
        log_target = np.log1p(y[positive])
        self.positive_spend_model.fit(X.loc[positive], log_target)
        fitted = self.positive_spend_model.predict(X.loc[positive])
        self.smearing_factor_ = float(np.mean(np.exp(log_target - fitted)))
        return self

    def predict_components(self, X):
        probability = self.purchase_model.predict_proba(X)[:, 1]
        log_mean = self.positive_spend_model.predict(X)
        positive_mean = np.maximum(0.0, np.expm1(log_mean) * self.smearing_factor_)
        return probability, positive_mean, probability * positive_mean

    def predict(self, X):
        return self.predict_components(X)[2]

    def score(self, X, y):
        return r2_score(np.asarray(y, dtype=float), self.predict(X))


def _metrics(y, pred):
    return {"n": int(len(y)), "mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred)) if len(y)>1 else None,
            "mean_actual": float(np.mean(y)), "mean_predicted": float(np.mean(pred))}


def _classification_metrics(y, probability):
    return {"n": int(len(y)), "prevalence": float(np.mean(y)),
            "brier_score": float(brier_score_loss(y, probability)),
            "roc_auc": float(roc_auc_score(y, probability)) if len(np.unique(y))==2 else None,
            "average_precision": float(average_precision_score(y, probability)),
            "mean_predicted_probability": float(np.mean(probability))}


def _radius(residuals, alpha):
    if not len(residuals):
        return None
    rank = min(len(residuals), int(np.ceil((len(residuals)+1)*(1-alpha))))
    return float(np.sort(residuals)[rank-1])


def run_spend_prediction(df: pd.DataFrame, seed=42, alpha=.10, permutation_repeats=5):
    """Fit, calibrate and test a hurdle model on disjoint 60/20/20 splits."""
    required = set(FEATURES) | {"spend", "treatment"}
    missing = sorted(required-set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if not 0 < alpha < 1 or permutation_repeats < 1:
        raise ValueError("alpha must be in (0,1) and permutation_repeats positive")
    frame = df.copy()
    y = frame.spend.astype(float).to_numpy()
    treatment = frame.treatment.astype(int).to_numpy()
    if not np.isfinite(y).all() or np.any(y<0):
        raise ValueError("Spend must contain finite, non-negative values")
    if not set(np.unique(treatment)).issubset({0,1}) or len(np.unique(treatment))!=2:
        raise ValueError("The pooled binary treatment column must contain both 0 and 1")
    X = frame[FEATURES]
    purchase = (y>0).astype(int)
    strata = pd.Series(treatment.astype(str)+"_"+purchase.astype(str))
    train_cal, test_idx = train_test_split(np.arange(len(frame)), test_size=.20,
        random_state=seed, stratify=strata)
    train_idx, cal_idx = train_test_split(train_cal, test_size=.25, random_state=seed+1,
        stratify=strata.iloc[train_cal])
    X_train, X_cal, X_test = X.iloc[train_idx], X.iloc[cal_idx], X.iloc[test_idx]
    y_train, y_cal, y_test = y[train_idx], y[cal_idx], y[test_idx]
    t_cal, t_test = treatment[cal_idx], treatment[test_idx]
    model = TwoPartSpendModel(seed).fit(X_train, y_train)
    p_cal, positive_cal, cal_pred = model.predict_components(X_cal)
    p_test, positive_test, pred = model.predict_components(X_test)
    residuals = np.abs(y_cal-cal_pred)
    pooled_radius = _radius(residuals, alpha)
    arm_info, arm_radii = {}, {}
    for arm, label in ((0,"control"),(1,"email")):
        arm_residuals = residuals[t_cal==arm]
        fallback = len(arm_residuals)<100
        radius = pooled_radius if fallback else _radius(arm_residuals, alpha)
        arm_radii[arm] = radius
        arm_info[label] = {"calibration_n": int(len(arm_residuals)),
            "calibration_radius": float(radius), "used_pooled_fallback": bool(fallback)}
    radii = np.where(t_test==1, arm_radii[1], arm_radii[0]).astype(float)
    lower, upper = np.maximum(0,pred-radii), pred+radii
    baseline = np.repeat(float(y_train.mean()), len(test_idx))
    model_metrics = _metrics(y_test, pred)
    model_metrics["conformal_interval"] = {
        "nominal_coverage": float(1-alpha),
        "empirical_coverage": float(np.mean((y_test>=lower)&(y_test<=upper))),
        "mean_width": float(np.mean(upper-lower)), "calibration_radius": float(pooled_radius),
        "calibration_n": int(len(cal_idx)), "test_n": int(len(test_idx)),
        "calibration_by_randomized_arm": arm_info,
        "method": "split conformal on unconditional hurdle-model residuals, calibrated by randomized arm"}
    positive_mask = y_test>0
    positive_metrics = _metrics(y_test[positive_mask], positive_test[positive_mask])
    positive_metrics["target"] = "spend conditional on observed positive spend"
    purchase_metrics = _classification_metrics(purchase[test_idx], p_test)
    by_arm = {}
    for arm,label in ((0,"control"),(1,"email")):
        mask = t_test==arm
        by_arm[label] = {**_metrics(y_test[mask],pred[mask]),
            "purchase_rate": float(np.mean(purchase[test_idx][mask])),
            "conformal_coverage": float(np.mean((y_test[mask]>=lower[mask])&(y_test[mask]<=upper[mask]))),
            "conformal_mean_width": float(np.mean((upper-lower)[mask])),
            "conformal_calibration_radius": float(arm_radii[arm]),
            "calibration_n": int((t_cal==arm).sum()), "n": int(mask.sum())}
    importance = permutation_importance(model, X_test, y_test, scoring="neg_mean_absolute_error",
        n_repeats=permutation_repeats, random_state=seed, n_jobs=-1)
    feature_importance = [{"feature": f, "mae_increase": float(v), "standard_deviation": float(s)}
        for f,v,s in sorted(zip(FEATURES,importance.importances_mean,importance.importances_std),
                            key=lambda z:z[1],reverse=True)]
    report = {
        "study":"Hillstrom cross-sectional two-part spend prediction",
        "task_type":"one-period outcome prediction; not time-series forecasting",
        "dataset_rows":int(len(frame)), "features":list(FEATURES),
        "split":{"train":int(len(train_idx)),"calibration":int(len(cal_idx)),
                 "test":int(len(test_idx)),"seed":int(seed)},
        "model":"Hurdle model: HistGradientBoosting purchase classifier × log-positive-spend regressor with Duan smearing",
        "purchase_occurrence_metrics":purchase_metrics, "positive_spend_metrics":positive_metrics,
        "baseline":{"model":"training-mean DummyRegressor",**_metrics(y_test,baseline)},
        "model_metrics":model_metrics, "by_randomized_arm":by_arm,
        "feature_permutation_importance":feature_importance,
        "smearing_factor":float(model.smearing_factor_),
        "interpretation":[
            "The purchase classifier estimates P(spend > 0 | X); the severity model estimates E(spend | spend > 0, X).",
            "Expected spend is the product of purchase probability and positive-spend conditional mean.",
            "This hurdle predictor is not a treatment-effect estimator; uplift requires separate randomized policy validation.",
            "Conformal coverage is marginal under exchangeability, not a conditional guarantee for every subgroup.",
            "This is cross-sectional prediction because the source has no repeated time index."]}
    return report, model
