"""Build and validate the single portfolio-facing results snapshot."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

SOURCE_FILES={"average_treatment_effect":"reports/advanced_statistics.json",
"uplift_repeated_seed":"reports/repeated_seed_benchmark.json",
"uplift_crossfit":"reports/benchmark_reconciliation.json",
"spend_prediction":"reports/spend_prediction.json"}


def _read_json(root,relative_path):
    path=Path(root)/relative_path
    if not path.is_file(): raise FileNotFoundError(f"Required source report not found: {relative_path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _finite(value,label):
    try: number=float(value)
    except (TypeError,ValueError) as exc: raise ValueError(f"{label} must be numeric") from exc
    if not np.isfinite(number): raise ValueError(f"{label} must be finite")
    return number


def _validate_ate(name,item,rate=False):
    tk,ck=("treated_rate","control_rate") if rate else ("treated_mean","control_mean")
    required={tk,ck,"ate","ci_lower","ci_upper","p_value"}
    if not required.issubset(item): raise ValueError(f"{name} report missing fields: {sorted(required-set(item))}")
    treated,control=_finite(item[tk],f"{name} treated"),_finite(item[ck],f"{name} control")
    estimate,lo,hi,p=(_finite(item[k],f"{name} {k}") for k in ("ate","ci_lower","ci_upper","p_value"))
    if rate and not (0<=treated<=1 and 0<=control<=1): raise ValueError(f"{name} rates must be in [0, 1]")
    if not np.isclose(estimate,treated-control,rtol=0,atol=1e-10): raise ValueError(f"{name} ATE does not equal treated minus control")
    if lo>estimate or hi<estimate or lo>hi: raise ValueError(f"{name} confidence interval does not contain its ATE")
    if not 0<=p<=1: raise ValueError(f"{name} p-value must be in [0, 1]")


def build_authoritative_results(root=".",output_path="reports/authoritative_results.json",write=True):
    """Consolidate results and fail on missing, non-finite, or contradictory evidence."""
    root=Path(root)
    ate=_read_json(root,SOURCE_FILES["average_treatment_effect"])
    repeated=_read_json(root,SOURCE_FILES["uplift_repeated_seed"])
    reconciliation=_read_json(root,SOURCE_FILES["uplift_crossfit"])
    spend=_read_json(root,SOURCE_FILES["spend_prediction"])
    required={"visit","conversion","spend","spend_aipw","randomization_balance","design"}
    if not required.issubset(ate): raise ValueError(f"Advanced-statistics report missing: {sorted(required-set(ate))}")
    if not {"summary","per_seed_results"}.issubset(repeated): raise ValueError("Repeated-seed report has an unexpected schema")
    if not {"decision","cross_fitted","repeated_seed"}.issubset(reconciliation): raise ValueError("Benchmark reconciliation has an unexpected schema")
    if not {"baseline","model_metrics","split","model"}.issubset(spend): raise ValueError("Spend-prediction report has an unexpected schema")
    _validate_ate("visit",ate["visit"],True); _validate_ate("conversion",ate["conversion"],True); _validate_ate("spend",ate["spend"])
    spend_ate=_finite(ate["spend"]["ate"],"Difference-in-means spend ATE")
    aipw_ate=_finite(ate["spend_aipw"]["ate"],"AIPW spend ATE")
    if abs(spend_ate-aipw_ate)>.05: raise ValueError("Difference-in-means and AIPW spend estimates diverge beyond tolerance")
    n=int(ate["design"]["n"]); propensity=_finite(ate["design"]["pooled_email_propensity"],"Pooled treatment propensity")
    if n<2 or not 0<propensity<1: raise ValueError("Design sample size and pooled treatment propensity are invalid")
    max_smd=_finite(ate["randomization_balance"]["max_abs_smd"],"Maximum absolute SMD")
    if max_smd<0: raise ValueError("Maximum absolute SMD cannot be negative")
    crossfit=reconciliation["cross_fitted"]; curves=crossfit["policy_curves"]
    if not curves: raise ValueError("Cross-fitted policy report contains no learner curves")
    positive=[]
    for learner,rows in curves.items():
        if not rows: raise ValueError(f"Cross-fitted policy curve is empty for {learner}")
        for row in rows:
            for estimator in ("ipw","dr"):
                key=f"{estimator}_difference_vs_email_everyone"
                if key not in row: raise ValueError(f"Missing {key} for {learner}")
                item=row[key]; lo=_finite(item["ci_lower"],f"{learner} {estimator} CI lower")
                hi=_finite(item["ci_upper"],f"{learner} {estimator} CI upper")
                estimate=_finite(item["estimate"],f"{learner} {estimator} estimate")
                if lo>estimate or hi<estimate or lo>hi: raise ValueError(f"Invalid {estimator} interval for {learner}")
                positive.append(lo>0)
    observed=any(positive); declared=bool(reconciliation["decision"]["any_policy_with_positive_95ci_vs_email_everyone"])
    if observed!=declared: raise ValueError("Reconciliation decision flag disagrees with its underlying confidence intervals")
    baseline,model=spend["baseline"],spend["model_metrics"]
    bmae,mae,brmse,rmse,r2=(_finite(v,k) for v,k in [(baseline["mae"],"Baseline MAE"),(model["mae"],"Model MAE"),(baseline["rmse"],"Baseline RMSE"),(model["rmse"],"Model RMSE"),(model["r2"],"Model R-squared")])
    if min(bmae,mae,brmse,rmse)<0 or bmae==0: raise ValueError("Spend prediction errors must be non-negative and baseline MAE positive")
    conformal=model["conformal_interval"]; nominal=_finite(conformal["nominal_coverage"],"Conformal nominal coverage"); empirical=_finite(conformal["empirical_coverage"],"Conformal empirical coverage")
    if not (0<nominal<1 and 0<=empirical<=1): raise ValueError("Conformal coverage values are invalid")
    result={
      "schema_version":"1.0","dataset":"Hillstrom / MineThatData randomized email experiment","sample_size":n,
      "randomization":{"pooled_email_propensity":propensity,"max_abs_smd":max_smd,"balance_threshold_0_1_passed":bool(max_smd<.1)},
      "average_treatment_effect":{
        outcome:{key:ate[outcome][key] for key in keys}
        for outcome,keys in {"visit":("treated_rate","control_rate","ate","ci_lower","ci_upper","p_value"),"conversion":("treated_rate","control_rate","ate","ci_lower","ci_upper","p_value"),"spend":("treated_mean","control_mean","ate","ci_lower","ci_upper","p_value")}.items()
      }|{"aipw_spend_ate":aipw_ate,"interpretation":"Pooled email assignment increased average spend in this historical randomized experiment; this is not profit."},
      "uplift_policy_evaluation":{"repeated_seed_count":len(repeated["summary"]["seeds"]),"crossfit_folds":int(crossfit["folds"]),"contact_budgets_evaluated":crossfit["budgets"],"any_policy_with_positive_95ci_vs_email_everyone":observed,"decision":"No tested targeting policy demonstrated superiority to email-everyone." if not observed else "An exploratory policy contrast has a positive lower confidence bound; confirm prospectively.","important_caveat":"Repeated splits reuse one experiment. Cross-fit intervals condition on out-of-fold predictions and omit full model-selection uncertainty. Cross-fitted policies are constructed within held-out folds."},
      "spend_prediction":{"baseline_mae":bmae,"model_mae":mae,"mae_improvement_fraction":float((bmae-mae)/bmae),"baseline_rmse":brmse,"model_rmse":rmse,"rmse_improvement_fraction":float((brmse-rmse)/brmse),"model_r2":r2,"conformal_nominal_coverage":nominal,"conformal_empirical_coverage":empirical},
      "profitability":{"observed_contact_cost_available":False,"observed_contribution_margin_available":False,"profit_claim_permitted":False,"interpretation":"Profit outputs are scenario calculations using explicit user-supplied assumptions."},
      "source_reports":SOURCE_FILES,"validation":{"ate_estimators_within_0_05":bool(abs(spend_ate-aipw_ate)<=.05),"policy_flag_matches_reported_intervals":True,"max_abs_smd_below_0_1":bool(max_smd<.1),"all_primary_metrics_finite":True,"all_ate_intervals_contain_point_estimates":True}}
    if write:
        output=Path(output_path)
        if not output.is_absolute(): output=root/output
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return result
