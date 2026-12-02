import numpy as np
import pandas as pd
from scipy import stats


def _finite_vector(values, name):
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if arr.ndim != 1 or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite one-dimensional array")
    return arr


def _binary_vector(values, name):
    arr = _finite_vector(values, name)
    if not np.isin(arr, [0.0, 1.0]).all():
        raise ValueError(f"{name} must contain only binary values (0/1)")
    return arr.astype(int)


def _validate_confidence(confidence):
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one")


def two_proportion_test(y, treatment, confidence=0.95):
    """Pooled two-proportion z test and unpooled Wald confidence interval."""
    _validate_confidence(confidence)
    y, t = _binary_vector(y, "Outcome"), _binary_vector(treatment, "Treatment")
    if len(y) != len(t) or not len(y):
        raise ValueError("Outcome and treatment must have equal non-zero lengths")
    a, b = y[t == 1], y[t == 0]
    if not len(a) or not len(b):
        raise ValueError("Both treatment and control groups must be non-empty")
    p1, p0 = float(a.mean()), float(b.mean())
    diff = p1-p0
    pooled = float((a.sum()+b.sum())/(len(a)+len(b)))
    se_test = float(np.sqrt(pooled*(1-pooled)*(1/len(a)+1/len(b))))
    z = diff/se_test if se_test>0 else 0.0
    pvalue = float(2*stats.norm.sf(abs(z))) if se_test>0 else 1.0
    se_ci = float(np.sqrt(p1*(1-p1)/len(a)+p0*(1-p0)/len(b)))
    critical = float(stats.norm.ppf(0.5+confidence/2))
    return {"treated_rate":p1,"control_rate":p0,"ate":diff,"standard_error":se_ci,
            "test_standard_error":se_test,"z_statistic":float(z),"p_value":pvalue,
            "ci_lower":float(diff-critical*se_ci),"ci_upper":float(diff+critical*se_ci),
            "n_treated":int(len(a)),"n_control":int(len(b))}


def mean_difference(y, treatment, confidence=0.95):
    """Welch two-sample difference in means with Satterthwaite CI."""
    _validate_confidence(confidence)
    y,t = _finite_vector(y,"Outcome"),_binary_vector(treatment,"Treatment")
    if len(y)!=len(t) or not len(y):
        raise ValueError("Outcome and treatment must have equal non-zero lengths")
    a,b=y[t==1],y[t==0]
    if len(a)<2 or len(b)<2:
        raise ValueError("Each group must have at least two observations")
    diff=float(a.mean()-b.mean())
    va,vb=float(a.var(ddof=1)),float(b.var(ddof=1))
    ta,tb=va/len(a),vb/len(b)
    se=float(np.sqrt(ta+tb))
    num=(ta+tb)**2
    den=ta**2/(len(a)-1)+tb**2/(len(b)-1)
    dof=num/den if den>0 else float(len(a)+len(b)-2)
    critical=float(stats.t.ppf(0.5+confidence/2,dof))
    pvalue=float(stats.ttest_ind(a,b,equal_var=False).pvalue) if se>0 else (1.0 if diff==0 else 0.0)
    return {"treated_mean":float(a.mean()),"control_mean":float(b.mean()),"ate":diff,
            "standard_error":se,"degrees_of_freedom":float(dof),"p_value":pvalue,
            "ci_lower":float(diff-critical*se),"ci_upper":float(diff+critical*se),
            "n_treated":int(len(a)),"n_control":int(len(b))}


def standardized_mean_difference(x1,x0):
    """Pooled-SD SMD; reject undefined zero-variance/different-mean cases."""
    x1,x0=_finite_vector(x1,"Treated covariate"),_finite_vector(x0,"Control covariate")
    if len(x1)<2 or len(x0)<2:
        raise ValueError("Each group needs at least two observations for an SMD")
    sd=float(np.sqrt((x1.var(ddof=1)+x0.var(ddof=1))/2))
    delta=float(x1.mean()-x0.mean())
    if sd==0:
        if delta==0: return 0.0
        raise ValueError("SMD is undefined: both groups have zero variance but different means")
    return float(delta/sd)


def randomized_assignment_diagnostics(df,treatment_col="treatment",features=None):
    """Summarize pre-treatment balance; balance does not prove randomization."""
    if treatment_col not in df: raise ValueError(f"Missing treatment column: {treatment_col}")
    if features is None: features=[c for c in df.columns if c!=treatment_col]
    t=_binary_vector(df[treatment_col],"Treatment column")
    if len(t)!=len(df) or len(np.unique(t))!=2:
        raise ValueError("Both treatment and control observations are required")
    treated,control,rows=df.loc[t==1],df.loc[t==0],[]
    for feature in features:
        if feature not in df: raise ValueError(f"Missing covariate: {feature}")
        series=df[feature]
        if series.isna().any(): raise ValueError(f"Covariate {feature} contains missing values")
        if pd.api.types.is_numeric_dtype(series) and series.nunique()>2:
            smd=standardized_mean_difference(treated[feature].astype(float),control[feature].astype(float))
            rows.append({"feature":feature,"level":None,"smd":smd,"abs_smd":abs(smd),"kind":"numeric"})
        else:
            for level in sorted(series.astype(str).unique().tolist()):
                x1=(treated[feature].astype(str)==level).astype(float)
                x0=(control[feature].astype(str)==level).astype(float)
                smd=standardized_mean_difference(x1,x0)
                rows.append({"feature":feature,"level":level,"smd":smd,"abs_smd":abs(smd),"kind":"indicator"})
    return {"n_treated":int((t==1).sum()),"n_control":int((t==0).sum()),"rows":rows,
            "max_abs_smd":max((r["abs_smd"] for r in rows),default=0.0),
            "share_abs_smd_below_0_1":float(np.mean([r["abs_smd"]<0.1 for r in rows])) if rows else 1.0}


def naive_observed_difference(y,treatment,confidence=0.95):
    result=mean_difference(y,treatment,confidence=confidence)
    result["interpretation"]="unadjusted observed difference; causal interpretation depends on design assumptions"
    return result


def placebo_permutation_test(y,treatment,n_permutations=2000,seed=42):
    """Permutation diagnostic under the sharp null; not proof of randomization."""
    y,t=_finite_vector(y,"Outcome"),_binary_vector(treatment,"Treatment")
    if len(y)!=len(t) or len(y)<2 or len(np.unique(t))!=2:
        raise ValueError("Equal-length outcomes and both binary treatment arms are required")
    if not isinstance(n_permutations,(int,np.integer)) or n_permutations<100:
        raise ValueError("Use at least 100 integer permutations")
    observed=float(y[t==1].mean()-y[t==0].mean())
    rng=np.random.default_rng(seed); permuted=np.empty(n_permutations)
    for i in range(n_permutations):
        tp=rng.permutation(t); permuted[i]=y[tp==1].mean()-y[tp==0].mean()
    p=float((1+np.sum(np.abs(permuted)>=abs(observed)))/(n_permutations+1))
    return {"observed_difference":observed,"p_value_two_sided":p,"n_permutations":int(n_permutations),
            "seed":int(seed),"null_quantiles":np.quantile(permuted,[.025,.5,.975]).tolist()}


def aipw_average_treatment_effect(y,treatment,propensity,mu1,mu0,confidence=0.95):
    """AIPW ATE from external or cross-fitted nuisance predictions."""
    _validate_confidence(confidence)
    y,t=_finite_vector(y,"Outcome"),_binary_vector(treatment,"Treatment")
    m1,m0=_finite_vector(mu1,"mu1 predictions"),_finite_vector(mu0,"mu0 predictions")
    try: e=np.broadcast_to(np.asarray(propensity,dtype=float),y.shape)
    except (TypeError,ValueError) as exc: raise ValueError("Propensity must be scalar or match outcome length") from exc
    if not (len(y)==len(t)==len(e)==len(m1)==len(m0)) or len(y)<2:
        raise ValueError("All inputs must have equal length of at least two")
    if not np.isfinite(e).all() or not np.all((e>0)&(e<1)):
        raise ValueError("Propensity must be finite and strictly between zero and one")
    score=m1-m0+t*(y-m1)/e-(1-t)*(y-m0)/(1-e)
    estimate=float(score.mean()); se=float(score.std(ddof=1)/np.sqrt(len(score)))
    critical=float(stats.norm.ppf(.5+confidence/2))
    pvalue=float(2*stats.norm.sf(abs(estimate/se))) if se>0 else (1.0 if estimate==0 else 0.0)
    return {"ate":estimate,"standard_error":se,"ci_lower":float(estimate-critical*se),
            "ci_upper":float(estimate+critical*se),"p_value":pvalue,"n":int(len(y)),
            "estimator":"augmented inverse-probability weighting",
            "note":"Valid under consistency, positivity, and either correct propensity or both outcome regressions; nuisance predictions must be cross-fitted or external."}


def cuped_adjusted_ate(y,treatment,baseline_covariate,confidence=0.95):
    """CUPED-style adjustment; baseline covariate must precede assignment."""
    _validate_confidence(confidence)
    y,t=_finite_vector(y,"Outcome"),_binary_vector(treatment,"Treatment")
    x=_finite_vector(baseline_covariate,"Baseline covariate")
    if not (len(y)==len(t)==len(x)) or len(y)<4: raise ValueError("Inputs must have equal length with at least four observations")
    if len(np.unique(t))!=2: raise ValueError("Both binary treatment groups are required")
    variance=float(np.var(x,ddof=1)); theta=float(np.cov(y,x,ddof=1)[0,1]/variance) if variance>0 else 0.0
    adjusted=y-theta*(x-x.mean()); raw=mean_difference(y,t,confidence); result=mean_difference(adjusted,t,confidence)
    rv,av=raw["standard_error"]**2,result["standard_error"]**2
    return {**result,"theta":theta,"raw_ate":raw["ate"],"raw_standard_error":raw["standard_error"],
            "variance_reduction_fraction":float(1-av/rv) if rv>0 else 0.0,
            "covariate":"baseline_covariate",
            "note":"Use only a pre-treatment covariate. CUPED improves precision; it does not repair a flawed assignment or measurement process."}


def holm_adjust(p_values):
    values=np.asarray(p_values,dtype=float)
    if values.ndim!=1 or not np.isfinite(values).all() or np.any((values<0)|(values>1)):
        raise ValueError("p_values must be a finite one-dimensional array in [0, 1]")
    m=len(values); order=np.argsort(values); adjusted=np.empty(m); running=0.0
    for rank,index in enumerate(order):
        running=max(running,(m-rank)*values[index]); adjusted[index]=min(1.0,running)
    return adjusted.tolist()


def two_proportion_sample_size(control_rate,treatment_rate,alpha=.05,power=.8,treatment_to_control_ratio=1.0):
    p0,p1=float(control_rate),float(treatment_rate)
    alpha,power,ratio=float(alpha),float(power),float(treatment_to_control_ratio)
    if not (np.isfinite([p0,p1,alpha,power,ratio]).all() and 0<p0<1 and 0<p1<1 and p0!=p1):
        raise ValueError("Rates must be finite, distinct values strictly between zero and one")
    if not (0<alpha<1 and 0<power<1 and ratio>0):
        raise ValueError("alpha and power must be in (0,1), and allocation ratio positive")
    pbar=(p0+ratio*p1)/(1+ratio); za=stats.norm.ppf(1-alpha/2); zp=stats.norm.ppf(power)
    numerator=(za*np.sqrt(pbar*(1-pbar)*(1+1/ratio))+zp*np.sqrt(p0*(1-p0)+p1*(1-p1)/ratio))**2
    nc=int(np.ceil(numerator/(p1-p0)**2)); nt=int(np.ceil(ratio*nc))
    return {"n_control":nc,"n_treatment":nt,"total_n":nc+nt,"control_rate":p0,"treatment_rate":p1,
            "absolute_effect":abs(p1-p0),"alpha":alpha,"target_power":power,
            "treatment_to_control_ratio":ratio,"method":"two-sided normal approximation for independent proportions"}
