"""Aggregate postfit contract, warnings, uncertainty, and preservation checks."""
from common import BRANCH,ROOT,load,save_json,sha,guard
from continuous_predictions import locked_models
import numpy as np
import pandas as pd
import json,joblib,warnings,inspect

def main():
    models=locked_models();binary=load(102);checks=[]
    # A synthetic probe establishes warnings emitted by this installed API,
    # not the unrecorded warning categories of historical candidate fits.
    rng=np.random.default_rng(2026101206);m=load(79)
    x=pd.DataFrame(rng.normal(size=(100,len(m.M1_P))),columns=m.M1_P)
    for name in m.BINARY:x[name]=rng.integers(0,2,len(x))
    x['harmonized_education']=rng.integers(1,4,len(x));y=rng.integers(0,2,len(x))
    probes=[]
    for alpha in binary.EN_ALPHA_GRID:
        pipe=binary.make_en_pipeline('M0-P',alpha,1.0,binary.CV_SEED)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');pipe.fit(x[m.M0_P],y)
        probes.append({'alpha':alpha,'warnings':[{'category':w.category.__name__,'message':str(w.message)} for w in caught]})
    final=[]
    manifest=json.loads((BRANCH/'models/BINARY_MODEL_LOCK.json').read_text(encoding='utf-8'))
    for row in manifest:
        p=BRANCH/'models'/row['artifact']
        if sha(p)!=row['sha256']:raise RuntimeError('BINARY_MODEL_HASH_DRIFT')
        fitted=joblib.load(p)
        if fitted['family']=='ElasticNetLogistic':
            estimator=fitted['model'].named_steps['model']
            n=int(np.max(estimator.n_iter_));limit=int(estimator.max_iter)
            if n>=limit:raise RuntimeError('FINAL_BINARY_ITERATION_LIMIT_REACHED')
            final.append({'role':row['role'],'iterations':n,'max_iter':limit,'iteration_limit_reached':False})
    nested=json.loads((BRANCH/'results/BINARY_NESTED_SELECTIONS.json').read_text(encoding='utf-8'))
    warning_count=sum(r.get('inner_warning_count',0) for r in nested)
    save_json('qa/BINARY_WARNING_DIAGNOSTIC.json',{'nested_recorded_warning_count':warning_count,'synthetic_API_warning_probes':probes,'final_model_iteration_checks':final,'interpretation':'Synthetic API warnings explain a plausible repeated warning baseline. Historical candidate warning categories were not persisted, so this is not a retrospective certificate that every candidate was free of convergence warnings. No tuning or fitted binary models were changed.','sklearn_source_sha256':sha(inspect.getsourcefile(type(pipe.named_steps['model'])))})
    for name in ('CONTINUOUS_ELSA_EXTERNAL.csv','CONTINUOUS_ELSA_INCREMENT.csv','CONTINUOUS_MISSINGNESS_SENSITIVITY.csv','CONTINUOUS_MISSINGNESS_INCREMENT.csv'):
        f=pd.read_csv(BRANCH/'results'/name)
        if not np.isfinite(f[['point_estimate','ci_lower','ci_upper']].to_numpy(float)).all():raise RuntimeError('NONFINITE_EXTERNAL_INTERVAL')
        if not f.failure_replicate_N.eq(0).all():raise RuntimeError('FAILED_EXTERNAL_REPLICATES')
        checks.append({'file':name,'rows':len(f),'finite_intervals':True,'failed_replicates':0})
    weights=pd.read_csv(BRANCH/'results/ATTRITION_WEIGHT_DIAGNOSTICS.csv')
    weighted=pd.read_csv(BRANCH/'results/ATTRITION_WEIGHTED_SENSITIVITY.csv')
    # Only metric columns relevant to each row type are required finite.
    for comparison,columns in [('weighted_performance',['weighted_estimate','unweighted_estimate']),('M1_minus_M0',['weighted_delta_M1_minus_M0','unweighted_delta_M1_minus_M0'])]:
        if not np.isfinite(weighted.loc[weighted.comparison.eq(comparison),columns].to_numpy(float)).all():raise RuntimeError('NONFINITE_WEIGHTED_METRIC')
    # Historical V3 package is deliberately not distributed.
    # Its original preservation checks remain an author-side audit.
    v3rows=[]
    guard()
    save_json('qa/POSTFIT_CHECKS.json',{'model_metadata_and_cross_model_imputation':'PASS','external_interval_checks':checks,'weighted_metrics_finite':True,'V3_files_unchanged':'NOT_APPLICABLE_NOT_DISTRIBUTED','original_files_unchanged':guard(),'binary_candidate_warning_categories':'NOT_RECORDED_REPORTED_AS_LIMITATION','selection_convergence':'SEPARATE_CHECK_REQUIRED','submission_ready':False})
    print('POSTFIT_CHECKS_COMPLETE',flush=True)

if __name__=='__main__':main()
