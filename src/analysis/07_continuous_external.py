"""Corrected external evaluation and original missing-predictor sensitivities."""
from common import BRANCH,load,construct,guard,save_json
from continuous_predictions import locked_models,predict
import numpy as np
import pandas as pd
import sys

def main():
    if (BRANCH/'qa/CONTINUOUS_EXTERNAL_COMPLETE.json').exists():raise RuntimeError('COMPLETED_STAGE_EXISTS')
    guard();models=locked_models();data=construct('ELSA');X,y=data['X'],data['y']
    ext=load(90);ext.EXPECTED_ELSA_N=len(y);ext.EXPECTED_HRS_N=961
    predictions=predict(models,X)
    indices=np.random.default_rng(ext.BOOTSTRAP_SEED).integers(0,len(y),size=(ext.BOOTSTRAP_B,len(y)))
    performance,summary=ext.performance_outputs(y,predictions,indices)
    increments,families,cross,evidence=ext.incremental_outputs(summary,indices)
    performance.to_csv(BRANCH/'results/CONTINUOUS_ELSA_EXTERNAL.csv',index=False)
    increments.to_csv(BRANCH/'results/CONTINUOUS_ELSA_INCREMENT.csv',index=False)
    ext.calibration_bin_outputs(y,predictions).to_csv(BRANCH/'results/CONTINUOUS_CALIBRATION_BINS.csv',index=False)
    s=load(120);local,rules=s.local_imputation_values(X)
    frozen=models['A1']['metadata']['imputation_parameters']
    s.missingness_audit(X,frozen,local,rules).to_csv(BRANCH/'results/ELSA_MISSINGNESS.csv',index=False)
    cc=X.notna().all(axis=1);rng=np.random.default_rng(s.BOOTSTRAP_SEED)
    perfs=[];incs=[];primary_match=False
    for scenario,frame,outcome in [('PRIMARY_HRS_FROZEN_IMPUTATION',X,y),('ELSA_LOCAL_PREDICTOR_IMPUTATION',s.fill_predictors(X,local),y),('ELSA_COMPLETE_PREDICTOR_CASE',X.loc[cc].reset_index(drop=True),y[cc.to_numpy()])]:
        pp=predict(models,frame);idx=rng.integers(0,len(outcome),size=(s.BOOTSTRAP_B,len(outcome)))
        aa=s.bootstrap_metric_arrays(outcome,pp,idx)
        perf,summ=s.performance_rows(scenario,frame,outcome,pp,idx,aa,False)
        if scenario=='PRIMARY_HRS_FROZEN_IMPUTATION':
            check=perf.merge(performance,on=['model_role','metric'],suffixes=('_s','_p'),validate='one_to_one')
            for col in ['point_estimate','ci_lower','ci_upper']:np.testing.assert_allclose(check[col+'_s'],check[col+'_p'],rtol=1e-10,atol=1e-10,equal_nan=True)
            primary_match=True;perf['primary_existing_result_match']=True
        perfs.append(perf);incs.append(s.increment_rows(scenario,summ))
    pd.concat(perfs,ignore_index=True).to_csv(BRANCH/'results/CONTINUOUS_MISSINGNESS_SENSITIVITY.csv',index=False)
    s.annotate_directions(pd.concat(incs,ignore_index=True)).to_csv(BRANCH/'results/CONTINUOUS_MISSINGNESS_INCREMENT.csv',index=False)
    save_json('qa/CONTINUOUS_EXTERNAL_COMPLETE.json',{'status':'COMPUTATION_COMPLETE_REVIEW_REQUIRED','ELSA_N':len(y),'complete_case_N':int(cc.sum()),'primary_recheck_match':primary_match,'family_summary':families,'original_rule_cross_family_label':cross,'original_rule_evidence_label':evidence,'original_hashes_unchanged':guard(),'model_refit':False,'participant_output':False})
    print('CONTINUOUS_EXTERNAL_COMPLETE',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save_json('qa/CONTINUOUS_EXTERNAL_FAILURE.json',{'error_type':type(exc).__name__});print('EXTERNAL_FAILED:'+type(exc).__name__,flush=True);sys.exit(1)
