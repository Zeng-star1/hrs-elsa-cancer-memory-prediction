"""Original observation-weight sensitivity on the corrected eligible cohorts."""
from common import BRANCH,RAW,construct,load,guard,save_json
from continuous_predictions import locked_models,predict
import inspect,sys,gc
import pandas as pd
import numpy as np

def main():
    if (BRANCH/'qa/ATTRITION_COMPLETE.json').exists():raise RuntimeError('COMPLETED_STAGE_EXISTS')
    guard();models=locked_models();m=load(103);binary=load(102);selection=[];weights=[];weighted=[]
    for cohort in ('HRS','ELSA'):
        data=construct(cohort)
        if cohort=='HRS':
            selected={'cohort':cohort,'frame':data['Xall'][m.SEL_VARS],'response':data['R'],'next_outcome':data['y'],'expected_eligible_N':1349,'expected_observed_N':961}
        else:
            # Change ONLY four explicit historical denominator gates/metadata.
            source=inspect.getsource(m.build_elsa_selection)
            replacements={'len(frame) != 660':'len(frame) != 643','int(response.sum()) != 454':'int(response.sum()) != 445','"expected_eligible_N": 660':'"expected_eligible_N": 643','"expected_observed_N": 454':'"expected_observed_N": 445'}
            for old,new in replacements.items():
                if source.count(old)!=1:raise RuntimeError('SELECTION_ADAPTER_TARGET_DRIFT')
                source=source.replace(old,new)
            namespace=m.__dict__.copy();exec(compile(source,'corrected_elsa_selection','exec'),namespace)
            selected=namespace['build_elsa_selection']({'phase0f':load(26),'phase1arm':load(46),'elsa':data['res'],'raw_root':RAW},load(90))
            save_json('qa/ATTRITION_ADAPTER.json',{'changes':replacements,'all_other_selection_code':'unchanged','eligibility_count':'patched_source26'})
        selected['observed_frame']=selected['frame'].loc[selected['response']==1].reset_index(drop=True)
        np.testing.assert_allclose(selected['observed_frame'][m.SEL_VARS].to_numpy(float),data['X'][m.SEL_VARS].to_numpy(float),rtol=0,atol=0,equal_nan=True)
        np.testing.assert_array_equal(selected['next_outcome'],data['y'])
        sf,fitted=m.fit_selection_model(selected,binary)
        wf,schemes=m.make_ipow(fitted['probability'],selected['response']);wf['cohort']=cohort
        predictions=predict(models,data['X'])
        result=m.weighted_sensitivity_rows(cohort,selected,schemes,predictions)
        result['evaluation']='apparent_full_HRS_fitted_model_sensitivity_not_internal_validation' if cohort=='HRS' else 'external_locked_corrected_HRS_models'
        selection.append(sf);weights.append(wf);weighted.append(result)
        del data,selected,fitted,predictions;gc.collect()
    pd.concat(selection,ignore_index=True).to_csv(BRANCH/'results/ATTRITION_SELECTION.csv',index=False)
    pd.concat(weights,ignore_index=True).to_csv(BRANCH/'results/ATTRITION_WEIGHT_DIAGNOSTICS.csv',index=False)
    pd.concat(weighted,ignore_index=True).to_csv(BRANCH/'results/ATTRITION_WEIGHTED_SENSITIVITY.csv',index=False)
    save_json('qa/ATTRITION_COMPLETE.json',{'status':'COMPUTATION_COMPLETE_REVIEW_REQUIRED','original_hashes_unchanged':guard(),'prediction_models_refit':False,'selection_models_refit_on_corrected_eligible_cohorts':True,'participant_output':False,'limitations':'IPOW uses observed predictors and does not establish absence of informative attrition; HRS weighted fitted performance is not internal validation.'})
    print('ATTRITION_COMPLETE',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save_json('qa/ATTRITION_FAILURE.json',{'error_type':type(exc).__name__});print('ATTRITION_FAILED:'+type(exc).__name__,flush=True);sys.exit(1)
