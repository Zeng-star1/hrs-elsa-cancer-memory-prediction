"""Corrected HRS ML rerun; original numerical engines, aggregate-only reports."""
from common import BRANCH,load,construct,guard,save_json,sha
import sys,time,json
import numpy as np
import pandas as pd
import joblib

def main(family):
    if family not in ('ElasticNet','XGBoost'):raise ValueError('UNKNOWN_FAMILY')
    marker=BRANCH/f'qa/{family}_COMPLETE.json'
    if marker.exists():raise RuntimeError('COMPLETED_STAGE_EXISTS')
    if list((BRANCH/'models').glob(f'{family}_*')):raise RuntimeError('MODEL_ALREADY_EXISTS_REVIEW_REQUIRED')
    guard();m=load(79);freeze=load(80)
    data=construct('HRS');X,y=data['X'],data['y']
    name='inner_select_en' if family=='ElasticNet' else 'inner_select_xgb'
    original=getattr(m,name);counter=0;start=time.time()
    def tracked(layer,X,y,train,repeat,fold):
        nonlocal counter
        progress={'family':family,'layer':layer,'repeat':repeat,'fold':fold,'completed_selections':counter,'elapsed_seconds':time.time()-start}
        save_json(f'logs/{family}_progress.json',progress)
        print(json.dumps(progress),flush=True)
        result=original(layer,X,y,train,repeat,fold)
        counter+=1
        return result
    setattr(m,name,tracked)
    result=(m.run_en if family=='ElasticNet' else m.run_xgb)(X,y,m.outer_splits(len(y)))
    if any(result['outer_failures'].values()) or not all(result['stable'].values()):
        raise RuntimeError('OUTER_VALIDATION_INCOMPLETE')
    if any(not np.isfinite(p).all() for p in result['oof'].values()):raise RuntimeError('INVALID_OOF')
    rows=pd.DataFrame(result['rows'])
    rows['uncertainty_scope']='conditional_on_averaged_OOF_predictions_not_full_development_uncertainty'
    # Never write exception text, which could contain record values.
    rows=rows.drop(columns=['failure_detail'],errors='ignore')
    rows.to_csv(BRANCH/f'results/{family}_HRS_INTERNAL.csv',index=False)
    delta_ci=m.paired_delta_ci(y,result['oof']['M0-P'],result['oof']['M1-P'],m.PHASE2A_OOF_BOOTSTRAP_B,m.PHASE2A_OOF_BOOTSTRAP_SEED+(10 if family=='ElasticNet' else 20))
    save_json(f'results/{family}_HRS_INCREMENT.json',{'family':family,'N':len(y),'delta_M1_minus_M0':{k:result['summary']['M1-P'][k]-result['summary']['M0-P'][k] for k in m.METRICS},'paired_conditional_CI':delta_ci,'participant_output':False})
    artifacts=[]
    for layer in ['M0-P','M1-P']:
        selected_rows=rows[(rows.record_type=='outer_fold') & (rows.model_layer==layer)]
        columns=m.FEATURES_BY_LAYER[layer]
        meta={'family':family,'layer':layer,'training_N':len(y),'predictors':columns,'seed':m.PHASE2A_CV_SEED,'selection_rule':'original_outer_fold_mode_and_original_tie_rules','corrective_reanalysis':True,'participant_output':False}
        path=BRANCH/f'models/{family}_{layer}.joblib'
        if family=='ElasticNet':
            alpha,ratio,notes=freeze.choose_en(selected_rows)
            probe=m.make_en_preprocessor(layer)
            lm=m.lambda_max_from_transformed(np.asarray(probe.fit_transform(X[columns],y),float),y)
            model=m.make_en_pipeline(layer,alpha,lm*ratio,m.PHASE2A_CV_SEED)
            model.fit(X[columns],y)
            meta.update({'alpha_mix':alpha,'lambda_ratio':ratio,'lambda_max':lm,'lambda_value':lm*ratio,'selection_notes':notes,'preprocessing':freeze.en_preprocessor_metadata(model)})
            payload={'model':model,'preprocessor':None,'metadata':meta}
            before=model.predict(X[columns])
        else:
            selected,notes=freeze.choose_xgb(selected_rows)
            prep=m.DesignPreprocessor(layer);Xt=prep.fit_transform(X[columns])
            model=m.xgb_candidate(selected,early_stopping=False,seed=m.PHASE2A_CV_SEED)
            model.fit(Xt,y,verbose=False)
            meta.update({'hyperparameters':selected,'selection_notes':notes,'preprocessing':prep.parameters,'feature_names':prep.feature_names})
            payload={'model':model,'preprocessor':prep,'metadata':meta}
            before=model.predict(Xt)
        joblib.dump(payload,path,compress=3)
        restored=joblib.load(path)
        inp=X[columns] if restored['preprocessor'] is None else restored['preprocessor'].transform(X[columns])
        after=restored['model'].predict(inp)
        if not np.isfinite(after).all() or not np.array_equal(before,after):raise RuntimeError('MODEL_ROUNDTRIP_FAILED')
        save_json(f'models/{family}_{layer}_metadata.json',meta)
        artifacts.append({'path':path.name,'sha256':sha(path),'roundtrip_exact':True})
    original_count=guard()
    save_json(f'qa/{family}_COMPLETE.json',{'status':'HRS_INTERNAL_AND_FULL_HRS_MODEL_COMPLETE','N':len(y),'completed_selections':counter,'artifacts':artifacts,'original_hashes_unchanged':original_count,'external_validation':'NOT_YET_RUN','elapsed_seconds':time.time()-start})
    print(f'{family}_HRS_COMPLETE',flush=True)

if __name__=='__main__':
    try:main(sys.argv[1])
    except Exception as exc:
        save_json(f'qa/{sys.argv[1]}_FAILURE.json',{'error_type':type(exc).__name__,'status':'STOPPED_REVIEW_REQUIRED'})
        print('STAGE_FAILED:'+type(exc).__name__,flush=True)
        sys.exit(1)
