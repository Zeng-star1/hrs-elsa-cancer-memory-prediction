"""Original secondary binary engines on corrected cohorts; no row output."""
from common import BRANCH,construct,load,guard,save_json,sha,THRESHOLDS
import numpy as np
import pandas as pd
import joblib,time,json,sys

def main():
    if (BRANCH/'qa/BINARY_COMPLETE.json').exists() or list((BRANCH/'models').glob('Binary_*.joblib')):
        raise RuntimeError('EXISTING_BINARY_STAGE_REQUIRES_REVIEW')
    guard();m=load(102);hrs=construct('HRS');start=time.time();counter=0
    def tracker(original,family):
        def call(layer,X,y,indices,repeat,fold):
            nonlocal counter
            item={'family':family,'layer':layer,'repeat':repeat,'fold':fold,'stage':'full_HRS_tuning' if repeat is None else 'nested_internal','completed_selections':counter,'elapsed_seconds':time.time()-start}
            save_json('logs/BINARY_progress.json',item);print(json.dumps(item),flush=True)
            selected=original(layer,X,y,indices,repeat,fold);counter+=1
            return selected
        return call
    m.inner_select_en_layer=tracker(m.inner_select_en_layer,'ElasticNetLogistic')
    m.inner_select_xgb_layer=tracker(m.inner_select_xgb_layer,'XGBoostClassifier')
    nested=m.nested_internal(hrs['X'],hrs['event'],m.outer_splits(len(hrs['y'])))
    hp={role:item['oof'] for role,item in nested.items()}
    fold_rows=[]
    for role,item in nested.items():
        for row in item['selected_rows']:
            fold_rows.append({'role':role,**{k:v for k,v in row.items() if k!='failure_detail'}})
    save_json('results/BINARY_NESTED_SELECTIONS.json',fold_rows)
    def arrays(data,preds):
        n=len(data['y']);indices=np.random.default_rng(m.BOOTSTRAP_SEED).integers(0,n,size=(m.BOOTSTRAP_B,n))
        return m.bootstrap_metric_arrays(data['event'],preds,indices)
    ha=arrays(hrs,hp)
    hm=m.metric_rows('HRS','internal_nested_repeated_OOF',hrs['event'],hp,ha,{r:m.selected_metadata(nested,r) for r in nested},'internal')
    hm['uncertainty_scope']='conditional_on_averaged_OOF_predictions'
    hm.to_csv(BRANCH/'results/BINARY_HRS_INTERNAL.csv',index=False)
    locked=m.fit_locked_hrs_models(hrs['X'],hrs['event']);manifest=[]
    for role,fitted in locked.items():
        path=BRANCH/f'models/Binary_{role}.joblib'
        joblib.dump(fitted,path,compress=3)
        reloaded=joblib.load(path)
        a=m.predict_model(fitted,fitted['family'],fitted['layer'],hrs['X'])
        b=m.predict_model(reloaded,reloaded['family'],reloaded['layer'],hrs['X'])
        if not np.array_equal(a,b):raise RuntimeError('BINARY_ROUNDTRIP_FAILED')
        manifest.append({'role':role,'family':fitted['family'],'layer':fitted['layer'],'training_N':len(hrs['y']),'training_events':int(hrs['event'].sum()),'final_selected':fitted['selected'],'sha256':sha(path),'artifact':path.name,'roundtrip_exact':True})
    # The model lock is persisted before external prediction.
    save_json('models/BINARY_MODEL_LOCK.json',manifest)
    elsa=construct('ELSA')
    ep={r:m.predict_model(f,f['family'],f['layer'],elsa['X']) for r,f in locked.items()}
    ea=arrays(elsa,ep)
    em=m.metric_rows('ELSA','external_locked_corrected_HRS_fit',elsa['event'],ep,ea,{},'external')
    em['uncertainty_scope']='conditional_on_locked_HRS_models'
    em.to_csv(BRANCH/'results/BINARY_ELSA_EXTERNAL.csv',index=False)
    inc=pd.concat([m.increment_rows('HRS','internal_nested_repeated_OOF',hrs['event'],hp,ha),m.increment_rows('ELSA','external_locked_corrected_HRS_fit',elsa['event'],ep,ea)],ignore_index=True)
    inc.to_csv(BRANCH/'results/BINARY_INCREMENT.csv',index=False)
    pd.concat([m.dca_rows('HRS',hrs['event'],hp),m.dca_rows('ELSA',elsa['event'],ep)],ignore_index=True).to_csv(BRANCH/'results/BINARY_DCA.csv',index=False)
    mismatch=int(np.sum((elsa['delta_memory']<=THRESHOLDS['HRS'])!=(elsa['delta_memory']<=THRESHOLDS['ELSA'])))
    if mismatch or not np.equal(elsa['delta_memory'],np.round(elsa['delta_memory'])).all():raise RuntimeError('THRESHOLD_EQUIVALENCE_FAILED')
    sensitivity=em.copy();sensitivity['provenance']='METRICS_CARRIED_FORWARD_BY_EXACT_ENDPOINT_EQUIVALENCE';sensitivity['alternative_threshold']=THRESHOLDS['HRS']
    sensitivity.to_csv(BRANCH/'results/BINARY_THRESHOLD_EQUIVALENCE_SENSITIVITY.csv',index=False)
    save_json('qa/BINARY_COMPLETE.json',{'status':'CORRECTED_BINARY_ANALYSIS_COMPLETE','HRS_N':len(hrs['y']),'ELSA_N':len(elsa['y']),'completed_selections':counter,'threshold_label_mismatch_N':mismatch,'original_hashes_unchanged':guard(),'participant_output':False,'elapsed_seconds':time.time()-start,'publication_status':'REVIEW_PENDING'})
    print('BINARY_COMPLETE',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save_json('qa/BINARY_FAILURE.json',{'error_type':type(exc).__name__,'status':'STOPPED_REVIEW_REQUIRED'})
        print('BINARY_FAILED:'+type(exc).__name__,flush=True);sys.exit(1)
