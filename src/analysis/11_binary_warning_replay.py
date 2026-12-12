"""Replay unchanged EN candidate fits to recover warning classes; no model replacement."""
from common import BRANCH,load,construct,save_json,guard,sha
import inspect,json,time,sys
from collections import Counter
import numpy as np

def main():
    guard();m=load(102);data=construct('HRS');X,y=data['X'],data['event']
    previous=json.loads((BRANCH/'results/BINARY_NESTED_SELECTIONS.json').read_text(encoding='utf-8'))
    locks=json.loads((BRANCH/'models/BINARY_MODEL_LOCK.json').read_text(encoding='utf-8'))
    hashes={r['artifact']:sha(BRANCH/'models'/r['artifact']) for r in locks}
    counts=Counter();iterations=[];source=inspect.getsource(m.fit_en_candidate)
    target='    prediction = np.asarray(pipeline.predict_proba(X_valid)[:, 1], dtype=float)'
    if source.count(target)!=1:raise RuntimeError('WARNING_PROBE_TARGET_DRIFT')
    def capture(caught,pipeline):
        counts.update(w.category.__name__ for w in caught)
        est=pipeline.named_steps['model'];iterations.append(int(np.max(est.n_iter_)))
        if int(np.max(est.n_iter_))>=est.max_iter:raise RuntimeError('CANDIDATE_ITERATION_LIMIT_REACHED')
    namespace=m.__dict__.copy();namespace['audit_warning_capture']=capture
    exec(compile(source.replace(target,'    audit_warning_capture(caught,pipeline)\n'+target),'warning_capture_only_adapter','exec'),namespace)
    m.fit_en_candidate=namespace['fit_en_candidate'];records=[];start=time.time()
    for layer in ('M0-P','M1-P'):
        role=next(r for r,item in m.ROLE_INFO.items() if item==('ElasticNetLogistic',layer))
        for split in [*m.outer_splits(len(y)),{'train':np.arange(len(y)),'repeat':None,'fold':None,'outer_split_id':'FINAL_FULL_HRS'}]:
            selected=m.inner_select_en_layer(layer,X,y,split['train'],split['repeat'],split['fold'])
            if split['repeat'] is None:old=next(r['final_selected'] for r in locks if r['role']==role)
            else:old=next(r for r in previous if r['role']==role and r['outer_split_id']==split['outer_split_id'])
            for key in ('alpha_mix','lambda_ratio','inner_mean_logloss','inner_failures','inner_warning_count'):
                if not np.isclose(selected[key],old[key],atol=1e-12,rtol=1e-12):raise RuntimeError('REPLAY_SELECTION_DRIFT')
            records.append({'role':role,'split':split['outer_split_id'],'selected_parameters_and_score_match':True})
            save_json('logs/BINARY_WARNING_REPLAY_progress.json',{'completed_selections':len(records),'required':32,'elapsed_seconds':time.time()-start})
            print('WARNING_REPLAY_SELECTION_COMPLETE:'+str(len(records)),flush=True)
    if counts.get('ConvergenceWarning',0):raise RuntimeError('CONVERGENCE_WARNINGS_REQUIRE_REVIEW')
    for f,h in hashes.items():
        if sha(BRANCH/'models'/f)!=h:raise RuntimeError('FROZEN_NEW_BINARY_MODEL_CHANGED')
    save_json('qa/BINARY_WARNING_REPLAY.json',{'status':'EXACT_SELECTION_REPLAY_COMPLETE','records':records,'candidate_fit_N':len(iterations),'warning_categories':dict(counts),'maximum_candidate_iterations':max(iterations),'max_iter':100000,'candidate_iteration_limit_reached_N':0,'new_binary_artifacts_unchanged':True,'original_hashes_unchanged':guard(),'participant_output':False,'note':'Diagnostic replay only; original candidate grids/splits/seeds and selected settings/scores reproduced, no metrics or final model artifacts replaced.'})

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save_json('qa/BINARY_WARNING_REPLAY_FAILURE.json',{'error_type':type(exc).__name__});print('WARNING_REPLAY_FAILED:'+type(exc).__name__,flush=True);sys.exit(1)
