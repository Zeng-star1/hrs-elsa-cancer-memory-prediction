"""Full paired 2000 x 1000 bootstrap; aggregate-only resumable checkpoints."""
from common import BRANCH,construct,save_json,guard,sha,load
from ols_adapter import fit_pair,kernel,NAMES
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import json,hashlib,sys,time,platform,os
from pathlib import Path

def checkpoint(relative,payload):
    path=BRANCH/relative;tmp=path.with_suffix('.json.pending')
    from common import safe
    tmp.write_text(json.dumps(safe(payload),allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)

def initialize(x,y):
    global WORK_X,WORK_Y
    WORK_X=x;WORK_Y=y

def one_outer(item):
    i,seed=item;sample_seed,validation_seed=seed.spawn(2)
    idx=np.random.default_rng(sample_seed).integers(0,len(WORK_Y),len(WORK_Y))
    point,delta=kernel.corrected_pair(WORK_X[idx],WORK_Y[idx],fit_pair,1000,validation_seed)
    return i,point,delta

def main():
    qa=json.loads((BRANCH/'qa/OLS_ADAPTER_QA_V2.json').read_text(encoding='utf-8'))
    if qa['status']!='NUMERICAL_EQUIVALENCE_AND_RANK_GATE_PASS':raise RuntimeError('ADAPTER_QA_REQUIRED')
    sim=json.loads((BRANCH/'qa/OLS_SYNTHETIC_STABILITY.json').read_text(encoding='utf-8'))
    if sim['status']!='FINITE_SYNTHETIC_STABILITY_RUNS_COMPLETE':raise RuntimeError('SYNTHETIC_ASSESSMENT_REQUIRED')
    validation_binding=json.loads((BRANCH/'qa/OLS_VALIDATION_BINDING.json').read_text(encoding='utf-8'))
    for path,expected in validation_binding['hashes'].items():
        if sha(BRANCH/path)!=expected:raise RuntimeError('VALIDATION_EVIDENCE_VERSION_DRIFT')
    if (BRANCH/'qa/OLS_COMPLETE.json').exists():raise RuntimeError('COMPLETED_STAGE_EXISTS')
    guard();data=construct('HRS');X=data['X'];x=X.to_numpy(float);y=data['y'];start=time.time()
    # Dataset-level digest only: no participant hashes or records are emitted.
    binding={'dataset_sha256':hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest(),'N':len(y),'inner_B':1000,'outer_B':2000,'point_seed':20261010,'outer_seed':2026101201,'adapter_sha256':sha(Path(__file__).resolve().with_name('ols_adapter.py')),'runner_sha256':sha(__file__),'kernel_sha256':sha(kernel.__file__),'protocol_sha256':sha(Path(__file__).resolve().parents[2]/'docs/00_AUTHORIZED_CORRECTION_PROTOCOL.md'),'python':platform.python_version(),'numpy':np.__version__}
    digest=hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()
    save_json('qa/OLS_RUN_BINDING.json',binding)
    point,delta=kernel.corrected_pair(x,y,fit_pair,1000,20261010)
    np.testing.assert_allclose(point,np.asarray(qa['point']),atol=1e-9,rtol=1e-9)
    m=load(79);model_records=[]
    for layer in ('M0-P','M1-P'):
        model,prep=m.fit_ols(layer,X,y)
        meta={'family':'OLS','layer':layer,'training_N':len(y),'predictors':list(m.FEATURES_BY_LAYER[layer]),'feature_names':prep.feature_names,'imputation_parameters':prep.parameters,'coefficient_order':['intercept',*prep.feature_names],'coefficients':model.params.tolist(),'fit':'original_statsmodels_OLS','participant_output':False,'run_binding':digest}
        p=BRANCH/f'models/OLS_{layer}.json'
        if p.exists():
            old=json.loads(p.read_text(encoding='utf-8'))
            if old!=meta:raise RuntimeError('OLS_EXISTING_MODEL_DRIFT')
        else:save_json(f'models/OLS_{layer}.json',meta)
        model_records.append({'artifact':p.name,'sha256':sha(p)})
    save_json('models/OLS_MODEL_LOCK.json',model_records)
    seeds=np.random.SeedSequence(2026101201).spawn(2000);values=np.full((2000,2,5),np.nan);pending=[]
    for i,seed in enumerate(seeds):
        p=BRANCH/f'checkpoints/OLS_outer_{i:04d}.json'
        if p.exists():
            item=json.loads(p.read_text(encoding='utf-8'))
            if item['binding']!=digest or item['index']!=i:raise RuntimeError('CHECKPOINT_BINDING_MISMATCH')
            v=np.asarray(item['corrected_metrics'],float)
            if v.shape!=(2,5) or not np.isfinite(v).all():raise RuntimeError('INVALID_CHECKPOINT')
            np.testing.assert_array_equal(np.asarray(item['paired_delta'],float),v[1]-v[0])
            values[i]=v
        else:pending.append((i,seed))
    completed=2000-len(pending)
    with ProcessPoolExecutor(max_workers=4,initializer=initialize,initargs=(x,y)) as pool:
        # At most four submitted tasks: a failure never leaves 2000 queued jobs.
        for start_index in range(0,len(pending),4):
            futures={pool.submit(one_outer,item):item[0] for item in pending[start_index:start_index+4]}
            for f in as_completed(futures):
                try:i,v,d=f.result()
                except Exception as exc:
                    save_json('qa/OLS_FAILED_OUTER.json',{'index':futures[f],'error_type':type(exc).__name__,'binding':digest})
                    for other in futures:other.cancel()
                    pool.terminate_workers()
                    raise
                values[i]=v;completed+=1
                checkpoint(f'checkpoints/OLS_outer_{i:04d}.json',{'binding':digest,'index':i,'corrected_metrics':v,'paired_delta':d})
                if completed%10==0 or completed==2000:
                    progress={'completed_outer':completed,'required_outer':2000,'inner_B':1000,'elapsed_seconds':time.time()-start}
                    save_json('logs/OLS_progress.json',progress);print(json.dumps(progress),flush=True)
    if not np.isfinite(values).all():raise RuntimeError('INCOMPLETE_OUTER_DRAWS')
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        deltas=values[:,1]-values[:,0]
        ci=np.quantile(values,[.025,.975],axis=0);dci=np.quantile(deltas,[.025,.975],axis=0)
        mc_first=np.quantile(deltas[:1000],[.025,.975],axis=0)
        mc_last=np.quantile(deltas[1000:],[.025,.975],axis=0)
    if not all(np.isfinite(v).all() for v in (deltas,ci,dci,mc_first,mc_last)):raise RuntimeError('NONFINITE_INTERVAL_DIAGNOSTIC')
    rows=[]
    for j,layer in enumerate(('M0-P','M1-P')):
        for k,metric in enumerate(kernel.METRICS):
            rows.append({'layer':layer,'metric':metric,'point_estimate':point[j,k],'ci_lower':ci[0,j,k],'ci_upper':ci[1,j,k],'N':len(y),'inner_B':1000,'outer_B':2000,'failure_replicate_N':0,'estimator':'entire_optimism_corrected_estimator_in_each_outer_draw'})
    pd.DataFrame(rows).to_csv(BRANCH/'results/OLS_HRS_INTERNAL.csv',index=False)
    save_json('results/OLS_HRS_INCREMENT.json',{'metrics':kernel.METRICS,'delta':delta,'paired_CI':dci,'inner_B':1000,'outer_B':2000,'failure_replicate_N':0})
    # Report MC split sensitivity, not a significance-based stopping rule.
    save_json('qa/OLS_MONTE_CARLO_DIAGNOSTICS.json',{'first_1000_delta_CI':mc_first,'last_1000_delta_CI':mc_last,'coverage_simulation':'NOT_ESTABLISHED_BY_NUMERICAL_EQUIVALENCE_TESTS','interpretation':'split estimates diagnose finite-bootstrap variability; no replicate count or seed changed in response'})
    save_json('qa/OLS_COMPLETE.json',{'status':'TWO_STAGE_COMPUTATION_COMPLETE_REVIEW_REQUIRED','binding':digest,'original_hashes_unchanged':guard(),'participant_output':False,'elapsed_seconds':time.time()-start})
    print('OLS_TWO_STAGE_COMPLETE',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save_json('qa/OLS_FAILURE.json',{'error_type':type(exc).__name__,'status':'STOPPED_REVIEW_REQUIRED'})
        print('OLS_FAILED:'+type(exc).__name__,flush=True);sys.exit(1)
