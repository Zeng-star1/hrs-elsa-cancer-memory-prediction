"""Common-sample OLS. Only aggregate checkpoints and tables leave memory."""
import os, json, hashlib, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from audit import OUT, FROZEN, get_engine, digest, write_csv

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

PAIRS=((0,1),(1,2),(2,3),(1,3))
def init(x,y):
    global adapter, X,Y
    get_engine()
    import ols_adapter as adapter
    X,Y=x,y

def fit_new(train,y,evaluation):
    # The original M0 design orders the continuous columns first. Select its
    # memory column for L0 and append nearest memory to that design for L2.
    a,_=adapter.design(train,train,'M0-P')
    b,_=adapter.design(train,evaluation,'M0-P')
    col=1+adapter.m.CONTINUOUS_BY_LAYER['M0-P'].index('memory_at_L')
    near=adapter.NAMES.index('nearest_pre_cancer_memory')
    matrices=((a[:,[0,col]],b[:,[0,col]]),
              (np.column_stack((a,train[:,near])),np.column_stack((b,evaluation[:,near]))))
    for tr,ev in matrices:
        u,s,vt=np.linalg.svd(tr,False)
        keep=s>1e-15*max(s)
        if not keep.all():
            raise ValueError('RANK_DEFICIENT_DESIGN_STOP')
        yield ev@((vt.T@((1/s)[:,None]*u.T))@y)

def outer(item):
    i,seed=item
    draw,inner=seed.spawn(2)
    idx=np.random.default_rng(draw).integers(0,len(Y),len(Y))
    value,_=adapter.kernel.corrected_pair(X[idx],Y[idx],lambda a,b,c:tuple(fit_new(a,b,c)),1000,inner)
    return i,value

def atomic(path,data):
    temp=path.with_suffix('.pending')
    temp.write_text(json.dumps(data,allow_nan=False),encoding='utf-8')
    temp.replace(path)

def rows(point, draws, cohort):
    rows=[]
    for a,b in PAIRS:
        ci=np.quantile(draws[:,b]-draws[:,a],[.025,.975],axis=0)
        for k,metric in enumerate(adapter.kernel.METRICS):
            rows.append(dict(cohort=cohort,family='OLS',contrast=f'L{b}-L{a}',metric=metric,base=point[a,k],expanded=point[b,k],difference=point[b,k]-point[a,k],lower=ci[0,k],upper=ci[1,k]))
    return rows

def main():
    import sys
    import pandas as pd
    engine=get_engine()
    hrs=engine.construct('HRS')
    x=np.asarray(hrs['X'],float);y=hrs['y']
    old_settings=json.loads((FROZEN/'qa/OLS_RUN_BINDING.json').read_text())
    assert hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()==old_settings['dataset_sha256']
    assert old_settings['kernel_sha256']==digest(FROZEN.parent/'METHODS_REPAIR_20261012/repair_kernel.py')
    init(x,y)
    v,_=adapter.kernel.corrected_pair(x,y,adapter.fit_pair,1000,20261010)
    old=pd.read_csv(FROZEN/'results/OLS_HRS_INTERNAL.csv')
    frozen_point=np.array([[old.loc[(old.layer==layer)&(old.metric==metric),'point_estimate'].item() for metric in adapter.kernel.METRICS] for layer in ('M0-P','M1-P')])
    np.testing.assert_allclose(v,frozen_point,rtol=1e-10,atol=1e-10)
    start=time.monotonic()
    new,_=adapter.kernel.corrected_pair(x,y,lambda a,b,c:tuple(fit_new(a,b,c)),1000,20261010)
    print('New-layer 1000-draw estimator seconds',time.monotonic()-start,flush=True)
    assert np.isfinite(new).all()
    if 'pilot' in sys.argv:
        return
    lock=(OUT/'05_SAP_LOCK_AND_DEVIATION_LOG.md').read_text(encoding='utf-8')
    assert digest(OUT/'04_INCREMENTAL_INFORMATION_SAP.md') in lock
    rng=np.random.default_rng(20261115)
    synth=x[rng.choice(len(x),250,replace=False)].copy()
    outcome=rng.normal(10,2,len(synth))
    a,_=adapter.design(synth,synth,'M0-P')
    memory=1+adapter.m.CONTINUOUS_BY_LAYER['M0-P'].index('memory_at_L')
    history=adapter.NAMES.index('nearest_pre_cancer_memory')
    import statsmodels.api as sm
    for actual,design in zip(fit_new(synth,outcome,synth),(a[:,[0,memory]],np.column_stack((a,synth[:,history])))):
        np.testing.assert_allclose(actual,sm.OLS(outcome,design).fit().predict(design),atol=1e-10)
    binding=hashlib.sha256(x.tobytes()+y.tobytes()+''.join(digest(p) for p in (OUT/'04_INCREMENTAL_INFORMATION_SAP.md', Path(__file__), FROZEN/'ols_adapter.py')).encode()).hexdigest()
    cp=OUT/'ols_checkpoints';cp.mkdir(exist_ok=True)
    point=np.stack((new[0],v[0],new[1],v[1]))
    draws=np.empty((2000,4,5))
    pending=[]
    old_binding=json.loads((FROZEN/'qa/OLS_COMPLETE.json').read_text())['binding']
    for i,seed in enumerate(np.random.SeedSequence(2026101201).spawn(2000)):
        old=json.loads((FROZEN/f'checkpoints/OLS_outer_{i:04d}.json').read_text())
        assert old['index']==i and old['binding']==old_binding
        draws[i,[1,3]]=old['corrected_metrics']
        path=cp/f'{i:04d}.json'
        if path.exists():
            data=json.loads(path.read_text())
            assert data['binding']==binding and data['index']==i
            draws[i,[0,2]]=data['metrics']
        else:
            pending.append((i,seed))
    with ProcessPoolExecutor(max_workers=4,initializer=init,initargs=(x,y)) as pool:
        for j in range(0,len(pending),16):
            for i,value in pool.map(outer,pending[j:j+16]):
                atomic(cp/f'{i:04d}.json',dict(binding=binding,index=i,metrics=value.tolist()))
                draws[i,[0,2]]=value
            if j%64==0: print('New paired outer draws processed',min(j+16,len(pending)),flush=True)
    assert np.isfinite(draws).all()
    atomic(OUT/'common_ols_aggregate.json',dict(binding=binding,point=point.tolist(),outer=draws.tolist()))
    write_csv('06_COMMON_SAMPLE_INCREMENTAL_RESULTS.csv',rows(point,draws,'HRS'))
    elsa=engine.construct('ELSA')
    from continuous_predictions import locked_models,predict
    models=locked_models()
    fixed=predict({k:models[k] for k in ('A0','A1')},elsa['X'])
    a,b=fit_new(x,y,np.asarray(elsa['X'],float)); pred=(a,fixed['A0'],b,fixed['A1'])
    z=elsa['y']; metric=adapter.kernel.metrics
    point=np.stack([metric(z,p) for p in pred])
    rng=np.random.default_rng(20261011)
    for i,ix in enumerate(rng.integers(0,len(z),size=(2000,len(z)))):
        draws[i]=np.stack([metric(z[ix],p[ix]) for p in pred])
    atomic(OUT/'external_ols_aggregate.json',dict(binding=binding,point=point.tolist(),outer=draws.tolist()))
    write_csv('07_EXTERNAL_PAIRED_INCREMENTAL_RESULTS.csv',rows(point,draws,'ELSA'))
    print('Common-sample OLS calculations complete; independent QA pending',flush=True)

if __name__=='__main__':
    main()
