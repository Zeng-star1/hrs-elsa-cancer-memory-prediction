"""Paired OLS in the separate one-record cohort."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from audit import OUT,get_engine,digest,write_csv
from expanded_data import expanded,characteristics
from common_ols import atomic

def setup(x,y):
    global adapter,X,Y
    get_engine()
    import ols_adapter as adapter
    X,Y=x,y

def fit(train,y,evaluation):
    original=adapter.NAMES
    try:
        adapter.NAMES=original[:-1]
        a,_=adapter.design(train,train,'M0-P')
        b,_=adapter.design(train,evaluation,'M0-P')
    finally:
        adapter.NAMES=original
    idx=original.index('nearest_pre_cancer_memory')
    j=1+adapter.m.CONTINUOUS_BY_LAYER['M0-P'].index('memory_at_L')
    matrices=((a[:,[0,j]],b[:,[0,j]]),(a,b),(np.column_stack([a,train[:,idx]]),np.column_stack([b,evaluation[:,idx]])))
    ans=[]
    for tr,ev in matrices:
        u,s,vt=np.linalg.svd(tr,False)
        if not (s>1e-15*s.max()).all():
            raise ValueError('RANK_DEFICIENT_DESIGN_STOP')
        ans.append(ev@((vt.T@((1/s)[:,None]*u.T))@y))
    return ans

def estimate(x,y,seed):
    metric=adapter.kernel.metrics
    apparent=np.stack([metric(y,p) for p in fit(x,y,x)])
    optimism=np.zeros_like(apparent)
    rng=np.random.default_rng(seed)
    for _ in range(1000):
        ix=rng.integers(0,len(y),len(y))
        p=fit(x[ix],y[ix],np.concatenate((x[ix],x)))
        optimism+=np.stack([metric(y[ix],v[:len(y)])-metric(y,v[len(y):]) for v in p])
    return apparent-optimism/1000

def outer(item):
    i,seed=item
    a,b=seed.spawn(2)
    ix=np.random.default_rng(a).integers(0,len(Y),len(Y))
    return i,estimate(X[ix],Y[ix],b)

def main():
    engine=get_engine()
    assert digest(OUT/'04_INCREMENTAL_INFORMATION_SAP.md') in (OUT/'05_SAP_LOCK_AND_DEVIATION_LOG.md').read_text(encoding='utf-8')
    h=expanded(engine,'HRS');e=expanded(engine,'ELSA')
    write_csv('E3_observed_characteristics.csv',characteristics(h,'HRS')+characteristics(e,'ELSA'))
    # Stops on unusable training columns or missing nearest history during reconstruction.
    x=h['X'].to_numpy(float);y=h['y'];setup(x,y)
    directory=OUT/'expanded_ols_checkpoints';directory.mkdir(exist_ok=True)
    bind=hashlib.sha256(x.tobytes()+y.tobytes()+''.join(digest(p) for p in (Path(__file__),OUT/'expanded_data.py',OUT/'04_INCREMENTAL_INFORMATION_SAP.md')).encode()).hexdigest()
    point=estimate(x,y,20261010)
    draws=np.empty((2000,3,5));pending=[]
    for i,seed in enumerate(np.random.SeedSequence(2026101201).spawn(2000)):
        path=directory/f'{i:04d}.json'
        if path.exists():
            d=json.loads(path.read_text())
            assert d['binding']==bind and d['index']==i
            draws[i]=d['metrics']
        else:
            pending.append((i,seed))
    with ProcessPoolExecutor(max_workers=4,initializer=setup,initargs=(x,y)) as pool:
        for j in range(0,len(pending),16):
            for i,value in pool.map(outer,pending[j:j+16]):
                draws[i]=value
                atomic(directory/f'{i:04d}.json',dict(binding=bind,index=i,metrics=value.tolist()))
            if j%64==0: print('E3 outer draws processed',min(j+16,len(pending)),flush=True)
    metric=adapter.kernel.metrics
    z=e['y'];pred=fit(x,y,e['X'].to_numpy(float))
    ep=np.array([metric(z,p) for p in pred])
    ed=np.array([[metric(z[ix],p[ix]) for p in pred] for ix in np.random.default_rng(20261011).integers(0,len(z),(2000,len(z)))])
    output=[]
    for cohort,N,p,d in [('HRS',len(y),point,draws),('ELSA',len(z),ep,ed)]:
        assert np.isfinite(d).all()
        atomic(OUT/f'E3_{cohort}_ols_aggregate.json',dict(binding=bind,point=p.tolist(),outer=d.tolist()))
        for a,b in ((0,1),(1,2),(0,2)):
            lo,hi=np.quantile(d[:,b]-d[:,a],[.025,.975],axis=0)
            for j,name in enumerate(adapter.kernel.METRICS):
                output.append(dict(cohort=cohort,N=N,family='OLS',contrast=f'L{b}-L{a}',metric=name,base=p[a,j],expanded=p[b,j],difference=p[b,j]-p[a,j],lower=lo[j],upper=hi[j]))
    write_csv('E3_PAIRED_RESULTS.csv',output)

if __name__=='__main__':
    main()
