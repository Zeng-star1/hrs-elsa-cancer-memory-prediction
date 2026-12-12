"""Bounded synthetic interval-behavior diagnostic, NOT a coverage certification."""
from common import save_json
from ols_adapter import NAMES,m,fit_pair,kernel
import numpy as np
import time,sys

def main():
    start=time.time();rng=np.random.default_rng(2026101203);scenarios=[]
    # Fixed before execution: 2 scenarios x 2 independent MC seeds, Binner100/Bouter200.
    # No claim of nominal coverage from these four experiments.
    for scenario in ('linear_homoscedastic','bounded_heteroscedastic_missing'):
        x=rng.normal(size=(250,len(NAMES)))
        for name in m.BINARY:x[:,NAMES.index(name)]=rng.integers(0,2,len(x))
        x[:,NAMES.index('harmonized_education')]=rng.integers(1,4,len(x))
        signal=9+1.3*x[:,NAMES.index('memory_at_L')]+.7*x[:,NAMES.index('nearest_pre_cancer_memory')]
        noise=rng.normal(size=len(x))*(2 if scenario=='linear_homoscedastic' else 1+abs(x[:,0]))
        y=signal+noise
        if scenario=='bounded_heteroscedastic_missing':
            y=np.clip(np.round(y),0,20);x[rng.random(x.shape)<.03]=np.nan
        runs=[]
        for seed in (2026101204,2026101205):
            result=kernel.two_stage(x,y,fit_pair,100,200,20261010,seed)
            runs.append({'seed':seed,'point':result['point'],'delta':result['delta'],'ci':result['ci'],'delta_ci':result['delta_ci']})
        a=np.asarray(runs[0]['delta_ci']);b=np.asarray(runs[1]['delta_ci'])
        widths=(a[1]-a[0]+b[1]-b[0])/2
        scenarios.append({'scenario':scenario,'runs':runs,'delta_endpoint_abs_difference':abs(a-b),'endpoint_difference_relative_to_mean_interval_width':abs(a-b)/widths})
        print('SYNTHETIC_SCENARIO_COMPLETE:'+scenario,flush=True)
    save_json('qa/OLS_SYNTHETIC_STABILITY.json',{'status':'FINITE_SYNTHETIC_STABILITY_RUNS_COMPLETE','inner_B':100,'outer_B':200,'synthetic_only':True,'scenarios':scenarios,'elapsed_seconds':time.time()-start,'limitations':'Four bounded synthetic experiments assess interval behavior and seed sensitivity, not frequentist coverage. Production remains fixed at inner1000/outer2000 and requires post-run MC review; no data-based seed/count changes.'})

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save_json('qa/OLS_SYNTHETIC_FAILURE.json',{'error_type':type(exc).__name__});sys.exit(1)
