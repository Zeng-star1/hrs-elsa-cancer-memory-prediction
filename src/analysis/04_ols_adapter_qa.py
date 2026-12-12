"""Numerical-equivalence QA before expensive two-stage OLS bootstrap."""
from common import construct,save_json,guard
from ols_adapter import m,NAMES,design,fit_pair,legacy_pair,kernel
import numpy as np
import pandas as pd
import time,sys

def main():
    guard();rng=np.random.default_rng(2026101202);checks=[]
    x=rng.normal(size=(150,len(NAMES)))
    for name in m.BINARY:x[:,NAMES.index(name)]=rng.integers(0,2,len(x))
    x[:,NAMES.index('harmonized_education')]=rng.integers(1,4,len(x))
    x[rng.random(x.shape)<.07]=np.nan
    y=rng.normal(size=len(x))
    for case in ('missing','invalid_categories','rank_deficient'):
        z=x.copy()
        if case=='invalid_categories':
            z[:10,NAMES.index('sex')]=9;z[:10,NAMES.index('harmonized_education')]=0
        if case=='rank_deficient':z[:,NAMES.index('CESD')]=1
        train=z[:100];yy=y[:100]
        for layer in ('M0-P','M1-P'):
            prep=m.DesignPreprocessor(layer).fit(pd.DataFrame(train,columns=NAMES))
            a,pars=design(train,z,layer)
            b=prep.transform(pd.DataFrame(z,columns=NAMES))
            np.testing.assert_array_equal(a[:,1:],b)
            if pars!=prep.parameters:raise AssertionError('IMPUTATION_PARAMETER_DRIFT')
        if case=='rank_deficient':
            try:fit_pair(train,yy,z)
            except ValueError as exc:
                if str(exc)!='RANK_DEFICIENT_DESIGN_STOP':raise
                checks.append({'case':'rank_deficient_stop','pass':True})
                continue
            raise AssertionError('RANK_STOP_MISSING')
        fast=fit_pair(train,yy,z);old=legacy_pair(train,yy,z)
        np.testing.assert_allclose(fast,old,atol=1e-10,rtol=1e-10)
        checks.append({'case':case,'max_prediction_abs_diff':float(np.max(np.abs(np.array(fast)-old))),'pass':True})
    # Entire corrected-estimator equality, including paired resampling.
    a=kernel.corrected_pair(x,y,fit_pair,20,20261010)
    b=kernel.corrected_pair(x,y,legacy_pair,20,20261010)
    for aa,bb in zip(a,b):np.testing.assert_allclose(aa,bb,atol=1e-10,rtol=1e-10)
    checks.append({'case':'synthetic_corrected_estimator_20_shared_draws','pass':True})
    data=construct('HRS');x=data['X'].to_numpy(float);y=data['y']
    fast=fit_pair(x,y,x);old=legacy_pair(x,y,x)
    np.testing.assert_allclose(fast,old,atol=1e-10,rtol=1e-10)
    checks.append({'case':'corrected_HRS_full_fit','max_prediction_abs_diff':float(np.max(np.abs(np.array(fast)-old))),'pass':True})
    t=time.time()
    fast_point=kernel.corrected_pair(x,y,fit_pair,1000,20261010)
    seconds=time.time()-t
    # Original implementation on exactly the same corrected sample and draws.
    legacy_point=kernel.corrected_pair(x,y,legacy_pair,1000,20261010)
    for a,b in zip(fast_point,legacy_point):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)
    checks.append({'case':'corrected_HRS_1000_inner_point','pass':True})
    save_json('qa/OLS_ADAPTER_QA_V2.json',{'status':'NUMERICAL_EQUIVALENCE_AND_RANK_GATE_PASS','checks':checks,'point':fast_point[0],'delta':fast_point[1],'inner_B':1000,'one_outer_seconds':seconds,'original_hashes_unchanged':guard(),'coverage_simulation':'NOT_YET_PERFORMED','production_interval':'NOT_YET_RUN','participant_output':False})
    print('OLS_ADAPTER_QA_PASS',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save_json('qa/OLS_ADAPTER_FAILURE.json',{'error_type':type(exc).__name__})
        print('OLS_ADAPTER_QA_FAILED:'+type(exc).__name__,flush=True);sys.exit(1)
