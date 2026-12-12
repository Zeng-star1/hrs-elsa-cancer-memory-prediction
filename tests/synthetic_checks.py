"""No licensed data. Scientific adapter and deterministic pipeline checks."""
import os,sys,json
from pathlib import Path
PACKAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PACKAGE/'src/analysis'))
from common import guard,load,save_json
from ols_adapter import NAMES,m,fit_pair,legacy_pair,kernel,design
import numpy as np
import pandas as pd


def main():
    checks=[];guard()
    for number in [26,46,78,79,80,90,102,103,120]:
        module=load(number)
        assert Path(module.__file__).resolve().is_relative_to(PACKAGE/'src/legacy')
    checks.append('all_nine_scientific_modules_import_from_package')
    import importlib.util
    spec=importlib.util.spec_from_file_location('portable_pipeline',PACKAGE/'run_pipeline.py')
    launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
    sources=launcher.ols_binding_sources()
    assert len(sources)==4 and all(p.is_absolute() and p.is_file() for p in sources)
    assert all((Path(os.environ['HRS_ELSA_ANALYSIS'])/p)==p for p in sources)
    checks.append('absolute_OLS_source_bindings_do_not_require_same_drive')
    for values,expected in [([np.nan,np.nan],0),([0.,0.],2),([0.,np.nan,8.],2),([1.,2.],2)]:
        assert sum(pd.notna(v) for v in values)==expected
    checks.append('eligibility_nonmissing_including_zero')
    delta=np.arange(-20,21)
    assert np.array_equal(delta<=-1.61384,delta<=-1.59915)
    assert np.array_equal(delta<=-1.59915,delta<=-2)
    checks.append('integer_endpoint_identity_full_range')
    rng=np.random.default_rng(2026101202)
    x=rng.normal(size=(150,len(NAMES)))
    for name in m.BINARY:x[:,NAMES.index(name)]=rng.integers(0,2,len(x))
    x[:,NAMES.index('harmonized_education')]=rng.integers(1,4,len(x))
    x[rng.random(x.shape)<.07]=np.nan;y=rng.normal(size=len(x))
    for case in ['missing','invalid_categories']:
        z=x.copy()
        if case=='invalid_categories':z[:10,NAMES.index('sex')]=9;z[:10,NAMES.index('harmonized_education')]=0
        fast=fit_pair(z[:100],y[:100],z);old=legacy_pair(z[:100],y[:100],z)
        np.testing.assert_allclose(fast,old,atol=1e-10,rtol=1e-10)
        checks.append('adapter_matches_statsmodels_'+case)
    a=kernel.corrected_pair(x,y,fit_pair,20,20261010)
    b=kernel.corrected_pair(x,y,legacy_pair,20,20261010)
    for aa,bb in zip(a,b):np.testing.assert_allclose(aa,bb,atol=1e-10,rtol=1e-10)
    checks.append('paired_optimism_estimator_matches_20_draws')
    z=x.copy();z[:,NAMES.index('CESD')]=1
    try:fit_pair(z,y,z)
    except ValueError as exc:assert str(exc)=='RANK_DEFICIENT_DESIGN_STOP'
    else:raise AssertionError('RANK_GUARD_MISSING')
    checks.append('rank_deficiency_stops')
    # Train-only imputation must ignore extreme evaluation values.
    evaluation=x.copy();evaluation[:,0]=1e8
    for layer in ['M0-P','M1-P']:
        _,first=design(x[:100],x,layer);_,second=design(x[:100],evaluation,layer)
        assert first==second
    checks.append('imputation_depends_only_on_training')
    save_json('qa/SYNTHETIC_PACKAGE_CHECKS.json',{'status':'PASS','checks':checks,
        'raw_data_access':False,'production_analysis_recomputed':False,'coverage_certification':False})
    print('SYNTHETIC_PACKAGE_CHECKS_PASS|'+str(len(checks)))


if __name__=='__main__':main()
