"""Exact observation-model replay for convergence and weight diagnostics."""
from common import BRANCH,RAW,construct,load,save_json,guard
import numpy as np
import pandas as pd
import inspect,warnings,json,sys,gc
from collections import Counter

def main():
    m=load(103);binary=load(102);records=[]
    old_selection=pd.read_csv(BRANCH/'results/ATTRITION_SELECTION.csv')
    old_weights=pd.read_csv(BRANCH/'results/ATTRITION_WEIGHT_DIAGNOSTICS.csv')
    for cohort in ('HRS','ELSA'):
        data=construct(cohort)
        if cohort=='HRS':selected={'cohort':cohort,'frame':data['Xall'][m.SEL_VARS],'response':data['R'],'next_outcome':data['y']}
        else:
            source=inspect.getsource(m.build_elsa_selection)
            changes=json.loads((BRANCH/'qa/ATTRITION_ADAPTER.json').read_text(encoding='utf-8'))['changes']
            for old,new in changes.items():
                if source.count(old)!=1:raise RuntimeError('SELECTION_ADAPTER_DRIFT')
                source=source.replace(old,new)
            namespace=m.__dict__.copy();exec(compile(source,'selection_convergence_replay','exec'),namespace)
            selected=namespace['build_elsa_selection']({'phase0f':load(26),'phase1arm':load(46),'elsa':data['res'],'raw_root':RAW},load(90))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');sf,fitted=m.fit_selection_model(selected,binary)
        counts=Counter(w.category.__name__ for w in caught)
        estimator=fitted['pipeline'].named_steps['model'];iterations=int(np.max(estimator.n_iter_))
        if counts.get('ConvergenceWarning',0) or iterations>=estimator.max_iter:raise RuntimeError('SELECTION_CONVERGENCE_FAILED')
        a=sf[sf.row_type.eq('coefficient')].set_index('predictor').coefficient
        b=old_selection[old_selection.cohort.eq(cohort)&old_selection.row_type.eq('coefficient')].set_index('predictor').coefficient
        np.testing.assert_allclose(a.loc[b.index],b,atol=1e-12,rtol=1e-12)
        wf,schemes=m.make_ipow(fitted['probability'],selected['response'])
        for name,w in schemes.items():
            if not np.isfinite(w).all() or not (w>0).all() or not np.isclose(w.mean(),1.,atol=1e-12):raise RuntimeError('INVALID_OBSERVATION_WEIGHTS')
            ess=w.sum()**2/np.dot(w,w)
            if not np.isfinite(ess) or not 0<ess<=len(w)+1e-9:raise RuntimeError('INVALID_ESS')
            previous=old_weights[old_weights.cohort.eq(cohort)&old_weights.weight_scheme.eq(name)].iloc[0]
            np.testing.assert_allclose([w.mean(),w.min(),w.max(),ess],[previous['mean'],previous['min'],previous['max'],previous.effective_sample_size],atol=1e-11,rtol=1e-11)
        records.append({'cohort':cohort,'N':len(selected['frame']),'iterations':iterations,'max_iter':estimator.max_iter,'warning_categories':dict(counts),'coefficient_replay_match':True,'positive_finite_normalized_weights':True,'ESS_replay_match':True})
        del data,selected,fitted;gc.collect()
    save_json('qa/SELECTION_CONVERGENCE_REPLAY.json',{'status':'CONVERGENCE_AND_WEIGHT_CHECKS_PASS','records':records,'original_hashes_unchanged':guard(),'participant_output':False,'existing_results_unchanged':True})
    print('SELECTION_QA_COMPLETE',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save_json('qa/SELECTION_QA_FAILURE.json',{'error_type':type(exc).__name__});print('SELECTION_QA_FAILED:'+type(exc).__name__,flush=True);sys.exit(1)
