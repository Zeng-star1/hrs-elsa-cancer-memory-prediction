"""Construct E3 analysis matrices in memory using the original coding."""
import inspect, re
import numpy as np
import pandas as pd

def newer(function, replacements):
    source=inspect.getsource(function)
    for old,new in replacements:
        assert source.count(old)==1,old
        source=source.replace(old,new)
    context=dict(function.__globals__)
    exec(compile(source,inspect.getfile(function),'exec'),context)
    return context[function.__name__]

def expanded(engine,cohort):
    base=engine.construct(cohort)
    p0,arm=engine.load(26),engine.load(46)
    source=base['res'];info=source['info']
    lower=[('.ge(2)', '.ge(1)')]
    nearest_only=newer(arm.derive_trajectory_features,lower+[('if len(points) >= 2:', 'if False:')])
    if cohort=='HRS':
        eligible=info.event_wave.notna() & info.age_ge_65 & info.pre_cancer_direct_memory_N.ge(1) & info.l_memory_available
        observed=eligible & info.next_direct_memory & info.decline_change.notna()
        builder=engine.load(78)
        edu=arm.resolve_hrs_education(p0,engine.RAW,source)
        srh,available=builder.hrs_self_rated_health(p0,arm,source)
        assert edu['gate'] and available
        near,unused=nearest_only(p0,source)
        pred=builder.predictor_series(p0,source,edu['education'],srh,near,unused)
        cols=builder.M1_P[:-1]
        X=pd.DataFrame({n: pd.to_numeric(pred[n].loc[observed],errors='coerce').to_numpy() for n in cols})
    else:
        ext=engine.load(90)
        evaluator=newer(ext.build_elsa_dataset,lower)
        from types import SimpleNamespace
        mapping=SimpleNamespace(**{k:v for k,v in vars(arm).items() if k!='derive_trajectory_features'},derive_trajectory_features=nearest_only)
        result=evaluator(engine.ROOT,engine.RAW,p0,mapping)
        eligible=result['eligible']
        observed=eligible & info.next_direct_memory & info.decline_change.notna()
        X=result['X'].drop(columns=['pre_cancer_memory_slope'])
    y=info.loc[observed,'next_memory'].to_numpy(float)
    original=base['observed'].loc[observed].to_numpy(bool)
    assert int(original.sum())==len(base['y'])
    np.testing.assert_allclose(y[original],base['y'])
    np.testing.assert_allclose(X.loc[original].to_numpy(),base['X'].iloc[:,:-1].to_numpy(),equal_nan=True)
    assert X['nearest_pre_cancer_memory'].notna().all()
    assert len(y)=={'HRS':1140,'ELSA':527}[cohort]
    return dict(X=X,y=y,new=~original)

def characteristics(data,cohort):
    result=[]
    for group,mask in [('original',~data['new']),('added_one_record',data['new'])]:
        X=data['X'].loc[mask]
        for name in X:
            value=X[name].dropna()
            row=dict(cohort=cohort,group=group,feature=name,N=len(X),missing_N=len(X)-len(value),
                     mean=value.mean(),sd=value.std(),education_low_N='',education_mid_N='',education_high_N='')
            if name=='harmonized_education':
                row.update(mean='',sd='',education_low_N=(value==1).sum(),education_mid_N=(value==2).sum(),education_high_N=(value==3).sum())
            result.append(row)
    return result

if __name__=='__main__':
    from audit import get_engine,write_csv
    engine=get_engine()
    write_csv('E3_observed_characteristics.csv',[r for cohort in ('HRS','ELSA') for r in characteristics(expanded(engine,cohort),cohort)])
    print('Expanded cohort membership and predictor definitions reconciled.',flush=True)
