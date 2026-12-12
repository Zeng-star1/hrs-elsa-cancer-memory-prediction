"""Audit history record coverage without fitting models."""
import csv,json
from audit import OUT,FROZEN,get_engine,write_csv,digest
import numpy as np
import pandas as pd

def main():
    saved=json.loads((OUT/'e0_locked_external_metrics.json').read_text())
    frozen=pd.read_csv(FROZEN/'results/CONTINUOUS_ELSA_EXTERNAL.csv')
    for role,metrics in saved.items():
        for metric,value in metrics.items():
            reference=frozen.loc[(frozen.model_role==role)&(frozen.metric==metric),'point_estimate'].item()
            assert np.isclose(reference,value,atol=1e-10,rtol=1e-10),(role,metric)
    engine=get_engine()
    counts=[]; timing=[]
    for cohort in ('HRS','ELSA'):
        data=engine.construct(cohort)
        res=data['res']; info=res['info']; p0=engine.load(26); arm=engine.load(46)
        years,months=arm.build_dates(p0,res)
        base=info.event_wave.notna() & info.age_ge_65 & info.l_memory_available
        observed=base & info.next_direct_memory & info.decline_change.notna()
        items=[]
        for idx in info.index[base]:
            landmark=int(info.event_wave.at[idx])
            points=[]
            hist=0
            zeros=0
            for w in res['waves']:
                if not res['baseline_wave']<=w<landmark:continue
                score=res['memory'][w].at[idx]
                if pd.isna(score):continue
                hist+=1;zeros+=int(score==0)
                yr,mo=years[w].at[idx],months[w].at[idx]
                if pd.notna(yr) and pd.notna(mo) and 1900<=yr<=2100 and 1<=mo<=12:
                    points.append((12*yr+mo,score))
            assert hist==info.pre_cancer_direct_memory_N.at[idx]
            year,month=years[landmark].at[idx],months[landmark].at[idx]
            lag=12*year+month-points[-1][0] if points and pd.notna(year) and pd.notna(month) and 1900<=year<=2100 and 1<=month<=12 else np.nan
            valid_slope=len({t for t,_ in points})>=2
            is_observed=bool(observed.at[idx])
            if is_observed and hist>=2:
                assert valid_slope and all(t < 12*year+month for t,_ in points) if np.isfinite(lag) else valid_slope
            span=points[-1][0]-points[0][0] if points else np.nan
            items.append((hist,len(points),zeros,lag,span,valid_slope,is_observed))
        df=pd.DataFrame(items,columns=['history','dated','zeros','lag_months','span_months','slope_available','observed'])
        for label,mask in [('no_history_gate',df.history.ge(0)),('one_or_more',df.history.ge(1)),('new_exactly_one',df.history.eq(1)),('two_or_more',df.history.ge(2))]:
            sub=df[mask]
            counts.append(dict(cohort=cohort,group=label,eligible_N=len(sub),observed_N=int(sub.observed.sum()),base_eligible_N=len(df),base_observed_N=int(df.observed.sum()),eligible_fraction=len(sub)/len(df),observed_fraction_of_base=sub.observed.sum()/df.observed.sum(),dated_history_missing_N=int(sub.dated.eq(0).sum()),zero_history_scores_N=int(sub.zeros.sum())))
            for status,frame in [('eligible',sub),('observed',sub[sub.observed])]:
                for field in ('history','dated','lag_months','span_months'):
                    x=frame[field].dropna()
                    timing.append(dict(cohort=cohort,group=label,set=status,measure=field,N=len(x),missing_N=len(frame)-len(x),minimum=x.min(),p25=x.quantile(.25),median=x.median(),p75=x.quantile(.75),maximum=x.max()))
        print(cohort,[(x['group'],x['eligible_N'],x['observed_N']) for x in counts if x['cohort']==cohort],flush=True)
    write_csv('08_ONE_HISTORY_FEASIBILITY_AND_RESULTS.csv',counts)
    write_csv('09_INFORMATION_REQUIREMENT_AUDIT.csv',timing)
    print('18 frozen external point metrics reconciled. Coverage audit complete.',flush=True)

if __name__=='__main__':
    main()
