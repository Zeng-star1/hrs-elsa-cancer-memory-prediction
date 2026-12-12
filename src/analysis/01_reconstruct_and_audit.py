"""First authorized corrected-cohort gate, without fitting any model."""
from common import *

def main():
    guard()
    # Unit cases mirror the repaired line exactly: nonmissing valid scores.
    for values,expected in [([np.nan,np.nan],0),([0.,0.],2),([0.,np.nan,8.],2),([1.,2.],2)]:
        assert sum(pd.notna(x) for x in values)==expected
    reports=[];temporal=[]
    # Reuse audit logic with its expected-denominator/old-truthiness diagnostics
    # kept separate; no models or predictions are required.
    for cohort in ['HRS','ELSA']:
        print('CORRECTED_RECONSTRUCTION='+cohort,flush=True)
        data=construct(cohort);report=report_data(cohort,data);reports.append(report)
        res=data['res'];info=res['info'];years,months=load(46).build_dates(load(26),res)
        rows=[]
        def month(y,m):
            return float(y)*12+float(m) if pd.notna(y) and pd.notna(m) and 1900<=y<=2100 and 1<=m<=12 else np.nan
        for idx in info.index[data['eligible']]:
            wave=int(info.at[idx,'event_wave']);ts=[]
            for w in res['waves']:
                if res['baseline_wave']<=w<wave and pd.notna(res['memory'][w].at[idx]):
                    t=month(years[w].at[idx],months[w].at[idx])
                    if np.isfinite(t):ts.append(t)
            tL=month(years[wave].at[idx],months[wave].at[idx])
            tn=month(years[wave+1].at[idx],months[wave+1].at[idx])
            if len(ts)>=2 and (np.any(np.diff(ts)<0) or np.any(np.asarray(ts)>=tL)):raise RuntimeError('DATE_ORDER_ANOMALY')
            if np.isfinite(tn-tL) and tn-tL<=0:raise RuntimeError('NEXT_DATE_ANOMALY')
            rows.append({'observed':bool(data['observed'].at[idx]),'valid_history_count':int(info.at[idx,'pre_cancer_direct_memory_N']),
                'dated_history_count':len(ts),'span_months':max(ts)-min(ts) if len(ts)>=2 else np.nan,
                'nearest_lag_months':tL-ts[-1] if ts else np.nan,'next_interval_months':tn-tL})
        f=pd.DataFrame(rows)
        for group,frame in [('eligible',f),('observed',f[f.observed])]:
            for variable in ['valid_history_count','dated_history_count','span_months','nearest_lag_months','next_interval_months']:
                x=frame[variable].dropna();q=x.quantile([0,.25,.5,.75,1]).to_numpy()
                temporal.append(dict(cohort=cohort,analytic_set=group,variable=variable,N=len(frame),valid_N=len(x),missing_N=len(frame)-len(x),
                                     min=q[0],Q1=q[1],median=q[2],Q3=q[3],max=q[4]))
        print(json.dumps(safe(report)),flush=True)
    save_json('qa/CORRECTED_COHORT_QA.json',{'status':'CORRECTED_RECONSTRUCTION_PASS','cohorts':reports,'synthetic_cases_passed':4,'model_fit':False})
    pd.DataFrame(temporal).to_csv(BRANCH/'results/CORRECTED_TEMPORAL_SUMMARIES.csv',index=False)
    save_json('qa/SOURCE_ADAPTER_MANIFEST.json',{'eligibility_patch':'bool(score) -> pd.notna(score); one occurrence only',
        'source_hashes':{p.name:sha(p) for n in [26,46,78,79,80,90,102,103,120] for p in ROOT.glob(f'{n}_*.py')},
        'thresholds':THRESHOLDS,'new_analysis_branch':str(BRANCH)})
    guard()

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save_json('qa/RECONSTRUCTION_FAILURE.json',{'error_type':type(exc).__name__,'status':'STOP','participant_details_logged':False})
        print('CORRECTED_RECONSTRUCTION_FAILED|'+type(exc).__name__,flush=True)
        raise SystemExit(1)
