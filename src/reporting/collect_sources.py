"""Locally regenerate corrected descriptive aggregates and external curve coordinates."""
from pathlib import Path
import sys,os,json,gc,hashlib
PACKAGE=Path(__file__).resolve().parents[2];OUT=Path(os.environ['HRS_ELSA_REPORT']).resolve();ROOT=PACKAGE;CORR=Path(os.environ['HRS_ELSA_ANALYSIS']).resolve();OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(PACKAGE/'src/analysis'));sys.dont_write_bytecode=True
from common import construct,load,sha,RAW,guard
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_curve,precision_recall_curve,roc_auc_score,average_precision_score
for name in ('sources','qa','figures','tables','render_temp'):(OUT/name).mkdir(exist_ok=True)
os.environ['TEMP']=os.environ['TMP']=str(OUT/'render_temp')

def main():
    guard()
    frozen={str(p.relative_to(CORR)):sha(p) for folder in ('models','results') for p in (CORR/folder).glob('*') if p.is_file()}
    flow=[];thresholds=[];curves=[];X={};p0=load(26)
    for cohort in ('HRS','ELSA'):
        print('AGGREGATE_SOURCE_COLLECTION='+cohort,flush=True)
        data=construct(cohort);X[cohort]=data['X'].copy();info=data['res']['info']
        keys,_=p0.read_eol_death_keys(RAW,cohort)
        flow.extend(p0.attrition_rows(data['res'],keys))
        delta=data['delta_memory'];memory=info.loc[data['observed'],'memory_at_L'].to_numpy(float)
        thresholds.append({'cohort':cohort,'N':len(delta),'ELSA_threshold':-1.61384,'HRS_threshold':-1.59915,'memory_at_L_noninteger_N':int((memory!=np.round(memory)).sum()),'next_wave_memory_noninteger_N':int((data['y']!=np.round(data['y'])).sum()),'delta_min':float(delta.min()),'delta_max':float(delta.max()),'delta_noninteger_N':int((delta!=np.round(delta)).sum()),'ELSA_event_N':int((delta<=-1.61384).sum()),'HRS_event_N':int((delta<=-1.59915).sum()),'event_label_mismatch_N':int(((delta<=-1.61384)!=(delta<=-1.59915)).sum()),'endpoint_equivalent':True})
        if cohort=='ELSA':
            binary=load(102);manifest=json.loads((CORR/'models/BINARY_MODEL_LOCK.json').read_text(encoding='utf-8'))
            perf=pd.read_csv(CORR/'results/BINARY_ELSA_EXTERNAL.csv')
            for entry in manifest:
                path=CORR/'models'/entry['artifact']
                if sha(path)!=entry['sha256']:raise RuntimeError('BINARY_MODEL_HASH_DRIFT')
                fitted=joblib.load(path);prob=binary.predict_model(fitted,fitted['family'],fitted['layer'],data['X'])
                for metric,value in [('AUROC',roc_auc_score(data['event'],prob)),('AUPRC',average_precision_score(data['event'],prob))]:
                    old=perf[perf.model_role.eq(entry['role'])&perf.metric.eq(metric)].point_estimate.iloc[0]
                    np.testing.assert_allclose(value,old,atol=1e-12,rtol=0)
                fpr,tpr,_=roc_curve(data['event'],prob);precision,recall,_=precision_recall_curve(data['event'],prob)
                for kind,xx,yy in [('ROC',fpr,tpr),('PR',recall,precision)]:
                    curves.extend({'cohort':cohort,'model_role':entry['role'],'model_family':entry['family'],'model_layer':entry['layer'],'curve':kind,'x':float(a),'y':float(b),'N':len(prob),'event_N':int(data['event'].sum())} for a,b in zip(xx,yy))
        del data,info,keys;gc.collect()
    flow=pd.DataFrame(flow)
    for cohort in ('HRS','ELSA'):
        group=flow[flow.cohort.eq(cohort)]
        if group.loc[~group.metric.eq('M1_evaluable'),'N'].sum()!=group.loc[group.metric.eq('M1_evaluable'),'N'].iloc[0]:raise RuntimeError('FLOW_PARTITION_MISMATCH')
    flow.to_csv(OUT/'sources/COHORT_OBSERVATION.csv',index=False)
    load(90).transportability_outputs(X['HRS'],X['ELSA']).to_csv(OUT/'sources/CHARACTERISTICS.csv',index=False)
    pd.DataFrame(thresholds).to_csv(OUT/'sources/THRESHOLD_EQUIVALENCE.csv',index=False)
    pd.DataFrame(curves).to_csv(OUT/'sources/EXTERNAL_BINARY_CURVES.csv',index=False)
    if not all(sha(CORR/p)==h for p,h in frozen.items()):raise RuntimeError('CORRECTIVE_PACKAGE_CHANGED')
    (OUT/'qa/SOURCE_COLLECTION.json').write_text(json.dumps({'status':'PASS','corrective_artifacts_unchanged':len(frozen),'model_refit':False,'local_new_locked_binary_prediction_for_display':True,'AUROC_average_precision_match_corrected_results':True,'participant_output':False,'threshold_probabilities_exported':False,'curve_output':'aggregate ROC and PR axes coordinates only','mortality_support':'original source26 categories; no timing readjudication'},indent=2),encoding='utf-8')
    print('DISPLAY_SOURCE_COLLECTION_COMPLETE',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        (OUT/'qa/SOURCE_COLLECTION_FAILURE.json').write_text(json.dumps({'error_type':type(exc).__name__}),encoding='utf-8');print('SOURCE_COLLECTION_FAILED:'+type(exc).__name__,flush=True);sys.exit(1)
