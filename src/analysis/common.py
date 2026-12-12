"""Source-preserving corrected-cohort adapter; only aggregate outputs on disk."""
from __future__ import annotations
import os,sys,json,hashlib,types
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd

PACKAGE=Path(__file__).resolve().parents[2]
ROOT=PACKAGE/'src/legacy'
BRANCH=Path(os.environ['HRS_ELSA_ANALYSIS']).resolve()
BRANCH.mkdir(parents=True,exist_ok=True)
RAW=Path(os.environ.get('HRS_ELSA_RAW','__RAW_NOT_CONFIGURED__')).resolve()
for folder in ['qa','models','results','logs','checkpoints','temp']:
    (BRANCH/folder).mkdir(exist_ok=True)
os.environ['TEMP']=os.environ['TMP']=str(BRANCH/'temp')
EXPECTED={'HRS':(1349,961),'ELSA':(643,445)}
THRESHOLDS={'HRS':-1.59915,'ELSA':-1.61384}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def safe(value):
    if isinstance(value,dict):return {str(k):safe(v) for k,v in value.items()}
    if isinstance(value,(tuple,list,np.ndarray)):return [safe(x) for x in value]
    if isinstance(value,(np.integer,)):return int(value)
    if isinstance(value,(np.bool_,)):return bool(value)
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    if isinstance(value,Path):return str(value)
    return value

def save_json(relative,payload):
    path=BRANCH/relative
    if not path.resolve().is_relative_to(BRANCH.resolve()):raise RuntimeError('OUTPUT_PATH_ESCAPE')
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(safe(payload),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def guard():
    manifest=json.loads((PACKAGE/'provenance/source_manifest.json').read_text(encoding='utf-8'))
    rows=[{'path':r['destination'],'unchanged':sha(PACKAGE/r['destination'])==r['packaged_sha256']} for r in manifest if r['destination'].endswith('.py')]
    pd.DataFrame(rows).to_csv(BRANCH/'qa/ORIGINAL_HASH_GUARD.csv',index=False)
    if not all(r['unchanged'] for r in rows):raise RuntimeError('ORIGINAL_SOURCE_DRIFT')
    return len(rows)

def load(number):
    name=f'corrective_legacy{number}'
    if name in sys.modules:return sys.modules[name]
    paths=list(ROOT.glob(f'{number}_*.py'))
    if len(paths)!=1:raise RuntimeError('AMBIGUOUS_SOURCE_MODULE')
    path=paths[0];text=path.read_text(encoding='utf-8-sig')
    if number==26:
        old='pre_count.at[idx] = sum(bool(memory[w].at[idx]) for w in candidates)'
        new='pre_count.at[idx] = sum(pd.notna(memory[w].at[idx]) for w in candidates)'
        if text.count(old)!=1:raise RuntimeError('ELIGIBILITY_PATCH_TARGET_DRIFT')
        text=text.replace(old,new)
    module=types.ModuleType(name);module.__file__=str(path);sys.modules[name]=module
    exec(compile(text,str(path),'exec'),module.__dict__)
    return module

def construct(cohort):
    p0,arm=load(26),load(46)
    if cohort=='HRS':
        dates=p0.read_hrs_cancer_dates(RAW,list(range(2004,2020,2)))
        memory=p0.read_hrs_core_memory(RAW,[2016,2018,2020])
        res=p0.prepare_cohort(RAW,'HRS',memory,dates,{}, {})
        builder=load(78)
        edu=arm.resolve_hrs_education(p0,RAW,res)
        if not edu['gate']:raise RuntimeError('EDUCATION_GATE_FAILED')
        srh,available=builder.hrs_self_rated_health(p0,arm,res)
        if not available:raise RuntimeError('SRH_GATE_FAILED')
        nearest,slope=arm.derive_trajectory_features(p0,res)
        pred=builder.predictor_series(p0,res,edu['education'],srh,nearest,slope)
        info=res['info']
        eligible=info.event_wave.notna() & info.age_ge_65 & info.pre_cancer_direct_memory_N.ge(2) & info.l_memory_available
        observed=eligible & info.next_direct_memory & info.decline_change.notna()
        Xall=pd.DataFrame({n:pd.to_numeric(pred[n].loc[eligible],errors='coerce').to_numpy() for n in builder.M1_P})
        X=pd.DataFrame({n:pd.to_numeric(pred[n].loc[observed],errors='coerce').to_numpy() for n in builder.M1_P})
        y=info.loc[observed,'next_memory'].to_numpy(float)
        data={'X':X,'y':y,'Xall':Xall,'R':observed.loc[eligible].to_numpy(int),'res':res,'observed':observed,'eligible':eligible}
    else:
        ext=load(90)
        data=ext.build_elsa_dataset(ROOT,RAW,p0,arm)
        res=data['elsa'];info=res['info'];eligible=data['eligible']
        observed=eligible & info.next_direct_memory & info.decline_change.notna()
        data.update({'res':res,'observed':observed,'eligible':eligible})
    info=data['res']['info']
    if (int(data['eligible'].sum()),len(data['y']))!=EXPECTED[cohort]:raise RuntimeError('CORRECTED_DENOMINATOR_DRIFT')
    change=info.loc[data['observed'],'decline_change'].to_numpy(float)
    data['delta_memory']=change;data['event']=(change<=THRESHOLDS[cohort]).astype(int)
    if not np.isfinite(data['y']).all() or not np.isfinite(change).all():raise RuntimeError('INVALID_OUTCOME')
    if not data['X'].columns.tolist()==load(79).M1_P:raise RuntimeError('PREDICTOR_ORDER_DRIFT')
    if (info.loc[data['observed'],'pre_cancer_direct_memory_N']<2).any():raise RuntimeError('HISTORY_GATE_FAILED')
    return data

def report_data(cohort,data):
    return {'cohort':cohort,'eligible_N':int(data['eligible'].sum()),'observed_N':len(data['y']),
      'event_N':int(data['event'].sum()),'fixed_threshold':THRESHOLDS[cohort],
      'M0_complete_case_N':int(data['X'][load(79).M0_P].notna().all(axis=1).sum()),
      'M1_complete_case_N':int(data['X'].notna().all(axis=1).sum()),
      'missing':data['X'].isna().sum().to_dict(),'all_delta_integer':bool(np.equal(data['delta_memory'],np.round(data['delta_memory'])).all()),
      'threshold_label_mismatch_N':int(np.sum((data['delta_memory']<=THRESHOLDS['HRS'])!=(data['delta_memory']<=THRESHOLDS['ELSA']))),
      'predictor_order':list(data['X'].columns),'participant_output':False}
