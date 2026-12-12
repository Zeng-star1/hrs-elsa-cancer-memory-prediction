import os, sys, csv, hashlib, json, types
from pathlib import Path
sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
FROZEN = ROOT/'CORRECTIVE_REANALYSIS_20261012'
SUB = ROOT/'SUBMISSION_PACKAGE_V8_20261115/submission'
RAW = ROOT.parent/'0正式启动/原始数据'
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def write_csv(name, rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def inventory():
    paths={SUB/'manuscript_HRS_ELSA.docx',SUB/'Supplementary_Material.docx',SUB/'Input_file_inventory.csv', SUB/'Source_variable_mapping.csv'}
    for folder in ('models','results'):
        paths.update(p for p in (FROZEN/folder).glob('*') if p.is_file())
    paths.update(FROZEN.glob('*.py'))
    paths.update(p for p in ROOT.glob('*.py'))
    with (SUB/'Input_file_inventory.csv').open(encoding='utf-8-sig') as f:
        raw={RAW/r['relative_path']:r['sha256'] for r in csv.DictReader(f)}
    rows=[]
    for p in sorted(paths|set(raw)):
        got=digest(p) if p.is_file() else ''
        rows.append(dict(path=str(p),sha256=got,status='PASS' if got and (p not in raw or got==raw[p]) else 'MISSING_OR_DRIFT'))
    return rows
def get_engine():
    p=FROZEN/'common.py'
    source=p.read_text(encoding='utf-8-sig')
    start=source.index("for folder in ['qa'")
    end=source.index('EXPECTED=',start)
    source=source[:start]+source[end:]
    module=types.ModuleType('common')
    module.__file__=str(p)
    sys.modules['common']=module
    exec(compile(source,str(p),'exec'),module.__dict__)
    sys.path.insert(0,str(FROZEN))
    return module
def main():
    rows=inventory()
    write_csv('02_SOURCE_INVENTORY.csv',rows)
    assert all(r['status']=='PASS' for r in rows),'SOURCE_MISSING_OR_DRIFT'
    from docx import Document
    import numpy as np
    import pandas as pd
    doc=Document(SUB/'manuscript_HRS_ELSA.docx')
    body=' '.join(x.text for x in doc.paragraphs)
    assert all(x in body for x in ('961','445','1,349','643'))
    engine=get_engine()
    checks=[]
    for cohort,n,e in [('HRS',961,335),('ELSA',445,161)]:
        data=engine.construct(cohort)
        r=engine.report_data(cohort,data)
        print(cohort,r['eligible_N'],r['observed_N'],flush=True)
        X,y=data['X'],data['y']
        assert r['observed_N']==n and r['event_N']==e and r['threshold_label_mismatch_N']==0
        assert np.all((y>=0)&(y<=20)&(y%1==0))
        assert X.iloc[:,-2:].notna().all().all()
        assert X['memory_at_L'].between(0,20).all()
        checks.extend(dict(cohort=cohort,check=k,value=json.dumps(v,ensure_ascii=False)) for k,v in r.items())
        if cohort=='ELSA':
            from continuous_predictions import locked_models,predict
            frozen=pd.read_csv(FROZEN/'results/CONTINUOUS_ELSA_EXTERNAL.csv')
            print('Frozen columns:',frozen.columns.tolist(),flush=True)
            metrics={}
            for role,p in predict(locked_models(),X).items():
                err=y-p
                metrics[role]={'RMSE':float(np.sqrt(np.mean(err**2))),'MAE':float(np.mean(abs(err))),'R2':float(1-np.sum(err**2)/np.sum((y-y.mean())**2))}
            (OUT/'e0_locked_external_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    write_csv('03_ORIGINAL_ANALYSIS_RECONCILIATION.csv',checks)
    assert rows==inventory(),'ORIGINAL_SOURCE_CHANGED'
    print('E0 reconstruction and before/after source hashes verified',flush=True)
if __name__=='__main__':
    main()
