"""Recompute paired intervals from aggregate draws and verify source hashes."""
import csv,json
import numpy as np
from audit import OUT, inventory

def verify(path, draws_path):
    data=json.loads(draws_path.read_text())
    draws=np.asarray(data['outer'])
    point=np.asarray(data['point'])
    assert draws.shape==(2000,len(point),5)
    assert np.isfinite(draws).all()
    with path.open(encoding='utf-8-sig') as handle:
        for line in csv.DictReader(handle):
            if line['family']!='OLS' or (path.name.startswith('E3') and line['cohort'] not in draws_path.name):continue
            b,a=map(int,line['contrast'].replace('L','').split('-'))
            k=('RMSE','MAE','R2','CITL','calibration_slope').index(line['metric'])
            ci=np.percentile(draws[:,b,k]-draws[:,a,k],[2.5,97.5])
            np.testing.assert_allclose([float(line['difference']),float(line['lower']),float(line['upper'])],
                                      [point[b,k]-point[a,k],*ci],atol=1e-12)

if __name__=='__main__':
    checks=[]
    for rows, draws in [('06_COMMON_SAMPLE_INCREMENTAL_RESULTS.csv','common_ols_aggregate.json'),('07_EXTERNAL_PAIRED_INCREMENTAL_RESULTS.csv','external_ols_aggregate.json'),('E3_PAIRED_RESULTS.csv','E3_HRS_ols_aggregate.json'),('E3_PAIRED_RESULTS.csv','E3_ELSA_ols_aggregate.json')]:
        if (OUT/rows).is_file() and (OUT/draws).is_file():
            verify(OUT/rows,OUT/draws);checks.append(draws)
    with (OUT/'02_SOURCE_INVENTORY.csv').open(encoding='utf-8-sig') as f:
        original=list(csv.DictReader(f))
    assert original==inventory()
    print('Source inventory unchanged. Independent checks on completed OLS sets:',checks)
