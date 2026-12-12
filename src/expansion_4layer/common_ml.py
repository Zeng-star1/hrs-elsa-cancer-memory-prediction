"""Four-layer nested-CV robustness calculations with HRS-only selection."""
import os, sys
from audit import get_engine,OUT,write_csv,digest
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd

def run(family):
    assert family in ('ElasticNet','XGBoost')
    assert digest(OUT/'04_INCREMENTAL_INFORMATION_SAP.md') in (OUT/'05_SAP_LOCK_AND_DEVIATION_LOG.md').read_text(encoding='utf-8')
    engine=get_engine()
    m,selection=engine.load(79),engine.load(80)
    a=engine.construct('HRS')
    X,y=a['X'],a['y']
    keys=('M0-P','M1-P')
    original_features=m.FEATURES_BY_LAYER.copy()
    original_cont=m.CONTINUOUS_BY_LAYER.copy()
    finish=[]
    results={}
    splits=m.outer_splits(len(y))
    run_cv=m.run_en if family=='ElasticNet' else m.run_xgb
    original_design=m.DesignPreprocessor
    original_en=m.make_en_preprocessor
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    class MemoryOnlyDesign:
        def __init__(self,layer):
            self.feature_names=['memory_at_L']
        def fit(self,frame):
            self.median=float(frame['memory_at_L'].median())
            return self
        def transform(self,frame):
            return frame[['memory_at_L']].fillna(self.median).to_numpy(float)
        def fit_transform(self,frame):
            return self.fit(frame).transform(frame)

    for original in (True,False):
        if not original:
            m.FEATURES_BY_LAYER={keys[0]:['memory_at_L'],keys[1]:original_features[keys[1]][:-1]}
            m.CONTINUOUS_BY_LAYER={keys[0]:['memory_at_L'],keys[1]:original_cont[keys[1]][:-1]}
            m.DesignPreprocessor=lambda layer: MemoryOnlyDesign(layer) if layer==keys[0] else original_design(layer)
            m.make_en_preprocessor=lambda layer: ColumnTransformer([('continuous',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),['memory_at_L'])],verbose_feature_names_out=False) if layer==keys[0] else original_en(layer)
        result=run_cv(X,y,splits)
        assert not any(result['outer_failures'].values()) and all(result['stable'].values())
        table=pd.DataFrame(result['rows'])
        for layer,level in zip(keys,(1,3) if original else (0,2)):
            results[level]=result['oof'][layer]
            cols=m.FEATURES_BY_LAYER[layer]
            chosen=table[(table.record_type=='outer_fold')&(table.model_layer==layer)]
            if family=='ElasticNet':
                mix,ratio,_=selection.choose_en(chosen)
                pre=m.make_en_preprocessor(layer)
                maximum=m.lambda_max_from_transformed(np.asarray(pre.fit_transform(X[cols],y),float),y)
                estimator=m.make_en_pipeline(layer,mix,maximum*ratio,m.PHASE2A_CV_SEED)
                estimator.fit(X[cols],y)
                finish.append((level,cols,None,estimator))
            else:
                params,_=selection.choose_xgb(chosen)
                pre=m.DesignPreprocessor(layer)
                estimator=m.xgb_candidate(params,early_stopping=False,seed=m.PHASE2A_CV_SEED)
                estimator.fit(pre.fit_transform(X[cols]),y,verbose=False)
                finish.append((level,cols,pre,estimator))
        print(family,'HRS nested CV completed', 'L1/L3' if original else 'L0/L2',flush=True)
    m.FEATURES_BY_LAYER=original_features
    m.CONTINUOUS_BY_LAYER=original_cont
    m.DesignPreprocessor=original_design
    m.make_en_preprocessor=original_en
    from ols_adapter import kernel
    b=engine.construct('ELSA')
    external={}
    for level,cols,prep,estimator in finish:
        frame=b['X'][cols]
        external[level]=estimator.predict(frame if prep is None else prep.transform(frame))
    from continuous_predictions import locked_models,predict
    frozen=locked_models()
    roles=('B0','B1') if family=='ElasticNet' else ('C0','C1')
    reference=predict({k:frozen[k] for k in roles},b['X'])
    for level,role in zip((1,3),roles):
        np.testing.assert_allclose(external[level],reference[role],rtol=1e-9,atol=1e-9)
    for label,outcome,pred,count,seed in [('HRS',y,results,1000,20261013+(10 if family=='ElasticNet' else 20)),('ELSA',b['y'],external,2000,20261011)]:
        points=np.array([kernel.metrics(outcome,pred[i]) for i in range(4)])
        draws=np.array([[kernel.metrics(outcome[ix],pred[i][ix]) for i in range(4)] for ix in np.random.default_rng(seed).integers(0,len(outcome),(count,len(outcome)))])
        output=[]
        for a,b in ((0,1),(1,2),(2,3),(1,3)):
            low,high=np.quantile(draws[:,b]-draws[:,a],[.025,.975],axis=0)
            for k,metric in enumerate(kernel.METRICS):
                output.append(dict(cohort=label,family=family,contrast=f'L{b}-L{a}',metric=metric,base=points[a,k],expanded=points[b,k],difference=points[b,k]-points[a,k],lower=low[k],upper=high[k]))
        write_csv(f'{family}_{label}_paired.csv',output)

if __name__=='__main__':
    run(sys.argv[1])
