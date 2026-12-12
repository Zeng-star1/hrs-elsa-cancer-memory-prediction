"""Load only new fitted states; predict in local memory without refitting."""
from common import BRANCH,load,sha
import numpy as np
import joblib,json

def locked_models():
    m=load(79);out={}
    ext=load(90)
    for family in ('ElasticNet','XGBoost'):
        manifest=json.loads((BRANCH/f'qa/{family}_COMPLETE.json').read_text(encoding='utf-8'))
        for entry in manifest['artifacts']:
            if sha(BRANCH/'models'/entry['path'])!=entry['sha256']:raise RuntimeError('NEW_MODEL_HASH_DRIFT')
    for entry in json.loads((BRANCH/'models/OLS_MODEL_LOCK.json').read_text(encoding='utf-8')):
        if sha(BRANCH/'models'/entry['artifact'])!=entry['sha256']:raise RuntimeError('OLS_MODEL_HASH_DRIFT')
    for role,(family,layer) in ext.ROLE_INFO.items():
        if family=='OLS':
            meta=json.loads((BRANCH/f'models/OLS_{layer}.json').read_text(encoding='utf-8'))
            prep=m.DesignPreprocessor(layer);prep.parameters=meta['imputation_parameters'];prep.fitted=True
            out[role]={'model':np.array(meta['coefficients']), 'preprocessor':prep,'metadata':meta}
        else:out[role]=joblib.load(BRANCH/f'models/{family}_{layer}.joblib')
        item=out[role];meta=item['metadata'];columns=list(m.FEATURES_BY_LAYER[layer])
        if meta['family']!=family or meta['layer']!=layer or meta['training_N']!=961 or meta['predictors']!=columns:
            raise RuntimeError('NEW_MODEL_METADATA_CONTRACT_DRIFT')
        if family=='OLS':
            if meta['coefficient_order']!=['intercept',*item['preprocessor'].feature_names] or len(meta['coefficients'])!=len(item['preprocessor'].feature_names)+1:
                raise RuntimeError('OLS_COEFFICIENT_ORDER_DRIFT')
        elif family=='ElasticNet':
            if list(item['model'].feature_names_in_)!=columns:raise RuntimeError('EN_FEATURE_ORDER_DRIFT')
        elif meta['feature_names']!=item['preprocessor'].feature_names or item['model'].n_features_in_!=len(meta['feature_names']):
            raise RuntimeError('XGB_FEATURE_ORDER_DRIFT')
    frozen=out['A1']['metadata']['imputation_parameters']
    for role in ('A0','A1','C0','C1'):
        prep=out[role]['preprocessor']
        for name,value in prep.parameters.items():
            if not np.isclose(value,frozen[name],rtol=1e-12,atol=1e-12):raise RuntimeError('CROSS_MODEL_IMPUTATION_DRIFT')
    return out

def predict(models,X):
    out={}
    for role,item in models.items():
        family,layer=load(90).ROLE_INFO[role];columns=load(79).FEATURES_BY_LAYER[layer]
        prep=item['preprocessor'];a=X[columns] if prep is None else prep.transform(X[columns])
        p=np.column_stack([np.ones(len(a)),a])@item['model'] if family=='OLS' else item['model'].predict(a)
        out[role]=np.asarray(p,float)
        if not np.isfinite(out[role]).all():raise RuntimeError('NONFINITE_LOCKED_PREDICTION')
    return out
