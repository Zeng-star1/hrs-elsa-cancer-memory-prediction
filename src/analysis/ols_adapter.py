"""Array implementation of original train-only design and statsmodels pinv fit."""
from common import ROOT,load
import importlib.util
import numpy as np

_spec=importlib.util.spec_from_file_location('repair_kernel',ROOT/'repair_kernel.py')
kernel=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(kernel)
m=load(79)
NAMES=list(m.M1_P)

def design(train,evaluation,layer):
    train=np.asarray(train,float);evaluation=np.asarray(evaluation,float)
    cols=[];pars={}
    for name in m.CONTINUOUS_BY_LAYER[layer]+m.BINARY+['harmonized_education']:
        k=NAMES.index(name);t=train[:,k];e=evaluation[:,k]
        allowed=None if name in m.CONTINUOUS_BY_LAYER[layer] else ([1.,2.,3.] if name=='harmonized_education' else [0.,1.])
        tv=np.isfinite(t) if allowed is None else np.isin(t,allowed)
        ev=np.isfinite(e) if allowed is None else np.isin(e,allowed)
        if not tv.any():raise ValueError('NO_VALID_TRAINING_IMPUTATION_VALUES')
        if allowed is None:value=float(np.median(t[tv]))
        else:
            vals,counts=np.unique(t[tv],return_counts=True);value=float(vals[np.argmax(counts)])
        pars[name]=value;filled=np.where(ev,e,value)
        if name=='harmonized_education':cols.extend([(filled==2.).astype(float),(filled==3.).astype(float)])
        else:cols.append(filled)
    return np.column_stack([np.ones(len(evaluation)),*cols]),pars

def fit_pair(train,y,evaluation):
    predictions=[]
    for layer in ('M0-P','M1-P'):
        a,_=design(train,train,layer);b,_=design(train,evaluation,layer)
        # Same SVD and 1e-15 singular-value cutoff as statsmodels pinv_extended.
        if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('NONFINITE_OLS_DESIGN')
        u,s,vt=np.linalg.svd(a,False);cutoff=1e-15*np.max(s)
        if not np.isfinite(s).all():raise ValueError('NONFINITE_SINGULAR_VALUES')
        if np.count_nonzero(s>cutoff)!=a.shape[1]:raise ValueError('RANK_DEFICIENT_DESIGN_STOP')
        inv=np.zeros_like(s);np.divide(1.,s,out=inv,where=s>cutoff)
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            coef=(vt.T@(inv[:,None]*u.T))@y
            if not np.isfinite(coef).all():raise ValueError('NONFINITE_OLS_COEFFICIENT')
            pred=b@coef
        if not np.isfinite(pred).all():raise ValueError('NONFINITE_OLS_PREDICTION')
        predictions.append(pred)
    return tuple(predictions)

def legacy_pair(train,y,evaluation):
    import pandas as pd
    tr=pd.DataFrame(train,columns=NAMES);ev=pd.DataFrame(evaluation,columns=NAMES)
    out=[]
    for layer in ('M0-P','M1-P'):
        model,prep=m.fit_ols(layer,tr,y)
        out.append(m.predict_ols(model,prep,ev))
    return tuple(out)
