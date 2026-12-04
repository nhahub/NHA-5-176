"""Separate validation selection from locked test metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,confusion_matrix,
                             f1_score,precision_recall_fscore_support,precision_score,recall_score)
from .constants import CLASSES

def compute_metrics(y_true,probabilities,threshold=None):
    y=np.asarray(y_true,dtype=int); p=np.asarray(probabilities,dtype=float)
    if p.ndim!=2 or p.shape[1]!=len(CLASSES) or p.shape[0]!=len(y):
        raise ValueError('Prediction matrix must be N x 7')
    pred=p.argmax(axis=1)
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=list(range(7)),zero_division=0)
    out={'accuracy':float(accuracy_score(y,pred)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
         'macro_f1':float(f1_score(y,pred,labels=list(range(7)),average='macro',zero_division=0)),
         'per_class':{cls:{'precision':float(precision[i]),'recall':float(recall[i]),
                           'f1':float(f1[i]),'support':int(support[i])} for i,cls in enumerate(CLASSES)},
         'confusion_matrix':confusion_matrix(y,pred,labels=list(range(7))).tolist()}
    if threshold is not None:
        alerts=(p[:,CLASSES.index('mel')]>=threshold).astype(int)
        binary=(y==CLASSES.index('mel')).astype(int)
        out['mel_alert']={'threshold':float(threshold),'precision':float(precision_score(binary,alerts,zero_division=0)),
                          'recall':float(recall_score(binary,alerts,zero_division=0)),
                          'n_alerts':int(alerts.sum())}
    return out

def select_mel_threshold(y_true,probabilities,precision_floor=.4,recall_target=.8):
    """VALIDATION ONLY. Choose highest recall among thresholds meeting precision floor;
    ties prefer greater precision. Clearly report if joint target is unmet.
    """
    y=(np.asarray(y_true)==CLASSES.index('mel')).astype(int)
    scores=np.asarray(probabilities)[:,CLASSES.index('mel')]
    candidates=np.unique(np.concatenate(([0.,1.],scores)))
    records=[]
    for t in candidates:
        pred=(scores>=t).astype(int)
        pr=precision_score(y,pred,zero_division=0)
        rc=recall_score(y,pred,zero_division=0)
        records.append((float(t),float(pr),float(rc)))
    eligible=[row for row in records if row[1]>=precision_floor]
    if not eligible:
        return {'threshold':None,'target_met':False,'reason':'No validation threshold meets precision floor', 'precision':None,'recall':None}
    chosen=max(eligible,key=lambda r:(r[2],r[1],r[0]))
    return {'threshold':chosen[0],'precision':chosen[1],'recall':chosen[2],
            'target_met':bool(chosen[2]>=recall_target), 'precision_floor':precision_floor,'recall_target':recall_target}

def bootstrap_recall_ci(y_true,probabilities,lesion_ids,n_boot=1000,seed=42):
    """Resample lesion IDs (clusters), not independently sampled images."""
    y=np.asarray(y_true,dtype=int); probs=np.asarray(probabilities); groups=np.asarray(lesion_ids).astype(str)
    if len(y)!=len(groups): raise ValueError('Group length mismatch')
    keys, inverse=np.unique(groups,return_inverse=True)
    indices=[np.flatnonzero(inverse==i) for i in range(len(keys))]
    rng=np.random.default_rng(seed)
    stats=np.full((n_boot,7),np.nan)
    for b in range(n_boot):
        chosen=rng.integers(0,len(keys),size=len(keys))
        ix=np.concatenate([indices[i] for i in chosen])
        yy=y[ix]; pp=probs[ix].argmax(axis=1)
        for c in range(7):
            positives=(yy==c)
            if positives.any(): stats[b,c]=float((pp[positives]==c).mean())
    return {name:{'lower':float(np.nanquantile(stats[:,i],.025)),
                  'upper':float(np.nanquantile(stats[:,i],.975))} for i,name in enumerate(CLASSES)}

def predictions_to_frame(y_true,probabilities,image_ids,lesion_ids):
    df=pd.DataFrame({'image_id':image_ids,'lesion_id':lesion_ids,'true_class':[CLASSES[i] for i in y_true]})
    for j,c in enumerate(CLASSES): df[f'p_{c}']=np.asarray(probabilities)[:,j]
    return df
