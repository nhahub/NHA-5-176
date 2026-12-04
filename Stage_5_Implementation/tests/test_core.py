import io
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from dermavision.constants import CLASSES
from dermavision.data import audit_splits,create_group_splits
from dermavision.evaluation import compute_metrics,select_mel_threshold,bootstrap_recall_ci
from dermavision.uploads import decode_upload

def synthetic():
    rows=[]
    for ci,c in enumerate(CLASSES):
        for group in range(40):
            for repeat in range(2 if group%10==0 else 1):
                rows.append({'image_id':f'{c}_{group}_{repeat}','lesion_id':f'{c}_{group}','dx':c})
    return pd.DataFrame(rows)

def test_group_splits():
    meta=synthetic()
    a,_=create_group_splits(meta,seed=42,n_candidates=2)
    b,_=create_group_splits(meta,seed=42,n_candidates=2)
    assert a.equals(b)
    report=audit_splits(a)
    assert sum(report['images'].values())==len(meta)

def test_leakage_rejected():
    meta=synthetic(); splits,_=create_group_splits(meta,seed=42,n_candidates=1)
    lesion=splits[splits.partition=='train'].lesion_id.iloc[0]
    ids=splits.index[splits.lesion_id==lesion].tolist()
    splits.loc[ids[0],'partition']='test'
    with pytest.raises(ValueError,match='leakage'):audit_splits(splits)

def test_metrics_and_ci():
    y=np.array(list(range(7))*3)
    p=np.eye(7)[y]*.9+.1/7
    result=compute_metrics(y,p)
    assert result['balanced_accuracy']==1.0
    ci=bootstrap_recall_ci(y,p,[f'{i}' for i in range(len(y))],n_boot=100,seed=4)
    assert all(v['lower']==1 for v in ci.values())

def test_threshold_selection():
    y=np.array([4,4,4,5,5,5]); p=np.zeros((6,7))
    p[:,4]=[.9,.8,.7,.6,.2,.1]
    result=select_mel_threshold(y,p)
    assert result['target_met'] and result['precision']>=.4 and result['recall']>=.8

def test_png_validation():
    image=Image.new('RGB',(32,32),(100,20,20));buf=io.BytesIO();image.save(buf,format='PNG')
    assert decode_upload(buf.getvalue(),'x.png').size==(32,32)
    with pytest.raises(ValueError):decode_upload(b'invalid','x.png')
    with pytest.raises(ValueError):decode_upload(buf.getvalue(),'x.exe')
