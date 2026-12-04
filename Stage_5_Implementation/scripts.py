"""Entry point for dataset prep, training, selection, frozen test and release.
Install: pip install -r requirements.txt; pip install -e .
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from dermavision.constants import CLASSES
from dermavision.data import validate_metadata,create_group_splits,save_splits,audit_splits,make_loaders
from dermavision.training import train,load_checkpoint,collect_predictions
from dermavision.evaluation import compute_metrics,select_mel_threshold,bootstrap_recall_ci,predictions_to_frame
from dermavision.release import write_release


def joined_frames(metadata_csv,manifest_csv,image_root):
    meta=validate_metadata(metadata_csv,image_root)
    split=pd.read_csv(manifest_csv)
    audit_splits(split)
    if set(split.image_id)!=set(meta.image_id): raise ValueError('Manifest does not match metadata image IDs')
    if not split.set_index('image_id')[['lesion_id','dx']].sort_index().equals(meta.set_index('image_id')[['lesion_id','dx']].sort_index()):
        raise ValueError('Manifest lesion IDs or labels differ from source metadata')
    return meta.merge(split[['image_id','partition']],on='image_id',validate='one_to_one')

def predictions_json(y,p,images,lesions,split,checkpoint):
    return {'partition':split,'checkpoint_sha256':hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            'image_id':images,'lesion_id':lesions,'y_true':y.tolist(),'probabilities':p.tolist()}

def save_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2),encoding='utf-8')

def main():
    p=argparse.ArgumentParser()
    commands=p.add_subparsers(dest='command',required=True)
    prep=commands.add_parser('prepare'); prep.add_argument('--metadata',required=True);prep.add_argument('--images',required=True)
    prep.add_argument('--out',default='data/manifests/splits.csv');prep.add_argument('--seed',type=int,default=42)
    run=commands.add_parser('train');run.add_argument('--metadata',required=True);run.add_argument('--images',required=True)
    run.add_argument('--splits',default='data/manifests/splits.csv');run.add_argument('--model',choices=['baseline','resnet50','efficientnet_b0'],required=True)
    run.add_argument('--loss',choices=['ce','weighted_ce','focal'],default='ce');run.add_argument('--batch-size',type=int,default=32)
    run.add_argument('--epochs',type=int,default=10);run.add_argument('--lr',type=float,default=.0001)
    run.add_argument('--patience',type=int,default=5);run.add_argument('--seed',type=int,default=42)
    run.add_argument('--no-pretrained',action='store_true');run.add_argument('--no-augmentation',action='store_true')
    run.add_argument('--out',required=True)
    for cmd in ('validate','test'):
        ev=commands.add_parser(cmd);ev.add_argument('--metadata',required=True);ev.add_argument('--images',required=True)
        ev.add_argument('--splits',default='data/manifests/splits.csv');ev.add_argument('--checkpoint',required=True)
        ev.add_argument('--batch-size',type=int,default=32);ev.add_argument('--out',required=True)
        if cmd=='test': ev.add_argument('--threshold-json',required=True)
    release=commands.add_parser('release');release.add_argument('--checkpoint',required=True)
    release.add_argument('--threshold-json',required=True);release.add_argument('--out',default='artifacts/release.json')
    release.add_argument('--low-confidence-threshold',type=float,default=None)
    a=p.parse_args()
    if a.command=='prepare':
        meta=validate_metadata(a.metadata,a.images)
        split,details=create_group_splits(meta,seed=a.seed)
        print(json.dumps(save_splits(split,a.out,details),indent=2));return
    if a.command=='release':
        print(json.dumps(write_release(a.checkpoint,a.threshold_json,a.out,a.low_confidence_threshold),indent=2));return
    df=joined_frames(a.metadata,a.splits,a.images)
    if a.command=='train':
        cfg={'model':a.model,'loss':a.loss,'batch_size':a.batch_size,'epochs':a.epochs,
             'lr':a.lr,'patience':a.patience,'seed':a.seed,'image_size':224,
             'pretrained':not a.no_pretrained,'augmentation':not a.no_augmentation}
        loader=make_loaders(df,batch_size=a.batch_size,augmentation=cfg['augmentation'])
        counts=df[df.partition=='train'].dx.value_counts().to_dict()
        print(f'Best checkpoint: {train(cfg,loader,counts,a.out)}');return
    split='val' if a.command=='validate' else 'test'
    output=Path(a.out);output.mkdir(parents=True,exist_ok=True)
    if split=='test' and (output/'test_metrics.json').exists():
        raise RuntimeError('Locked test metrics already exist at this output. Do not repeatedly run test to tune.')
    loader=make_loaders(df,batch_size=a.batch_size,augmentation=False)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model,ck=load_checkpoint(a.checkpoint,device)
    y,prob,images,groups=collect_predictions(model,loader[split],device)
    threshold=None
    if split=='val':
        selected=select_mel_threshold(y,prob)
        selected['low_confidence_threshold']=float(np.quantile(prob.max(axis=1),.10))
        selected['low_confidence_method']='10th percentile of validation maximum softmax score; uncertainty flag only, NOT OOD validation'
        save_json(output/'mel_threshold.json',selected)
        threshold=selected['threshold']
    else:
        decision=json.loads(Path(a.threshold_json).read_text())
        threshold=decision['threshold']
        if threshold is None: raise ValueError('No validation-selected threshold; test is blocked')
    metrics=compute_metrics(y,prob,threshold)
    if split=='test': metrics['per_class_recall_ci95']=bootstrap_recall_ci(y,prob,groups,n_boot=1000)
    save_json(output/f'{split}_metrics.json',metrics)
    save_json(output/f'{split}_predictions.json',predictions_json(y,prob,images,groups,split,a.checkpoint))
    print(json.dumps({'partition':split,'macro_f1':metrics['macro_f1'],'balanced_accuracy':metrics['balanced_accuracy'],
                      'mel_alert':metrics.get('mel_alert')},indent=2))

if __name__=='__main__': main()
