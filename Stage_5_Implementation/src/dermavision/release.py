"""Versioned model release with checkpoint integrity and frozen thresholds."""
import hashlib,json
from pathlib import Path
import torch
from PIL import Image
from .constants import CLASSES,MEAN,STD
from .training import load_checkpoint
from .data import get_transform

def file_hash(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_release(checkpoint_path,threshold_json,output_path,low_confidence_threshold=None):
    ck=Path(checkpoint_path).resolve(); t=json.loads(Path(threshold_json).read_text())
    if t.get('threshold') is None: raise ValueError('No valid MEL threshold: cannot release until explicitly resolved')
    _,info=load_checkpoint(ck)
    if not 0<=t['threshold']<=1: raise ValueError('Threshold must be [0,1]')
    out=Path(output_path).resolve();out.parent.mkdir(parents=True,exist_ok=True)
    manifest={'version':'1.0','model_name':info['model_name'],'checkpoint':str(ck),
              'checkpoint_sha256':file_hash(ck),'class_order':list(CLASSES),
              'image_size':info['image_size'],'normalization':{'mean':list(MEAN),'std':list(STD)},
              'mel_threshold':t['threshold'],'mel_target_met_on_validation':t.get('target_met',False),
              'low_confidence_threshold':(low_confidence_threshold if low_confidence_threshold is not None else t.get('low_confidence_threshold'))}
    out.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest

def load_release(path,device='cpu'):
    path=Path(path).resolve(); manifest=json.loads(path.read_text())
    checkpoint=Path(manifest['checkpoint'])
    if not checkpoint.is_absolute(): checkpoint=path.parent/checkpoint
    if manifest['class_order']!=list(CLASSES): raise ValueError('Release class order mismatch')
    if manifest['normalization']!={'mean':list(MEAN),'std':list(STD)}:
        raise ValueError('Normalization mismatch')
    if file_hash(checkpoint)!=manifest['checkpoint_sha256']: raise ValueError('Checkpoint SHA mismatch')
    model,ck=load_checkpoint(checkpoint,device)
    if ck['model_name']!=manifest['model_name'] or ck['image_size']!=manifest['image_size']:
        raise ValueError('Model architecture/size mismatch')
    return model,manifest

def predict_pil(img,model,manifest,device='cpu'):
    tensor=get_transform(False,manifest['image_size'])(img.convert('RGB'))[None].to(device)
    with torch.no_grad(): probabilities=torch.softmax(model(tensor),dim=1)[0].cpu().numpy()
    return probabilities,tensor
