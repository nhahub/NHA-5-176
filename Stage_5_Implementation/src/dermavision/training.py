"""Shared, seeded, checkpointed PyTorch trainer."""
import json,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from .models import build_model
from .constants import CLASSES
from .evaluation import compute_metrics

class FocalLoss(nn.Module):
    def __init__(self,weight=None,gamma=2.):
        super().__init__(); self.gamma=gamma; self.ce=nn.CrossEntropyLoss(weight=weight,reduction='none')
    def forward(self,logits,target):
        ce=self.ce(logits,target)
        pt=torch.exp(-ce)
        return (((1-pt)**self.gamma)*ce).mean()

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False

def collect_predictions(model,loader,device):
    model.eval(); probs=[]; labels=[]; images=[]; lesions=[]
    with torch.no_grad():
        for x,y,ids,group in loader:
            p=torch.softmax(model(x.to(device)),dim=1).cpu().numpy()
            probs.extend(p); labels.extend(y.numpy()); images.extend(ids); lesions.extend(group)
    return np.asarray(labels),np.asarray(probs),images,lesions

def train(config,loaders,train_counts,output_dir):
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    seed_all(int(config.get('seed',42)))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    name=config['model']; model=build_model(name,config.get('pretrained',True)).to(device)
    counts=np.asarray([train_counts.get(x,0) for x in CLASSES])
    if (counts<=0).any(): raise ValueError('Missing train class')
    loss_name=config.get('loss','ce')
    weights=None
    if loss_name in ('weighted_ce','focal'):
        w=(1/np.maximum(counts,1)).astype('float32')
        weights=torch.tensor(w/w.mean(),device=device)
    loss_fn=FocalLoss(weights,float(config.get('focal_gamma',2.0))) if loss_name=='focal' else nn.CrossEntropyLoss(weight=weights)
    opt=torch.optim.AdamW(model.parameters(),lr=float(config.get('lr',.0001)),weight_decay=float(config.get('weight_decay',.0001)))
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',patience=2,factor=.5)
    best=-float('inf'); patience=0; logs=[]
    for epoch in range(1,int(config.get('epochs',10))+1):
        model.train(); total=0.; seen=0; start=time.time()
        for x,y,*_ in tqdm(loaders['train'],desc=f'{name} epoch {epoch}',leave=False):
            x=x.to(device); y=y.to(device)
            opt.zero_grad(set_to_none=True); logits=model(x)
            loss=loss_fn(logits,y); loss.backward(); opt.step()
            total+=float(loss.item())*len(y); seen+=len(y)
        y,p,_,_=collect_predictions(model,loaders['val'],device)
        metrics=compute_metrics(y,p)
        scheduler.step(metrics['macro_f1'])
        row={'epoch':epoch,'train_loss':total/max(seen,1),
             'val_macro_f1':metrics['macro_f1'],'val_balanced_accuracy':metrics['balanced_accuracy'],
             'time_sec':round(time.time()-start,2)}
        logs.append(row); print(row,flush=True)
        if metrics['macro_f1']>best:
            best=metrics['macro_f1']; patience=0
            torch.save({'model_name':name,'model_state_dict':model.state_dict(),
                        'class_order':list(CLASSES),'image_size':int(config.get('image_size',224)),
                        'seed':config.get('seed',42),'epoch':epoch,'val_macro_f1':best},output_dir/'best.pt')
        else: patience+=1
        (output_dir/'history.json').write_text(json.dumps(logs,indent=2),encoding='utf-8')
        if patience>=int(config.get('patience',5)): break
    (output_dir/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    return output_dir/'best.pt'

def load_checkpoint(path,device='cpu'):
    # Only load trusted, locally produced checkpoints; PyTorch weights_only avoids arbitrary pickle objects.
    ck=torch.load(path,map_location=device,weights_only=True)
    if ck.get('class_order')!=list(CLASSES): raise ValueError('Checkpoint class-order mismatch')
    model=build_model(ck['model_name'],pretrained=False)
    model.load_state_dict(ck['model_state_dict'],strict=True)
    return model.to(device).eval(),ck
