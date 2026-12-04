"""HAM10000 metadata validation, lesion-grouped splits and image loaders."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from .constants import CLASSES, IMAGE_SIZE, MEAN, STD


def validate_metadata(metadata_csv, image_root, expected_count=10015):
    meta = pd.read_csv(metadata_csv)
    required = {'image_id','lesion_id','dx'}
    if not required.issubset(meta.columns):
        raise ValueError(f'Missing metadata fields: {required - set(meta.columns)}')
    if meta[list(required)].isna().any().any():
        raise ValueError('Null image_id, lesion_id or dx')
    if meta.image_id.duplicated().any():
        raise ValueError('Duplicate image_id detected')
    if set(meta.dx) != set(CLASSES):
        raise ValueError(f'Expected exactly seven labels {CLASSES}, got {sorted(meta.dx.unique())}')
    if expected_count is not None and len(meta) != expected_count:
        raise ValueError(f'Expected {expected_count} metadata rows, got {len(meta)}')
    root = Path(image_root)
    paths = {}
    for p in root.rglob('*'):
        if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png'):
            if p.stem in paths: raise ValueError(f'Ambiguous image name: {p.stem}')
            paths[p.stem] = str(p.resolve())
    missing = set(meta.image_id.astype(str)) - paths.keys()
    if missing:
        raise ValueError(f'{len(missing)} image files missing; examples {sorted(missing)[:5]}')
    meta = meta.copy()
    meta['image_path'] = meta.image_id.astype(str).map(paths)
    corrupt=[]
    for iid, path in zip(meta.image_id, meta.image_path):
        try:
            with Image.open(path) as im:
                im.verify()
        except (OSError, ValueError, UnidentifiedImageError): corrupt.append(str(iid))
    if corrupt: raise ValueError(f'Corrupt images: {corrupt[:10]} (total {len(corrupt)})')
    return meta


def audit_splits(df):
    if not {'image_id','lesion_id','dx','partition'}.issubset(df.columns):
        raise ValueError('Split manifest requires image_id lesion_id dx partition')
    if df.image_id.duplicated().any(): raise ValueError('Duplicate image_id in split manifest')
    if set(df.partition) != {'train','val','test'}: raise ValueError('Expected train, val, test partitions')
    owners = df.groupby('lesion_id').partition.nunique()
    if (owners > 1).any(): raise ValueError(f'Lesion leakage: {(owners > 1).sum()} shared lesion_id')
    for part, group in df.groupby('partition'):
        if set(group.dx) != set(CLASSES):
            raise ValueError(f'Class coverage missing from {part}: {set(CLASSES) - set(group.dx)}')
    return {'images':df.groupby('partition').size().to_dict(),
            'lesions':df.groupby('partition').lesion_id.nunique().to_dict(),
            'classes':pd.crosstab(df.partition,df.dx).to_dict()}


def create_group_splits(meta, seed=42, n_candidates=10):
    """Select two reproducible 5-fold grouped-stratified folds (15% targets approximate).
    Validation/test sizes vary because group sizes vary; never break a lesion group.
    Candidate seeds are evaluated for size/class coverage, never model performance.
    """
    best=None
    for offset in range(n_candidates):
        rng = seed + offset
        kfold = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=rng)
        labels=meta.dx.to_numpy(); groups=meta.lesion_id.to_numpy()
        folds=[test for _,test in kfold.split(np.zeros(len(meta)), labels, groups)]
        for i in range(len(folds)):
            for j in range(i+1,len(folds)):
                partition=np.full(len(meta),'train',dtype=object)
                partition[folds[i]]='val'; partition[folds[j]]='test'
                result=meta[['image_id','lesion_id','dx']].copy()
                result['partition']=partition
                try: audit_splits(result)
                except ValueError: continue
                sizes=result.partition.value_counts(normalize=True)
                score=sum(abs(sizes.get(name,0)-desired) for name,desired in [('train',.70),('val',.15),('test',.15)])
                global_dist=meta.dx.value_counts(normalize=True).reindex(CLASSES,fill_value=0)
                for name in ('train','val','test'):
                    sub=result[result.partition==name].dx.value_counts(normalize=True).reindex(CLASSES,fill_value=0)
                    score+=.25*float((sub-global_dist).abs().sum())
                if best is None or score<best[0]: best=(score,result,rng,i,j)
    if best is None: raise ValueError('Cannot construct grouped and class-complete train/val/test. Inspect rare lesion groups.')
    return best[1], {'split_seed':best[2], 'selected_folds':[best[3],best[4]],'score':best[0]}


def save_splits(split_df, path, details=None):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    audit=audit_splits(split_df)
    split_df.to_csv(path,index=False)
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    report={**audit, 'sha256':sha, 'grouped_split_method':'StratifiedGroupKFold candidate selection (7 folds)', **(details or {})}
    path.with_suffix('.audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def get_transform(train=False, size=IMAGE_SIZE):
    ops=[transforms.Resize((size,size))]
    if train: ops += [transforms.RandomHorizontalFlip(),transforms.RandomVerticalFlip(),
                       transforms.RandomRotation(15), transforms.ColorJitter(brightness=.08,contrast=.08,saturation=.08)]
    return transforms.Compose(ops+[transforms.ToTensor(),transforms.Normalize(MEAN,STD)])

class LesionDataset(Dataset):
    def __init__(self, frame, transform):
        self.frame=frame.reset_index(drop=True)
        self.transform=transform
    def __len__(self): return len(self.frame)
    def __getitem__(self,index):
        row=self.frame.iloc[index]
        with Image.open(row.image_path) as img:
            rgb=ImageOps.exif_transpose(img).convert('RGB')
            tensor=self.transform(rgb)
        return tensor, CLASSES.index(row.dx), str(row.image_id), str(row.lesion_id)

def make_loaders(frame, batch_size=32, workers=0, size=IMAGE_SIZE, augmentation=True):
    import torch
    result={}
    for part in ('train','val','test'):
        sub=frame[frame.partition==part]
        ds=LesionDataset(sub,get_transform(part=='train' and augmentation,size))
        result[part]=DataLoader(ds,batch_size=batch_size,shuffle=(part=='train'),num_workers=workers,
                                pin_memory=torch.cuda.is_available())
    return result
