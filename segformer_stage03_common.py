"""Stage 03 helpers. Requires the unchanged, hash-checked Stage02 common module."""
from __future__ import annotations
import json, random, hashlib, math
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from PIL import Image
from segformer_qat_common import *

GROUPS=('affine','qkv','scores','softmax','context','layernorm','gelu','residual','decoder')

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends,'cuda'):torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

def rows_from(path,split):
    rows=[json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    if not rows or any(split not in Path(r['image']).parts for r in rows):raise RuntimeError(f'Expected {split} manifest')
    if len({str(Path(r['image']).resolve()) for r in rows})!=len(rows):raise RuntimeError('Duplicate images')
    return rows

def choose(rows,n,seed):
    if not 0<n<=len(rows):raise ValueError(f'Invalid sample count {n}/{len(rows)}')
    return random.Random(seed).sample(rows,n)

def processor(model):
    from transformers import AutoImageProcessor
    return AutoImageProcessor.from_pretrained(str(model),local_files_only=True,use_fast=False)

def input_tensor(proc,row,device):
    with Image.open(row['image']) as im:
        x=proc(images=im.convert('RGB'),return_tensors='pt',size={'height':512,'width':512})['pixel_values'].float()
    if tuple(x.shape)!=(1,3,512,512) or not torch.isfinite(x).all():raise RuntimeError('Invalid input '+row['image'])
    return x.to(device)

def get_logits(m,x):
    y=m(pixel_values=x).logits
    if tuple(y.shape)!=(1,150,128,128) or not torch.isfinite(y).all():raise RuntimeError('Invalid logits')
    return y

def validate_q(m,calibrated=True):
    qs=quantizers(m)
    if len(qs)!=667 or set(q.group for q in qs.values())!=set(GROUPS):raise RuntimeError('Unexpected QAT inventory')
    for n,q in qs.items():
        if calibrated and (not bool(q.ready) or not torch.isfinite(q.lo).all() or not torch.isfinite(q.hi).all() or (q.lo>q.hi).any()):raise RuntimeError('Invalid observed range '+n)
        if not torch.isfinite(q.scale).all() or (q.scale<=0).any() or (q.zero_point< -128).any() or (q.zero_point>127).any():raise RuntimeError('Invalid grid '+n)
        if q.role=='weight' and (q.zero_point!=0).any():raise RuntimeError('Non-symmetric weight '+n)
        if q.fixed and (float(q.scale)!=1/256 or int(q.zero_point)!=-128):raise RuntimeError('Fixed softmax mismatch '+n)
    return qs

def restore(model,ckpt,manifest,device,calibrated):
    m,meta=restore_prepared(model,ckpt,device)
    if not meta.get('prepared') or bool(meta.get('calibrated'))!=calibrated:raise RuntimeError('Wrong stage checkpoint')
    if meta['manifest_sha256']!=sha(manifest):raise RuntimeError('Training manifest mismatch')
    if q_inventory(m)!=meta['quantizers']:raise RuntimeError('Quantizer inventory mismatch')
    validate_q(m,calibrated)
    if calibrated and not meta.get('calibration'):
        raise RuntimeError('Missing calibration lineage')
    return m,meta

def paths(rows):return [str(Path(r['image']).resolve()) for r in rows]
def digest(rows):
    return hashlib.sha256('\n'.join(f'{p}|{sha(p)}' for p in paths(rows)).encode()).hexdigest()

def select_mode(qs,mode,groups=None):
    # validate_q is called once before this fast group switch; no per-image CUDA sync.
    for q in qs.values():q.mode=mode if groups is None or q.group in groups else 'off'

def grid_snapshot(m):
    return {n:{k:getattr(q,k).detach().cpu().clone() for k in ('scale','zero_point','lo','hi','ready')} for n,q in quantizers(m).items()}

def check_grid(m,snap):
    for n,q in quantizers(m).items():
        for k,v in snap[n].items():
            if not torch.equal(getattr(q,k).detach().cpu(),v):raise RuntimeError(f'Grid changed: {n}.{k}')

def metrics(cm):
    gt=cm.sum(1);pred=cm.sum(0);tp=cm.diagonal();union=gt+pred-tp
    iou=np.divide(tp,union,out=np.full(150,np.nan),where=union>0)
    acc=np.divide(tp,gt,out=np.full(150,np.nan),where=gt>0)
    if not cm.sum():raise RuntimeError('Empty confusion matrix')
    return dict(mIoU=float(np.nanmean(iou)),mAcc=float(np.nanmean(acc)),aAcc=float(tp.sum()/cm.sum()),pixels=int(cm.sum()),class_IoU=[float(v) if np.isfinite(v) else None for v in iou])

def update(cm,y,gt,chunk=16):
    # Exact classwise bilinear interpolation before argmax, bounded CPU memory.
    if gt.ndim!=2 or gt.min()<0 or gt.max()>150:raise RuntimeError('Invalid ADE20K mask')
    y=y.detach().float().cpu();best=torch.full(gt.shape,-float('inf'));pred=torch.zeros(gt.shape,dtype=torch.long)
    for i in range(0,150,chunk):
        v,k=F.interpolate(y[:,i:i+chunk],size=gt.shape,mode='bilinear',align_corners=False)[0].max(0)
        take=v>best;best=torch.where(take,v,best);pred=torch.where(take,k+i,pred)
    valid=gt>0;g=gt[valid].astype(np.int64)-1
    cm+=np.bincount(g*150+pred.numpy()[valid],minlength=22500).reshape(150,150)

def mean_compare(records):
    return {k:float(np.mean([r[k] for r in records])) for k in ('nmse','agreement','mean_abs')} | {'max_abs':max(r['max_abs'] for r in records)}

def heldout(m,xs):
    qs=quantizers(m);rs=[]
    with torch.no_grad():
        for x in xs:
            select_mode(qs,'off');ref=get_logits(m,x)
            select_mode(qs,'fake');rs.append(compare(ref,get_logits(m,x)))
    return mean_compare(rs)
