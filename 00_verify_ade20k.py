#!/usr/bin/env python3
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
from PIL import Image

EXPECTED='6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def pairs(root, split):
    ims={p.stem:p for p in (root/'images'/split).glob('*.jpg')}
    masks={p.stem:p for p in (root/'annotations'/split).glob('*.png')}
    if ims.keys()!=masks.keys():
        raise RuntimeError(f'{split}: unpaired images={len(ims.keys()-masks.keys())}, masks={len(masks.keys()-ims.keys())}')
    return [(ims[k],masks[k]) for k in sorted(ims)]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',type=Path,required=True); p.add_argument('--data',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--allow-unverified-weights',action='store_true'); a=p.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    report={'status':'FAIL'}
    try:
        report['model_sha256']={n:sha(a.model/n) for n in ['config.json','model.safetensors','preprocessor_config.json']}
        match=report['model_sha256']['model.safetensors']==EXPECTED;report['official_weights_match']=match
        print('Official NVIDIA weight SHA256 match:',match,flush=True)
        if not match and not a.allow_unverified_weights: raise RuntimeError('Checkpoint hash mismatch: verify origin before proceeding')
        cfg=json.loads((a.model/'config.json').read_text()); pre=json.loads((a.model/'preprocessor_config.json').read_text())
        for k,v in {'model_type':'segformer','hidden_sizes':[32,64,160,256],'depths':[2,2,2,2]}.items():
            if cfg.get(k)!=v: raise RuntimeError(f'Unexpected {k}: {cfg.get(k)}')
        if len(cfg.get('id2label',{}))!=150 or set(cfg['id2label'])!=set(map(str,range(150))): raise RuntimeError('Expected 150 contiguous class IDs')
        if [cfg['id2label'][str(i)] for i in range(3)]!=['wall','building','sky']: raise RuntimeError('Unexpected class mapping')
        report['preprocessor']=pre;report['splits']={}
        for split,count in [('training',20210),('validation',2000)]:
            ps=pairs(a.data,split)
            if len(ps)!=count: raise RuntimeError(f'{split}: expected {count}, got {len(ps)}')
            hist=np.zeros(151,dtype=np.int64)
            for i,(im,mask) in enumerate(ps,1):
                with Image.open(im) as x,Image.open(mask) as y:
                    if x.size!=y.size: raise RuntimeError(f'Size mismatch: {im}')
                    x.load(); m=np.asarray(y)
                    if m.ndim!=2 or not np.issubdtype(m.dtype,np.integer) or m.min()<0 or m.max()>150: raise RuntimeError(f'Invalid mask: {mask}, mode={y.mode}')
                    hist+=np.bincount(m.ravel().astype(np.int64),minlength=151)
                if i%1000==0 or i==len(ps): print(f'{split}: {i}/{len(ps)}',flush=True)
            manifest=out/f'{split}.jsonl'
            with manifest.open('w') as f:
                for im,m in ps: f.write(json.dumps({'image':str(im.resolve()),'mask':str(m.resolve())})+'\n')
            report['splits'][split]={'count':len(ps),'pixel_histogram_raw_ids_0_to_150':hist.tolist(),'classes_present':int((hist[1:]>0).sum()),'manifest_sha256':sha(manifest)}
        report['status']='PASS' if match else 'PASS_UNVERIFIED_WEIGHTS'
    except Exception as e:
        report['error']=str(e);raise
    finally:
        (out/'00_audit.json').write_text(json.dumps(report,indent=2)+'\n')
        print('AUDIT:',report['status'],flush=True)
if __name__=='__main__': main()
