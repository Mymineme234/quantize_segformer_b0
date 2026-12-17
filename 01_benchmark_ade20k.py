#!/usr/bin/env python3
"""Compare FP32 and existing TFLite on identical ADE20K validation images."""
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation, AutoImageProcessor

def metrics(cm):
    gt=cm.sum(1); pred=cm.sum(0); tp=cm.diagonal(); union=gt+pred-tp
    iou=np.divide(tp,union,out=np.full(150,np.nan),where=union>0)
    acc=np.divide(tp,gt,out=np.full(150,np.nan),where=gt>0)
    return {'mIoU':float(np.nanmean(iou)), 'mAcc':float(np.nanmean(acc)), 'aAcc':float(tp.sum()/max(1,cm.sum())), 'class_IoU':[float(x) if np.isfinite(x) else None for x in iou], 'pixels':int(cm.sum())}

def update(cm, logits, gt):
    # Use CPU for identical interpolation and argmax across backends.
    t=torch.from_numpy(np.ascontiguousarray(logits,dtype=np.float32))
    pr=F.interpolate(t,size=gt.shape,mode='bilinear',align_corners=False).argmax(1)[0].numpy()
    valid=gt>0; g=gt[valid].astype(np.int64)-1
    cm+=np.bincount(g*150+pr[valid],minlength=22500).reshape(150,150)

def make_lite(path,threads):
    try: from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try: from tflite_runtime.interpreter import Interpreter
        except ImportError: from tensorflow.lite import Interpreter
    it=Interpreter(model_path=str(path),num_threads=threads);it.allocate_tensors()
    ins,outs=it.get_input_details(),it.get_output_details()
    if len(ins)!=1 or len(outs)!=1: raise RuntimeError('Expected one input and one output')
    i,o=ins[0],outs[0]
    if tuple(i['shape'])!=(1,512,512,3) or tuple(o['shape'])!=(1,128,128,150) or i['dtype']!=np.int8 or o['dtype']!=np.int8: raise RuntimeError(f'Unexpected LiteRT IO: {i}, {o}')
    def params(d):
        q=d['quantization_parameters']; s=q['scales'];z=q['zero_points']
        if len(s)!=1 or len(z)!=1 or not np.isfinite(s[0]) or s[0]<=0: raise RuntimeError('Expected positive per-tensor IO quantization scale')
        return float(s[0]),int(z[0])
    si,zi=params(i);so,zo=params(o)
    def run(x):
        q=np.clip(np.rint(x.transpose(0,2,3,1)/si+zi),-128,127).astype(np.int8)
        it.set_tensor(i['index'],q); start=time.perf_counter();it.invoke(); dt=time.perf_counter()-start
        y=it.get_tensor(o['index']);return ((y.astype(np.float32)-zo)*so).transpose(0,3,1,2),dt
    return run,{'input_scale':si,'input_zero_point':zi,'output_scale':so,'output_zero_point':zo,'threads':threads}

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--tflite',type=Path);p.add_argument('--device',default='cuda:0');p.add_argument('--limit',type=int,default=0);p.add_argument('--threads',type=int,default=1);p.add_argument('--mode',choices=['fp32','ptq','both'],default='both');a=p.parse_args()
    if a.mode!='fp32' and a.tflite is None:p.error('--tflite required')
    if a.limit<0 or a.threads<1:p.error('invalid limit or threads')
    torch.set_num_threads(a.threads);a.output.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(l) for l in a.manifest.read_text().splitlines() if l.strip()]
    if a.limit:rows=rows[:a.limit]
    if not rows:raise RuntimeError('Empty manifest')
    proc=AutoImageProcessor.from_pretrained(str(a.model),local_files_only=True,use_fast=False)
    model=None;lite=None; info={};cms={}; times={}
    if a.mode!='ptq':
        dev=torch.device(a.device);model,details=SegformerForSemanticSegmentation.from_pretrained(str(a.model),local_files_only=True,use_safetensors=True,output_loading_info=True)
        if any(details.get(k) for k in ('missing_keys','mismatched_keys','unexpected_keys','error_msgs')):raise RuntimeError(str(details))
        model=model.float().to(dev).eval();cms['fp32']=np.zeros((150,150),np.int64);times['fp32']=[]
        print('FP32 parameters:',sum(v.numel() for v in model.parameters()),flush=True)
    if a.mode!='fp32':
        lite,info=make_lite(a.tflite,a.threads);cms['ptq']=np.zeros((150,150),np.int64);times['ptq']=[]
    with torch.inference_mode():
        for idx,row in enumerate(rows,1):
            with Image.open(row['image']) as im,Image.open(row['mask']) as mask:
                x=proc(images=im.convert('RGB'),return_tensors='pt',size={'height':512,'width':512})['pixel_values'].float(); gt=np.array(mask)
            if tuple(x.shape)!=(1,3,512,512) or gt.ndim!=2 or gt.min()<0 or gt.max()>150:raise RuntimeError(f'Invalid sample: {row}')
            if model is not None:
                xd=x.to(dev)
                if dev.type=='cuda':torch.cuda.synchronize(dev)
                t=time.perf_counter();y=model(pixel_values=xd).logits
                if dev.type=='cuda':torch.cuda.synchronize(dev)
                times['fp32'].append(time.perf_counter()-t)
                if tuple(y.shape)!=(1,150,128,128) or not torch.isfinite(y).all():raise RuntimeError('Invalid FP32 output')
                update(cms['fp32'],y.cpu().numpy(),gt)
            if lite is not None:
                y,dt=lite(x.numpy());times['ptq'].append(dt);update(cms['ptq'],y,gt)
            if idx%100==0 or idx==len(rows):print(idx,'/',len(rows),{k:round(metrics(v)['mIoU']*100,3) for k,v in cms.items()},flush=True)
    result={'status':'PASS','samples':len(rows),'manifest_sha256':hashlib.sha256(a.manifest.read_bytes()).hexdigest(),'model':str(a.model),'tflite':str(a.tflite) if a.tflite else None,'preprocess':'HF slow processor, RGB, fixed 512x512; original-resolution masks; bilinear logits resize before argmax; raw label 0 ignored','lite':info,'metrics':{}}
    for k,cm in cms.items():
        m=metrics(cm);m['mean_invoke_ms_excluding_first']=float(np.mean(times[k][1:] or times[k])*1000);result['metrics'][k]=m;np.save(a.output/f'confusion_{k}.npy',cm)
    if len(cms)==2:result['ptq_minus_fp32_mIoU_pp']=100*(result['metrics']['ptq']['mIoU']-result['metrics']['fp32']['mIoU'])
    (a.output/'01_benchmark.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:{x:y for x,y in v.items() if x!='class_IoU'} for k,v in result['metrics'].items()},indent=2),flush=True)
    print('PASS',flush=True)
if __name__=='__main__':main()
