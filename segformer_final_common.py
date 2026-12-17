"""Final evaluation helpers; independent of TensorFlow, reuse existing QAT code lazily."""
import csv, hashlib, json, time
from pathlib import Path
import numpy as np

SHAPE_IN=(1,512,512,3); SHAPE_OUT=(1,128,128,150)
OLD_HIST=dict(ADD=82,BATCH_MATMUL=16,CONCATENATION=1,CONV_2D=12,DEPTHWISE_CONV_2D=8,FULLY_CONNECTED=48,GELU=8,MEAN=60,MUL=98,PAD=4,RESHAPE=76,RESIZE_BILINEAR=3,RSQRT=30,SOFTMAX=8,SQUARED_DIFFERENCE=30,STRIDED_SLICE=6,SUB=30,TRANSPOSE=107)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def csv_write(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(p).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def verify_conversion(tflite,report,export_dir):
    tflite=Path(tflite).resolve(); c=read(report); e=read(Path(export_dir)/'06_export_report.json')
    if c['status']!='NUMERICAL_SMOKE_PASS' or e['status']!='EXPORT_PASS':raise RuntimeError('Require 07c numerical smoke PASS and 06 export PASS')
    if Path(c['tflite_path']).resolve()!=tflite or sha(tflite)!=c['tflite_sha256']:raise RuntimeError('07c TFLite path/SHA mismatch')
    onnx=Path(export_dir)/'06_model.onnx'
    if sha(onnx)!=e['files'][onnx.name] or c['source_onnx_sha256']!=e['files'][onnx.name]:raise RuntimeError('ONNX lineage mismatch')
    return c,e

def verify_audit(path,tflite):
    a=read(path)
    if a['status']!='STRUCTURAL_PASS' or a['sha256']!=sha(tflite):raise RuntimeError('Require matching stage08 structural PASS')
    return a

def grid(d):
    q=d['quantization_parameters'];s=q['scales'];z=q['zero_points']
    if np.dtype(d['dtype'])!=np.dtype('int8') or len(s)!=1 or len(z)!=1 or not np.isfinite(s[0]) or s[0]<=0 or not -128<=int(z[0])<=127:raise RuntimeError('Invalid INT8 IO grid')
    return float(s[0]),int(z[0])

def checked_logits(y):
    y=np.asarray(y,dtype=np.float32)
    if y.shape!=(1,150,128,128) or not np.isfinite(y).all():raise RuntimeError(f'Invalid logits: {y.shape}')
    return y

def output_nchw(y):
    if y.shape==SHAPE_OUT:y=y.transpose(0,3,1,2)
    return checked_logits(y)

class Lite:
    def __init__(self,path,threads=1,resolver='optimized',floating=False):
        from ai_edge_litert.interpreter import Interpreter,OpResolverType
        modes={'optimized':OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,'reference':OpResolverType.BUILTIN_REF,'default':OpResolverType.AUTO}
        self.it=Interpreter(model_path=str(path),num_threads=threads,experimental_op_resolver_type=modes[resolver]);self.it.allocate_tensors()
        ins,outs=self.it.get_input_details(),self.it.get_output_details()
        if len(ins)!=1 or len(outs)!=1:raise RuntimeError('Expected one input/output')
        self.i,self.o=ins[0],outs[0];self.floating=floating;self.resolver=resolver
        si,so=tuple(self.i['shape']),tuple(self.o['shape'])
        if floating:
            if si not in (SHAPE_IN,(1,3,512,512)) or so not in (SHAPE_OUT,(1,150,128,128)) or self.i['dtype']!=np.float32 or self.o['dtype']!=np.float32:raise RuntimeError('Unexpected FP32 TFLite IO')
        else:
            if si!=SHAPE_IN or so!=SHAPE_OUT:raise RuntimeError('Unexpected deployment shape')
            self.si,self.zi=grid(self.i);self.so,self.zo=grid(self.o)
    def run(self,x):
        x=np.asarray(x,dtype=np.float32)
        if x.shape!=(1,3,512,512) or not np.isfinite(x).all():raise RuntimeError('Invalid input')
        xx=x.transpose(0,2,3,1) if tuple(self.i['shape'])==SHAPE_IN else x
        info={}
        if not self.floating:
            q=np.rint(xx.astype(np.float64)/self.si)+self.zi
            info['input_clip_fraction']=float(np.mean((q< -128)|(q>127)))
            xx=np.clip(q,-128,127).astype(np.int8)
        self.it.set_tensor(int(self.i['index']),np.ascontiguousarray(xx));t=time.perf_counter();self.it.invoke();dt=(time.perf_counter()-t)*1000
        y=self.it.get_tensor(int(self.o['index']))
        if not self.floating:
            if y.dtype!=np.int8:raise RuntimeError('Unexpected runtime output type')
            info.update(output_min_fraction=float(np.mean(y==-128)),output_max_fraction=float(np.mean(y==127)))
            codes=y; y=(y.astype(np.float32)-self.zo)*self.so
        else:codes=None
        return output_nchw(y),dt,info,codes
    def info(self):
        return dict(resolver=self.resolver,input_shape=list(map(int,self.i['shape'])),output_shape=list(map(int,self.o['shape'])),input_grid=None if self.floating else [self.si,self.zi],output_grid=None if self.floating else [self.so,self.zo])

def pair(a,b):
    a=checked_logits(a).astype(np.float64);b=checked_logits(b).astype(np.float64);d=b-a
    # Sum products without calling threaded BLAS for each image.
    den=np.sqrt(np.sum(a*a)*np.sum(b*b));return dict(nmse=float(np.mean(d*d)/max(np.mean(a*a),1e-12)),mean_abs=float(np.mean(abs(d))),max_abs=float(np.max(abs(d))),cosine=float(np.sum(a*b)/den) if den else 0.,agreement=float(np.mean(a.argmax(1)==b.argmax(1))))

def summary(rows):
    if not rows:raise RuntimeError('Empty metrics')
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}|({'worst_max_abs':max(r['max_abs'] for r in rows),'min_agreement':min(r['agreement'] for r in rows)} if 'agreement' in rows[0] else {})

def latency(ts,warmup):
    x=np.asarray(ts[warmup:],dtype=float)
    if not len(x):return dict(samples=0,mean_ms=None,p50_ms=None,p95_ms=None)
    return dict(samples=len(x),mean_ms=float(x.mean()),p50_ms=float(np.percentile(x,50)),p95_ms=float(np.percentile(x,95)),min_ms=float(x.min()),max_ms=float(x.max()))

def verify_data(model,manifest,audit):
    from segformer_stage03_common import rows_from
    a=read(audit); rows=rows_from(manifest,'validation')
    if a['status'] not in ('PASS','PASS_UNVERIFIED_WEIGHTS') or a['splits']['validation']['manifest_sha256']!=sha(manifest) or len(rows)!=2000:raise RuntimeError('Expected exact audited 2000-image validation manifest')
    for k,v in a['model_sha256'].items():
        if sha(Path(model)/k)!=v:raise RuntimeError('Original model SHA mismatch: '+k)
    return rows,a

def torch_setup(threads,seed):
    import torch
    from segformer_stage03_common import seed_all
    seed_all(seed);torch.set_num_threads(threads)
    return torch

def torch_run(m,x):
    import torch
    if x.is_cuda:torch.cuda.synchronize(x.device)
    t=time.perf_counter();y=m(pixel_values=x).logits
    if x.is_cuda:torch.cuda.synchronize(x.device)
    dt=(time.perf_counter()-t)*1000
    return checked_logits(y.detach().float().cpu().numpy()),dt

def add_metrics(cm,y,gt,chunk):
    import torch
    from segformer_stage03_common import update
    update(cm,torch.from_numpy(np.ascontiguousarray(y)),gt,chunk=chunk)

def metric(cm):
    from segformer_stage03_common import metrics
    return metrics(cm)

def env_info():
    import platform,importlib.metadata as im
    d=dict(python=platform.python_version(),platform=platform.platform(),cpu=platform.processor())
    for k in ('torch','transformers','ai-edge-litert','onnxruntime','tensorflow'):
        try:d[k]=im.version(k)
        except im.PackageNotFoundError:pass
    return d

def segmentation_stats(cm,labels):
    cm=np.asarray(cm,dtype=np.int64)
    if cm.shape!=(150,150) or (cm<0).any() or cm.sum()==0:raise ValueError('Invalid confusion matrix')
    gt=cm.sum(1);pr=cm.sum(0);tp=cm.diagonal();fp=pr-tp;fn=gt-tp;union=gt+pr-tp
    def ratio(a,b):return np.divide(a,b,out=np.full(150,np.nan),where=b>0)
    iou=ratio(tp,union);rec=ratio(tp,gt);prec=ratio(tp,pr);dice=ratio(2*tp,gt+pr)
    def num(x):return float(x) if np.isfinite(x) else None
    out=dict(mIoU=float(np.nanmean(iou)),mAcc=float(np.nanmean(rec)),aAcc=float(tp.sum()/cm.sum()),mDice=float(np.nanmean(dice)),mPrecision=float(np.nanmean(prec)),fwIoU=float(np.nansum(iou*gt/cm.sum())),pixels=int(cm.sum()),classes_gt=int(np.count_nonzero(gt)),classes_predicted=int(np.count_nonzero(pr)),classes_iou=int(np.count_nonzero(union)))
    per=[dict(class_id=i,raw_label=i+1,class_name=labels[str(i)],gt_pixels=int(gt[i]),pred_pixels=int(pr[i]),TP=int(tp[i]),FP=int(fp[i]),FN=int(fn[i]),IoU=num(iou[i]),Precision=num(prec[i]),Recall=num(rec[i]),F1=num(dice[i])) for i in range(150)]
    return out,per
