#!/usr/bin/env python3
"""Read-only diagnostic for SegFormer stage06/07. No training or conversion."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter, OpResolverType

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def stats(x):
    x=np.asarray(x)
    if not np.isfinite(x).all(): raise ValueError('Nonfinite tensor')
    return dict(min=float(x.min()),max=float(x.max()),mean=float(x.mean()),std=float(x.std()),p01=float(np.percentile(x,1)),p99=float(np.percentile(x,99)))

def metrics(a,b):
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError('Invalid pair')
    a=a.astype(np.float64); b=b.astype(np.float64); d=b-a
    den=np.linalg.norm(a.ravel())*np.linalg.norm(b.ravel())
    return dict(nmse=float(np.mean(d*d)/max(np.mean(a*a),1e-12)),mean_abs=float(np.mean(abs(d))),max_abs=float(np.max(abs(d))),cosine=float(np.sum(a*b)/den) if den else 0.,agreement=float(np.mean(a.argmax(1)==b.argmax(1))))

def grid(t):
    q=t['quantization_parameters']; s=q['scales']; z=q['zero_points']
    if t['dtype']!=np.int8 or len(s)!=1 or len(z)!=1 or not np.isfinite(s[0]) or s[0]<=0: raise ValueError('Expected per-tensor INT8 IO')
    return float(s[0]),int(z[0])

def quant(x,s,z):
    q=np.rint(x.astype(np.float64)/s)+z
    return np.clip(q,-128,127).astype(np.int8),float(np.mean(q < -128)),float(np.mean(q > 127))

def dequant(q,s,z): return (q.astype(np.float32)-z)*s

def layout(x,shape):
    if tuple(x.shape)==tuple(shape): return np.ascontiguousarray(x)
    if tuple(x.transpose(0,2,3,1).shape)==tuple(shape): return np.ascontiguousarray(x.transpose(0,2,3,1))
    raise ValueError(f'Unexpected input shape {shape}')

def output_nchw(y):
    if y.shape==(1,150,128,128): return y
    if y.shape==(1,128,128,150): return y.transpose(0,3,1,2)
    raise ValueError(f'Unexpected output shape {y.shape}')

def interpreter(p,resolver):
    it=Interpreter(model_path=str(p),num_threads=1,experimental_op_resolver_type=resolver)
    it.allocate_tensors(); ins=it.get_input_details(); outs=it.get_output_details()
    if len(ins)!=1 or len(outs)!=1: raise ValueError('Expected one input and one output')
    return it,ins[0],outs[0]

def invoke(it,i,o,x):
    it.set_tensor(int(i['index']),np.ascontiguousarray(x));it.invoke();return it.get_tensor(int(o['index']))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export-dir',type=Path,required=True);p.add_argument('--convert-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--float-tflite',type=Path);p.add_argument('--old-int8',type=Path);a=p.parse_args()
    e=json.loads((a.export_dir/'06_export_report.json').read_text());c=json.loads((a.convert_dir/'07_conversion_report.json').read_text())
    source=a.export_dir/'06_model.onnx'; npz=a.export_dir/'06_parity_samples.npz'; rep=a.export_dir/'06_calibration_nhwc.npy'; int8=Path(c['tflite_path'])
    for f in (source,npz,rep):
        if sha(f)!=e['files'][f.name]: raise ValueError('SHA mismatch: '+str(f))
    if sha(int8)!=c['tflite_sha256'] or sha(source)!=c['source_onnx_sha256']: raise ValueError('Conversion provenance mismatch')
    with np.load(npz,allow_pickle=False) as z: xs=z['inputs']; fake=z['fake']; clean=z['clean']
    if xs.ndim!=4 or xs.shape[1:]!=(3,512,512) or len(xs)!=len(fake) or len(xs)!=len(clean): raise ValueError('Invalid parity data')
    sess=ort.InferenceSession(str(source),providers=['CPUExecutionProvider']); name=sess.get_inputs()[0].name
    it,i,o=interpreter(int8,OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES); si,zi=grid(i); so,zo=grid(o)
    r={'int8':str(int8),'input_grid':{'scale':si,'zero_point':zi,'range':[(-128-zi)*si,(127-zi)*si]},'output_grid':{'scale':so,'zero_point':zo,'range':[(-128-zo)*so,(127-zo)*so]},'samples':[]}
    raw=np.load(rep,mmap_mode='r',allow_pickle=False); mean=np.asarray(e['preprocessing']['mean'],np.float32);std=np.asarray(e['preprocessing']['std'],np.float32)
    r['representative_raw']=stats(raw[:min(4,len(raw))]);r['representative_normalized']=stats((raw[:min(4,len(raw))]-mean)/std)
    try:
        ref_it,ri,ro=interpreter(int8,OpResolverType.BUILTIN_REF)
        if grid(ri)!=(si,zi) or grid(ro)!=(so,zo) or tuple(ri['shape'])!=tuple(i['shape']) or tuple(ro['shape'])!=tuple(o['shape']): raise ValueError('Reference kernel IO differs')
    except Exception as ex: ref_it=None;r['reference_kernel_error']=str(ex)
    candidates=sorted(a.convert_dir.rglob('*float32.tflite'));r['float32_candidates']=[str(v) for v in candidates]
    float_path=a.float_tflite or (candidates[0] if len(candidates)==1 else None)
    fit=None
    if float_path:
        try:
            fit,fi,fo=interpreter(float_path,OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
            if fi['dtype']!=np.float32 or fo['dtype']!=np.float32: raise ValueError('Not float32 IO')
            r['float_tflite']=str(float_path)
        except Exception as ex: fit=None;r['float_tflite_error']=str(ex)
    old=None
    if a.old_int8:
        old,oi,oo=interpreter(a.old_int8,OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES); os,oz=grid(oo);r['old_output_grid']={'scale':os,'zero_point':oz,'range':[(-128-oz)*os,(127-oz)*os]}
    for k,x0 in enumerate(xs):
        x=x0[None]; y=sess.run(None,{name:x})[0]; xx=layout(x,i['shape']); q,low,high=quant(xx,si,zi); xhat=dequant(q,si,zi)
        if xhat.shape!=x.shape: xhat=xhat.transpose(0,3,1,2)
        yinput=sess.run(None,{name:np.ascontiguousarray(xhat)})[0]
        ideal,ol,oh=quant(y,so,zo); actual=invoke(it,i,o,q); yd=output_nchw(dequant(actual,so,zo))
        row=dict(sample=k,image=e['parity_paths'][k],input=stats(x),input_clipped_low=low,input_clipped_high=high,onnx=stats(y),fake=stats(fake[k:k+1]),int8=stats(yd),actual_codes=stats(actual),actual_code_min_fraction=float(np.mean(actual==-128)),actual_code_max_fraction=float(np.mean(actual==127)),actual_unique_codes=int(np.unique(actual).size),ideal_output_clipped_low=ol,ideal_output_clipped_high=oh,onnx_vs_saved_clean=metrics(y,clean[k:k+1]),fake_vs_onnx=metrics(fake[k:k+1],y),input_grid_only=metrics(y,yinput),output_grid_only=metrics(y,dequant(ideal,so,zo)),onnx_vs_int8=metrics(y,yd))
        if ref_it is not None:
            try:
                yr=invoke(ref_it,ri,ro,q);row['reference_kernel_vs_int8']=metrics(yd,output_nchw(dequant(yr,so,zo)));row['reference_code_match']=float(np.mean(yr==actual));row['onnx_vs_reference_kernel']=metrics(y,output_nchw(dequant(yr,so,zo)))
            except Exception as ex: row['reference_kernel_error']=str(ex)
        if fit is not None:
            try: row['onnx_vs_float_tflite']=metrics(y,output_nchw(invoke(fit,fi,fo,layout(x,fi['shape']))))
            except Exception as ex: row['float_tflite_error']=str(ex)
        r['samples'].append(row);print(json.dumps(row,indent=2,allow_nan=False),flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print('DIAGNOSTIC_COMPLETE',a.output)
if __name__=='__main__':main()
