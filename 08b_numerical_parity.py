#!/usr/bin/env python3
"""Paired validation parity: original, trained fake-Q, clean ONNX, FP32 LiteRT, INT8 LiteRT."""
import argparse,random
from pathlib import Path
import numpy as np
from segformer_final_common import *

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','train-manifest','val-manifest','data-audit','checkpoint','tflite','conversion-report','export-dir','audit','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--samples',type=int,default=128);p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cuda:0');p.add_argument('--threads',type=int,default=2);p.add_argument('--reference-samples',type=int,default=16)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);rp=a.output/'08b_report.json';r={'status':'FAIL'}
    try:
        c,e=verify_conversion(a.tflite,a.conversion_report,a.export_dir);verify_audit(a.audit,a.tflite)
        if sha(a.checkpoint)!=e['source_sha256']:raise RuntimeError('QAT checkpoint lineage mismatch')
        rows,_=verify_data(a.model,a.val_manifest,a.data_audit)
        if not 1<=a.samples<=len(rows) or not 0<=a.reference_samples<=a.samples or a.threads<1:raise ValueError('Invalid options')
        rows=random.Random(a.seed).sample(rows,a.samples);torch=torch_setup(a.threads,a.seed)
        from segformer_stage03_common import restore,processor,input_tensor,select_mode,validate_q
        from segformer_qat_common import load_model
        import onnxruntime as ort
        proc=processor(a.model);orig=load_model(a.model,a.device);qat,meta=restore(a.model,a.checkpoint,a.train_manifest,a.device,True);qs=validate_q(qat);select_mode(qs,'fake')
        opts=ort.SessionOptions();opts.intra_op_num_threads=a.threads;opts.inter_op_num_threads=1
        on=ort.InferenceSession(str(a.export_dir/'06_model.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
        fp=a.tflite.parent/'verified_float32.tflite'
        if sha(fp)!=c['float_tflite_sha256']:raise RuntimeError('FP32 TFLite SHA mismatch')
        f=Lite(fp,a.threads,floating=True);q=Lite(a.tflite,a.threads);ref=Lite(a.tflite,a.threads,'reference') if a.reference_samples else None
        pairs={};records=[];codes=[];fp_ok=True
        with torch.inference_mode():
            for i,row in enumerate(rows):
                x=input_tensor(proc,row,'cpu');xn=x.numpy();xd=x.to(a.device);o,_=torch_run(orig,xd);z,_=torch_run(qat,xd);n=checked_logits(on.run(None,{on.get_inputs()[0].name:xn})[0]);fl,_,_,_=f.run(xn);qi,dt,info,raw=q.run(xn)
                tests={'original_vs_fake':(o,z),'original_vs_int8':(o,qi),'onnx_vs_fake':(n,z),'onnx_vs_float_tflite':(n,fl),'onnx_vs_int8':(n,qi),'fake_vs_int8':(z,qi)}
                if ref and i<a.reference_samples:
                    qr,_,_,rr=ref.run(xn);tests['reference_vs_optimized']=(qr,qi);codes.append(float(np.mean(raw==rr)))
                rec=dict(image=row['image'],invoke_ms=dt,**info)
                for k,(v,w) in tests.items():
                    d=pair(v,w);pairs.setdefault(k,[]).append(d);rec.update({k+'_'+j:t for j,t in d.items()})
                    if k=='onnx_vs_float_tflite':fp_ok &= d['nmse']<=1e-6 and d['agreement']>=.999 and d['cosine']>=.99999
                records.append(rec)
                if (i+1)%16==0 or i+1==len(rows):print(f'{i+1}/{len(rows)} fake vs INT8 agree={np.mean([t["agreement"] for t in pairs["fake_vs_int8"]])*100:.3f}%',flush=True)
        r.update(status='PARITY_PASS' if fp_ok else 'FP32_PARITY_FAIL',samples=len(rows),seed=a.seed,reference_samples=len(codes),reference_code_match=float(np.mean(codes)) if codes else None,comparisons={k:dict(samples=len(v),**summary(v)) for k,v in pairs.items()},tflite_sha256=sha(a.tflite),checkpoint_sha256=sha(a.checkpoint),val_manifest_sha256=sha(a.val_manifest),runtime=q.info(),environment=env_info(),warning='PASS means FP32 parity passed and all requested comparisons completed; INT8 agreement is descriptive, not mIoU or bit-exactness. Validation subset used for diagnosis.')
        csv_write(a.output/'08b_per_image.csv',records);write(rp,r);print(json.dumps(r,indent=2));return 0 if fp_ok else 2
    except Exception as ex:r.update(status='FAIL',error=str(ex));write(rp,r);raise
if __name__=='__main__':raise SystemExit(main())
