#!/usr/bin/env python3
"""Export completed SegFormer QAT checkpoint to static clean FP32 ONNX."""
import argparse, json, math
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import onnx
import onnxruntime as ort
from PIL import Image
from segformer_stage03_common import (restore, validate_q, grid_snapshot, check_grid, seed_all,
    rows_from, paths, digest, processor, input_tensor, get_logits, select_mode)
from segformer_qat_common import sha, write_json, strip_fake_quant, compare, quantizers, env
from segformer_train_common import same_calibration

class RawOutput(torch.nn.Module):
    def __init__(self, model):
        super().__init__(); self.model=model
    def forward(self, images):
        return self.model(images).logits

def all_nodes(graph):
    for node in graph.node:
        yield node
        for attr in node.attribute:
            if attr.type==onnx.AttributeProto.GRAPH: yield from all_nodes(attr.g)
            elif attr.type==onnx.AttributeProto.GRAPHS:
                for sub in attr.graphs: yield from all_nodes(sub)

def inspect(path):
    m=onnx.load(str(path)); onnx.checker.check_model(m)
    nodes=list(all_nodes(m.graph)) + [n for fn in m.functions for n in all_nodes(fn)]
    bad=[n.op_type for n in nodes if ('quantize' in n.op_type.lower() or n.op_type.startswith(('QLinear','DynamicQuant','MatMulInteger','ConvInteger')) or 'fakequant' in n.op_type.lower())]
    if bad: raise RuntimeError(f'Unexpected quantization nodes: {bad}')
    if len(m.graph.input)!=1 or len(m.graph.output)!=1: raise RuntimeError('Expected single input/output')
    for v,shape in zip([m.graph.input[0],m.graph.output[0]],[(1,3,512,512),(1,150,128,128)]):
        t=v.type.tensor_type
        if t.elem_type!=onnx.TensorProto.FLOAT or tuple(d.dim_value for d in t.shape.dim)!=shape: raise RuntimeError(f'Bad ONNX IO: {v.name}')
    return dict(operators=dict(Counter(n.op_type for n in nodes)),nodes=len(nodes),input_name=m.graph.input[0].name,output_name=m.graph.output[0].name,opsets={o.domain:o.version for o in m.opset_import})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','train-manifest','calibrated-checkpoint','checkpoint','training-report','output'): p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=4);p.add_argument('--opset',type=int,default=17,choices=[13,17]);p.add_argument('--calib-samples',type=int,default=64);p.add_argument('--parity-samples',type=int,default=4);p.add_argument('--atol',type=float,default=0.005);p.add_argument('--rtol',type=float,default=0.005)
    a=p.parse_args(); a.output=a.output.resolve(); a.output.mkdir(parents=True,exist_ok=False)
    report=a.output/'06_export_report.json'
    try:
        if min(a.calib_samples,a.parity_samples,a.threads)<1 or not all(math.isfinite(v) and v>=0 for v in (a.atol,a.rtol)): raise ValueError('Invalid options')
        seed_all(42);torch.set_num_threads(a.threads)
        tr=json.loads(a.training_report.read_text()); source_hash=sha(a.checkpoint); cal_hash=sha(a.calibrated_checkpoint)
        if tr.get('status')!='TRAINING_PASS' or tr.get('phase')!='05b' or tr.get('training_partial') is not False or tr.get('best_sha256')!=source_hash: raise RuntimeError('Require completed 05b BEST checkpoint and matching report')
        m,meta=restore(a.model,a.checkpoint,a.train_manifest,a.device,True)
        if sum(v.numel() for v in m.parameters())!=3752694:raise RuntimeError('Unexpected parameter count')
        cal,cm=restore(a.model,a.calibrated_checkpoint,a.train_manifest,'cpu',True)
        same_calibration(m,meta,cal,cm,a.calibrated_checkpoint); del cal
        if meta.get('training_phase')!='05b' or not meta.get('training_complete') or meta.get('training_partial') or meta.get('selected_epoch')!=tr['best_epoch'] or abs(meta['best_miou']-tr['best_miou'])>1e-10: raise RuntimeError('Checkpoint selection metadata mismatch')
        if tr['signature']['cal_sha256']!=cal_hash: raise RuntimeError('Training calibration SHA mismatch')
        rows={str(Path(r['image']).resolve()):r for r in rows_from(a.train_manifest,'training')}
        calib=[rows[s] for s in meta['calibration']['samples']]; held=[rows[s] for s in meta['calibration']['holdout']]
        if set(paths(calib))&set(paths(held)) or digest(calib)!=meta['calibration']['samples_sha256'] or digest(held)!=meta['calibration']['holdout_sha256']: raise RuntimeError('Calibration data lineage mismatch')
        if a.calib_samples>len(calib) or a.parity_samples>len(held): raise RuntimeError('Requested more images than available in Stage03')
        calib=calib[:a.calib_samples]; held=held[:a.parity_samples]; proc=processor(a.model)
        mean=np.asarray(proc.image_mean,dtype=np.float32); std=np.asarray(proc.image_std,dtype=np.float32)
        if mean.shape!=(3,) or std.shape!=(3,) or np.any(std<=0) or not proc.do_normalize or not proc.do_rescale: raise RuntimeError('Unexpected preprocessing config')
        # Old 07e expects rescaled RGB NHWC [0,1], with mean/std provided separately.
        arr=np.lib.format.open_memmap(a.output/'06_calibration_nhwc.npy',mode='w+',dtype=np.float32,shape=(len(calib),512,512,3))
        prep_error=0.
        for i,r in enumerate(calib):
            with Image.open(r['image']) as im:
                raw=proc(images=im.convert('RGB'),return_tensors='np',size={'height':512,'width':512},do_normalize=False)['pixel_values'].astype(np.float32)
            raw=raw.transpose(0,2,3,1)[0]; expected=input_tensor(proc,r,'cpu').numpy()
            if raw.shape!=(512,512,3) or not np.isfinite(raw).all() or raw.min()<0 or raw.max()>1.000001: raise RuntimeError('Invalid representative input')
            actual=((raw-mean)/std).transpose(2,0,1)[None]
            err=float(np.max(np.abs(actual-expected))); prep_error=max(prep_error,err)
            if err>1e-5: raise RuntimeError(f'Preprocessing parity failed: {err}')
            arr[i]=raw
            if (i+1)%32==0 or i+1==len(calib): print(f'Calibration input {i+1}/{len(calib)}',flush=True)
        arr.flush();del arr
        xs=[input_tensor(proc,r,a.device) for r in held]; fake=[]; off=[]; qs=validate_q(m); snap=grid_snapshot(m)
        with torch.no_grad():
            for x in xs:
                select_mode(qs,'fake'); fake.append(get_logits(m,x).cpu().numpy().copy())
                select_mode(qs,'off'); off.append(get_logits(m,x).cpu().numpy().copy())
        check_grid(m,snap)
        # Keep FP32 master weights (same policy as prior YOLO). Do not snap to old grid.
        weights={n:v.detach().cpu().clone() for n,v in m.named_parameters()}; buffers={n:v.detach().cpu().clone() for n,v in m.named_buffers() if not any(n.startswith(q+'.') for q in qs)}
        strip_fake_quant(m); m.eval()
        if quantizers(m) or set(weights)!=set(dict(m.named_parameters())) or any(not torch.equal(v.detach().cpu(),weights[n]) for n,v in m.named_parameters()): raise RuntimeError('Weights changed during strip')
        if set(buffers)!=set(dict(m.named_buffers())) or any(not torch.equal(v.detach().cpu(),buffers[n]) for n,v in m.named_buffers()): raise RuntimeError('Buffers changed during strip')
        with torch.no_grad():
            for x,y in zip(xs,off):
                z=get_logits(m,x).cpu().numpy()
                if not np.array_equal(z,y): raise RuntimeError('OFF vs stripped output mismatch')
        # Disable TF32 for export parity; use legacy exporter and exact wrapper naming.
        wrapper=RawOutput(m).eval(); pending=a.output/'06_pending.onnx'; final=a.output/'06_model.onnx'
        with torch.no_grad():
            torch.onnx.export(wrapper,(xs[0],),str(pending),input_names=['images'],output_names=['logits'],opset_version=a.opset,dynamo=False,export_params=True,do_constant_folding=True)
        info=inspect(pending); sess=ort.InferenceSession(str(pending),providers=['CPUExecutionProvider']); parity=[]; shift=[]
        for i,(x,y,f) in enumerate(zip(xs,off,fake)):
            z=sess.run(None,{'images':x.cpu().numpy()})[0]
            if z.shape!=y.shape or not np.isfinite(z).all() or not np.allclose(z,y,atol=a.atol,rtol=a.rtol): raise RuntimeError(f'ONNX parity failed sample {i}: max_abs={np.max(np.abs(z-y))}')
            row=compare(torch.from_numpy(y),torch.from_numpy(z));parity.append(row);shift.append(compare(torch.from_numpy(f),torch.from_numpy(y)));print('ONNX parity',i,row,flush=True)
        if sha(a.checkpoint)!=source_hash or sha(a.calibrated_checkpoint)!=cal_hash: raise RuntimeError('Source checkpoint changed')
        pending.replace(final)
        np.savez(a.output/'06_parity_samples.npz',inputs=np.concatenate([x.cpu().numpy() for x in xs]),fake=np.concatenate(fake),clean=np.concatenate(off))
        files={k:sha(a.output/k) for k in ('06_model.onnx','06_calibration_nhwc.npy','06_parity_samples.npz')}
        out=dict(status='EXPORT_PASS',source_checkpoint=str(a.checkpoint.resolve()),source_sha256=source_hash,calibrated_sha256=cal_hash,training_report_sha256=sha(a.training_report),best_epoch=meta['selected_epoch'],best_miou=meta['best_miou'],parameter_count=sum(v.numel() for v in m.parameters()),weight_policy='fp32_master_no_projection',environment=env(),onnx=info,onnx_sha256=files['06_model.onnx'],files=files,calibration_paths=paths(calib),calibration_digest=digest(calib),parity_paths=paths(held),preprocessing=dict(mean=mean.tolist(),std=std.tolist(),max_abs=prep_error),parity=parity,fake_vs_clean=shift,warning='Clean export does not preserve fixed QAT grid; converter recalibrates.')
        write_json(report,out);print(json.dumps({k:out[k] for k in ('status','best_epoch','best_miou','parameter_count','onnx','fake_vs_clean')},indent=2),flush=True)
    except Exception as e:
        write_json(report,dict(status='FAIL',error=str(e)));raise
if __name__=='__main__':main()
