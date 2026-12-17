#!/usr/bin/env python3
"""Stage 02a: insert INT8 fake quantizers and verify graph before calibration."""
import argparse,json,copy
from pathlib import Path
from collections import Counter
import torch
from segformer_qat_common import *

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--samples',type=int,default=2);p.add_argument('--seed',type=int,default=43);p.add_argument('--check-backward',action='store_true');p.add_argument('--rewrite-max-abs',type=float,default=0.01);p.add_argument('--rewrite-nmse',type=float,default=1e-8);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);report=a.output/'02a_prepare_report.json';dest=a.output/'02a_prepared_state_dict.pt'
    if dest.exists():raise FileExistsError(f'Refusing overwrite: {dest}')
    try:
        audit=json.loads(a.audit.read_text());source=provenance(a.model);common_hash=sha(Path(__file__).with_name('segformer_qat_common.py'))
        if audit['status']!='GRAPH_AUDIT_PASS' or audit['version']!=VERSION or audit['source']!=source or audit['common_sha256']!=common_hash or audit['environment']!=env() or audit['manifest_sha256']!=sha(a.manifest):raise RuntimeError('Stage 02 lineage mismatch')
        m=load_model(a.model,a.device);orig={n:(tuple(v.shape),str(v.dtype)) for n,v in m.named_parameters()};original_state={n:v.detach().cpu().clone() for n,v in m.state_dict().items()}
        xs=list(samples(a.model,a.manifest,a.samples,a.seed,a.device))
        with torch.no_grad():refs=[m(pixel_values=x).logits.detach().clone() for _,x in xs]
        if any(tuple(y.shape)!=(1,150,128,128) or not torch.isfinite(y).all() for y in refs):raise RuntimeError('Invalid reference')
        prepare(m,audit['linear_weight']);q=quantizers(m);qi=q_inventory(m)
        if qi!=audit['planned_quantizers']:raise RuntimeError('Inserted quantizers differ from audit')
        if orig!={n:(tuple(v.shape),str(v.dtype)) for n,v in m.named_parameters()}:raise RuntimeError('Parameter topology changed')
        def weights_unchanged():
            for n,v in original_state.items():
                if not torch.equal(m.state_dict()[n].detach().cpu(),v):raise RuntimeError(f'Original tensor changed: {n}')
        def run(mode):
            set_mode(m,mode);rs=[]
            with torch.no_grad():
                for (path,x),ref in zip(xs,refs):
                    v=compare(ref,m(pixel_values=x).logits);v['image']=path;rs.append(v);print(mode,v,flush=True)
            return rs
        off=run('off')
        if any(r['max_abs']>1e-5 for r in off):raise RuntimeError('Disabled Fake-Q changed FP32 output')
        # Temporary sample-based observers ONLY for smoke test, not production scales.
        observe=run('observe')
        if any(r['max_abs']>a.rewrite_max_abs or r['nmse']>a.rewrite_nmse for r in observe):raise RuntimeError('Explicit attention/norm/residual/decoder equations failed parity')
        finalize(m);coverage={n:v.calls for n,v in q.items()};scales={n:{'min':float(v.scale.min()),'max':float(v.scale.max()),'zero_point_min':int(v.zero_point.min()),'zero_point_max':int(v.zero_point.max())} for n,v in q.items()}
        fake=run('fake')
        grad={'checked':False}
        if a.check_backward:
            m.zero_grad(set_to_none=True);x=xs[0][1];y=m(pixel_values=x).logits;loss=y.float().square().mean();loss.backward()
            bad=[n for n,p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()];nonzero=sum(p.grad is not None and bool(p.grad.ne(0).any()) for p in m.parameters())
            if bad or not nonzero:raise RuntimeError(f'Invalid QAT gradient: {bad}')
            grad={'checked':True,'loss':float(loss.detach()),'parameters_with_nonzero_grad':nonzero};m.zero_grad(set_to_none=True)
        # Export stripping verified on separately rebuilt model, no deepcopy of patched methods.
        set_mode(m,'off');weights_unchanged();reset(m)
        meta=dict(version=VERSION,source=source,common_sha256=common_hash,environment=env(),linear_weight=audit['linear_weight'],audit_sha256=sha(a.audit),manifest_sha256=sha(a.manifest),calibrated=False,prepared=True,quantizers=qi,input_shape=[1,3,512,512],output_shape=[1,150,128,128])
        state_save(dest,m,meta)
        restored,_=restore_prepared(a.model,dest,a.device);strip_fake_quant(restored);restored.eval()
        if set(restored.state_dict())!=set(original_state):raise RuntimeError('Export stripping state keys mismatch')
        with torch.no_grad():strip=compare(refs[0],restored(pixel_values=xs[0][1]).logits)
        if strip['max_abs']>1e-5:raise RuntimeError('Stripped model differs from FP32')
        del restored
        data=dict(status='QAT_PREPARE_PASS',version=VERSION,checkpoint=str(dest),checkpoint_sha256=sha(dest),meta=meta,parameters=sum(p.numel() for p in m.parameters()),quantizers=len(q),groups=dict(Counter(v.group for v in q.values())),off_parity=off,observe_parity=observe,temporary_fake_quant_smoke=fake,temporary_observer_coverage=coverage,temporary_scales=scales,gradient=grad,strip_parity=strip,warning='Temporary smoke scales reset before saving; stage03 must calibrate. Fake-Q simulates tensor quantization, not bit-exact LiteRT integer kernels.')
        write_json(report,data);print(json.dumps({k:data[k] for k in ('parameters','quantizers','groups','gradient','strip_parity')},indent=2));print('QAT_PREPARE_PASS',flush=True)
    except Exception as e:
        if dest.exists():dest.unlink()
        write_json(report,{'status':'FAIL','error':str(e)});raise
if __name__=='__main__':main()
