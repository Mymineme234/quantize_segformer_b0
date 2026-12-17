#!/usr/bin/env python3
"""Stage 02: inspect original FP32 topology, executed tensor ops, and MACs."""
import argparse, json
from pathlib import Path
from collections import Counter
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from segformer_qat_common import *

class TraceOps(TorchDispatchMode):
    def __init__(self):super().__init__();self.count=Counter();self.examples={};self.matmul_macs=0;self.matmul=[]
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        y=func(*args,**(kwargs or {}));name=str(func);self.count[name]+=1
        if name not in self.examples:
            self.examples[name]={'input':[list(t.shape) for t in args if isinstance(t,torch.Tensor)],'output':list(y.shape) if isinstance(y,torch.Tensor) else None}
        if name.startswith('aten.bmm.'):
            a,b=args[:2];mac=int(a.shape[0]*a.shape[1]*a.shape[2]*b.shape[2]);self.matmul_macs+=mac;self.matmul.append({'a':list(a.shape),'b':list(b.shape),'macs':mac})
        return y

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,default=42);p.add_argument('--samples',type=int,default=2);p.add_argument('--linear-weight',choices=['per-tensor','per-channel'],default='per-tensor');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);report=a.output/'02_graph_audit.json'
    try:
        m=load_model(a.model,a.device);rows,counts=inventory(m);mods=dict(m.named_modules());records={r['name']:r for r in rows};hs=[];paths=[]
        def hook(name):
            def capture(mod,inputs,out):
                x=inputs[0];y=out[0] if isinstance(out,(tuple,list)) else out
                r=records[name];r['calls']=r.get('calls',0)+1;r['input_shape']=list(x.shape) if isinstance(x,torch.Tensor) else [list(t.shape) for t in x];r['output_shape']=list(y.shape)
                if isinstance(mod,nn.Conv2d):r['macs']=int(y.numel()*mod.weight[0].numel())
                if isinstance(mod,nn.Linear):r['macs']=int(y.numel()*mod.in_features)
            return capture
        for name in records:hs.append(mods[name].register_forward_hook(hook(name)))
        tr=TraceOps()
        try:
            with torch.no_grad():
                for i,(path,x) in enumerate(samples(a.model,a.manifest,a.samples,a.seed,a.device)):
                    paths.append(path)
                    if i==0:
                        with tr:y=m(pixel_values=x).logits
                    else:y=m(pixel_values=x).logits
                    if tuple(y.shape)!=(1,150,128,128) or not torch.isfinite(y).all():raise RuntimeError('Invalid logits')
        finally:
            for h in hs:h.remove()
        if any(r.get('calls',0)!=a.samples for r in rows):raise RuntimeError('Incomplete or repeated module coverage')
        softmax_count=sum(v for k,v in tr.count.items() if k.startswith('aten._softmax.') or k.startswith('aten._safe_softmax.'))
        if len(tr.matmul)!=16 or softmax_count!=8:raise RuntimeError(f'Expected 16 attention BMM + 8 softmax; got {len(tr.matmul)} + {softmax_count}. Check eager backend.')
        params=sum(x.numel() for x in m.parameters());affine_macs=sum(r.get('macs',0) for r in rows)
        if params!=3752694:raise RuntimeError(f'Unexpected parameter count {params}')
        prepare(m,a.linear_weight);qi=q_inventory(m);groups=dict(Counter(r['group'] for r in qi))
        for r in rows:
            print(f"{r['kind']:10s} {r['name']:78s} {str(r['input_shape']):25s} -> {r['output_shape']}",flush=True)
        data=dict(status='GRAPH_AUDIT_PASS',version=VERSION,common_sha256=sha(Path(__file__).with_name('segformer_qat_common.py')),source=provenance(a.model),environment=env(),manifest_sha256=sha(a.manifest),samples=paths,counts=counts,parameters=params,input_shape=[1,3,512,512],output_shape=[1,150,128,128],affine_macs=affine_macs,attention_matmul_macs=tr.matmul_macs,total_counted_macs=affine_macs+tr.matmul_macs,mac_scope='Conv2d + Linear + attention BMM only; excludes non-MAC ops',attention_matmul=tr.matmul,aten_counts=dict(tr.count),aten_examples=tr.examples,modules=rows,linear_weight=a.linear_weight,planned_quantizers=qi,groups=groups)
        write_json(report,data);print(json.dumps({k:data[k] for k in ('counts','parameters','affine_macs','attention_matmul_macs','total_counted_macs','groups')},indent=2));print('GRAPH_AUDIT_PASS',flush=True)
    except Exception as e:write_json(report,{'status':'FAIL','error':str(e)});raise
if __name__=='__main__':main()
