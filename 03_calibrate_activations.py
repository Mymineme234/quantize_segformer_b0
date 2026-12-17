#!/usr/bin/env python3
"""Min/max calibration on ADE20K train; independent fake-Q diagnostics."""
import argparse
from collections import defaultdict
from segformer_stage03_common import *

class Diagnostics:
    def __init__(self,qs,stride):
        self.stats={};self.extra={};self.handles=[];self.stride=stride
        for n,q in qs.items():
            if q.role=='activation':self.handles.append(q.register_forward_hook(self.hook(n)))
    def hook(self,n):
        def fn(q,args,out):
            if q.mode!='fake':return
            x=args[0].detach().float();y=out.detach().float()
            # Diagnostics only, deterministic subsampling; do not modify calibration.
            v=x.reshape(-1)[::self.stride];w=y.reshape(-1)[::self.stride];codes=torch.round(v/q.scale)+q.zero_point
            s=torch.stack([((codes< -128)|(codes>127)).sum().float(),(w==0).sum().float(),torch.tensor(v.numel(),device=v.device,dtype=torch.float32),(v-w).square().sum(),v.square().sum()]).double()
            if n.endswith('.q_prob'):
                # Sample entire rows, preserving sum of probabilities.
                r=y.reshape(-1,y.shape[-1])[::self.stride];rs=r.sum(-1);e=torch.stack([(rs-1).abs().sum(),(rs==0).sum().float(),torch.tensor(rs.numel(),device=y.device,dtype=torch.float32)]).double()
                self.extra[n]=self.extra.get(n,torch.zeros_like(e))+e
            if n not in self.stats:self.stats[n]=s
            else:self.stats[n]+=s
        return fn
    def close(self):
        for h in self.handles:h.remove()
    def report(self):
        out={}
        for n,s in self.stats.items():
            a,b,c,d,e=s.cpu().tolist();out[n]=dict(sampled_values=int(c),clipped_fraction=a/c,zero_fraction=b/c,nmse=d/max(e,1e-12))
        for n,s in self.extra.items():
            a,b,c=s.cpu().tolist();out[n].update(mean_row_sum_abs_error=a/c,all_zero_row_fraction=b/c,sampled_rows=int(c))
        return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','manifest','prepared-checkpoint','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--samples',type=int,default=256);p.add_argument('--holdout',type=int,default=16);p.add_argument('--seed',type=int,default=73);p.add_argument('--diagnostic-stride',type=int,default=32);a=p.parse_args()
    if min(a.samples,a.holdout,a.diagnostic_stride)<1:p.error('Positive counts required')
    a.output.mkdir(parents=True,exist_ok=True);dest=a.output/'03_calibrated_state_dict.pt';report=a.output/'03_calibration_report.json'
    if dest.exists():raise FileExistsError(dest)
    try:
        seed_all(a.seed);m,meta=restore(a.model,a.prepared_checkpoint,a.manifest,a.device,False);qs=quantizers(m);original={n:v.detach().cpu().clone() for n,v in m.named_parameters()}
        picked=choose(rows_from(a.manifest,'training'),a.samples+a.holdout,a.seed);cal,hold=picked[:a.samples],picked[a.samples:];proc=processor(a.model)
        reset(m);select_mode(qs,'observe')
        with torch.no_grad():
            for i,r in enumerate(cal,1):
                get_logits(m,input_tensor(proc,r,a.device))
                if i%32==0 or i==len(cal):print(f'Calibration {i}/{len(cal)}',flush=True)
        coverage={n:q.calls for n,q in qs.items()}
        if any(v<a.samples for v in coverage.values()):raise RuntimeError('Incomplete observer coverage')
        finalize(m);validate_q(m);snap=grid_snapshot(m)
        stats=Diagnostics(qs,a.diagnostic_stride);rs=[]
        try:
            with torch.no_grad():
                for r in hold:
                    x=input_tensor(proc,r,a.device);select_mode(qs,'off');ref=get_logits(m,x);select_mode(qs,'fake');rs.append(compare(ref,get_logits(m,x)))
        finally:stats.close()
        check_grid(m,snap)
        if any(not torch.equal(v,m.state_dict()[n].detach().cpu()) for n,v in original.items()):raise RuntimeError('Parameters changed in calibration')
        diagnostic=stats.report();groups={}
        for g in GROUPS:
            names=[n for n,q in qs.items() if q.group==g and n in diagnostic];total=sum(diagnostic[n]['sampled_values'] for n in names)
            groups[g]=dict(quantizers=sum(q.group==g for q in qs.values()),sampled_clipped_fraction=sum(diagnostic[n]['clipped_fraction']*diagnostic[n]['sampled_values'] for n in names)/max(1,total),worst_clipped=max((diagnostic[n]['clipped_fraction'] for n in names),default=0.))
        calibration=dict(method='fp32_minmax_static',seed=a.seed,samples=paths(cal),holdout=paths(hold),samples_sha256=digest(cal),holdout_sha256=digest(hold),parent_sha256=sha(a.prepared_checkpoint))
        meta=dict(meta,calibrated=True,calibration=calibration);select_mode(qs,'off');state_save(dest,m,meta)
        result=dict(status='CALIBRATION_PASS',checkpoint=str(dest),checkpoint_sha256=sha(dest),calibration=calibration,coverage=coverage,groups=groups,holdout=mean_compare(rs),diagnostics=diagnostic,grids={n:dict(scale_min=float(q.scale.min()),scale_max=float(q.scale.max()),zero_point_min=int(q.zero_point.min()),zero_point_max=int(q.zero_point.max())) for n,q in qs.items()},warning='Min/max calibration is a reproducible baseline; sampled diagnostics are not integer-kernel parity.')
        write_json(report,result);print(json.dumps({'quantizers':len(qs),'holdout':result['holdout'],'groups':groups},indent=2),flush=True)
        print('Most clipped:',sorted(diagnostic.items(),key=lambda a:a[1]['clipped_fraction'],reverse=True)[:10],flush=True)
        print('Softmax row diagnostics:',{n:v for n,v in diagnostic.items() if n.endswith('.q_prob')},flush=True)
        print('LayerNorm q_eps zero fraction (RSQRT guard proxy):',sorted([(n,v['zero_fraction']) for n,v in diagnostic.items() if n.endswith('.q_eps')],key=lambda v:v[1],reverse=True)[:10],flush=True)
        print('CALIBRATION_PASS',flush=True)
    except Exception as e:
        if dest.exists():dest.unlink()
        write_json(report,dict(status='FAIL',error=str(e)));raise
if __name__=='__main__':main()
