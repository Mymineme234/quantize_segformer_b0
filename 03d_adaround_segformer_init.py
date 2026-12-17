#!/usr/bin/env python3
"""Sequential asymmetric AdaRound for all Conv2d/Linear, with disjoint train holdout."""
import argparse,math,hashlib
from segformer_stage03_common import *

class StopCapture(Exception):pass

def crop_pair(m,x,ref,patch_size,tokens,rng):
    if x.shape!=ref.shape or x.shape[0]!=1:raise RuntimeError('Teacher/student shape mismatch')
    if isinstance(m,nn.Linear):
        x=x.reshape(-1,x.shape[-1]);ref=ref.reshape(-1,ref.shape[-1]);ids=torch.tensor(rng.sample(range(len(x)),min(tokens,len(x))),device=x.device)
        return x[ids],ref[ids]
    if m.padding_mode!='zeros' or isinstance(m.padding,str):raise RuntimeError('Unsupported convolution padding')
    kh,kw=m.kernel_size;sh,sw=m.stride;ph,pw=m.padding;dh,dw=m.dilation;eh,ew=dh*(kh-1)+1,dw*(kw-1)+1
    h,w=x.shape[-2:];oh=(h+2*ph-eh)//sh+1;ow=(w+2*pw-ew)//sw+1
    # patch_size is max output-side extent, not input crop. Match global output lattice exactly.
    nh,nw=min(oh,patch_size),min(ow,patch_size);i,j=rng.randrange(oh-nh+1),rng.randrange(ow-nw+1)
    def crop(t):
        t=F.pad(t,(pw,pw,ph,ph));return t[...,i*sh:(i+nh-1)*sh+eh,j*sw:(j+nw-1)*sw+ew]
    return crop(x),crop(ref)

def reconstruct(m,x,w):
    if isinstance(m,nn.Linear):return F.linear(x,w,m.bias.detach() if m.bias is not None else None)
    return F.conv2d(x,w,m.bias.detach() if m.bias is not None else None,m.stride,0,m.dilation,m.groups)

def capture(m,layer,x):
    found=[]
    def hook(mod,args):
        if len(args)!=1 or not torch.is_tensor(args[0]):raise RuntimeError('Unexpected affine inputs')
        found.append(args[0].detach());raise StopCapture()
    h=layer.register_forward_pre_hook(hook)
    try:
        try:m(pixel_values=x)
        except StopCapture:pass
    finally:h.remove()
    if len(found)!=1:raise RuntimeError('Layer not reached')
    return found[0]

def optimize(m,x,t,a):
    q=m.weight_quantizer;w=m.weight.detach().float().clone();s=q.scale.detach().clone();s=s.reshape((-1,)+(1,)*(w.ndim-1)) if q.channels else s
    if not torch.isfinite(s).all() or (s<=0).any() or (q.zero_point!=0).any():raise RuntimeError('Invalid weight grid')
    with torch.no_grad():
        rne=q(w).detach();codes=rne/s;lattice=float((codes-codes.round()).abs().max());nom=(w/s).round().clamp(-127,127);grid=float((codes.round()-nom).abs().max())
        if lattice>0.002 or grid>1 or codes.round().min()<-127 or codes.round().max()>127:raise RuntimeError('RNE grid mismatch')
    floor=(w/s).floor();lo=floor.clamp(-127,127);hi=(floor+1).clamp(-127,127);frac=(w/s-floor).clamp(0,1)
    alpha=nn.Parameter(torch.logit(((frac+.1)/1.2).clamp(1e-6,1-1e-6)));opt=torch.optim.Adam([alpha],lr=a.lr)
    dev=w.device;n=len(x)-a.holdout;ener=t.flatten(1).square().mean(1).clamp_min(1e-8)
    def err(weights,ids):
        y=reconstruct(m,x[ids].to(dev),weights);target=t[ids].to(dev);return ((y-target).flatten(1).square().mean(1)/ener[ids].to(dev)).mean()
    @torch.no_grad()
    def score(weights):return sum(float(err(weights,slice(i,i+1))) for i in range(n,len(x)))/a.holdout
    baseline=score(rne);rng=torch.Generator().manual_seed(a.seed)
    if not math.isfinite(baseline):raise RuntimeError('Nonfinite RNE holdout')
    for step in range(a.iterations):
        ids=torch.randint(n,(a.micro_batch,),generator=rng);h=(1.2*alpha.sigmoid()-.1).clamp(0,1);loss=err((lo+h*(hi-lo))*s,ids);p=(step+1)/a.iterations
        if p>.2:
            beta=2+9*(1+math.cos(math.pi*(p-.2)/.8));loss=loss+a.regularizer*(1-(2*h-1).abs().pow(beta)).mean()
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite AdaRound loss')
        opt.zero_grad(set_to_none=True);loss.backward()
        if alpha.grad is None or not torch.isfinite(alpha.grad).all():raise RuntimeError('Invalid rounding gradient')
        opt.step()
    with torch.no_grad():
        h=(1.2*alpha.sigmoid()-.1).clamp(0,1);hard=(lo+(h>=.5).float()*(hi-lo))*s;actual=q(hard).detach();projection=float(((actual-hard).abs()/s).max());candidate=score(actual);changed=int(((actual-rne).abs()>s*.5).sum());accepted=math.isfinite(candidate) and math.isfinite(projection) and projection<=.002 and changed>0 and candidate<baseline*(1-a.min_relative_improvement)
        if accepted:m.weight.copy_(hard)
        else:m.weight.copy_(w)
        selected=actual if accepted else rne;reproj=float(((q(m.weight)-selected).abs()/s).max())
        if not math.isfinite(reproj) or reproj>.002 or not torch.equal(q.scale,s.reshape(q.scale.shape)):raise RuntimeError('Selected grid not preserved')
    return dict(rne_holdout_nmse=baseline,adaround_holdout_nmse=candidate if math.isfinite(candidate) else None,accepted=accepted,changed_codes=changed if accepted else 0,candidate_changed_codes=changed,candidate_projection_max_lsb=projection if math.isfinite(projection) else None,reprojection_max_lsb=reproj,lattice_max_lsb=lattice,nominal_max_diff_lsb=grid,selection_reason='adaround_improved' if accepted else 'rne_retained')

def global_compare(teacher,student,xs):
    rs=[]
    with torch.no_grad():
        for x in xs:rs.append(compare(get_logits(teacher,x),get_logits(student,x)))
    return mean_compare(rs)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','manifest','calibrated-checkpoint','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--samples',type=int,default=64);p.add_argument('--holdout',type=int,default=16);p.add_argument('--global-holdout',type=int,default=16);p.add_argument('--patch-size',type=int,default=16,help='Maximum spatial output crop per side');p.add_argument('--tokens',type=int,default=256);p.add_argument('--iterations',type=int,default=150);p.add_argument('--micro-batch',type=int,default=2);p.add_argument('--lr',type=float,default=.01);p.add_argument('--regularizer',type=float,default=.01);p.add_argument('--min-relative-improvement',type=float,default=0.);p.add_argument('--max-layers',type=int,default=0,help='Debug only; partial checkpoint is flagged');p.add_argument('--seed',type=int,default=93);a=p.parse_args()
    if not (0<a.holdout<a.samples and min(a.global_holdout,a.patch_size,a.tokens,a.iterations,a.micro_batch)>0 and a.lr>0 and a.regularizer>=0 and 0<=a.min_relative_improvement<1 and a.max_layers>=0):p.error('Invalid AdaRound options')
    a.output.mkdir(parents=True,exist_ok=True);dest=a.output/'03d_adaround_qat_init_state_dict.pt';report=a.output/'03d_adaround_report.json'
    if dest.exists():raise FileExistsError(dest)
    try:
        seed_all(a.seed);m,meta=restore(a.model,a.calibrated_checkpoint,a.manifest,a.device,True)
        if meta.get('adaround_init'):raise RuntimeError('Expected RNE calibration checkpoint')
        qs=quantizers(m);snap=grid_snapshot(m);select_mode(qs,'fake');teacher=load_model(a.model,a.device).requires_grad_(False);m.requires_grad_(False);mods=dict(m.named_modules());refs=dict(teacher.named_modules());params={n:v.detach().cpu().clone() for n,v in m.named_parameters()}
        excluded=set(meta['calibration']['samples']+meta['calibration']['holdout']);rows=[r for r in rows_from(a.manifest,'training') if str(Path(r['image']).resolve()) not in excluded];picked=choose(rows,a.samples+a.global_holdout,a.seed);local,glob=picked[:a.samples],picked[a.samples:];proc=processor(a.model);xs=[input_tensor(proc,r,'cpu') for r in local];gx=[input_tensor(proc,r,'cpu').to(a.device) for r in glob]
        eligible={n:mod for n,mod in mods.items() if isinstance(mod,(nn.Conv2d,nn.Linear)) and hasattr(mod,'weight_quantizer')}
        if len(eligible)!=72:raise RuntimeError(f'Expected 72 affine layers, got {len(eligible)}')
        order=[];handles=[mod.register_forward_pre_hook(lambda mod,args,n=n:order.append(n)) for n,mod in eligible.items()]
        try:
            with torch.no_grad():get_logits(m,gx[0])
        finally:
            for h in handles:h.remove()
        if len(order)!=len(eligible) or set(order)!=set(eligible):raise RuntimeError('Execution order incomplete or repeated')
        before=global_compare(teacher,m,gx);records=[];selected_names=set();print('Global before:',before,flush=True)
        for i,n in enumerate(order[:a.max_layers or None],1):
            layer=eligible[n];ref=refs[n]
            if type(layer)!=type(ref) or layer.weight.shape!=ref.weight.shape:raise RuntimeError('Affine type/shape mismatch '+n)
            xx=[];tt=[];rng=random.Random(a.seed+i)
            with torch.no_grad():
                for x in xs:
                    x=x.to(a.device);u=capture(m,layer,x);v=capture(teacher,ref,x);u,v=crop_pair(layer,u,v,a.patch_size,a.tokens,rng)
                    # Quantizing zero padding is exact on this affine activation grid.
                    u=layer.input_quantizer(u);target=reconstruct(ref,v,ref.weight.detach());xx.append(u.cpu());tt.append(target.cpu())
            if isinstance(layer,nn.Linear):xx=torch.stack(xx);tt=torch.stack(tt)
            else:xx=torch.cat(xx);tt=torch.cat(tt)
            rec=optimize(layer,xx,tt,a);rec.update(name=n,kind=type(layer).__name__,capture_shape=list(xx.shape),weight_shape=list(layer.weight.shape));records.append(rec)
            if rec['accepted']:selected_names.add(n+'.weight')
            print(f'{i}/{min(len(order),a.max_layers or len(order))} {n} RNE={rec["rne_holdout_nmse"]:.6g} AR={rec["adaround_holdout_nmse"]} accepted={rec["accepted"]} changed={rec["changed_codes"]}',flush=True)
            write_json(a.output/'03d_progress.json',dict(completed=i,records=records))
            del xx,tt
        after=global_compare(teacher,m,gx);check_grid(m,snap)
        for n,v in m.named_parameters():
            if n not in selected_names and not torch.equal(v.detach().cpu(),params[n]):raise RuntimeError('Unexpected weight change '+n)
        partial=len(records)!=len(order);meta=dict(meta,adaround_init=True,adaround_partial=partial,adaround=dict(parent_sha256=sha(a.calibrated_checkpoint),optimization_paths=paths(local[:-a.holdout]),holdout_paths=paths(local[-a.holdout:]),global_holdout_paths=paths(glob),local_sha256=digest(local),global_sha256=digest(glob),options={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},accepted_layers=len(selected_names)))
        select_mode(qs,'off');state_save(dest,m,meta);result=dict(status='ADAROUND_PARTIAL' if partial else 'ADAROUND_INIT_PASS',checkpoint=str(dest),checkpoint_sha256=sha(dest),adaround=meta['adaround'],optimized_layers=len(records),accepted_layers=len(selected_names),changed_codes=sum(r['changed_codes'] for r in records),before=before,after=after,records=records,warning='Local holdout improvements do not guarantee end-to-end mIoU improvement; compare both checkpoints in Stage04.')
        write_json(report,result);print(json.dumps({k:result[k] for k in ('optimized_layers','accepted_layers','changed_codes','before','after')},indent=2));print(result['status'],flush=True)
    except Exception as e:
        if dest.exists():dest.unlink()
        write_json(report,dict(status='FAIL',error=str(e)));raise
if __name__=='__main__':main()
