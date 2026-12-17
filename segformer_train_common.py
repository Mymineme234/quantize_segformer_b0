"""Stages 04/05: fixed-grid QAT, compatible with unchanged stages 02/03."""
from __future__ import annotations
import argparse,csv,math,os,time,random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from segformer_stage03_common import *


def atomic_torch(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');torch.save(obj,tmp);tmp.replace(path)

def read_mask(row):
    with Image.open(row['mask']) as im: gt=np.array(im)
    if gt.ndim!=2 or gt.min()<0 or gt.max()>150: raise RuntimeError('Invalid mask '+row['mask'])
    return gt

def manifest_pair(train,val):
    tr=rows_from(train,'training');va=rows_from(val,'validation')
    if set(paths(tr))&set(paths(va)):raise RuntimeError('Train/val overlap')
    return tr,va

def selection_rows(rows,count,seed):
    return choose(rows,count,seed) if count else rows

def save_conf(path,cm):np.save(path,cm)

class TrainDataset(Dataset):
    def __init__(self,rows,model,seed,flip):
        self.rows=rows;self.proc=processor(model);self.seed=seed;self.flip=flip;self.epoch=0
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i];x=input_tensor(self.proc,row,'cpu')[0];gt=read_mask(row)
        # Resize IDs with nearest-neighbour only. Never interpolate class IDs.
        y=np.array(Image.fromarray(gt.astype(np.uint8)).resize((512,512),Image.Resampling.NEAREST),dtype=np.int64)
        y=np.where(y==0,255,y-1);y=torch.from_numpy(y)
        if self.flip and random.Random(self.seed+1000003*self.epoch+i).random()<.5:x=x.flip(-1);y=y.flip(-1)
        return x,y

def logits(m,x,**kw):
    out=m(pixel_values=x,**kw).logits
    if tuple(out.shape)!=(x.shape[0],150,128,128):raise RuntimeError(f'Unexpected logits shape {out.shape}')
    if not torch.isfinite(out).all():raise RuntimeError('Nonfinite logits')
    return out

@torch.no_grad()
def evaluate(models,rows,proc,device,log_every=100):
    # models: {name: model}; caller sets fake/off explicitly. Same original masks.
    cms={k:np.zeros((150,150),dtype=np.int64) for k in models};sums={k:dict(nmse=0.,agreement=0.,mean_abs=0.,max_abs=0.) for k in models}
    for m in models.values():m.eval()
    for i,row in enumerate(rows,1):
        x=input_tensor(proc,row,device);gt=read_mask(row);ref=None
        for k,m in models.items():
            y=logits(m,x);update(cms[k],y,gt)
            if ref is None:ref=y
            c=compare(ref,y)
            for j in ('nmse','agreement','mean_abs'):sums[k][j]+=c[j]
            sums[k]['max_abs']=max(sums[k]['max_abs'],c['max_abs'])
        if log_every and (i%log_every==0 or i==len(rows)):
            print(f'VAL {i}/{len(rows)} | '+' | '.join(f'{k}={100*metrics(v)["mIoU"]:.4f}' for k,v in cms.items()),flush=True)
    out={}
    for k,cm in cms.items():
        d=sums[k];out[k]=metrics(cm)|{j:d[j]/len(rows) for j in ('nmse','agreement','mean_abs')}|{'max_abs':d['max_abs']}
    return out,cms

def same_calibration(m,meta,cal,calmeta,calpath):
    if meta['calibration']!=calmeta['calibration']:raise RuntimeError('Calibration lineage mismatch')
    check_grid(m,grid_snapshot(cal))
    if meta.get('adaround_init') and (meta.get('adaround_partial') or meta['adaround']['parent_sha256']!=sha(calpath)):
        raise RuntimeError('AdaRound lineage mismatch or partial checkpoint')

def ce_loss(y,labels):
    up=F.interpolate(y,size=labels.shape[-2:],mode='bilinear',align_corners=False)
    valid=labels.ne(255);n=valid.sum()
    # A completely ignored batch cannot produce a meaningful CE update.
    if not bool(n):raise RuntimeError('Batch has no valid ADE20K labels')
    return F.cross_entropy(up,labels,ignore_index=255,reduction='sum')/n

def relative_mse(s,t):
    if s.shape!=t.shape:raise RuntimeError(f'KD shape mismatch {s.shape} {t.shape}')
    d=(s.float()-t.detach().float()).flatten(1).square().mean(1)
    e=t.detach().float().flatten(1).square().mean(1).clamp_min(1e-6)
    return (d/e).mean()

def sample_rows(x,n):
    # [B,...,N,C] -> [B,...,sampled N,C], identical deterministic indices on both models.
    if x.ndim<3:raise RuntimeError('Expected tensor with token axis')
    length=x.shape[-2];idx=torch.arange(min(n,length),device=x.device)*length//min(n,length)
    return x.index_select(-2,idx)

def pixel_kl(s,t,labels,temp):
    # At native 128x128 logits resolution; fractional valid-label area masks ignored pixels.
    valid=F.interpolate(labels.ne(255).float().unsqueeze(1),size=s.shape[-2:],mode='area')[:,0]
    p=F.softmax(t.detach().float()/temp,dim=1);logp=F.log_softmax(s.float()/temp,dim=1)
    kl=F.kl_div(logp,p,reduction='none').sum(1).clamp_min(0)
    return (kl*valid).sum()/valid.sum().clamp_min(1)*temp**2

class KD:
    """Teacher original eager FP32; student actual post-Fake-Q attention and LayerNorm outputs."""
    def __init__(self,teacher,student,norm_tokens,attention_rows):
        self.teacher=teacher.eval().requires_grad_(False);self.student=student;self.h=[];self.s={};self.t={};self.enabled=False
        sm=dict(student.named_modules());tm=dict(teacher.named_modules())
        self.norm_names=[n for n,m in sm.items() if isinstance(m,nn.LayerNorm)]
        self.att_names=[n for n,m in sm.items() if kind(m)=='attention']
        if len(self.norm_names)!=30 or len(self.att_names)!=8:raise RuntimeError('KD inventory mismatch')
        def put(dst,key,x):
            if key in dst:raise RuntimeError('Repeated KD capture '+key)
            dst[key]=x
        def norm_hook(dst,key):
            def f(m,args,out):
                if self.enabled:put(dst,key,sample_rows(out,norm_tokens))
            return f
        for n in self.norm_names:
            self.h.extend([sm[n].register_forward_hook(norm_hook(self.s,n)),tm[n].register_forward_hook(norm_hook(self.t,n))])
        def att_student(key):
            def f(m,args,out):
                if self.enabled:
                    if out.ndim!=4:raise RuntimeError('Expected B,H,Q,K attention')
                    put(self.s,key,sample_rows(out,attention_rows))
            return f
        def att_teacher(key):
            def f(m,args,out):
                if self.enabled:
                    if not isinstance(out,(tuple,list)) or len(out)<2 or not torch.is_tensor(out[1]) or out[1].ndim!=4:raise RuntimeError('Teacher did not expose eager attention '+key)
                    put(self.t,key,sample_rows(out[1],attention_rows))
            return f
        for n in self.att_names:
            self.h.extend([sm[n].q_prob.register_forward_hook(att_student(n)),tm[n].register_forward_hook(att_teacher(n))])
        def features(dst):
            def f(m,args,kw):
                if not self.enabled:return
                fs=args[0] if args else kw.get('encoder_hidden_states')
                if not isinstance(fs,(tuple,list)) or len(fs)!=4:raise RuntimeError('Expected 4 decoder input features')
                for i,x in enumerate(fs):
                    if x.ndim!=4:raise RuntimeError('Expected BCHW features')
                    put(dst,'feature'+str(i),x)
            return f
        self.h.extend([student.decode_head.register_forward_pre_hook(features(self.s),with_kwargs=True),teacher.decode_head.register_forward_pre_hook(features(self.t),with_kwargs=True)])
    def compute(self,x,labels,temp):
        self.s.clear();self.t.clear();self.enabled=True
        try:
            with torch.no_grad():t=logits(self.teacher,x,output_attentions=True)
            s=logits(self.student,x)
            expected=set(self.norm_names+self.att_names+['feature'+str(i) for i in range(4)])
            if set(self.s)!=expected or set(self.t)!=expected:raise RuntimeError(f'KD capture incomplete student={expected-set(self.s)} teacher={expected-set(self.t)}')
            def avg(names):return torch.stack([relative_mse(self.s[n],self.t[n]) for n in names]).mean()
            terms={'logits':pixel_kl(s,t,labels,temp),'feature':avg(['feature'+str(i) for i in range(4)]),'attention':avg(self.att_names),'norm':avg(self.norm_names)}
            return s,terms
        finally:self.enabled=False;self.s.clear();self.t.clear()
    def close(self):
        for h in self.h:h.remove()
        self.h.clear();self.s.clear();self.t.clear()

@torch.no_grad()
def weight_diagnostics(m):
    total=0;saturated=0
    for mod in m.modules():
        if isinstance(mod,(nn.Conv2d,nn.Linear)) and hasattr(mod,'weight_quantizer'):
            q=mod.weight_quantizer;w=mod.weight.detach();scale=q.scale.reshape((-1,)+(1,)*(w.ndim-1)) if q.channels else q.scale
            code=(w/scale).round();saturated+=int(((code< -127)|(code>127)).sum());total+=w.numel()
    return dict(weight_codes_outside_grid=saturated,weight_count=total,weight_clipped_fraction=saturated/max(total,1))

@torch.no_grad()
def norm_diagnostics(m,rows,proc,device):
    stats={};handles=[]
    def hook(name):
        def f(q,args,out):
            x=args[0].detach().float().reshape(-1)[::32];y=out.detach().float().reshape(-1)[::32];c=(x/q.scale).round()+q.zero_point
            v=torch.stack([((c< -128)|(c>127)).sum().float(),(y==0).sum().float(),torch.tensor(x.numel(),device=x.device,dtype=torch.float32),(x-y).square().sum(),x.square().sum()]).double()
            stats[name]=stats.get(name,torch.zeros_like(v))+v
        return f
    for n,q in quantizers(m).items():
        if n.endswith(('.q_eps','.q_rsqrt')):handles.append(q.register_forward_hook(hook(n)))
    try:
        for row in rows:logits(m,input_tensor(proc,row,device))
    finally:
        for h in handles:h.remove()
    result={}
    for n,v in stats.items():
        c,z,k,d,e=v.cpu().tolist();result[n]=dict(clipped_fraction=c/k,zero_fraction=z/k,nmse=d/max(e,1e-12),samples=int(k))
    if len(result)!=60:raise RuntimeError('Incomplete LayerNorm diagnostics')
    return result

def bn_snapshot(m):
    return {n+'.'+k:getattr(mod,k).detach().cpu().clone() for n,mod in m.named_modules() if isinstance(mod,nn.modules.batchnorm._BatchNorm) for k in ('running_mean','running_var','num_batches_tracked') if getattr(mod,k,None) is not None}

def check_bn(m,snap):
    for n,v in bn_snapshot(m).items():
        if n not in snap or not torch.equal(v,snap[n]):raise RuntimeError('BN stats changed '+n)

def lr_factor(step,total,warmup,min_ratio):
    if warmup and step<warmup:return (step+1)/warmup
    p=(step-warmup)/max(1,total-warmup-1);p=min(1,max(0,p))
    return min_ratio+(1-min_ratio)*(1+math.cos(math.pi*p))/2

def train_parser(phase):
    p=argparse.ArgumentParser(description='Full fake INT8 '+phase)
    for k in ('model','train-manifest','val-manifest','calibrated-checkpoint','init-checkpoint','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--epochs',type=int,default=15 if phase=='05b' else 20);p.add_argument('--batch',type=int,default=2);p.add_argument('--accum',type=int,default=2);p.add_argument('--lr',type=float,default=5e-5 if phase=='05b' else 2e-5);p.add_argument('--lrf',type=float,default=.1);p.add_argument('--warmup-epochs',type=float,default=1.);p.add_argument('--weight-decay',type=float,default=.0001);p.add_argument('--grad-clip',type=float,default=1.);p.add_argument('--workers',type=int,default=4);p.add_argument('--threads',type=int,default=2);p.add_argument('--seed',type=int,default=42);p.add_argument('--train-samples',type=int,default=0);p.add_argument('--val-samples',type=int,default=0);p.add_argument('--val-seed',type=int,default=83);p.add_argument('--flip',action=argparse.BooleanOptionalAction,default=False);p.add_argument('--resume',action='store_true');p.add_argument('--log-every',type=int,default=100);p.add_argument('--diagnostic-samples',type=int,default=16)
    if phase=='05d':
        p.add_argument('--temperature',type=float,default=2.);p.add_argument('--logits-kd',type=float,default=.5);p.add_argument('--feature-kd',type=float,default=.25);p.add_argument('--attention-kd',type=float,default=.1);p.add_argument('--norm-kd',type=float,default=.25);p.add_argument('--norm-tokens',type=int,default=128);p.add_argument('--attention-rows',type=int,default=64);p.add_argument('--kd-end-ratio',type=float,default=.3)
    return p

def training_main(phase):
    p=train_parser(phase);a=p.parse_args()
    if min(a.epochs,a.batch,a.accum,a.threads,a.log_every)<1 or min(a.workers,a.train_samples,a.val_samples,a.diagnostic_samples)<0 or not (a.lr>0 and 0<a.lrf<=1 and a.weight_decay>=0 and a.grad_clip>0 and a.warmup_epochs>=0):p.error('Invalid training options')
    if phase=='05d' and (min(a.temperature,a.norm_tokens,a.attention_rows)<=0 or min(a.logits_kd,a.feature_kd,a.attention_kd,a.norm_kd)<0 or not 0<=a.kd_end_ratio<=1):p.error('Invalid KD options')
    a.output.mkdir(parents=True,exist_ok=True);report=a.output/f'{phase}_report.json';best=a.output/(phase+('_qat_best_state_dict.pt' if phase=='05b' else '_qat_kd_best_state_dict.pt'))
    last=a.output/(phase+('_qat_last_state_dict.pt' if phase=='05b' else '_qat_kd_last_state_dict.pt'));resume=a.output/f'{phase}_resume.pt';working=a.output/f'{phase}_best_epoch000.pt'
    if not a.resume and (any(x.exists() for x in (best,last,resume,working)) or list(a.output.glob(f'{phase}_best_epoch*.pt'))):raise FileExistsError('Use a new output directory or --resume')
    if a.resume and best.exists():raise RuntimeError('Phase already completed; final best exists')
    kd=None
    try:
        seed_all(a.seed);torch.set_num_threads(a.threads);tr,va=manifest_pair(a.train_manifest,a.val_manifest);tr=selection_rows(tr,a.train_samples,a.seed);va=selection_rows(va,a.val_samples,a.val_seed)
        cal,cm=restore(a.model,a.calibrated_checkpoint,a.train_manifest,'cpu',True)
        if cm.get('adaround_init') or cm.get('training_phase'):raise RuntimeError('Expected original RNE calibration')
        m,meta=restore(a.model,a.init_checkpoint,a.train_manifest,a.device,True);same_calibration(m,meta,cal,cm,a.calibrated_checkpoint);del cal
        if phase=='05b':
            if not meta.get('stage04_selection') or meta.get('training_phase'):raise RuntimeError('Expected selected Stage04 checkpoint')
        else:
            if meta.get('training_phase')!='05b' or not meta.get('training_complete'):raise RuntimeError('Expected completed 05b best checkpoint')
        if meta.get('validation_manifest_sha256')!=sha(a.val_manifest):raise RuntimeError('Validation manifest lineage mismatch')
        if meta.get('validation_paths')!=paths(va):raise RuntimeError('Validation sample mismatch; use same --val-samples and --val-seed as previous stage')
        qs=validate_q(m);snap=grid_snapshot(m);select_mode(qs,'fake');m.eval().requires_grad_(True);bn=bn_snapshot(m)
        # Eval mode freezes stochastic layers and BN running statistics, not gradients.
        teacher=load_model(a.model,a.device).requires_grad_(False) if phase=='05d' else None
        if teacher is not None:kd=KD(teacher,m,a.norm_tokens,a.attention_rows)
        ds=TrainDataset(tr,a.model,a.seed,a.flip);proc=processor(a.model)
        diag_paths=set(meta['calibration']['holdout']);diag_rows=[r for r in rows_from(a.train_manifest,'training') if str(Path(r['image']).resolve()) in diag_paths][:a.diagnostic_samples]
        if a.diagnostic_samples and not diag_rows:raise RuntimeError('Missing calibration holdout diagnostics data')
        decay=[];no_decay=[]
        for n,v in m.named_parameters():
            if v.requires_grad:(decay if v.ndim>1 and not n.endswith('.bias') else no_decay).append(v)
        opt=torch.optim.AdamW([{'params':decay,'weight_decay':a.weight_decay},{'params':no_decay,'weight_decay':0.}],lr=a.lr)
        nb=math.ceil(len(ds)/a.batch);per_epoch=math.ceil(nb/a.accum);total=per_epoch*a.epochs;warmup=min(total-1,round(per_epoch*a.warmup_epochs))
        options={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k!='resume'}
        signature=dict(phase=phase,options=options,init_sha256=sha(a.init_checkpoint),cal_sha256=sha(a.calibrated_checkpoint),train_sha256=sha(a.train_manifest),val_sha256=sha(a.val_manifest),code_sha256=sha(Path(__file__)))
        history=[];best_score=-1.;best_epoch=0;start=0;step=0
        def meta_for(epoch,score,complete=False):
            return dict(meta,training_phase=phase,training_complete=complete,epoch_completed=epoch,best_miou=score,training_parent_sha256=signature['init_sha256'],validation_manifest_sha256=signature['val_sha256'],validation_paths=paths(va),training_options=options,grid_policy='fixed_stage03_all_667',train_mode='eval_with_grad',training_partial=bool(a.train_samples or a.val_samples or meta.get('training_partial')))
        if a.resume:
            r=torch.load(resume,map_location='cpu',weights_only=True)
            if r['signature']!=signature:raise RuntimeError('Resume options or sources changed')
            m.load_state_dict(r['state_dict'],strict=True);opt.load_state_dict(r['optimizer']);history=r['history'];best_score=r['best_score'];best_epoch=r['best_epoch'];start=r['epoch'];step=r['step'];check_grid(m,snap);check_bn(m,bn)
            working=a.output/f'{phase}_best_epoch{best_epoch:03}.pt'
            if not working.exists() or sha(working)!=r['best_working_sha256']:raise RuntimeError('Resume best checkpoint mismatch')
            print(f'RESUME epoch={start} step={step} best={best_score*100:.4f}',flush=True)
        else:
            result,cms=evaluate({'student':m},va,proc,a.device);base=result['student'];best_score=base['mIoU'];save_conf(a.output/'confusion_epoch000.npy',cms['student']);state_save(working,m,meta_for(0,best_score));history.append(dict(epoch=0,val_miou=best_score,val_macc=base['mAcc'],val_aacc=base['aAcc']));print(f'INITIAL Fake-Q mIoU={best_score*100:.6f}%',flush=True)
            expected=meta['stage04_selection']['selected_miou'] if phase=='05b' else meta['best_miou']
            if abs(best_score-expected)>1e-4:raise RuntimeError(f'Initial mIoU differs from previous phase: {best_score} vs {expected}')
            atomic_torch(resume,dict(signature=signature,state_dict={n:v.detach().cpu() for n,v in m.state_dict().items()},optimizer=opt.state_dict(),history=history,best_score=best_score,best_epoch=0,epoch=0,step=0,best_working_sha256=sha(working)))
        for epoch in range(start+1,a.epochs+1):
            m.eval();select_mode(qs,'fake');ds.epoch=epoch;g=torch.Generator().manual_seed(a.seed+epoch)
            loader=DataLoader(ds,batch_size=a.batch,shuffle=True,num_workers=a.workers,pin_memory=str(a.device).startswith('cuda'),generator=g,drop_last=False)
            opt.zero_grad(set_to_none=True);sums={k:0. for k in ('total','ce','logits','feature','attention','norm')};seen=0;grad_max=0.;clipped=0;calls={n:q.calls for n,q in qs.items()};t0=time.monotonic()
            for i,(x,y) in enumerate(loader,1):
                x=x.to(a.device,non_blocking=True);y=y.to(a.device,non_blocking=True)
                if (i-1)%a.accum==0:
                    factor=lr_factor(step,total,warmup,a.lrf)
                    for pg in opt.param_groups:pg['lr']=a.lr*factor
                if kd is None:s=logits(m,x);terms={}
                else:s,terms=kd.compute(x,y,a.temperature)
                ce=ce_loss(s,y);loss=ce
                if kd is not None:
                    progress=(epoch-1+(i-1)/nb)/a.epochs;scale=min(1.,(epoch-1+i/nb)/2.)
                    if progress>.7:scale*=1-(1-a.kd_end_ratio)*(progress-.7)/.3
                    loss=loss+scale*sum(getattr(a,k+'_kd')*v for k,v in terms.items())
                if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss epoch={epoch} batch={i}')
                # Accumulation weighted by image count in actual window, including short final batch.
                window_start=((i-1)//a.accum)*a.accum;window_n=min(a.accum*a.batch,len(ds)-window_start*a.batch)
                (loss*x.shape[0]/window_n).backward()
                for k,v in {'total':loss,'ce':ce,**terms}.items():sums[k]+=float(v.detach())*x.shape[0]
                seen+=x.shape[0]
                if i%a.accum==0 or i==nb:
                    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),a.grad_clip,error_if_nonfinite=True);gn=float(norm)
                    if step==0 and gn<=0:raise RuntimeError('No gradient in first optimizer step')
                    grad_max=max(grad_max,gn);clipped+=gn>a.grad_clip;opt.step();opt.zero_grad(set_to_none=True);step+=1
                if i==1 or i%a.log_every==0 or i==nb:
                    print(f'{phase} epoch={epoch}/{a.epochs} batch={i}/{nb} lr={opt.param_groups[0]["lr"]:.3g} '+' '.join(f'{k}={v/seen:.5f}' for k,v in sums.items())+f' grad_max={grad_max:.4g}',flush=True)
                del s,ce,loss,terms
            if seen!=len(ds) or any(q.calls<=calls[n] for n,q in qs.items()):raise RuntimeError('Incomplete training or Fake-Q coverage')
            if any(not torch.isfinite(v).all() for v in m.parameters()):raise RuntimeError('Nonfinite trained weights')
            check_grid(m,snap);check_bn(m,bn)
            result,cms=evaluate({'student':m},va,proc,a.device);v=result['student'];score=v['mIoU'];save_conf(a.output/f'confusion_epoch{epoch:03}.npy',cms['student']);history.append(dict(epoch=epoch,val_miou=score,val_macc=v['mAcc'],val_aacc=v['aAcc'],**{k+'_loss':z/seen for k,z in sums.items()},max_grad_norm=grad_max,clipped_steps=clipped,seconds=time.monotonic()-t0))
            if diag_rows:
                nd=norm_diagnostics(m,diag_rows,proc,a.device);wd=weight_diagnostics(m);write_json(a.output/f'diagnostics_epoch{epoch:03}.json',dict(layernorm=nd,weights=wd));print('Diagnostics:',wd,'worst q_eps zero:',max((v['zero_fraction'],n) for n,v in nd.items() if n.endswith('.q_eps')),'worst rsqrt clipped:',max((v['clipped_fraction'],n) for n,v in nd.items() if n.endswith('.q_rsqrt')),flush=True)
            state_save(last,m,meta_for(epoch,score))
            if score>best_score:
                best_score=score;best_epoch=epoch;working=a.output/f'{phase}_best_epoch{epoch:03}.pt';state_save(working,m,meta_for(epoch,score))
            atomic_torch(resume,dict(signature=signature,state_dict={n:v.detach().cpu() for n,v in m.state_dict().items()},optimizer=opt.state_dict(),history=history,best_score=best_score,best_epoch=best_epoch,epoch=epoch,step=step,best_working_sha256=sha(working)))
            for stale in a.output.glob(f'{phase}_best_epoch*.pt'):
                if stale!=working:stale.unlink()
            keys=list(dict.fromkeys(k for r in history for k in r))
            with (a.output/f'{phase}_history.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(history)
            print(f'EPOCH {epoch}: mIoU={score*100:.6f}% best={best_score*100:.6f}% @ {best_epoch}',flush=True)
        # Keep epoch zero if training never improves mIoU. Do not silently substitute last.
        obj=torch.load(working,map_location='cpu',weights_only=True);m.load_state_dict(obj['state_dict'],strict=True);check_grid(m,snap);check_bn(m,bn)
        finalmeta=meta_for(best_epoch,best_score,True)|dict(epochs_run=a.epochs,selected_epoch=best_epoch,initial_miou=history[0]['val_miou'])
        state_save(best,m,finalmeta)
        summary=dict(status='TRAINING_PASS',phase=phase,best_checkpoint=str(best),best_sha256=sha(best),last_checkpoint=str(last),best_epoch=best_epoch,epochs_run=a.epochs,initial_miou=history[0]['val_miou'],best_miou=best_score,delta_pp=100*(best_score-history[0]['val_miou']),training_partial=finalmeta['training_partial'],history=history,signature=signature,warning='Fixed-grid fake-Q is not bit-exact LiteRT; full INT8 deployment evaluation still required.')
        write_json(report,summary);print(json.dumps({k:summary[k] for k in ('status','best_epoch','initial_miou','best_miou','delta_pp','training_partial')},indent=2),flush=True)
    except Exception as e:
        write_json(report,dict(status='FAIL',phase=phase,error=str(e)));raise
    finally:
        if kd is not None:kd.close()
