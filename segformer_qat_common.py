"""SegFormer-B0 QAT scaffolding. FP32 export: restore original forwards, no Q/DQ.
Fake quantization models tensor boundaries, not bit-exact LiteRT kernels.
"""
from __future__ import annotations
import hashlib, json, random, types, math, platform
from pathlib import Path
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F

VERSION='segformer_qat_02_v1'
EXPECTED={'Conv2d':20,'Linear':52,'LayerNorm':30,'attention':8,'block':8,'gelu':8,'decoder':1}
# 48 FC in old TFLite graph vs 52 PyTorch Linear: decoder projections may lower to conv.
# Actual HF architecture: 8*6 + 4=52; conv: 4+6+8+2=20.

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def provenance(p):
    return {k:sha(Path(p)/k) for k in ('config.json','model.safetensors','preprocessor_config.json')}

def write_json(p,v):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(v,indent=2,allow_nan=False,default=str)+'\n'); tmp.replace(p)

def load_model(path,device):
    import transformers
    from transformers import SegformerForSemanticSegmentation
    m,info=SegformerForSemanticSegmentation.from_pretrained(str(path),local_files_only=True,use_safetensors=True,output_loading_info=True)
    bad={k:info.get(k) for k in ('missing_keys','mismatched_keys','unexpected_keys','error_msgs') if info.get(k)}
    if bad: raise RuntimeError(f'Checkpoint loading mismatch: {bad}')
    c=m.config
    for k,v in {'num_labels':150,'depths':[2,2,2,2],'hidden_sizes':[32,64,160,256],'sr_ratios':[8,4,2,1],'num_attention_heads':[1,2,5,8],'decoder_hidden_size':256,'num_channels':3,'reshape_last_stage':True}.items():
        got=getattr(c,k,None)
        if isinstance(v,list) and got is not None:got=list(got)
        if got!=v:raise RuntimeError(f'Unsupported config {k}: {got} != {v}')
    if getattr(c,'hidden_act',None)!='gelu':raise RuntimeError('Expected exact GELU')
    if hasattr(c,'_attn_implementation'):c._attn_implementation='eager'
    return m.float().to(device).eval()

def env():
    import transformers
    return dict(python=platform.python_version(),torch=str(torch.__version__),transformers=transformers.__version__,cuda=torch.version.cuda)

def samples(model,manifest,n,seed,device):
    from transformers import AutoImageProcessor
    from PIL import Image
    rows=[json.loads(l) for l in Path(manifest).read_text().splitlines() if l.strip()]
    if not 0<n<=len(rows):raise ValueError('Invalid sample count')
    # Explicitly require training split. The existing 00 manifest stores absolute paths.
    if any('training' not in Path(r['image']).parts for r in rows):raise RuntimeError('Use ADE20K training manifest only')
    proc=AutoImageProcessor.from_pretrained(str(model),local_files_only=True,use_fast=False)
    for r in random.Random(seed).sample(rows,n):
        with Image.open(r['image']) as im:
            x=proc(images=im.convert('RGB'),return_tensors='pt',size={'height':512,'width':512})['pixel_values'].float().to(device)
        if tuple(x.shape)!=(1,3,512,512) or not torch.isfinite(x).all():raise RuntimeError('Invalid input')
        yield r['image'],x

def kind(m):
    if isinstance(m,nn.Conv2d):return 'Conv2d'
    if isinstance(m,nn.Linear):return 'Linear'
    if isinstance(m,nn.LayerNorm):return 'LayerNorm'
    if m.__class__.__name__ in ('SegformerEfficientSelfAttention','SegformerAttention') and (hasattr(m,'query') or hasattr(m,'q_proj')):return 'attention'
    if m.__class__.__name__=='SegformerLayer':return 'block'
    if 'gelu' in m.__class__.__name__.lower():return 'gelu'
    if m.__class__.__name__=='SegformerDecodeHead':return 'decoder'
    return None

def inventory(m):
    rows=[]
    for name,mod in m.named_modules():
        k=kind(mod)
        if k:
            rows.append(dict(name=name,kind=k,cls=mod.__class__.__name__,params=sum(p.numel() for p in mod.parameters(recurse=False)),weight_shape=list(mod.weight.shape) if hasattr(mod,'weight') and mod.weight is not None else None))
    counts=dict(Counter(r['kind'] for r in rows))
    if counts!=EXPECTED:raise RuntimeError(f'Unexpected architecture: {counts}; expected {EXPECTED}')
    return rows,counts

class FakeQuant(nn.Module):
    """Signed INT8 affine activation / symmetric weight; native STE in fake mode."""
    def __init__(self,group,role='activation',channels=0,fixed=False):
        super().__init__();self.group=group;self.role=role;self.channels=channels;self.fixed=fixed;self.mode='off';self.calls=0
        shape=(channels,) if channels else ()
        self.register_buffer('lo',torch.full(shape,float('inf')));self.register_buffer('hi',torch.full(shape,-float('inf')))
        self.register_buffer('scale',torch.full(shape,1/256 if fixed else 1.0));self.register_buffer('zero_point',torch.full(shape,-128 if fixed else 0,dtype=torch.int32))
        self.register_buffer('ready',torch.tensor(fixed,dtype=torch.bool))
    def reset(self):
        self.lo.fill_(float('inf'));self.hi.fill_(-float('inf'));self.calls=0
        self.scale.fill_(1/256 if self.fixed else 1.);self.zero_point.fill_(-128 if self.fixed else 0);self.ready.fill_(self.fixed)
    def forward(self,x):
        if self.mode=='off':return x
        self.calls+=1
        if self.mode=='observe':
            with torch.no_grad():
                t=x.detach().float()
                if self.channels: lo=t.flatten(1).amin(1);hi=t.flatten(1).amax(1)
                else: lo,hi=torch.aminmax(t)
                self.lo.copy_(torch.minimum(self.lo,lo));self.hi.copy_(torch.maximum(self.hi,hi))
            return x
        if self.mode!='fake':raise RuntimeError(f'Invalid quantizer mode {self.mode}')
        dtype=x.dtype;t=x.float();qmin=-127 if self.role=='weight' else -128
        if self.channels: y=torch.fake_quantize_per_channel_affine(t,self.scale,self.zero_point,0,qmin,127)
        else:y=torch.fake_quantize_per_tensor_affine(t,self.scale,self.zero_point,qmin,127)
        return y.to(dtype)
    @torch.no_grad()
    def finalize(self):
        if self.calls<1 or not torch.isfinite(self.lo).all() or not torch.isfinite(self.hi).all():raise RuntimeError('Unobserved or nonfinite quantizer')
        if not self.fixed:
            if self.role=='weight':
                s=torch.maximum(self.lo.abs(),self.hi.abs()).clamp_min(1e-8)/127;z=torch.zeros_like(self.zero_point)
            else:
                lo=self.lo.clamp_max(0);hi=self.hi.clamp_min(0);s=((hi-lo)/255).clamp_min(1e-8);z=torch.round(-128-lo/s).clamp(-128,127).to(torch.int32)
            self.scale.copy_(s);self.zero_point.copy_(z)
        self.ready.fill_(True)

def quantizers(m):return {n:q for n,q in m.named_modules() if isinstance(q,FakeQuant)}
def set_mode(m,mode,groups=None):
    if mode not in ('off','observe','fake'):raise ValueError(mode)
    for n,q in quantizers(m).items():
        selected=groups is None or q.group in groups
        if selected and mode=='fake' and not bool(q.ready):raise RuntimeError(f'Quantizer not calibrated: {n}')
        q.mode=mode if selected else 'off'

def finalize(m):
    for n,q in quantizers(m).items():
        try:q.finalize()
        except Exception as e:raise RuntimeError(f'{n}: {e}') from e

def reset(m):
    set_mode(m,'off')
    for q in quantizers(m).values():q.reset()

def attach(m,name,q):
    if hasattr(m,name):raise RuntimeError(f'Already exists {name}')
    m.add_module(name,q)
    return q

def patch(m,fn):
    if hasattr(m,'_qat_original_forward'):raise RuntimeError('Already patched')
    m._qat_original_forward=m.forward
    m.forward=types.MethodType(fn,m)

def active(m):return any(isinstance(q,FakeQuant) and q.mode!='off' for q in m.children())

def affine_forward(m,x):
    if not active(m):return m._qat_original_forward(x)
    x=m.input_quantizer(x);w=m.weight_quantizer(m.weight)
    if isinstance(m,nn.Conv2d):y=m._conv_forward(x,w,m.bias)
    else:y=F.linear(x,w,m.bias)
    return m.output_quantizer(y) if hasattr(m,'output_quantizer') else y

def gelu_forward(m,x):
    if not active(m):return m._qat_original_forward(x)
    return m.q_out(m._qat_original_forward(m.q_in(x)))

def norm_forward(m,x):
    if not active(m):return m._qat_original_forward(x)
    x=m.q_in(x);mu=m.q_mean(x.mean(-1,keepdim=True));sq=m.q_sq((x-mu).square());var=m.q_var(sq.mean(-1,keepdim=True));den=m.q_eps(var+m.eps)
    # Min/max quantization of positive variance may produce zero. rsqrt guard
    # avoids NaN/Inf in training; this is a simulator guard, not a new export op.
    inv=m.q_rsqrt(torch.rsqrt(den.clamp_min(m.eps)))
    gain=m.q_gain(inv*m.q_gamma(m.weight));offset=m.q_offset(m.q_beta(m.bias)-m.q_mu_gain(mu*gain));scaled=m.q_scaled(x*gain)
    return m.q_out(scaled+offset)

def attention_old(m,hidden_states,height,width,output_attentions=False):
    x=hidden_states
    if not active(m):return m._qat_original_forward(x,height,width,output_attentions)
    b,n,c=x.shape;h=m.num_attention_heads;d=m.attention_head_size
    def split(t):return t.reshape(b,-1,h,d).transpose(1,2)
    q=split(m.query(x));kv=x
    if m.sr_ratio>1:kv=m.layer_norm(m.sr(x.transpose(1,2).reshape(b,c,height,width)).reshape(b,c,-1).transpose(1,2))
    k=split(m.key(kv));v=split(m.value(kv));s=m.q_scores(torch.matmul(q,k.transpose(-1,-2)));s=m.q_scaled_scores(s/math.sqrt(d));p=m.q_prob(F.softmax(s,dim=-1));p=m.dropout(p);y=m.q_context(torch.matmul(p,v));y=y.transpose(1,2).contiguous().reshape(b,n,h*d)
    return (y,p) if output_attentions else (y,)

def attention_new(m,hidden_states,height,width,attention_mask=None,**kwargs):
    x=hidden_states
    if not active(m):return m._qat_original_forward(x,height,width,attention_mask=attention_mask,**kwargs)
    if attention_mask is not None:raise RuntimeError('Unexpected attention mask')
    b,n,c=x.shape;h=m.num_attention_heads;d=m.head_dim
    def split(t):return t.reshape(b,-1,h,d).transpose(1,2)
    q=split(m.q_proj(x));kv=m.sequence_reduction(x,height,width) if m.sequence_reduction_ratio>1 else x
    k=split(m.k_proj(kv));v=split(m.v_proj(kv));s=m.q_scores(torch.matmul(q,k.transpose(-1,-2)));s=m.q_scaled_scores(s*m.scaling);p=m.q_prob(F.softmax(s,dim=-1,dtype=torch.float32).to(q.dtype));p=F.dropout(p,p=m.attention_dropout,training=m.training);y=m.q_context(torch.matmul(p,v));y=y.transpose(1,2).contiguous().reshape(b,n,h*d)
    return m.o_proj(y),p

def block_old(m,hidden_states,height,width,output_attentions=False):
    x=hidden_states
    if not active(m):return m._qat_original_forward(x,height,width,output_attentions)
    a=m.attention(m.layer_norm_1(x),height,width,output_attentions=output_attentions);x=m.q_res1(m.drop_path(a[0])+x);y=m.q_res2(m.drop_path(m.mlp(m.layer_norm_2(x),height,width))+x)
    return (y,)+a[1:]

def block_new(m,hidden_states,height,width,**kwargs):
    x=hidden_states
    if not active(m):return m._qat_original_forward(x,height,width,**kwargs)
    a,_=m.attention(m.layernorm_before(x),height,width,**kwargs);x=m.q_res1(m.drop_path(m.hidden_dropout(a))+x)
    return m.q_res2(m.drop_path(m.mlp(m.layernorm_after(x),height,width))+x)

def decoder_forward(m,encoder_hidden_states,**kwargs):
    states=encoder_hidden_states
    if not active(m):return m._qat_original_forward(states,**kwargs)
    projections=m.linear_c if hasattr(m,'linear_c') else m.linear_projections
    ys=[];b=states[0].shape[0]
    for x,proj in zip(states,projections):
        h,w=x.shape[-2:];y=proj(x).transpose(1,2).reshape(b,-1,h,w);y=m.q_concat(y)
        if y.shape[-2:]!=states[0].shape[-2:]:y=F.interpolate(y,size=states[0].shape[-2:],mode='bilinear',align_corners=False)
        ys.append(m.q_concat(y))
    y=m.linear_fuse(torch.cat(ys[::-1],dim=1));y=m.q_fused(m.activation(m.batch_norm(y)));return m.classifier(m.dropout(y))

def prepare(m,linear_weight='per-tensor'):
    if linear_weight not in ('per-tensor','per-channel'):raise ValueError(linear_weight)
    rows,_=inventory(m);mods=dict(m.named_modules())
    for r in rows:
        n=r['name'];k=r['kind'];mod=mods[n]
        def add(name,g,role='activation',channels=0,fixed=False):return attach(mod,name,FakeQuant(g,role,channels,fixed))
        if k in ('Linear','Conv2d'):
            decoder=n.startswith('decode_head.');g='decoder' if decoder else 'affine';qkv=n.rsplit('.',1)[-1] in ('query','key','value','q_proj','k_proj','v_proj')
            add('input_quantizer',g);add('weight_quantizer',g,'weight',mod.weight.shape[0] if k=='Conv2d' or linear_weight=='per-channel' else 0)
            # Conv+BN+ReLU fused by LiteRT. Decoder projections share concat grid.
            skip_out=decoder and (n.endswith('linear_fuse') or '.linear_c.' in n or '.linear_projections.' in n)
            if not skip_out:add('output_quantizer','qkv' if qkv else g)
            patch(mod,affine_forward)
        elif k=='gelu':
            add('q_in','gelu');add('q_out','gelu');patch(mod,gelu_forward)
        elif k=='LayerNorm':
            if len(mod.normalized_shape)!=1 or mod.weight is None or mod.bias is None:raise RuntimeError('Unsupported LayerNorm')
            for key in ('in','mean','sq','var','eps','rsqrt','gamma','beta','gain','mu_gain','offset','scaled','out'):add('q_'+key,'layernorm')
            patch(mod,norm_forward)
        elif k=='attention':
            add('q_scores','scores');add('q_scaled_scores','scores');add('q_prob','softmax',fixed=True);add('q_context','context');patch(mod,attention_old if hasattr(mod,'query') else attention_new)
        elif k=='block':
            add('q_res1','residual');add('q_res2','residual');patch(mod,block_old if hasattr(mod,'layer_norm_1') else block_new)
        elif k=='decoder':
            add('q_concat','decoder');add('q_fused','decoder');patch(mod,decoder_forward)
    # Newly attached buffers start on CPU; relocate to model device.
    m.to(next(m.parameters()).device);set_mode(m,'off');return m

def strip_fake_quant(m):
    """In-place, irreversible for this instance: use only on export copy."""
    set_mode(m,'off')
    for mod in list(m.modules()):
        if hasattr(mod,'_qat_original_forward'):
            mod.forward=mod._qat_original_forward;del mod._qat_original_forward
        for name,child in list(mod.named_children()):
            if isinstance(child,FakeQuant):delattr(mod,name)
    if quantizers(m):raise RuntimeError('Quantizers remain')
    return m

def q_inventory(m):
    return [dict(name=n,group=q.group,role=q.role,channels=q.channels,fixed=q.fixed,scale_shape=list(q.scale.shape),qmin=-127 if q.role=='weight' else -128,qmax=127) for n,q in quantizers(m).items()]

def compare(ref,y):
    if y.shape!=ref.shape or not torch.isfinite(y).all():raise RuntimeError('Nonfinite or wrong output shape')
    d=(y-ref).float();return dict(max_abs=float(d.abs().max()),mean_abs=float(d.abs().mean()),nmse=float(d.square().mean()/ref.float().square().mean().clamp_min(1e-12)),agreement=float((y.argmax(1)==ref.argmax(1)).float().mean()))

def state_save(path,m,meta):
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save({'state_dict':{n:v.detach().cpu() for n,v in m.state_dict().items()},'meta':meta},tmp);tmp.replace(path)

def restore_prepared(model,path,device='cuda:0'):
    obj=torch.load(path,map_location='cpu',weights_only=True);meta=obj['meta']
    if meta['version']!=VERSION or meta['source']!=provenance(model) or meta['common_sha256']!=sha(Path(__file__)):raise RuntimeError('Checkpoint provenance mismatch')
    if meta['environment']['transformers']!=env()['transformers'] or meta['environment']['torch']!=env()['torch']:raise RuntimeError('Library version mismatch')
    m=prepare(load_model(model,device),meta['linear_weight']);m.load_state_dict(obj['state_dict'],strict=True);set_mode(m,'off');return m,meta
