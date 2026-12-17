#!/usr/bin/env python3
"""Original NVIDIA FP32 vs deployed Full INT8; same validation, same preprocessing and CPU postprocessing."""
import argparse, random, time
from pathlib import Path
import numpy as np
from PIL import Image
from segformer_final_common import *

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','val-manifest','data-audit','tflite','conversion-report','export-dir','audit','graph-audit','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2);p.add_argument('--warmup',type=int,default=10);p.add_argument('--limit',type=int,default=0);p.add_argument('--seed',type=int,default=42);p.add_argument('--chunk',type=int,default=16);p.add_argument('--include-qat-float',action='store_true');p.add_argument('--baseline-miou',type=float,default=0.35942239)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);rp=a.output/'09_report.json';r={'status':'FAIL'}
    try:
        c,e=verify_conversion(a.tflite,a.conversion_report,a.export_dir);audit=verify_audit(a.audit,a.tflite);g=read(a.graph_audit);rows,da=verify_data(a.model,a.val_manifest,a.data_audit)
        if sha(a.graph_audit)!=audit['graph_audit_sha256'] or g['parameters']!=e['parameter_count']:raise RuntimeError('Graph audit mismatch')
        if not 0<=a.limit<=len(rows) or min(a.threads,a.chunk)<1 or a.warmup<0:raise ValueError('Invalid options')
        if a.limit:rows=random.Random(a.seed).sample(rows,a.limit)
        torch=torch_setup(a.threads,a.seed)
        from segformer_qat_common import load_model,provenance
        from segformer_stage03_common import processor,input_tensor
        if g['source']!=provenance(a.model):raise RuntimeError('Stage02 original model mismatch')
        proc=processor(a.model);m=load_model(a.model,a.device);q=Lite(a.tflite,a.threads);params=sum(v.numel() for v in m.parameters())
        if params!=3752694:raise RuntimeError('Unexpected FP32 parameter count')
        fp=None
        if a.include_qat_float:
            f=a.tflite.parent/'verified_float32.tflite'
            if sha(f)!=c['float_tflite_sha256']:raise RuntimeError('FP32 TFLite lineage mismatch')
            fp=Lite(f,a.threads,floating=True)
        names=['fp32_original','int8']+(['fp32_qat_tflite'] if fp else []);cms={k:np.zeros((150,150),np.int64) for k in names};times={k:[] for k in names};e2e={k:[] for k in names};records=[];pairs=[]
        def infer(k,x):
            start=time.perf_counter()
            if k=='fp32_original':y,dt=torch_run(m,x.to(a.device));info={}
            else:y,dt,info,_=(q if k=='int8' else fp).run(x.numpy())
            return y,dt,info,start
        # Dedicated warmup, not counted in measured validation samples. No repeated timing of warmup as data exclusion.
        with torch.inference_mode():
            x=input_tensor(proc,rows[0],'cpu')
            for k in names:
                for _ in range(a.warmup):infer(k,x)
            for i,row in enumerate(rows):
                start=time.perf_counter();x=input_tensor(proc,row,'cpu')
                with Image.open(row['mask']) as mask:gt=np.array(mask)
                if gt.ndim!=2 or not np.issubdtype(gt.dtype,np.integer) or gt.min()<0 or gt.max()>150:raise RuntimeError('Invalid mask')
                prep=(time.perf_counter()-start)*1000;rec=dict(image=row['image'],mask=row['mask'],valid_pixels=int(np.count_nonzero(gt)),preprocess_and_mask_ms=prep);ys={}
                # Alternate order to limit fixed ordering bias; no concurrent inference.
                order=names if i%2==0 else list(reversed(names))
                for k in order:
                    y,dt,info,t=infer(k,x);add_metrics(cms[k],y,gt,a.chunk);total=(time.perf_counter()-t)*1000;ys[k]=y;times[k].append(dt);e2e[k].append(total);rec[k+'_invoke_ms']=dt;rec[k+'_input_inference_postprocess_ms']=total
                    rec.update({k+'_'+j:v for j,v in info.items()})
                # Per-image comparison of low-resolution logits (not metric against GT).
                d=pair(ys['fp32_original'],ys['int8']);pairs.append(d);rec.update({'original_vs_int8_'+k:v for k,v in d.items()});records.append(rec)
                if (i+1)%100==0 or i+1==len(rows):
                    print(f'{i+1}/{len(rows)} '+' '.join(f'{k}: mIoU={100*metric(cms[k])["mIoU"]:.3f}%' for k in names),flush=True)
        cfg=read(a.model/'config.json');metrics_by={};class_by={}
        for k in names:
            metrics_by[k],class_by[k]=segmentation_stats(cms[k],cfg['id2label']);np.save(a.output/f'confusion_{k}.npy',cms[k]);csv_write(a.output/f'09_classes_{k}.csv',class_by[k]);metrics_by[k]['latency_invoke']=latency(times[k],0);metrics_by[k]['latency_input_inference_postprocess']=latency(e2e[k],0);metrics_by[k]['fps_from_mean_invoke']=1000/metrics_by[k]['latency_invoke']['mean_ms']
        ref=metrics_by['fp32_original'];cur=metrics_by['int8'];keys=('mIoU','mAcc','aAcc','mDice','mPrecision','fwIoU');delta={k:dict(fp32=ref[k],int8=cur[k],delta_pp=100*(cur[k]-ref[k]),retained_percent=100*cur[k]/ref[k] if ref[k] else None) for k in keys}
        compare_classes=[]
        for x,y in zip(class_by['fp32_original'],class_by['int8']):
            z=dict(class_id=x['class_id'],class_name=x['class_name'],gt_pixels=x['gt_pixels']);
            for k in ('IoU','Precision','Recall','F1'):
                z['fp32_'+k]=x[k];z['int8_'+k]=y[k];z['delta_'+k+'_pp']=100*(y[k]-x[k]) if x[k] is not None and y[k] is not None else None
            compare_classes.append(z)
        csv_write(a.output/'09_class_comparison.csv',compare_classes);csv_write(a.output/'09_per_image.csv',records)
        fpbytes=(a.model/'model.safetensors').stat().st_size;intbytes=a.tflite.stat().st_size
        modelstats=dict(architecture='SegFormer-B0 / MiT-B0 encoder + MLP segmentation decoder',task='semantic segmentation',dataset='ADE20K',num_classes=150,parameters=params,parameter_tensor_count=len(list(m.parameters())),trainable_parameters=sum(v.numel() for v in m.parameters() if v.requires_grad),parameter_memory_fp32_bytes=sum(v.numel()*v.element_size() for v in m.parameters()),fp32_checkpoint_bytes=fpbytes,int8_flatbuffer_bytes=intbytes,fp32_checkpoint_MiB=fpbytes/2**20,int8_flatbuffer_MiB=intbytes/2**20,fp32_checkpoint_MB=fpbytes/1e6,int8_flatbuffer_MB=intbytes/1e6,size_reduction_percent=100*(1-intbytes/fpbytes),size_ratio_fp32_to_int8=fpbytes/intbytes,original_counted_MACs=g['total_counted_macs'],int8_counted_MACs=audit['counted_macs'],original_GMACs=g['total_counted_macs']/1e9,int8_GMACs=audit['counted_macs']/1e9,original_Gop_2_per_MAC=2*g['total_counted_macs']/1e9,int8_Gop_2_per_MAC=2*audit['counted_macs']/1e9,mac_scope=audit['mac_scope'],original_module_counts=g['counts'],int8_operator_count=audit['operator_count'],int8_operator_types=audit['operator_types'],int8_operator_histogram=audit['operator_histogram'],int8_affine_weight_storage=audit['affine_weights'],int8_affine_bias_storage=audit['affine_bias'],int8_tensor_dtype_histogram=audit['tensor_dtype_histogram'],int8_runtime_io=q.info(),original_input_shape=[1,3,512,512],original_output_shape=[1,150,128,128],config={k:cfg.get(k) for k in ('depths','hidden_sizes','num_attention_heads','sr_ratios','patch_sizes','strides','mlp_ratios','decoder_hidden_size','hidden_act')})
        samecpu=torch.device(a.device).type=='cpu';speed=dict(comparable_device=samecpu,fp32_pytorch_to_int8_litert_speedup=ref['latency_invoke']['mean_ms']/cur['latency_invoke']['mean_ms'] if samecpu else None,note='Same CPU/thread setting, different runtimes; not an isolated bit-width speedup. GPU vs CPU speedup intentionally omitted.' )
        if fp:speed['qat_float_litert_to_int8_litert_speedup']=metrics_by['fp32_qat_tflite']['latency_invoke']['mean_ms']/cur['latency_invoke']['mean_ms']
        baseline_delta=100*(ref['mIoU']-a.baseline_miou) if len(rows)==2000 else None
        status='BENCHMARK_PARTIAL' if len(rows)!=2000 else ('BENCHMARK_BASELINE_REVIEW' if abs(baseline_delta)>.1 else 'BENCHMARK_PASS')
        r.update(status=status,samples=len(rows),warmup=a.warmup,threads=a.threads,fp32_device=a.device,int8_device='cpu',model=modelstats,metrics=metrics_by,comparison=delta,original_vs_int8=summary(pairs),speed=speed,baseline_expected_miou=a.baseline_miou,baseline_delta_pp=baseline_delta,val_manifest_sha256=sha(a.val_manifest),tflite_sha256=sha(a.tflite),environment=env_info(),preprocess_mask_latency=latency([v['preprocess_and_mask_ms'] for v in records],0),notes=['Raw mask 0 ignored; 1..150 mapped to 0..149. Bilinear logits before argmax, original mask resolution. Macro metrics omit undefined classes separately per metric.','mAcc equals macro recall; mDice equals macro F1. mPrecision omits classes with zero predictions.','FP32 checkpoint vs INT8 FlatBuffer file size includes different metadata; parameters are logical learned parameters, not stored constant count.','MAC counts omit non-MAC operators; Gop is not measured hardware GFLOPS.','Latency is forward/invoke only; input/inference/postprocess timing excludes common image decoding and includes confusion accumulation, not production latency.','Validation already used for model selection; not independent test. Benchmark PASS does not imply acceptable accuracy drop.'])
        write(rp,r);csv_write(a.output/'09_summary.csv',[dict(model=k,**{j:v for j,v in t.items() if not isinstance(v,dict)},**{f'invoke_{j}':v for j,v in t['latency_invoke'].items()}) for k,t in metrics_by.items()]);csv_write(a.output/'09_metric_comparison.csv',[dict(metric=k,**v) for k,v in delta.items()]);print(json.dumps(dict(status=status,model=modelstats,comparison=delta,speed=speed,metrics=metrics_by,baseline_delta_pp=baseline_delta),indent=2));return 0 if status=='BENCHMARK_PASS' else 2
    except Exception as ex:r.update(status='FAIL',error=str(ex));write(rp,r);raise
if __name__=='__main__':raise SystemExit(main())
