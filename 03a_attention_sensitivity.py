#!/usr/bin/env python3
"""Isolated and leave-one-out sensitivity with identical validation images and static grids."""
import argparse,csv
from segformer_stage03_common import *

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','train-manifest','val-manifest','calibrated-checkpoint','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--samples',type=int,default=256,help='0 = all validation images');p.add_argument('--seed',type=int,default=83);p.add_argument('--threads',type=int,default=2);p.add_argument('--leave-one-out',action=argparse.BooleanOptionalAction,default=True);a=p.parse_args()
    if a.samples<0 or a.threads<1:p.error('Invalid options')
    a.output.mkdir(parents=True,exist_ok=True);report=a.output/'03a_sensitivity_report.json'
    if report.exists() and json.loads(report.read_text()).get('status')=='SENSITIVITY_PASS':raise FileExistsError(report)
    try:
        seed_all(a.seed);torch.set_num_threads(a.threads);m,meta=restore(a.model,a.calibrated_checkpoint,a.train_manifest,a.device,True)
        if meta.get('adaround_init'):raise RuntimeError('Use original calibrated RNE checkpoint')
        qs=quantizers(m);snap=grid_snapshot(m);rows=rows_from(a.val_manifest,'validation');rows=choose(rows,a.samples,a.seed) if a.samples else rows;proc=processor(a.model)
        if set(paths(rows)) & set(meta['calibration']['samples']+meta['calibration']['holdout']):raise RuntimeError('Train/val overlap')
        scenarios={'fp32':set(),'all':set(GROUPS)}
        scenarios.update({f'only_{g}':{g} for g in GROUPS})
        scenarios['only_attention']={'qkv','scores','softmax','context'}
        if a.leave_one_out:scenarios.update({f'without_{g}':set(GROUPS)-{g} for g in GROUPS});scenarios['without_attention']=set(GROUPS)-scenarios['only_attention']
        cms={k:np.zeros((150,150),dtype=np.int64) for k in scenarios};sums={k:dict(nmse=0.,agreement=0.,mean_abs=0.,max_abs=0.) for k in scenarios}
        with torch.inference_mode():
            for i,r in enumerate(rows,1):
                x=input_tensor(proc,r,a.device)
                with Image.open(r['mask']) as im:gt=np.asarray(im)
                select_mode(qs,'off');ref=get_logits(m,x)
                for k,groups in scenarios.items():
                    if k=='fp32':y=ref
                    else:select_mode(qs,'fake',groups);y=get_logits(m,x)
                    cmp=compare(ref,y);s=sums[k]
                    for j in ('nmse','agreement','mean_abs'):s[j]+=cmp[j]
                    s['max_abs']=max(s['max_abs'],cmp['max_abs']);update(cms[k],y,gt)
                if i%16==0 or i==len(rows):print(f'Validation {i}/{len(rows)} | FP32={metrics(cms["fp32"])["mIoU"]*100:.3f} | ALL={metrics(cms["all"])["mIoU"]*100:.3f}',flush=True)
        check_grid(m,snap);result={k:metrics(cm) for k,cm in cms.items()};base=result['fp32']['mIoU'];allq=result['all']['mIoU'];rec=[]
        for k,r in result.items():
            s=sums[k];d=dict(scenario=k,groups=sorted(scenarios[k]),**r,delta_vs_fp32_pp=100*(r['mIoU']-base),delta_vs_all_pp=100*(r['mIoU']-allq),nmse=s['nmse']/len(rows),agreement=s['agreement']/len(rows),mean_abs=s['mean_abs']/len(rows),max_abs=s['max_abs']);rec.append(d);np.save(a.output/f'confusion_{k}.npy',cms[k]);print(f'{k:22} mIoU={r["mIoU"]*100:8.3f} ΔFP32={d["delta_vs_fp32_pp"]:+8.3f} ΔALL={d["delta_vs_all_pp"]:+8.3f} NMSE={d["nmse"]:.6g} agree={d["agreement"]*100:.2f}%',flush=True)
        fields=['scenario','mIoU','mAcc','aAcc','delta_vs_fp32_pp','delta_vs_all_pp','nmse','agreement','mean_abs','max_abs','pixels']
        with (a.output/'03a_sensitivity.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rec)
        write_json(report,dict(status='SENSITIVITY_PASS',checkpoint_sha256=sha(a.calibrated_checkpoint),validation_manifest_sha256=sha(a.val_manifest),samples=len(rows),sample_paths=paths(rows),seed=a.seed,scenarios=rec,warning='Isolated groups and leave-one-out are simulator interventions, not deployment models or additive effects. FP32/ALL use corrected IoU.'))
        print('SENSITIVITY_PASS',flush=True)
    except Exception as e:write_json(report,dict(status='FAIL',error=str(e)));raise
if __name__=='__main__':main()
