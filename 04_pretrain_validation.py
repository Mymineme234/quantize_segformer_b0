#!/usr/bin/env python3
"""Compare original FP32, calibrated RNE, and AdaRound on identical validation images."""
from segformer_train_common import *

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','train-manifest','val-manifest','calibrated-checkpoint','adaround-checkpoint','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--samples',type=int,default=0);p.add_argument('--seed',type=int,default=83);p.add_argument('--threads',type=int,default=2);a=p.parse_args()
    if a.samples<0 or a.threads<1:p.error('Invalid options')
    a.output.mkdir(parents=True,exist_ok=True);dest=a.output/'04_selected_state_dict.pt';report=a.output/'04_pretrain_report.json'
    if dest.exists():raise FileExistsError(dest)
    try:
        seed_all(a.seed);torch.set_num_threads(a.threads);tr,va=manifest_pair(a.train_manifest,a.val_manifest);va=selection_rows(va,a.samples,a.seed)
        rne,rm=restore(a.model,a.calibrated_checkpoint,a.train_manifest,a.device,True);ar,am=restore(a.model,a.adaround_checkpoint,a.train_manifest,a.device,True)
        if rm.get('adaround_init') or rm.get('training_phase') or not am.get('adaround_init') or am.get('training_phase'):raise RuntimeError('Expected original RNE and complete AdaRound')
        same_calibration(ar,am,rne,rm,a.calibrated_checkpoint);snap=grid_snapshot(rne)
        fp=load_model(a.model,a.device);select_mode(quantizers(rne),'fake');select_mode(quantizers(ar),'fake');models={'fp32':fp,'rne':rne,'adaround':ar}
        result,cms=evaluate(models,va,processor(a.model),a.device)
        for k,v in result.items():
            v['delta_vs_fp32_pp']=100*(v['mIoU']-result['fp32']['mIoU']);save_conf(a.output/f'confusion_{k}.npy',cms[k]);print(f'{k:10} mIoU={100*v["mIoU"]:.6f}% mAcc={100*v["mAcc"]:.4f}% aAcc={100*v["aAcc"]:.4f}% NMSE={v["nmse"]:.8g} agreement={100*v["agreement"]:.4f}% ΔFP32={v["delta_vs_fp32_pp"]:+.6f}',flush=True)
        check_grid(rne,snap);check_grid(ar,snap)
        selected='adaround' if result['adaround']['mIoU']>result['rne']['mIoU'] else 'rne';chosen=ar if selected=='adaround' else rne;meta=am if selected=='adaround' else rm
        selection=dict(selected=selected,criterion='highest_validation_mIoU_tie_RNE',rne_sha256=sha(a.calibrated_checkpoint),adaround_sha256=sha(a.adaround_checkpoint),selected_miou=result[selected]['mIoU'],validation_seed=a.seed)
        select_mode(quantizers(chosen),'off');state_save(dest,chosen,dict(meta,stage04_selection=selection,validation_manifest_sha256=sha(a.val_manifest),validation_paths=paths(va),training_partial=bool(a.samples)))
        write_json(report,dict(status='PRETRAIN_VALIDATION_PASS',selection=selection,checkpoint=str(dest),checkpoint_sha256=sha(dest),samples=len(va),metrics=result,validation_manifest_sha256=sha(a.val_manifest),sample_paths=paths(va)))
        print('Selected:',selected,'\nPRETRAIN_VALIDATION_PASS',flush=True)
    except Exception as e:
        if dest.exists():dest.unlink()
        write_json(report,dict(status='FAIL',error=str(e)));raise
if __name__=='__main__':main()
