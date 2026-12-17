#!/usr/bin/env python3
"""Repair the old benchmark report from its saved confusion matrix, no inference."""
import argparse,json
from pathlib import Path
import numpy as np
from segformer_stage03_common import metrics,write_json,sha

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--benchmark-dir',required=True,type=Path);a=p.parse_args();d=a.benchmark_dir;src=d/'01_benchmark.json';out=d/'01_benchmark_corrected.json';old=json.loads(src.read_text());new=dict(old);new['metrics']={};new['original_report_sha256']=sha(src);new['metric_revision']='IoU union=gt+pred-tp';new['confusion_sha256']={}
    if out.exists():raise FileExistsError(out)
    for k,r in old['metrics'].items():
        path=d/f'confusion_{k}.npy';cm=np.load(path,allow_pickle=False)
        if cm.shape!=(150,150) or cm.dtype.kind not in 'iu' or (cm<0).any():raise RuntimeError('Invalid confusion matrix')
        m=metrics(cm)
        for j in ('aAcc','mAcc','pixels'):
            if not np.isclose(m[j],r[j],rtol=1e-10,atol=1e-12):raise RuntimeError(f'Confusion/report mismatch {k}.{j}')
        new['metrics'][k]=dict(r,**m);new['confusion_sha256'][k]=sha(path);print(f'{k}: old={100*r["mIoU"]:.6f}% corrected={100*m["mIoU"]:.6f}%')
    if {'fp32','ptq'}<=new['metrics'].keys():new['ptq_minus_fp32_mIoU_pp']=100*(new['metrics']['ptq']['mIoU']-new['metrics']['fp32']['mIoU'])
    write_json(out,new);print('METRIC_CORRECTION_PASS',out)
if __name__=='__main__':main()
