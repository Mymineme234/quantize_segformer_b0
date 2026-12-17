#!/usr/bin/env python3
"""Use proven legacy 07e original_concat path with ADE20K and QAT-trained FP32 ONNX."""
import argparse, hashlib, importlib.util, json, math, shutil, sys
from pathlib import Path
from collections import Counter
import numpy as np
import onnx
import onnxruntime as ort

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def write(p,data):
    p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def load(folder,file,alias):
    p=folder/file; spec=importlib.util.spec_from_file_location(alias,p)
    if spec is None or spec.loader is None:raise RuntimeError(f'Cannot import {p}')
    m=importlib.util.module_from_spec(spec);sys.modules[alias]=m;spec.loader.exec_module(m);return m

def compare(a,b):
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise RuntimeError('Invalid output tensors')
    x=a.astype(np.float64);y=b.astype(np.float64);d=y-x
    den=np.linalg.norm(x.ravel())*np.linalg.norm(y.ravel())
    return dict(nmse=float(np.mean(d*d)/max(np.mean(x*x),1e-12)),mean_abs=float(np.mean(np.abs(d))),max_abs=float(np.max(np.abs(d))),cosine=float(np.sum(x*y)/den) if den>0 else 0.,agreement=float(np.mean(a.argmax(1)==b.argmax(1))))

def checked_io(itp):
    ins=itp.get_input_details();outs=itp.get_output_details()
    if len(ins)!=1 or len(outs)!=1:raise RuntimeError('Expected one TFLite input/output')
    x,y=ins[0],outs[0];result=[]
    for t,expected in ((x,(1,512,512,3)),(y,(1,128,128,150))):
        q=t['quantization_parameters'];ss=q['scales'];zz=q['zero_points']
        if tuple(t['shape'])!=expected or t['dtype']!=np.int8 or len(ss)!=1 or len(zz)!=1 or not np.isfinite(ss[0]) or ss[0]<=0 or not -128<=int(zz[0])<=127:raise RuntimeError(f'Unexpected INT8 IO: {t}')
        result.append(dict(name=t['name'],shape=list(expected),dtype='int8',scale=float(ss[0]),zero_point=int(zz[0])))
    return x,y,result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export-dir',type=Path,required=True);p.add_argument('--legacy-pipeline',type=Path,default=Path(__file__).resolve().parent/'legacy_segformer_conversion');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--calib-samples',type=int,default=64);p.add_argument('--timeout-sec',type=int,default=1800);p.add_argument('--min-cosine',type=float,default=.8);p.add_argument('--min-pixel-agreement',type=float,default=.5);p.add_argument('--reference-tflite',type=Path);p.add_argument('--require-same-operator-types',action='store_true');p.add_argument('--onnx2tf',default='onnx2tf')
    a=p.parse_args(); a.output=a.output.resolve();a.export_dir=a.export_dir.resolve();a.legacy_pipeline=a.legacy_pipeline.resolve();a.output.mkdir(parents=True,exist_ok=False)
    report=a.output/'07_conversion_report.json';r={'status':'FAIL'}
    try:
        if a.calib_samples<1 or a.timeout_sec<30 or not 0<=a.min_cosine<=1 or not 0<=a.min_pixel_agreement<=1:raise ValueError('Invalid arguments')
        if a.require_same_operator_types and not a.reference_tflite:raise ValueError('--require-same-operator-types requires --reference-tflite')
        exp=json.loads((a.export_dir/'06_export_report.json').read_text());src=a.export_dir/'06_model.onnx'
        if exp.get('status')!='EXPORT_PASS' or exp.get('weight_policy')!='fp32_master_no_projection':raise RuntimeError('Stage06 not PASS')
        for k in ('06_model.onnx','06_calibration_nhwc.npy','06_parity_samples.npz'):
            if sha(a.export_dir/k)!=exp['files'][k]:raise RuntimeError('Export artifact SHA mismatch: '+k)
        source_hash=sha(src);r.update(source_onnx_sha256=source_hash,source_checkpoint_sha256=exp['source_sha256'],best_epoch=exp['best_epoch'],fake_q_best_miou=exp['best_miou'],export_report_sha256=sha(a.export_dir/'06_export_report.json'))
        names=['07e_segformer_identity_resize.py','07c_fix_remaining.py','07d_segformer_fast.py','08_audit_full_int8_six.py']
        r['legacy_source_sha256']={n:sha(a.legacy_pipeline/n) for n in names}
        identity,fix,fast,audit=[load(a.legacy_pipeline,n,'seg_qat_legacy_'+str(i)) for i,n in enumerate(names)]
        # Exactly the old successful original_concat branch. No split_conv, no approximation.
        calibration_src=a.export_dir/'06_calibration_nhwc.npy';arr=np.load(calibration_src,mmap_mode='r',allow_pickle=False)
        if arr.dtype!=np.float32 or arr.ndim!=4 or tuple(arr.shape[1:])!=(512,512,3) or a.calib_samples>arr.shape[0] or arr.shape[0]!=len(exp['calibration_paths']):raise RuntimeError('Invalid calibration NPY/count')
        if a.calib_samples==arr.shape[0]:calibration=calibration_src
        else:
            calibration=a.output/'07_calibration_nhwc.npy';np.save(calibration,np.asarray(arr[:a.calib_samples]));
        del arr
        r.update(calibration_count=a.calib_samples,calibration_paths=exp['calibration_paths'][:a.calib_samples],calibration_npy_sha256=sha(calibration))
        with np.load(a.export_dir/'06_parity_samples.npz',allow_pickle=False) as z:
            xs=[np.ascontiguousarray(x[None]) for x in z['inputs']];fake=z['fake'];clean=z['clean']
        if not xs or len(xs)!=len(fake) or len(xs)!=len(clean) or len(xs)!=len(exp['parity_paths']):raise RuntimeError('Bad parity reference data')
        before,after,errors=identity.verify_identity_resize(src,xs,a.output)
        shapes=fix.probe_segformer(src,xs[0],a.output);net=onnx.load(str(src));r['freeze_resize']=fix.freeze_segformer_resize(net,shapes)
        r['identity_resize']=dict(input=before,output=after,max_abs=errors,rewired=identity.remove_identity_resize(net,before,after))
        n=sum(n.op_type=='Erf' for n in net.graph.node)
        if n!=8:raise RuntimeError(f'Expected 8 Erf GELUs, got {n}; inspect legacy export topology')
        r['gelu_rewrite']=fix.exact_gelu_fusion(net);r['opset20_migrations']=fix.migrate_reduction_axes_opset20(net)
        ops=Counter(n.op_type for n in net.graph.node)
        if ops['Erf'] or ops['Gelu']!=8 or any('quantize' in k.lower() or k.startswith(('QLinear','MatMulInteger','ConvInteger')) for k in ops):raise RuntimeError('Unexpected rewritten graph')
        onnx.checker.check_model(net);candidate=a.output/'07_compatible.onnx';onnx.save(net,str(candidate));r['candidate_sha256']=sha(candidate);r['onnx_operators']=dict(ops)
        r['rewrite_parity']=fix.parity(src,candidate,xs,atol=1e-4,rtol=1e-4)
        private=a.output/'converter_input.onnx';shutil.copy2(candidate,private)
        prep=exp['preprocessing'];mean=json.dumps([[[prep['mean']]]],separators=(',',':'));std=json.dumps([[[prep['std']]]],separators=(',',':'))
        cmd=[a.onnx2tf,'-i',str(private),'-o',str(a.output/'converted'),'-tb','tf_converter','-dsm','-oiqt','-iqd','int8','-oqd','int8','-cind',exp['onnx']['input_name'],str(calibration),mean,std]
        r['converter_command']=cmd;write(report,r);print('Converting original_concat:',cmd,flush=True)
        log=a.output/'onnx2tf.log';rc=identity.run_converter(cmd,log,a.timeout_sec);r['converter_exit_code']=rc
        if rc!=0:raise RuntimeError('onnx2tf failed:\n'+'\n'.join(log.read_text(errors='replace').splitlines()[-25:]))
        matches=list((a.output/'converted').rglob('*full_integer_quant.tflite'))
        if len(matches)!=1:raise RuntimeError(f'Expected exactly one Full INT8 TFLite, got {len(matches)}')
        model=matches[0];r.update(tflite_path=str(model),tflite_sha256=sha(model),tflite_size_bytes=model.stat().st_size)
        # Reuse old Stage08 audit logic now, formal Stage08 remains separate.
        structural,_,_=audit.inspect(model,audit.schema());write(a.output/'07_structural_precheck.json',structural)
        r['structural_status']=structural['structural_status'];r['operator_histogram']=structural['operator_histogram']
        if structural['structural_status']!='STRUCTURAL_PASS':raise RuntimeError('Full INT8 audit failed; see 07_structural_precheck.json')
        if a.reference_tflite:
            old,_,_=audit.inspect(a.reference_tflite,audit.schema());oldops=old['operator_histogram'];newops=r['operator_histogram']
            r['operator_histogram_comparison']=dict(reference_sha256=old['sha256'],same_histogram=oldops==newops,same_types=set(oldops)==set(newops),new_types=sorted(set(newops)-set(oldops)),missing_types=sorted(set(oldops)-set(newops)),delta={k:newops.get(k,0)-oldops.get(k,0) for k in sorted(set(oldops)|set(newops)) if newops.get(k,0)!=oldops.get(k,0)})
            print('Operator comparison:',r['operator_histogram_comparison'],flush=True)
            if a.require_same_operator_types and set(oldops)!=set(newops):raise RuntimeError('Operator types differ from old successful TFLite; inspect report')
        itp=fast.make_interpreter(model);itp.allocate_tensors();inp,out,io=checked_io(itp);r['tflite_io']=io
        si,zi=io[0]['scale'],io[0]['zero_point'];so,zo=io[1]['scale'],io[1]['zero_point']; sess=ort.InferenceSession(str(src),providers=['CPUExecutionProvider']);smoke=[]
        for i,x in enumerate(xs):
            q=np.clip(np.rint(x.transpose(0,2,3,1)/si+zi),-128,127).astype(np.int8);itp.set_tensor(int(inp['index']),q);itp.invoke()
            y=(itp.get_tensor(int(out['index'])).astype(np.float32)-zo)*so;y=y.transpose(0,3,1,2)
            ref=sess.run(None,{exp['onnx']['input_name']:x})[0]
            row=dict(image=exp['parity_paths'][i],vs_onnx=compare(ref,y),vs_fake_q=compare(fake[i:i+1],y),vs_clean_pytorch=compare(clean[i:i+1],y));smoke.append(row);print('INT8 smoke',i,row,flush=True)
        r['numerical_smoke']=smoke
        if sha(src)!=source_hash or sha(candidate)!=r['candidate_sha256'] or sha(calibration)!=r['calibration_npy_sha256']:raise RuntimeError('Source or calibration changed during conversion')
        ok=all(v['vs_onnx']['cosine']>=a.min_cosine and v['vs_onnx']['agreement']>=a.min_pixel_agreement for v in smoke)
        r['status']='CONVERSION_PASS' if ok else 'SUSPECT_NUMERICS';r['warning']='Structural PASS and small smoke tests are not full ADE20K accuracy or NPU compatibility. Recalibration does not preserve QAT grids.'
        write(report,r);print(json.dumps({k:r[k] for k in ('status','structural_status','tflite_path','tflite_size_bytes','tflite_io','operator_histogram')},indent=2),flush=True);return 0 if ok else 2
    except Exception as e:
        r.update(status='FAIL',error=str(e));write(report,r);raise
if __name__=='__main__':raise SystemExit(main())
