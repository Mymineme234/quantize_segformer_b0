#!/usr/bin/env python3
"""Audit verified 07c TFLite FlatBuffer, inventory and counted MACs."""
import argparse, importlib.util, collections, ast, math
from pathlib import Path
import numpy as np
from segformer_final_common import *

def legacy(path):
    spec=importlib.util.spec_from_file_location('legacy_audit',path); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('tflite','conversion-report','export-dir','graph-audit','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--reference-tflite',type=Path);p.add_argument('--require-same-operator-types',action='store_true');p.add_argument('--require-no-requantize',action='store_true');p.add_argument('--threads',type=int,default=1)
    p.add_argument('--legacy-audit',type=Path,default=Path(__file__).parent/'legacy_segformer_conversion/08_audit_full_int8_six.py')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);rp=a.output/'08_audit_report.json';r={'status':'FAIL'}
    try:
        c,e=verify_conversion(a.tflite,a.conversion_report,a.export_dir);g=read(a.graph_audit)
        if g['status']!='GRAPH_AUDIT_PASS' or g['parameters']!=e['parameter_count'] or g['input_shape']!=[1,3,512,512]:raise RuntimeError('Invalid stage02 audit')
        mod=legacy(a.legacy_audit);s=mod.schema();r,ops,tensors=mod.inspect(a.tflite,s);r['status']='FAIL';r['conversion_report_sha256']=sha(a.conversion_report);r['graph_audit_sha256']=sha(a.graph_audit)
        bad=r['violations']; hist=r['operator_histogram']; old=OLD_HIST
        if a.reference_tflite:
            ref,_,_=mod.inspect(a.reference_tflite,s);old=ref['operator_histogram'];r['reference_sha256']=ref['sha256']
        r['operator_comparison']={k:dict(reference=old.get(k,0),current=hist.get(k,0),delta=hist.get(k,0)-old.get(k,0)) for k in sorted(set(old)|set(hist))}
        r['same_operator_types']=set(old)==set(hist);r['same_operator_histogram']=old==hist
        if a.require_same_operator_types and not r['same_operator_types']:bad.append({'reason':'operator_type_set_changed'})
        if r['subgraphs']!=1:bad.append({'reason':'unexpected_subgraphs'})
        r['integer_requantize_count']=hist.get('QUANTIZE',0)
        if a.require_no_requantize and r['integer_requantize_count']:bad.append({'reason':'unexpected_integer_requantize'})
        # Parse actual FlatBuffer for full quant metadata, stored constants and MACs.
        raw=a.tflite.read_bytes();m=s.Model.GetRootAsModel(raw,0);sg=m.Subgraphs(0)
        ts={}; buf_seen=set(); stored=collections.Counter(); stored_elements=collections.Counter(); weight_ids=set();bias_ids=set();macs=collections.Counter();errors=[]
        for row in tensors:
            if row['subgraph']!=0:continue
            i=row['index'];t=sg.Tensors(i);q=t.Quantization();sc=[float(q.Scale(j)) for j in range(q.ScaleLength())] if q else [];zp=[int(q.ZeroPoint(j)) for j in range(q.ZeroPointLength())] if q else []
            sh=mod.vec(t,'Shape');bi=int(t.Buffer());row.update(buffer_index=bi,elements=math.prod(sh),scales=sc,zero_points=zp);ts[i]=row
            if row['bytes'] and bi not in buf_seen:buf_seen.add(bi);stored[row['dtype']]+=row['bytes'];stored_elements[row['dtype']]+=row['elements']
            if row['live'] and row['dtype']=='INT8':
                if len(sc)!=len(zp) or not sc or any(not -128<=z<=127 for z in zp):bad.append(dict(reason='invalid_quant_metadata',tensor=i))
                if len(sc)>1 and (not 0<=row['quant_axis']<len(sh) or sh[row['quant_axis']]!=len(sc)):bad.append(dict(reason='invalid_per_axis_scale_count',tensor=i))
        for row in ops:
            if row['subgraph']!=0:continue
            op=sg.Operators(row['index']);ins=mod.vec(op,'Inputs');outs=mod.vec(op,'Outputs');typ=row['op'];row['macs']=0
            if not row['live']:continue
            try:
                o=ts[outs[0]];shape=ast.literal_eval(o['shape']);n=math.prod(shape)
                if typ in ('CONV_2D','DEPTHWISE_CONV_2D','FULLY_CONNECTED'):
                    w=ts[ins[1]];ws=ast.literal_eval(w['shape']);weight_ids.add(ins[1]);
                    if w['bytes']!=w['elements']:bad.append(dict(reason='unexpected_int8_weight_storage',operator=row['index']))
                    if any(w['zero_points']):bad.append(dict(reason='nonzero_weight_zero_point',operator=row['index']))
                    if len(ins)>2 and ins[2]>=0:
                        bias_ids.add(ins[2]);b=ts[ins[2]];bs=b['scales'];xs=ts[ins[0]]['scales'];wscl=w['scales']
                        if len(xs)!=1 or len(bs)!=len(wscl) or any(b['zero_points']) or not np.allclose(bs,np.asarray(wscl)*xs[0],rtol=1e-4,atol=0):bad.append(dict(reason='invalid_bias_grid',operator=row['index']))
                    k=math.prod(ws[1:]) if typ!='DEPTHWISE_CONV_2D' else math.prod(ws[1:3]);row['macs']=n*k
                elif typ=='BATCH_MATMUL':
                    if any(ts[t]['dtype']!='INT8' for t in (ins[0],ins[1],outs[0])):bad.append(dict(reason='BMM_not_int8',operator=row['index']))
                    ash=ast.literal_eval(ts[ins[0]]['shape']);bsh=ast.literal_eval(ts[ins[1]]['shape']);opt=s.BatchMatMulOptions();tbl=op.BuiltinOptions();
                    if tbl is not None:opt.Init(tbl.Bytes,tbl.Pos)
                    adjx=opt.AdjX() if tbl is not None else False;adjy=opt.AdjY() if tbl is not None else False
                    k=ash[-2] if adjx else ash[-1];kb=bsh[-1] if adjy else bsh[-2]
                    if k!=kb:raise ValueError('BMM contraction dimensions mismatch')
                    row['macs']=n*k
                macs[typ]+=row['macs']
            except Exception as ex:errors.append({'operator':row['index'],'type':typ,'error':str(ex)})
        if errors:bad.append({'reason':'mac_or_metadata_inspection_failed','details':errors})
        def distinct_storage(ids):
            uniq={ts[i]['buffer_index']:ts[i] for i in ids};return dict(tensors=len(ids),unique_buffers=len(uniq),elements=sum(t['elements'] for t in uniq.values()),bytes=sum(t['bytes'] for t in uniq.values()))
        r.update(tensor_dtype_histogram=dict(collections.Counter(x['dtype'] for x in tensors)),live_tensor_dtype_histogram=dict(collections.Counter(x['dtype'] for x in tensors if x['live'])),stored_constant_bytes_by_dtype=dict(stored),stored_constant_elements_by_dtype=dict(stored_elements),affine_weights=distinct_storage(weight_ids),affine_bias=distinct_storage(bias_ids),original_parameters=g['parameters'],operator_types=len(hist),counted_macs_by_operator={k:v for k,v in macs.items() if v},counted_macs=sum(macs.values()),original_counted_macs=g['total_counted_macs'],mac_scope='Conv2D, DepthwiseConv2D, FullyConnected, BatchMatMul only; 2 ops/MAC convention; excludes elementwise, reductions, activation, resize, memory movement')
        lite=Lite(a.tflite,a.threads);r['runtime_io']=lite.info();
        with np.load(a.export_dir/'06_parity_samples.npz',allow_pickle=False) as data: y,dt,info,codes=lite.run(data['inputs'][0:1])
        r['smoke']=dict(invoke_ms=dt,**info);r['status']=r['structural_status']='STRUCTURAL_FAIL' if bad else 'STRUCTURAL_PASS';r['environment']=env_info()
        csv_write(a.output/'08_operators.csv',ops);csv_write(a.output/'08_tensors.csv',tensors);csv_write(a.output/'08_operator_summary.csv',[dict(operator=k,**v) for k,v in r['operator_comparison'].items()]);write(rp,r)
        print(json.dumps({k:r[k] for k in ('status','operator_count','operator_types','operator_histogram','same_operator_histogram','live_tensor_dtype_histogram','affine_weights','affine_bias','original_parameters','counted_macs','original_counted_macs','size_bytes','runtime_io','violations')},indent=2));return 0 if not bad else 2
    except Exception as ex:r.update(status='FAIL',error=str(ex));write(rp,r);raise
if __name__=='__main__':raise SystemExit(main())
