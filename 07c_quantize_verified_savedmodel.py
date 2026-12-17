#!/usr/bin/env python3
"""Quantize a verified strict FP32 SavedModel without re-running onnx2tf."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import onnxruntime as ort
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter, OpResolverType


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def layout(x, shape):
    if tuple(x.shape) == tuple(shape):
        return np.ascontiguousarray(x)
    y = x.transpose(0, 2, 3, 1)
    if tuple(y.shape) == tuple(shape):
        return np.ascontiguousarray(y)
    raise ValueError(f'Unexpected input shape {shape}')


def nchw(y):
    y = np.asarray(y)
    if y.shape == (1, 150, 128, 128):
        return y
    if y.shape == (1, 128, 128, 150):
        return y.transpose(0, 3, 1, 2)
    raise ValueError(f'Unexpected output shape {y.shape}')


def metrics(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Bad output pair')
    d = b - a
    return dict(nmse=float(np.mean(d*d)/max(np.mean(a*a), 1e-12)),
                mean_abs=float(np.mean(abs(d))), max_abs=float(np.max(abs(d))),
                cosine=float(np.sum(a*b)/max(np.linalg.norm(a.ravel())*np.linalg.norm(b.ravel()), 1e-12)),
                agreement=float(np.mean(a.argmax(1)==b.argmax(1))))


def fp_pass(m):
    return m['nmse'] <= 1e-6 and m['agreement'] >= .999 and m['cosine'] >= .99999


def make_itp(path):
    it = Interpreter(model_path=str(path), num_threads=1,
                     experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    i, o = it.get_input_details(), it.get_output_details()
    if len(i) != 1 or len(o) != 1:
        raise ValueError('Expected one input and output')
    return it, i[0], o[0]


def invoke(it, i, o, x):
    it.set_tensor(int(i['index']), np.ascontiguousarray(x))
    it.invoke()
    return it.get_tensor(int(o['index']))


def grid(t):
    q = t['quantization_parameters']; s, z = q['scales'], q['zero_points']
    if t['dtype'] != np.int8 or len(s) != 1 or len(z) != 1 or not np.isfinite(s[0]) or s[0] <= 0:
        raise ValueError('Expected INT8 per-tensor IO')
    return float(s[0]), int(z[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('export-dir', 'saved-model', 'output'):
        p.add_argument('--'+k, required=True, type=Path)
    p.add_argument('--calib-samples', type=int, default=64)
    a = p.parse_args(); a.output = a.output.resolve(); a.saved_model = a.saved_model.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    rp = a.output/'07_conversion_report.json'
    r = {'status':'FAIL', 'saved_model':str(a.saved_model), 'tensorflow_version':tf.__version__}
    def save(): rp.write_text(json.dumps(r, indent=2, allow_nan=False)+'\n')
    try:
        e = json.loads((a.export_dir/'06_export_report.json').read_text())
        if e['status'] != 'EXPORT_PASS': raise ValueError('Stage 06 not PASS')
        for k in ('06_model.onnx','06_calibration_nhwc.npy','06_parity_samples.npz'):
            if sha(a.export_dir/k) != e['files'][k]: raise ValueError(f'SHA mismatch: {k}')
        r['source_onnx_sha256'] = e['files']['06_model.onnx']
        r['saved_model_files'] = {str(f.relative_to(a.saved_model)):sha(f) for f in sorted(a.saved_model.rglob('*')) if f.is_file()}
        if not (a.saved_model/'saved_model.pb').is_file(): raise ValueError('Missing saved_model.pb')
        sm = tf.saved_model.load(str(a.saved_model)); print('Signatures:', list(sm.signatures), flush=True)
        if 'serving_default' in sm.signatures: key = 'serving_default'
        elif len(sm.signatures) == 1: key = next(iter(sm.signatures))
        else: raise ValueError('Ambiguous/missing SavedModel signature')
        fn = sm.signatures[key]; pos, kw = fn.structured_input_signature
        if pos or len(kw) != 1: raise ValueError(f'Unsupported signature: {fn.structured_input_signature}')
        name, spec = next(iter(kw.items())); shape = spec.shape.as_list()
        if len(shape) != 4 or spec.dtype != tf.float32: raise ValueError(f'Unexpected input {spec}')
        if shape[0] is None: shape[0] = 1
        if tuple(shape) not in ((1,512,512,3),(1,3,512,512)): raise ValueError(f'Unexpected input shape {shape}')
        r.update(signature=key, input_name=name, input_shape=shape)
        sess = ort.InferenceSession(str(a.export_dir/'06_model.onnx'), providers=['CPUExecutionProvider'])
        on = sess.get_inputs()[0].name
        with np.load(a.export_dir/'06_parity_samples.npz', allow_pickle=False) as z:
            xs = z['inputs']; fake = z['fake']
        if len(xs) == 0 or len(xs) != len(fake): raise ValueError('Invalid parity data')
        refs = [sess.run(None,{on:x[None]})[0] for x in xs]
        tf_rows = []
        for n,(x,y) in enumerate(zip(xs,refs)):
            out = fn(**{name:tf.convert_to_tensor(layout(x[None],shape))})
            if len(out) != 1: raise ValueError('Expected one SavedModel output')
            m = metrics(y,nchw(next(iter(out.values())).numpy())); tf_rows.append(m)
            print('SAVEDMODEL parity', n, m, flush=True)
        r['savedmodel_parity'] = tf_rows; save()
        if not all(map(fp_pass, tf_rows)): raise RuntimeError('SavedModel parity FAIL; INT8 not attempted')
        def converter(): return tf.lite.TFLiteConverter.from_saved_model(str(a.saved_model), signature_keys=[key])
        fp = a.output/'verified_float32.tflite'; fp.write_bytes(converter().convert())
        it,i,o = make_itp(fp)
        if i['dtype'] != np.float32 or o['dtype'] != np.float32: raise ValueError('Unexpected FP32 IO')
        rows = []
        for n,(x,y) in enumerate(zip(xs,refs)):
            m=metrics(y,nchw(invoke(it,i,o,layout(x[None],i['shape'])))); rows.append(m)
            print('FP32 TFLite parity',n,m,flush=True)
        r['float_parity']=rows; r['float_tflite_sha256']=sha(fp); save()
        if not all(map(fp_pass,rows)): raise RuntimeError('FP32 TFLite parity FAIL; INT8 not attempted')
        raw=np.load(a.export_dir/'06_calibration_nhwc.npy',mmap_mode='r',allow_pickle=False)
        mean=np.array(e['preprocessing']['mean'],np.float32); std=np.array(e['preprocessing']['std'],np.float32)
        if raw.dtype!=np.float32 or raw.shape[1:]!=(512,512,3) or not 1<=a.calib_samples<=len(raw) or mean.shape!=(3,) or std.shape!=(3,) or not np.all(std>0): raise ValueError('Invalid representative dataset')
        def representative():
            for n in range(a.calib_samples):
                img=raw[n:n+1]
                if not np.isfinite(img).all() or img.min()<0 or img.max()>1.000001: raise ValueError('Expected rescaled RGB [0,1]')
                x=((img-mean)/std).transpose(0,3,1,2)
                yield {name:layout(x,shape)}
        cv=converter(); cv.optimizations=[tf.lite.Optimize.DEFAULT]; cv.representative_dataset=representative
        cv.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        cv.inference_input_type=tf.int8; cv.inference_output_type=tf.int8; cv.allow_custom_ops=False
        qpath=a.output/'verified_full_integer_quant.tflite'; qpath.write_bytes(cv.convert())
        r.update(tflite_path=str(qpath), tflite_sha256=sha(qpath), tflite_size_bytes=qpath.stat().st_size, calibration_count=a.calib_samples)
        it,i,o=make_itp(qpath); si,zi=grid(i); so,zo=grid(o)
        if tuple(i['shape'])!=(1,512,512,3) or tuple(o['shape'])!=(1,128,128,150): raise ValueError('Unexpected INT8 deployment layout')
        r['input_grid']=[si,zi]; r['output_grid']=[so,zo]; rows=[]
        for n,(x,y,f) in enumerate(zip(xs,refs,fake)):
            q=np.clip(np.rint(layout(x[None],i['shape']).astype(np.float64)/si)+zi,-128,127).astype(np.int8)
            yd=nchw((invoke(it,i,o,q).astype(np.float32)-zo)*so)
            m=dict(vs_onnx=metrics(y,yd),vs_fake_q=metrics(f[None],yd)); rows.append(m); print('INT8 parity',n,m,flush=True)
        r['numerical_smoke']=rows
        ok=all(m['vs_onnx']['cosine']>=.8 and m['vs_onnx']['agreement']>=.5 for m in rows)
        r['status']='NUMERICAL_SMOKE_PASS' if ok else 'SUSPECT_NUMERICS'
        r['structural_status']='NOT_AUDITED'; r['warning']='Full INT8 converter requested; formal FlatBuffer operator/type audit still required. QAT grids are recalibrated.'
        save(); print(r['status'], rp, flush=True); return 0 if ok else 2
    except Exception as ex:
        r.update(status='FAIL',error=str(ex)); save(); raise
if __name__=='__main__': raise SystemExit(main())
