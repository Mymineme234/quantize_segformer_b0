#!/usr/bin/env python3
"""Stage 08: strict FlatBuffer Full INT8 audit for six models."""

import argparse
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

MODELS = {
    'bisenetv2':
        'bisenetv2/07_trial_n64_globalpool/converted/'
        'converter_input_full_integer_quant.tflite',
    'crossvit_tiny':
        'crossvit_tiny/07c_exact_gelu_v2_n64/tflite/'
        'converter_input_full_integer_quant.tflite',
    'pidnet_s':
        'pidnet_s/07_litert_n64_isolated/'
        '07_converter_input_n64_isolated_full_integer_quant.tflite',
    'seaformer_tiny':
        'seaformer_tiny/07_litert_n64_isolated/'
        '07_converter_input_n64_isolated_full_integer_quant.tflite',
    'mobilevit_xxs':
        'mobilevit_xxs/07_litert_n64_isolated/'
        '07_converter_input_n64_isolated_full_integer_quant.tflite',
    'segformer_b0':
        'segformer_b0/07e_identity_gelu_v2_n64/original_concat/'
        'converted/converter_input_full_integer_quant.tflite',
}

REVIEW = {
    'GELU', 'SOFTMAX', 'BATCH_MATMUL',
    'RESIZE_BILINEAR', 'TRANSPOSE', 'MEAN',
    'RSQRT', 'SQRT', 'GATHER', 'STRIDED_SLICE',
    'PAD', 'TILE', 'SELECT_V2', 'TRANSPOSE_CONV',
    'FULLY_CONNECTED',
}

DATA = {
    'CONV_2D', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED',
    'BATCH_MATMUL', 'GELU', 'SOFTMAX', 'LOGISTIC',
    'TANH', 'RELU', 'RELU6', 'HARD_SWISH',
    'LEAKY_RELU', 'PRELU', 'L2_NORMALIZATION',
    'SQUARE', 'SQUARED_DIFFERENCE', 'ADD', 'MUL',
    'SUB', 'DIV', 'MAXIMUM', 'MINIMUM',
    'AVERAGE_POOL_2D', 'MAX_POOL_2D',
    'RESIZE_BILINEAR', 'RESIZE_NEAREST_NEIGHBOR',
    'ABS', 'NEG', 'SUM', 'REDUCE_MAX',
    'REDUCE_MIN', 'TRANSPOSE_CONV', 'MEAN',
    'RSQRT', 'SQRT', 'EXP', 'LOG',
    'CONCATENATION', 'PAD', 'PADV2',
}

ALLOWED = {'INT8', 'INT32', 'INT64', 'BOOL'}


def schema():
    try:
        from tensorflow.lite.python import (
            schema_py_generated as s
        )
        return s
    except ImportError:
        import tflite as s
        return s


def jwrite(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            obj, ensure_ascii=False,
            indent=2, allow_nan=False
        ) + '\n',
        encoding='utf8',
    )


def cwrite(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(
        'w', newline='', encoding='utf8'
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields,
            extrasaction='ignore'
        )
        writer.writeheader()
        writer.writerows(rows)


def vec(obj, name):
    return [
        int(getattr(obj, name)(i))
        for i in range(
            getattr(obj, name + 'Length')()
        )
    ]


def txt(value):
    if isinstance(value, bytes):
        return value.decode('utf8', 'replace')
    return str(value or '')


def qinfo(tensor):
    q = tensor.Quantization()

    if q is None:
        return {
            'n': 0, 'z': 0,
            'scale_min': None,
            'scale_max': None,
            'axis': None,
            'valid': False,
        }

    scales = [
        float(q.Scale(i))
        for i in range(q.ScaleLength())
    ]
    z = q.ZeroPointLength()

    return {
        'n': len(scales),
        'z': z,
        'scale_min': min(scales) if scales else None,
        'scale_max': max(scales) if scales else None,
        'axis': int(q.QuantizedDimension()),
        'valid': (
            bool(scales)
            and all(
                np.isfinite(x) and x > 0
                for x in scales
            )
            and z in (0, 1, len(scales))
        ),
    }


def inspect(path, s):
    raw = path.read_bytes()

    if raw[4:8] != b'TFL3':
        raise ValueError('Not a TFL3 FlatBuffer')

    model = s.Model.GetRootAsModel(raw, 0)

    tnames = {
        int(getattr(s.TensorType, k)): k
        for k in dir(s.TensorType)
        if type(getattr(s.TensorType, k)) is int
    }

    onames = {
        int(getattr(s.BuiltinOperator, k)): k
        for k in dir(s.BuiltinOperator)
        if type(getattr(s.BuiltinOperator, k)) is int
    }

    violations = []
    examples = collections.defaultdict(list)
    all_ops = collections.Counter()
    live_ops = collections.Counter()

    op_rows = []
    tensor_rows = []
    external = []
    live_n = 0

    def bad(reason, **info):
        violations.append({
            'reason': reason, **info
        })

    for gi in range(model.SubgraphsLength()):
        graph = model.Subgraphs(gi)
        tensors = []

        for ti in range(graph.TensorsLength()):
            t = graph.Tensors(ti)
            bi = int(t.Buffer())
            buf = model.Buffers(bi)

            tensors.append({
                'id': ti,
                'name': txt(t.Name()),
                'shape': vec(t, 'Shape'),
                'dtype': tnames.get(
                    int(t.Type()),
                    f'UNKNOWN_{t.Type()}'
                ),
                'bytes': int(buf.DataLength()),
                'q': qinfo(t),
            })

        operators = []
        producer = {}

        for oi in range(graph.OperatorsLength()):
            op = graph.Operators(oi)
            oc = model.OperatorCodes(
                op.OpcodeIndex()
            )

            code = max(
                int(oc.BuiltinCode()),
                int(oc.DeprecatedBuiltinCode())
            )

            typ = onames.get(
                code, f'UNKNOWN_OP_{code}'
            )

            if code == int(s.BuiltinOperator.CUSTOM):
                typ = 'CUSTOM:' + txt(oc.CustomCode())

            ins = vec(op, 'Inputs')
            outs = vec(op, 'Outputs')

            operators.append({
                'id': oi,
                'type': typ,
                'version': int(oc.Version()),
                'in': ins,
                'out': outs,
            })

            for tid in outs:
                if tid >= 0:
                    if tid in producer:
                        bad(
                            'duplicate_producer',
                            subgraph=gi,
                            tensor=tid,
                        )
                    producer[tid] = oi

        inputs = vec(graph, 'Inputs')
        outputs = vec(graph, 'Outputs')

        if not inputs or not outputs:
            bad('empty_graph_io', subgraph=gi)

        if gi == 0 and (
            len(inputs) != 1 or len(outputs) != 1
        ):
            bad(
                'unexpected_main_io_count',
                inputs=len(inputs),
                outputs=len(outputs),
            )

        seen = set()
        live = set()
        stack = outputs[:]

        while stack:
            ti = stack.pop()

            if ti < 0 or ti in live:
                continue

            live.add(ti)
            oi = producer.get(ti)

            if oi is not None and oi not in seen:
                seen.add(oi)
                stack.extend(operators[oi]['in'])

        live.update(inputs)
        live_n += len(live)

        for side, ids in [
            ('input', inputs),
            ('output', outputs),
        ]:
            for ti in ids:
                if not 0 <= ti < len(tensors):
                    bad(
                        'invalid_graph_io',
                        subgraph=gi,
                        tensor=ti,
                    )
                    continue

                t = tensors[ti]

                if gi == 0:
                    external.append({
                        'side': side, **t
                    })

                    if (
                        t['dtype'] != 'INT8'
                        or not t['q']['valid']
                    ):
                        bad(
                            'invalid_external_int8',
                            side=side,
                            dtype=t['dtype'],
                            name=t['name'],
                        )

        for t in tensors:
            used = t['id'] in live

            if used:
                if t['dtype'] not in ALLOWED:
                    bad(
                        'noninteger_live_tensor',
                        subgraph=gi,
                        tensor=t['id'],
                        dtype=t['dtype'],
                        name=t['name'],
                    )

                if (
                    t['dtype'] == 'INT8'
                    and not t['q']['valid']
                ):
                    bad(
                        'invalid_int8_quant',
                        subgraph=gi,
                        tensor=t['id'],
                        name=t['name'],
                    )

            tensor_rows.append({
                'subgraph': gi,
                'index': t['id'],
                'live': int(used),
                'name': t['name'],
                'shape': str(t['shape']),
                'dtype': t['dtype'],
                'bytes': t['bytes'],
                'scale_count': t['q']['n'],
                'scale_min': t['q']['scale_min'],
                'scale_max': t['q']['scale_max'],
                'quant_axis': t['q']['axis'],
            })

        for op in operators:
            oi = op['id']
            typ = op['type']
            used = oi in seen

            all_ops[typ] += 1
            if used:
                live_ops[typ] += 1

            def get(i):
                return (
                    tensors[i]
                    if 0 <= i < len(tensors)
                    else None
                )

            ins = [get(i) for i in op['in']]
            outs = [get(i) for i in op['out']]

            if any(
                i >= len(tensors)
                for i in op['in'] + op['out']
            ):
                bad(
                    'bad_tensor_index',
                    subgraph=gi,
                    operator=oi,
                )

            wt = None
            if (
                typ in (
                    'CONV_2D',
                    'DEPTHWISE_CONV_2D',
                    'FULLY_CONNECTED',
                    'TRANSPOSE_CONV',
                )
                and len(ins) > 1
            ):
                wt = ins[1]

            op_rows.append({
                'subgraph': gi,
                'index': oi,
                'live': int(used),
                'op': typ,
                'version': op['version'],
                'inputs': str([
                    (x['id'], x['dtype'], x['shape'])
                    if x else None
                    for x in ins
                ]),
                'outputs': str([
                    (x['id'], x['dtype'], x['shape'])
                    if x else None
                    for x in outs
                ]),
                'weight_shape':
                    str(wt['shape']) if wt else '',
                'weight_dtype':
                    wt['dtype'] if wt else '',
                'weight_bytes':
                    wt['bytes'] if wt else '',
            })

            if len(examples[typ]) < 2:
                examples[typ].append({
                    'subgraph': gi,
                    'index': oi,
                    'version': op['version'],
                    'inputs': ins,
                    'outputs': outs,
                    'weights': wt,
                })

            if (
                typ == 'DEQUANTIZE'
                or typ.startswith(
                    ('CUSTOM:', 'UNKNOWN_OP_')
                )
            ):
                bad(
                    'forbidden_operator',
                    subgraph=gi,
                    operator=oi,
                    op=typ,
                )

            if not used:
                continue

            if typ == 'QUANTIZE':
                if any(
                    t is None or t['dtype'] != 'INT8'
                    for t in ins + outs
                ):
                    bad(
                        'quantize_float_boundary',
                        subgraph=gi,
                        operator=oi,
                    )

            if typ in (
                'CONV_2D',
                'DEPTHWISE_CONV_2D',
                'FULLY_CONNECTED',
            ):
                if (
                    len(ins) < 2
                    or not outs
                    or any(
                        t is None
                        for t in (
                            ins[0],
                            ins[1],
                            outs[0],
                        )
                    )
                ):
                    bad(
                        'malformed_linear',
                        subgraph=gi,
                        operator=oi,
                    )
                else:
                    if [
                        ins[0]['dtype'],
                        ins[1]['dtype'],
                        outs[0]['dtype'],
                    ] != ['INT8'] * 3:
                        bad(
                            'linear_not_int8',
                            subgraph=gi,
                            operator=oi,
                            op=typ,
                        )

                    if not ins[1]['q']['valid']:
                        bad(
                            'invalid_weight_scale',
                            subgraph=gi,
                            operator=oi,
                        )

                    if (
                        len(ins) > 2
                        and ins[2]
                        and ins[2]['dtype'] != 'INT32'
                    ):
                        bad(
                            'invalid_bias_type',
                            subgraph=gi,
                            operator=oi,
                        )

            if typ == 'TRANSPOSE_CONV':
                if (
                    len(ins) < 3
                    or not outs
                    or any(
                        t is None
                        for t in (
                            ins[1],
                            ins[2],
                            outs[0],
                        )
                    )
                ):
                    bad(
                        'malformed_transpose_conv',
                        subgraph=gi,
                        operator=oi,
                    )
                elif [
                    ins[1]['dtype'],
                    ins[2]['dtype'],
                    outs[0]['dtype'],
                ] != ['INT8'] * 3:
                    bad(
                        'transpose_conv_not_int8',
                        subgraph=gi,
                        operator=oi,
                    )

            if typ in DATA and outs and outs[0]:
                dt = outs[0]['dtype']

                shape_math = (
                    dt in ('INT32', 'INT64')
                    and all(
                        x is None
                        or x['dtype'] in (
                            'INT32', 'INT64'
                        )
                        for x in ins
                    )
                )

                if dt != 'INT8' and not shape_math:
                    bad(
                        'non_int8_data_output',
                        subgraph=gi,
                        operator=oi,
                        op=typ,
                        dtype=dt,
                    )

    if not all_ops:
        bad('empty_operator_graph')

    sha = hashlib.sha256(raw).hexdigest()

    result = {
        'path': str(path),
        'sha256': sha,
        'size_bytes': len(raw),
        'subgraphs': model.SubgraphsLength(),
        'external_io': external,
        'operator_histogram':
            dict(sorted(all_ops.items())),
        'live_operator_histogram':
            dict(sorted(live_ops.items())),
        'operator_examples':
            dict(sorted(examples.items())),
        'portability_review': {
            k: all_ops[k]
            for k in sorted(REVIEW)
            if all_ops[k]
        },
        'operator_count': sum(all_ops.values()),
        'live_operator_count': sum(live_ops.values()),
        'live_tensor_count': live_n,
        'violations': violations,
        'structural_status': (
            'STRUCTURAL_PASS'
            if not violations
            else 'STRUCTURAL_FAIL'
        ),
    }

    return result, op_rows, tensor_rows


def smoke(path):
    from ai_edge_litert.interpreter import Interpreter

    try:
        from ai_edge_litert.interpreter import OpResolverType

        interpreter = Interpreter(
            model_path=str(path),
            num_threads=1,
            experimental_op_resolver_type=(
                OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
            ),
        )
    except (ImportError, AttributeError, TypeError):
        interpreter = Interpreter(
            model_path=str(path),
            num_threads=1,
        )

    interpreter.allocate_tensors()

    for item in interpreter.get_input_details():
        if np.dtype(item['dtype']) != np.dtype('int8'):
            raise RuntimeError(
                'Runtime input is not int8'
            )

        zero = int(item['quantization'][1])
        zero = max(-128, min(127, zero))

        data = np.full(
            tuple(item['shape']),
            zero,
            dtype=np.int8,
        )

        interpreter.set_tensor(
            item['index'],
            data,
        )

    interpreter.invoke()

    results = []

    for item in interpreter.get_output_details():
        value = interpreter.get_tensor(item['index'])

        if value.dtype != np.int8:
            raise RuntimeError(
                'Runtime output is not int8'
            )

        results.append({
            'shape': list(value.shape),
            'dtype': str(value.dtype),
            'min': int(value.min()),
            'max': int(value.max()),
        })

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--root', type=Path,
        default=Path('runs'),
    )
    parser.add_argument(
        '--out', type=Path,
        default=None,
    )
    parser.add_argument(
        '--only', nargs='+',
        choices=list(MODELS),
    )
    parser.add_argument(
        '--no-invoke', action='store_true',
    )

    args = parser.parse_args()

    root = args.root.resolve()
    out = (
        args.out or root / '08_audit_six'
    ).resolve()

    out.mkdir(parents=True, exist_ok=True)

    s = schema()
    selected = args.only or list(MODELS)

    summary = []
    matrix = collections.defaultdict(dict)

    for name in selected:
        path = root / MODELS[name]

        record = {
            'model': name,
            'path': str(path),
            'structural_status': 'STRUCTURAL_FAIL',
            'runtime_smoke': 'NOT_RUN',
            'violations': [],
        }

        try:
            if not path.is_file():
                raise FileNotFoundError(path)

            result, ops, tensors = inspect(path, s)
            record.update(result)

            cwrite(
                out / name / '08_operators.csv',
                list(ops[0]) if ops else ['subgraph'],
                ops,
            )

            cwrite(
                out / name / '08_tensors.csv',
                list(tensors[0])
                if tensors else ['subgraph'],
                tensors,
            )

            for k, v in record[
                'operator_histogram'
            ].items():
                matrix[k][name] = v

            if args.no_invoke:
                record['runtime_smoke'] = 'SKIPPED'

            elif (
                record['structural_status']
                == 'STRUCTURAL_PASS'
            ):
                try:
                    record['runtime_outputs'] = smoke(path)
                    record['runtime_smoke'] = 'PASS'

                except Exception as exc:
                    record['runtime_smoke'] = 'FAIL'
                    record['runtime_error'] = (
                        f'{type(exc).__name__}: {exc}'
                    )
            else:
                record['runtime_smoke'] = (
                    'SKIPPED_STRUCTURAL_FAIL'
                )

        except Exception as exc:
            record['error'] = (
                f'{type(exc).__name__}: {exc}'
            )
            record['violations'].append({
                'reason': 'audit_exception',
                'details': record['error'],
            })

        record['status'] = (
            'AUDIT_PASS'
            if (
                record['structural_status']
                == 'STRUCTURAL_PASS'
                and record['runtime_smoke']
                in ('PASS', 'SKIPPED')
            )
            else 'AUDIT_FAIL'
        )

        jwrite(
            out / name / '08_audit.json',
            record,
        )

        summary.append({
            'model': name,
            'status': record['status'],
            'structural':
                record['structural_status'],
            'runtime': record['runtime_smoke'],
            'ops': record.get(
                'operator_count', 0
            ),
            'live_ops': record.get(
                'live_operator_count', 0
            ),
            'types': len(
                record.get(
                    'operator_histogram', {}
                )
            ),
            'violations': len(
                record['violations']
            ),
            'mib': round(
                record.get(
                    'size_bytes', 0
                ) / 1048576,
                3,
            ),
        })

        print(
            '[08]', name,
            record['status'],
            'ops=', summary[-1]['ops'],
            'violations=',
            summary[-1]['violations'],
            'runtime=',
            record['runtime_smoke'],
            flush=True,
        )

        for violation in record['violations'][:5]:
            print(
                '  VIOLATION',
                violation,
                flush=True,
            )

    cwrite(
        out / '08_summary.csv',
        list(summary[0]),
        summary,
    )

    jwrite(
        out / '08_summary.json',
        {
            'models': summary,
            'pass': sum(
                x['status'] == 'AUDIT_PASS'
                for x in summary
            ),
        },
    )

    rows = [
        {
            'operator': op,
            **{
                n: matrix[op].get(n, 0)
                for n in MODELS
            },
        }
        for op in sorted(matrix)
    ]

    cwrite(
        out / '08_operator_matrix.csv',
        ['operator', *MODELS],
        rows,
    )

    md = [
        '# Stage 08 — Full INT8 FlatBuffer audit',
        '',
        'Audits serialized TFLite operators, not XNNPACK DELEGATE nodes.',
        'INT32/INT64 metadata, indices and biases are allowed.',
        'FP32 live computation, DEQUANTIZE and CUSTOM/Flex are rejected.',
        'Structural PASS does not prove NPU support or numerical accuracy.',
        '',
        '| Model | Verdict | Runtime | Ops | Unique | Violations | MiB |',
        '|---|---|---|---:|---:|---:|---:|',
    ]

    for x in summary:
        md.append(
            f"| {x['model']} | {x['status']} | "
            f"{x['runtime']} | {x['ops']} | "
            f"{x['types']} | {x['violations']} | "
            f"{x['mib']} |"
        )

    md.extend([
        '',
        '## Operator matrix',
        '',
        '| Operator | '
        + ' | '.join(MODELS)
        + ' |',
        '|---|'
        + '---:|' * len(MODELS),
    ])

    for x in rows:
        md.append(
            '| ' + x['operator']
            + ' | '
            + ' | '.join(
                str(x[n]) for n in MODELS
            )
            + ' |'
        )

    md.extend([
        '',
        'Each model folder contains:',
        '- 08_audit.json: detailed verdict and operator examples',
        '- 08_operators.csv: every operator and its IO/weights',
        '- 08_tensors.csv: tensor shape, dtype, and quantization',
        '',
    ])

    (out / '08_report.md').write_text(
        '\n'.join(md),
        encoding='utf8',
    )

    passed = sum(
        x['status'] == 'AUDIT_PASS'
        for x in summary
    )

    print(
        '[08] TOTAL',
        passed, '/', len(summary),
        'OUTPUT:', out,
        flush=True,
    )

    return 0 if passed == len(summary) else 1


if __name__ == '__main__':
    sys.exit(main())
