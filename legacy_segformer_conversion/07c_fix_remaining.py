#!/usr/bin/env python3
"""Stage 07c: parity-gated ONNX compatibility conversion.

Does not modify Stage 06 ONNX or previous TFLite artifacts.
Run in .venv-convert.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, data):
    def convert(v):
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(type(v).__name__)

    path.write_text(
        json.dumps(data, indent=2, default=convert) + "\n"
    )


def stage07():
    p = HERE / "07_convert_litert_int8.py"
    spec = importlib.util.spec_from_file_location(
        "stage07c_dep", p
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def ort_run(path, x):
    session = ort.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )
    inp = session.get_inputs()
    if len(inp) != 1:
        raise RuntimeError("Expected one ONNX input")
    return session.run(None, {inp[0].name: x})


def parity(source, candidate, xs, atol=1e-4, rtol=1e-4):
    rows = []
    for idx, x in enumerate(xs):
        aa = ort_run(source, x)
        bb = ort_run(candidate, x)

        if len(aa) != len(bb):
            raise RuntimeError("Output count changed")

        for k, (a, b) in enumerate(zip(aa, bb)):
            if a.shape != b.shape:
                raise RuntimeError("Output shape changed")
            if not (
                np.isfinite(a).all() and np.isfinite(b).all()
            ):
                raise RuntimeError("Nonfinite output")

            d = np.abs(
                a.astype(np.float64) -
                b.astype(np.float64)
            )
            limit = atol + rtol * np.abs(
                a.astype(np.float64)
            )

            row = {
                "sample": idx,
                "output": k,
                "shape": list(a.shape),
                "max_abs": float(d.max()),
                "mean_abs": float(d.mean()),
                "bad": int((d > limit).sum()),
                "total": int(d.size),
            }
            rows.append(row)
            print("[07c PARITY]", row, flush=True)

            if row["bad"]:
                raise RuntimeError(
                    "FP32 ONNX parity failed; not converting"
                )
    return rows


def calibration_inputs(root, contract, lib, gates, count=2):
    first = np.load(
        root / "05_reference_input.npy",
        allow_pickle=False,
    )
    lines = (
        root / "03_calibration_images.txt"
    ).read_text().splitlines()

    paths = [
        Path(s.strip()) for s in lines if s.strip()
    ]
    if len(paths) < count:
        raise RuntimeError("Not enough images")

    raw = lib.preprocess_unit_nhwc(
        paths[0], contract
    )
    lib.verify_stage05(
        raw, contract, root, gates
    )

    xs = [first]
    for filename in paths[1:count]:
        raw = lib.preprocess_unit_nhwc(
            filename, contract
        )
        mean = np.asarray(
            contract["mean"], np.float32
        ).reshape(1, 1, 3)
        std = np.asarray(
            contract["std"], np.float32
        ).reshape(1, 1, 3)

        x = np.ascontiguousarray(
            ((raw - mean) / std).transpose(
                2, 0, 1
            )[None]
        )
        xs.append(x)

    return xs


def get_constants(graph):
    values = {
        a.name: numpy_helper.to_array(a)
        for a in graph.initializer
    }

    for n in graph.node:
        if n.op_type != "Constant":
            continue
        if len(n.output) != 1:
            continue

        for a in n.attribute:
            if a.name == "value" and a.HasField("t"):
                values[n.output[0]] = (
                    numpy_helper.to_array(a.t)
                )
            elif a.name == "value_float":
                values[n.output[0]] = np.asarray(a.f)
            elif a.name == "value_int":
                values[n.output[0]] = np.asarray(a.i)

    return values


def scalar(name, consts):
    v = consts.get(name)
    if v is None:
        return None
    a = np.asarray(v)
    if a.size != 1:
        return None
    return float(a.reshape(-1)[0])


def near(a, b, tolerance=1e-4):
    return (
        a is not None
        and math.isfinite(a)
        and abs(a - b) < tolerance
    )


def exact_gelu_fusion(model):
    """Identify x*0.5*(1+Erf(x/sqrt(2)))."""
    g = model.graph
    nodes = list(g.node)
    consts = get_constants(g)

    produced = {
        o: n for n in nodes for o in n.output if o
    }
    users = defaultdict(list)

    for n in nodes:
        for inp in n.input:
            if inp:
                users[inp].append(n)

    graph_outputs = {o.name for o in g.output}
    erfs = [
        n for n in nodes if n.op_type == "Erf"
    ]

    if not erfs:
        raise RuntimeError("No Erf nodes found")

    removed = set()
    insert = {}
    fused = []

    for erf in erfs:
        arg = produced.get(erf.input[0])
        x = None

        if arg and arg.op_type == "Div":
            if near(
                scalar(arg.input[1], consts),
                math.sqrt(2),
            ):
                x = arg.input[0]

        elif arg and arg.op_type == "Mul":
            for j in (0, 1):
                if near(
                    scalar(arg.input[j], consts),
                    1 / math.sqrt(2),
                ):
                    x = arg.input[1 - j]
                    break

        if not x:
            raise RuntimeError(
                f"Erf is not part of standard GELU: "
                f"{erf.name}"
            )

        if len(users[erf.output[0]]) != 1:
            raise RuntimeError(
                f"Shared Erf output: {erf.name}"
            )

        add = users[erf.output[0]][0]

        if add.op_type != "Add":
            raise RuntimeError(
                f"Expected Add after Erf: {erf.name}"
            )

        other = (
            add.input[1]
            if add.input[0] == erf.output[0]
            else add.input[0]
        )

        if not near(
            scalar(other, consts), 1.0, 1e-5
        ):
            raise RuntimeError(
                f"Expected Erf + 1: {erf.name}"
            )

        add_y = add.output[0]

        def factors(name, depth=0):
            if name in (x, add_y):
                return [name], set()

            c = scalar(name, consts)
            if c is not None:
                return [c], set()

            n = produced.get(name)

            if (
                n is not None
                and n.op_type == "Mul"
                and depth < 4
            ):
                left, nl = factors(
                    n.input[0], depth + 1
                )
                right, nr = factors(
                    n.input[1], depth + 1
                )
                return (
                    left + right,
                    nl | nr | {name},
                )

            return [name], set()

        options = [
            n for n in users[add_y]
            if n.op_type == "Mul"
        ]
        options += [
            m
            for n in list(options)
            for m in users[n.output[0]]
            if m.op_type == "Mul"
        ]

        matched = None

        for root in options:
            parts, mul_outputs = factors(
                root.output[0]
            )

            valid = (
                len(parts) == 3
                and parts.count(x) == 1
                and parts.count(add_y) == 1
                and sum(
                    near(v, 0.5, 1e-5)
                    for v in parts
                    if isinstance(v, float)
                ) == 1
            )

            if valid:
                matched = root, mul_outputs
                break

        if matched is None:
            raise RuntimeError(
                f"Cannot find complete GELU chain: "
                f"{erf.name}"
            )

        root, mul_outputs = matched
        rm = {
            erf.output[0],
            add_y,
            arg.output[0],
        } | mul_outputs

        for t in rm:
            if t == root.output[0]:
                continue
            if t in graph_outputs:
                raise RuntimeError(
                    f"Shared graph output: {t}"
                )
            if any(
                u.output[0] not in rm
                for u in users[t]
            ):
                raise RuntimeError(
                    f"Shared GELU intermediate: {t}"
                )

        if removed.intersection(rm):
            raise RuntimeError(
                "Overlapping GELU patterns"
            )

        removed.update(rm)

        insert[root.output[0]] = (
            helper.make_node(
                "Gelu",
                [x],
                list(root.output),
                name=f"compat_exact_Gelu_{len(fused)}",
                approximate="none",
            )
        )

        fused.append({
            "erf": erf.name,
            "source_x": x,
            "output": root.output[0],
        })

    new_nodes = []

    for n in nodes:
        if (
            len(n.output) == 1
            and n.output[0] in removed
        ):
            if n.output[0] in insert:
                new_nodes.append(
                    insert[n.output[0]]
                )
            continue

        new_nodes.append(n)

    del g.node[:]
    g.node.extend(new_nodes)

    # Standard ONNX GELU requires opset >= 20.
    for op in model.opset_import:
        if op.domain in ("", "ai.onnx"):
            op.version = max(op.version, 20)

    if any(
        n.op_type == "Erf" for n in g.node
    ):
        raise RuntimeError(
            "Unfused Erf remains"
        )

    return {
        "transformation": "exact_GELU_fusion_opset20",
        "erf_count": len(erfs),
        "fused": fused,
        "opset": 20,
    }



def migrate_reduction_axes_opset20(model):
    """Migrate legacy reduction axes attributes to ONNX opset-20 inputs."""
    graph = model.graph

    used = {
        name
        for node in graph.node
        for name in list(node.input) + list(node.output)
        if name
    }
    used.update(x.name for x in graph.initializer)
    used.update(x.name for x in graph.input)

    converted = []

    for i, node in enumerate(graph.node):
        if node.domain not in ("", "ai.onnx"):
            continue

        attrs = [
            (j, a)
            for j, a in enumerate(node.attribute)
            if a.name == "axes"
        ]

        if not attrs:
            continue

        schema = onnx.defs.get_schema(
            node.op_type,
            max_inclusive_version=20,
            domain="",
        )

        # Only migrate operators whose new schema expects axes
        # as an input, rather than an attribute.
        has_axes_input = (
            len(schema.inputs) > 1
            and schema.inputs[1].name == "axes"
        )

        if "axes" in schema.attributes:
            continue

        if not has_axes_input:
            raise RuntimeError(
                f"Unsupported axes migration: {node.op_type}"
            )

        if len(attrs) != 1 or len(node.input) != 1:
            raise RuntimeError(
                f"Unexpected inputs/attributes: {node.name}"
            )

        position, attr = attrs[0]
        axes = np.asarray(list(attr.ints), dtype=np.int64)

        prefix = f"compat_opset20_axes_{i}"
        tensor_name = prefix
        suffix = 0

        while tensor_name in used:
            suffix += 1
            tensor_name = f"{prefix}_{suffix}"

        used.add(tensor_name)

        graph.initializer.append(
            numpy_helper.from_array(
                axes, name=tensor_name
            )
        )

        node.input.append(tensor_name)
        del node.attribute[position]

        converted.append({
            "node": node.name,
            "operator": node.op_type,
            "axes": axes.tolist(),
            "input": tensor_name,
        })

    return converted


def resize_names():
    return [
        "/model/decode_head/Resize"
        + (f"_{i}" if i else "")
        for i in range(4)
    ]


def probe_segformer(source, x, work):
    """Get actual feature shapes from ONNX Runtime."""
    m = onnx.load(str(source))
    names = resize_names()
    ns = {n.name: n for n in m.graph.node}

    if any(name not in ns for name in names):
        raise RuntimeError(
            "Cannot locate all decode-head Resizes"
        )

    outputs = [
        ns[name].output[0] for name in names
    ]

    for name in outputs:
        m.graph.output.append(
            helper.make_tensor_value_info(
                name, TensorProto.FLOAT, None
            )
        )

    tmp = work / "probe_resize_outputs.onnx"
    onnx.save(m, str(tmp))

    session = ort.InferenceSession(
        str(tmp),
        providers=["CPUExecutionProvider"],
    )

    values = session.run(
        outputs,
        {session.get_inputs()[0].name: x},
    )

    shapes = [
        list(v.shape) for v in values
    ]

    if len(set(tuple(s) for s in shapes)) != 1:
        raise RuntimeError(
            f"Resize output shapes differ: {shapes}"
        )

    if not (
        len(shapes[0]) == 4
        and shapes[0][0] == 1
        and shapes[0][1] == 256
    ):
        raise RuntimeError(
            f"Unexpected feature shapes: {shapes}"
        )

    return dict(zip(names, shapes))


def freeze_segformer_resize(model, shapes):
    """Replace dynamic size expressions with measured static sizes."""
    nodes = {
        n.name: n for n in model.graph.node
    }

    for i, (name, shape) in enumerate(
        shapes.items()
    ):
        n = nodes[name]

        if (
            n.op_type != "Resize"
            or len(n.input) != 4
        ):
            raise RuntimeError(
                f"Unexpected Resize: {name}"
            )

        size_name = (
            f"compat_segformer_resize_size_{i}"
        )

        model.graph.initializer.append(
            numpy_helper.from_array(
                np.asarray(shape, np.int64),
                name=size_name,
            )
        )

        n.input[2] = ""
        n.input[3] = size_name

    return {
        "transformation":
            "freeze_decode_head_resize_sizes",
        "frozen_resizes": shapes,
    }



def explicit_nhwc_concat(model):
    """Exact: NCHW concat -> explicit NHWC concat -> NCHW.

    This preserves the original four feature tensors and the
    original 1x1 fusion convolution.
    """
    graph = model.graph
    nodes = list(graph.node)

    name = "/model/decode_head/Concat_4"
    selected = [n for n in nodes if n.name == name]

    if len(selected) != 1:
        raise RuntimeError("Expected exactly one Concat_4")

    cat = selected[0]

    if cat.op_type != "Concat" or len(cat.input) != 4:
        raise RuntimeError("Unexpected Concat_4 structure")

    attrs = [a for a in cat.attribute if a.name == "axis"]

    if len(attrs) != 1 or attrs[0].i != 1:
        raise RuntimeError("Expected NCHW channel axis=1")

    old_inputs = list(cat.input)
    old_output = cat.output[0]

    prefix = "compat07c_explicit_layout"

    used = set()
    for node in nodes:
        used.update(x for x in node.input if x)
        used.update(x for x in node.output if x)

    used.update(i.name for i in graph.initializer)
    used.update(i.name for i in graph.input)
    used.update(i.name for i in graph.output)

    new_inputs = []
    before = []

    for i, source in enumerate(old_inputs):
        target = f"{prefix}_nhwc_{i}"

        if target in used:
            raise RuntimeError("Compatibility tensor name collision")

        new_inputs.append(target)

        before.append(
            helper.make_node(
                "Transpose",
                [source],
                [target],
                perm=[0, 2, 3, 1],
                name=f"{prefix}_to_nhwc_{i}",
            )
        )

    concat_nhwc = f"{prefix}_concat_nhwc"

    if concat_nhwc in used:
        raise RuntimeError("Compatibility concat name collision")

    # Concat the four branches along the last axis in NHWC.
    del cat.input[:]
    cat.input.extend(new_inputs)
    cat.output[0] = concat_nhwc
    attrs[0].i = 3

    after = helper.make_node(
        "Transpose",
        [concat_nhwc],
        [old_output],
        perm=[0, 3, 1, 2],
        name=f"{prefix}_back_to_nchw",
    )

    rewritten = []

    for node in nodes:
        if node is cat:
            rewritten.extend(before)
            rewritten.append(cat)
            rewritten.append(after)
        else:
            rewritten.append(node)

    del graph.node[:]
    graph.node.extend(rewritten)

    return {
        "transformation": "explicit_nhwc_concat",
        "original_concat_axis": 1,
        "intermediate_concat_axis": 3,
        "input_count": 4,
        "new_transpose_nodes": 5,
        "original_conv_preserved": True,
    }


def split_segformer_conv(model):
    """Conv(Concat(Xi),W,b) -> sum Conv(Xi,Wi,bias-once)."""
    g = model.graph
    nodes = list(g.node)
    by_name = {
        n.name: n for n in nodes
    }

    catname = "/model/decode_head/Concat_4"
    convname = (
        "/model/decode_head/linear_fuse/Conv"
    )

    if (
        catname not in by_name
        or convname not in by_name
    ):
        raise RuntimeError(
            "Cannot locate SegFormer fusion nodes"
        )

    cat = by_name[catname]
    conv = by_name[convname]

    if (
        cat.op_type != "Concat"
        or conv.op_type != "Conv"
    ):
        raise RuntimeError(
            "Unexpected operators"
        )

    if (
        len(cat.input) != 4
        or len(conv.input) not in (2, 3)
    ):
        raise RuntimeError(
            "Unexpected Conv/Concat inputs"
        )

    if conv.input[0] != cat.output[0]:
        raise RuntimeError(
            "Conv does not consume Concat_4"
        )

    axis = next(
        (
            a.i for a in cat.attribute
            if a.name == "axis"
        ),
        None,
    )

    if axis != 1:
        raise RuntimeError(
            f"Expected NCHW axis=1, got {axis}"
        )

    consumers = [
        n for n in nodes
        if cat.output[0] in n.input
    ]

    if (
        len(consumers) != 1
        or consumers[0].name != convname
    ):
        raise RuntimeError(
            "Concat has extra consumers"
        )

    attrs = {
        a.name: helper.get_attribute_value(a)
        for a in conv.attribute
    }

    if (
        int(attrs.get("group", 1)) != 1
        or list(
            attrs.get("kernel_shape", [1, 1])
        ) != [1, 1]
    ):
        raise RuntimeError(
            "Expected ordinary 1x1 Conv"
        )

    inits = {
        t.name: t for t in g.initializer
    }

    if conv.input[1] not in inits:
        raise RuntimeError(
            "Conv weights are not static"
        )

    W = numpy_helper.to_array(
        inits[conv.input[1]]
    )

    if (
        W.ndim != 4
        or W.shape[1] != 1024
        or W.shape[-2:] != (1, 1)
    ):
        raise RuntimeError(
            f"Unexpected Conv weights: {W.shape}"
        )

    per = W.shape[1] // 4
    new_nodes = []
    out_names = []

    for i, feature in enumerate(cat.input):
        weight_name = (
            f"compat_linear_fuse_weight_{i}"
        )

        g.initializer.append(
            numpy_helper.from_array(
                np.ascontiguousarray(
                    W[
                        :,
                        i*per:(i+1)*per,
                        :,
                        :,
                    ]
                ),
                name=weight_name,
            )
        )

        inputs = [feature, weight_name]

        if i == 0 and len(conv.input) == 3:
            inputs.append(conv.input[2])

        out = (
            f"compat_linear_fuse_conv_out_{i}"
        )

        new_nodes.append(
            helper.make_node(
                "Conv",
                inputs,
                [out],
                name=f"compat_linear_fuse_conv_{i}",
                **attrs,
            )
        )
        out_names.append(out)

    prev = out_names[0]

    for i, name in enumerate(
        out_names[1:], 1
    ):
        out = (
            conv.output[0]
            if i == 3
            else f"compat_linear_fuse_add_{i}"
        )

        new_nodes.append(
            helper.make_node(
                "Add",
                [prev, name],
                [out],
                name=(
                    f"compat_linear_fuse_add_node_{i}"
                ),
            )
        )
        prev = out

    result = []

    for node in nodes:
        if node.name == catname:
            continue
        if node.name == convname:
            result.extend(new_nodes)
        else:
            result.append(node)

    del g.node[:]
    g.node.extend(result)

    return {
        "transformation": "split_1x1_fusion_conv",
        "original_weight_shape": list(W.shape),
        "parts": 4,
        "per_branch_channels": per,
    }


def convert_one(
    root, arch, variant, candidate,
    lib, contract, gates,
    count, first_raw, note,
):
    output = root / f"07c_{variant}_n{count}"
    report_path = (
        root / f"07c_summary_{variant}_n{count}.json"
    )

    report = {
        "stage": "07c",
        "status": "FAIL",
        "arch": arch,
        "variant": variant,
        "source_onnx": str(
            root / "06_model.onnx"
        ),
        "candidate_onnx": str(candidate),
        "candidate_sha256": sha(candidate),
        "calib_samples": count,
        "rewrite": note,
        "input_contract_sha256":
            gates["04"]["contract_sha256"],
        "calibration_manifest_sha256":
            gates["03"]["manifest_sha256"],
    }

    try:
        if output.exists():
            raise RuntimeError(
                f"Attempt already exists: {output}. "
                "Use a new --tag"
            )

        output.mkdir(parents=True)

        private = output / "converter_input.onnx"
        shutil.copy2(candidate, private)

        data_file = (
            root /
            f"07_calibration_n{count}_nhwc_float32.npy"
        )

        if not data_file.is_file():
            raise FileNotFoundError(data_file)

        data = np.load(
            data_file,
            mmap_mode="r",
            allow_pickle=False,
        )

        h, w = contract["input_shape"][2:]

        if tuple(data.shape) != (
            count, h, w, 3
        ):
            raise RuntimeError(
                "Calibration NPY shape mismatch"
            )

        if not np.array_equal(
            data[0], first_raw
        ):
            raise RuntimeError(
                "Calibration image 0 changed"
            )

        del data

        mean = json.dumps(
            [[[[float(v) for v in contract["mean"]]]]],
            separators=(",", ":"),
        )
        std = json.dumps(
            [[[[float(v) for v in contract["std"]]]]],
            separators=(",", ":"),
        )

        cmd = [
            "onnx2tf",
            "-i", str(private),
            "-o", str(output / "tflite"),
            "-tb", "tf_converter",
            "-oiqt",
            "-iqd", "int8",
            "-oqd", "int8",
            "-cind",
            gates["06"]["input_name"],
            str(data_file),
            mean,
            std,
        ]

        # Keep explicit Transpose nodes during ONNX preprocessing.
        if variant.startswith("layout_explicit_"):
            cmd.append("-nuo")

        report["command"] = cmd
        log_path = output / "onnx2tf.log"
        report["log"] = str(log_path)

        print(
            f"[07c] Converting {arch}/{variant} ...",
            flush=True,
        )

        with log_path.open(
            "w", encoding="utf-8"
        ) as log:
            proc = subprocess.run(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                text=True,
            )

        report["converter_exit_code"] = (
            proc.returncode
        )

        if sha(
            root / "06_model.onnx"
        ) != gates["06"]["onnx_sha256"]:
            raise RuntimeError(
                "Original Stage 06 ONNX modified!"
            )

        if proc.returncode:
            tail = log_path.read_text(
                errors="replace"
            ).splitlines()[-35:]

            raise RuntimeError(
                "onnx2tf failed:\n" +
                "\n".join(tail)
            )

        files = list(
            (output / "tflite").rglob(
                "*full_integer_quant.tflite"
            )
        )

        if len(files) != 1:
            raise RuntimeError(
                f"Expected one INT8 TFLite, found {len(files)}"
            )

        model_file = files[0].resolve()

        io = lib.check_tflite_io(
            model_file,
            first_raw,
            contract,
        )

        report.update({
            "status": "CONVERSION_PASS",
            "tflite_path": str(model_file),
            "tflite_bytes":
                model_file.stat().st_size,
            "tflite_sha256": sha(model_file),
            "tflite_io": io,
        })

        print(
            f"[07c PASS] {arch}/{variant}: "
            f"{model_file.stat().st_size / 2**20:.2f} MiB",
            flush=True,
        )

    except Exception as exc:
        report["error"] = (
            f"{type(exc).__name__}: {exc}"
        )
        report["traceback"] = traceback.format_exc()

        print(
            f"[07c FAIL] {arch}/{variant}: "
            f"{report['error'][-1300:]}",
            file=sys.stderr,
            flush=True,
        )

    finally:
        save(report_path, report)
        print("Report:", report_path)

    return report["status"] == "CONVERSION_PASS"


def main():
    p = argparse.ArgumentParser(
        description=__doc__
    )

    p.add_argument(
        "--arch",
        required=True,
        choices=[
            "crossvit_tiny",
            "segformer_b0",
        ],
    )
    p.add_argument("--output", required=True)
    p.add_argument(
        "--calib-samples",
        type=int,
        default=64,
    )
    p.add_argument(
        "--tag",
        default="v1",
    )
    p.add_argument(
        "--parity-samples",
        type=int,
        default=2,
    )

    args = p.parse_args()

    if (
        args.calib_samples < 1
        or args.parity_samples < 1
    ):
        p.error("Invalid sample count")

    if not (
        args.tag.replace(
            "_", ""
        ).replace(
            "-", ""
        ).isalnum()
    ):
        p.error("Invalid --tag")

    root = Path(args.output).resolve()
    source = root / "06_model.onnx"

    lib = stage07()

    contract, gates = lib.validate_upstream(
        root,
        args.arch,
        source,
        root / "03_calibration_images.txt",
        root / "04_input_contract.json",
    )

    xs = calibration_inputs(
        root,
        contract,
        lib,
        gates,
        args.parity_samples,
    )

    first_path = next(
        Path(s.strip())
        for s in (
            root / "03_calibration_images.txt"
        ).read_text().splitlines()
        if s.strip()
    )

    first_raw = lib.preprocess_unit_nhwc(
        first_path,
        contract,
    )

    if sha(source) != gates["06"]["onnx_sha256"]:
        raise RuntimeError(
            "Stage 06 source hash mismatch"
        )

    n = args.calib_samples
    work = (
        root /
        f"07c_work_n{n}_{args.tag}"
    )
    work.mkdir(
        parents=True,
        exist_ok=True,
    )

    success = False

    if args.arch == "crossvit_tiny":
        candidate = (
            work / "crossvit_exact_gelu.onnx"
        )
        model = onnx.load(str(source))

        note = exact_gelu_fusion(model)
        note["opset20_axes_migration"] = (
            migrate_reduction_axes_opset20(model)
        )
        onnx.checker.check_model(model)
        onnx.save(model, str(candidate))

        note["parity"] = parity(
            source,
            candidate,
            xs,
            atol=1e-4,
            rtol=1e-4,
        )
        note["candidate_operators"] = dict(
            Counter(
                nd.op_type
                for nd in model.graph.node
            )
        )

        success = convert_one(
            root,
            args.arch,
            f"exact_gelu_{args.tag}",
            candidate,
            lib,
            contract,
            gates,
            n,
            first_raw,
            note,
        )

    else:
        shapes = probe_segformer(
            source,
            xs[0],
            work,
        )

        print(
            "[07c] Verified SegFormer shapes:",
            shapes,
            flush=True,
        )

        for mode in (
            "layout_explicit",
            "split_fusion_conv",
        ):
            model = onnx.load(str(source))

            note = freeze_segformer_resize(
                model, shapes
            )

            if mode == "layout_explicit":
                note["layout_rewrite"] = (
                    explicit_nhwc_concat(model)
                )
            elif mode == "split_fusion_conv":
                note["conv_rewrite"] = (
                    split_segformer_conv(model)
                )

            onnx.checker.check_model(model)

            candidate = (
                work /
                f"segformer_{mode}.onnx"
            )
            onnx.save(
                model,
                str(candidate),
            )

            note["parity"] = parity(
                source,
                candidate,
                xs,
                atol=1e-4,
                rtol=1e-4,
            )
            note["candidate_operators"] = dict(
                Counter(
                    nd.op_type
                    for nd in model.graph.node
                )
            )

            success = convert_one(
                root,
                args.arch,
                f"{mode}_{args.tag}",
                candidate,
                lib,
                contract,
                gates,
                n,
                first_raw,
                note,
            )

            if success:
                break

    print(
        f"[07c] {args.arch}: "
        + (
            "CONVERSION_PASS"
            if success else "FAIL"
        )
    )

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
