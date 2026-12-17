#!/usr/bin/env python3
"""SegFormer-B0: remove verified identity Resize before Full INT8 PTQ."""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

HERE = Path(__file__).resolve().parent


def load(name, filename):
    spec = importlib.util.spec_from_file_location(
        name, HERE / filename
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {filename}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, data):
    def fallback(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(type(obj).__name__)

    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(data, indent=2, default=fallback) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def verify_identity_resize(source, samples, folder):
    net = onnx.load(str(source))

    matches = [
        n for n in net.graph.node
        if n.name == "/model/decode_head/Resize"
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one decode-head Resize, found {len(matches)}"
        )

    node = matches[0]

    if node.op_type != "Resize":
        raise RuntimeError("Unexpected operator")

    before = node.input[0]
    after = node.output[0]

    if after in {o.name for o in net.graph.output}:
        raise RuntimeError("Resize output is a graph output")

    for name in (before, after):
        net.graph.output.append(
            helper.make_tensor_value_info(
                name, TensorProto.FLOAT, None
            )
        )

    probe = folder / "identity_resize_probe.onnx"
    onnx.save(net, str(probe))

    session = ort.InferenceSession(
        str(probe),
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name
    errors = []

    for i, x in enumerate(samples):
        a, b = session.run(
            [before, after], {input_name: x}
        )

        expected = (1, 256, 128, 128)

        if a.shape != expected or b.shape != expected:
            raise RuntimeError(
                f"Non-identity shapes: {a.shape} -> {b.shape}"
            )

        error = float(
            np.max(
                np.abs(
                    a.astype(np.float64)
                    - b.astype(np.float64)
                )
            )
        )

        if not np.allclose(
            a, b, atol=1e-6, rtol=1e-6
        ):
            raise RuntimeError(
                f"Resize is not identity: sample={i}, "
                f"max_abs={error}"
            )

        errors.append(error)

    print(
        "[07e] Identity Resize verified:",
        errors, flush=True,
    )

    return before, after, errors


def remove_identity_resize(net, before, after):
    matches = [
        n for n in net.graph.node
        if n.name == "/model/decode_head/Resize"
    ]

    if len(matches) != 1:
        raise RuntimeError("Resize node missing")

    node = matches[0]

    if node.input[0] != before or node.output[0] != after:
        raise RuntimeError("Resize graph unexpectedly changed")

    rewired = 0

    for other in net.graph.node:
        if other is node:
            continue

        for i, name in enumerate(other.input):
            if name == after:
                other.input[i] = before
                rewired += 1

    if rewired == 0:
        raise RuntimeError("Resize has no consumers")

    net.graph.node.remove(node)

    return rewired


def run_converter(cmd, log_path, timeout_sec):
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        try:
            return proc.wait(timeout=timeout_sec)

        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)

            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()

            raise TimeoutError(
                f"Converter exceeded {timeout_sec}s limit"
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument(
        "--output", default="runs/segformer_b0"
    )
    p.add_argument("--tag", default="identity_v1")
    p.add_argument("--calib-samples", type=int, default=64)
    p.add_argument("--parity-samples", type=int, default=2)
    p.add_argument("--timeout-sec", type=int, default=480)
    p.add_argument(
        "--mode",
        choices=["both", "original", "split"],
        default="both",
    )
    p.add_argument("--min-cosine", type=float, default=0.8)
    p.add_argument(
        "--min-pixel-agreement",
        type=float, default=0.5,
    )

    args = p.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        p.error("Invalid --tag")

    if (
        args.calib_samples < 1
        or not 1 <= args.parity_samples <= args.calib_samples
        or args.timeout_sec < 30
    ):
        p.error("Invalid samples or timeout")

    lib = load(
        "segformer07e_lib",
        "07_convert_litert_int8.py",
    )
    fix = load(
        "segformer07e_fix",
        "07c_fix_remaining.py",
    )
    fast = load(
        "segformer07e_fast",
        "07d_segformer_fast.py",
    )

    root = Path(args.output).resolve()
    source = root / "06_model.onnx"
    manifest = root / "03_calibration_images.txt"

    contract, gates = lib.validate_upstream(
        root,
        "segformer_b0",
        source,
        manifest,
        root / "04_input_contract.json",
    )

    expected_hash = gates["06"]["onnx_sha256"]

    if sha(source) != expected_hash:
        raise RuntimeError("Stage 06 ONNX SHA256 mismatch")

    paths = [
        Path(line.strip())
        for line in manifest.read_text().splitlines()
        if line.strip()
    ]

    if (
        len(paths) != gates["03"]["calibration_count"]
        or len(paths) < args.calib_samples
    ):
        raise RuntimeError("Calibration count mismatch")

    xs = fix.calibration_inputs(
        root, contract, lib, gates,
        args.parity_samples,
    )

    group = root / (
        f"07e_{args.tag}_n{args.calib_samples}"
    )

    if group.exists():
        raise RuntimeError(
            f"Output exists: {group}. Use another --tag."
        )

    group.mkdir(parents=True)

    report = {
        "stage": "07e",
        "status": "FAIL",
        "arch": "segformer_b0",
        "source_onnx_sha256": expected_hash,
        "mode": args.mode,
        "calib_samples": args.calib_samples,
        "variants": [],
    }

    try:
        before, after, errors = verify_identity_resize(
            source, xs, group
        )

        report["identity_resize"] = {
            "input": before,
            "output": after,
            "max_abs_per_sample": errors,
        }

        shapes = fix.probe_segformer(
            source, xs[0], group
        )

        calibration, first = fast.calibration_file(
            root, lib, contract, paths,
            args.calib_samples,
        )

        lib.verify_stage05(
            first, contract, root, gates
        )

        if args.mode == "both":
            variants = [
                "original_concat",
                "split_conv",
            ]
        elif args.mode == "original":
            variants = ["original_concat"]
        else:
            variants = ["split_conv"]

        for variant in variants:
            sub = group / variant
            sub.mkdir()

            entry = {
                "variant": variant,
                "status": "FAIL",
            }
            report["variants"].append(entry)

            try:
                model = onnx.load(str(source))

                fix.freeze_segformer_resize(
                    model, shapes
                )

                rewired = remove_identity_resize(
                    model, before, after
                )

                if variant == "split_conv":
                    entry["conv_rewrite"] = (
                        fix.split_segformer_conv(model)
                    )

                # Fuse standard Erf-based GELU exactly.
                # No Tanh approximation, no changes to pretrained weights.
                before_erf = sum(
                    n.op_type == "Erf"
                    for n in model.graph.node
                )

                if before_erf < 1:
                    raise RuntimeError(
                        "Expected Erf-based GELU in SegFormer"
                    )

                gelu_rewrite = fix.exact_gelu_fusion(model)

                migrations = (
                    fix.migrate_reduction_axes_opset20(model)
                )

                after_erf = sum(
                    n.op_type == "Erf"
                    for n in model.graph.node
                )
                after_gelu = sum(
                    n.op_type == "Gelu"
                    for n in model.graph.node
                )

                if after_erf != 0 or after_gelu != before_erf:
                    raise RuntimeError(
                        "Incomplete exact GELU fusion"
                    )

                entry["gelu_rewrite"] = gelu_rewrite
                entry["opset20_migrations"] = migrations
                entry["gelu_count"] = after_gelu

                print(
                    f"[07e] Exact GELU fusion: "
                    f"{before_erf} Erf -> {after_gelu} Gelu; "
                    f"migrated={len(migrations)}",
                    flush=True,
                )

                onnx.checker.check_model(model)

                candidate = sub / "candidate.onnx"
                onnx.save(model, str(candidate))

                entry.update({
                    "bypassed_resize_consumers": rewired,
                    "candidate_onnx": str(candidate),
                    "candidate_sha256": sha(candidate),
                })

                entry["fp32_parity"] = fix.parity(
                    source,
                    candidate,
                    xs,
                    atol=1e-4,
                    rtol=1e-4,
                )

                private = sub / "converter_input.onnx"
                shutil.copy2(candidate, private)

                mean = json.dumps(
                    [[[[float(v) for v in contract["mean"]]]]],
                    separators=(",", ":"),
                )
                std = json.dumps(
                    [[[[float(v) for v in contract["std"]]]]],
                    separators=(",", ":"),
                )

                command = [
                    "onnx2tf",
                    "-i", str(private),
                    "-o", str(sub / "converted"),
                    "-tb", "tf_converter",
                    "-dsm",
                    "-oiqt",
                    "-iqd", "int8",
                    "-oqd", "int8",
                    "-cind",
                    gates["06"]["input_name"],
                    str(calibration),
                    mean,
                    std,
                ]

                entry["converter_command"] = command

                log_path = sub / "onnx2tf.log"

                print(
                    f"[07e] Converting {variant} ...",
                    flush=True,
                )

                rc = run_converter(
                    command, log_path,
                    args.timeout_sec,
                )

                entry["converter_exit_code"] = rc

                if sha(source) != expected_hash:
                    raise RuntimeError(
                        "Original ONNX was modified"
                    )

                if rc != 0:
                    tail = log_path.read_text(
                        errors="replace"
                    ).splitlines()[-18:]

                    raise RuntimeError(
                        "onnx2tf failed:\n"
                        + "\n".join(tail)
                    )

                matches = list(
                    (sub / "converted").rglob(
                        "*full_integer_quant.tflite"
                    )
                )

                if len(matches) != 1:
                    raise RuntimeError(
                        f"Expected one INT8 TFLite, "
                        f"found {len(matches)}"
                    )

                tflite = matches[0].resolve()

                entry["tflite_path"] = str(tflite)
                entry["tflite_sha256"] = sha(tflite)

                entry["tflite_io"] = lib.check_tflite_io(
                    tflite, first, contract
                )

                checks = fast.verify_tflite(
                    tflite, source, xs
                )

                entry["numerical_smoke"] = checks

                acceptable = all(
                    np.isfinite(row["cosine"])
                    and row["cosine"] >= args.min_cosine
                    and row["top1_pixel_agreement"]
                        >= args.min_pixel_agreement
                    for row in checks
                )

                entry["status"] = (
                    "CONVERSION_PASS"
                    if acceptable
                    else "SUSPECT_NUMERICS"
                )

                print(
                    f'[07e] {variant}: {entry["status"]}',
                    flush=True,
                )

                if acceptable:
                    report.update({
                        "status": "CONVERSION_PASS",
                        "chosen_variant": variant,
                        "tflite_path": str(tflite),
                        "tflite_sha256": sha(tflite),
                    })
                    break

            except Exception as exc:
                entry["error"] = (
                    f"{type(exc).__name__}: {exc}"
                )
                entry["traceback"] = traceback.format_exc()

                print(
                    f"[07e] {variant} FAIL: "
                    f"{str(exc)[-1200:]}",
                    flush=True,
                )

            finally:
                dump(sub / "summary.json", entry)
                dump(group / "summary.json", report)

        print(
            f'[07e] Final status: {report["status"]}',
            flush=True,
        )

    except Exception as exc:
        report["error"] = (
            f"{type(exc).__name__}: {exc}"
        )
        report["traceback"] = traceback.format_exc()

        print(
            f"[07e] Setup FAIL: {exc}",
            file=sys.stderr,
        )

    finally:
        if sha(source) != expected_hash:
            report["status"] = "FAIL"
            report["integrity_error"] = (
                "Original ONNX hash changed"
            )

        dump(group / "summary.json", report)

        print(
            "[07e] Summary:",
            group / "summary.json",
        )

    return (
        0
        if report["status"] == "CONVERSION_PASS"
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
