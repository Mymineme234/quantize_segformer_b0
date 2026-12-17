#!/usr/bin/env python3
"""Bounded SegFormer-B0 Full INT8 conversion with numerical verification."""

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
import time
import traceback
from pathlib import Path

import numpy as np
import onnx

HERE = Path(__file__).resolve().parent


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {file}")

    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    def conv(v):
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(type(v).__name__)

    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            obj, indent=2,
            ensure_ascii=False,
            default=conv,
        ) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def calibration_file(root, lib, contract, paths, count):
    path = root / f"07_calibration_n{count}_nhwc_float32.npy"
    h, w = contract["input_shape"][2:]

    first = lib.preprocess_unit_nhwc(paths[0], contract)

    if path.is_file():
        arr = np.load(
            path, mmap_mode="r", allow_pickle=False
        )

        valid = (
            arr.shape == (count, h, w, 3)
            and arr.dtype == np.float32
            and np.array_equal(arr[0], first)
        )

        del arr

        if not valid:
            raise RuntimeError("Existing calibration NPY mismatch")

        return path, first

    required = count * h * w * 3 * 4

    if shutil.disk_usage(root).free < required + 1024 ** 3:
        raise RuntimeError("Insufficient calibration disk space")

    building = root / f"07_calibration_n{count}_07d_building.npy"

    if building.exists():
        raise RuntimeError(f"Unfinished file exists: {building}")

    try:
        arr = np.lib.format.open_memmap(
            building,
            mode="w+",
            dtype=np.float32,
            shape=(count, h, w, 3),
        )

        for i, image in enumerate(paths[:count]):
            arr[i] = (
                first if i == 0
                else lib.preprocess_unit_nhwc(image, contract)
            )

            if (i + 1) % 250 == 0 or i + 1 == count:
                print(
                    f"[07d] Calibration {i + 1}/{count}",
                    flush=True,
                )

        arr.flush()
        del arr
        building.replace(path)

    finally:
        if building.exists():
            building.unlink()

    return path, first


def limited_convert(command, log_path, timeout_sec):
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        start = time.monotonic()
        last_printed = 0

        try:
            while proc.poll() is None:
                elapsed = int(time.monotonic() - start)

                if elapsed >= timeout_sec:
                    os.killpg(proc.pid, signal.SIGTERM)

                    try:
                        proc.wait(timeout=7)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()

                    raise TimeoutError(
                        f"Converter exceeded timeout={timeout_sec}s"
                    )

                if elapsed >= last_printed + 20:
                    last_printed = elapsed
                    print(
                        f"[07d] Converter active: {elapsed}s "
                        f"| log={log_path}",
                        flush=True,
                    )

                time.sleep(2)

        except BaseException:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
            raise

        return proc.returncode


def make_interpreter(path):
    from ai_edge_litert.interpreter import Interpreter

    try:
        from ai_edge_litert.interpreter import OpResolverType

        return Interpreter(
            model_path=str(path),
            num_threads=1,
            experimental_op_resolver_type=(
                OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
            ),
        )

    except (ImportError, AttributeError, TypeError):
        return Interpreter(
            model_path=str(path),
            num_threads=1,
        )


def verify_tflite(tflite, source, xs):
    import onnxruntime as ort

    itp = make_interpreter(tflite)
    itp.allocate_tensors()

    inputs = itp.get_input_details()
    outputs = itp.get_output_details()

    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError("Expected one TFLite input/output")

    inp, out = inputs[0], outputs[0]

    if inp["dtype"] != np.int8 or out["dtype"] != np.int8:
        raise RuntimeError("TFLite I/O is not Full INT8")

    si, zi = inp["quantization"]
    so, zo = out["quantization"]

    if si <= 0 or so <= 0:
        raise RuntimeError("Invalid INT8 quantization parameters")

    session = ort.InferenceSession(
        str(source),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name

    checks = []

    for i, x in enumerate(xs):
        nhwc = np.ascontiguousarray(
            x.transpose(0, 2, 3, 1)
        )

        if tuple(inp["shape"]) == tuple(nhwc.shape):
            actual_input = nhwc
        elif tuple(inp["shape"]) == tuple(x.shape):
            actual_input = x
        else:
            raise RuntimeError(
                f"Unexpected TFLite input shape: {inp['shape']}"
            )

        quantized = np.clip(
            np.rint(actual_input / si + zi),
            -128, 127,
        ).astype(np.int8)

        itp.set_tensor(int(inp["index"]), quantized)
        itp.invoke()

        result_int8 = itp.get_tensor(int(out["index"]))

        result = (
            result_int8.astype(np.float32) - zo
        ) * so

        reference = session.run(
            None, {input_name: x}
        )[0]

        if result.shape != reference.shape:
            nhwc_shape = (
                reference.shape[0],
                reference.shape[2],
                reference.shape[3],
                reference.shape[1],
            )

            if tuple(result.shape) == nhwc_shape:
                result = result.transpose(0, 3, 1, 2)
            else:
                raise RuntimeError(
                    f"Output shape mismatch: "
                    f"TFLite={result.shape}, "
                    f"ONNX={reference.shape}"
                )

        if not np.isfinite(result).all():
            raise RuntimeError("Non-finite TFLite outputs")

        a = reference.astype(np.float64).reshape(-1)
        b = result.astype(np.float64).reshape(-1)

        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)

        cosine = (
            float(a.dot(b) / (na * nb))
            if na > 0 and nb > 0
            else float("nan")
        )

        mae = float(np.mean(np.abs(reference - result)))
        rel_mae = mae / max(
            float(np.mean(np.abs(reference))),
            1e-6,
        )

        agreement = float(
            np.mean(
                np.argmax(reference, axis=1)
                == np.argmax(result, axis=1)
            )
        )

        row = {
            "sample": i,
            "cosine": cosine,
            "relative_mae": rel_mae,
            "top1_pixel_agreement": agreement,
            "onnx_output_shape": list(reference.shape),
            "tflite_output_shape": list(result_int8.shape),
        }

        checks.append(row)
        print("[07d NUMERICAL]", row, flush=True)

    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument("--output", default="runs/segformer_b0")
    p.add_argument("--tag", default="fast_v1")
    p.add_argument("--calib-samples", type=int, default=64)
    p.add_argument("--parity-samples", type=int, default=2)
    p.add_argument("--timeout-sec", type=int, default=420)
    p.add_argument("--min-cosine", type=float, default=0.8)
    p.add_argument(
        "--min-pixel-agreement",
        type=float,
        default=0.5,
    )

    args = p.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        p.error("Invalid --tag")

    if (
        args.parity_samples < 2
        or args.calib_samples < args.parity_samples
        or args.timeout_sec < 30
    ):
        p.error("Invalid sample counts or timeout")

    root = Path(args.output).resolve()

    run = root / (
        f"07d_{args.tag}_n{args.calib_samples}"
    )

    if run.exists():
        p.error(
            f"Output directory already exists: {run}. "
            "Use a different --tag."
        )

    run.mkdir(parents=True)
    report_file = run / "summary.json"

    report = {
        "stage": "07d",
        "status": "FAIL",
        "arch": "segformer_b0",
        "variant": "static_resize_split_fusion_conv_dsm",
        "calib_samples": args.calib_samples,
        "timeout_sec": args.timeout_sec,
    }

    try:
        lib = load_module(
            "segformer_stage07",
            HERE / "07_convert_litert_int8.py",
        )

        fix = load_module(
            "segformer_stage07c",
            HERE / "07c_fix_remaining.py",
        )

        source = root / "06_model.onnx"
        manifest = root / "03_calibration_images.txt"

        contract, gates = lib.validate_upstream(
            root,
            "segformer_b0",
            source,
            manifest,
            root / "04_input_contract.json",
        )

        report["source_onnx_sha256"] = (
            gates["06"]["onnx_sha256"]
        )

        paths = [
            Path(line.strip())
            for line in manifest.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        if (
            len(paths) != gates["03"]["calibration_count"]
            or args.calib_samples > len(paths)
        ):
            raise RuntimeError("Calibration manifest mismatch")

        xs = fix.calibration_inputs(
            root, contract, lib, gates,
            args.parity_samples,
        )

        # Rebuild the successful FP32 rewrite from Stage 07c.
        shapes = fix.probe_segformer(
            source, xs[0], run
        )

        model = onnx.load(str(source))

        resize_change = fix.freeze_segformer_resize(
            model, shapes
        )

        conv_change = fix.split_segformer_conv(
            model
        )

        onnx.checker.check_model(model)

        candidate = run / "candidate.onnx"
        onnx.save(model, str(candidate))

        report["rewrite"] = [
            resize_change,
            conv_change,
        ]

        report["candidate_onnx"] = str(candidate)
        report["candidate_sha256"] = digest(candidate)

        report["float_parity"] = fix.parity(
            source,
            candidate,
            xs,
            atol=1e-4,
            rtol=1e-4,
        )

        calibration, first = calibration_file(
            root,
            lib,
            contract,
            paths,
            args.calib_samples,
        )

        lib.verify_stage05(
            first, contract, root, gates
        )

        private = run / "converter_input.onnx"
        shutil.copy2(candidate, private)

        if digest(private) != digest(candidate):
            raise RuntimeError("Private ONNX copy mismatch")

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
            "-o", str(run / "converted"),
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

        log_path = run / "onnx2tf.log"

        report["command"] = command
        report["converter_log"] = str(log_path)
        report["calibration_npy"] = str(calibration)
        report["input_contract_sha256"] = (
            gates["04"]["contract_sha256"]
        )
        report["calibration_manifest_sha256"] = (
            gates["03"]["manifest_sha256"]
        )

        print(
            "[07d] Starting fast onnx2tf conversion "
            "with -dsm",
            flush=True,
        )

        return_code = limited_convert(
            command,
            log_path,
            args.timeout_sec,
        )

        report["converter_exit_code"] = return_code

        if digest(source) != gates["06"]["onnx_sha256"]:
            raise RuntimeError("Original Stage 06 ONNX modified")

        if return_code != 0:
            tail = log_path.read_text(
                errors="replace"
            ).splitlines()[-35:]

            raise RuntimeError(
                "onnx2tf conversion failed:\n"
                + "\n".join(tail)
            )

        files = list(
            (run / "converted").rglob(
                "*full_integer_quant.tflite"
            )
        )

        if len(files) != 1:
            raise RuntimeError(
                f"Expected one TFLite INT8 file, "
                f"found {len(files)}"
            )

        tflite = files[0].resolve()

        report.update({
            "tflite_path": str(tflite),
            "tflite_sha256": digest(tflite),
            "tflite_bytes": tflite.stat().st_size,
        })

        # Check INT8 I/O and one executable inference.
        report["tflite_io"] = lib.check_tflite_io(
            tflite, first, contract
        )

        # Additional numerical check against ORIGINAL ONNX.
        measurements = verify_tflite(
            tflite, source, xs
        )

        report["numeric_smoke"] = measurements

        suspect = [
            row for row in measurements
            if (
                not np.isfinite(row["cosine"])
                or row["cosine"] < args.min_cosine
                or (
                    row["top1_pixel_agreement"]
                    < args.min_pixel_agreement
                )
            )
        ]

        if suspect:
            report["status"] = "SUSPECT_NUMERICS"
            print(
                "[07d] TFLite runs but numerical output "
                "differs significantly from ONNX.",
                flush=True,
            )
        else:
            report["status"] = "CONVERSION_PASS"

            print(
                f"[07d CONVERSION_PASS] "
                f"{tflite.stat().st_size / 2**20:.2f} MiB",
                flush=True,
            )

        print(
            "[07d] Full INT8 structural audit "
            "still belongs to Stage 08.",
            flush=True,
        )

    except Exception as exc:
        report["error"] = (
            f"{type(exc).__name__}: {exc}"
        )
        report["traceback"] = traceback.format_exc()

        print(
            "[07d FAIL]", report["error"],
            file=sys.stderr,
            flush=True,
        )

    finally:
        write_json(report_file, report)
        print("[07d] Report:", report_file)

    return 0 if report["status"] == "CONVERSION_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
