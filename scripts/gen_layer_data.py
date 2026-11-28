#!/usr/bin/env python3
"""V2-T04-B host data generator.

Verifies the V2-T03 export package, binds its eight payloads to the accepted
v2-t03-payload-baseline/1 hashes, runs the accepted C++ WorkloadSpec
validator, and only then writes deterministic read-only firmware data.

SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

THIRD_PARTY_IMPORTS = frozenset(
    {"numpy", "tflite", "flatbuffers", "ai_edge_litert"})
DEPENDENCY_ERROR = None

try:
    import numpy as np
    import check_export as ce
except ModuleNotFoundError as exc:
    top_level = (exc.name or "").split(".", 1)[0]
    if top_level not in THIRD_PARTY_IMPORTS:
        raise
    DEPENDENCY_ERROR = exc
    np = None
    ce = None

BASELINE_ID = "v2-t03-payload-baseline/1"
BASELINE_PAYLOADS: dict[str, tuple[int, str]] = {
    "LICENSE.tflite-micro": (
        11358,
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    ),
    "SOURCE.tflite-micro": (
        718,
        "50b2515c124aa0620a8bcd557018549418e7b3c55c9586840bfce91fe2cf9a2d",
    ),
    "dense_1_bias.bin": (
        64,
        "0ed31b751c65b6a5a8cf1b44d20a6f6017d156d9a06dd20f65d57e95fd138a02",
    ),
    "dense_1_input_p16.bin": (
        256,
        "450bb4ea94155970a3eba246d6b790d7b9386efeeddfc2fdae17ba43b3e5dee0",
    ),
    "dense_1_output_p16.bin": (
        256,
        "9901b3aaef4b4ce1d216e349428f330aa7fbf266bd529415aa9d5cc96aa2421f",
    ),
    "dense_1_reference.json": (
        11229,
        "f8437b2a42fd11b0a403e0f9cfc1513737f9224b3775a4f2c33fd5eaddcc6027",
    ),
    "dense_1_weight_transposed.bin": (
        256,
        "faa14f67242d323ae6c78c2a638a980fc8fff8bc4a966bd8295353b9f6b00a40",
    ),
    "dense_1_weights.bin": (
        256,
        "1b644026aa3934dd9e0787095dab1cebebb49212ddb0319e7c1d7c019fa0b519",
    ),
}
DATA_HEADER = "layer_data.h"
PROVENANCE_JSON = "layer_data.json"
EXPECTED_MULTIPLIER = 1561796795
EXPECTED_SHIFT = -6


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fail(reason: str, code: int = 1) -> int:
    print(f"gen_layer_data: error exit={code} reason={reason}", file=sys.stderr)
    return code


def _parse_bits(text: str) -> int:
    if not re.fullmatch(r"[0-9a-f]{8}", text):
        raise ValueError(f"bad scale bits: {text!r}")
    return int(text, 16)


def _hex_bytes(text: str) -> bytes:
    if not re.fullmatch(r"[0-9a-f]{64}", text):
        raise ValueError(f"bad SHA-256: {text!r}")
    return bytes.fromhex(text)


def _verify_baseline(package_dir: Path) -> str | None:
    for name, (size, sha) in BASELINE_PAYLOADS.items():
        path = package_dir / name
        try:
            data = path.read_bytes()
        except OSError as exc:
            return f"baseline payload unreadable: {name}: {exc}"
        if len(data) != size:
            return f"baseline size mismatch: {name}: {len(data)} != {size}"
        actual = _sha256(data)
        if actual != sha:
            return f"baseline sha256 mismatch: {name}: {actual} != {sha}"
    return None


def _format_array(name: str, ctype: str, values: list[int],
                  per_line: int = 16) -> str:
    lines = [f"static const {ctype} {name}[{len(values)}] = {{"]
    for i in range(0, len(values), per_line):
        chunk = ", ".join(str(int(v)) for v in values[i:i + per_line])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def _format_hash(name: str, values: bytes) -> str:
    chunk = ", ".join(str(v) for v in values)
    return f"static const uint8_t {name}[32] = {{ {chunk} }};"


def _write_host_spec(path: Path, weights_w: np.ndarray, bias: np.ndarray,
                     input_values: np.ndarray, manifest: dict[str, Any],
                     source_model_sha: bytes, license_sha: bytes,
                     weight_sha: bytes, bias_sha: bytes) -> None:
    quant = manifest["quant"]
    bits = {
        "kSpecInputScaleBits": _parse_bits(quant["input"]["scale_bits"]),
        "kSpecWeightScaleBits": _parse_bits(quant["weight"]["scale_bits"]),
        "kSpecOutputScaleBits": _parse_bits(quant["output"]["scale_bits"]),
        "kSpecBiasScaleBits": _parse_bits(quant["bias"]["scale_bits"]),
    }
    lines = [
        "#ifndef LAYER_HOST_SPEC_H",
        "#define LAYER_HOST_SPEC_H",
        "#include <stdint.h>",
        "",
        _format_array("kSpecWeights", "int8_t",
                      [int(v) for v in weights_w.reshape(-1)]),
        _format_array("kSpecBias", "int32_t", [int(v) for v in bias]),
        _format_array("kSpecInput", "int8_t",
                      [int(v) for v in input_values.reshape(-1)]),
        "",
        f"static const uint32_t kSpecInputScaleBits = {bits['kSpecInputScaleBits']:#010x}u;",
        f"static const uint32_t kSpecWeightScaleBits = {bits['kSpecWeightScaleBits']:#010x}u;",
        f"static const uint32_t kSpecOutputScaleBits = {bits['kSpecOutputScaleBits']:#010x}u;",
        f"static const uint32_t kSpecBiasScaleBits = {bits['kSpecBiasScaleBits']:#010x}u;",
        f"static const int32_t kSpecInputZeroPoint = {int(quant['input']['zero_point'])};",
        f"static const int32_t kSpecWeightZeroPoint = {int(quant['weight']['zero_point'])};",
        f"static const int32_t kSpecOutputZeroPoint = {int(quant['output']['zero_point'])};",
        f"static const uint32_t kSpecQuantizedMultiplier = {int(quant['quantized_multiplier'])}u;",
        f"static const int32_t kSpecQuantizedShift = {int(quant['quantized_shift'])};",
        "",
        _format_hash("kSpecSourceModelSha256", source_model_sha),
        _format_hash("kSpecLicenseSha256", license_sha),
        _format_hash("kSpecWeightSha256", weight_sha),
        _format_hash("kSpecBiasSha256", bias_sha),
        "",
        "#endif",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def _run_host_validate(host_spec_dir: Path, compiler: str) -> int:
    binary = host_spec_dir / "host_validate"
    argv = [
        compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
        "-I", str(ROOT / "sw" / "model_export"),
        "-I", str(host_spec_dir),
        str(ROOT / "sw" / "layer_integration" / "host_validate.cc"),
        str(ROOT / "sw" / "model_export" / "workload_spec.cc"),
        "-o", str(binary),
    ]
    try:
        built = subprocess.run(argv, capture_output=True, text=True,
                               timeout=120.0)
    except FileNotFoundError:
        return _fail(f"host compiler missing: {compiler}", 3)
    except subprocess.TimeoutExpired:
        return _fail("host validator build timed out", 2)
    if built.returncode != 0:
        return _fail(
            "host validator build failed: "
            + (built.stderr.strip() or f"exit {built.returncode}"), 1)
    try:
        run = subprocess.run([str(binary)], capture_output=True, text=True,
                             timeout=60.0)
    except FileNotFoundError:
        return _fail("host validator binary missing", 3)
    except subprocess.TimeoutExpired:
        return _fail("host validator timed out", 2)
    if run.returncode != 0:
        return _fail(
            "host WorkloadSpec validation failed: "
            + (run.stdout.strip() or run.stderr.strip()
               or f"exit {run.returncode}"), 1)
    lines = [line for line in run.stdout.splitlines() if line.strip()]
    if lines != ["HOST_VALIDATE_PASS batches=16,4,1"]:
        return _fail(f"unexpected host validator output: {lines!r}", 1)
    print(lines[0])
    return 0


def _build_outputs(package_dir: Path, manifest: dict[str, Any],
                   reference: dict[str, Any],
                   payloads: dict[str, bytes]) -> tuple[str, dict[str, Any]]:
    weights_w = np.frombuffer(payloads["dense_1_weights.bin"],
                              dtype=np.int8).reshape(16, 16)
    weights_b = payloads["dense_1_weight_transposed.bin"]
    if weights_b != weights_w.T.tobytes():
        raise ValueError("transposed weights != transpose(weights)")
    bias = np.frombuffer(payloads["dense_1_bias.bin"], dtype="<i4").copy()
    input_values = np.frombuffer(payloads["dense_1_input_p16.bin"],
                                 dtype=np.int8).reshape(16, 16)
    final_values = np.frombuffer(payloads["dense_1_output_p16.bin"],
                                 dtype=np.int8).reshape(16, 16)
    activation_rows = reference["input"]["activation"]["rows"]
    if np.asarray(activation_rows, dtype=np.int64).reshape(-1).tolist() != \
            [int(v) for v in input_values.reshape(-1)]:
        raise ValueError("reference activation != input payload")
    raw_rows = reference["output"]["raw_accum"]["rows"]
    ref_rows = reference["output"]["reference_output"]["rows"]
    if np.asarray(ref_rows, dtype=np.int64).reshape(-1).tolist() != \
            [int(v) for v in final_values.reshape(-1)]:
        raise ValueError("reference output != output payload")
    raw_flat = [int(v) for row in raw_rows for v in row]
    final_flat = [int(v) for v in final_values.reshape(-1)]
    quant = manifest["quant"]
    header = [
        "#ifndef LAYER_DATA_H",
        "#define LAYER_DATA_H",
        "#include <stdint.h>",
        "",
        _format_array("kLayerWeightsB", "int8_t",
                      [int(v) for v in np.frombuffer(weights_b, dtype=np.int8)]),
        _format_array("kLayerBias", "int32_t", [int(v) for v in bias]),
        _format_array("kLayerInputP16", "int8_t",
                      [int(v) for v in input_values.reshape(-1)]),
        _format_array("kLayerRawRef", "int32_t", raw_flat),
        _format_array("kLayerFinalRef", "int8_t", final_flat),
        "",
        f"static const uint32_t kLayerInputScaleBits = "
        f"{_parse_bits(quant['input']['scale_bits']):#010x}u;",
        f"static const uint32_t kLayerWeightScaleBits = "
        f"{_parse_bits(quant['weight']['scale_bits']):#010x}u;",
        f"static const uint32_t kLayerOutputScaleBits = "
        f"{_parse_bits(quant['output']['scale_bits']):#010x}u;",
        f"static const int32_t kLayerInputZeroPoint = "
        f"{int(quant['input']['zero_point'])};",
        f"static const int32_t kLayerWeightZeroPoint = "
        f"{int(quant['weight']['zero_point'])};",
        f"static const int32_t kLayerOutputZeroPoint = "
        f"{int(quant['output']['zero_point'])};",
        f"static const uint32_t kLayerQuantizedMultiplier = "
        f"{int(quant['quantized_multiplier'])}u;",
        f"static const int32_t kLayerQuantizedShift = "
        f"{int(quant['quantized_shift'])};",
        "",
        "#endif",
        "",
    ]
    payload_meta = []
    for name in sorted(BASELINE_PAYLOADS):
        data = (package_dir / name).read_bytes()
        payload_meta.append({
            "name": name,
            "bytes": len(data),
            "sha256": _sha256(data),
        })
    provenance = {
        "baseline_id": BASELINE_ID,
        "payloads": payload_meta,
        "schema": "v2-layer-data/1",
    }
    return "\n".join(header), provenance


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify the V2-T03 package and baseline, validate WorkloadSpec, "
            "and generate deterministic layer firmware data."
        )
    )
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--host-cxx", default="g++")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    if DEPENDENCY_ERROR is not None:
        return _fail(f"missing dependency: {DEPENDENCY_ERROR.name}", 3)
    try:
        args = _parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 3
    package_dir = Path(args.package_dir)
    output_dir = Path(args.output_dir)
    try:
        data = ce.verify_package(package_dir)
    except ce.EnvironmentFailure as exc:
        return _fail(str(exc), 3)
    except ce.CheckFailure as exc:
        return _fail(f"{exc.code}: {exc.detail}", 1)
    except subprocess.TimeoutExpired:
        return _fail("package verification timed out", 2)
    except OSError as exc:
        return _fail(str(exc), 3)

    baseline_error = _verify_baseline(package_dir)
    if baseline_error is not None:
        return _fail(baseline_error, 1)

    try:
        manifest = data.manifest
        reference = data.reference
        weights_w = np.frombuffer(data.payloads["dense_1_weights.bin"],
                                  dtype=np.int8).reshape(16, 16)
        bias = np.frombuffer(data.payloads["dense_1_bias.bin"],
                             dtype="<i4").copy()
        input_values = np.frombuffer(data.payloads["dense_1_input_p16.bin"],
                                     dtype=np.int8).reshape(16, 16)
        source = manifest["source"]
        source_model_sha = _hex_bytes(source["model_sha256"])
        license_sha = _hex_bytes(source["license_sha256"])
        weight_sha = _hex_bytes(manifest["tensors"]["weight"]["sha256"])
        bias_sha = _hex_bytes(manifest["tensors"]["bias"]["sha256"])
    except (KeyError, ValueError, TypeError) as exc:
        return _fail(f"manifest/reference contract: {exc}", 1)

    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        return _fail(f"output directory is not empty: {output_dir}", 1)
    parent = output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix=".layer_host_") as temp:
        temp_dir = Path(temp)
        _write_host_spec(temp_dir / "host_spec.h", weights_w, bias,
                         input_values, manifest, source_model_sha,
                         license_sha, weight_sha, bias_sha)
        rc = _run_host_validate(temp_dir, str(args.host_cxx))
        if rc != 0:
            return rc
        header, provenance = _build_outputs(
            package_dir, manifest, reference, data.payloads)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / DATA_HEADER).write_text(
            header, encoding="utf-8", newline="\n")
        (output_dir / PROVENANCE_JSON).write_text(
            json.dumps(provenance, sort_keys=True, indent=2) + "\n",
            encoding="utf-8", newline="\n")
    except OSError as exc:
        return _fail(f"cannot write output data: {exc}", 3)
    print(f"LAYER_DATA_PASS baseline_id={BASELINE_ID} "
          f"payloads=8 output={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
