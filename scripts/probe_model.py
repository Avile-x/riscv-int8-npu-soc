#!/usr/bin/env python3
"""D-05 read-only reference probe for the real 16x16 TFLite layer.

Self-authored probe script under version control. Outputs stay in
artifacts/E-20261025-15/; the model binary and license text are not committed.
Everything in this script fails non-zero if a pinned source hash, quantization
parameter, or required numerical cross-check disagrees.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from tflite.Model import Model
from tflite.TensorType import TensorType

from probe_common import (
    DEFAULT_ARTIFACT_DIR,
    EXPECTED_BIAS_SCALE,
    EXPECTED_BIAS_SHA256,
    EXPECTED_INPUT_SCALE,
    EXPECTED_INPUT_ZERO_POINT,
    EXPECTED_MULTIPLIER,
    EXPECTED_OUTPUT_SCALE,
    EXPECTED_OUTPUT_ZERO_POINT,
    EXPECTED_SHIFT,
    EXPECTED_WEIGHT_SCALE,
    EXPECTED_WEIGHT_SHA256,
    EXPECTED_WEIGHT_ZERO_POINT,
    FLOAT32_MULTIPLIER,
    FLOAT32_SHIFT,
    LICENSE_ID,
    SOURCE_COMMIT,
    SOURCE_PATH,
    SOURCE_REPO,
    ProbeFailure,
    check_environment,
    compare_required,
    f32,
    load_json,
    quantize_multiplier,
    require_equal,
    require_f32,
    require_license,
    require_model,
    require_true,
    round_half_away_float,
    round_half_away_fraction,
    sha256_hex,
)

INT8_MIN, INT8_MAX = -128, 127
K = 16
N = 16
M_TILES = 4
N_TILES = 4
K_TILES = 4
TILE = 4
EXPECTED_JOBS = M_TILES * N_TILES * K_TILES

VERIFY_FIELDS = (
    ("model", "sha256"),
    ("model", "bytes"),
    ("layer", "weight_sha256"),
    ("layer", "bias_sha256"),
    ("layer", "weight_scale"),
    ("layer", "weight_zero_point"),
    ("layer", "input_scale"),
    ("layer", "input_zero_point"),
    ("layer", "output_scale"),
    ("layer", "output_zero_point"),
    ("layer", "bias_scale_actual"),
    ("layer", "quantized_multiplier"),
    ("layer", "quantized_shift"),
    ("input", "x_values"),
    ("input", "x_q"),
    ("input", "activation"),
    ("reference", "interpreter_output"),
    ("reference", "reference_output"),
    ("reference", "raw_accum"),
    ("reference", "corrected_accum"),
    ("reference", "biased_accum"),
    ("reference", "output_mismatch_reference_vs_interpreter"),
    ("reference", "exact_rational_vs_interpreter_mismatch"),
    ("reference", "exact_rational_vs_reference_mismatch"),
    ("reference", "max_abs_biased_accum"),
    ("checks", "job_count"),
    ("checks", "reconstruction_mismatch"),
    ("checks", "reconstruction_max_abs"),
    ("checks", "bias_once_matches"),
    ("checks", "bias_per_tile_mismatch"),
    ("checks", "bias_per_tile_output_mismatch"),
    ("checks", "transposed_weight_diff_count"),
    ("checks", "general_int32_bound_with_bias"),
    ("checks", "layer_int32_bound_with_bias"),
    ("multiplier_paths", "double", "real_multiplier"),
    ("multiplier_paths", "double", "quantized_multiplier"),
    ("multiplier_paths", "double", "shift"),
    ("multiplier_paths", "float32", "real_multiplier"),
    ("multiplier_paths", "float32", "quantized_multiplier"),
    ("multiplier_paths", "float32", "shift"),
)


def trunc_div(numerator: int, denominator: int) -> int:
    quotient = abs(numerator) // denominator
    return quotient if numerator >= 0 else -quotient


def saturating_rounding_doubling_high_mul(a: int, b: int) -> int:
    if a == b == -(1 << 31):
        return (1 << 31) - 1
    product = a * b
    nudge = (1 << 30) if product >= 0 else (1 - (1 << 30))
    return trunc_div(product + nudge, 1 << 31)


def rounding_divide_by_pot(value: int, exponent: int) -> int:
    if exponent == 0:
        return value
    mask = (1 << exponent) - 1
    remainder = value & mask
    threshold = (mask >> 1) + (1 if value < 0 else 0)
    return (value >> exponent) + (1 if remainder > threshold else 0)


def multiply_by_quantized_multiplier(value: int, multiplier: int, shift: int) -> int:
    left_shift = shift if shift > 0 else 0
    right_shift = 0 if shift > 0 else -shift
    return rounding_divide_by_pot(
        saturating_rounding_doubling_high_mul(value * (1 << left_shift), multiplier),
        right_shift,
    )


def quantize_real(value: float, scale: float, zero_point: int) -> int:
    quotient = value / scale
    rounded = round_half_away_float(quotient)
    return max(INT8_MIN, min(INT8_MAX, rounded + zero_point))


def load_tflite_tensors(raw: bytes):
    model = Model.GetRootAsModel(raw, 0)
    subgraph = model.Subgraphs(0)
    tensors = []
    for index in range(subgraph.TensorsLength()):
        tensor = subgraph.Tensors(index)
        quantization = tensor.Quantization()
        if quantization is None:
            raise ProbeFailure(f"tensor {index} has no quantization metadata")
        buffer = model.Buffers(tensor.Buffer())
        data = bytes(buffer.Data(i) for i in range(buffer.DataLength()))
        tensors.append(
            {
                "index": index,
                "name": tensor.Name().decode(),
                "shape": [tensor.Shape(i) for i in range(tensor.ShapeLength())],
                "type": tensor.Type(),
                "scales": [
                    quantization.Scale(i)
                    for i in range(quantization.ScaleLength())
                ],
                "zero_points": [
                    quantization.ZeroPoint(i)
                    for i in range(quantization.ZeroPointLength())
                ],
                "data": data,
                "data_sha256": sha256_hex(data) if data else None,
            }
        )
    return model, tensors


def find_tensor(tensors, predicate, label: str):
    matches = [tensor for tensor in tensors if predicate(tensor)]
    if len(matches) != 1:
        raise ProbeFailure(f"expected exactly one {label} tensor, got {len(matches)}")
    return matches[0]


def require_tensor(tensor, *, shape, tensor_type, label: str) -> None:
    require_equal(tensor["shape"], shape, f"{label}.shape")
    require_equal(tensor["type"], tensor_type, f"{label}.type")
    require_equal(len(tensor["scales"]), 1, f"{label}.scale_count")
    require_equal(len(tensor["zero_points"]), 1, f"{label}.zero_point_count")


def build_result(model_path: Path, license_path: Path) -> dict:
    raw = require_model(model_path)
    require_license(license_path)
    _, tensors = load_tflite_tensors(raw)

    input_tensor = find_tensor(
        tensors,
        lambda t: t["name"].startswith("serving_default_dense_input"),
        "model input",
    )
    activation_tensor = find_tensor(
        tensors,
        lambda t: t["name"].startswith("sequential/dense/MatMul")
        and t["shape"] == [1, 16],
        "layer input activation",
    )
    weight_tensor = find_tensor(
        tensors,
        lambda t: t["name"].startswith("sequential/dense_1/MatMul")
        and t["shape"] == [16, 16],
        "layer weight",
    )
    bias_tensor = find_tensor(
        tensors,
        lambda t: t["name"].startswith("sequential/dense_1/BiasAdd")
        and t["shape"] == [16],
        "layer bias",
    )
    output_tensor = find_tensor(
        tensors,
        lambda t: t["name"].startswith("sequential/dense_1/MatMul")
        and t["shape"] == [1, 16],
        "layer output",
    )

    require_tensor(
        input_tensor, shape=[1, 1], tensor_type=TensorType.INT8, label="model_input"
    )
    require_tensor(
        activation_tensor,
        shape=[1, 16],
        tensor_type=TensorType.INT8,
        label="layer_input_activation",
    )
    require_tensor(
        weight_tensor, shape=[16, 16], tensor_type=TensorType.INT8, label="weight"
    )
    require_tensor(
        bias_tensor, shape=[16], tensor_type=TensorType.INT32, label="bias"
    )
    require_tensor(
        output_tensor, shape=[1, 16], tensor_type=TensorType.INT8, label="output"
    )
    require_equal(
        weight_tensor["data_sha256"],
        EXPECTED_WEIGHT_SHA256,
        "weight_tensor_sha256",
    )
    require_equal(
        bias_tensor["data_sha256"], EXPECTED_BIAS_SHA256, "bias_tensor_sha256"
    )

    s_input = float(input_tensor["scales"][0])
    z_input = int(input_tensor["zero_points"][0])
    s_x = float(activation_tensor["scales"][0])
    z_x = int(activation_tensor["zero_points"][0])
    s_w = float(weight_tensor["scales"][0])
    z_w = int(weight_tensor["zero_points"][0])
    s_y = float(output_tensor["scales"][0])
    z_y = int(output_tensor["zero_points"][0])
    bias_scale_actual = float(bias_tensor["scales"][0])

    require_f32(s_input, 0.024480115622282028, "model_input_scale")
    require_equal(z_input, -128, "model_input_zero_point")
    require_f32(s_x, EXPECTED_INPUT_SCALE, "input_scale")
    require_equal(z_x, EXPECTED_INPUT_ZERO_POINT, "input_zero_point")
    require_f32(s_w, EXPECTED_WEIGHT_SCALE, "weight_scale")
    require_equal(z_w, EXPECTED_WEIGHT_ZERO_POINT, "weight_zero_point")
    require_f32(s_y, EXPECTED_OUTPUT_SCALE, "output_scale")
    require_equal(z_y, EXPECTED_OUTPUT_ZERO_POINT, "output_zero_point")
    require_f32(bias_scale_actual, EXPECTED_BIAS_SCALE, "bias_scale_actual")
    require_equal(
        int(bias_tensor["zero_points"][0]), 0, "bias_zero_point"
    )

    weights_tflite = np.frombuffer(weight_tensor["data"], dtype=np.int8).reshape(
        16, 16
    )
    bias = np.frombuffer(bias_tensor["data"], dtype="<i4").reshape(16).astype(
        np.int64
    )

    interpreter = Interpreter(
        model_path=str(model_path),
        experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
        experimental_preserve_all_tensors=True,
    )
    interpreter.allocate_tensors()
    details = interpreter.get_tensor_details()
    index_by_name = {detail["name"]: detail["index"] for detail in details}
    input_index = index_by_name[input_tensor["name"]]
    activation_index = index_by_name[activation_tensor["name"]]
    output_index = index_by_name[output_tensor["name"]]

    x_values = [2.0 * math.pi * i / 16.0 for i in range(16)]
    x_q_values = [quantize_real(value, s_input, z_input) for value in x_values]

    activation_rows = []
    interpreter_outputs = []
    for x_q in x_q_values:
        interpreter.set_tensor(input_index, np.array([[x_q]], dtype=np.int8))
        interpreter.invoke()
        activation_rows.append(
            np.asarray(interpreter.get_tensor(activation_index), dtype=np.int16).reshape(
                -1
            )
        )
        interpreter_outputs.append(
            np.asarray(interpreter.get_tensor(output_index), dtype=np.int16).reshape(-1)
        )
    activation = np.stack(activation_rows).astype(np.int64)
    interpreter_output = np.stack(interpreter_outputs).astype(np.int64)

    if not np.all((activation >= INT8_MIN) & (activation <= INT8_MAX)):
        raise ProbeFailure("layer input activation is outside int8 range")
    if not np.all((interpreter_output >= INT8_MIN) & (interpreter_output <= INT8_MAX)):
        raise ProbeFailure("interpreter output is outside int8 range")

    bias_scale_expected = s_x * s_w
    relative_bias_error = abs(bias_scale_actual - bias_scale_expected) / abs(
        bias_scale_expected
    )
    require_true(
        relative_bias_error <= 1e-6,
        f"bias_scale_relative_error={relative_bias_error!r}",
    )

    real_multiplier = s_x * s_w / s_y
    multiplier, shift = quantize_multiplier(real_multiplier)
    require_equal(multiplier, EXPECTED_MULTIPLIER, "quantized_multiplier")
    require_equal(shift, EXPECTED_SHIFT, "quantized_shift")

    real_multiplier_f32 = float(
        np.float32(np.float32(s_x) * np.float32(s_w) / np.float32(s_y))
    )
    multiplier_f32, shift_f32 = quantize_multiplier(real_multiplier_f32)
    require_equal(
        multiplier_f32, FLOAT32_MULTIPLIER, "float32_quantized_multiplier"
    )
    require_equal(shift_f32, FLOAT32_SHIFT, "float32_quantized_shift")
    require_true(
        multiplier_f32 != multiplier,
        f"float32_multiplier_differs_from_double={multiplier_f32}",
    )

    scale_x = Fraction(s_x)
    scale_w = Fraction(s_w)
    scale_y = Fraction(s_y)

    raw_accum = np.zeros((16, 16), dtype=np.int64)
    corrected_accum = np.zeros((16, 16), dtype=np.int64)
    biased_accum = np.zeros((16, 16), dtype=np.int64)
    reference_output = np.zeros((16, 16), dtype=np.int64)
    exact_rational_output = np.zeros((16, 16), dtype=np.int64)
    row_sums = activation.sum(axis=1)
    weight_sums = weights_tflite.astype(np.int64).sum(axis=1)

    for p in range(16):
        x_q = activation[p]
        raw_sum = weights_tflite.astype(np.int64) @ x_q
        correction = -z_x * weight_sums - z_w * row_sums[p] + K * z_x * z_w
        corrected = raw_sum + correction
        biased = corrected + bias
        raw_accum[p] = raw_sum
        corrected_accum[p] = corrected
        biased_accum[p] = biased
        for n in range(16):
            accumulator = int(biased[n])
            if accumulator < 0:
                accumulator = 0
            quantized = (
                multiply_by_quantized_multiplier(accumulator, multiplier, shift) + z_y
            )
            reference_output[p, n] = max(INT8_MIN, min(INT8_MAX, quantized))
            exact_value = round_half_away_fraction(
                Fraction(accumulator) * scale_x * scale_w / scale_y
            )
            exact_rational_output[p, n] = max(
                INT8_MIN, min(INT8_MAX, exact_value + z_y)
            )

    output_mismatch = int(np.count_nonzero(reference_output != interpreter_output))
    exact_mismatch = int(np.count_nonzero(exact_rational_output != interpreter_output))
    exact_vs_reference = int(np.count_nonzero(exact_rational_output != reference_output))
    require_equal(
        output_mismatch, 0, "output_mismatch_reference_vs_interpreter"
    )
    require_equal(exact_mismatch, 0, "exact_rational_vs_interpreter_mismatch")
    require_equal(exact_vs_reference, 0, "exact_rational_vs_reference_mismatch")

    job_partials = {}
    job_ids = []
    for m_tile in range(M_TILES):
        for n_tile in range(N_TILES):
            for k_tile in range(K_TILES):
                job_id = (m_tile * N_TILES + n_tile) * K_TILES + k_tile
                job_ids.append(job_id)
                partial = np.zeros((TILE, TILE), dtype=np.int64)
                for r in range(TILE):
                    for c in range(TILE):
                        total = 0
                        for kk in range(TILE):
                            k = k_tile * TILE + kk
                            n = n_tile * TILE + c
                            total += int(activation[m_tile * TILE + r, k]) * int(
                                weights_tflite[n, k]
                            )
                        partial[r, c] = total
                job_partials[job_id] = partial
    require_equal(len(job_ids), EXPECTED_JOBS, "job_count")
    require_equal(sorted(job_ids), list(range(EXPECTED_JOBS)), "job_id_coverage")

    reconstruction_mismatch = 0
    reconstruction_max_abs = 0
    for m_tile in range(M_TILES):
        for n_tile in range(N_TILES):
            merged = np.zeros((TILE, TILE), dtype=np.int64)
            for k_tile in range(K_TILES):
                job_id = (m_tile * N_TILES + n_tile) * K_TILES + k_tile
                merged += job_partials[job_id]
            for r in range(TILE):
                for c in range(TILE):
                    p = m_tile * TILE + r
                    n = n_tile * TILE + c
                    expected = int(raw_accum[p, n])
                    got = int(merged[r, c])
                    if got != expected:
                        reconstruction_mismatch += 1
                        reconstruction_max_abs = max(
                            reconstruction_max_abs, abs(got - expected)
                        )
    require_equal(reconstruction_mismatch, 0, "reconstruction_mismatch")
    require_equal(reconstruction_max_abs, 0, "reconstruction_max_abs")

    bias_per_tile_mismatch = 0
    bias_once_matches = 0
    per_tile_output = np.zeros((16, 16), dtype=np.int64)
    for p in range(16):
        for n in range(16):
            once = int(corrected_accum[p, n]) + int(bias[n])
            per_tile = int(corrected_accum[p, n]) + K_TILES * int(bias[n])
            if once == int(biased_accum[p, n]):
                bias_once_matches += 1
            if per_tile != once:
                bias_per_tile_mismatch += 1
            accumulator = max(per_tile, 0)
            quantized = (
                multiply_by_quantized_multiplier(accumulator, multiplier, shift) + z_y
            )
            per_tile_output[p, n] = max(INT8_MIN, min(INT8_MAX, quantized))
    bias_per_tile_output_mismatch = int(
        np.count_nonzero(per_tile_output != reference_output)
    )
    require_equal(bias_once_matches, 256, "bias_once_matches")
    require_equal(bias_per_tile_mismatch, 224, "bias_per_tile_mismatch")
    require_true(
        bias_per_tile_output_mismatch > 0,
        f"bias_per_tile_output_mismatch={bias_per_tile_output_mismatch}",
    )

    transposed = weights_tflite.T.astype(np.int64)
    transposed_raw = transposed @ activation[0]
    transposed_diff = int(np.count_nonzero(transposed_raw != raw_accum[0]))
    require_equal(transposed_diff, 16, "transposed_weight_diff_count")

    max_abs_bias = int(np.max(np.abs(bias)))
    general_bound = K * 255 * 255 + max_abs_bias
    layer_bound = K * 255 * 128 + max_abs_bias
    max_abs_biased = int(np.max(np.abs(biased_accum)))
    require_equal(general_bound, 1_045_503, "general_int32_bound_with_bias")
    require_equal(layer_bound, 527_343, "layer_int32_bound_with_bias")
    require_true(
        max_abs_biased <= layer_bound,
        f"max_abs_biased_accum={max_abs_biased}_within_{layer_bound}",
    )

    interpreted = interpreter_output.tolist()
    if any(
        not isinstance(value, int) or not INT8_MIN <= value <= INT8_MAX
        for row in interpreted
        for value in row
    ):
        raise ProbeFailure("interpreter output contains non-int8 values")

    return {
        "probe_script": "scripts/probe_model.py",
        "model": {
            "path": str(model_path),
            "sha256": sha256_hex(raw),
            "bytes": len(raw),
            "source_repo": SOURCE_REPO,
            "source_commit": SOURCE_COMMIT,
            "source_path": SOURCE_PATH,
            "license": LICENSE_ID,
            "license_sha256": sha256_hex(license_path.read_bytes()),
        },
        "layer": {
            "tensor_name": weight_tensor["name"],
            "shape_out_in": weight_tensor["shape"],
            "weight_sha256": weight_tensor["data_sha256"],
            "bias_sha256": bias_tensor["data_sha256"],
            "weight_int8_out_in": weights_tflite.tolist(),
            "bias_int32": bias.tolist(),
            "bias_scale_actual": bias_scale_actual,
            "bias_scale_expected": bias_scale_expected,
            "bias_scale_relative_error": relative_bias_error,
            "weight_scale": s_w,
            "weight_zero_point": z_w,
            "input_scale": s_x,
            "input_zero_point": z_x,
            "output_scale": s_y,
            "output_zero_point": z_y,
            "fused_activation": "RELU",
            "quantized_multiplier": multiplier,
            "quantized_shift": shift,
        },
        "multiplier_paths": {
            "double": {
                "real_multiplier": real_multiplier,
                "quantized_multiplier": multiplier,
                "shift": shift,
                "normative": True,
            },
            "float32": {
                "real_multiplier": real_multiplier_f32,
                "quantized_multiplier": multiplier_f32,
                "shift": shift_f32,
                "normative": False,
                "delta_vs_double": real_multiplier_f32 - real_multiplier,
            },
        },
        "input": {
            "x_values": x_values,
            "x_q": x_q_values,
            "activation_shape": [16, 16],
            "activation": activation.tolist(),
        },
        "reference": {
            "interpreter_package": "ai-edge-litert 2.3.0",
            "interpreter_output": interpreted,
            "reference_output": reference_output.tolist(),
            "exact_rational_output": exact_rational_output.tolist(),
            "raw_accum": raw_accum.tolist(),
            "corrected_accum": corrected_accum.tolist(),
            "biased_accum": biased_accum.tolist(),
            "output_mismatch_reference_vs_interpreter": output_mismatch,
            "exact_rational_vs_interpreter_mismatch": exact_mismatch,
            "exact_rational_vs_reference_mismatch": exact_vs_reference,
            "max_abs_biased_accum": max_abs_biased,
        },
        "checks": {
            "job_count": EXPECTED_JOBS,
            "reconstruction_mismatch": reconstruction_mismatch,
            "reconstruction_max_abs": reconstruction_max_abs,
            "bias_once_matches": bias_once_matches,
            "bias_per_tile_mismatch": bias_per_tile_mismatch,
            "bias_per_tile_output_mismatch": bias_per_tile_output_mismatch,
            "transposed_weight_diff_count": transposed_diff,
            "general_int32_bound_with_bias": general_bound,
            "layer_int32_bound_with_bias": layer_bound,
        },
    }


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR / "hello_world_int8.tflite",
    )
    parser.add_argument(
        "--license", type=Path, default=DEFAULT_ARTIFACT_DIR / "LICENSE"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR / "reference_result.json",
    )
    parser.add_argument(
        "--verify-result",
        type=Path,
        help="compare a stored JSON result against a fresh probe run",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        check_environment(("numpy", "tflite", "flatbuffers", "ai-edge-litert"))
        result = build_result(args.model, args.license)
        if args.verify_result is not None:
            stored = load_json(args.verify_result)
            compare_required(stored, result, VERIFY_FIELDS)
            print(f"PROBE_VERIFY_OK path={args.verify_result}")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            print(f"PROBE_OK output={args.output}")
        return 0
    except ProbeFailure as exc:
        print(f"PROBE_FAIL reason={exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
