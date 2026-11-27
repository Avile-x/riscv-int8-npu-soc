#!/usr/bin/env python3
"""V2-T03-B deterministic export of the fixed sequential/dense_1 layer.

Consumes only the verified offline cache (fetch_model.py) and emits the
10-member package of docs/architecture/v2-model-export-spec.md §4.1:
canonical JSON manifests, fixed little-endian binaries and per-file SHA-256.
The package is local evidence; it is never committed.

generate_reference() constructs the reference Interpreter from the
ai_edge_litert.interpreter module attribute inside the function and returns
(reference, interpreter) so the independent checker can observe the real
construction and the returned instance.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import re
import struct
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

THIRD_PARTY_IMPORTS = frozenset(
    {"numpy", "tflite", "flatbuffers", "ai_edge_litert"})
DEPENDENCY_ERROR = None

try:
    import numpy as np
    from tflite.Model import Model
    from tflite.TensorType import TensorType
    import ai_edge_litert.interpreter as litert_interpreter
except ModuleNotFoundError as exc:
    top_level = (exc.name or "").split(".", 1)[0]
    if top_level not in THIRD_PARTY_IMPORTS:
        raise
    DEPENDENCY_ERROR = exc
    np = None
    Model = None
    TensorType = None
    litert_interpreter = None

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_ROOT = ROOT / "build" / "model_cache"
DEFAULT_OUTPUT_DIR = ROOT / "build" / "export"

SOURCE_REPO = "tensorflow/tflite-micro"
SOURCE_COMMIT = "18aec279a0f35af82e4543feae00e1c87a75c8bf"
SOURCE_MODEL_PATH = (
    "tensorflow/lite/micro/examples/hello_world/models/hello_world_int8.tflite"
)
SOURCE_LICENSE_PATH = "LICENSE"
LICENSE_ID = "Apache-2.0"
MODEL_URL = (
    f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}/"
    f"{SOURCE_MODEL_PATH}"
)
LICENSE_URL = (
    f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}/LICENSE"
)
MODEL_CACHE_NAME = "hello_world_int8.tflite"
LICENSE_CACHE_NAME = "LICENSE.tflite-micro"

EXPECTED_MODEL_SHA256 = (
    "505ee4fae7fa46ab67bea4c08b4969eb3eb8b9114c50595ec4a29d9a27993202"
)
EXPECTED_MODEL_BYTES = 2704
EXPECTED_LICENSE_SHA256 = (
    "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
)
EXPECTED_LICENSE_BYTES = 11358
EXPECTED_WEIGHT_SHA256 = (
    "1b644026aa3934dd9e0787095dab1cebebb49212ddb0319e7c1d7c019fa0b519"
)
EXPECTED_BIAS_SHA256 = (
    "0ed31b751c65b6a5a8cf1b44d20a6f6017d156d9a06dd20f65d57e95fd138a02"
)
TRAINING_SCRIPT_SHA256 = (
    "4c5e4647103064b02e0c0cb62404ccfe9f60b5699c43753c5dda906da18673d6"
)
QUANTIZATION_SCRIPT_SHA256 = (
    "86bca396846927c5323c44007d2699322b4b95ae5323f41595c97701080043d6"
)

INPUT_SCALE_BITS = "3cc88a86"
ACTIVATION_SCALE_BITS = "3c5a519f"
WEIGHT_SCALE_BITS = "3c327f7f"
OUTPUT_SCALE_BITS = "3c514f5d"
BIAS_SCALE_BITS = "3918397b"
REAL_MULTIPLIER_BITS = "3f8745c82ec12cbe"
INPUT_SCALE_TEXT = "0.024480116"
ACTIVATION_SCALE_TEXT = "0.013325124"
WEIGHT_SCALE_TEXT = "0.010894655"
OUTPUT_SCALE_TEXT = "0.012775269"
BIAS_SCALE_TEXT = "0.00014517263"
REAL_MULTIPLIER_TEXT = "0.011363567282521077"

EXPECTED_INPUT_SCALE = 0.01332512404769659
EXPECTED_INPUT_ZERO_POINT = -128
EXPECTED_WEIGHT_SCALE = 0.010894655250012875
EXPECTED_WEIGHT_ZERO_POINT = 0
EXPECTED_OUTPUT_SCALE = 0.012775269336998463
EXPECTED_OUTPUT_ZERO_POINT = -128
EXPECTED_BIAS_SCALE = 0.00014517262752633542
EXPECTED_MODEL_INPUT_SCALE = 0.024480115622282028
EXPECTED_MODEL_INPUT_ZERO_POINT = -128
EXPECTED_MULTIPLIER = 1561796795
EXPECTED_SHIFT = -6
FLOAT32_MULTIPLIER = 1561796736
FLOAT32_SHIFT = -6
CONSERVATIVE_INT32_ACC_BOUND = 527343

LOCKED_X_Q = [
    -128, -112, -96, -80, -64, -48, -32, -16,
    0, 16, 32, 48, 64, 81, 97, 113,
]

TENSOR_IDS = {"input": 7, "weight": 4, "bias": 3, "output": 8}
LAYER_NAME = "sequential/dense_1"
TILE = 4
M_TILES = 4
N_TILES = 4
K_TILES = 4
FEATURES = 16
EXPECTED_JOBS = M_TILES * N_TILES * K_TILES
INT8_MIN, INT8_MAX = -128, 127

PYTHON_VERSION = "3.14.4"
PACKAGE_VERSIONS = {
    "numpy": "2.5.4",
    "tflite": "2.18.0",
    "flatbuffers": "25.12.19",
    "ai-edge-litert": "2.3.0",
}
GENERATOR_NAME = "scripts/export_dense1.py"
GENERATOR_VERSION = "1.0.0"
PROBE_SCRIPT = "scripts/probe_model.py"
PROBE_COMMIT = "ef468d4accc9365f9500ca0138b6ffeab65acfe9"

ARTIFACT_ROLES = {
    "dense_1_weights.bin": "weight",
    "dense_1_weight_transposed.bin": "weight_transposed",
    "dense_1_bias.bin": "bias",
    "dense_1_input_p16.bin": "input_p16",
    "dense_1_output_p16.bin": "output_p16",
    "dense_1_reference.json": "reference",
    "LICENSE.tflite-micro": "license",
    "SOURCE.tflite-micro": "provenance",
}
MANIFEST_NAME = "dense_1_manifest.json"
MANIFEST_HASH_NAME = "manifest.sha256"
PACKAGE_MEMBERS = frozenset(ARTIFACT_ROLES) | {MANIFEST_NAME, MANIFEST_HASH_NAME}
SOURCE_NOTICE = "仅本地获取/导出，不构成再分发授权"


class ExportError(RuntimeError):
    pass


class ExportEnvironmentError(ExportError):
    pass


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ExportError(reason)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _f32_bits(value: float) -> str:
    return struct.pack(">f", value).hex()


def _f32_from_bits(bits: str) -> float:
    _require(bool(re.fullmatch(r"[0-9a-f]{8}", bits)), f"bad float32 bits: {bits!r}")
    return struct.unpack(">f", bytes.fromhex(bits))[0]


def _f64_from_bits(bits: str) -> float:
    _require(
        bool(re.fullmatch(r"[0-9a-f]{16}", bits)), f"bad float64 bits: {bits!r}"
    )
    return struct.unpack(">d", bytes.fromhex(bits))[0]


def _f64_bits(value: float) -> str:
    return struct.pack(">d", value).hex()


def _strip_trailing_zeros(text: str) -> str:
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _expand_decimal(text: str) -> str:
    if "e" not in text.lower():
        return text
    from decimal import Decimal

    return format(Decimal(text), "f")


def _shortest_f32_decimal(value: float) -> str:
    target = struct.pack("<f", value)
    for digits in range(1, 10):
        candidate = format(value, f".{digits}g")
        candidate = _strip_trailing_zeros(_expand_decimal(candidate))
        if struct.pack("<f", float(candidate)) == target:
            return candidate
    raise ExportError(f"no shortest float32 decimal for {value!r}")


def _shortest_f64_decimal(value: float) -> str:
    if value == 0.0:
        return "0"
    text = repr(float(value))
    return _strip_trailing_zeros(_expand_decimal(text))


def _assert_no_floats(value: Any, path: str = "$") -> None:
    if isinstance(value, float):
        raise ExportError(f"non-string float in canonical JSON at {path}")
    if isinstance(value, dict):
        for key, item in value.items():
            _require(isinstance(key, str), f"non-string JSON key at {path}")
            _assert_no_floats(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_no_floats(item, f"{path}[{index}]")


def canonical_json_bytes(value: Any) -> bytes:
    _assert_no_floats(value)
    text = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return (text + "\n").encode("utf-8")


def _check_environment() -> dict[str, str]:
    current = ".".join(str(part) for part in sys.version_info[:3])
    if current != PYTHON_VERSION:
        raise ExportEnvironmentError(
            f"python version mismatch: expected {PYTHON_VERSION}, "
            f"got {current}"
        )
    versions = {"python": current}
    for package, expected in PACKAGE_VERSIONS.items():
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ExportEnvironmentError(
                f"required package missing: {package}"
            ) from exc
        if version != expected:
            raise ExportEnvironmentError(
                f"{package} version mismatch: expected {expected}, "
                f"got {version}"
            )
        versions[package] = version
    return versions


def _verify_file(path: Path, expected_sha: str, expected_bytes: int,
                 label: str) -> bytes:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ExportEnvironmentError(
            f"{label} missing or unreadable: {path}: {exc}"
        ) from exc
    _require(
        len(data) == expected_bytes,
        f"{label} size mismatch: expected {expected_bytes}, got {len(data)}",
    )
    actual = _sha256(data)
    _require(
        actual == expected_sha,
        f"{label} sha256 mismatch: expected {expected_sha}, got {actual}",
    )
    return data


def _round_half_away_float(value: float) -> int:
    if value >= 0.0:
        base = math.floor(value)
        return base + 1 if value - base >= 0.5 else base
    base = math.ceil(value)
    return base - 1 if base - value >= 0.5 else base


def _round_half_away_fraction(value: Fraction) -> int:
    numerator, denominator = value.numerator, value.denominator
    if numerator >= 0:
        return (2 * numerator + denominator) // (2 * denominator)
    return -((-2 * numerator + denominator) // (2 * denominator))


def quantize_multiplier(real_multiplier: float) -> tuple[int, int]:
    _require(
        math.isfinite(real_multiplier) and real_multiplier > 0.0,
        f"real_multiplier must be finite and positive: {real_multiplier!r}",
    )
    fraction, exponent = math.frexp(real_multiplier)
    q_fixed = _round_half_away_float(fraction * (1 << 31))
    if q_fixed == (1 << 31):
        q_fixed //= 2
        exponent += 1
    _require(0 <= q_fixed <= (1 << 31) - 1, f"multiplier out of range: {q_fixed}")
    _require(-31 <= exponent <= 30, f"shift out of range: {exponent}")
    return q_fixed, exponent


def quantize_real(value: float, scale: float, zero_point: int) -> int:
    quotient = value / scale
    rounded = _round_half_away_float(quotient)
    return max(INT8_MIN, min(INT8_MAX, rounded + zero_point))


def _trunc_div(numerator: int, denominator: int) -> int:
    quotient = abs(numerator) // denominator
    return quotient if numerator >= 0 else -quotient


def _saturating_rounding_doubling_high_mul(a: int, b: int) -> int:
    if a == b == -(1 << 31):
        return (1 << 31) - 1
    product = a * b
    nudge = (1 << 30) if product >= 0 else (1 - (1 << 30))
    return _trunc_div(product + nudge, 1 << 31)


def _rounding_divide_by_pot(value: int, exponent: int) -> int:
    if exponent == 0:
        return value
    mask = (1 << exponent) - 1
    remainder = value & mask
    threshold = (mask >> 1) + (1 if value < 0 else 0)
    return (value >> exponent) + (1 if remainder > threshold else 0)


def multiply_by_quantized_multiplier(value: int, multiplier: int,
                                     shift: int) -> int:
    left_shift = shift if shift > 0 else 0
    right_shift = 0 if shift > 0 else -shift
    return _rounding_divide_by_pot(
        _saturating_rounding_doubling_high_mul(
            value * (1 << left_shift), multiplier
        ),
        right_shift,
    )


def _load_model_tensors(raw: bytes) -> list[dict[str, Any]]:
    model = Model.GetRootAsModel(raw, 0)
    subgraph = model.Subgraphs(0)
    tensors = []
    for index in range(subgraph.TensorsLength()):
        tensor = subgraph.Tensors(index)
        quantization = tensor.Quantization()
        _require(quantization is not None,
                 f"tensor {index} has no quantization metadata")
        buffer = model.Buffers(tensor.Buffer())
        data = bytes(buffer.Data(i) for i in range(buffer.DataLength()))
        tensors.append(
            {
                "index": index,
                "name": tensor.Name().decode(),
                "shape": [
                    tensor.Shape(i) for i in range(tensor.ShapeLength())
                ],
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
            }
        )
    return tensors


def _find_tensor(tensors, predicate, label: str) -> dict[str, Any]:
    matches = [tensor for tensor in tensors if predicate(tensor)]
    _require(
        len(matches) == 1,
        f"expected exactly one {label} tensor, got {len(matches)}",
    )
    return matches[0]


def _require_tensor(tensor: dict[str, Any], *, shape, tensor_type,
                    label: str) -> None:
    _require(tensor["shape"] == shape,
             f"{label}.shape mismatch: {tensor['shape']}")
    _require(tensor["type"] == tensor_type, f"{label}.type mismatch")
    _require(len(tensor["scales"]) == 1, f"{label}.scale_count mismatch")
    _require(len(tensor["zero_points"]) == 1,
             f"{label}.zero_point_count mismatch")


@dataclass(frozen=True)
class LayerTensors:
    input_index: int
    activation_index: int
    weight_index: int
    bias_index: int
    output_index: int
    input_name: str
    activation_name: str
    output_name: str
    model_input_scale: float
    model_input_zero_point: int
    input_scale: float
    input_zero_point: int
    weight_scale: float
    weight_zero_point: int
    output_scale: float
    output_zero_point: int
    bias_scale: float
    weights: Any
    bias: Any
    weight_bytes: bytes
    bias_bytes: bytes


def _extract_layer(raw: bytes) -> LayerTensors:
    tensors = _load_model_tensors(raw)
    input_tensor = _find_tensor(
        tensors,
        lambda t: t["name"].startswith("serving_default_dense_input"),
        "model input",
    )
    activation_tensor = _find_tensor(
        tensors,
        lambda t: t["name"].startswith("sequential/dense/MatMul")
        and t["shape"] == [1, FEATURES],
        "layer input activation",
    )
    weight_tensor = _find_tensor(
        tensors,
        lambda t: t["name"].startswith("sequential/dense_1/MatMul")
        and t["shape"] == [FEATURES, FEATURES],
        "layer weight",
    )
    bias_tensor = _find_tensor(
        tensors,
        lambda t: t["name"].startswith("sequential/dense_1/BiasAdd")
        and t["shape"] == [FEATURES],
        "layer bias",
    )
    output_tensor = _find_tensor(
        tensors,
        lambda t: t["name"].startswith("sequential/dense_1/MatMul")
        and t["shape"] == [1, FEATURES],
        "layer output",
    )
    _require_tensor(input_tensor, shape=[1, 1], tensor_type=TensorType.INT8,
                    label="model_input")
    _require_tensor(activation_tensor, shape=[1, FEATURES],
                    tensor_type=TensorType.INT8, label="layer_input")
    _require_tensor(weight_tensor, shape=[FEATURES, FEATURES],
                    tensor_type=TensorType.INT8, label="weight")
    _require_tensor(bias_tensor, shape=[FEATURES],
                    tensor_type=TensorType.INT32, label="bias")
    _require_tensor(output_tensor, shape=[1, FEATURES],
                    tensor_type=TensorType.INT8, label="output")

    _require(
        input_tensor["index"] == 0
        and activation_tensor["index"] == TENSOR_IDS["input"]
        and weight_tensor["index"] == TENSOR_IDS["weight"]
        and bias_tensor["index"] == TENSOR_IDS["bias"]
        and output_tensor["index"] == TENSOR_IDS["output"],
        "fixed tensor ids mismatch: expected 00/07/04/03/08",
    )
    _require(
        _sha256(weight_tensor["data"]) == EXPECTED_WEIGHT_SHA256,
        "weight tensor sha256 mismatch",
    )
    _require(
        _sha256(bias_tensor["data"]) == EXPECTED_BIAS_SHA256,
        "bias tensor sha256 mismatch",
    )
    _require(
        len(weight_tensor["data"]) == FEATURES * FEATURES,
        "weight tensor byte length mismatch",
    )
    _require(
        len(bias_tensor["data"]) == FEATURES * 4,
        "bias tensor byte length mismatch",
    )

    model_input_scale = float(input_tensor["scales"][0])
    model_input_zero_point = int(input_tensor["zero_points"][0])
    input_scale = float(activation_tensor["scales"][0])
    input_zero_point = int(activation_tensor["zero_points"][0])
    weight_scale = float(weight_tensor["scales"][0])
    weight_zero_point = int(weight_tensor["zero_points"][0])
    output_scale = float(output_tensor["scales"][0])
    output_zero_point = int(output_tensor["zero_points"][0])
    bias_scale = float(bias_tensor["scales"][0])
    bias_zero_point = int(bias_tensor["zero_points"][0])

    _require(_f32_bits(model_input_scale) == INPUT_SCALE_BITS,
             "model input scale bits mismatch")
    _require(model_input_zero_point == EXPECTED_MODEL_INPUT_ZERO_POINT,
             "model input zero point mismatch")
    _require(_f32_bits(input_scale) == ACTIVATION_SCALE_BITS,
             "activation scale bits mismatch")
    _require(input_zero_point == EXPECTED_INPUT_ZERO_POINT,
             "input zero point mismatch")
    _require(_f32_bits(weight_scale) == WEIGHT_SCALE_BITS,
             "weight scale bits mismatch")
    _require(weight_zero_point == EXPECTED_WEIGHT_ZERO_POINT,
             "weight zero point mismatch")
    _require(_f32_bits(output_scale) == OUTPUT_SCALE_BITS,
             "output scale bits mismatch")
    _require(output_zero_point == EXPECTED_OUTPUT_ZERO_POINT,
             "output zero point mismatch")
    _require(_f32_bits(bias_scale) == BIAS_SCALE_BITS,
             "bias scale bits mismatch")
    _require(bias_zero_point == 0, "bias zero point mismatch")

    weights = np.frombuffer(weight_tensor["data"], dtype=np.int8).reshape(
        FEATURES, FEATURES
    )
    bias = np.frombuffer(bias_tensor["data"], dtype="<i4").reshape(
        FEATURES
    ).astype(np.int64)
    bias_bytes = np.asarray(bias, dtype="<i4").tobytes()
    _require(_sha256(bias_bytes) == EXPECTED_BIAS_SHA256,
             "bias little-endian bytes mismatch")

    return LayerTensors(
        input_index=0,
        activation_index=TENSOR_IDS["input"],
        weight_index=TENSOR_IDS["weight"],
        bias_index=TENSOR_IDS["bias"],
        output_index=TENSOR_IDS["output"],
        input_name=input_tensor["name"],
        activation_name=activation_tensor["name"],
        output_name=output_tensor["name"],
        model_input_scale=model_input_scale,
        model_input_zero_point=model_input_zero_point,
        input_scale=input_scale,
        input_zero_point=input_zero_point,
        weight_scale=weight_scale,
        weight_zero_point=weight_zero_point,
        output_scale=output_scale,
        output_zero_point=output_zero_point,
        bias_scale=bias_scale,
        weights=weights,
        bias=bias,
        weight_bytes=weight_tensor["data"],
        bias_bytes=bias_bytes,
    )


def _reference_rows(raw_rows) -> list[list[int]]:
    return [[int(value) for value in row] for row in raw_rows]


def _build_reference(layer: LayerTensors, activation,
                     interpreter_output) -> dict[str, Any]:
    s_x = layer.input_scale
    z_x = layer.input_zero_point
    s_w = layer.weight_scale
    z_w = layer.weight_zero_point
    s_y = layer.output_scale
    z_y = layer.output_zero_point
    s_input = layer.model_input_scale
    z_input = layer.model_input_zero_point

    _require(_shortest_f32_decimal(s_input) == INPUT_SCALE_TEXT,
             "model input scale decimal mismatch")
    _require(_shortest_f32_decimal(s_x) == ACTIVATION_SCALE_TEXT,
             "activation scale decimal mismatch")
    _require(_shortest_f32_decimal(s_w) == WEIGHT_SCALE_TEXT,
             "weight scale decimal mismatch")
    _require(_shortest_f32_decimal(s_y) == OUTPUT_SCALE_TEXT,
             "output scale decimal mismatch")
    _require(_shortest_f32_decimal(layer.bias_scale) == BIAS_SCALE_TEXT,
             "bias scale decimal mismatch")

    real_multiplier = float(s_x) * float(s_w) / float(s_y)
    multiplier, shift = quantize_multiplier(real_multiplier)
    _require(multiplier == EXPECTED_MULTIPLIER,
             f"quantized_multiplier mismatch: {multiplier}")
    _require(shift == EXPECTED_SHIFT, f"quantized_shift mismatch: {shift}")
    _require(_f64_bits(real_multiplier) == REAL_MULTIPLIER_BITS,
             "real_multiplier bits mismatch")
    _require(_shortest_f64_decimal(real_multiplier) == REAL_MULTIPLIER_TEXT,
             "real_multiplier decimal mismatch")

    f32_multiplier_value = float(
        np.float32(np.float32(s_x) * np.float32(s_w) / np.float32(s_y))
    )
    f32_multiplier, f32_shift = quantize_multiplier(f32_multiplier_value)
    _require(
        f32_multiplier == FLOAT32_MULTIPLIER and f32_shift == FLOAT32_SHIFT,
        "float32 counterexample mismatch",
    )

    bias_product = float(s_x) * float(s_w)
    _require(
        abs(float(layer.bias_scale) - bias_product) / abs(bias_product) <= 1e-6,
        "bias scale relative error too large",
    )

    max_abs_weight_diff = int(
        np.max(np.abs(layer.weights.astype(np.int64) - z_w))
    )
    max_abs_bias = int(np.max(np.abs(layer.bias)))
    acc_bound = FEATURES * 255 * max_abs_weight_diff + max_abs_bias
    _require(
        acc_bound <= CONSERVATIVE_INT32_ACC_BOUND,
        f"int32_acc_bound above conservative bound: {acc_bound}",
    )
    _require(acc_bound <= (1 << 31) - 1, "int32_acc_bound overflow")

    weights64 = layer.weights.astype(np.int64)
    row_sums = activation.sum(axis=1)
    weight_sums = weights64.sum(axis=1)

    raw_accum = np.zeros((FEATURES, FEATURES), dtype=np.int64)
    corrected_accum = np.zeros((FEATURES, FEATURES), dtype=np.int64)
    biased_accum = np.zeros((FEATURES, FEATURES), dtype=np.int64)
    reference_output = np.zeros((FEATURES, FEATURES), dtype=np.int64)
    exact_rational_output = np.zeros((FEATURES, FEATURES), dtype=np.int64)

    scale_x = Fraction(s_x)
    scale_w = Fraction(s_w)
    scale_y = Fraction(s_y)
    for p in range(FEATURES):
        x_q = activation[p]
        raw_sum = weights64 @ x_q
        correction = -z_x * weight_sums - z_w * row_sums[p] + FEATURES * z_x * z_w
        corrected = raw_sum + correction
        biased = corrected + layer.bias
        raw_accum[p] = raw_sum
        corrected_accum[p] = corrected
        biased_accum[p] = biased
        for n in range(FEATURES):
            accumulator = int(biased[n])
            if accumulator < 0:
                accumulator = 0
            quantized = (
                multiply_by_quantized_multiplier(accumulator, multiplier, shift)
                + z_y
            )
            reference_output[p, n] = max(INT8_MIN, min(INT8_MAX, quantized))
            exact_value = _round_half_away_fraction(
                Fraction(accumulator) * scale_x * scale_w / scale_y
            )
            exact_rational_output[p, n] = max(
                INT8_MIN, min(INT8_MAX, exact_value + z_y)
            )

    _require(
        int(np.max(np.abs(biased_accum))) <= acc_bound,
        "biased_accum exceeds computed int32 bound",
    )

    output_mismatch = int(
        np.count_nonzero(reference_output != interpreter_output)
    )
    exact_vs_interpreter = int(
        np.count_nonzero(exact_rational_output != interpreter_output)
    )
    exact_vs_reference = int(
        np.count_nonzero(exact_rational_output != reference_output)
    )
    _require(output_mismatch == 0,
             f"reference vs interpreter mismatch: {output_mismatch}")
    _require(exact_vs_interpreter == 0,
             f"exact rational vs interpreter mismatch: {exact_vs_interpreter}")
    _require(exact_vs_reference == 0,
             f"exact rational vs reference mismatch: {exact_vs_reference}")

    job_partials: dict[int, np.ndarray] = {}
    job_ids: list[int] = []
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
                            total += int(
                                activation[m_tile * TILE + r, k]
                            ) * int(weights64[n, k])
                        partial[r, c] = total
                job_partials[job_id] = partial
    _require(len(job_ids) == EXPECTED_JOBS, "job_count mismatch")
    _require(sorted(job_ids) == list(range(EXPECTED_JOBS)),
             "job id coverage mismatch")

    reconstruction_mismatch = 0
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
                    if int(merged[r, c]) != int(raw_accum[p, n]):
                        reconstruction_mismatch += 1
    _require(reconstruction_mismatch == 0,
             f"reconstruction mismatch: {reconstruction_mismatch}")

    bias_once_matches = 0
    bias_per_tile_mismatch = 0
    for p in range(FEATURES):
        for n in range(FEATURES):
            once = int(corrected_accum[p, n]) + int(layer.bias[n])
            per_tile = int(corrected_accum[p, n]) + K_TILES * int(layer.bias[n])
            if once == int(biased_accum[p, n]):
                bias_once_matches += 1
            if per_tile != once:
                bias_per_tile_mismatch += 1
    _require(bias_once_matches == 256,
             f"bias once matches mismatch: {bias_once_matches}")
    _require(bias_per_tile_mismatch == 224,
             f"bias per tile mismatch: {bias_per_tile_mismatch}")

    transposed = weights64.T
    transposed_raw = transposed @ activation[0]
    transposed_diff = int(np.count_nonzero(transposed_raw != raw_accum[0]))
    _require(transposed_diff == 16,
             f"transposed weight diff count mismatch: {transposed_diff}")

    x_values = [2.0 * math.pi * i / 16.0 for i in range(FEATURES)]
    x_q_values = [
        quantize_real(value, s_input, z_input) for value in x_values
    ]
    _require(x_q_values == LOCKED_X_Q, f"x_q mismatch: {x_q_values}")

    reference = {
        "schema": "v2-reference/1",
        "layer": {
            "name": LAYER_NAME,
            "input_features": FEATURES,
            "output_features": FEATURES,
        },
        "input": {
            "model_input": {
                "scale_bits": INPUT_SCALE_BITS,
                "scale": INPUT_SCALE_TEXT,
                "zero_point": z_input,
                "dtype": "int8",
            },
            "x": [_shortest_f64_decimal(value) for value in x_values],
            "x_q": x_q_values,
            "activation": {
                "shape": [FEATURES, FEATURES],
                "dtype": "int8",
                "rows": _reference_rows(activation),
            },
        },
        "quant": {
            "input": {
                "scale_bits": ACTIVATION_SCALE_BITS,
                "scale": ACTIVATION_SCALE_TEXT,
                "zero_point": z_x,
                "dtype": "int8",
            },
            "weight": {
                "scale_bits": WEIGHT_SCALE_BITS,
                "scale": WEIGHT_SCALE_TEXT,
                "zero_point": z_w,
                "dtype": "int8",
            },
            "output": {
                "scale_bits": OUTPUT_SCALE_BITS,
                "scale": OUTPUT_SCALE_TEXT,
                "zero_point": z_y,
                "dtype": "int8",
            },
            "bias": {
                "scale_bits": BIAS_SCALE_BITS,
                "scale": BIAS_SCALE_TEXT,
                "zero_point": 0,
                "dtype": "int32",
            },
            "real_multiplier": {
                "bits": REAL_MULTIPLIER_BITS,
                "decimal": REAL_MULTIPLIER_TEXT,
                "quantized_multiplier": multiplier,
                "quantized_shift": shift,
            },
        },
        "output": {
            "raw_accum": {
                "shape": [FEATURES, FEATURES],
                "dtype": "int32",
                "rows": _reference_rows(raw_accum),
            },
            "corrected_accum": {
                "shape": [FEATURES, FEATURES],
                "dtype": "int32",
                "rows": _reference_rows(corrected_accum),
            },
            "biased_accum": {
                "shape": [FEATURES, FEATURES],
                "dtype": "int32",
                "rows": _reference_rows(biased_accum),
            },
            "exact_rational_output": {
                "shape": [FEATURES, FEATURES],
                "dtype": "int8",
                "rows": _reference_rows(exact_rational_output),
            },
            "reference_output": {
                "shape": [FEATURES, FEATURES],
                "dtype": "int8",
                "rows": _reference_rows(reference_output),
            },
            "interpreter_output": {
                "shape": [FEATURES, FEATURES],
                "dtype": "int8",
                "rows": _reference_rows(interpreter_output),
            },
        },
        "checks": {
            "output_mismatch_reference_vs_interpreter": output_mismatch,
            "exact_rational_vs_interpreter_mismatch": exact_vs_interpreter,
            "exact_rational_vs_reference_mismatch": exact_vs_reference,
            "job_count": len(job_ids),
            "reconstruction_mismatch": reconstruction_mismatch,
            "bias_once_matches": bias_once_matches,
            "bias_per_tile_mismatch": bias_per_tile_mismatch,
            "transposed_weight_diff_count": transposed_diff,
        },
        "toolchain": {
            "python": PYTHON_VERSION,
            "numpy": PACKAGE_VERSIONS["numpy"],
            "tflite": PACKAGE_VERSIONS["tflite"],
            "flatbuffers": PACKAGE_VERSIONS["flatbuffers"],
            "ai_edge_litert": PACKAGE_VERSIONS["ai-edge-litert"],
            "interpreter": {
                "op_resolver": "BUILTIN_REF",
                "preserve_all_tensors": True,
            },
            "probe_script": PROBE_SCRIPT,
            "probe_commit": PROBE_COMMIT,
        },
    }
    for name in ("raw_accum", "corrected_accum", "biased_accum"):
        for row in reference["output"][name]["rows"]:
            for value in row:
                _require(
                    -(1 << 31) <= value <= (1 << 31) - 1,
                    f"{name} value outside int32",
                )
    for name in (
        "exact_rational_output",
        "reference_output",
        "interpreter_output",
    ):
        for row in reference["output"][name]["rows"]:
            for value in row:
                _require(
                    INT8_MIN <= value <= INT8_MAX,
                    f"{name} value outside int8",
                )
    return reference


def generate_reference(model_path: Path, license_path: Path) -> tuple[
    dict[str, Any], Any
]:
    """Build the locked reference data and return (reference, interpreter).

    The Interpreter is constructed here, through the module attribute, so an
    observing checker can replace the constructor and verify the returned
    instance. Model and license bytes are verified before any parsing.
    """
    _check_environment()
    raw = _verify_file(
        Path(model_path), EXPECTED_MODEL_SHA256, EXPECTED_MODEL_BYTES, "model"
    )
    _verify_file(
        Path(license_path),
        EXPECTED_LICENSE_SHA256,
        EXPECTED_LICENSE_BYTES,
        "license",
    )
    layer = _extract_layer(raw)

    interpreter = litert_interpreter.Interpreter(
        model_path=str(model_path),
        experimental_op_resolver_type=(
            litert_interpreter.OpResolverType.BUILTIN_REF
        ),
        experimental_preserve_all_tensors=True,
    )
    interpreter.allocate_tensors()
    details = interpreter.get_tensor_details()
    index_by_name = {detail["name"]: detail["index"] for detail in details}
    try:
        input_index = index_by_name[layer.input_name]
        activation_index = index_by_name[layer.activation_name]
        output_index = index_by_name[layer.output_name]
    except KeyError as exc:
        raise ExportError(f"interpreter tensor missing: {exc}") from exc
    _require(input_index == layer.input_index, "interpreter input index mismatch")
    _require(
        activation_index == layer.activation_index,
        "interpreter activation index mismatch",
    )
    _require(
        output_index == layer.output_index,
        "interpreter output index mismatch",
    )

    x_values = [2.0 * math.pi * i / 16.0 for i in range(FEATURES)]
    x_q_values = [
        quantize_real(value, layer.model_input_scale,
                      layer.model_input_zero_point)
        for value in x_values
    ]
    _require(x_q_values == LOCKED_X_Q, f"x_q mismatch: {x_q_values}")

    activation_rows = []
    interpreter_outputs = []
    for x_q in x_q_values:
        interpreter.set_tensor(
            input_index, np.array([[x_q]], dtype=np.int8)
        )
        interpreter.invoke()
        activation_rows.append(
            np.asarray(
                interpreter.get_tensor(activation_index), dtype=np.int16
            ).reshape(-1)
        )
        interpreter_outputs.append(
            np.asarray(
                interpreter.get_tensor(output_index), dtype=np.int16
            ).reshape(-1)
        )
    activation = np.stack(activation_rows).astype(np.int64)
    interpreter_output = np.stack(interpreter_outputs).astype(np.int64)
    _require(
        np.all((activation >= INT8_MIN) & (activation <= INT8_MAX)),
        "activation outside int8 range",
    )
    _require(
        np.all((interpreter_output >= INT8_MIN)
               & (interpreter_output <= INT8_MAX)),
        "interpreter output outside int8 range",
    )

    reference = _build_reference(layer, activation, interpreter_output)
    return reference, interpreter


def _git_head() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=10.0,
        )
    except subprocess.TimeoutExpired:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        raise ExportEnvironmentError(
            f"cannot determine generator commit: {exc}"
        ) from exc
    commit = completed.stdout.strip()
    _require(bool(re.fullmatch(r"[0-9a-f]{40}", commit)),
             f"generator commit is not 40 lowercase hex: {commit!r}")
    return commit


def _source_text() -> bytes:
    lines = [
        f"repo={SOURCE_REPO}",
        f"commit={SOURCE_COMMIT}",
        f"model_path={SOURCE_MODEL_PATH}",
        f"model_sha256={EXPECTED_MODEL_SHA256}",
        f"model_bytes={EXPECTED_MODEL_BYTES}",
        f"license_id={LICENSE_ID}",
        f"license_sha256={EXPECTED_LICENSE_SHA256}",
        f"model_url={MODEL_URL}",
        f"license_url={LICENSE_URL}",
        f"notice={SOURCE_NOTICE}",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _layer_payloads(layer: LayerTensors, reference, interpreter_output):
    activation = np.asarray(reference["input"]["activation"]["rows"],
                            dtype=np.int8)
    weights = layer.weights
    transposed = np.ascontiguousarray(weights.T)
    output = np.asarray(interpreter_output, dtype=np.int8)
    payloads = {
        "dense_1_weights.bin": weights.tobytes(),
        "dense_1_weight_transposed.bin": transposed.tobytes(),
        "dense_1_bias.bin": layer.bias_bytes,
        "dense_1_input_p16.bin": activation.tobytes(),
        "dense_1_output_p16.bin": output.tobytes(),
    }
    _require(len(payloads["dense_1_weights.bin"]) == 256, "weight size")
    _require(
        len(payloads["dense_1_weight_transposed.bin"]) == 256,
        "transposed weight size",
    )
    _require(len(payloads["dense_1_bias.bin"]) == 64, "bias size")
    _require(len(payloads["dense_1_input_p16.bin"]) == 256, "input size")
    _require(len(payloads["dense_1_output_p16.bin"]) == 256, "output size")
    _require(
        _sha256(payloads["dense_1_weights.bin"]) == EXPECTED_WEIGHT_SHA256,
        "weight bin sha256 mismatch",
    )
    _require(
        _sha256(payloads["dense_1_bias.bin"]) == EXPECTED_BIAS_SHA256,
        "bias bin sha256 mismatch",
    )
    transposed_direct = np.frombuffer(
        payloads["dense_1_weight_transposed.bin"], dtype=np.int8
    ).reshape(FEATURES, FEATURES)
    _require(
        np.array_equal(
            transposed_direct,
            np.array([[weights[n, k] for n in range(FEATURES)]
                      for k in range(FEATURES)], dtype=np.int8),
        ),
        "transposed weight direction mismatch",
    )
    _require(
        not np.array_equal(transposed_direct, weights),
        "transposed weight equals original",
    )
    return payloads


def _build_manifest(reference, payloads, reference_bytes, license_bytes,
                    generator_commit: str) -> dict[str, Any]:
    quant = reference["quant"]
    s_input = _f32_from_bits(quant["input"]["scale_bits"])
    s_w = _f32_from_bits(quant["weight"]["scale_bits"])
    s_y = _f32_from_bits(quant["output"]["scale_bits"])
    _require(_shortest_f32_decimal(s_input) == quant["input"]["scale"],
             "manifest input scale decimal mismatch")
    _require(_shortest_f32_decimal(s_w) == quant["weight"]["scale"],
             "manifest weight scale decimal mismatch")
    _require(_shortest_f32_decimal(s_y) == quant["output"]["scale"],
             "manifest output scale decimal mismatch")

    real_multiplier = float(s_input) * float(s_w) / float(s_y)
    multiplier, shift = quantize_multiplier(real_multiplier)
    _require(multiplier == EXPECTED_MULTIPLIER, "manifest multiplier mismatch")
    _require(shift == EXPECTED_SHIFT, "manifest shift mismatch")
    _require(_f64_bits(real_multiplier) == quant["real_multiplier"]["bits"],
             "manifest real_multiplier bits mismatch")
    _require(
        _shortest_f64_decimal(real_multiplier)
        == quant["real_multiplier"]["decimal"],
        "manifest real_multiplier decimal mismatch",
    )
    f32_value = float(
        np.float32(np.float32(s_input) * np.float32(s_w) / np.float32(s_y))
    )
    f32_multiplier, f32_shift = quantize_multiplier(f32_value)
    _require(
        (f32_multiplier, f32_shift) == (FLOAT32_MULTIPLIER, FLOAT32_SHIFT),
        "manifest float32 counterexample mismatch",
    )

    weight_bytes = payloads["dense_1_weights.bin"]
    bias_bytes = payloads["dense_1_bias.bin"]
    input_bytes = payloads["dense_1_input_p16.bin"]
    output_bytes = payloads["dense_1_output_p16.bin"]

    artifacts = []
    for name in sorted(ARTIFACT_ROLES):
        data = (
            reference_bytes
            if name == "dense_1_reference.json"
            else license_bytes
            if name == "LICENSE.tflite-micro"
            else payloads[name]
        )
        artifacts.append(
            {
                "name": name,
                "path": name,
                "role": ARTIFACT_ROLES[name],
                "bytes": len(data),
                "sha256": _sha256(data),
            }
        )
    _require(len(artifacts) == 8, "artifact count mismatch")
    _require(
        [item["name"] for item in artifacts]
        == sorted(item["name"] for item in artifacts),
        "artifacts not sorted by name",
    )
    _require(
        MANIFEST_NAME not in ARTIFACT_ROLES
        and MANIFEST_HASH_NAME not in ARTIFACT_ROLES,
        "manifest leaked into artifacts[]",
    )

    manifest = {
        "schema": "v2-model-export/1",
        "source": {
            "repo": SOURCE_REPO,
            "commit": SOURCE_COMMIT,
            "model_path": SOURCE_MODEL_PATH,
            "model_sha256": EXPECTED_MODEL_SHA256,
            "model_bytes": EXPECTED_MODEL_BYTES,
            "license_id": LICENSE_ID,
            "license_path": SOURCE_LICENSE_PATH,
            "license_sha256": EXPECTED_LICENSE_SHA256,
            "training_script_sha256": TRAINING_SCRIPT_SHA256,
            "quantization_script_sha256": QUANTIZATION_SCRIPT_SHA256,
        },
        "layer": {
            "name": LAYER_NAME,
            "op": "FULLY_CONNECTED",
            "activation": "RELU",
            "input_features": FEATURES,
            "output_features": FEATURES,
            "tensor_ids": TENSOR_IDS,
        },
        "layout": {
            "activation": "row_major",
            "weight": "tflite_out_in",
            "output": "row_major",
            "tile_m": TILE,
            "tile_n": TILE,
            "tile_k": TILE,
            "transposed_weight_rule": "B[k][n]=W[n][k]",
        },
        "quant": {
            "input": {
                "scale_bits": quant["input"]["scale_bits"],
                "scale": quant["input"]["scale"],
                "zero_point": quant["input"]["zero_point"],
            },
            "weight": {
                "scale_bits": quant["weight"]["scale_bits"],
                "scale": quant["weight"]["scale"],
                "zero_point": quant["weight"]["zero_point"],
            },
            "output": {
                "scale_bits": quant["output"]["scale_bits"],
                "scale": quant["output"]["scale"],
                "zero_point": quant["output"]["zero_point"],
            },
            "bias": {
                "dtype": "int32",
                "scale_bits": quant["bias"]["scale_bits"],
                "scale": quant["bias"]["scale"],
                "zero_point": 0,
            },
            "real_multiplier": {
                "bits": quant["real_multiplier"]["bits"],
                "decimal": quant["real_multiplier"]["decimal"],
            },
            "quantized_multiplier": multiplier,
            "quantized_shift": shift,
            "float32_counterexample": {
                "quantized_multiplier": f32_multiplier,
                "quantized_shift": f32_shift,
                "rejected": True,
            },
        },
        "tensors": {
            "weight": {
                "shape": [FEATURES, FEATURES],
                "dtype": "int8",
                "bytes": len(weight_bytes),
                "sha256": _sha256(weight_bytes),
            },
            "bias": {
                "shape": [FEATURES],
                "dtype": "int32",
                "bytes": len(bias_bytes),
                "sha256": _sha256(bias_bytes),
            },
            "input_p16": {
                "shape": [FEATURES, FEATURES],
                "dtype": "int8",
                "bytes": len(input_bytes),
                "sha256": _sha256(input_bytes),
            },
            "output_p16": {
                "shape": [FEATURES, FEATURES],
                "dtype": "int8",
                "bytes": len(output_bytes),
                "sha256": _sha256(output_bytes),
            },
        },
        "batches": {"formal": 16, "smoke": 4, "fill": 1},
        "artifacts": artifacts,
        "generator": {
            "name": GENERATOR_NAME,
            "version": GENERATOR_VERSION,
            "commit": generator_commit,
            "python": PYTHON_VERSION,
            "numpy": PACKAGE_VERSIONS["numpy"],
            "litert": PACKAGE_VERSIONS["ai-edge-litert"],
        },
        "reference": {
            "tool": "ai-edge-litert",
            "version": PACKAGE_VERSIONS["ai-edge-litert"],
            "resolver": "BUILTIN_REF",
            "preserve_all_tensors": True,
            "raw_exact": True,
            "final_int8_bit_exact": True,
            "exact_rational_tolerance_lsb": 1,
        },
        "consumers": ["V2-T03-B", "V2-T04", "human-review"],
    }
    return manifest


def _write_package(output_dir: Path, payloads: dict[str, bytes],
                   manifest: dict[str, Any]) -> tuple[str, dict[str, str]]:
    if output_dir.exists():
        entries = list(output_dir.iterdir())
        _require(not entries, f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, data in payloads.items():
        (output_dir / name).write_bytes(data)

    manifest_bytes = canonical_json_bytes(manifest)
    (output_dir / MANIFEST_NAME).write_bytes(manifest_bytes)
    manifest_sha = _sha256(manifest_bytes)
    (output_dir / MANIFEST_HASH_NAME).write_text(
        f"{manifest_sha}  {MANIFEST_NAME}\n", encoding="utf-8", newline="\n"
    )
    members = {path.name for path in output_dir.iterdir()}
    _require(members == PACKAGE_MEMBERS,
             f"package members mismatch: {sorted(members)}")
    hashes = {
        path.name: _sha256(path.read_bytes())
        for path in sorted(output_dir.iterdir())
    }
    return manifest_sha, hashes


def build_package(model_path: Path, license_path: Path, output_dir: Path,
                  generator_commit: str) -> dict[str, Any]:
    model_path = Path(model_path)
    license_path = Path(license_path)
    license_bytes = _verify_file(
        license_path,
        EXPECTED_LICENSE_SHA256,
        EXPECTED_LICENSE_BYTES,
        "license",
    )
    reference, _interpreter = generate_reference(model_path, license_path)
    raw = _verify_file(
        model_path, EXPECTED_MODEL_SHA256, EXPECTED_MODEL_BYTES, "model"
    )
    layer = _extract_layer(raw)

    activation = np.asarray(reference["input"]["activation"]["rows"],
                            dtype=np.int8)
    payloads = _layer_payloads(
        layer,
        reference,
        reference["output"]["interpreter_output"]["rows"],
    )
    _require(
        payloads["dense_1_input_p16.bin"] == activation.tobytes(),
        "input payload mismatch",
    )
    reference_bytes = canonical_json_bytes(reference)
    payloads["dense_1_reference.json"] = reference_bytes
    payloads["LICENSE.tflite-micro"] = license_bytes
    payloads["SOURCE.tflite-micro"] = _source_text()
    _require(
        set(payloads) == set(ARTIFACT_ROLES),
        f"payload set mismatch: {sorted(payloads)}",
    )
    manifest = _build_manifest(
        reference, payloads, reference_bytes, license_bytes, generator_commit
    )
    manifest_sha, hashes = _write_package(output_dir, payloads, manifest)
    return {
        "output_dir": str(output_dir),
        "manifest_sha256": manifest_sha,
        "hashes": hashes,
    }


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export the fixed dense_1 layer from the verified offline cache "
            "into build/export (never downloads)."
        )
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=DEFAULT_CACHE_ROOT,
        help="verified fetch cache root (default: build/model_cache)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="empty output directory (default: build/export)",
    )
    parser.add_argument(
        "--generator-commit",
        default=None,
        help="40-hex generator commit (default: git rev-parse HEAD)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    if DEPENDENCY_ERROR is not None:
        print(
            "export_dense1: error exit=3 reason=missing dependency: "
            f"{DEPENDENCY_ERROR.name}",
            file=sys.stderr,
        )
        return 3
    try:
        args = _parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 3
    try:
        _check_environment()
        if args.generator_commit is not None:
            _require(
                bool(re.fullmatch(r"[0-9a-f]{40}", args.generator_commit)),
                f"generator commit is not 40 lowercase hex: "
                f"{args.generator_commit!r}",
            )
            generator_commit = args.generator_commit
        else:
            generator_commit = _git_head()
        model_path = (
            args.cache_root / "sha256" / EXPECTED_MODEL_SHA256
            / MODEL_CACHE_NAME
        )
        license_path = (
            args.cache_root / "sha256" / EXPECTED_LICENSE_SHA256
            / LICENSE_CACHE_NAME
        )
        summary = build_package(
            model_path, license_path, args.output_dir, generator_commit
        )
    except subprocess.TimeoutExpired as exc:
        print(f"export_dense1: error exit=2 reason={exc}", file=sys.stderr)
        return 2
    except ExportEnvironmentError as exc:
        print(f"export_dense1: error exit=3 reason={exc}", file=sys.stderr)
        return 3
    except ExportError as exc:
        print(f"export_dense1: error reason={exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"export_dense1: error exit=3 reason={exc}", file=sys.stderr)
        return 3
    print(
        f"export_dense1: package output_dir={summary['output_dir']} "
        f"members={len(summary['hashes'])} "
        f"manifest_sha256={summary['manifest_sha256']}"
    )
    for name in sorted(summary["hashes"]):
        print(f"export_dense1: file name={name} sha256={summary['hashes'][name]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
