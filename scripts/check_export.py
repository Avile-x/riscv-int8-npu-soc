#!/usr/bin/env python3
"""V2-T03-B independent export checker and complete gate.

Rebuilds the export package twice from the verified offline cache, compares
the bytes, validates the manifest/reference schema and numerical semantics
independently, observes the real Interpreter construction, runs the directed
rounding/saturation checks and compiles/executes the C++ WorkloadSpec
interface. Only a complete pass prints the single EXPORT_PASS marker.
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
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

THIRD_PARTY_IMPORTS = frozenset(
    {"numpy", "tflite", "flatbuffers", "ai_edge_litert"})
DEPENDENCY_ERROR = None

try:
    import numpy as np
    import export_dense1
except ModuleNotFoundError as exc:
    top_level = (exc.name or "").split(".", 1)[0]
    if top_level not in THIRD_PARTY_IMPORTS:
        raise
    DEPENDENCY_ERROR = exc
    np = None
    export_dense1 = None

from runner_common import prepare_build_dir, run_and_log

DEFAULT_CACHE_ROOT = ROOT / "build" / "model_cache"
DEFAULT_BUILD_ROOT = ROOT / "build" / "check_export"
DEFAULT_PACKAGE_DIR = ROOT / "build" / "export"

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

MODEL_SHA256 = "505ee4fae7fa46ab67bea4c08b4969eb3eb8b9114c50595ec4a29d9a27993202"
MODEL_BYTES = 2704
LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
LICENSE_BYTES = 11358
WEIGHT_SHA256 = "1b644026aa3934dd9e0787095dab1cebebb49212ddb0319e7c1d7c019fa0b519"
BIAS_SHA256 = "0ed31b751c65b6a5a8cf1b44d20a6f6017d156d9a06dd20f65d57e95fd138a02"
TRAINING_SCRIPT_SHA256 = (
    "4c5e4647103064b02e0c0cb62404ccfe9f60b5699c43753c5dda906da18673d6"
)
QUANTIZATION_SCRIPT_SHA256 = (
    "86bca396846927c5323c44007d2699322b4b95ae5323f41595c97701080043d6"
)

INPUT_SCALE_BITS = "3cc88a86"
INPUT_SCALE_TEXT = "0.024480116"
ACTIVATION_SCALE_BITS = "3c5a519f"
ACTIVATION_SCALE_TEXT = "0.013325124"
WEIGHT_SCALE_BITS = "3c327f7f"
WEIGHT_SCALE_TEXT = "0.010894655"
OUTPUT_SCALE_BITS = "3c514f5d"
OUTPUT_SCALE_TEXT = "0.012775269"
BIAS_SCALE_BITS = "3918397b"
BIAS_SCALE_TEXT = "0.00014517263"
REAL_MULTIPLIER_BITS = "3f8745c82ec12cbe"
REAL_MULTIPLIER_TEXT = "0.011363567282521077"

EXPECTED_MULTIPLIER = 1561796795
EXPECTED_SHIFT = -6
FLOAT32_MULTIPLIER = 1561796736
FLOAT32_SHIFT = -6
CONSERVATIVE_INT32_ACC_BOUND = 527343

EXPECTED_INPUT_ZERO_POINT = -128
EXPECTED_WEIGHT_ZERO_POINT = 0
EXPECTED_OUTPUT_ZERO_POINT = -128
EXPECTED_MODEL_INPUT_SCALE = 0.024480115622282028
EXPECTED_MODEL_INPUT_ZERO_POINT = -128
LOCKED_X_Q = [
    -128, -112, -96, -80, -64, -48, -32, -16,
    0, 16, 32, 48, 64, 81, 97, 113,
]
LOCKED_X = [
    "0", "0.39269908169872414", "0.7853981633974483",
    "1.1780972450961724", "1.5707963267948966", "1.9634954084936207",
    "2.356194490192345", "2.748893571891069", "3.141592653589793",
    "3.5342917352885173", "3.9269908169872414", "4.319689898685965",
    "4.71238898038469", "5.105088062083414", "5.497787143782138",
    "5.890486225480862",
]
TENSOR_IDS = {"input": 7, "weight": 4, "bias": 3, "output": 8}
FEATURES = 16
TILE = 4
M_TILES = 4
N_TILES = 4
K_TILES = 4
INT8_MIN, INT8_MAX = -128, 127
INT32_MAX = (1 << 31) - 1
PYTHON_VERSION = "3.14.4"
TOOL_VERSIONS = {
    "numpy": "2.5.4",
    "tflite": "2.18.0",
    "flatbuffers": "25.12.19",
    "ai-edge-litert": "2.3.0",
}
GENERATOR_NAME = "scripts/export_dense1.py"
GENERATOR_VERSION = "1.0.0"
PROBE_SCRIPT = "scripts/probe_model.py"
PROBE_COMMIT = "ef468d4accc9365f9500ca0138b6ffeab65acfe9"

MANIFEST_NAME = "dense_1_manifest.json"
MANIFEST_HASH_NAME = "manifest.sha256"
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
PACKAGE_MEMBERS = frozenset(ARTIFACT_ROLES) | {MANIFEST_NAME, MANIFEST_HASH_NAME}
SOURCE_NOTICE = "仅本地获取/导出，不构成再分发授权"

HEX32 = re.compile(r"^[0-9a-f]{8}$")
HEX64 = re.compile(r"^[0-9a-f]{16}$")
HEX256 = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
UNIT_MARKER = "WORKLOAD_SPEC_TESTS_PASS"
UNIT_MARKER_RE = re.compile(
    r"WORKLOAD_SPEC_TESTS_PASS tests=(\d+) guard_sum=(-?\d+)")
DRIVER_MARKER = "CXX_DRIVER_PASS"
DRIVER_MARKER_RE = re.compile(
    r"CXX_DRIVER_PASS cases=(\d+) guard_sum=(-?\d+)")


class CheckFailure(RuntimeError):
    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code = code
        self.detail = detail


class EnvironmentFailure(CheckFailure):
    pass


_MISSING = object()


class PackageData:
    def __init__(self, directory: Path, manifest: dict[str, Any],
                 reference: dict[str, Any], manifest_bytes: bytes,
                 reference_bytes: bytes, payloads: dict[str, bytes]) -> None:
        self.directory = directory
        self.manifest = manifest
        self.reference = reference
        self.manifest_bytes = manifest_bytes
        self.reference_bytes = reference_bytes
        self.payloads = payloads


def _fail(code: str, detail: str) -> None:
    raise CheckFailure(code, detail)


def _require(condition: bool, code: str, detail: str) -> None:
    if not condition:
        _fail(code, detail)


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_str(value: Any) -> bool:
    return type(value) is str


def _is_bool(value: Any) -> bool:
    return type(value) is bool


def _is_list(value: Any) -> bool:
    return type(value) is list


def _is_dict(value: Any) -> bool:
    return type(value) is dict


def _keys(value: Any, expected: set[str], label: str) -> None:
    _require(_is_dict(value), "SCHEMA_REJECT", f"{label} is not an object")
    actual = set(value)
    _require(actual == expected, "SCHEMA_REJECT",
             f"{label} keys {sorted(actual)} != {sorted(expected)}")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _f32_bits(value: float) -> str:
    return struct.pack(">f", value).hex()


def _f64_bits(value: float) -> str:
    return struct.pack(">d", value).hex()


def _f32_from_bits(bits: str) -> float:
    _require(bool(HEX32.fullmatch(bits)), "FORMAT_REJECT",
             f"bad float32 bits {bits!r}")
    return struct.unpack(">f", bytes.fromhex(bits))[0]


def _expand_decimal(text: str) -> str:
    if "e" not in text.lower():
        return text
    from decimal import Decimal

    return format(Decimal(text), "f")


def _strip_zeros(text: str) -> str:
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _shortest_f32(value: float) -> str:
    target = struct.pack("<f", value)
    for digits in range(1, 10):
        text = _strip_zeros(_expand_decimal(format(value, f".{digits}g")))
        if struct.pack("<f", float(text)) == target:
            return text
    _fail("FORMAT_REJECT", f"no shortest float32 decimal for {value!r}")
    raise AssertionError("unreachable")


def _shortest_f64(value: float) -> str:
    if value == 0.0:
        return "0"
    for digits in range(1, 18):
        text = _strip_zeros(_expand_decimal(format(value, f".{digits}g")))
        if float(text) == value:
            return text
    _fail("FORMAT_REJECT", f"no shortest float64 decimal for {value!r}")
    raise AssertionError("unreachable")


def _require_shortest_f32(bits: str, text: Any, label: str) -> float:
    _require(_is_str(text), "SCHEMA_REJECT", f"{label}.scale is not a string")
    value = _f32_from_bits(bits)
    _require(text == _shortest_f32(value), "FORMAT_REJECT",
             f"{label}.scale {text!r} is not shortest round-trip")
    _require(_f32_bits(float(text)) == bits, "FORMAT_REJECT",
             f"{label}.scale {text!r} does not round-trip to {bits}")
    return value


def _require_shortest_f64(bits: str, text: Any, label: str) -> float:
    _require(_is_str(text), "SCHEMA_REJECT", f"{label}.decimal is not a string")
    _require(bool(HEX64.fullmatch(bits)), "FORMAT_REJECT",
             f"{label}.bits is not 16 lowercase hex")
    value = struct.unpack(">d", bytes.fromhex(bits))[0]
    _require(text == _shortest_f64(value), "FORMAT_REJECT",
             f"{label}.decimal {text!r} is not shortest round-trip")
    _require(_f64_bits(float(text)) == bits, "FORMAT_REJECT",
             f"{label}.decimal {text!r} does not round-trip to {bits}")
    return value


def _no_floats(value: Any, path: str = "$") -> None:
    if type(value) is float:
        _fail("FORMAT_REJECT", f"non-string float at {path}")
    if type(value) is dict:
        for key, item in value.items():
            _require(_is_str(key), "FORMAT_REJECT", f"non-string key at {path}")
            _no_floats(item, f"{path}.{key}")
    elif type(value) is list:
        for index, item in enumerate(value):
            _no_floats(item, f"{path}[{index}]")


def canonical_bytes(value: Any) -> bytes:
    _no_floats(value)
    text = json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _fail("SCHEMA_REJECT", f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(text: str):
    _fail("FORMAT_REJECT", f"non-finite JSON number: {text}")


def load_strict_json(data: bytes, label: str) -> dict[str, Any]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CheckFailure("FORMAT_REJECT",
                           f"{label} is not UTF-8: {exc}") from exc
    _require(not text.startswith("\ufeff"), "FORMAT_REJECT",
             f"{label} has a BOM")
    try:
        value = json.loads(text, object_pairs_hook=_reject_duplicate_keys,
                           parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        _fail("FORMAT_REJECT", f"{label} is not valid JSON: {exc}")
    _require(_is_dict(value), "SCHEMA_REJECT", f"{label} is not an object")
    return value


def _require_uint(value: Any, label: str, maximum: int = INT32_MAX) -> int:
    _require(_is_int(value), "SCHEMA_REJECT", f"{label} is not an integer")
    _require(0 <= value <= maximum, "SCHEMA_REJECT",
             f"{label} out of range: {value}")
    return value


def _require_int_range(value: Any, low: int, high: int, label: str) -> int:
    _require(_is_int(value), "SCHEMA_REJECT", f"{label} is not an integer")
    _require(low <= value <= high, "SCHEMA_REJECT",
             f"{label} out of range: {value}")
    return value


def _require_fixed_int(value: Any, expected: int, code: str,
                       label: str) -> int:
    _require(_is_int(value), "SCHEMA_REJECT", f"{label} is not an integer")
    _require(value == expected, code, f"{label} != {expected}: {value!r}")
    return value


def _require_fixed_int_list(value: Any, expected: list[int], code: str,
                            label: str) -> list[int]:
    _require(_is_list(value) and len(value) == len(expected), code,
             f"{label} shape != {expected}: {value!r}")
    for index, (item, want) in enumerate(zip(value, expected)):
        _require(_is_int(item), "SCHEMA_REJECT",
                 f"{label}[{index}] is not an integer")
        _require(item == want, code,
                 f"{label}[{index}] != {want}: {item!r}")
    return value


def _expected_source_text() -> bytes:
    lines = [
        f"repo={SOURCE_REPO}",
        f"commit={SOURCE_COMMIT}",
        f"model_path={SOURCE_MODEL_PATH}",
        f"model_sha256={MODEL_SHA256}",
        f"model_bytes={MODEL_BYTES}",
        f"license_id={LICENSE_ID}",
        f"license_sha256={LICENSE_SHA256}",
        f"model_url={MODEL_URL}",
        f"license_url={LICENSE_URL}",
        f"notice={SOURCE_NOTICE}",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _round_half_away(value: float) -> int:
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


def _quantize_multiplier(real_multiplier: float) -> tuple[int, int]:
    _require(math.isfinite(real_multiplier) and real_multiplier > 0.0,
             "MULTIPLIER_REJECT",
             f"real multiplier invalid: {real_multiplier!r}")
    fraction, exponent = math.frexp(real_multiplier)
    q_fixed = _round_half_away(fraction * (1 << 31))
    if q_fixed == (1 << 31):
        q_fixed //= 2
        exponent += 1
    _require(0 <= q_fixed <= (1 << 31) - 1, "MULTIPLIER_REJECT",
             f"multiplier out of range: {q_fixed}")
    _require(-31 <= exponent <= 30, "MULTIPLIER_REJECT",
             f"shift out of range: {exponent}")
    return q_fixed, exponent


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


def _multiply_by_quantized_multiplier(value: int, multiplier: int,
                                      shift: int) -> int:
    left_shift = shift if shift > 0 else 0
    right_shift = 0 if shift > 0 else -shift
    return _rounding_divide_by_pot(
        _saturating_rounding_doubling_high_mul(
            value * (1 << left_shift), multiplier
        ),
        right_shift,
    )


def _check_environment() -> dict[str, str]:
    current = ".".join(str(part) for part in sys.version_info[:3])
    if current != PYTHON_VERSION:
        raise EnvironmentFailure(
            "ENVIRONMENT_REJECT",
            f"python {current} != {PYTHON_VERSION}",
        )
    versions = {"python": current}
    for package, expected in TOOL_VERSIONS.items():
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise EnvironmentFailure(
                "ENVIRONMENT_REJECT", f"missing package {package}"
            ) from exc
        if version != expected:
            raise EnvironmentFailure(
                "ENVIRONMENT_REJECT",
                f"{package} {version} != {expected}",
            )
        versions[package] = version
    return versions


def _verify_file(path: Path, sha: str, size: int, code: str,
                 label: str) -> bytes:
    if not path.is_file():
        raise EnvironmentFailure(code, f"{label} missing: {path}")
    data = path.read_bytes()
    _require(len(data) == size, code,
             f"{label} size {len(data)} != {size}")
    _require(_sha256(data) == sha, code,
             f"{label} sha256 {_sha256(data)} != {sha}")
    return data


def _cache_paths(cache_root: Path) -> tuple[Path, Path]:
    model = cache_root / "sha256" / MODEL_SHA256 / MODEL_CACHE_NAME
    license_path = cache_root / "sha256" / LICENSE_SHA256 / LICENSE_CACHE_NAME
    return model, license_path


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
        raise EnvironmentFailure(
            "ENVIRONMENT_REJECT", f"cannot read git HEAD: {exc}"
        ) from exc
    commit = completed.stdout.strip()
    if not COMMIT_RE.fullmatch(commit):
        raise EnvironmentFailure(
            "ENVIRONMENT_REJECT", f"git HEAD is not 40 lowercase hex: {commit}"
        )
    return commit


def _compare_packages(first: Path, second: Path) -> dict[str, str]:
    names_first = {path.name for path in first.iterdir()}
    names_second = {path.name for path in second.iterdir()}
    _require(names_first == PACKAGE_MEMBERS, "PACKAGE_REJECT",
             f"{first} members {sorted(names_first)}")
    _require(names_second == PACKAGE_MEMBERS, "PACKAGE_REJECT",
             f"{second} members {sorted(names_second)}")
    hashes = {}
    for name in sorted(PACKAGE_MEMBERS):
        data_first = (first / name).read_bytes()
        data_second = (second / name).read_bytes()
        _require(data_first == data_second, "DETERMINISM_REJECT",
                 f"byte mismatch: {name}")
        hashes[name] = _sha256(data_first)
    _require((first / MANIFEST_HASH_NAME).read_text(encoding="utf-8")
             == (second / MANIFEST_HASH_NAME).read_text(encoding="utf-8"),
             "DETERMINISM_REJECT", "manifest.sha256 text mismatch")
    return hashes


def _check_manifest_shape(manifest: dict[str, Any]) -> None:
    _keys(manifest, {
        "schema", "source", "layer", "layout", "quant", "tensors",
        "batches", "artifacts", "generator", "reference", "consumers",
    }, "manifest")
    _require(manifest["schema"] == "v2-model-export/1", "SCHEMA_REJECT",
             f"manifest.schema {manifest['schema']!r}")

    source = manifest["source"]
    _keys(source, {
        "repo", "commit", "model_path", "model_sha256", "model_bytes",
        "license_id", "license_path", "license_sha256",
        "training_script_sha256", "quantization_script_sha256",
    }, "source")
    _require(source["repo"] == SOURCE_REPO, "SOURCE_REJECT", "repo")
    _require(_is_str(source["commit"]) and COMMIT_RE.fullmatch(
        source["commit"]), "SOURCE_REJECT", "commit format")
    _require(source["commit"] == SOURCE_COMMIT, "SOURCE_REJECT",
             "commit != fixed commit")
    path = source["model_path"]
    _require(_is_str(path), "SOURCE_REJECT", "model_path type")
    _require(path == SOURCE_MODEL_PATH, "SOURCE_REJECT", "model_path")
    _require(not path.startswith("/") and ".." not in path.split("/"),
             "SOURCE_REJECT", "model_path absolute/..")
    _require(source["model_sha256"] == MODEL_SHA256, "SOURCE_REJECT",
             "model_sha256")
    _require(_is_int(source["model_bytes"])
             and source["model_bytes"] == MODEL_BYTES, "SOURCE_REJECT",
             "model_bytes")
    _require(source["license_id"] == LICENSE_ID, "SOURCE_REJECT", "license_id")
    _require(source["license_path"] == SOURCE_LICENSE_PATH, "SOURCE_REJECT",
             "license_path")
    _require(source["license_sha256"] == LICENSE_SHA256, "SOURCE_REJECT",
             "license_sha256")
    _require(source["training_script_sha256"] == TRAINING_SCRIPT_SHA256,
             "SOURCE_REJECT", "training_script_sha256")
    _require(source["quantization_script_sha256"] == QUANTIZATION_SCRIPT_SHA256,
             "SOURCE_REJECT", "quantization_script_sha256")

    layer = manifest["layer"]
    _keys(layer, {"name", "op", "activation", "input_features",
                  "output_features", "tensor_ids"}, "layer")
    _require(layer["name"] == "sequential/dense_1", "LAYER_REJECT", "name")
    _require(layer["op"] == "FULLY_CONNECTED", "LAYER_REJECT", "op")
    _require(layer["activation"] == "RELU", "LAYER_REJECT", "activation")
    _require_fixed_int(layer["input_features"], FEATURES, "LAYER_REJECT",
                       "layer.input_features")
    _require_fixed_int(layer["output_features"], FEATURES, "LAYER_REJECT",
                       "layer.output_features")
    ids = layer["tensor_ids"]
    _keys(ids, {"input", "weight", "bias", "output"}, "layer.tensor_ids")
    for name, expected in TENSOR_IDS.items():
        _require(_is_int(ids[name]) and ids[name] == expected, "LAYER_REJECT",
                 f"tensor_ids.{name}")

    layout = manifest["layout"]
    _keys(layout, {"activation", "weight", "output", "tile_m", "tile_n",
                   "tile_k", "transposed_weight_rule"}, "layout")
    _require(layout["activation"] == "row_major", "LAYOUT_REJECT",
             "activation")
    _require(layout["weight"] == "tflite_out_in", "LAYOUT_REJECT", "weight")
    _require(layout["output"] == "row_major", "LAYOUT_REJECT", "output")
    for name in ("tile_m", "tile_n", "tile_k"):
        _require_fixed_int(layout[name], TILE, "LAYOUT_REJECT",
                           f"layout.{name}")
    _require(layout["transposed_weight_rule"] == "B[k][n]=W[n][k]",
             "LAYOUT_REJECT", "transposed_weight_rule")

    quant = manifest["quant"]
    _keys(quant, {"input", "weight", "output", "bias", "real_multiplier",
                  "quantized_multiplier", "quantized_shift",
                  "float32_counterexample"}, "quant")
    scale_groups = {
        "input": (ACTIVATION_SCALE_BITS, ACTIVATION_SCALE_TEXT,
                  EXPECTED_INPUT_ZERO_POINT),
        "weight": (WEIGHT_SCALE_BITS, WEIGHT_SCALE_TEXT,
                   EXPECTED_WEIGHT_ZERO_POINT),
        "output": (OUTPUT_SCALE_BITS, OUTPUT_SCALE_TEXT,
                   EXPECTED_OUTPUT_ZERO_POINT),
    }
    for name, (bits, text, zero_point) in scale_groups.items():
        entry = quant[name]
        _keys(entry, {"scale_bits", "scale", "zero_point"}, f"quant.{name}")
        _require(entry["scale_bits"] == bits, "QUANT_REJECT",
                 f"{name}.scale_bits")
        _require_shortest_f32(bits, entry["scale"], f"quant.{name}")
        _require(entry["scale"] == text, "QUANT_REJECT", f"{name}.scale")
        _require_fixed_int(entry["zero_point"], zero_point, "QUANT_REJECT",
                           f"{name}.zero_point")
    bias_entry = quant["bias"]
    _keys(bias_entry, {"dtype", "scale_bits", "scale", "zero_point"},
          "quant.bias")
    _require(bias_entry["dtype"] == "int32", "QUANT_REJECT", "bias.dtype")
    _require(bias_entry["scale_bits"] == BIAS_SCALE_BITS, "QUANT_REJECT",
             "bias.scale_bits")
    _require_shortest_f32(BIAS_SCALE_BITS, bias_entry["scale"], "quant.bias")
    _require(bias_entry["scale"] == BIAS_SCALE_TEXT, "QUANT_REJECT",
             "bias.scale")
    _require_fixed_int(bias_entry["zero_point"], 0, "QUANT_REJECT",
                       "bias.zero_point")

    real = quant["real_multiplier"]
    _keys(real, {"bits", "decimal"}, "quant.real_multiplier")
    _require(real["bits"] == REAL_MULTIPLIER_BITS, "QUANT_REJECT",
             "real_multiplier.bits")
    _require_shortest_f64(REAL_MULTIPLIER_BITS, real["decimal"],
                          "quant.real_multiplier")
    _require(real["decimal"] == REAL_MULTIPLIER_TEXT, "QUANT_REJECT",
             "real_multiplier.decimal")

    input_scale = _f32_from_bits(ACTIVATION_SCALE_BITS)
    weight_scale = _f32_from_bits(WEIGHT_SCALE_BITS)
    output_scale = _f32_from_bits(OUTPUT_SCALE_BITS)
    recomputed = (float(input_scale) * float(weight_scale)
                  / float(output_scale))
    _require(_f64_bits(recomputed) == REAL_MULTIPLIER_BITS,
             "MULTIPLIER_REJECT", "double real_multiplier bits")
    multiplier, shift = _quantize_multiplier(recomputed)
    _require(multiplier == EXPECTED_MULTIPLIER, "MULTIPLIER_REJECT",
             f"multiplier {multiplier}")
    _require(shift == EXPECTED_SHIFT, "MULTIPLIER_REJECT",
             f"shift {shift}")
    _require(_is_int(quant["quantized_multiplier"])
             and quant["quantized_multiplier"] == multiplier,
             "MULTIPLIER_REJECT", "quantized_multiplier field")
    _require(_is_int(quant["quantized_shift"])
             and quant["quantized_shift"] == shift,
             "MULTIPLIER_REJECT", "quantized_shift field")

    f32_value = float(
        np.float32(np.float32(input_scale) * np.float32(weight_scale)
                   / np.float32(output_scale))
    )
    f32_multiplier, f32_shift = _quantize_multiplier(f32_value)
    _require((f32_multiplier, f32_shift) == (FLOAT32_MULTIPLIER,
                                             FLOAT32_SHIFT),
             "MULTIPLIER_REJECT", "float32 counterexample")
    counter = quant["float32_counterexample"]
    _keys(counter, {"quantized_multiplier", "quantized_shift", "rejected"},
          "quant.float32_counterexample")
    _require_fixed_int(counter["quantized_multiplier"], FLOAT32_MULTIPLIER,
                       "MULTIPLIER_REJECT", "float32 multiplier field")
    _require_fixed_int(counter["quantized_shift"], FLOAT32_SHIFT,
                       "MULTIPLIER_REJECT", "float32 shift field")
    _require(counter["rejected"] is True, "MULTIPLIER_REJECT",
             "float32 rejected flag")
    _require(FLOAT32_MULTIPLIER != EXPECTED_MULTIPLIER,
             "MULTIPLIER_REJECT", "counterexample equals normative")

    tensors = manifest["tensors"]
    _keys(tensors, {"weight", "bias", "input_p16", "output_p16"}, "tensors")
    for name, shape, dtype, size in (
        ("weight", [FEATURES, FEATURES], "int8", 256),
        ("bias", [FEATURES], "int32", 64),
        ("input_p16", [FEATURES, FEATURES], "int8", 256),
        ("output_p16", [FEATURES, FEATURES], "int8", 256),
    ):
        entry = tensors[name]
        _keys(entry, {"shape", "dtype", "bytes", "sha256"}, f"tensors.{name}")
        _require_fixed_int_list(entry["shape"], shape, "TENSOR_REJECT",
                                f"{name}.shape")
        _require(entry["dtype"] == dtype, "TENSOR_REJECT", f"{name}.dtype")
        _require(_is_int(entry["bytes"]) and entry["bytes"] == size,
                 "TENSOR_REJECT", f"{name}.bytes")
        _require(_is_str(entry["sha256"])
                 and bool(HEX256.fullmatch(entry["sha256"])),
                 "TENSOR_REJECT", f"{name}.sha256 format")
    _require(tensors["weight"]["sha256"] == WEIGHT_SHA256, "TENSOR_REJECT",
             "weight sha256")
    _require(tensors["bias"]["sha256"] == BIAS_SHA256, "TENSOR_REJECT",
             "bias sha256")

    batches = manifest["batches"]
    _keys(batches, {"formal", "smoke", "fill"}, "batches")
    for name, expected in (("formal", 16), ("smoke", 4), ("fill", 1)):
        _require_fixed_int(batches[name], expected, "BATCH_REJECT",
                           f"batches.{name}")

    artifacts = manifest["artifacts"]
    _require(_is_list(artifacts), "ARTIFACT_REJECT", "artifacts is not a list")
    _require(len(artifacts) == 8, "ARTIFACT_REJECT",
             f"artifact count {len(artifacts)}")
    names = []
    for index, item in enumerate(artifacts):
        _keys(item, {"name", "path", "role", "bytes", "sha256"},
              f"artifacts[{index}]")
        for field in ("name", "path", "role", "sha256"):
            _require(_is_str(item[field]), "ARTIFACT_REJECT",
                     f"artifacts[{index}].{field} type")
        _require(_is_int(item["bytes"]) and item["bytes"] >= 0,
                 "ARTIFACT_REJECT", f"artifacts[{index}].bytes")
        _require(bool(HEX256.fullmatch(item["sha256"])), "ARTIFACT_REJECT",
                 f"artifacts[{index}].sha256 format")
        names.append(item["name"])
    _require(names == sorted(names), "ARTIFACT_REJECT", "artifacts not sorted")
    _require(len(names) == len(set(names)), "ARTIFACT_REJECT",
             "duplicate artifact names")
    _require(set(names) == set(ARTIFACT_ROLES), "ARTIFACT_REJECT",
             "artifact names != 8 payloads")
    _require(MANIFEST_NAME not in names and MANIFEST_HASH_NAME not in names,
             "ARTIFACT_REJECT", "manifest hash self-reference")
    for item in artifacts:
        _require(item["path"] == item["name"], "ARTIFACT_REJECT",
                 f"{item['name']}.path")
        _require(item["role"] == ARTIFACT_ROLES[item["name"]],
                 "ARTIFACT_REJECT", f"{item['name']}.role")

    generator = manifest["generator"]
    _keys(generator, {"name", "version", "commit", "python", "numpy",
                      "litert"}, "generator")
    _require(generator["name"] == GENERATOR_NAME, "GENERATOR_REJECT", "name")
    _require(generator["version"] == GENERATOR_VERSION, "GENERATOR_REJECT",
             "version")
    _require(_is_str(generator["commit"])
             and bool(COMMIT_RE.fullmatch(generator["commit"])),
             "GENERATOR_REJECT", "commit format")
    _require(generator["python"] == PYTHON_VERSION, "GENERATOR_REJECT",
             "python")
    _require(generator["numpy"] == TOOL_VERSIONS["numpy"], "GENERATOR_REJECT",
             "numpy")
    _require(generator["litert"] == TOOL_VERSIONS["ai-edge-litert"],
             "GENERATOR_REJECT", "litert")

    reference = manifest["reference"]
    _keys(reference, {"tool", "version", "resolver", "preserve_all_tensors",
                      "raw_exact", "final_int8_bit_exact",
                      "exact_rational_tolerance_lsb"}, "reference")
    _require(reference["tool"] == "ai-edge-litert", "REFERENCE_REJECT", "tool")
    _require(reference["version"] == TOOL_VERSIONS["ai-edge-litert"],
             "REFERENCE_REJECT", "version")
    _require(reference["resolver"] == "BUILTIN_REF", "REFERENCE_REJECT",
             "resolver self-report")
    _require(reference["preserve_all_tensors"] is True, "REFERENCE_REJECT",
             "preserve self-report")
    _require(reference["raw_exact"] is True, "REFERENCE_REJECT", "raw_exact")
    _require(reference["final_int8_bit_exact"] is True, "REFERENCE_REJECT",
             "final_int8_bit_exact")
    _require(_is_int(reference["exact_rational_tolerance_lsb"])
             and 0 <= reference["exact_rational_tolerance_lsb"] <= 1,
             "REFERENCE_REJECT", "exact_rational_tolerance_lsb")

    consumers = manifest["consumers"]
    _require(_is_list(consumers)
             and consumers == ["V2-T03-B", "V2-T04", "human-review"],
             "CONSUMER_REJECT", "consumers")


def _check_reference_shape(reference: dict[str, Any]) -> None:
    _keys(reference, {"schema", "layer", "input", "quant", "output", "checks",
                      "toolchain"}, "reference")
    _require(reference["schema"] == "v2-reference/1", "SCHEMA_REJECT",
             "reference.schema")
    layer = reference["layer"]
    _keys(layer, {"name", "input_features", "output_features"},
          "reference.layer")
    _require(layer["name"] == "sequential/dense_1", "LAYER_REJECT", "name")
    _require_fixed_int(layer["input_features"], FEATURES, "LAYER_REJECT",
                       "layer.input_features")
    _require_fixed_int(layer["output_features"], FEATURES, "LAYER_REJECT",
                       "layer.output_features")

    inp = reference["input"]
    _keys(inp, {"model_input", "x", "x_q", "activation"}, "reference.input")
    model_input = inp["model_input"]
    _keys(model_input, {"scale_bits", "scale", "zero_point", "dtype"},
          "reference.input.model_input")
    _require(model_input["scale_bits"] == INPUT_SCALE_BITS,
             "QUANT_REJECT", "model_input.scale_bits")
    _require_shortest_f32(INPUT_SCALE_BITS, model_input["scale"],
                          "model_input")
    _require(model_input["scale"] == INPUT_SCALE_TEXT, "QUANT_REJECT",
             "model_input.scale")
    _require_fixed_int(model_input["zero_point"],
                       EXPECTED_MODEL_INPUT_ZERO_POINT, "QUANT_REJECT",
                       "model_input.zero_point")
    _require(model_input["dtype"] == "int8", "QUANT_REJECT",
             "model_input.dtype")
    x = inp["x"]
    _require(_is_list(x) and len(x) == FEATURES, "REFERENCE_REJECT", "x length")
    for index, text in enumerate(x):
        _require(_is_str(text), "REFERENCE_REJECT", f"x[{index}] type")
        _require(text == _shortest_f64(
            float(text)), "FORMAT_REJECT", f"x[{index}] not shortest")
    _require(x == LOCKED_X, "REFERENCE_REJECT", "x sequence")
    x_q = inp["x_q"]
    _require(_is_list(x_q) and len(x_q) == FEATURES, "REFERENCE_REJECT",
             "x_q length")
    for index, value in enumerate(x_q):
        _require_int_range(value, -128, 127, f"x_q[{index}]")
    _require(x_q == LOCKED_X_Q, "REFERENCE_REJECT", "x_q locked vector")
    activation = inp["activation"]
    _keys(activation, {"shape", "dtype", "rows"}, "reference.input.activation")
    _require_fixed_int_list(activation["shape"], [FEATURES, FEATURES],
                            "REFERENCE_REJECT", "activation.shape")
    _require(activation["dtype"] == "int8", "REFERENCE_REJECT",
             "activation.dtype")
    _check_rows(activation["rows"], -128, 127, "activation.rows")

    quant = reference["quant"]
    _keys(quant, {"input", "weight", "output", "bias", "real_multiplier"},
          "reference.quant")
    for name, bits, text, zero_point, dtype in (
        ("input", ACTIVATION_SCALE_BITS, ACTIVATION_SCALE_TEXT,
         EXPECTED_INPUT_ZERO_POINT, "int8"),
        ("weight", WEIGHT_SCALE_BITS, WEIGHT_SCALE_TEXT,
         EXPECTED_WEIGHT_ZERO_POINT, "int8"),
        ("output", OUTPUT_SCALE_BITS, OUTPUT_SCALE_TEXT,
         EXPECTED_OUTPUT_ZERO_POINT, "int8"),
        ("bias", BIAS_SCALE_BITS, BIAS_SCALE_TEXT, 0, "int32"),
    ):
        entry = quant[name]
        _keys(entry, {"scale_bits", "scale", "zero_point", "dtype"},
              f"reference.quant.{name}")
        _require(entry["scale_bits"] == bits, "QUANT_REJECT",
                 f"{name}.scale_bits")
        _require_shortest_f32(bits, entry["scale"], f"reference.quant.{name}")
        _require(entry["scale"] == text, "QUANT_REJECT", f"{name}.scale")
        _require_fixed_int(entry["zero_point"], zero_point, "QUANT_REJECT",
                           f"{name}.zero_point")
        _require(entry["dtype"] == dtype, "QUANT_REJECT", f"{name}.dtype")
    real = quant["real_multiplier"]
    _keys(real, {"bits", "decimal", "quantized_multiplier",
                 "quantized_shift"}, "reference.quant.real_multiplier")
    _require(real["bits"] == REAL_MULTIPLIER_BITS, "QUANT_REJECT",
             "real_multiplier.bits")
    _require_shortest_f64(REAL_MULTIPLIER_BITS, real["decimal"],
                          "reference.quant.real_multiplier")
    _require(real["decimal"] == REAL_MULTIPLIER_TEXT, "QUANT_REJECT",
             "real_multiplier.decimal")
    _require_fixed_int(real["quantized_multiplier"], EXPECTED_MULTIPLIER,
                       "MULTIPLIER_REJECT",
                       "real_multiplier.quantized_multiplier")
    _require_fixed_int(real["quantized_shift"], EXPECTED_SHIFT,
                       "MULTIPLIER_REJECT",
                       "real_multiplier.quantized_shift")

    output = reference["output"]
    _keys(output, {"raw_accum", "corrected_accum", "biased_accum",
                   "exact_rational_output", "reference_output",
                   "interpreter_output"}, "reference.output")
    for name, low, high, dtype in (
        ("raw_accum", -(1 << 31), INT32_MAX, "int32"),
        ("corrected_accum", -(1 << 31), INT32_MAX, "int32"),
        ("biased_accum", -(1 << 31), INT32_MAX, "int32"),
        ("exact_rational_output", -128, 127, "int8"),
        ("reference_output", -128, 127, "int8"),
        ("interpreter_output", -128, 127, "int8"),
    ):
        entry = output[name]
        _keys(entry, {"shape", "dtype", "rows"}, f"reference.output.{name}")
        _require_fixed_int_list(entry["shape"], [FEATURES, FEATURES],
                                "REFERENCE_REJECT", f"{name}.shape")
        _require(entry["dtype"] == dtype, "REFERENCE_REJECT",
                 f"{name}.dtype")
        _check_rows(entry["rows"], low, high, f"{name}.rows")

    checks = reference["checks"]
    _keys(checks, {
        "output_mismatch_reference_vs_interpreter",
        "exact_rational_vs_interpreter_mismatch",
        "exact_rational_vs_reference_mismatch", "job_count",
        "reconstruction_mismatch", "bias_once_matches",
        "bias_per_tile_mismatch", "transposed_weight_diff_count",
    }, "reference.checks")
    expected_checks = {
        "output_mismatch_reference_vs_interpreter": 0,
        "exact_rational_vs_interpreter_mismatch": 0,
        "exact_rational_vs_reference_mismatch": 0,
        "job_count": 64,
        "reconstruction_mismatch": 0,
        "bias_once_matches": 256,
        "bias_per_tile_mismatch": 224,
        "transposed_weight_diff_count": 16,
    }
    for name, expected in expected_checks.items():
        _require(_is_int(checks[name]) and checks[name] == expected,
                 "REFERENCE_REJECT", f"checks.{name}")

    toolchain = reference["toolchain"]
    _keys(toolchain, {"python", "numpy", "tflite", "flatbuffers",
                      "ai_edge_litert", "interpreter", "probe_script",
                      "probe_commit"}, "reference.toolchain")
    _require(toolchain["python"] == PYTHON_VERSION, "TOOLCHAIN_REJECT",
             "python")
    _require(toolchain["numpy"] == TOOL_VERSIONS["numpy"], "TOOLCHAIN_REJECT",
             "numpy")
    _require(toolchain["tflite"] == TOOL_VERSIONS["tflite"],
             "TOOLCHAIN_REJECT", "tflite")
    _require(toolchain["flatbuffers"] == TOOL_VERSIONS["flatbuffers"],
             "TOOLCHAIN_REJECT", "flatbuffers")
    _require(toolchain["ai_edge_litert"] == TOOL_VERSIONS["ai-edge-litert"],
             "TOOLCHAIN_REJECT", "ai_edge_litert")
    interpreter = toolchain["interpreter"]
    _keys(interpreter, {"op_resolver", "preserve_all_tensors"},
          "reference.toolchain.interpreter")
    _require(interpreter["op_resolver"] == "BUILTIN_REF",
             "TOOLCHAIN_REJECT", "interpreter.op_resolver self-report")
    _require(interpreter["preserve_all_tensors"] is True,
             "TOOLCHAIN_REJECT", "interpreter.preserve self-report")
    _require(toolchain["probe_script"] == PROBE_SCRIPT, "TOOLCHAIN_REJECT",
             "probe_script")
    _require(toolchain["probe_commit"] == PROBE_COMMIT, "TOOLCHAIN_REJECT",
             "probe_commit")


def _check_rows(rows: Any, low: int, high: int, label: str) -> None:
    _require(_is_list(rows) and len(rows) == FEATURES, "REFERENCE_REJECT",
             f"{label} row count")
    for row_index, row in enumerate(rows):
        _require(_is_list(row) and len(row) == FEATURES, "REFERENCE_REJECT",
                 f"{label}[{row_index}] length")
        for col_index, value in enumerate(row):
            _require_int_range(value, low, high,
                               f"{label}[{row_index}][{col_index}]")


def _verify_manifest_files(package_dir: Path,
                           manifest: dict[str, Any],
                           manifest_bytes: bytes,
                           reference_bytes: bytes) -> dict[str, bytes]:
    manifest_sha = _sha256(manifest_bytes)
    hash_text = (package_dir / MANIFEST_HASH_NAME).read_text(encoding="utf-8")
    _require(bool(re.fullmatch(r"[0-9a-f]{64}  dense_1_manifest\.json\n",
                               hash_text)), "MANIFEST_REJECT",
             "manifest.sha256 format")
    _require(hash_text == f"{manifest_sha}  {MANIFEST_NAME}\n",
             "MANIFEST_REJECT", "manifest.sha256 value")
    _require(canonical_bytes(manifest) == manifest_bytes, "MANIFEST_REJECT",
             "manifest is not canonical JSON")

    payload_names = sorted(ARTIFACT_ROLES)
    payloads = {}
    for item in manifest["artifacts"]:
        name = item["name"]
        data = (package_dir / name).read_bytes()
        _require(len(data) == item["bytes"], "ARTIFACT_REJECT",
                 f"{name}.bytes")
        _require(_sha256(data) == item["sha256"], "ARTIFACT_REJECT",
                 f"{name}.sha256")
        payloads[name] = data
    _require(set(payloads) == set(payload_names), "ARTIFACT_REJECT",
             "artifact payload set")

    license_bytes = payloads["LICENSE.tflite-micro"]
    _require(len(license_bytes) == LICENSE_BYTES, "LICENSE_REJECT",
             f"license bytes {len(license_bytes)}")
    _require(_sha256(license_bytes) == LICENSE_SHA256, "LICENSE_REJECT",
             "license sha256")
    source_bytes = payloads["SOURCE.tflite-micro"]
    _require(source_bytes == _expected_source_text(), "SOURCE_REJECT",
             "SOURCE.tflite-micro content")
    _require(payloads["dense_1_reference.json"] == reference_bytes,
             "ARTIFACT_REJECT", "reference file bytes")

    tensors = manifest["tensors"]
    weights = payloads["dense_1_weights.bin"]
    bias = payloads["dense_1_bias.bin"]
    activation = payloads["dense_1_input_p16.bin"]
    output = payloads["dense_1_output_p16.bin"]
    for name, data, entry in (
        ("weight", weights, tensors["weight"]),
        ("bias", bias, tensors["bias"]),
        ("input_p16", activation, tensors["input_p16"]),
        ("output_p16", output, tensors["output_p16"]),
    ):
        _require(len(data) == entry["bytes"], "TENSOR_REJECT",
                 f"{name} bin bytes")
        _require(_sha256(data) == entry["sha256"], "TENSOR_REJECT",
                 f"{name} bin sha256")
    _require(len(weights) == 256 and len(bias) == 64
             and len(activation) == 256 and len(output) == 256,
             "TENSOR_REJECT", "fixed payload sizes")
    _require(_sha256(weights) == WEIGHT_SHA256, "TENSOR_REJECT",
             "weight bin sha256")
    _require(_sha256(bias) == BIAS_SHA256, "TENSOR_REJECT",
             "bias bin sha256")
    return payloads


def _verify_reference_payloads(reference: dict[str, Any],
                               payloads: dict[str, bytes]) -> None:
    weights = np.frombuffer(payloads["dense_1_weights.bin"],
                            dtype=np.int8).reshape(FEATURES, FEATURES)
    transposed = np.frombuffer(payloads["dense_1_weight_transposed.bin"],
                               dtype=np.int8).reshape(FEATURES, FEATURES)
    _require(np.array_equal(transposed, weights.T), "TENSOR_REJECT",
             "B[k][n]=W[n][k]")
    _require(not np.array_equal(transposed, weights), "TENSOR_REJECT",
             "transposed equals original")
    activation = np.frombuffer(payloads["dense_1_input_p16.bin"],
                               dtype=np.int8).reshape(FEATURES, FEATURES)
    output = np.frombuffer(payloads["dense_1_output_p16.bin"],
                           dtype=np.int8).reshape(FEATURES, FEATURES)
    _require(activation.tolist()
             == reference["input"]["activation"]["rows"],
             "REFERENCE_REJECT", "input bin != activation rows")
    _require(output.tolist()
             == reference["output"]["interpreter_output"]["rows"],
             "REFERENCE_REJECT", "output bin != interpreter rows")


def _compute_layer(weights: np.ndarray, bias: np.ndarray,
                   activation: np.ndarray) -> dict[str, np.ndarray]:
    weights64 = weights.astype(np.int64)
    x = activation.astype(np.int64)
    weight_sums = weights64.sum(axis=1)
    row_sums = x.sum(axis=1)
    raw = x @ weights64.T
    correction = (-EXPECTED_INPUT_ZERO_POINT * weight_sums[None, :]
                  - EXPECTED_WEIGHT_ZERO_POINT * row_sums[:, None]
                  + FEATURES * EXPECTED_INPUT_ZERO_POINT
                  * EXPECTED_WEIGHT_ZERO_POINT)
    corrected = raw + correction
    biased = corrected + bias.astype(np.int64)[None, :]
    relu = np.maximum(biased, 0)
    quantized = np.empty_like(relu)
    for p in range(relu.shape[0]):
        for n in range(FEATURES):
            value = int(relu[p, n])
            quantized[p, n] = _multiply_by_quantized_multiplier(
                value, EXPECTED_MULTIPLIER, EXPECTED_SHIFT
            ) + EXPECTED_OUTPUT_ZERO_POINT
    reference_output = np.clip(quantized, INT8_MIN, INT8_MAX)
    scale_x = Fraction(_f32_from_bits(ACTIVATION_SCALE_BITS))
    scale_w = Fraction(_f32_from_bits(WEIGHT_SCALE_BITS))
    scale_y = Fraction(_f32_from_bits(OUTPUT_SCALE_BITS))
    exact = np.empty_like(relu)
    for p in range(relu.shape[0]):
        for n in range(FEATURES):
            value = int(relu[p, n])
            exact[p, n] = np.clip(
                _round_half_away_fraction(
                    Fraction(value) * scale_x * scale_w / scale_y
                ) + EXPECTED_OUTPUT_ZERO_POINT,
                INT8_MIN, INT8_MAX,
            )
    return {
        "raw": raw,
        "corrected": corrected,
        "biased": biased,
        "relu": relu,
        "reference_output": reference_output,
        "exact": exact,
    }


def _verify_reference_numerics(reference: dict[str, Any],
                               payloads: dict[str, bytes]) -> dict[str, Any]:
    weights = np.frombuffer(payloads["dense_1_weights.bin"],
                            dtype=np.int8).reshape(FEATURES, FEATURES)
    bias = np.frombuffer(payloads["dense_1_bias.bin"], dtype="<i4")
    activation = np.frombuffer(payloads["dense_1_input_p16.bin"],
                               dtype=np.int8).reshape(FEATURES, FEATURES)
    computed = _compute_layer(weights, bias, activation)
    output = reference["output"]

    for name in ("raw", "corrected", "biased"):
        expected = np.asarray(output[f"{name}_accum"]["rows"], dtype=np.int64)
        _require(np.array_equal(computed[name], expected), "NUMERIC_REJECT",
                 f"{name}_accum mismatch")
    for name, key in (
        ("reference_output", "reference_output"),
        ("exact_rational_output", "exact"),
        ("interpreter_output", "reference_output"),
    ):
        expected = np.asarray(output[name]["rows"], dtype=np.int64)
        _require(np.array_equal(computed[key], expected), "NUMERIC_REJECT",
                 f"{name} mismatch")
    _require(np.array_equal(np.asarray(output["reference_output"]["rows"]),
                            np.asarray(output["interpreter_output"]["rows"])),
             "NUMERIC_REJECT", "reference vs interpreter output")
    _require(np.array_equal(np.asarray(output["exact_rational_output"]["rows"]),
                            np.asarray(output["reference_output"]["rows"])),
             "NUMERIC_REJECT", "exact rational vs reference output")

    max_abs_biased = int(np.max(np.abs(computed["biased"])))
    _require(max_abs_biased <= CONSERVATIVE_INT32_ACC_BOUND,
             "NUMERIC_REJECT", "biased accum above conservative bound")
    _require(max_abs_biased <= INT32_MAX, "NUMERIC_REJECT",
             "biased accum outside int32")

    jobs = {}
    for m_tile in range(M_TILES):
        for n_tile in range(N_TILES):
            for k_tile in range(K_TILES):
                job_id = (m_tile * N_TILES + n_tile) * K_TILES + k_tile
                partial = np.zeros((TILE, TILE), dtype=np.int64)
                for r in range(TILE):
                    for c in range(TILE):
                        total = 0
                        for kk in range(TILE):
                            k = k_tile * TILE + kk
                            n = n_tile * TILE + c
                            total += int(activation[m_tile * TILE + r, k]) * int(
                                weights[n, k]
                            )
                        partial[r, c] = total
                jobs[job_id] = partial
    _require(len(jobs) == 64, "NUMERIC_REJECT", "job count")
    reconstruct_mismatch = 0
    for m_tile in range(M_TILES):
        for n_tile in range(N_TILES):
            merged = np.zeros((TILE, TILE), dtype=np.int64)
            for k_tile in range(K_TILES):
                merged += jobs[(m_tile * N_TILES + n_tile) * K_TILES + k_tile]
            for r in range(TILE):
                for c in range(TILE):
                    p = m_tile * TILE + r
                    n = n_tile * TILE + c
                    if int(merged[r, c]) != int(computed["raw"][p, n]):
                        reconstruct_mismatch += 1
    _require(reconstruct_mismatch == 0, "NUMERIC_REJECT",
             "job reconstruction mismatch")

    bias_once_matches = int(np.count_nonzero(
        computed["corrected"] + bias.astype(np.int64)[None, :]
        == computed["biased"]
    ))
    _require(bias_once_matches == 256, "NUMERIC_REJECT", "bias once")
    duplicate_biased = computed["corrected"] + K_TILES * bias.astype(
        np.int64
    )[None, :]
    duplicate_bias_mismatch = int(np.count_nonzero(
        duplicate_biased != computed["biased"]
    ))
    _require(duplicate_bias_mismatch == 224, "NUMERIC_REJECT",
             "duplicate bias accumulator mismatch")
    duplicate_output = np.empty_like(duplicate_biased)
    for p in range(FEATURES):
        for n in range(FEATURES):
            value = max(int(duplicate_biased[p, n]), 0)
            duplicate_output[p, n] = max(
                INT8_MIN,
                min(INT8_MAX, _multiply_by_quantized_multiplier(
                    value, EXPECTED_MULTIPLIER, EXPECTED_SHIFT
                ) + EXPECTED_OUTPUT_ZERO_POINT),
            )
    duplicate_output_mismatch = int(np.count_nonzero(
        duplicate_output != computed["reference_output"]
    ))
    _require(duplicate_output_mismatch > 0, "NUMERIC_REJECT",
             "duplicate bias produced no output difference")

    transposed_weights = weights.T.astype(np.int64)
    transposed_raw = activation.astype(np.int64) @ transposed_weights.T
    transposed_weight_sums = transposed_weights.sum(axis=1)
    transposed_corrected = transposed_raw + (
        -EXPECTED_INPUT_ZERO_POINT * transposed_weight_sums[None, :]
        - EXPECTED_WEIGHT_ZERO_POINT * activation.astype(np.int64).sum(
            axis=1
        )[:, None]
        + FEATURES * EXPECTED_INPUT_ZERO_POINT * EXPECTED_WEIGHT_ZERO_POINT
    )
    transposed_biased = transposed_corrected + bias.astype(np.int64)[None, :]
    transposed_output = np.empty_like(transposed_biased)
    for p in range(FEATURES):
        for n in range(FEATURES):
            value = max(int(transposed_biased[p, n]), 0)
            transposed_output[p, n] = max(
                INT8_MIN,
                min(INT8_MAX, _multiply_by_quantized_multiplier(
                    value, EXPECTED_MULTIPLIER, EXPECTED_SHIFT
                ) + EXPECTED_OUTPUT_ZERO_POINT),
            )
    transposed_rows = int(np.count_nonzero(
        np.any(transposed_output != computed["reference_output"], axis=1)
    ))
    _require(transposed_rows == 16, "NUMERIC_REJECT",
             f"transposed weight rows differ {transposed_rows}")
    transposed_first = int(np.count_nonzero(
        transposed_raw[0] != computed["raw"][0]
    ))
    _require(transposed_first == 16, "NUMERIC_REJECT",
             "transposed weight raw diff")

    f32_multiplier, f32_shift = _quantize_multiplier(float(
        np.float32(np.float32(_f32_from_bits(ACTIVATION_SCALE_BITS))
                   * np.float32(_f32_from_bits(WEIGHT_SCALE_BITS))
                   / np.float32(_f32_from_bits(OUTPUT_SCALE_BITS)))
    ))
    _require((f32_multiplier, f32_shift) == (FLOAT32_MULTIPLIER,
                                             FLOAT32_SHIFT),
             "MULTIPLIER_REJECT", "float32 path")
    _require(f32_multiplier != EXPECTED_MULTIPLIER, "MULTIPLIER_REJECT",
             "float32 path equals normative")
    float32_output = np.empty_like(computed["relu"])
    for p in range(FEATURES):
        for n in range(FEATURES):
            value = int(computed["relu"][p, n])
            float32_output[p, n] = max(
                INT8_MIN,
                min(INT8_MAX, _multiply_by_quantized_multiplier(
                    value, f32_multiplier, f32_shift
                ) + EXPECTED_OUTPUT_ZERO_POINT),
            )
    float32_output_mismatch = int(np.count_nonzero(
        float32_output != computed["reference_output"]
    ))

    batch_checks = {}
    for batch in (16, 4, 1):
        m_tiles = math.ceil(batch / TILE)
        jobs_expected = m_tiles * N_TILES * K_TILES
        padded = m_tiles * TILE - batch
        _require(jobs_expected == (64 if batch == 16 else 16),
                 "WORKLOAD_REJECT", f"P={batch} jobs")
        _require(padded == (0 if batch in (16, 4) else 3),
                 "WORKLOAD_REJECT", f"P={batch} padding")
        rows = activation[:batch]
        layer = _compute_layer(weights, bias, rows)
        expected = np.asarray(output["reference_output"]["rows"],
                              dtype=np.int64)[:batch]
        _require(np.array_equal(layer["reference_output"], expected),
                 "WORKLOAD_REJECT", f"P={batch} output")
        if batch == 1:
            padded_biased = bias.astype(np.int64)[None, :]
            padded_output = np.empty((1, FEATURES), dtype=np.int64)
            for n in range(FEATURES):
                value = max(int(padded_biased[0, n]), 0)
                padded_output[0, n] = max(
                    INT8_MIN,
                    min(INT8_MAX, _multiply_by_quantized_multiplier(
                        value, EXPECTED_MULTIPLIER, EXPECTED_SHIFT
                    ) + EXPECTED_OUTPUT_ZERO_POINT),
                )
            _require(int(padded_output[0, 0]) == int(
                max(INT8_MIN, min(INT8_MAX,
                                 _multiply_by_quantized_multiplier(
                                     max(int(bias[0]), 0),
                                     EXPECTED_MULTIPLIER, EXPECTED_SHIFT)
                                 + EXPECTED_OUTPUT_ZERO_POINT))
            ), "WORKLOAD_REJECT", "P=1 fill lane")
        batch_checks[batch] = {
            "jobs": jobs_expected,
            "padded_rows": padded,
            "capacity_ok": int(batch) * FEATURES <= activation.size,
        }
    _require(batch_checks[16]["capacity_ok"]
             and batch_checks[4]["capacity_ok"]
             and batch_checks[1]["capacity_ok"],
             "WORKLOAD_REJECT", "activation capacity")

    return {
        "max_abs_biased": max_abs_biased,
        "duplicate_bias_mismatch": duplicate_bias_mismatch,
        "duplicate_output_mismatch": duplicate_output_mismatch,
        "transposed_rows": transposed_rows,
        "float32_output_mismatch": float32_output_mismatch,
        "batches": batch_checks,
    }


def verify_package(package_dir: Path) -> PackageData:
    package_dir = Path(package_dir)
    _require(package_dir.is_dir(), "PACKAGE_REJECT",
             f"package dir missing: {package_dir}")
    names = {path.name for path in package_dir.iterdir()}
    _require(names == PACKAGE_MEMBERS, "PACKAGE_REJECT",
             f"package members {sorted(names)}")
    for name in PACKAGE_MEMBERS:
        _require((package_dir / name).is_file(), "PACKAGE_REJECT",
                 f"{name} is not a regular file")
    manifest_bytes = (package_dir / MANIFEST_NAME).read_bytes()
    manifest = load_strict_json(manifest_bytes, MANIFEST_NAME)
    _check_manifest_shape(manifest)
    reference_bytes = (package_dir / "dense_1_reference.json").read_bytes()
    reference = load_strict_json(reference_bytes, "dense_1_reference.json")
    _check_reference_shape(reference)
    _require(canonical_bytes(reference) == reference_bytes,
             "FORMAT_REJECT", "reference is not canonical JSON")
    payloads = _verify_manifest_files(
        package_dir, manifest, manifest_bytes, reference_bytes
    )
    _verify_reference_payloads(reference, payloads)
    _verify_reference_numerics(reference, payloads)
    return PackageData(package_dir, manifest, reference, manifest_bytes,
                       reference_bytes, payloads)


def _rounding_saturation_gate() -> None:
    rounding = {
        0.5: 1, 1.5: 2, 2.5: 3,
        -0.5: -1, -1.5: -2, -2.5: -3,
    }
    for value, expected in rounding.items():
        actual = export_dense1._round_half_away_float(value)
        _require(actual == expected, "ROUNDING_MODE_REJECT",
                 f"half-away({value}) = {actual}, expected {expected}")
        actual_fraction = export_dense1._round_half_away_fraction(
            Fraction(value)
        )
        _require(actual_fraction == expected, "ROUNDING_MODE_REJECT",
                 f"fraction half-away({value}) = {actual_fraction}")
    half_even_differences = sum(
        1 for value in rounding
        if int(round(value)) != rounding[value]
    )
    _require(half_even_differences == 4, "ROUNDING_MODE_REJECT",
             "half-even would not be rejected at four boundaries")
    truncation_differences = sum(
        1 for value in rounding if int(value) != rounding[value]
    )
    _require(truncation_differences == 6, "ROUNDING_MODE_REJECT",
             "truncation would not be rejected at all boundaries")

    scale = EXPECTED_MODEL_INPUT_SCALE
    zero_point = EXPECTED_MODEL_INPUT_ZERO_POINT
    saturation = {0.0: -128, 255.0: 127, 256.0: 127, -1.0: -128,
                  254.5: 127}
    for quotient, expected in saturation.items():
        value = quotient * scale
        actual = export_dense1.quantize_real(value, scale, zero_point)
        _require(actual == expected, "SATURATION_ORDER_REJECT",
                 f"quantize_real({quotient}) = {actual}, expected {expected}")
    for quotient in (255.0, 256.0, -1.0, 254.5):
        rounded = export_dense1._round_half_away_float(quotient)
        clamp_before = max(INT8_MIN, min(INT8_MAX, rounded)) + zero_point
        _require(clamp_before != saturation[quotient],
                 "SATURATION_ORDER_REJECT",
                 f"clamp-before-add not rejected at {quotient}")
    _require(export_dense1.quantize_real(254.5 * scale, scale, zero_point)
             == 127, "ROUNDING_MODE_REJECT", "254.5 half-away")
    _require(export_dense1.quantize_real(256.0 * scale, scale, zero_point)
             == 127, "SATURATION_ORDER_REJECT", "256 saturation")


@dataclass
class ConstructionRecord:
    kwargs: dict[str, Any]
    instance: Any


def _resolver_name(value: Any) -> str:
    name = getattr(value, "name", None)
    return str(name) if name is not None else repr(value)


def _construction_reasons(records: list[ConstructionRecord],
                          returned: Any,
                          model_path: Path) -> list[str]:
    reasons = []
    if len(records) != 1:
        reasons.append(f"INTERPRETER_CONFIG_REJECT observed={len(records)}")
        return reasons
    record = records[0]
    kwargs = record.kwargs
    resolver = kwargs.get("experimental_op_resolver_type")
    preserve = kwargs.get("experimental_preserve_all_tensors")
    resolver_ok = resolver is export_dense1.litert_interpreter.OpResolverType.BUILTIN_REF
    preserve_ok = preserve is True
    if not resolver_ok or not preserve_ok:
        reasons.append(
            "INTERPRETER_CONFIG_REJECT "
            f"resolver={_resolver_name(resolver)} preserve={preserve!r}"
        )
    path = kwargs.get("model_path")
    content = kwargs.get("model_content")
    if path != str(model_path):
        reasons.append(
            "INTERPRETER_CONFIG_REJECT "
            f"model_path={path!r} expected={str(model_path)!r}"
        )
    if content is not None:
        reasons.append("INTERPRETER_CONFIG_REJECT model_content provided")
    delegates = kwargs.get("experimental_delegates")
    if delegates:
        reasons.append(
            "INTERPRETER_CONFIG_REJECT delegates={}".format(
                _resolver_name(delegates)
            )
        )
    if record.instance is not returned:
        reasons.append("INTERPRETER_UNOBSERVED_REJECT instance mismatch")
    return reasons


def _install_proxy(proxy: Callable[..., Any]) -> tuple[Any, Any]:
    module = export_dense1.litert_interpreter
    original = module.Interpreter
    original_alias = getattr(export_dense1, "Interpreter", _MISSING)
    module.Interpreter = proxy
    if original_alias is not _MISSING:
        export_dense1.Interpreter = proxy
    return original, original_alias


def _restore_proxy(original: Any, original_alias: Any) -> None:
    module = export_dense1.litert_interpreter
    module.Interpreter = original
    if original_alias is not _MISSING:
        export_dense1.Interpreter = original_alias
    _require(module.Interpreter is original, "INTERPRETER_CONFIG_REJECT",
             "failed to restore Interpreter proxy")


def _observe_generate(model_path: Path, license_path: Path,
                      call: Callable[[], tuple[dict[str, Any], Any]]):
    records: list[ConstructionRecord] = []
    real = export_dense1.litert_interpreter.Interpreter

    def proxy(*args, **kwargs):
        instance = real(*args, **kwargs)
        records.append(ConstructionRecord(dict(kwargs), instance))
        return instance

    original, original_alias = _install_proxy(proxy)
    try:
        reference, returned = call()
    finally:
        _restore_proxy(original, original_alias)
    return reference, returned, records, real


def _override_proxy(real: Any, override: dict[str, Any],
                    records: list[ConstructionRecord]):
    def proxy(*args, **kwargs):
        forwarded = dict(kwargs)
        forwarded.update(override)
        instance = real(*args, **forwarded)
        records.append(ConstructionRecord(forwarded, instance))
        return instance

    return proxy


def _direct_output(real: Any, model_path: Path, override: dict[str, Any],
                   x_q_values: list[int]) -> list[list[int]]:
    kwargs = {
        "model_path": str(model_path),
        "experimental_op_resolver_type":
            export_dense1.litert_interpreter.OpResolverType.BUILTIN_REF,
        "experimental_preserve_all_tensors": True,
    }
    kwargs.update(override)
    interpreter = real(**kwargs)
    interpreter.allocate_tensors()
    outputs = []
    for value in x_q_values:
        interpreter.set_tensor(0, np.asarray([[value]], dtype=np.int8))
        interpreter.invoke()
        outputs.append(
            [int(item) for item in
             np.asarray(interpreter.get_tensor(8)).reshape(-1)]
        )
    return outputs


def verify_construction(model_path: Path, license_path: Path,
                        official: PackageData) -> None:
    reference, returned, records, real = _observe_generate(
        model_path, license_path,
        lambda: export_dense1.generate_reference(model_path, license_path),
    )
    reasons = _construction_reasons(records, returned, model_path)
    _require(not reasons, "INTERPRETER_CONFIG_REJECT", "; ".join(reasons))
    _require(canonical_bytes(reference) == official.reference_bytes,
             "REFERENCE_REJECT",
             "observed reference bytes != package reference")
    kwargs = records[0].kwargs
    _require(not kwargs.get("experimental_delegates"),
             "INTERPRETER_CONFIG_REJECT", "delegates present")

    module = export_dense1.litert_interpreter
    official_x_q = official.reference["input"]["x_q"]
    official_output = official.reference["output"]["interpreter_output"]["rows"]
    resolver_wrong = [
        module.OpResolverType.BUILTIN,
        module.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        module.OpResolverType.AUTO,
    ]
    for resolver in resolver_wrong:
        negative_records: list[ConstructionRecord] = []
        proxy = _override_proxy(
            real,
            {"experimental_op_resolver_type": resolver},
            negative_records,
        )
        original, original_alias = _install_proxy(proxy)
        try:
            negative_reference, negative_returned = (
                export_dense1.generate_reference(model_path, license_path)
            )
        finally:
            _restore_proxy(original, original_alias)
        negative_reasons = _construction_reasons(
            negative_records, negative_returned, model_path
        )
        _require(any(reason.startswith("INTERPRETER_CONFIG_REJECT")
                     for reason in negative_reasons),
                 "INTERPRETER_CONFIG_REJECT",
                 f"wrong resolver {_resolver_name(resolver)} not rejected")
        _require(
            negative_reference["output"]["interpreter_output"]
            == reference["output"]["interpreter_output"],
            "INTERPRETER_CONFIG_REJECT",
            f"wrong resolver {_resolver_name(resolver)} output changed",
        )
        direct_output = _direct_output(
            real, model_path,
            {"experimental_op_resolver_type": resolver},
            official_x_q,
        )
        _require(direct_output == official_output,
                 "INTERPRETER_CONFIG_REJECT",
                 f"wrong resolver {_resolver_name(resolver)} direct output")
        print(
            "INTERPRETER_NEG_OK resolver={} preserve=True output_diff=0".format(
                _resolver_name(resolver)
            )
        )

    negative_records = []
    proxy = _override_proxy(
        real, {"experimental_preserve_all_tensors": False}, negative_records
    )
    original, original_alias = _install_proxy(proxy)
    capture_rejected = False
    try:
        negative_reference, negative_returned = (
            export_dense1.generate_reference(model_path, license_path)
        )
    except export_dense1.ExportError:
        capture_rejected = True
        negative_returned = None
    finally:
        _restore_proxy(original, original_alias)
    negative_reasons = _construction_reasons(
        negative_records, negative_returned, model_path
    )
    _require(any(reason.startswith("INTERPRETER_CONFIG_REJECT")
                 for reason in negative_reasons),
             "INTERPRETER_CONFIG_REJECT", "preserve=False not rejected")
    direct_output = _direct_output(
        real, model_path, {"experimental_preserve_all_tensors": False},
        official_x_q,
    )
    _require(direct_output == official_output,
             "INTERPRETER_CONFIG_REJECT", "preserve=False direct output")
    print(
        "INTERPRETER_NEG_OK resolver=BUILTIN_REF preserve=False "
        f"output_diff=0 capture_rejected={int(capture_rejected)}"
    )

    bypass_records: list[ConstructionRecord] = []
    bypass_kwargs = {
        "model_path": str(model_path),
        "experimental_op_resolver_type": module.OpResolverType.BUILTIN_REF,
        "experimental_preserve_all_tensors": True,
    }

    def bypass_call():
        instance = real(**bypass_kwargs)
        bypass_records.append(ConstructionRecord(dict(bypass_kwargs), instance))
        return reference, instance

    _, bypass_returned, observed, _ = _observe_generate(
        model_path, license_path, bypass_call
    )
    # The bypass call happened through the saved constructor, so the proxy
    # saw zero constructions; the local record is not visible to it.
    bypass_reasons = _construction_reasons(observed, bypass_returned,
                                           model_path)
    _require(any("UNOBSERVED" in reason or "observed=0" in reason
                 for reason in bypass_reasons),
             "INTERPRETER_UNOBSERVED_REJECT",
             "unobserved alias construction not rejected")

    instance_mismatch_records = [
        ConstructionRecord(bypass_kwargs, bypass_returned)
    ]
    other_instance = real(**bypass_kwargs)
    mismatch_reasons = _construction_reasons(
        instance_mismatch_records, other_instance, model_path
    )
    _require(any("UNOBSERVED" in reason for reason in mismatch_reasons),
             "INTERPRETER_UNOBSERVED_REJECT",
             "instance mismatch not rejected")
    print(
        "INTERPRETER_OBS_OK resolver=BUILTIN_REF preserve=True "
        "instances=1 delegates=0 output_diff=0"
    )
    print(
        "INTERPRETER_UNOBSERVED_OK "
        f"observed={len(observed)} mismatch=rejected"
    )


def _single_cxx_marker(stdout: str, marker: str,
                       pattern: re.Pattern[str], code: str) -> re.Match[str]:
    candidates = [line.strip() for line in stdout.splitlines()
                  if marker in line]
    _require(len(candidates) == 1, code,
             f"{marker} line count {len(candidates)} != 1")
    match = pattern.fullmatch(candidates[0])
    _require(match is not None, code,
             f"malformed {marker} line: {candidates[0]!r}")
    return match


def _compile_and_run_cxx(package_dir: Path, gate_dir: Path) -> None:
    cxx_dir = gate_dir / "cxx"
    cxx_dir.mkdir(parents=True, exist_ok=True)
    log_dir = gate_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    unit_binary = cxx_dir / "test_workload_spec"
    unit_argv = [
        "g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2",
        "-I", str(ROOT / "sw" / "model_export"),
        str(ROOT / "tests" / "test_workload_spec.cpp"),
        str(ROOT / "sw" / "model_export" / "workload_spec.cc"),
        "-o", str(unit_binary),
    ]
    unit_log = log_dir / "cxx_unit_build.log"
    try:
        completed = run_and_log(unit_argv, ROOT, 120.0, unit_log)
    except FileNotFoundError as exc:
        raise EnvironmentFailure("CXX_TOOL_MISSING", "g++ not found") from exc
    _require(completed.returncode == 0, "CXX_BUILD_REJECT",
             f"unit test build exit {completed.returncode}; see {unit_log}")
    unit_run_log = log_dir / "cxx_unit_run.log"
    completed = run_and_log([str(unit_binary)], ROOT, 60.0, unit_run_log)
    _require(completed.returncode == 0, "CXX_TEST_REJECT",
             f"unit tests exit {completed.returncode}; see {unit_run_log}")
    match = _single_cxx_marker(completed.stdout, UNIT_MARKER,
                               UNIT_MARKER_RE, "CXX_TEST_REJECT")
    _require(int(match.group(1)) == 63, "CXX_TEST_REJECT",
             f"unit test count {match.group(1)} != 63")
    _require(int(match.group(2)) == -47136, "CXX_TEST_REJECT",
             f"unit guard_sum {match.group(2)} != -47136")

    driver_source = cxx_dir / "workload_driver.cc"
    driver_source.write_text(CXX_DRIVER_SOURCE, encoding="utf-8")
    driver_binary = cxx_dir / "workload_driver"
    driver_argv = [
        "g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2",
        "-I", str(ROOT / "sw" / "model_export"),
        str(driver_source),
        str(ROOT / "sw" / "model_export" / "workload_spec.cc"),
        "-o", str(driver_binary),
    ]
    driver_build_log = log_dir / "cxx_driver_build.log"
    completed = run_and_log(driver_argv, ROOT, 120.0, driver_build_log)
    _require(completed.returncode == 0, "CXX_BUILD_REJECT",
             f"driver build exit {completed.returncode}; "
             f"see {driver_build_log}")
    driver_run_log = log_dir / "cxx_driver_run.log"
    completed = run_and_log(
        [str(driver_binary), str(package_dir)], ROOT, 60.0,
        driver_run_log,
    )
    _require(completed.returncode == 0, "CXX_DRIVER_REJECT",
             f"driver exit {completed.returncode}; see {driver_run_log}")
    match = _single_cxx_marker(completed.stdout, DRIVER_MARKER,
                               DRIVER_MARKER_RE, "CXX_DRIVER_REJECT")
    _require(int(match.group(1)) == 44, "CXX_DRIVER_REJECT",
             f"driver case count {match.group(1)} != 44")
    _require(int(match.group(2)) == -36492, "CXX_DRIVER_REJECT",
             f"driver guard_sum {match.group(2)} != -36492")
    print(
        f"WORKLOAD_CXX_OK cases={match.group(1)} guard_sum={match.group(2)}"
    )


CXX_DRIVER_SOURCE = r"""
#include "workload_spec.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

namespace {

int g_failures = 0;
int g_cases = 0;
long long g_guard_sum = 0;

void check(bool ok, const std::string& name, const char* got) {
    ++g_cases;
    if (!ok) {
        ++g_failures;
        std::printf("CXX_FAIL name=%s got=%s\n", name.c_str(), got);
    } else {
        std::printf("CXX_OK name=%s got=%s\n", name.c_str(), got);
    }
}

StringView sv(const char* text) {
    return StringView{text, std::strlen(text)};
}

std::array<uint8_t, kSha256Bytes> unhex(const char* text) {
    std::array<uint8_t, kSha256Bytes> out{};
    for (size_t i = 0; i < kSha256Bytes; ++i) {
        auto nibble = [](char c) -> uint8_t {
            if (c >= '0' && c <= '9') {
                return static_cast<uint8_t>(c - '0');
            }
            return static_cast<uint8_t>(c - 'a' + 10);
        };
        out[i] = static_cast<uint8_t>(
            (nibble(text[2 * i]) << 4) | nibble(text[2 * i + 1]));
    }
    return out;
}

float f32_of(const char* text) {
    uint32_t bits = 0;
    for (int i = 0; i < 8; ++i) {
        const char c = text[i];
        const uint32_t nibble = (c <= '9')
            ? static_cast<uint32_t>(c - '0')
            : static_cast<uint32_t>(c - 'a' + 10);
        bits = (bits << 4) | nibble;
    }
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

std::vector<uint8_t> read_file(const std::string& path, const char* name) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        ++g_failures;
        std::printf("CXX_FAIL name=read_%s got=missing\n", name);
        return {};
    }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
}

struct Payload {
    std::array<int8_t, kWeightCount> weights{};
    std::array<int32_t, kBiasCount> bias{};
    std::array<int8_t, kMaxBatch * kInputFeatures> input{};
};

bool load_payload(const std::string& dir, Payload* payload) {
    const auto weights = read_file(dir + "/dense_1_weights.bin", "weights");
    const auto bias = read_file(dir + "/dense_1_bias.bin", "bias");
    const auto input = read_file(dir + "/dense_1_input_p16.bin", "input");
    constexpr size_t kInputPayloadBytes = kInputFeatures * kInputFeatures;
    if (weights.size() != kWeightCount || bias.size() != kBiasCount * 4 ||
        input.size() != kInputPayloadBytes) {
        std::printf("CXX_FAIL name=payload_sizes got=%zu/%zu/%zu\n",
                    weights.size(), bias.size(), input.size());
        ++g_failures;
        return false;
    }
    std::memcpy(payload->weights.data(), weights.data(), weights.size());
    std::memcpy(payload->input.data(), input.data(), input.size());
    for (size_t i = 0; i < kBiasCount; ++i) {
        const uint32_t value =
            static_cast<uint32_t>(bias[4 * i + 0]) |
            (static_cast<uint32_t>(bias[4 * i + 1]) << 8) |
            (static_cast<uint32_t>(bias[4 * i + 2]) << 16) |
            (static_cast<uint32_t>(bias[4 * i + 3]) << 24);
        payload->bias[i] = static_cast<int32_t>(value);
    }
    return true;
}

uint64_t acc_bound_of(const WorkloadSpec& spec) {
    long long max_diff = 0;
    for (size_t i = 0; i < kWeightCount; ++i) {
        long long diff =
            static_cast<long long>(spec.weight_out_in[i]) -
            static_cast<long long>(spec.weight_zero_points[0]);
        if (diff < 0) {
            diff = -diff;
        }
        if (diff > max_diff) {
            max_diff = diff;
        }
    }
    uint64_t max_bias = 0;
    for (size_t i = 0; i < kBiasCount; ++i) {
        const int64_t value = spec.bias[i];
        const uint64_t magnitude =
            value < 0 ? static_cast<uint64_t>(-(value + 1)) + 1u
                      : static_cast<uint64_t>(value);
        if (magnitude > max_bias) {
            max_bias = magnitude;
        }
    }
    return 16u * 255u * static_cast<uint64_t>(max_diff) + max_bias;
}

WorkloadSpec base_spec(const Payload& payload, uint32_t batch,
                       const int8_t* data, size_t count) {
    WorkloadSpec spec{};
    spec.batch = batch;
    spec.input_features = kInputFeatures;
    spec.output_features = kOutputFeatures;
    const uint64_t m64 = (static_cast<uint64_t>(batch) + 3) / 4;
    spec.m_tiles = static_cast<uint32_t>(m64);
    spec.n_tiles = 4;
    spec.k_tiles = 4;
    spec.array_jobs = static_cast<uint32_t>(m64 * 4 * 4);
    spec.valid_rows = batch;
    spec.padded_rows = static_cast<uint32_t>(m64 * 4 - batch);
    spec.has_bias = true;

    spec.source_repo = sv("tensorflow/tflite-micro");
    spec.source_commit = sv("18aec279a0f35af82e4543feae00e1c87a75c8bf");
    spec.source_path = sv(
        "tensorflow/lite/micro/examples/hello_world/models/"
        "hello_world_int8.tflite");
    spec.license_id = sv("Apache-2.0");
    spec.source_model_sha256 = unhex(
        "505ee4fae7fa46ab67bea4c08b4969eb3eb8b9114c50595ec4a29d9a27993202");
    spec.license_sha256 = unhex(
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30");

    spec.activation_layout = TensorLayout::kRowMajor;
    spec.weight_layout = WeightLayout::kTfliteOutIn;
    spec.output_layout = TensorLayout::kRowMajor;
    spec.tile_m = kArrayTile;
    spec.tile_n = kArrayTile;
    spec.tile_k = kArrayTile;

    spec.weight_quant = WeightQuant::kPerTensorAffineInt8;
    spec.weight_quant_axis = 0;
    spec.weight_scale_count = 1;
    spec.weight_zero_point_count = 1;
    spec.weight_scales.fill(f32_of("3c327f7f"));
    spec.weight_zero_points.fill(0);
    spec.input_scale = f32_of("3c5a519f");
    spec.input_zero_point = -128;
    spec.output_scale = f32_of("3c514f5d");
    spec.output_zero_point = -128;
    spec.bias_scale = f32_of("3918397b");
    spec.activation = ActivationMode::kRelu;
    spec.rounding = RoundingMode::kTfliteMultiplyByQuantizedMultiplier;
    spec.output_type = OutputType::kInt8Affine;
    spec.weight_out_in = payload.weights;
    spec.bias = payload.bias;
    spec.input_activation = ActivationView{data, count};
    spec.quantized_multiplier = 1561796795u;
    spec.quantized_shift = -6;
    spec.int32_acc_bound = acc_bound_of(spec);
    spec.int32_headroom =
        static_cast<uint64_t>(INT32_MAX) - spec.int32_acc_bound;

    spec.weight_tensor_sha256 = model_export_sha256(
        reinterpret_cast<const uint8_t*>(spec.weight_out_in.data()),
        kWeightCount);
    std::array<uint8_t, kBiasCount * 4> bias_bytes{};
    for (size_t i = 0; i < kBiasCount; ++i) {
        const uint32_t value = static_cast<uint32_t>(spec.bias[i]);
        bias_bytes[4 * i + 0] = static_cast<uint8_t>(value & 0xFFu);
        bias_bytes[4 * i + 1] = static_cast<uint8_t>((value >> 8) & 0xFFu);
        bias_bytes[4 * i + 2] = static_cast<uint8_t>((value >> 16) & 0xFFu);
        bias_bytes[4 * i + 3] = static_cast<uint8_t>((value >> 24) & 0xFFu);
    }
    spec.bias_tensor_sha256 =
        model_export_sha256(bias_bytes.data(), bias_bytes.size());
    return spec;
}

void expect_valid(const WorkloadSpec& spec, const char* name) {
    check(validate_workload_spec(spec) &&
          std::strcmp(workload_spec_last_error(), "ok") == 0,
          name, workload_spec_last_error());
}

void expect_invalid(const WorkloadSpec& spec, const char* expected,
                    const char* name) {
    const bool valid = validate_workload_spec(spec);
    check(!valid && std::strcmp(workload_spec_last_error(), expected) == 0,
          name, valid ? "valid" : workload_spec_last_error());
}

void guard_case(const Payload& payload, uint32_t batch, const char* label) {
    const long page_size = sysconf(_SC_PAGESIZE);
    const size_t total = static_cast<size_t>(page_size) * 2;
    uint8_t* region = static_cast<uint8_t*>(
        mmap(nullptr, total, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (region == MAP_FAILED) {
        check(false, std::string(label) + "_mmap", "failed");
        return;
    }
    if (mprotect(region + page_size, static_cast<size_t>(page_size),
                 PROT_NONE) != 0) {
        check(false, std::string(label) + "_mprotect", "failed");
        munmap(region, total);
        return;
    }
    const size_t act = static_cast<size_t>(batch) * kInputFeatures;
    uint8_t* data = region + page_size - act;
    std::memcpy(data, payload.input.data(), act);
    WorkloadSpec spec = base_spec(payload, batch,
                                  reinterpret_cast<const int8_t*>(data), act);
    check(spec.weight_tensor_sha256 == unhex(
              "1b644026aa3934dd9e0787095dab1cebebb49212ddb0319e7c1d7c019fa0b519"),
          std::string(label) + "_weight_pin", "sha256");
    check(spec.bias_tensor_sha256 == unhex(
              "0ed31b751c65b6a5a8cf1b44d20a6f6017d156d9a06dd20f65d57e95fd138a02"),
          std::string(label) + "_bias_pin", "sha256");
    expect_valid(spec, label);

    bool rows_ok = true;
    bool pad_ok = true;
    long long sum = 0;
    for (uint32_t m_tile = 0; m_tile < spec.m_tiles; ++m_tile) {
        for (uint32_t p = m_tile * kArrayTile;
             p < m_tile * kArrayTile + kArrayTile; ++p) {
            for (uint32_t k = 0; k < kInputFeatures; ++k) {
                const int8_t value = load_activation_code(spec, p, k);
                if (p >= batch) {
                    if (value != static_cast<int8_t>(spec.input_zero_point)) {
                        pad_ok = false;
                    }
                } else if (value != payload.input[p * kInputFeatures + k]) {
                    rows_ok = false;
                }
                sum += value;
            }
        }
    }
    check(rows_ok, std::string(label) + "_rows", "real_rows");
    check(pad_ok, std::string(label) + "_padding", "z_x");
    g_guard_sum += sum;

    WorkloadSpec short_spec = spec;
    short_spec.input_activation.count = act - 1;
    expect_invalid(short_spec, "activation_capacity",
                   (std::string(label) + "_capacity").c_str());

    WorkloadSpec null_spec = spec;
    null_spec.input_activation.data = nullptr;
    expect_invalid(null_spec, "null_activation",
                   (std::string(label) + "_null").c_str());
    munmap(region, total);
}

void negative_cases(const Payload& payload) {
    WorkloadSpec spec = base_spec(payload, 16, payload.input.data(),
                                  kMaxBatch * kInputFeatures);
    spec.batch = 0;
    expect_invalid(spec, "batch_range", "batch_zero");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.batch = 65;
    expect_invalid(spec, "batch_range", "batch_65");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.input_features = 15;
    expect_invalid(spec, "features", "features");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.tile_k = 3;
    expect_invalid(spec, "tile", "tile");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.has_bias = false;
    expect_invalid(spec, "has_bias", "has_bias");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.array_jobs = 63;
    expect_invalid(spec, "derived_value", "array_jobs");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.padded_rows = 1;
    expect_invalid(spec, "derived_value", "padded_rows");

    static char upper[41];
    std::memcpy(upper, "18aec279a0f35af82e4543feae00e1c87a75c8bf", 40);
    upper[40] = '\0';
    for (size_t i = 0; i < 40; ++i) {
        if (upper[i] >= 'a' && upper[i] <= 'f') {
            upper[i] = static_cast<char>(upper[i] - ('a' - 'A'));
        }
    }
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.source_commit = StringView{upper, 40};
    expect_invalid(spec, "source_commit_format", "commit_uppercase");

    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.license_sha256.fill(0);
    expect_invalid(spec, "hash_zero", "hash_zero");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.license_id = sv("MIT");
    expect_invalid(spec, "license_id", "license_id");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.weight_tensor_sha256[0] ^= 1;
    expect_invalid(spec, "weight_hash_mismatch", "weight_hash");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.bias_tensor_sha256[0] ^= 1;
    expect_invalid(spec, "bias_hash_mismatch", "bias_hash");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.weight_quant = WeightQuant::kPerChannelAffineInt8;
    expect_invalid(spec, "weight_quant", "weight_quant");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.weight_scales[0] = std::numeric_limits<float>::quiet_NaN();
    expect_invalid(spec, "scale_invalid", "scale_nan");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.input_zero_point = 128;
    expect_invalid(spec, "zero_point_range", "zero_point");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.bias_scale = 0.0f;
    expect_invalid(spec, "bias_scale", "bias_scale");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.activation = ActivationMode::kNone;
    expect_invalid(spec, "activation_mode", "activation");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.rounding = RoundingMode::kExactRationalHalfAway;
    expect_invalid(spec, "rounding_mode", "rounding");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.output_type = static_cast<OutputType>(9);
    expect_invalid(spec, "output_type", "output_type");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.output_zero_point = 0;
    expect_invalid(spec, "output_zero_point", "output_zero_point");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.quantized_multiplier = 1561796736u;
    expect_invalid(spec, "multiplier_mismatch", "float32_multiplier");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.int32_acc_bound += 1;
    expect_invalid(spec, "acc_bound_mismatch", "acc_bound");
    spec = base_spec(payload, 16, payload.input.data(),
                     kMaxBatch * kInputFeatures);
    spec.source_repo = StringView{nullptr, 0};
    expect_invalid(spec, "string_view", "string_view");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::printf("CXX_DRIVER_FAIL usage\n");
        return 2;
    }
    Payload payload;
    if (!load_payload(argv[1], &payload)) {
        std::printf("CXX_DRIVER_FAIL payload\n");
        return 1;
    }
    guard_case(payload, 16, "valid_p16");
    guard_case(payload, 4, "valid_p4");
    guard_case(payload, 1, "valid_p1");
    negative_cases(payload);
    if (g_failures != 0) {
        std::printf("CXX_DRIVER_FAIL failures=%d\n", g_failures);
        return 1;
    }
    std::printf("CXX_DRIVER_PASS cases=%d guard_sum=%lld\n",
                g_cases, g_guard_sum);
    return 0;
}
"""


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Independent V2-T03-B export gate. Rebuilds twice from the "
            "verified offline cache, validates the package, observes the "
            "Interpreter construction and runs the C++ WorkloadSpec checks."
        )
    )
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--build-root", type=Path, default=DEFAULT_BUILD_ROOT)
    parser.add_argument("--package-dir", type=Path, default=None,
                        help="existing package to compare (default: "
                             "build/export when present)")
    parser.add_argument("--generator-commit", default=None,
                        help="40-hex generator commit (default: git HEAD)")
    return parser.parse_args(argv)


def _run_gate(args: argparse.Namespace) -> None:
    versions = _check_environment()
    print("CHECK_ENV_OK " + " ".join(
        f"{name}={value}" for name, value in versions.items()
    ))
    model_path, license_path = _cache_paths(Path(args.cache_root))
    _verify_file(model_path, MODEL_SHA256, MODEL_BYTES, "CACHE_TAMPER",
                 "model")
    _verify_file(license_path, LICENSE_SHA256, LICENSE_BYTES,
                 "CACHE_TAMPER", "license")
    print(
        "CHECK_CACHE_OK model_sha256={} license_sha256={}".format(
            MODEL_SHA256, LICENSE_SHA256
        )
    )

    generator_commit = args.generator_commit or _git_head()
    _require(bool(COMMIT_RE.fullmatch(generator_commit)), "GENERATOR_REJECT",
             f"generator commit {generator_commit!r}")

    build_root = Path(args.build_root)
    gate_dir = build_root / "gate"
    prepare_build_dir(gate_dir, build_root, CheckFailure)
    package_a = gate_dir / "package_a"
    package_b = gate_dir / "package_b"
    with_no_network = _no_network()
    with with_no_network:
        prepare_build_dir(package_a, gate_dir, CheckFailure)
        prepare_build_dir(package_b, gate_dir, CheckFailure)
        first = export_dense1.build_package(
            model_path, license_path, package_a, generator_commit
        )
        second = export_dense1.build_package(
            model_path, license_path, package_b, generator_commit
        )
    _require(first["manifest_sha256"] == second["manifest_sha256"],
             "DETERMINISM_REJECT", "manifest sha mismatch")
    hashes = _compare_packages(package_a, package_b)
    print(
        "REBUILD_OK files=10 manifest_sha256={} offline=true".format(
            first["manifest_sha256"]
        )
    )

    package_dir = args.package_dir
    if package_dir is None and DEFAULT_PACKAGE_DIR.is_dir():
        package_dir = DEFAULT_PACKAGE_DIR
    if package_dir is not None:
        package_dir = Path(package_dir)
        _require(package_dir.is_dir(), "PACKAGE_REJECT",
                 f"package dir missing: {package_dir}")
        _compare_packages(package_dir, package_a)
        provided = load_strict_json(
            (package_dir / MANIFEST_NAME).read_bytes(), MANIFEST_NAME
        )
        _require(provided.get("generator", {}).get("commit")
                 == generator_commit, "GENERATOR_REJECT",
                 "provided package generator commit != current gate commit")
        print(f"PACKAGE_COMPARE_OK dir={package_dir} files=10")
    data = verify_package(package_a)
    print(
        "PACKAGE_OK manifest_sha256={} artifacts=8 reference_sha256={}".format(
            _sha256(data.manifest_bytes),
            _sha256(data.reference_bytes),
        )
    )
    summary = _verify_reference_numerics(data.reference, data.payloads)
    print(
        "WORKLOAD_PY_OK p16=64 p4=16 p1=16 "
        "duplicate_bias={} transpose_rows={} float32_diff={} "
        "max_abs_biased={}".format(
            summary["duplicate_bias_mismatch"],
            summary["transposed_rows"],
            summary["float32_output_mismatch"],
            summary["max_abs_biased"],
        )
    )

    verify_construction(model_path, license_path, data)
    _rounding_saturation_gate()
    print("ROUNDING_OK boundaries=6 saturation=5")
    _compile_and_run_cxx(package_a, gate_dir)
    print(f"CHECK_HASHES {json.dumps(hashes, sort_keys=True)}")
    print("EXPORT_PASS")


class _NoNetwork:
    def __enter__(self):
        import socket
        import urllib.request

        self._patches = [
            (socket, "create_connection", socket.create_connection),
            (socket, "getaddrinfo", socket.getaddrinfo),
            (urllib.request, "urlopen", urllib.request.urlopen),
        ]
        socket.create_connection = _forbidden_network
        socket.getaddrinfo = _forbidden_network
        urllib.request.urlopen = _forbidden_network
        return self

    def __exit__(self, exc_type, exc, tb):
        for module, name, original in self._patches:
            setattr(module, name, original)
        return False


def _forbidden_network(*args, **kwargs):
    raise CheckFailure("NETWORK_REJECT",
                       "export rebuild attempted network access")


def _no_network() -> _NoNetwork:
    return _NoNetwork()


def main(argv: Sequence[str] | None = None) -> int:
    if DEPENDENCY_ERROR is not None:
        print(
            "CHECK_FAIL code=ENVIRONMENT_REJECT detail=missing dependency: "
            f"{DEPENDENCY_ERROR.name}",
            file=sys.stderr,
        )
        return 3
    try:
        args = _parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 3
    try:
        _run_gate(args)
    except EnvironmentFailure as exc:
        print(f"CHECK_FAIL code={exc.code} detail={exc.detail}",
              file=sys.stderr)
        return 3
    except CheckFailure as exc:
        print(f"CHECK_FAIL code={exc.code} detail={exc.detail}",
              file=sys.stderr)
        return 1
    except subprocess.TimeoutExpired as exc:
        print(f"CHECK_FAIL code=TIMEOUT detail={exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"CHECK_FAIL code=TOOL_MISSING detail={exc}", file=sys.stderr)
        return 3
    except OSError as exc:
        print(f"CHECK_FAIL code=IO_REJECT detail={exc}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
