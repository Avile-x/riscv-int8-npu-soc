#!/usr/bin/env python3
"""Shared pins and checks for the V2 workload spec read-only model probes.

The probe scripts live in version control; their JSON/log outputs stay under
artifacts/model-probe/. The model binary and license text are not committed.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import struct
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_DIR = ROOT / "artifacts" / "model-probe"

SOURCE_REPO = "tensorflow/tflite-micro"
SOURCE_COMMIT = "18aec279a0f35af82e4543feae00e1c87a75c8bf"
SOURCE_PATH = (
    "tensorflow/lite/micro/examples/hello_world/models/hello_world_int8.tflite"
)
LICENSE_ID = "Apache-2.0"
MODEL_URL = f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}/{SOURCE_PATH}"
LICENSE_URL = f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}/LICENSE"

EXPECTED_MODEL_SHA256 = (
    "505ee4fae7fa46ab67bea4c08b4969eb3eb8b9114c50595ec4a29d9a27993202"
)
EXPECTED_MODEL_BYTES = 2704
EXPECTED_LICENSE_SHA256 = (
    "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
)
EXPECTED_WEIGHT_SHA256 = (
    "1b644026aa3934dd9e0787095dab1cebebb49212ddb0319e7c1d7c019fa0b519"
)
EXPECTED_BIAS_SHA256 = (
    "0ed31b751c65b6a5a8cf1b44d20a6f6017d156d9a06dd20f65d57e95fd138a02"
)

EXPECTED_INPUT_SCALE = 0.01332512404769659
EXPECTED_INPUT_ZERO_POINT = -128
EXPECTED_WEIGHT_SCALE = 0.010894655250012875
EXPECTED_WEIGHT_ZERO_POINT = 0
EXPECTED_OUTPUT_SCALE = 0.012775269336998463
EXPECTED_OUTPUT_ZERO_POINT = -128
EXPECTED_BIAS_SCALE = 0.00014517262752633542
EXPECTED_MULTIPLIER = 1561796795
EXPECTED_SHIFT = -6
# Recorded float32-intermediate regression; never normative.
FLOAT32_MULTIPLIER = 1561796736
FLOAT32_SHIFT = -6

PYTHON_VERSION = "3.14.4"
PACKAGE_VERSIONS = {
    "numpy": "2.5.4",
    "tflite": "2.18.0",
    "flatbuffers": "25.12.19",
    "ai-edge-litert": "2.3.0",
}


class ProbeFailure(RuntimeError):
    pass


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def f32(value: float) -> float:
    """Round a Python double to the nearest IEEE-754 binary32 value."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ProbeFailure(f"{label}: expected {expected!r}, got {actual!r}")
    print(f"CHECK_OK {label}={actual!r}")


def require_true(condition: bool, label: str) -> None:
    if not condition:
        raise ProbeFailure(f"check failed: {label}")
    print(f"CHECK_OK {label}")


def require_f32(actual: float, expected: float, label: str) -> None:
    if f32(float(actual)) != f32(float(expected)):
        raise ProbeFailure(
            f"{label}: expected float32 {f32(float(expected))!r}, "
            f"got {f32(float(actual))!r}"
        )
    print(f"CHECK_OK {label}={f32(float(actual))!r}")


def round_half_away_float(value: float) -> int:
    if value >= 0.0:
        base = math.floor(value)
        return base + 1 if value - base >= 0.5 else base
    base = math.ceil(value)
    return base - 1 if base - value >= 0.5 else base


def round_half_away_fraction(value: Fraction) -> int:
    numerator, denominator = value.numerator, value.denominator
    if numerator >= 0:
        return (2 * numerator + denominator) // (2 * denominator)
    return -((-2 * numerator + denominator) // (2 * denominator))


def quantize_multiplier(real_multiplier: float) -> tuple[int, int]:
    """TFLite QuantizeMultiplier over a double real multiplier."""
    if not math.isfinite(real_multiplier) or real_multiplier <= 0.0:
        raise ProbeFailure(
            f"real_multiplier must be finite and positive, got {real_multiplier!r}"
        )
    fraction, exponent = math.frexp(real_multiplier)
    q_fixed = round_half_away_float(fraction * (1 << 31))
    if q_fixed == (1 << 31):
        q_fixed //= 2
        exponent += 1
    if not 0 <= q_fixed <= (1 << 31) - 1:
        raise ProbeFailure(f"quantized multiplier out of range: {q_fixed}")
    if not -31 <= exponent <= 30:
        raise ProbeFailure(f"quantized shift out of range: {exponent}")
    return q_fixed, exponent


def check_environment(packages: tuple[str, ...]) -> dict[str, str]:
    current = ".".join(str(part) for part in sys.version_info[:3])
    if current != PYTHON_VERSION:
        raise ProbeFailure(
            f"python version mismatch: expected {PYTHON_VERSION}, got {current}"
        )
    versions = {"python": current}
    for package in packages:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ProbeFailure(
                f"required package missing: {package} (see "
                "artifacts/model-probe/README.md)"
            ) from exc
        expected = PACKAGE_VERSIONS[package]
        if version != expected:
            raise ProbeFailure(
                f"{package} version mismatch: expected {expected}, got {version}"
            )
        versions[package] = version
    print("ENV_OK " + " ".join(f"{name}={value}" for name, value in versions.items()))
    return versions


def require_file(path: Path, label: str) -> bytes:
    try:
        data = path.read_bytes()
    except FileNotFoundError as exc:
        raise ProbeFailure(
            f"{label} missing: {path}; download URL: "
            + (MODEL_URL if label == "model" else LICENSE_URL)
        ) from exc
    if not data:
        raise ProbeFailure(f"{label} is empty: {path}")
    return data


def require_model(path: Path) -> bytes:
    data = require_file(path, "model")
    if len(data) != EXPECTED_MODEL_BYTES:
        raise ProbeFailure(
            f"model size mismatch: expected {EXPECTED_MODEL_BYTES}, "
            f"got {len(data)} bytes"
        )
    actual = sha256_hex(data)
    if actual != EXPECTED_MODEL_SHA256:
        raise ProbeFailure(
            f"model sha256 mismatch: expected {EXPECTED_MODEL_SHA256}, got {actual}"
        )
    print(f"PIN_OK model sha256={actual} bytes={len(data)} path={path}")
    return data


def require_license(path: Path) -> bytes:
    data = require_file(path, "license")
    actual = sha256_hex(data)
    if actual != EXPECTED_LICENSE_SHA256:
        raise ProbeFailure(
            f"license sha256 mismatch: expected {EXPECTED_LICENSE_SHA256}, "
            f"got {actual}"
        )
    print(f"PIN_OK license sha256={actual} path={path}")
    return data


def load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ProbeFailure(f"result file missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ProbeFailure(f"result file is not valid JSON: {path}: {exc}") from exc


def _get(document: dict[str, Any], path: tuple[str, ...]) -> Any:
    current: Any = document
    for key in path:
        if not isinstance(current, dict) or key not in current:
            raise ProbeFailure(f"result missing field: {'.'.join(path)}")
        current = current[key]
    return current


def _brief(value: Any) -> str:
    if isinstance(value, (list, dict)):
        blob = json.dumps(value, sort_keys=True).encode("utf-8")
        return f"<{type(value).__name__} sha256={sha256_hex(blob)[:16]}>"
    return repr(value)


def compare_required(
    stored: dict[str, Any],
    fresh: dict[str, Any],
    paths: tuple[tuple[str, ...], ...],
) -> None:
    for path in paths:
        stored_value = _get(stored, path)
        fresh_value = _get(fresh, path)
        if stored_value != fresh_value:
            raise ProbeFailure(
                f"result mismatch at {'.'.join(path)}: "
                f"stored={_brief(stored_value)} fresh={_brief(fresh_value)}"
            )
    print(f"VERIFY_OK fields={len(paths)}")
