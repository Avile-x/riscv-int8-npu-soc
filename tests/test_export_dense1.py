#!/usr/bin/env python3
"""V2-T03-B tests for scripts/export_dense1.py.

Covers the rounding/saturation directed boundaries, canonical JSON rules,
shortest round-trip decimals, multiplier paths, the fixed layer extraction,
generate_reference construction/return-instance observation, the reference
schema, the 10-member package and determinism. Model-dependent tests use the
locally acquired E-20261025-15 evidence model and skip when it is absent.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import export_dense1
from export_dense1 import (
    ACTIVATION_SCALE_BITS,
    ACTIVATION_SCALE_TEXT,
    ARTIFACT_ROLES,
    BIAS_SCALE_BITS,
    BIAS_SCALE_TEXT,
    CONSERVATIVE_INT32_ACC_BOUND,
    EXPECTED_BIAS_SHA256,
    EXPECTED_INPUT_ZERO_POINT,
    EXPECTED_MODEL_INPUT_SCALE,
    EXPECTED_MULTIPLIER,
    EXPECTED_SHIFT,
    EXPECTED_WEIGHT_SHA256,
    FLOAT32_MULTIPLIER,
    FLOAT32_SHIFT,
    INPUT_SCALE_BITS,
    INPUT_SCALE_TEXT,
    LOCKED_X_Q,
    MANIFEST_HASH_NAME,
    MANIFEST_NAME,
    OUTPUT_SCALE_BITS,
    OUTPUT_SCALE_TEXT,
    PACKAGE_MEMBERS,
    REAL_MULTIPLIER_BITS,
    REAL_MULTIPLIER_TEXT,
    SOURCE_NOTICE,
    TENSOR_IDS,
    WEIGHT_SCALE_BITS,
    WEIGHT_SCALE_TEXT,
    ExportError,
    _extract_layer,
    _f32_bits,
    _round_half_away_float,
    _shortest_f32_decimal,
    _shortest_f64_decimal,
    _source_text,
    build_package,
    canonical_json_bytes,
    generate_reference,
    main,
    multiply_by_quantized_multiplier,
    quantize_multiplier,
    quantize_real,
)

MODEL_PATH = ROOT / "artifacts" / "E-20261025-15" / "hello_world_int8.tflite"
LICENSE_PATH = ROOT / "artifacts" / "E-20261025-15" / "LICENSE"
MODEL_AVAILABLE = MODEL_PATH.is_file() and LICENSE_PATH.is_file()
SKIP_MODEL = unittest.skipUnless(
    MODEL_AVAILABLE, "local E-20261025-15 model/license evidence absent"
)

HEX32 = re.compile(r"^[0-9a-f]{8}$")
HEX64 = re.compile(r"^[0-9a-f]{16}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
GENERATOR_COMMIT = "a" * 40


def _floats_in(value, path="$"):
    found = []
    if isinstance(value, float):
        found.append(path)
    elif isinstance(value, dict):
        for key, item in value.items():
            found.extend(_floats_in(item, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_floats_in(item, f"{path}[{index}]"))
    return found


def _rows_range_ok(rows, low, high):
    return all(
        isinstance(value, int) and not isinstance(value, bool)
        and low <= value <= high
        for row in rows
        for value in row
    )


def _round_half_even(value: float) -> int:
    return int(round(value))


def _truncate(value: float) -> int:
    return int(value)


def _clamp_before_zero_point(value: float, scale: float, zero_point: int) -> int:
    rounded = _round_half_away_float(value / scale)
    return max(-128, min(127, rounded)) + zero_point


class CanonicalJsonTests(unittest.TestCase):
    def test_sorted_keys_and_separators(self) -> None:
        data = canonical_json_bytes({"b": 2, "a": {"d": [1, 2], "c": "x"}})
        self.assertEqual(data, b'{"a":{"c":"x","d":[1,2]},"b":2}\n')

    def test_utf8_without_bom_and_single_lf(self) -> None:
        data = canonical_json_bytes({"notice": SOURCE_NOTICE})
        self.assertFalse(data.startswith(b"\xef\xbb\xbf"))
        self.assertTrue(data.endswith(b"\n"))
        self.assertFalse(data.endswith(b"\n\n"))
        self.assertEqual(json.loads(data.decode("utf-8"))["notice"], SOURCE_NOTICE)

    def test_rejects_float_at_any_depth(self) -> None:
        with self.assertRaises(ExportError):
            canonical_json_bytes({"a": 1.0})
        with self.assertRaises(ExportError):
            canonical_json_bytes({"a": {"b": [1, 2.5]}})

    def test_rejects_non_string_key(self) -> None:
        with self.assertRaises(ExportError):
            canonical_json_bytes({1: "x"})

    def test_rejects_nan_and_infinity(self) -> None:
        with self.assertRaises(ExportError):
            canonical_json_bytes({"a": math.nan})
        with self.assertRaises(ExportError):
            canonical_json_bytes({"a": math.inf})

    def test_strings_only_for_floats(self) -> None:
        data = canonical_json_bytes({"scale": "0.013325124"})
        self.assertEqual(data, b'{"scale":"0.013325124"}\n')


class ShortestDecimalTests(unittest.TestCase):
    def test_locked_scale_pairs(self) -> None:
        pairs = [
            (0.024480115622282028, INPUT_SCALE_BITS, INPUT_SCALE_TEXT),
            (0.01332512404769659, ACTIVATION_SCALE_BITS, ACTIVATION_SCALE_TEXT),
            (0.010894655250012875, WEIGHT_SCALE_BITS, WEIGHT_SCALE_TEXT),
            (0.012775269336998463, OUTPUT_SCALE_BITS, OUTPUT_SCALE_TEXT),
            (0.00014517262752633542, BIAS_SCALE_BITS, BIAS_SCALE_TEXT),
        ]
        for value, bits, text in pairs:
            with self.subTest(bits=bits):
                self.assertEqual(_f32_bits(value), bits)
                self.assertEqual(_shortest_f32_decimal(value), text)
                self.assertEqual(
                    export_dense1.struct.pack("<f", float(text)),
                    export_dense1.struct.pack("<f", value),
                )

    def test_shortest_f32_rejects_padded_forms(self) -> None:
        for padded in ("0.0133251240", "0.01332512400"):
            self.assertNotEqual(padded, _shortest_f32_decimal(
                0.01332512404769659
            ))

    def test_real_multiplier_decimal(self) -> None:
        value = (
            float(export_dense1._f32_from_bits(ACTIVATION_SCALE_BITS))
            * float(export_dense1._f32_from_bits(WEIGHT_SCALE_BITS))
            / float(export_dense1._f32_from_bits(OUTPUT_SCALE_BITS))
        )
        self.assertEqual(export_dense1._f64_bits(value), REAL_MULTIPLIER_BITS)
        self.assertEqual(_shortest_f64_decimal(value), REAL_MULTIPLIER_TEXT)

    def test_x_sequence_locked(self) -> None:
        expected = [
            "0", "0.39269908169872414", "0.7853981633974483",
            "1.1780972450961724", "1.5707963267948966",
            "1.9634954084936207", "2.356194490192345",
            "2.748893571891069", "3.141592653589793",
            "3.5342917352885173", "3.9269908169872414",
            "4.319689898685965", "4.71238898038469",
            "5.105088062083414", "5.497787143782138",
            "5.890486225480862",
        ]
        values = [2.0 * math.pi * i / 16.0 for i in range(16)]
        self.assertEqual([_shortest_f64_decimal(v) for v in values], expected)


class RoundingTests(unittest.TestCase):
    def test_half_away_boundaries(self) -> None:
        cases = [
            (0.5, 1), (1.5, 2), (2.5, 3),
            (-0.5, -1), (-1.5, -2), (-2.5, -3),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(_round_half_away_float(value), expected)

    def test_fraction_rounding_matches_boundaries(self) -> None:
        for value, expected in [
            (0.5, 1), (1.5, 2), (2.5, 3),
            (-0.5, -1), (-1.5, -2), (-2.5, -3),
        ]:
            with self.subTest(value=value):
                self.assertEqual(
                    export_dense1._round_half_away_fraction(
                        Fraction(value)
                    ),
                    expected,
                )

    def test_half_even_replacement_detected(self) -> None:
        cases = [(0.5, 0), (1.5, 2), (2.5, 2), (-0.5, 0), (-1.5, -2),
                 (-2.5, -2)]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(_round_half_even(value), expected)
        differing = [
            value for value in (0.5, 1.5, 2.5, -0.5, -1.5, -2.5)
            if _round_half_even(value) != _round_half_away_float(value)
        ]
        self.assertEqual(len(differing), 4)

    def test_truncation_replacement_detected(self) -> None:
        differing = [
            value for value in (0.5, 1.5, 2.5, -0.5, -1.5, -2.5)
            if _truncate(value) != _round_half_away_float(value)
        ]
        self.assertEqual(len(differing), 6)

    def test_quantize_real_uses_half_away(self) -> None:
        self.assertEqual(quantize_real(0.5, 1.0, 0), 1)
        self.assertEqual(quantize_real(2.5, 1.0, 0), 3)
        self.assertEqual(quantize_real(-2.5, 1.0, 0), -3)


class SaturationTests(unittest.TestCase):
    def test_five_boundaries(self) -> None:
        scale = EXPECTED_MODEL_INPUT_SCALE
        zero_point = EXPECTED_INPUT_ZERO_POINT
        cases = [
            (0.0, -128), (255.0, 127), (256.0, 127),
            (-1.0, -128), (254.5, 127),
        ]
        for quotient, expected in cases:
            with self.subTest(quotient=quotient):
                value = quotient * scale
                self.assertEqual(value / scale, quotient)
                self.assertEqual(
                    quantize_real(value, scale, zero_point), expected
                )

    def test_clamp_before_zero_point_rejected(self) -> None:
        scale = EXPECTED_MODEL_INPUT_SCALE
        zero_point = EXPECTED_INPUT_ZERO_POINT
        for quotient in (255.0, 256.0, -1.0, 254.5):
            with self.subTest(quotient=quotient):
                self.assertNotEqual(
                    _clamp_before_zero_point(quotient * scale, scale,
                                            zero_point),
                    quantize_real(quotient * scale, scale, zero_point),
                )
        self.assertEqual(
            _clamp_before_zero_point(256.0 * scale, scale, zero_point), -1
        )
        self.assertEqual(
            _clamp_before_zero_point(-1.0 * scale, scale, zero_point), -129
        )

    def test_half_even_and_truncation_rejected_at_254_5(self) -> None:
        scale = EXPECTED_MODEL_INPUT_SCALE
        zero_point = EXPECTED_INPUT_ZERO_POINT
        value = 254.5 * scale
        self.assertEqual(quantize_real(value, scale, zero_point), 127)
        for wrong_round in (_round_half_even, _truncate):
            wrong = max(-128, min(127, wrong_round(value / scale))) + zero_point
            self.assertNotEqual(wrong, 127)


class MultiplierTests(unittest.TestCase):
    def test_double_path(self) -> None:
        value = (
            float(export_dense1._f32_from_bits(ACTIVATION_SCALE_BITS))
            * float(export_dense1._f32_from_bits(WEIGHT_SCALE_BITS))
            / float(export_dense1._f32_from_bits(OUTPUT_SCALE_BITS))
        )
        self.assertEqual(quantize_multiplier(value),
                         (EXPECTED_MULTIPLIER, EXPECTED_SHIFT))

    def test_float32_path_is_rejected_counterexample(self) -> None:
        value = float(
            np.float32(
                np.float32(0.01332512404769659)
                * np.float32(0.010894655250012875)
                / np.float32(0.012775269336998463)
            )
        )
        self.assertEqual(quantize_multiplier(value),
                         (FLOAT32_MULTIPLIER, FLOAT32_SHIFT))
        self.assertNotEqual(FLOAT32_MULTIPLIER, EXPECTED_MULTIPLIER)

    def test_invalid_real_multiplier(self) -> None:
        for value in (0.0, -1.0, math.inf, math.nan):
            with self.subTest(value=value):
                with self.assertRaises(ExportError):
                    quantize_multiplier(value)

    def test_special_doubling_high_mul(self) -> None:
        self.assertEqual(
            export_dense1._saturating_rounding_doubling_high_mul(
                -(1 << 31), -(1 << 31)
            ),
            (1 << 31) - 1,
        )

    def test_multiply_by_quantized_multiplier(self) -> None:
        value = multiply_by_quantized_multiplier(
            1000, EXPECTED_MULTIPLIER, EXPECTED_SHIFT
        )
        expected = export_dense1._rounding_divide_by_pot(
            export_dense1._saturating_rounding_doubling_high_mul(
                1000, EXPECTED_MULTIPLIER
            ),
            6,
        )
        self.assertEqual(value, expected)


class SourceTextTests(unittest.TestCase):
    def test_source_text_shape(self) -> None:
        text = _source_text()
        self.assertTrue(text.endswith(b"\n"))
        self.assertNotIn(b"\r", text)
        self.assertFalse(text.startswith(b"\xef\xbb\xbf"))
        decoded = text.decode("utf-8")
        lines = decoded.splitlines()
        keys = [line.split("=", 1)[0] for line in lines]
        self.assertEqual(keys, [
            "repo", "commit", "model_path", "model_sha256", "model_bytes",
            "license_id", "license_sha256", "model_url", "license_url",
            "notice",
        ])
        self.assertNotIn("license_path", keys)
        self.assertTrue(lines[-1].endswith(SOURCE_NOTICE))
        self.assertNotIn(str(ROOT), decoded)

    def test_source_text_deterministic(self) -> None:
        self.assertEqual(_source_text(), _source_text())


@SKIP_MODEL
class ModelContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reference, cls.interpreter = generate_reference(
            MODEL_PATH, LICENSE_PATH
        )
        cls.raw = MODEL_PATH.read_bytes()
        cls.layer = _extract_layer(cls.raw)

    def test_fixed_layer_and_tensor_ids(self) -> None:
        self.assertEqual(TENSOR_IDS, {
            "input": 7, "weight": 4, "bias": 3, "output": 8,
        })
        self.assertEqual(self.layer.weight_index, 4)
        self.assertEqual(self.layer.bias_index, 3)
        self.assertEqual(self.layer.output_index, 8)
        self.assertEqual(self.layer.activation_index, 7)
        self.assertEqual(self.layer.input_index, 0)

    def test_scale_bits_and_zero_points(self) -> None:
        self.assertEqual(_f32_bits(self.layer.input_scale),
                         ACTIVATION_SCALE_BITS)
        self.assertEqual(_f32_bits(self.layer.weight_scale),
                         WEIGHT_SCALE_BITS)
        self.assertEqual(_f32_bits(self.layer.output_scale), OUTPUT_SCALE_BITS)
        self.assertEqual(_f32_bits(self.layer.bias_scale), BIAS_SCALE_BITS)
        self.assertEqual(_f32_bits(self.layer.model_input_scale),
                         INPUT_SCALE_BITS)
        self.assertEqual(self.layer.input_zero_point, -128)
        self.assertEqual(self.layer.weight_zero_point, 0)
        self.assertEqual(self.layer.output_zero_point, -128)
        self.assertEqual(self.layer.model_input_zero_point, -128)

    def test_tensor_hashes(self) -> None:
        self.assertEqual(export_dense1._sha256(self.layer.weight_bytes),
                         EXPECTED_WEIGHT_SHA256)
        self.assertEqual(export_dense1._sha256(self.layer.bias_bytes),
                         EXPECTED_BIAS_SHA256)

    def test_reference_top_level_schema(self) -> None:
        self.assertEqual(
            set(self.reference),
            {"schema", "layer", "input", "quant", "output", "checks",
             "toolchain"},
        )
        self.assertEqual(self.reference["schema"], "v2-reference/1")
        self.assertEqual(set(self.reference["layer"]),
                         {"name", "input_features", "output_features"})
        self.assertEqual(
            set(self.reference["input"]),
            {"model_input", "x", "x_q", "activation"},
        )
        self.assertEqual(
            set(self.reference["quant"]),
            {"input", "weight", "output", "bias", "real_multiplier"},
        )
        self.assertEqual(
            set(self.reference["output"]),
            {"raw_accum", "corrected_accum", "biased_accum",
             "exact_rational_output", "reference_output",
             "interpreter_output"},
        )
        self.assertEqual(
            set(self.reference["checks"]),
            {"output_mismatch_reference_vs_interpreter",
             "exact_rational_vs_interpreter_mismatch",
             "exact_rational_vs_reference_mismatch", "job_count",
             "reconstruction_mismatch", "bias_once_matches",
             "bias_per_tile_mismatch", "transposed_weight_diff_count"},
        )
        self.assertEqual(
            set(self.reference["toolchain"]),
            {"python", "numpy", "tflite", "flatbuffers", "ai_edge_litert",
             "interpreter", "probe_script", "probe_commit"},
        )

    def test_reference_quant_and_input(self) -> None:
        model_input = self.reference["input"]["model_input"]
        self.assertEqual(
            set(model_input),
            {"scale_bits", "scale", "zero_point", "dtype"},
        )
        self.assertEqual(model_input["scale_bits"], INPUT_SCALE_BITS)
        self.assertEqual(model_input["scale"], INPUT_SCALE_TEXT)
        self.assertEqual(model_input["zero_point"], -128)
        self.assertEqual(model_input["dtype"], "int8")
        self.assertEqual(self.reference["input"]["x_q"], LOCKED_X_Q)
        activation = self.reference["input"]["activation"]
        self.assertEqual(activation["shape"], [16, 16])
        self.assertEqual(activation["dtype"], "int8")
        self.assertTrue(_rows_range_ok(activation["rows"], -128, 127))
        self.assertEqual(len(activation["rows"]), 16)
        self.assertEqual(len(activation["rows"][0]), 16)
        for name, bits, text, zero_point, dtype in (
            ("input", ACTIVATION_SCALE_BITS, ACTIVATION_SCALE_TEXT, -128,
             "int8"),
            ("weight", WEIGHT_SCALE_BITS, WEIGHT_SCALE_TEXT, 0, "int8"),
            ("output", OUTPUT_SCALE_BITS, OUTPUT_SCALE_TEXT, -128, "int8"),
            ("bias", BIAS_SCALE_BITS, BIAS_SCALE_TEXT, 0, "int32"),
        ):
            with self.subTest(name=name):
                entry = self.reference["quant"][name]
                self.assertEqual(
                    set(entry),
                    {"scale_bits", "scale", "zero_point", "dtype"},
                )
                self.assertEqual(entry["scale_bits"], bits)
                self.assertEqual(entry["scale"], text)
                self.assertEqual(entry["zero_point"], zero_point)
                self.assertEqual(entry["dtype"], dtype)
                self.assertTrue(HEX32.match(entry["scale_bits"]))
        real = self.reference["quant"]["real_multiplier"]
        self.assertEqual(
            set(real),
            {"bits", "decimal", "quantized_multiplier", "quantized_shift"},
        )
        self.assertTrue(HEX64.match(real["bits"]))
        self.assertEqual(real["bits"], REAL_MULTIPLIER_BITS)
        self.assertEqual(real["decimal"], REAL_MULTIPLIER_TEXT)
        self.assertEqual(real["quantized_multiplier"], EXPECTED_MULTIPLIER)
        self.assertEqual(real["quantized_shift"], EXPECTED_SHIFT)

    def test_reference_outputs_and_checks(self) -> None:
        for name, low, high in (
            ("raw_accum", -(1 << 31), (1 << 31) - 1),
            ("corrected_accum", -(1 << 31), (1 << 31) - 1),
            ("biased_accum", -(1 << 31), (1 << 31) - 1),
            ("exact_rational_output", -128, 127),
            ("reference_output", -128, 127),
            ("interpreter_output", -128, 127),
        ):
            with self.subTest(name=name):
                entry = self.reference["output"][name]
                self.assertEqual(
                    set(entry), {"shape", "dtype", "rows"}
                )
                self.assertEqual(entry["shape"], [16, 16])
                self.assertEqual(
                    entry["dtype"],
                    "int8" if low == -128 else "int32",
                )
                self.assertTrue(_rows_range_ok(entry["rows"], low, high))
        self.assertLessEqual(
            int(np.max(np.abs(
                np.asarray(self.reference["output"]["biased_accum"]["rows"])
            ))),
            CONSERVATIVE_INT32_ACC_BOUND,
        )
        checks = self.reference["checks"]
        self.assertEqual(checks["output_mismatch_reference_vs_interpreter"], 0)
        self.assertEqual(checks["exact_rational_vs_interpreter_mismatch"], 0)
        self.assertEqual(checks["exact_rational_vs_reference_mismatch"], 0)
        self.assertEqual(checks["job_count"], 64)
        self.assertEqual(checks["reconstruction_mismatch"], 0)
        self.assertEqual(checks["bias_once_matches"], 256)
        self.assertEqual(checks["bias_per_tile_mismatch"], 224)
        self.assertEqual(checks["transposed_weight_diff_count"], 16)
        self.assertEqual(
            self.reference["output"]["reference_output"]["rows"],
            self.reference["output"]["interpreter_output"]["rows"],
        )
        self.assertEqual(
            self.reference["output"]["exact_rational_output"]["rows"],
            self.reference["output"]["interpreter_output"]["rows"],
        )

    def test_reference_has_no_json_floats(self) -> None:
        self.assertEqual(_floats_in(self.reference), [])
        canonical_json_bytes(self.reference)

    def test_generate_reference_returns_real_instance(self) -> None:
        self.assertIsInstance(
            self.interpreter, export_dense1.litert_interpreter.Interpreter
        )

    def test_observed_construction_and_returned_instance(self) -> None:
        real = export_dense1.litert_interpreter.Interpreter
        calls = []
        instances = []

        def proxy(**kwargs):
            calls.append(dict(kwargs))
            instance = real(**kwargs)
            instances.append(instance)
            return instance

        with mock.patch.object(
            export_dense1.litert_interpreter, "Interpreter", new=proxy
        ):
            reference, interpreter = generate_reference(
                MODEL_PATH, LICENSE_PATH
            )
        self.assertEqual(len(calls), 1)
        kwargs = calls[0]
        self.assertEqual(kwargs["model_path"], str(MODEL_PATH))
        self.assertEqual(
            kwargs["experimental_op_resolver_type"],
            export_dense1.litert_interpreter.OpResolverType.BUILTIN_REF,
        )
        self.assertIs(kwargs["experimental_preserve_all_tensors"], True)
        self.assertNotIn("experimental_delegates", kwargs)
        self.assertNotIn("delegates", kwargs)
        self.assertIs(interpreter, instances[0])
        self.assertEqual(reference["checks"], self.reference["checks"])
        self.assertEqual(
            canonical_json_bytes(reference), canonical_json_bytes(self.reference)
        )
        self.assertIsInstance(interpreter, real)

    def test_parse_not_reached_before_hash_verification(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tampered = Path(temp) / "tampered.tflite"
            raw = bytearray(MODEL_PATH.read_bytes())
            raw[len(raw) // 2] ^= 0x01
            tampered.write_bytes(bytes(raw))
            with mock.patch.object(
                export_dense1,
                "_load_model_tensors",
                side_effect=AssertionError("parsed before hash check"),
            ):
                with self.assertRaises(ExportError):
                    generate_reference(tampered, LICENSE_PATH)

    def test_wrong_license_rejected_before_parse(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            wrong = Path(temp) / "LICENSE"
            wrong.write_bytes(b"not the apache license\n")
            with mock.patch.object(
                export_dense1,
                "_load_model_tensors",
                side_effect=AssertionError("parsed before license check"),
            ):
                with self.assertRaises(ExportError):
                    generate_reference(MODEL_PATH, wrong)


@SKIP_MODEL
class PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temp.name)
        cls.out_a = cls.root / "a"
        cls.out_b = cls.root / "b"
        cls.summary_a = build_package(
            MODEL_PATH, LICENSE_PATH, cls.out_a, GENERATOR_COMMIT
        )
        cls.summary_b = build_package(
            MODEL_PATH, LICENSE_PATH, cls.out_b, GENERATOR_COMMIT
        )
        cls.manifest_bytes = (cls.out_a / MANIFEST_NAME).read_bytes()
        cls.manifest = json.loads(cls.manifest_bytes)
        cls.reference_bytes = (cls.out_a / "dense_1_reference.json").read_bytes()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temp.cleanup()

    def test_package_members_exactly_ten(self) -> None:
        names = {path.name for path in self.out_a.iterdir()}
        self.assertEqual(names, PACKAGE_MEMBERS)
        self.assertEqual(len(names), 10)
        self.assertEqual(
            names,
            set(ARTIFACT_ROLES) | {MANIFEST_NAME, MANIFEST_HASH_NAME},
        )

    def test_deterministic_rebuild(self) -> None:
        for name in PACKAGE_MEMBERS:
            with self.subTest(name=name):
                self.assertEqual(
                    (self.out_a / name).read_bytes(),
                    (self.out_b / name).read_bytes(),
                )
        self.assertEqual(self.summary_a["manifest_sha256"],
                         self.summary_b["manifest_sha256"])

    def test_manifest_hash_file(self) -> None:
        text = (self.out_a / MANIFEST_HASH_NAME).read_text(encoding="utf-8")
        self.assertTrue(
            re.fullmatch(
                r"[0-9a-f]{64}  dense_1_manifest\.json\n", text
            )
        )
        self.assertEqual(
            text, f"{export_dense1._sha256(self.manifest_bytes)}  "
                  f"dense_1_manifest.json\n"
        )

    def test_manifest_schema_and_fixed_fields(self) -> None:
        manifest = self.manifest
        self.assertEqual(
            set(manifest),
            {"schema", "source", "layer", "layout", "quant", "tensors",
             "batches", "artifacts", "generator", "reference", "consumers"},
        )
        self.assertEqual(manifest["schema"], "v2-model-export/1")
        self.assertEqual(
            set(manifest["source"]),
            {"repo", "commit", "model_path", "model_sha256", "model_bytes",
             "license_id", "license_path", "license_sha256",
             "training_script_sha256", "quantization_script_sha256"},
        )
        self.assertTrue(COMMIT.match(manifest["source"]["commit"]))
        self.assertEqual(manifest["source"]["model_bytes"], 2704)
        self.assertEqual(
            set(manifest["layer"]),
            {"name", "op", "activation", "input_features",
             "output_features", "tensor_ids"},
        )
        self.assertEqual(manifest["layer"]["name"], "sequential/dense_1")
        self.assertEqual(manifest["layer"]["op"], "FULLY_CONNECTED")
        self.assertEqual(manifest["layer"]["activation"], "RELU")
        self.assertEqual(
            manifest["layer"]["tensor_ids"],
            {"input": 7, "weight": 4, "bias": 3, "output": 8},
        )
        self.assertEqual(
            set(manifest["layout"]),
            {"activation", "weight", "output", "tile_m", "tile_n", "tile_k",
             "transposed_weight_rule"},
        )
        self.assertEqual(manifest["layout"]["weight"], "tflite_out_in")
        self.assertEqual(manifest["layout"]["transposed_weight_rule"],
                         "B[k][n]=W[n][k]")
        self.assertEqual(
            manifest["batches"], {"formal": 16, "smoke": 4, "fill": 1}
        )
        self.assertEqual(
            manifest["consumers"],
            ["V2-T03-B", "V2-T04", "human-review"],
        )
        self.assertEqual(manifest["generator"]["commit"], GENERATOR_COMMIT)
        self.assertEqual(
            set(manifest["generator"]),
            {"name", "version", "commit", "python", "numpy", "litert"},
        )
        self.assertEqual(manifest["reference"]["resolver"], "BUILTIN_REF")
        self.assertIs(manifest["reference"]["raw_exact"], True)
        self.assertIs(manifest["reference"]["final_int8_bit_exact"], True)
        self.assertLessEqual(
            manifest["reference"]["exact_rational_tolerance_lsb"], 1
        )

    def test_manifest_quant(self) -> None:
        quant = self.manifest["quant"]
        self.assertEqual(
            set(quant),
            {"input", "weight", "output", "bias", "real_multiplier",
             "quantized_multiplier", "quantized_shift",
             "float32_counterexample"},
        )
        for name, bits, text, zero_point in (
            ("input", ACTIVATION_SCALE_BITS, ACTIVATION_SCALE_TEXT, -128),
            ("weight", WEIGHT_SCALE_BITS, WEIGHT_SCALE_TEXT, 0),
            ("output", OUTPUT_SCALE_BITS, OUTPUT_SCALE_TEXT, -128),
        ):
            with self.subTest(name=name):
                entry = quant[name]
                self.assertEqual(
                    set(entry), {"scale_bits", "scale", "zero_point"}
                )
                self.assertEqual(entry["scale_bits"], bits)
                self.assertEqual(entry["scale"], text)
                self.assertEqual(entry["zero_point"], zero_point)
        self.assertEqual(
            set(quant["bias"]),
            {"dtype", "scale_bits", "scale", "zero_point"},
        )
        self.assertEqual(quant["bias"]["dtype"], "int32")
        self.assertEqual(quant["bias"]["scale_bits"], BIAS_SCALE_BITS)
        self.assertEqual(quant["bias"]["zero_point"], 0)
        real = quant["real_multiplier"]
        self.assertEqual(set(real), {"bits", "decimal"})
        self.assertEqual(real["bits"], REAL_MULTIPLIER_BITS)
        self.assertEqual(real["decimal"], REAL_MULTIPLIER_TEXT)
        self.assertEqual(quant["quantized_multiplier"], EXPECTED_MULTIPLIER)
        self.assertEqual(quant["quantized_shift"], EXPECTED_SHIFT)
        counterexample = quant["float32_counterexample"]
        self.assertEqual(counterexample["quantized_multiplier"],
                         FLOAT32_MULTIPLIER)
        self.assertEqual(counterexample["quantized_shift"], FLOAT32_SHIFT)
        self.assertIs(counterexample["rejected"], True)

    def test_manifest_tensors_and_artifacts(self) -> None:
        tensors = self.manifest["tensors"]
        self.assertEqual(
            set(tensors), {"weight", "bias", "input_p16", "output_p16"}
        )
        for name, shape, dtype, size in (
            ("weight", [16, 16], "int8", 256),
            ("bias", [16], "int32", 64),
            ("input_p16", [16, 16], "int8", 256),
            ("output_p16", [16, 16], "int8", 256),
        ):
            with self.subTest(name=name):
                entry = tensors[name]
                self.assertEqual(
                    set(entry), {"shape", "dtype", "bytes", "sha256"}
                )
                self.assertEqual(entry["shape"], shape)
                self.assertEqual(entry["dtype"], dtype)
                self.assertEqual(entry["bytes"], size)
                self.assertTrue(re.fullmatch(r"[0-9a-f]{64}",
                                             entry["sha256"]))
        self.assertEqual(tensors["weight"]["sha256"], EXPECTED_WEIGHT_SHA256)
        self.assertEqual(tensors["bias"]["sha256"], EXPECTED_BIAS_SHA256)
        artifacts = self.manifest["artifacts"]
        self.assertEqual(len(artifacts), 8)
        names = [item["name"] for item in artifacts]
        self.assertEqual(names, sorted(names))
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), set(ARTIFACT_ROLES))
        self.assertNotIn(MANIFEST_NAME, names)
        self.assertNotIn(MANIFEST_HASH_NAME, names)
        for item in artifacts:
            with self.subTest(name=item["name"]):
                self.assertEqual(
                    set(item), {"name", "path", "role", "bytes", "sha256"}
                )
                self.assertEqual(item["path"], item["name"])
                self.assertEqual(item["role"], ARTIFACT_ROLES[item["name"]])
                data = (self.out_a / item["name"]).read_bytes()
                self.assertEqual(item["bytes"], len(data))
                self.assertEqual(item["sha256"],
                                 export_dense1._sha256(data))

    def test_manifest_has_no_floats(self) -> None:
        self.assertEqual(_floats_in(self.manifest), [])
        self.assertEqual(
            json.loads(self.manifest_bytes.decode("utf-8")), self.manifest
        )

    def test_reference_file_is_canonical(self) -> None:
        reference = json.loads(self.reference_bytes.decode("utf-8"))
        self.assertEqual(canonical_json_bytes(reference), self.reference_bytes)
        self.assertEqual(reference["schema"], "v2-reference/1")
        self.assertEqual(
            reference["toolchain"]["interpreter"],
            {"op_resolver": "BUILTIN_REF", "preserve_all_tensors": True},
        )

    def test_binary_payloads(self) -> None:
        weights = (self.out_a / "dense_1_weights.bin").read_bytes()
        transposed = (self.out_a / "dense_1_weight_transposed.bin").read_bytes()
        bias = (self.out_a / "dense_1_bias.bin").read_bytes()
        activation = (self.out_a / "dense_1_input_p16.bin").read_bytes()
        output = (self.out_a / "dense_1_output_p16.bin").read_bytes()
        self.assertEqual(len(weights), 256)
        self.assertEqual(len(transposed), 256)
        self.assertEqual(len(bias), 64)
        self.assertEqual(len(activation), 256)
        self.assertEqual(len(output), 256)
        self.assertEqual(export_dense1._sha256(weights),
                         EXPECTED_WEIGHT_SHA256)
        self.assertEqual(export_dense1._sha256(bias), EXPECTED_BIAS_SHA256)
        w = np.frombuffer(weights, dtype=np.int8).reshape(16, 16)
        b = np.frombuffer(transposed, dtype=np.int8).reshape(16, 16)
        self.assertTrue(np.array_equal(b, w.T))
        self.assertFalse(np.array_equal(b, w))
        reference = json.loads(self.reference_bytes.decode("utf-8"))
        self.assertEqual(
            np.frombuffer(activation, dtype=np.int8).reshape(16, 16).tolist(),
            reference["input"]["activation"]["rows"],
        )
        self.assertEqual(
            np.frombuffer(output, dtype=np.int8).reshape(16, 16).tolist(),
            reference["output"]["interpreter_output"]["rows"],
        )
        layer = _extract_layer(MODEL_PATH.read_bytes())
        self.assertEqual(
            np.frombuffer(bias, dtype="<i4").tolist(), layer.bias.tolist()
        )
        self.assertEqual(
            bias, np.asarray(layer.bias, dtype="<i4").tobytes()
        )

    def test_license_member_is_exact_copy(self) -> None:
        self.assertEqual(
            (self.out_a / "LICENSE.tflite-micro").read_bytes(),
            LICENSE_PATH.read_bytes(),
        )

    def test_source_member(self) -> None:
        self.assertEqual(
            (self.out_a / "SOURCE.tflite-micro").read_bytes(),
            _source_text(),
        )

    def test_non_empty_output_dir_rejected(self) -> None:
        with self.assertRaises(ExportError):
            export_dense1._write_package(self.out_a, {}, {})

    def test_missing_model_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(export_dense1.ExportEnvironmentError):
                build_package(Path(temp) / "absent.tflite", LICENSE_PATH,
                              Path(temp) / "out", GENERATOR_COMMIT)

    def test_main_consumes_verified_cache_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            cache = temp / "cache"
            model_target = (
                cache / "sha256" / export_dense1.EXPECTED_MODEL_SHA256
                / export_dense1.MODEL_CACHE_NAME
            )
            license_target = (
                cache / "sha256" / export_dense1.EXPECTED_LICENSE_SHA256
                / export_dense1.LICENSE_CACHE_NAME
            )
            model_target.parent.mkdir(parents=True)
            license_target.parent.mkdir(parents=True)
            shutil.copyfile(MODEL_PATH, model_target)
            shutil.copyfile(LICENSE_PATH, license_target)
            out = temp / "export"
            code = main([
                "--cache-root", str(cache),
                "--output-dir", str(out),
                "--generator-commit", GENERATOR_COMMIT,
            ])
            self.assertEqual(code, 0)
            self.assertEqual(
                {path.name for path in out.iterdir()}, PACKAGE_MEMBERS
            )
            for name in PACKAGE_MEMBERS:
                self.assertEqual(
                    (out / name).read_bytes(),
                    (self.out_a / name).read_bytes(),
                )

    def test_main_missing_cache_returns_three(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            code = main([
                "--cache-root", str(temp / "cache"),
                "--output-dir", str(temp / "export"),
                "--generator-commit", GENERATOR_COMMIT,
            ])
            self.assertEqual(code, 3)
            self.assertFalse((temp / "export").exists())

    def test_main_wrong_model_size_returns_one(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            cache = temp / "cache"
            model_target = (
                cache / "sha256" / export_dense1.EXPECTED_MODEL_SHA256
                / export_dense1.MODEL_CACHE_NAME
            )
            license_target = (
                cache / "sha256" / export_dense1.EXPECTED_LICENSE_SHA256
                / export_dense1.LICENSE_CACHE_NAME
            )
            model_target.parent.mkdir(parents=True)
            license_target.parent.mkdir(parents=True)
            model_target.write_bytes(MODEL_PATH.read_bytes()[:-1])
            shutil.copyfile(LICENSE_PATH, license_target)
            code = main([
                "--cache-root", str(cache),
                "--output-dir", str(temp / "export"),
                "--generator-commit", GENERATOR_COMMIT,
            ])
            self.assertEqual(code, 1)
            self.assertFalse((temp / "export").exists())

    def test_main_missing_dependency_returns_three(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            with mock.patch.object(
                export_dense1.importlib.metadata, "version",
                side_effect=export_dense1.importlib.metadata
                .PackageNotFoundError("numpy"),
            ):
                code = main([
                    "--cache-root", str(temp / "cache"),
                    "--output-dir", str(temp / "export"),
                    "--generator-commit", GENERATOR_COMMIT,
                ])
            self.assertEqual(code, 3)

    def test_main_bad_generator_commit_returns_one(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            code = main([
                "--cache-root", str(Path(temp) / "cache"),
                "--output-dir", str(Path(temp) / "export"),
                "--generator-commit", "ABC",
            ])
            self.assertEqual(code, 1)


class StartupAndGitErrorTests(unittest.TestCase):
    def test_missing_dependency_startup_exits_three(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-S", str(ROOT / "scripts" / "export_dense1.py"),
             "--help"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 3)
        self.assertIn("missing dependency: numpy", proc.stderr)
        self.assertNotIn("package output_dir", proc.stdout)
        self.assertNotIn("EXPORT_PASS", proc.stdout)

    def test_git_timeout_returns_two(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with mock.patch.object(
                export_dense1, "_check_environment", return_value={}
            ), mock.patch.object(
                export_dense1.subprocess, "run",
                side_effect=subprocess.TimeoutExpired(["git"], 10.0),
            ):
                code = main([
                    "--cache-root", str(Path(temp) / "cache"),
                    "--output-dir", str(Path(temp) / "export"),
                ])
            self.assertEqual(code, 2)
            self.assertFalse((Path(temp) / "export").exists())

    def test_git_tool_missing_returns_three(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with mock.patch.object(
                export_dense1, "_check_environment", return_value={}
            ), mock.patch.object(
                export_dense1.subprocess, "run",
                side_effect=FileNotFoundError("git"),
            ):
                code = main([
                    "--cache-root", str(Path(temp) / "cache"),
                    "--output-dir", str(Path(temp) / "export"),
                ])
            self.assertEqual(code, 3)
            self.assertFalse((Path(temp) / "export").exists())


if __name__ == "__main__":
    unittest.main()
