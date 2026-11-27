"""Tests for the V2-T03-B independent export checker."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_export as ce
import export_dense1


MODEL_PATH, LICENSE_PATH = ce._cache_paths(ce.DEFAULT_CACHE_ROOT)
CACHE_AVAILABLE = MODEL_PATH.is_file() and LICENSE_PATH.is_file()
GENERATOR_COMMIT = "a" * 40


class StrictJsonTests(unittest.TestCase):
    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaises(ce.CheckFailure) as ctx:
            ce.load_strict_json(b'{"a":1,"a":2}', "sample")
        self.assertEqual(ctx.exception.code, "SCHEMA_REJECT")

    def test_nan_constant_rejected(self) -> None:
        with self.assertRaises(ce.CheckFailure) as ctx:
            ce.load_strict_json(b'{"a":NaN}', "sample")
        self.assertEqual(ctx.exception.code, "FORMAT_REJECT")

    def test_bom_rejected(self) -> None:
        with self.assertRaises(ce.CheckFailure) as ctx:
            ce.load_strict_json(b'\xef\xbb\xbf{"a":1}', "sample")
        self.assertEqual(ctx.exception.code, "FORMAT_REJECT")

    def test_non_object_rejected(self) -> None:
        with self.assertRaises(ce.CheckFailure) as ctx:
            ce.load_strict_json(b'[1,2]', "sample")
        self.assertEqual(ctx.exception.code, "SCHEMA_REJECT")

    def test_canonical_bytes_rejects_float(self) -> None:
        with self.assertRaises(ce.CheckFailure) as ctx:
            ce.canonical_bytes({"scale": 0.1})
        self.assertEqual(ctx.exception.code, "FORMAT_REJECT")

    def test_canonical_bytes_sorted_lf(self) -> None:
        data = ce.canonical_bytes({"b": 1, "a": [2, 3]})
        self.assertEqual(data, b'{"a":[2,3],"b":1}\n')


class DecimalFormatTests(unittest.TestCase):
    def test_shortest_f32_pairs(self) -> None:
        for bits, text in (
            (ce.INPUT_SCALE_BITS, ce.INPUT_SCALE_TEXT),
            (ce.ACTIVATION_SCALE_BITS, ce.ACTIVATION_SCALE_TEXT),
            (ce.WEIGHT_SCALE_BITS, ce.WEIGHT_SCALE_TEXT),
            (ce.OUTPUT_SCALE_BITS, ce.OUTPUT_SCALE_TEXT),
            (ce.BIAS_SCALE_BITS, ce.BIAS_SCALE_TEXT),
        ):
            self.assertEqual(ce._shortest_f32(ce._f32_from_bits(bits)), text)

    def test_shortest_f64_pair(self) -> None:
        self.assertEqual(
            ce._shortest_f64(float(ce.REAL_MULTIPLIER_TEXT)),
            ce.REAL_MULTIPLIER_TEXT,
        )

    def test_non_shortest_format_rejected(self) -> None:
        with self.assertRaises(ce.CheckFailure) as ctx:
            ce._require_shortest_f32(
                ce.INPUT_SCALE_BITS, "0.02448012", "scale"
            )
        self.assertEqual(ctx.exception.code, "FORMAT_REJECT")

    def test_non_string_format_rejected(self) -> None:
        with self.assertRaises(ce.CheckFailure) as ctx:
            ce._require_shortest_f32(
                ce.INPUT_SCALE_BITS, 0.024480116, "scale"
            )
        self.assertEqual(ctx.exception.code, "SCHEMA_REJECT")


class ConstructionReasonTests(unittest.TestCase):
    def _kwargs(self) -> dict[str, object]:
        return {
            "model_path": "/verified/model.tflite",
            "experimental_op_resolver_type":
                ce.export_dense1.litert_interpreter.OpResolverType.BUILTIN_REF,
            "experimental_preserve_all_tensors": True,
        }

    def test_correct_record_accepted(self) -> None:
        instance = object()
        record = ce.ConstructionRecord(self._kwargs(), instance)
        self.assertEqual(
            ce._construction_reasons(
                [record], instance, Path("/verified/model.tflite")
            ),
            [],
        )

    def test_zero_and_two_records_rejected(self) -> None:
        instance = object()
        for records in ([], [ce.ConstructionRecord(self._kwargs(), instance),
                              ce.ConstructionRecord(self._kwargs(), instance)]):
            reasons = ce._construction_reasons(
                records, instance, Path("/verified/model.tflite")
            )
            self.assertTrue(any("observed=" in reason for reason in reasons))

    def test_wrong_resolver_rejected(self) -> None:
        kwargs = self._kwargs()
        kwargs["experimental_op_resolver_type"] = (
            ce.export_dense1.litert_interpreter.OpResolverType.BUILTIN
        )
        instance = object()
        reasons = ce._construction_reasons(
            [ce.ConstructionRecord(kwargs, instance)], instance,
            Path("/verified/model.tflite"),
        )
        self.assertTrue(any("resolver=" in reason for reason in reasons))

    def test_preserve_false_rejected(self) -> None:
        kwargs = self._kwargs()
        kwargs["experimental_preserve_all_tensors"] = False
        instance = object()
        reasons = ce._construction_reasons(
            [ce.ConstructionRecord(kwargs, instance)], instance,
            Path("/verified/model.tflite"),
        )
        self.assertTrue(any("preserve=False" in reason for reason in reasons))

    def test_model_content_and_delegates_rejected(self) -> None:
        for key, value in (
            ("model_content", b"bytes"),
            ("experimental_delegates", ["alias"]),
        ):
            kwargs = self._kwargs()
            kwargs[key] = value
            instance = object()
            reasons = ce._construction_reasons(
                [ce.ConstructionRecord(kwargs, instance)], instance,
                Path("/verified/model.tflite"),
            )
            self.assertTrue(reasons, key)

    def test_wrong_path_and_instance_rejected(self) -> None:
        record = ce.ConstructionRecord(self._kwargs(), object())
        reasons = ce._construction_reasons(
            [record], object(), Path("/other/model.tflite")
        )
        self.assertTrue(any("model_path=" in reason for reason in reasons))
        self.assertTrue(any("UNOBSERVED" in reason for reason in reasons))

    def test_proxy_restored_without_alias(self) -> None:
        had_alias = hasattr(export_dense1, "Interpreter")
        proxy = lambda **kwargs: None
        original, original_alias = ce._install_proxy(proxy)
        try:
            self.assertIs(export_dense1.litert_interpreter.Interpreter, proxy)
        finally:
            ce._restore_proxy(original, original_alias)
        self.assertIs(export_dense1.litert_interpreter.Interpreter, original)
        self.assertEqual(hasattr(export_dense1, "Interpreter"), had_alias)


@unittest.skipUnless(CACHE_AVAILABLE, "verified offline cache is missing")
class PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.package = Path(cls._tmp.name) / "package"
        cls.package.mkdir()
        export_dense1.build_package(
            MODEL_PATH, LICENSE_PATH, cls.package, GENERATOR_COMMIT
        )
        cls.data = ce.verify_package(cls.package)

    def copy_package(self) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target = Path(tmp.name) / "package"
        shutil.copytree(self.package, target)
        return target

    def rewrite_manifest(self, package: Path, manifest: dict,
                         fix_hash: bool = False) -> None:
        data = ce.canonical_bytes(manifest)
        (package / ce.MANIFEST_NAME).write_bytes(data)
        if fix_hash:
            (package / ce.MANIFEST_HASH_NAME).write_text(
                f"{ce._sha256(data)}  {ce.MANIFEST_NAME}\n", encoding="utf-8"
            )

    def rewrite_reference(self, package: Path, reference: dict) -> None:
        (package / "dense_1_reference.json").write_bytes(
            ce.canonical_bytes(reference)
        )

    def assert_rejected(self, package: Path, code: str | None = None) -> None:
        with self.assertRaises(ce.CheckFailure) as ctx:
            ce.verify_package(package)
        if code is not None:
            self.assertEqual(ctx.exception.code, code)

    def test_valid_package(self) -> None:
        names = {path.name for path in self.package.iterdir()}
        self.assertEqual(names, ce.PACKAGE_MEMBERS)
        self.assertEqual(len(self.data.manifest["artifacts"]), 8)
        self.assertEqual(
            {item["name"] for item in self.data.manifest["artifacts"]},
            set(ce.ARTIFACT_ROLES),
        )

    def test_boolean_manifest_integers_rejected(self) -> None:
        mutations = (
            ("batches.fill", lambda m: m["batches"].__setitem__("fill", True)),
            ("quant.weight.zero_point",
             lambda m: m["quant"]["weight"].__setitem__("zero_point", False)),
        )
        for label, mutate in mutations:
            package = self.copy_package()
            manifest = ce.load_strict_json(
                (package / ce.MANIFEST_NAME).read_bytes(), ce.MANIFEST_NAME
            )
            mutate(manifest)
            self.rewrite_manifest(package, manifest, fix_hash=True)
            with self.assertRaises(ce.CheckFailure) as ctx:
                ce.verify_package(package)
            self.assertEqual(ctx.exception.code, "SCHEMA_REJECT", label)

    def test_boolean_reference_integer_rejected(self) -> None:
        package = self.copy_package()
        reference = ce.load_strict_json(
            (package / "dense_1_reference.json").read_bytes(),
            "dense_1_reference.json",
        )
        reference["quant"]["bias"]["zero_point"] = False
        self.rewrite_reference(package, reference)
        with self.assertRaises(ce.CheckFailure) as ctx:
            ce.verify_package(package)
        self.assertEqual(ctx.exception.code, "SCHEMA_REJECT")

    def test_missing_and_extra_member_rejected(self) -> None:
        package = self.copy_package()
        (package / "dense_1_bias.bin").unlink()
        self.assert_rejected(package, "PACKAGE_REJECT")
        package = self.copy_package()
        (package / "unexpected.bin").write_bytes(b"x")
        self.assert_rejected(package, "PACKAGE_REJECT")

    def test_duplicate_manifest_key_rejected(self) -> None:
        package = self.copy_package()
        (package / ce.MANIFEST_NAME).write_bytes(
            b'{"schema":"v2-model-export/1","schema":"v2-model-export/1"}'
        )
        self.assert_rejected(package, "SCHEMA_REJECT")

    def test_duplicate_reference_key_rejected(self) -> None:
        package = self.copy_package()
        (package / "dense_1_reference.json").write_bytes(
            b'{"schema":"v2-reference/1","schema":"v2-reference/1"}'
        )
        self.assert_rejected(package, "SCHEMA_REJECT")

    def test_unknown_manifest_field_rejected(self) -> None:
        package = self.copy_package()
        manifest = copy.deepcopy(self.data.manifest)
        manifest["unexpected"] = 1
        self.rewrite_manifest(package, manifest)
        self.assert_rejected(package, "SCHEMA_REJECT")

    def test_missing_manifest_field_rejected(self) -> None:
        package = self.copy_package()
        manifest = copy.deepcopy(self.data.manifest)
        del manifest["consumers"]
        self.rewrite_manifest(package, manifest)
        self.assert_rejected(package, "SCHEMA_REJECT")

    def test_unknown_reference_field_rejected(self) -> None:
        package = self.copy_package()
        reference = copy.deepcopy(self.data.reference)
        reference["unexpected"] = 1
        self.rewrite_reference(package, reference)
        self.assert_rejected(package, "SCHEMA_REJECT")

    def test_missing_reference_field_rejected(self) -> None:
        package = self.copy_package()
        reference = copy.deepcopy(self.data.reference)
        del reference["checks"]
        self.rewrite_reference(package, reference)
        self.assert_rejected(package, "SCHEMA_REJECT")

    def test_scalar_manifest_mutations_rejected(self) -> None:
        mutations = (
            ("scale_bits", "3CC88A86", "QUANT_REJECT"),
            ("scale", "0.02448012", "FORMAT_REJECT"),
            ("scale", 0.024480116, "SCHEMA_REJECT"),
        )
        for field, value, code in mutations:
            package = self.copy_package()
            manifest = copy.deepcopy(self.data.manifest)
            manifest["quant"]["input"][field] = value
            if type(value) is float:
                data = (json.dumps(manifest, sort_keys=True,
                                   separators=(",", ":")) + "\n").encode()
                (package / ce.MANIFEST_NAME).write_bytes(data)
                (package / ce.MANIFEST_HASH_NAME).write_text(
                    f"{ce._sha256(data)}  {ce.MANIFEST_NAME}\n",
                    encoding="utf-8",
                )
            else:
                self.rewrite_manifest(package, manifest)
            self.assert_rejected(package, code)

    def test_wrong_types_rejected(self) -> None:
        package = self.copy_package()
        manifest = copy.deepcopy(self.data.manifest)
        manifest["tensors"]["weight"]["bytes"] = "256"
        self.rewrite_manifest(package, manifest)
        self.assert_rejected(package, "TENSOR_REJECT")

        package = self.copy_package()
        manifest = copy.deepcopy(self.data.manifest)
        manifest["batches"]["formal"] = "16"
        self.rewrite_manifest(package, manifest)
        self.assert_rejected(package, "SCHEMA_REJECT")

        package = self.copy_package()
        manifest = copy.deepcopy(self.data.manifest)
        manifest["batches"]["formal"] = 17
        self.rewrite_manifest(package, manifest)
        self.assert_rejected(package, "BATCH_REJECT")

    def test_artifact_count_and_names_rejected(self) -> None:
        package = self.copy_package()
        manifest = copy.deepcopy(self.data.manifest)
        manifest["artifacts"] = manifest["artifacts"][:7]
        self.rewrite_manifest(package, manifest)
        self.assert_rejected(package, "ARTIFACT_REJECT")

        package = self.copy_package()
        manifest = copy.deepcopy(self.data.manifest)
        manifest["artifacts"][1]["name"] = manifest["artifacts"][0]["name"]
        self.rewrite_manifest(package, manifest)
        self.assert_rejected(package, "ARTIFACT_REJECT")

        package = self.copy_package()
        manifest = copy.deepcopy(self.data.manifest)
        manifest["artifacts"][0]["name"] = ce.MANIFEST_NAME
        self.rewrite_manifest(package, manifest)
        self.assert_rejected(package, "ARTIFACT_REJECT")

        package = self.copy_package()
        manifest = copy.deepcopy(self.data.manifest)
        manifest["artifacts"][0]["path"] = "elsewhere.bin"
        self.rewrite_manifest(package, manifest)
        self.assert_rejected(package, "ARTIFACT_REJECT")

    def test_manifest_hash_and_canonical_rejected(self) -> None:
        package = self.copy_package()
        (package / ce.MANIFEST_HASH_NAME).write_text(
            "0" * 64 + f"  {ce.MANIFEST_NAME}\n", encoding="utf-8"
        )
        self.assert_rejected(package, "MANIFEST_REJECT")

        package = self.copy_package()
        pretty = json.dumps(self.data.manifest, indent=1)
        (package / ce.MANIFEST_NAME).write_bytes(pretty.encode("utf-8"))
        (package / ce.MANIFEST_HASH_NAME).write_text(
            f"{ce._sha256(pretty.encode('utf-8'))}  {ce.MANIFEST_NAME}\n",
            encoding="utf-8",
        )
        self.assert_rejected(package, "MANIFEST_REJECT")

    def test_noncanonical_reference_rejected(self) -> None:
        package = self.copy_package()
        pretty = json.dumps(self.data.reference, indent=1)
        (package / "dense_1_reference.json").write_bytes(
            pretty.encode("utf-8")
        )
        self.assert_rejected(package, "FORMAT_REJECT")

    def test_payload_tamper_rejected(self) -> None:
        package = self.copy_package()
        target = package / "dense_1_weights.bin"
        data = bytearray(target.read_bytes())
        data[0] ^= 0x01
        target.write_bytes(bytes(data))
        self.assert_rejected(package, "ARTIFACT_REJECT")

        package = self.copy_package()
        target = package / "LICENSE.tflite-micro"
        data = bytearray(target.read_bytes())
        data[0] ^= 0x01
        target.write_bytes(bytes(data))
        self.assert_rejected(package)

        package = self.copy_package()
        target = package / "SOURCE.tflite-micro"
        target.write_bytes(target.read_bytes() + b"x")
        self.assert_rejected(package)

    def test_float32_counterexample_mutations_rejected(self) -> None:
        package = self.copy_package()
        manifest = copy.deepcopy(self.data.manifest)
        manifest["quant"]["float32_counterexample"]["quantized_multiplier"] = (
            ce.EXPECTED_MULTIPLIER
        )
        self.rewrite_manifest(package, manifest)
        self.assert_rejected(package, "MULTIPLIER_REJECT")

    def test_reference_value_mutations_rejected(self) -> None:
        package = self.copy_package()
        reference = copy.deepcopy(self.data.reference)
        reference["output"]["raw_accum"]["rows"][0][0] += 1
        data = ce.canonical_bytes(reference)
        (package / "dense_1_reference.json").write_bytes(data)
        manifest = copy.deepcopy(self.data.manifest)
        for item in manifest["artifacts"]:
            if item["name"] == "dense_1_reference.json":
                item["bytes"] = len(data)
                item["sha256"] = ce._sha256(data)
        self.rewrite_manifest(package, manifest, fix_hash=True)
        self.assert_rejected(package, "NUMERIC_REJECT")

        package = self.copy_package()
        reference = copy.deepcopy(self.data.reference)
        reference["output"]["interpreter_output"]["rows"][0][0] = 128
        self.rewrite_reference(package, reference)
        self.assert_rejected(package, "SCHEMA_REJECT")

    def test_transposed_payload_direction_rejected(self) -> None:
        payloads = dict(self.data.payloads)
        payloads["dense_1_weight_transposed.bin"] = payloads[
            "dense_1_weights.bin"
        ]
        with self.assertRaises(ce.CheckFailure) as ctx:
            ce._verify_reference_payloads(self.data.reference, payloads)
        self.assertEqual(ctx.exception.code, "TENSOR_REJECT")


@unittest.skipUnless(CACHE_AVAILABLE, "verified offline cache is missing")
class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        package = Path(cls._tmp.name) / "package"
        package.mkdir()
        export_dense1.build_package(
            MODEL_PATH, LICENSE_PATH, package, GENERATOR_COMMIT
        )
        cls.data = ce.verify_package(package)

    def test_workload_summary(self) -> None:
        summary = ce._verify_reference_numerics(
            self.data.reference, self.data.payloads
        )
        self.assertEqual(summary["batches"][16]["jobs"], 64)
        self.assertEqual(summary["batches"][4]["jobs"], 16)
        self.assertEqual(summary["batches"][1]["jobs"], 16)
        self.assertEqual(summary["batches"][1]["padded_rows"], 3)
        self.assertEqual(summary["duplicate_bias_mismatch"], 224)
        self.assertEqual(summary["transposed_rows"], 16)
        self.assertGreater(summary["duplicate_output_mismatch"], 0)
        self.assertLessEqual(summary["max_abs_biased"],
                             ce.CONSERVATIVE_INT32_ACC_BOUND)

    def test_raw_accum_mutation_rejected(self) -> None:
        reference = copy.deepcopy(self.data.reference)
        reference["output"]["raw_accum"]["rows"][0][0] += 1
        with self.assertRaises(ce.CheckFailure) as ctx:
            ce._verify_reference_numerics(reference, self.data.payloads)
        self.assertEqual(ctx.exception.code, "NUMERIC_REJECT")

    def test_biased_accum_mutation_rejected(self) -> None:
        reference = copy.deepcopy(self.data.reference)
        reference["output"]["biased_accum"]["rows"][15][15] -= 1
        with self.assertRaises(ce.CheckFailure) as ctx:
            ce._verify_reference_numerics(reference, self.data.payloads)
        self.assertEqual(ctx.exception.code, "NUMERIC_REJECT")

    def test_compute_layer_orientation(self) -> None:
        weights = np.frombuffer(
            self.data.payloads["dense_1_weights.bin"], dtype=np.int8
        ).reshape(ce.FEATURES, ce.FEATURES)
        activation = np.frombuffer(
            self.data.payloads["dense_1_input_p16.bin"], dtype=np.int8
        ).reshape(ce.FEATURES, ce.FEATURES)
        bias = np.frombuffer(
            self.data.payloads["dense_1_bias.bin"], dtype="<i4"
        )
        computed = ce._compute_layer(weights, bias, activation)
        for p in (0, 7, 15):
            for n in (0, 9, 15):
                expected = int(np.dot(
                    activation[p].astype(np.int64), weights[n].astype(np.int64)
                ))
                self.assertEqual(int(computed["raw"][p, n]), expected)

    def test_single_row_batch_shape(self) -> None:
        weights = np.frombuffer(
            self.data.payloads["dense_1_weights.bin"], dtype=np.int8
        ).reshape(ce.FEATURES, ce.FEATURES)
        activation = np.frombuffer(
            self.data.payloads["dense_1_input_p16.bin"], dtype=np.int8
        ).reshape(ce.FEATURES, ce.FEATURES)
        bias = np.frombuffer(
            self.data.payloads["dense_1_bias.bin"], dtype="<i4"
        )
        computed = ce._compute_layer(weights, bias, activation[:1])
        self.assertEqual(computed["raw"].shape, (1, ce.FEATURES))
        self.assertEqual(computed["reference_output"].shape, (1, ce.FEATURES))


class RoundingGateTests(unittest.TestCase):
    def test_production_boundaries_pass(self) -> None:
        ce._rounding_saturation_gate()

    def test_half_even_rejected(self) -> None:
        with mock.patch.object(
            export_dense1, "_round_half_away_float",
            side_effect=lambda value: int(round(value)),
        ):
            with self.assertRaises(ce.CheckFailure) as ctx:
                ce._rounding_saturation_gate()
        self.assertEqual(ctx.exception.code, "ROUNDING_MODE_REJECT")

    def test_truncation_rejected(self) -> None:
        with mock.patch.object(
            export_dense1, "_round_half_away_float",
            side_effect=lambda value: int(value),
        ):
            with self.assertRaises(ce.CheckFailure) as ctx:
                ce._rounding_saturation_gate()
        self.assertEqual(ctx.exception.code, "ROUNDING_MODE_REJECT")

    def test_clamp_before_add_rejected(self) -> None:
        def clamp_before(value, scale, zero_point):
            quotient = export_dense1._round_half_away_float(value / scale)
            return max(ce.INT8_MIN, min(ce.INT8_MAX, quotient)) + zero_point

        with mock.patch.object(export_dense1, "quantize_real",
                               side_effect=clamp_before):
            with self.assertRaises(ce.CheckFailure) as ctx:
                ce._rounding_saturation_gate()
        self.assertEqual(ctx.exception.code, "SATURATION_ORDER_REJECT")


class CxxMarkerTests(unittest.TestCase):
    def _run(self, unit_stdout: str, driver_stdout: str) -> str:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        package = root / "package"
        package.mkdir()

        def fake_run(argv, cwd, timeout_s, log_path):
            name = Path(argv[0]).name
            if name == "g++":
                return subprocess.CompletedProcess(argv, 0, "", "")
            if "test_workload_spec" in name:
                return subprocess.CompletedProcess(argv, 0, unit_stdout, "")
            return subprocess.CompletedProcess(argv, 0, driver_stdout, "")

        buffer = io.StringIO()
        with mock.patch.object(ce, "run_and_log", side_effect=fake_run), \
                contextlib.redirect_stdout(buffer):
            ce._compile_and_run_cxx(package, root / "gate")
        return buffer.getvalue()

    def test_single_markers_accepted(self) -> None:
        output = self._run(
            "WORKLOAD_SPEC_TESTS_PASS tests=63 guard_sum=-47136\n",
            "CXX_DRIVER_PASS cases=44 guard_sum=-36492\n",
        )
        self.assertIn("WORKLOAD_CXX_OK", output)

    def test_duplicate_unit_marker_rejected(self) -> None:
        line = "WORKLOAD_SPEC_TESTS_PASS tests=63 guard_sum=-47136\n"
        with self.assertRaises(ce.CheckFailure) as ctx:
            self._run(line + line,
                      "CXX_DRIVER_PASS cases=44 guard_sum=-36492\n")
        self.assertEqual(ctx.exception.code, "CXX_TEST_REJECT")

    def test_duplicate_driver_marker_rejected(self) -> None:
        line = "CXX_DRIVER_PASS cases=44 guard_sum=-36492\n"
        with self.assertRaises(ce.CheckFailure) as ctx:
            self._run("WORKLOAD_SPEC_TESTS_PASS tests=63 guard_sum=-47136\n",
                      line + line)
        self.assertEqual(ctx.exception.code, "CXX_DRIVER_REJECT")

    def test_missing_and_malformed_markers_rejected(self) -> None:
        driver = "CXX_DRIVER_PASS cases=44 guard_sum=-36492\n"
        for text, code in (
            ("", "CXX_TEST_REJECT"),
            ("WORKLOAD_SPEC_TESTS_PASS tests=63\n", "CXX_TEST_REJECT"),
            ("WORKLOAD_SPEC_TESTS_PASS tests=63 guard_sum=x\n",
             "CXX_TEST_REJECT"),
        ):
            with self.assertRaises(ce.CheckFailure) as ctx:
                self._run(text, driver)
            self.assertEqual(ctx.exception.code, code)
        unit = "WORKLOAD_SPEC_TESTS_PASS tests=63 guard_sum=-47136\n"
        for text in ("", "CXX_DRIVER_PASS cases=44\n",
                     "CXX_DRIVER_PASS cases=44 guard_sum=x\n",
                     "CXX_DRIVER_PASS cases=44 guard_sum=-36491\n"):
            with self.assertRaises(ce.CheckFailure) as ctx:
                self._run(unit, text)
            self.assertEqual(ctx.exception.code, "CXX_DRIVER_REJECT")
        with self.assertRaises(ce.CheckFailure) as ctx:
            self._run(
                "WORKLOAD_SPEC_TESTS_PASS tests=63 guard_sum=-47135\n",
                "CXX_DRIVER_PASS cases=44 guard_sum=-36492\n",
            )
        self.assertEqual(ctx.exception.code, "CXX_TEST_REJECT")


class CxxTimeoutTests(unittest.TestCase):
    def _temp_root(self) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name)

    def test_timeouts_propagate_from_all_four_stages(self) -> None:
        unit = "WORKLOAD_SPEC_TESTS_PASS tests=63 guard_sum=-47136\n"
        driver = "CXX_DRIVER_PASS cases=44 guard_sum=-36492\n"
        for index in (1, 2, 3, 4):
            root = self._temp_root()
            package = root / "package"
            package.mkdir()
            calls = {"n": 0}

            def fake_run(argv, cwd, timeout_s, log_path):
                calls["n"] += 1
                if calls["n"] == index:
                    raise subprocess.TimeoutExpired(argv, timeout_s)
                if calls["n"] == 2:
                    return subprocess.CompletedProcess(argv, 0, unit, "")
                if calls["n"] == 4:
                    return subprocess.CompletedProcess(argv, 0, driver, "")
                return subprocess.CompletedProcess(argv, 0, "", "")

            buffer = io.StringIO()
            with mock.patch.object(
                ce, "run_and_log", side_effect=fake_run
            ), contextlib.redirect_stdout(buffer):
                with self.assertRaises(subprocess.TimeoutExpired):
                    ce._compile_and_run_cxx(package, root / "gate")
            self.assertNotIn("WORKLOAD_CXX_OK", buffer.getvalue())

    def test_main_timeout_returns_two_without_marker(self) -> None:
        root = self._temp_root()
        package = root / "package"
        package.mkdir()

        def fake_run(argv, cwd, timeout_s, log_path):
            raise subprocess.TimeoutExpired(argv, timeout_s)

        def fake_gate(args):
            ce._compile_and_run_cxx(package, root / "gate")

        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(ce, "run_and_log", side_effect=fake_run), \
                mock.patch.object(ce, "_run_gate", side_effect=fake_gate), \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = ce.main(["--cache-root", str(root / "cache")])
        self.assertEqual(code, 2)
        self.assertNotIn("EXPORT_PASS", stdout.getvalue())
        self.assertIn("CHECK_FAIL code=TIMEOUT", stderr.getvalue())


class GitProbeTests(unittest.TestCase):
    def test_missing_dependency_startup_exits_three(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-S", str(ROOT / "scripts" / "check_export.py"),
             "--help"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 3)
        self.assertIn("missing dependency: numpy", proc.stderr)
        self.assertNotIn("EXPORT_PASS", proc.stdout)
        self.assertNotIn("CHECK_ENV_OK", proc.stdout)

    def _run_with_git_error(self, error: BaseException) -> tuple:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(ce.subprocess, "run", side_effect=error), \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = ce.main([
                "--cache-root", str(ce.DEFAULT_CACHE_ROOT),
                "--build-root", str(Path(tmp.name)),
            ])
        return code, stdout.getvalue(), stderr.getvalue()

    @unittest.skipUnless(CACHE_AVAILABLE, "verified offline cache is missing")
    def test_git_timeout_returns_two(self) -> None:
        code, stdout, stderr = self._run_with_git_error(
            subprocess.TimeoutExpired(["git"], 10.0)
        )
        self.assertEqual(code, 2)
        self.assertNotIn("EXPORT_PASS", stdout)
        self.assertIn("CHECK_FAIL code=TIMEOUT", stderr)

    @unittest.skipUnless(CACHE_AVAILABLE, "verified offline cache is missing")
    def test_git_tool_missing_returns_three(self) -> None:
        code, stdout, stderr = self._run_with_git_error(
            FileNotFoundError("git")
        )
        self.assertEqual(code, 3)
        self.assertNotIn("EXPORT_PASS", stdout)
        self.assertIn("CHECK_FAIL code=ENVIRONMENT_REJECT", stderr)


@unittest.skipUnless(
    CACHE_AVAILABLE
    and platform.python_version() == ce.PYTHON_VERSION
    and shutil.which("g++") is not None,
    "full gate environment is unavailable",
)
class GateTests(unittest.TestCase):
    def _temp_root(self) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name)

    def test_full_gate_prints_export_pass_once(self) -> None:
        build_root = self._temp_root() / "build"
        build_root.mkdir()
        args = ce._parse_args([
            "--cache-root", str(ce.DEFAULT_CACHE_ROOT),
            "--build-root", str(build_root),
            "--generator-commit", GENERATOR_COMMIT,
        ])
        buffer = io.StringIO()
        with mock.patch.object(
            ce, "DEFAULT_PACKAGE_DIR", self._temp_root() / "absent"
        ):
            with contextlib.redirect_stdout(buffer):
                ce._run_gate(args)
        output = buffer.getvalue()
        self.assertEqual(output.count("EXPORT_PASS"), 1)
        self.assertIn("REBUILD_OK files=10", output)
        self.assertIn("offline=true", output)
        self.assertIn("PACKAGE_OK", output)
        self.assertIn("WORKLOAD_PY_OK p16=64 p4=16 p1=16", output)
        self.assertEqual(output.count("INTERPRETER_NEG_OK"), 4)
        self.assertIn("INTERPRETER_UNOBSERVED_OK", output)
        self.assertIn("ROUNDING_OK boundaries=6 saturation=5", output)
        self.assertIn("WORKLOAD_CXX_OK", output)
        self.assertNotIn("CHECK_FAIL", output)

    def test_tampered_cache_prints_no_marker(self) -> None:
        cache = self._temp_root() / "cache"
        model_dir = cache / "sha256" / ce.MODEL_SHA256
        license_dir = cache / "sha256" / ce.LICENSE_SHA256
        model_dir.mkdir(parents=True)
        license_dir.mkdir(parents=True)
        data = bytearray(MODEL_PATH.read_bytes())
        data[0] ^= 0x01
        (model_dir / ce.MODEL_CACHE_NAME).write_bytes(bytes(data))
        (license_dir / ce.LICENSE_CACHE_NAME).write_bytes(
            LICENSE_PATH.read_bytes()
        )
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = ce.main([
                "--cache-root", str(cache),
                "--build-root", str(self._temp_root()),
            ])
        self.assertEqual(code, 1)
        self.assertNotIn("EXPORT_PASS", stdout.getvalue())
        self.assertIn("CHECK_FAIL code=CACHE_TAMPER", stderr.getvalue())

    def test_missing_cache_prints_no_marker(self) -> None:
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = ce.main([
                "--cache-root", str(self._temp_root()),
                "--build-root", str(self._temp_root()),
            ])
        self.assertEqual(code, 3)
        self.assertNotIn("EXPORT_PASS", stdout.getvalue())
        self.assertIn("CHECK_FAIL", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
