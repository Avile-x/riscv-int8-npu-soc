#!/usr/bin/env python3
"""V2-T04-B tests for scripts/check_layer.py marker and isolation contracts."""

from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TESTS = ROOT / "tests"
for _path in (SCRIPTS, TESTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import check_layer as cl
from test_gen_layer_data import PACKAGE, PACKAGE_AVAILABLE, _mutated_package


class MarkerTests(unittest.TestCase):
    def test_normal_pass_marker(self) -> None:
        self.assertEqual(
            cl._expect_pass(
                ["LAYER_TEST_PASS checks=2232 jobs=96 valid=336"],
                recovery=False,
            ),
            2232,
        )

    def test_recovery_marker(self) -> None:
        self.assertEqual(
            cl._expect_pass(
                ["LAYER_TEST_PASS checks=2234 jobs=96 valid=336 recovery=1"],
                recovery=True,
            ),
            2234,
        )

    def test_missing_or_duplicate_pass_marker_rejected(self) -> None:
        for lines in (
            [],
            ["LAYER_TEST_PASS checks=1 jobs=96 valid=336"] * 2,
            ["LAYER_TEST_PASS checks=1 jobs=64 valid=336"],
        ):
            with self.assertRaises(cl.LayerFailure):
                cl._expect_pass(lines, recovery=False)

    def test_recovery_mismatch_rejected(self) -> None:
        with self.assertRaises(cl.LayerFailure):
            cl._expect_pass(
                ["LAYER_TEST_PASS checks=1 jobs=96 valid=336 recovery=1"],
                recovery=False,
            )
        with self.assertRaises(cl.LayerFailure):
            cl._expect_pass(
                ["LAYER_TEST_PASS checks=1 jobs=96 valid=336"],
                recovery=True,
            )

    def test_fail_marker_and_reason(self) -> None:
        cl._expect_fail(
            ["LAYER_TEST_FAIL status=110 reason=transpose"], 110, "transpose")
        for lines, status, reason in (
            (["LAYER_TEST_FAIL status=110 reason=transpose"], 111, "transpose"),
            (["LAYER_TEST_FAIL status=110 reason=transpose"],
             110, "duplicate_bias"),
            (["LAYER_TEST_FAIL status=110"], 110, "transpose"),
            (["LAYER_TEST_PASS checks=1 jobs=96 valid=336"],
             110, "transpose"),
        ):
            with self.assertRaises(cl.LayerFailure):
                cl._expect_fail(lines, status, reason)


class ContractTests(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(cl.EXPECTED_JOBS, 96)
        self.assertEqual(cl.EXPECTED_VALID, 336)
        self.assertEqual(cl.STACK_BOTTOM, 0x136000)
        self.assertEqual(cl.STACK_START, 0x138000)
        self.assertEqual(cl.FRAME_LIMIT, 1024)

    def test_software_path_has_no_npu_calls(self) -> None:
        cl._check_software_isolation()

    @unittest.skipUnless(PACKAGE_AVAILABLE, "accepted export package is missing")
    def test_baseline_reject_prevents_build_and_simulation(self) -> None:
        build_dir = ROOT / "build" / "layer_negative_gate_test"
        if build_dir.exists():
            shutil.rmtree(build_dir)
        self.addCleanup(lambda: shutil.rmtree(build_dir, ignore_errors=True))
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp) / "package"
            _mutated_package(PACKAGE, package)
            with mock.patch.object(cl, "_build_firmware") as build_fw, \
                    mock.patch.object(cl, "_build_unit") as build_unit, \
                    mock.patch.object(cl.check_mmio, "_build_system") as build_sys, \
                    mock.patch.object(cl, "_run_variant") as run_var:
                code = cl.main([
                    "--phase", "all",
                    "--package-dir", str(package),
                    "--build-root", str(build_dir),
                ])
            self.assertEqual(code, 1)
            build_fw.assert_not_called()
            build_unit.assert_not_called()
            build_sys.assert_not_called()
            run_var.assert_not_called()
            self.assertFalse((build_dir / "data").exists())


if __name__ == "__main__":
    unittest.main()
