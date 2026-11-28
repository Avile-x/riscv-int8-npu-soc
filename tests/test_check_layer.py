#!/usr/bin/env python3
"""V2-T04-B tests for scripts/check_layer.py marker and isolation contracts."""

from __future__ import annotations

import shutil
import subprocess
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


class PathGuardTests(unittest.TestCase):
    def _assert_rejected_and_preserved(self, build_dir: Path,
                                       package_dir: Path) -> None:
        for path in {build_dir, package_dir}:
            shutil.rmtree(path, ignore_errors=True)
            self.addCleanup(shutil.rmtree, path, ignore_errors=True)
        build_dir.mkdir(parents=True, exist_ok=True)
        package_dir.mkdir(parents=True, exist_ok=True)
        sentinel = package_dir / "sentinel.bin"
        sentinel.write_bytes(b"input package must survive")
        with self.assertRaises(cl.LayerFailure):
            cl.check_all(build_dir, package_dir)
        self.assertTrue(package_dir.is_dir())
        self.assertEqual(sentinel.read_bytes(), b"input package must survive")

    def test_equal_build_and_package_rejected(self) -> None:
        path = cl.BUILD_ROOT / "layer_guard_equal"
        self._assert_rejected_and_preserved(path, path)

    def test_package_inside_build_root_rejected(self) -> None:
        build_dir = cl.BUILD_ROOT / "layer_guard_nested"
        self._assert_rejected_and_preserved(build_dir, build_dir / "package")

    def test_build_root_inside_package_rejected(self) -> None:
        package_dir = cl.BUILD_ROOT / "layer_guard_outer"
        self._assert_rejected_and_preserved(package_dir / "build", package_dir)


class TransactionMonitorTests(unittest.TestCase):
    def test_software_only_marker_and_zero_access(self) -> None:
        self.assertEqual(
            cl._expect_software_only(
                ["LAYER_SOFTWARE_ONLY_PASS checks=12 jobs=96 valid=336"]),
            12,
        )
        cl._check_software_only_txn(["UART 0a"])
        with self.assertRaises(cl.LayerFailure):
            cl._check_software_only_txn(
                ["ACCESS 00040004 0 00000000", "UART 0a"])

    def test_beat_fail_marker(self) -> None:
        line = ("LAYER_TEST_FAIL status=120 reason=bad_id "
                "valid=0 completed=0 job=0 index=5 "
                "seen_id=1 seen_index=5 seen_last=0 seen_value=9856")
        cl._expect_beat_fail([line], 120, "bad_id", (1, 5, 0, 9856))
        with self.assertRaises(cl.LayerFailure):
            cl._expect_beat_fail([line], 120, "bad_id", (0, 5, 0, 9856))
        with self.assertRaises(cl.LayerFailure):
            cl._expect_beat_fail(
                [line.replace("valid=0", "valid=1")],
                120, "bad_id", (1, 5, 0, 9856))

    @unittest.skipUnless(PACKAGE_AVAILABLE, "accepted export package is missing")
    def test_exact_stream_accepted_and_mutated_ack_rejected(self) -> None:
        commands, beats = cl._expected_stream(PACKAGE)
        lines: list[str] = []
        for command in commands:
            words = " ".join(f"{word:08x}"
                             for word in command[1] + command[2])
            lines.append(f"CMD {command[0]:08x} {words}")
        for beat in beats:
            value = beat[3] & 0xFFFFFFFF
            line = (f"{{kind}} {beat[0]:08x} {beat[1]} {beat[2]} "
                    f"{value:08x}")
            lines.append(line.format(kind="RSP"))
            lines.append(line.format(kind="ACK"))
        cl._check_normal_txn(lines, PACKAGE)
        mutated = list(lines)
        ack_index = next(i for i, line in enumerate(mutated)
                         if line.startswith("ACK "))
        mutated[ack_index] = "ACK 00000001 0 0 00000000"
        with self.assertRaises(cl.LayerFailure):
            cl._check_normal_txn(mutated, PACKAGE)


class DependencyStartupTests(unittest.TestCase):
    def test_python_s_missing_dependency_exits_three(self) -> None:
        for script, args in (
            ("gen_layer_data.py", ("--help",)),
            ("check_layer.py", ("--phase", "unit")),
        ):
            cp = subprocess.run(
                [sys.executable, "-S", str(SCRIPTS / script), *args],
                cwd=ROOT, capture_output=True, text=True, timeout=60,
                check=False,
            )
            self.assertEqual(cp.returncode, 3, (script, cp.stdout, cp.stderr))
            self.assertIn("missing dependency", cp.stderr, script)
            self.assertNotIn("PASS", cp.stdout, script)


if __name__ == "__main__":
    unittest.main()
