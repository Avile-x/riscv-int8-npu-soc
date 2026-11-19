#!/usr/bin/env python3
"""Unit tests for the V2-T02-B NPU MMIO gate (scripts/check_mmio.py).

Only the pure validation helpers are exercised here; the real toolchain runs
happen in ``scripts/check_mmio.py all``. Nothing here proves RTL behaviour.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_mmio
from check_mmio import (
    MmioFailure,
    MmioTimeout,
    ToolMissing,
    _check_watchdog,
    _four_state_paths,
    _mmio_firmware_lock,
    _system_source_entries,
    _validate_sim_log,
    _validate_system_console,
    check_firmware_disasm,
    main,
    validate_injection_run,
    validate_unit_run,
)

UNIT_OK = (
    "MMIO_SUMMARY transactions=1612 checks=2477 illegal_cases=118 "
    "reset_cases=3 random_cases=200 backpressure_cases=1 staging_cases=2 "
    "continuous_cases=12\n"
    "MMIO_UNIT_PASS checks=2477\n"
)

CONSOLE_OK_A = """\
Simulation of Ibex
==================

NPU_SYS_INJECT reset_triggered
NPU_SYS_INJECT reset_pulse
NPU_SYS_INJECT reset_triggered
NPU_SYS_INJECT reset_pulse
Terminating simulation by software request.

Cycles: 31234
Instructions Retired: 9876
"""

CONSOLE_OK_B = """\
Simulation of Ibex
==================

NPU_SYS_INJECT issue_block armed
NPU_SYS_INJECT reset_triggered
NPU_SYS_INJECT reset_pulse
NPU_SYS_INJECT issue_block disarmed
Terminating simulation by software request.

Cycles: 40001
Instructions Retired: 12345
"""

def _disasm_text(n_lw: int = 40, n_sw: int = 40, n_fence: int = 3) -> str:
    lines = ["", "00010080 <main>:", "   10080:\t67c5              \tlui\ta5,0x40"]
    addr = 0x10084
    for _ in range(n_lw):
        lines.append(f"   {addr:x}:\t4505              \tlw\ta5,16(a5)")
        addr += 2
    for _ in range(n_sw):
        lines.append(f"   {addr:x}:\tc91c              \tsw\ta0,0(a5)")
        addr += 2
    for _ in range(n_fence):
        lines.append(f"   {addr:x}:\t0ff0000f          \tfence\tiorw,iorw")
        addr += 4
    lines.append("   100f0:\t67c5              \tlui\ta5,0x40")
    lines.append("   100f4:\t8082              \tret")
    return "\n".join(lines) + "\n"


DISASM_OK = _disasm_text()


def _cp(text: str, rc: int = 0) -> CompletedProcess[str]:
    return CompletedProcess(args=["tool"], returncode=rc, stdout=text,
                            stderr="")


def _fake_state() -> mock.Mock:
    state = mock.Mock()
    state.gcc.parent = Path("/toolchain/bin")
    return state


class ValidateUnitRunTests(unittest.TestCase):
    def test_ok(self):
        counts = validate_unit_run(UNIT_OK, "origin")
        self.assertEqual(counts["checks"], 2477)
        self.assertEqual(counts["transactions"], 1612)

    def test_crlf_line_endings(self):
        counts = validate_unit_run(UNIT_OK.replace("\n", "\r\n"), "origin")
        self.assertEqual(counts["checks"], 2477)

    def test_missing_pass_marker(self):
        with self.assertRaisesRegex(MmioFailure, "MMIO_UNIT_PASS"):
            validate_unit_run(
                UNIT_OK.replace("MMIO_UNIT_PASS checks=2477\n", ""), "origin"
            )

    def test_low_counter(self):
        bad = UNIT_OK.replace("random_cases=200", "random_cases=7")
        with self.assertRaisesRegex(MmioFailure, "random_cases"):
            validate_unit_run(bad, "origin")

    def test_pass_summary_mismatch(self):
        bad = UNIT_OK.replace("MMIO_UNIT_PASS checks=2477",
                              "MMIO_UNIT_PASS checks=1")
        with self.assertRaisesRegex(MmioFailure, "disagrees"):
            validate_unit_run(bad, "origin")

    def test_forbidden_pattern(self):
        with self.assertRaisesRegex(MmioFailure, "forbidden"):
            validate_unit_run(
                "MMIO_ASSERT_FAIL reason=x_req\n" + UNIT_OK, "origin"
            )


class ValidateInjectionRunTests(unittest.TestCase):
    def test_ok(self):
        validate_injection_run(
            "MMIO_ASSERT_FAIL reason=x_req\n",
            1,
            "inj_x_req",
            "x_req",
            "origin",
        )

    def test_exit_zero(self):
        with self.assertRaisesRegex(MmioFailure, "unexpectedly passed"):
            validate_injection_run("", 0, "inj_x_req", "x_req", "origin")

    def test_wrong_reason(self):
        with self.assertRaisesRegex(MmioFailure, "did not report"):
            validate_injection_run(
                "MMIO_ASSERT_FAIL reason=x_we\n", 1, "inj_x_req", "x_req",
                "origin",
            )

    def test_pass_marker_emitted(self):
        with self.assertRaisesRegex(MmioFailure, "MMIO_UNIT_PASS"):
            validate_injection_run(
                "MMIO_ASSERT_FAIL reason=x_req\nMMIO_UNIT_PASS checks=1\n",
                1,
                "inj_x_req",
                "x_req",
                "origin",
            )

    def test_reached_summary(self):
        with self.assertRaisesRegex(MmioFailure, "MMIO_SUMMARY"):
            validate_injection_run(
                "MMIO_ASSERT_FAIL reason=x_req\n"
                "MMIO_SUMMARY transactions=1 checks=1\n",
                1,
                "inj_x_req",
                "x_req",
                "origin",
            )


class SystemSourceEntriesTests(unittest.TestCase):
    def test_excludes_upstream_top_and_adds_npu(self):
        lock = {
            "build": {
                "sources": [
                    {"fs_path": "@IBEX@/rtl/ibex_top.sv"},
                    {"fs_path": "@IBEX@/examples/simple_system/rtl/ibex_simple_system.sv"},
                    {"fs_path": "@REPO@/deps/ibex_build/generated/prim_ram_2p.sv"},
                ],
                "cpp_sources": [
                    {"fs_path": "@IBEX@/examples/simple_system/ibex_simple_system.cc"},
                    {"fs_path": "@IBEX@/examples/simple_system/ibex_simple_system_main.cc"},
                    {"fs_path": "@IBEX@/dv/verilator/cpp/mem_area.cc"},
                ],
            }
        }
        rtl, cpp = _system_source_entries(lock)
        self.assertNotIn(
            "@IBEX@/examples/simple_system/rtl/ibex_simple_system.sv", rtl
        )
        self.assertIn(str(ROOT / "rtl/soc/ibex_npu_system.sv"), rtl)
        self.assertIn(str(ROOT / "rtl/soc/npu_mmio.sv"), rtl)
        self.assertIn(str(ROOT / "rtl/core/pe_ws.sv"), rtl)
        self.assertIn(str(ROOT / "rtl/core/systolic_array_4x4.sv"), rtl)
        self.assertIn(str(ROOT / "tb/soc/tb_ibex_npu_system.sv"), rtl)
        self.assertNotIn(
            "@IBEX@/examples/simple_system/ibex_simple_system.cc", cpp
        )
        self.assertNotIn(
            "@IBEX@/examples/simple_system/ibex_simple_system_main.cc", cpp
        )
        self.assertIn(str(ROOT / "tb/soc/ibex_npu_system.cc"), cpp)
        self.assertIn(str(ROOT / "tb/soc/ibex_npu_system_main.cc"), cpp)


class ValidateSystemConsoleTests(unittest.TestCase):
    def test_run_a_ok(self):
        metrics = _validate_system_console(
            CONSOLE_OK_A, run_name="runA", injected_resets=2, armed=False
        )
        self.assertEqual(metrics["cycles"], 31234)
        self.assertEqual(metrics["instructions"], 9876)

    def test_run_b_ok(self):
        _validate_system_console(
            CONSOLE_OK_B, run_name="runB", injected_resets=1, armed=True
        )

    def test_wrong_reset_count(self):
        with self.assertRaisesRegex(MmioFailure, "reset_triggered"):
            _validate_system_console(
                CONSOLE_OK_A, run_name="runA", injected_resets=3, armed=False
            )

    def test_missing_banner(self):
        with self.assertRaisesRegex(MmioFailure, "banner"):
            _validate_system_console(
                CONSOLE_OK_A.replace("Simulation of Ibex", ""),
                run_name="runA",
                injected_resets=2,
                armed=False,
            )

    def test_stray_marker(self):
        with self.assertRaisesRegex(MmioFailure, "unexpected"):
            _validate_system_console(
                "NPU_SYS_INJECT issue_block armed\n" + CONSOLE_OK_A,
                run_name="runA",
                injected_resets=2,
                armed=False,
            )

    def test_no_counters(self):
        with self.assertRaisesRegex(MmioFailure, "performance counters"):
            _validate_system_console(
                CONSOLE_OK_A.replace("Cycles: 31234\n", ""),
                run_name="runA",
                injected_resets=2,
                armed=False,
            )


class ValidateSimLogTests(unittest.TestCase):
    def test_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "ibex_npu_system.log").write_text(
                "MMIO_TEST_PASS checks=947\n", encoding="utf-8"
            )
            _validate_sim_log(
                tmp, "runA", ["MMIO_TEST_PASS checks=947"]
            )

    def test_line_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "ibex_npu_system.log").write_text(
                "MMIO_TEST_PASS checks=5\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(MmioFailure, "must be exactly"):
                _validate_sim_log(
                    tmp, "runA", ["MMIO_TEST_PASS checks=947"]
                )

    def test_fail_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "ibex_npu_system.log").write_text(
                "MMIO_TEST_FAIL status=93\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(MmioFailure, "fail marker"):
                _validate_sim_log(
                    tmp, "runA", ["MMIO_TEST_FAIL status=93"]
                )


class DisasmTests(unittest.TestCase):
    @mock.patch("check_ibex._tool_path", return_value=Path("/bin/objdump"))
    @mock.patch(
        "check_mmio.run_and_log", return_value=_cp(DISASM_OK)
    )
    def test_ok(self, _run, _tool):
        with tempfile.TemporaryDirectory() as tmp:
            check_firmware_disasm(
                _fake_state(),
                Path(tmp, "fw.elf"),
                Path(tmp),
                "normal",
            )

    @mock.patch("check_ibex._tool_path", return_value=Path("/bin/objdump"))
    @mock.patch(
        "check_mmio.run_and_log",
        return_value=_cp(
            "   10080:\t0ff0000f          \tfence\tiorw,iorw\n"
            "   10084:\t4505              \tlw\ta5,16(a5)\n"
            "   10086:\tc91c              \tsw\ta0,0(a5)\n"
        ),
    )
    def test_too_few_fences(self, _run, _tool):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(MmioFailure, "fence"):
                check_firmware_disasm(
                    _fake_state(),
                    Path(tmp, "fw.elf"),
                    Path(tmp),
                    "normal",
                )

    @mock.patch("check_ibex._tool_path", return_value=Path("/bin/objdump"))
    @mock.patch(
        "check_mmio.run_and_log",
        return_value=_cp(
            _disasm_text()
            + "\n".join(
                f"   {0x20000 + 2 * i:x}:\t0005              \tsb\ta4,0(a5)"
                for i in range(60)
            )
            + "\n"
        ),
    )
    def test_too_many_subword_accesses(self, _run, _tool):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(MmioFailure, "byte/halfword"):
                check_firmware_disasm(
                    _fake_state(),
                    Path(tmp, "fw.elf"),
                    Path(tmp),
                    "normal",
                )


class FirmwareLockViewTests(unittest.TestCase):
    def test_view_values(self):
        view = _mmio_firmware_lock({"keep": 1})
        fw = view["firmware"]
        self.assertEqual(fw["expected_entry"], "0x100080")
        self.assertEqual(fw["expected_vectors_vma"], "0x100000")
        self.assertEqual(fw["expected_stack_section"], "0x130000")
        self.assertEqual(fw["expected_stack_start"], "0x138000")
        self.assertEqual(fw["expected_ram_base"], "0x100000")
        self.assertEqual(view["keep"], 1)


class WatchdogTests(unittest.TestCase):
    @mock.patch("check_mmio._run_unit_binary", return_value=_cp(""))
    def test_unexpected_termination(self, _run):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "unit_watchdog.log").write_text(
                "tool finished\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(MmioFailure, "unexpectedly"):
                _check_watchdog(Path("sim"), Path(tmp), "unit")

    @mock.patch("check_mmio._run_unit_binary", return_value=_cp(""))
    def test_tb_watchdog_fallback(self, _run):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "unit_watchdog.log").write_text(
                "MMIO_ASSERT_FAIL reason=watchdog\n", encoding="utf-8"
            )
            _check_watchdog(Path("sim"), Path(tmp), "unit")

    @mock.patch(
        "check_mmio._run_unit_binary",
        side_effect=MmioTimeout("watchdog timed out"),
    )
    def test_timeout_is_expected(self, _run):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "unit_watchdog.log").write_text(
                "TIMEOUT after 20s\n", encoding="utf-8"
            )
            _check_watchdog(Path("sim"), Path(tmp), "unit")

    @mock.patch(
        "check_mmio._run_unit_binary",
        side_effect=MmioTimeout("watchdog timed out"),
    )
    def test_timeout_with_pass_marker(self, _run):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "unit_watchdog.log").write_text(
                "MMIO_UNIT_PASS checks=1\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(MmioFailure, "pass markers"):
                _check_watchdog(Path("sim"), Path(tmp), "unit")


class FourStateDiscoveryTests(unittest.TestCase):
    @mock.patch(
        "check_array._find_four_state_tool",
        side_effect=FileNotFoundError("iverilog"),
    )
    def test_missing_tool(self, _find):
        with self.assertRaises(ToolMissing):
            _four_state_paths()


class MainExitCodeTests(unittest.TestCase):
    def _argv(self) -> list[str]:
        return ["check_mmio.py"]

    @mock.patch.object(sys, "argv", ["check_mmio.py"])
    @mock.patch("check_mmio.verify_dependencies", side_effect=ToolMissing("x"))
    def test_blocked_exit_3(self, _verify):
        self.assertEqual(main(), 3)

    @mock.patch.object(sys, "argv", ["check_mmio.py"])
    @mock.patch("check_mmio.verify_dependencies")
    @mock.patch("check_mmio.check_unit", side_effect=MmioFailure("boom"))
    def test_failure_exit_1(self, _unit, _verify):
        self.assertEqual(main(), 1)

    @mock.patch.object(sys, "argv", ["check_mmio.py"])
    @mock.patch("check_mmio.verify_dependencies")
    @mock.patch("check_mmio.check_unit", side_effect=MmioTimeout("late"))
    def test_timeout_exit_2(self, _unit, _verify):
        self.assertEqual(main(), 2)


if __name__ == "__main__":
    unittest.main()
