#!/usr/bin/env python3
"""Unit tests for the V2-T02-B NPU MMIO gate (scripts/check_mmio.py).

Only the pure validation helpers are exercised here; the real toolchain runs
happen in ``scripts/check_mmio.py all``. Nothing here proves RTL behaviour.
"""

from __future__ import annotations

import contextlib
import io
import re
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
    check_firmware_disasm_negative,
    main,
    validate_firmware_disasm,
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

CONSOLE_OK_C = """\
Simulation of Ibex
==================

Terminating simulation by software request.

Cycles: 20000
Instructions Retired: 5000
"""


# ---------------------------------------------------------------------------
# Synthetic final-ELF fixtures: a real-shaped trap_entry and the three
# audited driver bodies (spec §10.6 access sequences).
# ---------------------------------------------------------------------------

_ABI_NAMES = {
    1: "ra", 3: "gp", 4: "tp", 5: "t0", 6: "t1", 7: "t2", 8: "s0",
    9: "s1", 10: "a0", 11: "a1", 12: "a2", 13: "a3", 14: "a4", 15: "a5",
    16: "a6", 17: "a7", 18: "s2", 19: "s3", 20: "s4", 21: "s5", 22: "s6",
    23: "s7", 24: "s8", 25: "s9", 26: "s10", 27: "s11", 28: "t3", 29: "t4",
    30: "t5", 31: "t6",
}


def _trap_entry_body() -> list[tuple[str, str]]:
    body = [
        ("csrrw", "sp,mscratch,sp"),
        ("addi", "sp,sp,-128"),
        ("sw", "ra,0(sp)"),
        ("csrr", "ra,mscratch"),
        ("sw", "ra,124(sp)"),
    ]
    for xreg in range(3, 32):
        body.append(("sw", f"{_ABI_NAMES[xreg]},{4 * (xreg - 2)}(sp)"))
    body += [
        ("csrr", "a0,mcause"),
        ("csrr", "a1,mtval"),
        ("csrr", "a2,mepc"),
        ("jal", "100400 <trap_c_handler>"),
        ("csrw", "mepc,a0"),
    ]
    body.append(("lw", "ra,0(sp)"))
    for xreg in range(3, 32):
        body.append(("lw", f"{_ABI_NAMES[xreg]},{4 * (xreg - 2)}(sp)"))
    body += [
        ("addi", "sp,sp,128"),
        ("csrrw", "sp,mscratch,sp"),
        ("mret", ""),
    ]
    return body


def _submit_body() -> list[tuple[str, str]]:
    return [
        ("lui", "a5,0x40"),
        ("lw", "a4,4(a5)"),
        ("andi", "a4,a4,3"),
        ("bnez", "a4,@error"),
        ("lbu", "t0,0(a0)"),
        ("sw", "a1,12(a5)"),
        ("li", "t1,0"),
        ("sw", "a2,16(a5)"),
        ("sw", "a3,20(a5)"),
        ("sw", "a4,24(a5)"),
        ("sw", "a5,28(a5)"),
        ("sw", "a1,32(a5)"),
        ("sw", "a2,36(a5)"),
        ("sw", "a3,40(a5)"),
        ("sw", "a4,44(a5)"),
        ("fence", "iorw,iorw"),
        ("li", "a4,1"),
        ("sw", "a4,8(a5)"),
        ("fence", "iorw,iorw"),
        ("lw", "a4,4(a5)"),
        ("andi", "a4,a4,1"),
        ("beqz", "a4,@error"),
        ("li", "a0,0"),
        ("ret", ""),
        ("label", "error"),
        ("li", "a0,-4"),
        ("ret", ""),
    ]


def _submit_loop_body() -> list[tuple[str, str]]:
    return [
        ("lui", "a5,0x40"),
        ("lw", "a4,4(a5)"),
        ("andi", "a4,a4,3"),
        ("bnez", "a4,@error"),
        ("sw", "a1,12(a5)"),
        ("li", "t0,0"),
        ("li", "t1,4"),
        ("label", "loop"),
        ("slli", "t2,t0,2"),
        ("add", "t2,a5,t2"),
        ("sw", "a2,16(t2)"),
        ("addi", "t0,t0,1"),
        ("bne", "t0,t1,@loop"),
        ("fence", "iorw,iorw"),
        ("li", "a4,1"),
        ("sw", "a4,8(a5)"),
        ("fence", "iorw,iorw"),
        ("lw", "a4,4(a5)"),
        ("andi", "a4,a4,1"),
        ("beqz", "a4,@error"),
        ("li", "a0,0"),
        ("ret", ""),
        ("label", "error"),
        ("li", "a0,-4"),
        ("ret", ""),
    ]


def _read_body() -> list[tuple[str, str]]:
    return [
        ("lui", "a5,0x40"),
        ("lw", "a4,4(a5)"),
        ("andi", "a4,a4,2"),
        ("beqz", "a4,@error"),
        ("fence", "iorw,iorw"),
        ("lw", "t0,48(a5)"),
        ("lw", "t1,52(a5)"),
        ("lw", "t2,56(a5)"),
        ("sb", "t2,0(a0)"),
        ("fence", "iorw,iorw"),
        ("lw", "a4,4(a5)"),
        ("andi", "a4,a4,2"),
        ("beqz", "a4,@error"),
        ("li", "a0,0"),
        ("ret", ""),
        ("label", "error"),
        ("li", "a0,-2"),
        ("ret", ""),
    ]


def _ack_body() -> list[tuple[str, str]]:
    return [
        ("lui", "a5,0x40"),
        ("lw", "a4,4(a5)"),
        ("andi", "a4,a4,2"),
        ("beqz", "a4,@error"),
        ("fence", "iorw,iorw"),
        ("li", "a4,1"),
        ("sw", "a4,60(a5)"),
        ("fence", "iorw,iorw"),
        ("li", "a0,0"),
        ("ret", ""),
        ("label", "error"),
        ("li", "a0,-2"),
        ("ret", ""),
    ]


_LABEL_REF_RE = re.compile(r"@([a-z_][a-z0-9_]*)")


def _resolve_operands(
    operands: str, labels: dict[str, int], name: str, start: int
) -> str:
    def replace(match: re.Match[str]) -> str:
        label = match.group(1)
        if label not in labels:
            raise AssertionError(f"undefined fixture label @{label}")
        target = labels[label]
        return f"{target:08x} <{name}+0x{target - start:x}>"

    return _LABEL_REF_RE.sub(replace, operands)


def _render(addr: int, name: str, body: list[tuple[str, str]]) -> str:
    labels: dict[str, int] = {}
    pc = addr
    for mnemonic, operands in body:
        if mnemonic == "label":
            labels[operands] = pc
            continue
        pc += 4
    lines = [f"{addr:08x} <{name}>:"]
    pc = addr
    for mnemonic, operands in body:
        if mnemonic == "label":
            continue
        resolved = _resolve_operands(operands, labels, name, addr)
        if mnemonic == "fence":
            word = "0ff0000f" if resolved == "iorw,iorw" else "0330000f"
        else:
            word = "00000013"
        line = f"   {pc:x}:\t{word}          \t{mnemonic}"
        if resolved:
            line += f"\t{resolved}"
        lines.append(line)
        pc += 4
    return "\n".join(lines)


def _image_text(
    *,
    submit_body: list[tuple[str, str]] | None = None,
    read_body: list[tuple[str, str]] | None = None,
    ack_body: list[tuple[str, str]] | None = None,
    trap_body: list[tuple[str, str]] | None = None,
) -> str:
    submit = _submit_body() if submit_body is None else submit_body
    read = _read_body() if read_body is None else read_body
    ack = _ack_body() if ack_body is None else ack_body
    trap = _trap_entry_body() if trap_body is None else trap_body
    blocks = [
        _render(0x100200, "trap_entry", trap),
        _render(0x100400, "trap_c_handler", [("ret", "")]),
        _render(0x100500, "npu_submit", submit),
        _render(0x1005A0, "npu_read_result", read),
        _render(0x100640, "npu_ack_result", ack),
    ]
    return "\n\n" + "\n\n".join(blocks) + "\n"


def _ack_with_bypass(jump: tuple[str, str]) -> str:
    """ACK driver with a control-flow mutation that leaves both fences in
    place (same count and linear order) but routes around the first one."""
    body = _ack_body()
    index = body.index(("fence", "iorw,iorw"))
    body.insert(index, jump)
    body.insert(index + 2, ("label", "after_first"))
    return _image_text(ack_body=body)


def _ack_with_bypass_sequence(prefix: list[tuple[str, str]]) -> str:
    """Same bypass mutation, but with a multi-instruction setup before the
    branch that the audit must evaluate with RV32 semantics."""
    body = _ack_body()
    index = body.index(("fence", "iorw,iorw"))
    body[index:index] = prefix
    body.insert(index + len(prefix) + 1, ("label", "after_first"))
    return _image_text(ack_body=body)


_NM_VALUES = {
    "trap_entry": ("t", 0x100200),
    "trap_c_handler": ("t", 0x100400),
    "trap_stack_guard_bottom": ("b", 0x101340),
    "trap_stack_bottom": ("b", 0x101350),
    "trap_stack_top": ("b", 0x101B50),
    "trap_stack_guard_top": ("b", 0x101B50),
    "trap_stack_guard_top_end": ("b", 0x101B60),
    "_stack_bottom": ("b", 0x130000),
    "_stack_start": ("b", 0x138000),
}

NM_OK = "".join(
    f"{value:08x} {kind} {name}\n"
    for name, (kind, value) in _NM_VALUES.items()
)

DISASM_OK = _image_text()


def _nm_replace(name: str, value: int) -> str:
    lines = []
    for line in NM_OK.splitlines():
        parts = line.split()
        if parts[2] == name:
            line = f"{value:08x} {parts[1]} {name}"
        lines.append(line)
    return "\n".join(lines) + "\n"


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


class SystemAssertionNegativeTests(unittest.TestCase):
    def test_requires_actual_failure_marker_and_no_success(self):
        marker = "PE_RTL_ASSERT_FAIL reason=weight_we_and_pipe_en"
        with tempfile.TemporaryDirectory() as temp:
            for code, output, accepted in ((-6, marker, True), (0, marker, False),
                    (-6, "unrelated error", False), (-6, marker * 2, False),
                    (-6, marker + "\nMMIO_TEST_PASS", False)):
                with self.subTest(code=code, output=output), mock.patch.object(
                        check_mmio, "run_and_log",
                        return_value=CompletedProcess([], code, output, "")):
                    if accepted:
                        check_mmio._system_assertion_negative(
                            Path("sim"), Path(temp), Path("firmware.elf"))
                    else:
                        with self.assertRaises(MmioFailure):
                            check_mmio._system_assertion_negative(
                                Path("sim"), Path(temp), Path("firmware.elf"))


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

    def test_unexpected_trap_run_ok(self):
        metrics = _validate_system_console(
            CONSOLE_OK_C, run_name="runC", injected_resets=0, armed=False
        )
        self.assertEqual(metrics["cycles"], 20000)
        self.assertEqual(metrics["instructions"], 5000)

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
                "MMIO_TEST_PASS checks=986\n", encoding="utf-8"
            )
            _validate_sim_log(
                tmp, "runA", ["MMIO_TEST_PASS checks=986"]
            )

    def test_line_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "ibex_npu_system.log").write_text(
                "MMIO_TEST_PASS checks=5\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(MmioFailure, "must be exactly"):
                _validate_sim_log(
                    tmp, "runA", ["MMIO_TEST_PASS checks=986"]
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

    def test_expected_unexpected_trap_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "ibex_npu_system.log").write_text(
                "MMIO_TEST_FAIL status=200\n", encoding="utf-8"
            )
            _validate_sim_log(
                tmp,
                "runC",
                ["MMIO_TEST_FAIL status=200"],
                allow_fail=True,
            )


class DisasmTests(unittest.TestCase):
    BASE_STATS = {
        "word_accesses": 19,
        "fences": 6,
        "trap_entry": 0x100200,
        "frame_bytes": 128,
        "trap_stack_bytes": 2048,
    }

    def test_valid_fixture_stats(self):
        self.assertEqual(
            validate_firmware_disasm(DISASM_OK, NM_OK, "normal"),
            self.BASE_STATS,
        )

    def test_ordinary_memory_accesses_ignored(self):
        body = _submit_body()
        body[1:1] = [
            ("lbu", "t0,0(a0)"),
            ("sb", "t0,1(a1)"),
            ("sw", "t0,2(a2)"),
        ]
        stats = validate_firmware_disasm(
            _image_text(submit_body=body), NM_OK, "normal"
        )
        self.assertEqual(stats, self.BASE_STATS)

    def test_fences_moved_to_end_fails(self):
        def move(body: list[tuple[str, str]]) -> list[tuple[str, str]]:
            fences = [item for item in body if item[0] == "fence"]
            rest = [item for item in body if item[0] != "fence"]
            return rest + fences

        text = _image_text(
            submit_body=move(_submit_body()),
            read_body=move(_read_body()),
            ack_body=move(_ack_body()),
        )
        with self.assertRaisesRegex(
            MmioFailure, "fence|unexpected MMIO event"
        ):
            validate_firmware_disasm(text, NM_OK, "normal")

    def test_fence_wrong_position_fails(self):
        body = _submit_body()
        index = body.index(("sw", "a4,8(a5)"))
        body[index], body[index + 1] = body[index + 1], body[index]
        with self.assertRaisesRegex(
            MmioFailure, "first fence must bracket exactly the COMMIT write"
        ):
            validate_firmware_disasm(
                _image_text(submit_body=body), NM_OK, "normal"
            )

    def test_wrong_fence_encoding_fails(self):
        body = _submit_body()
        body[body.index(("fence", "iorw,iorw"))] = ("fence", "rw,rw")
        with self.assertRaisesRegex(MmioFailure, "fence iorw,iorw"):
            validate_firmware_disasm(
                _image_text(submit_body=body), NM_OK, "normal"
            )

    def test_subword_mmio_access_fails(self):
        body = _submit_body()
        body[body.index(("sw", "a4,8(a5)"))] = ("sb", "a4,8(a5)")
        with self.assertRaisesRegex(MmioFailure, "32-bit lw/sw only"):
            validate_firmware_disasm(
                _image_text(submit_body=body), NM_OK, "normal"
            )

    def test_missing_audit_symbol_fails(self):
        with self.assertRaisesRegex(MmioFailure, "npu_ack_result"):
            validate_firmware_disasm(
                _image_text(ack_body=[]), NM_OK, "normal"
            )

    def test_legal_early_return_passes(self):
        body = _ack_body()
        body.insert(2, ("bnez", "t0,@error"))
        self.assertEqual(
            validate_firmware_disasm(
                _image_text(ack_body=body), NM_OK, "normal"
            ),
            self.BASE_STATS,
        )

    def test_submit_constant_loop_passes(self):
        stats = validate_firmware_disasm(
            _image_text(submit_body=_submit_loop_body()), NM_OK, "normal"
        )
        self.assertEqual(stats["fences"], 6)
        self.assertEqual(stats["word_accesses"], 12)

    def test_unconditional_jump_over_fence_fails(self):
        text = _ack_with_bypass(("j", "@after_first"))
        with self.assertRaisesRegex(MmioFailure, "two fence"):
            validate_firmware_disasm(text, NM_OK, "normal")

    def test_conditional_branch_over_fence_fails(self):
        text = _ack_with_bypass(("bnez", "t0,@after_first"))
        with self.assertRaisesRegex(MmioFailure, "two fence"):
            validate_firmware_disasm(text, NM_OK, "normal")

    def test_unreachable_fence_fails(self):
        text = _ack_with_bypass(("beq", "zero,zero,@after_first"))
        with self.assertRaisesRegex(MmioFailure, "two fence"):
            validate_firmware_disasm(text, NM_OK, "normal")

    def test_signed_msb_branch_bypass_fails(self):
        # t0 = 0x80000000 is negative in RV32, so hardware takes the branch
        # and skips the fence; only signed-32 comparison proves that.
        text = _ack_with_bypass_sequence(
            [
                ("lui", "t0,0x80000"),
                ("bltz", "t0,@after_first"),
            ]
        )
        with self.assertRaisesRegex(MmioFailure, "two fence"):
            validate_firmware_disasm(text, NM_OK, "normal")

    def test_add_wrap_bypass_fails(self):
        # 0x80000000 + 0x80000000 wraps to 0 in RV32, so beqz is taken and
        # the fence is skipped; an unwrapped 2^32 would prune that path.
        text = _ack_with_bypass_sequence(
            [
                ("lui", "t0,0x80000"),
                ("lui", "t1,0x80000"),
                ("add", "t0,t0,t1"),
                ("beqz", "t0,@after_first"),
            ]
        )
        with self.assertRaisesRegex(MmioFailure, "two fence"):
            validate_firmware_disasm(text, NM_OK, "normal")

    def test_xori_mmio_taint_bypass_fails(self):
        # t0 is a fresh register; the identity xori must keep the MMIO tag
        # so the byte store below is still visible to the sequence audit.
        text = _ack_with_bypass_sequence(
            [
                ("xori", "t0,a5,0"),
                ("sb", "zero,0(t0)"),
            ]
        )
        with self.assertRaisesRegex(MmioFailure, "32-bit lw/sw only"):
            validate_firmware_disasm(text, NM_OK, "normal")

    def test_or_mmio_taint_bypass_fails(self):
        # Same bypass through or with the zero register on a fresh dest.
        text = _ack_with_bypass_sequence(
            [
                ("or", "t0,a5,zero"),
                ("sb", "zero,0(t0)"),
            ]
        )
        with self.assertRaisesRegex(MmioFailure, "32-bit lw/sw only"):
            validate_firmware_disasm(text, NM_OK, "normal")

    def test_mmio_pointer_stored_to_stack_fails(self):
        # The pointer is spilled to the stack and reloaded; without a memory
        # model the reload would drop the tag and hide the byte store, so the
        # store itself must fail before the pointer source is lost.
        text = _ack_with_bypass_sequence(
            [
                ("sw", "a5,0(sp)"),
                ("lw", "t0,0(sp)"),
                ("sb", "zero,0(t0)"),
            ]
        )
        with self.assertRaisesRegex(MmioFailure, "ordinary memory"):
            validate_firmware_disasm(text, NM_OK, "normal")

    def test_constant_computed_into_window_fails(self):
        # 0x41000 - 2048 - 2048 wraps down to 0x40000, the NPU base; the
        # byte store through that constant base is a real MMIO access and
        # must face the same width check as a lui-tagged pointer.
        text = _ack_with_bypass_sequence(
            [
                ("lui", "t0,0x41"),
                ("addi", "t0,t0,-2048"),
                ("addi", "t0,t0,-2048"),
                ("sb", "zero,0(t0)"),
            ]
        )
        with self.assertRaisesRegex(MmioFailure, "32-bit lw/sw only"):
            validate_firmware_disasm(text, NM_OK, "normal")

    def test_window_constant_stored_to_stack_fails(self):
        # A constant that a 12-bit displacement could move into the NPU
        # window is a potential MMIO pointer; spilling it to the stack and
        # reloading would let the later window access escape the audit.
        text = _ack_with_bypass_sequence(
            [
                ("lui", "t0,0x41"),
                ("addi", "t0,t0,-2048"),
                ("sw", "t0,0(sp)"),
                ("lw", "t0,0(sp)"),
                ("lw", "t1,-2048(t0)"),
            ]
        )
        with self.assertRaisesRegex(MmioFailure, "ordinary memory"):
            validate_firmware_disasm(text, NM_OK, "normal")

    def test_unmodelable_mmio_derived_operation_fails(self):
        # A non-identity bitwise transform of the MMIO pointer cannot be
        # modeled; it must fail before the tag is silently dropped.
        text = _ack_with_bypass_sequence(
            [
                ("xori", "t0,a5,0xff"),
            ]
        )
        with self.assertRaisesRegex(
            MmioFailure, "unsupported address propagation"
        ):
            validate_firmware_disasm(text, NM_OK, "normal")

    def test_ordinary_unknown_derived_value_ignored(self):
        # Values derived from ordinary argument pointers keep the original
        # rule: they are not MMIO and their subword accesses stay invisible.
        body = _submit_body()
        body[1:1] = [
            ("xori", "t0,a0,0xff"),
            ("sb", "t0,3(a1)"),
        ]
        stats = validate_firmware_disasm(
            _image_text(submit_body=body), NM_OK, "normal"
        )
        self.assertEqual(stats, self.BASE_STATS)

    def test_branch_target_outside_symbol_fails(self):
        body = _ack_body()
        index = body.index(("beqz", "a4,@error"))
        body[index] = ("beqz", "a4,1005a0 <npu_ack_result+0x0>")
        with self.assertRaisesRegex(
            MmioFailure, "not an instruction inside the audited symbol"
        ):
            validate_firmware_disasm(
                _image_text(ack_body=body), NM_OK, "normal"
            )

    def test_unresolved_mmio_address_fails(self):
        body = _ack_body()
        body.insert(1, ("add", "a5,a5,t0"))
        with self.assertRaisesRegex(MmioFailure, "address propagation"):
            validate_firmware_disasm(
                _image_text(ack_body=body), NM_OK, "normal"
            )

    def test_mmio_pointer_tag_destroyed_fails(self):
        body = _ack_body()
        body.insert(1, ("andi", "a5,a5,255"))
        with self.assertRaisesRegex(MmioFailure, "MMIO pointer tag"):
            validate_firmware_disasm(
                _image_text(ack_body=body), NM_OK, "normal"
            )

    def test_unsupported_memory_operand_fails(self):
        body = _ack_body()
        body[body.index(("lw", "a4,4(a5)"))] = ("lw", "a4,4")
        with self.assertRaisesRegex(MmioFailure, "cannot parse"):
            validate_firmware_disasm(
                _image_text(ack_body=body), NM_OK, "normal"
            )

    @mock.patch("check_ibex._tool_path", return_value=Path("/bin/objdump"))
    @mock.patch(
        "check_mmio.run_and_log",
        side_effect=[_cp(DISASM_OK), _cp(NM_OK)],
    )
    def test_objdump_nm_integration(self, _run, _tool):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                check_firmware_disasm(
                    _fake_state(),
                    Path(tmp, "fw.elf"),
                    Path(tmp),
                    "normal",
                )
        self.assertIn("MMIO_DISASM_PASS variant=normal", out.getvalue())
        self.assertIn("drivers=3", out.getvalue())

    @mock.patch("check_ibex._tool_path", return_value=Path("/bin/objdump"))
    @mock.patch(
        "check_mmio.run_and_log",
        side_effect=[
            _cp(_ack_with_bypass(("j", "@after_first"))),
            _cp(NM_OK),
        ],
    )
    def test_negative_checker_rejects_jump_elf(self, _run, _tool):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                check_firmware_disasm_negative(
                    _fake_state(),
                    Path(tmp, "fw.elf"),
                    Path(tmp),
                    "disasm_jump",
                )
        self.assertIn("MMIO_DISASM_NEGATIVE_PASS", out.getvalue())

    @mock.patch("check_ibex._tool_path", return_value=Path("/bin/objdump"))
    @mock.patch(
        "check_mmio.run_and_log",
        side_effect=[_cp(DISASM_OK), _cp(NM_OK)],
    )
    def test_negative_checker_rejects_clean_elf(self, _run, _tool):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(MmioFailure, "must be rejected"):
                check_firmware_disasm_negative(
                    _fake_state(),
                    Path(tmp, "fw.elf"),
                    Path(tmp),
                    "disasm_jump",
                )


class TrapStackTests(unittest.TestCase):
    def _validate(
        self,
        body: list[tuple[str, str]],
        nm: str = NM_OK,
    ) -> None:
        validate_firmware_disasm(_image_text(trap_body=body), nm, "normal")

    def test_missing_frame_reservation_fails(self):
        body = _trap_entry_body()
        del body[1]
        with self.assertRaisesRegex(MmioFailure, "reserve the register frame"):
            self._validate(body)

    def test_frame_escape_fails(self):
        body = _trap_entry_body()
        body[body.index(("sw", "t6,116(sp)"))] = ("sw", "t6,128(sp)")
        with self.assertRaisesRegex(MmioFailure, "escapes the 128-byte frame"):
            self._validate(body)

    def test_old_sp_not_from_mscratch_fails(self):
        body = _trap_entry_body()
        body[body.index(("csrr", "ra,mscratch"))] = ("csrr", "a0,mscratch")
        with self.assertRaisesRegex(MmioFailure, "original sp"):
            self._validate(body)

    def test_missing_restore_switch_fails(self):
        body = _trap_entry_body()
        body[-2] = ("csrrw", "sp,mscratch,a0")
        with self.assertRaisesRegex(MmioFailure, "restore sp"):
            self._validate(body)

    def test_missing_register_restore_fails(self):
        body = _trap_entry_body()
        del body[body.index(("lw", "s11,100(sp)"))]
        with self.assertRaisesRegex(MmioFailure, "restore x1 and x3..x31"):
            self._validate(body)

    def test_misaligned_stack_symbols_fail(self):
        nm = _nm_replace("trap_stack_top", 0x101B54)
        with self.assertRaisesRegex(MmioFailure, "16-byte aligned"):
            self._validate(_trap_entry_body(), nm)


class FirmwareLockViewTests(unittest.TestCase):
    def test_view_values(self):
        view = _mmio_firmware_lock({"keep": 1})
        fw = view["firmware"]
        self.assertEqual(fw["expected_entry"], "0x100080")
        self.assertEqual(fw["expected_vectors_vma"], "0x100000")
        self.assertEqual(fw["expected_stack_section"], "0x130000")
        self.assertEqual(fw["expected_stack_start"], "0x138000")
        self.assertEqual(fw["expected_ram_base"], "0x100000")
        self.assertEqual(fw["expected_checks"], 986)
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
