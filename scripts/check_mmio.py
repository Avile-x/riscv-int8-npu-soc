#!/usr/bin/env python3
"""Check NPU MMIO with Verilator, Icarus and Yosys. The system test
builds and checks the firmware before running it on Ibex."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from subprocess import CompletedProcess

import check_array
import check_ibex
from check_ibex import ToolMissing, _combined, _sha256, verify_dependencies
from runner_common import prepare_build_dir, run_and_log

ROOT = Path(__file__).resolve().parents[1]
BUILD_ROOT = ROOT / "build"
UNIT_BUILD = BUILD_ROOT / "mmio_unit"
SIM4_BUILD = BUILD_ROOT / "mmio_unit_sim4"
SYS_BUILD = BUILD_ROOT / "mmio_system"

FW_DIR = ROOT / "sw/npu_mmio"
RTL_CORE = ROOT / "rtl/core"
RTL_SOC = ROOT / "rtl/soc"
TB_SOC = ROOT / "tb/soc"

UNIT_TOP = "tb_npu_mmio"
SYS_TOP = "tb_ibex_npu_system"
SYS_SIMULATOR = "Vtb_ibex_npu_system"
SIM_LOG = "ibex_npu_system.log"
SIM_BANNER = "Simulation of Ibex"
TERMINATION_MARKER = "Terminating simulation by software request."

VERILATOR_UNIT_TIMEOUT_S = 900.0
UNIT_RUN_TIMEOUT_S = 300.0
ICARUS_COMPILE_TIMEOUT_S = 300.0
ICARUS_RUN_TIMEOUT_S = 300.0
WATCHDOG_TIMEOUT_S = 20.0
FIRMWARE_TIMEOUT_S = 180.0
SYNTH_TIMEOUT_S = 300.0
SYS_VERILATOR_TIMEOUT_S = 1800.0
SYS_RUN_TIMEOUT_S = 900.0
VERSION_TIMEOUT_S = 30.0

UNIT_COUNTS = {
    "transactions": 1600,
    "checks": 2400,
    "illegal_cases": 100,
    "reset_cases": 3,
    "random_cases": 100,
    "backpressure_cases": 1,
    "staging_cases": 2,
    "continuous_cases": 8,
}

XZ_INJECTIONS = {
    "inj_x_req": "x_req",
    "inj_x_we": "x_we",
    "inj_x_be": "x_be",
    "inj_x_addr": "x_addr",
    "inj_x_wdata": "x_wdata",
    "inj_x_rst_n": "x_rst_n",
    "inj_x_cmd_ready": "x_cmd_ready",
    "inj_x_rvalid": "x_result_valid",
    "inj_x_rfields": "x_result",
    "inj_z_be": "z_be",
    "inj_z_addr": "z_addr",
    "inj_z_rfields": "z_result",
}

PRODUCER_INJECTIONS = {
    "inj_early_last": "producer_last_mismatch",
    "inj_bad_index": "producer_bad_index",
    "inj_dup_beat": "producer_dup_beat",
    "inj_id_mismatch": "producer_id_mismatch",
    "inj_valid_jitter": "producer_valid_drop",
}

FW_ENTRY = 0x100080
FW_VECTORS_VMA = 0x100000
FW_STACK_SECTION = 0x130000
FW_STACK_START = 0x138000
FW_RAM_BASE = 0x100000
FW_RAM_SIZE = 0x100000
FW_ISA = "rv32imc_zicsr"
FW_ABI = "ilp32"

MMIO_BASE = 0x00040000
MMIO_SIZE = 0x400
_MEM_DISP = 2048  # 12-bit signed load/store displacement
MMIO_STATUS = 0x004
MMIO_COMMIT = 0x008
MMIO_TASK_ID = 0x00C
MMIO_STAGING_FIRST = 0x010
MMIO_STAGING_LAST = 0x02F
MMIO_RESULT_ID = 0x030
MMIO_RESULT_META = 0x034
MMIO_RESULT_VALUE = 0x038
MMIO_RESULT_ACK = 0x03C
FENCE_IORW_IORW = 0x0FF0000F
TRAP_FRAME_BYTES = 128
TRAP_C_STACK_MIN = 1024

DRIVER_SYMBOLS = ("npu_submit", "npu_read_result", "npu_ack_result")
TRAP_STACK_SYMBOLS = (
    "trap_entry",
    "trap_c_handler",
    "trap_stack_guard_bottom",
    "trap_stack_bottom",
    "trap_stack_top",
    "trap_stack_guard_top",
    "trap_stack_guard_top_end",
    "_stack_bottom",
    "_stack_start",
)

NORMAL_PASS_LINE = "MMIO_TEST_PASS checks=986"
TIMEOUT_DETECTED_LINE = "MMIO_TIMEOUT_DETECTED rc=-6"
VARIANT_PASS_LINE = "MMIO_TEST_PASS checks=150 variant=timeout_recovery"
UNEXPECTED_TRAP_FAIL_LINE = "MMIO_TEST_FAIL status=200"
FAIL_PREFIX = "MMIO_TEST_FAIL status="

PASS_RE = re.compile(r"^MMIO_UNIT_PASS checks=(\d+)$", re.MULTILINE)
SUMMARY_RE = re.compile(
    r"^MMIO_SUMMARY transactions=(\d+) checks=(\d+) illegal_cases=(\d+) "
    r"reset_cases=(\d+) random_cases=(\d+) backpressure_cases=(\d+) "
    r"staging_cases=(\d+) continuous_cases=(\d+)$",
    re.MULTILINE,
)
FUNC_LABEL_RE = re.compile(r"^([0-9a-fA-F]+) <([^>]+)>:\s*$")
INSN_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]+)\s+([a-z][a-z0-9._]*)\s*(.*?)\s*$"
)
NM_RE = re.compile(r"^([0-9a-fA-F]+)\s+[A-Za-z]\s+(\S+)$")
MEM_OPERAND_RE = re.compile(
    r"^(?P<reg>[a-z][a-z0-9]*),\s*"
    r"(?P<off>-?(?:0x[0-9a-fA-F]+|\d+))\((?P<base>[a-z][a-z0-9]*)\)$"
)
_MEM_REF_RE = re.compile(
    r"^(?P<off>-?(?:0x[0-9a-fA-F]+|\d+))\((?P<base>[a-z][a-z0-9]*)\)$"
)
TRAP_CALL_RE = re.compile(r"^([0-9a-fA-F]+) <trap_c_handler>$")
SYS_INJECT_RE = re.compile(r"^NPU_SYS_INJECT (\S+(?: \S+)?)$", re.MULTILINE)
CYCLES_RE = re.compile(r"^Cycles:\s+(\d+)\s*$", re.MULTILINE)
INSTRET_RE = re.compile(r"^Instructions Retired:\s+(\d+)\s*$", re.MULTILINE)

FORBIDDEN_UNIT = ("MMIO_ASSERT_FAIL",)
FORBIDDEN_SYSTEM = ("SYS_ASSERT_FAIL", "MMIO_ASSERT_FAIL", "PE_RTL_ASSERT_FAIL")


class MmioFailure(RuntimeError):
    pass


class MmioTimeout(RuntimeError):
    pass


def _require_state() -> check_ibex.DependencyState:
    if check_ibex._RESOLVED is None:
        raise MmioFailure("verify_dependencies must run before any phase")
    return check_ibex._RESOLVED


def _normalize(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


# ---------------------------------------------------------------------------
# Unit run validation (shared by the Verilator and Icarus normal runs)
# ---------------------------------------------------------------------------


def validate_unit_run(text: str, origin: str) -> dict[str, int]:
    text = _normalize(text)
    passes = PASS_RE.findall(text)
    if len(passes) != 1:
        raise MmioFailure(
            f"{origin}: expected exactly one MMIO_UNIT_PASS marker, "
            f"got {passes!r}"
        )
    summaries = SUMMARY_RE.findall(text)
    if len(summaries) != 1:
        raise MmioFailure(
            f"{origin}: expected exactly one MMIO_SUMMARY line, "
            f"got {len(summaries)}"
        )
    counts = dict(
        zip(
            (
                "transactions",
                "checks",
                "illegal_cases",
                "reset_cases",
                "random_cases",
                "backpressure_cases",
                "staging_cases",
                "continuous_cases",
            ),
            (int(value) for value in summaries[0]),
        )
    )
    for key, floor in UNIT_COUNTS.items():
        if counts[key] < floor:
            raise MmioFailure(
                f"{origin}: {key}={counts[key]} below threshold {floor}"
            )
    if int(passes[0]) != counts["checks"]:
        raise MmioFailure(
            f"{origin}: MMIO_UNIT_PASS checks={passes[0]} disagrees with "
            f"summary checks={counts['checks']}"
        )
    for pattern in FORBIDDEN_UNIT:
        if pattern in text:
            raise MmioFailure(f"{origin}: forbidden pattern {pattern!r}")
    return counts


def validate_injection_run(
    text: str, rc: int, plusarg: str, expected_reason: str, origin: str
) -> None:
    text = _normalize(text)
    marker = f"MMIO_ASSERT_FAIL reason={expected_reason}"
    if rc == 0:
        raise MmioFailure(
            f"{origin}: +{plusarg} injection unexpectedly passed (exit 0)"
        )
    if marker not in text:
        raise MmioFailure(
            f"{origin}: +{plusarg} did not report {marker!r}"
        )
    if "MMIO_UNIT_PASS" in text:
        raise MmioFailure(
            f"{origin}: +{plusarg} emitted MMIO_UNIT_PASS despite failing"
        )
    if "MMIO_SUMMARY" in text:
        raise MmioFailure(
            f"{origin}: +{plusarg} reached MMIO_SUMMARY; injection did not "
            "fire"
        )


# ---------------------------------------------------------------------------
# check_unit: Verilator 2-state build, normal run, producer violations,
# watchdog and the Yosys synthesis check
# ---------------------------------------------------------------------------


def _verilator_compile_unit(build_dir: Path) -> Path:
    state = _require_state()
    obj_dir = build_dir / "obj"
    compile_log = build_dir / "verilator_compile.log"
    argv = [
        str(state.verilator),
        "--binary",
        "--assert",
        "--timing",
        "--trace",
        "-Wall",
        "-Wno-fatal",
        f"-I{RTL_CORE}",
        "--top-module",
        UNIT_TOP,
        "--Mdir",
        str(obj_dir),
        "-o",
        "sim_mmio",
        str(RTL_SOC / "npu_mmio.sv"),
        str(TB_SOC / "tb_npu_mmio.sv"),
    ]
    try:
        cp = run_and_log(argv, ROOT, VERILATOR_UNIT_TIMEOUT_S, compile_log)
    except subprocess.TimeoutExpired as exc:
        raise MmioTimeout(f"unit Verilator compile timed out; see {compile_log}") from exc
    except FileNotFoundError as exc:
        raise ToolMissing(f"verilator missing: {state.verilator}") from exc
    if cp.returncode != 0:
        raise MmioFailure(
            f"unit Verilator compile failed with exit {cp.returncode}; "
            f"see {compile_log}"
        )
    binary = obj_dir / "sim_mmio"
    if not binary.is_file():
        raise MmioFailure(f"unit simulation binary missing: {binary}")
    return binary


def _run_unit_binary(
    binary: Path, build_dir: Path, args: list[str], log_name: str
) -> CompletedProcess[str]:
    try:
        return run_and_log(
            [str(binary), *args],
            build_dir,
            UNIT_RUN_TIMEOUT_S,
            build_dir / log_name,
        )
    except subprocess.TimeoutExpired as exc:
        raise MmioTimeout(f"unit simulation timed out; see {log_name}") from exc
    except FileNotFoundError as exc:
        raise ToolMissing(f"unit simulator missing: {binary}") from exc


def _validate_watchdog_log(log_path: Path, label: str) -> None:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if "MMIO_UNIT_PASS" in text or "MMIO_SUMMARY" in text:
        raise MmioFailure(f"{label}: watchdog run reached pass markers")


def _check_watchdog(
    binary: Path, build_dir: Path, label: str
) -> None:
    log_path = build_dir / f"{label}_watchdog.log"
    try:
        _run_unit_binary(
            binary, build_dir, ["+inject_watchdog"], f"{label}_watchdog.log"
        )
    except MmioTimeout:
        _validate_watchdog_log(log_path, label)
        return
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if (
        "MMIO_ASSERT_FAIL reason=watchdog" in text
        and "MMIO_UNIT_PASS" not in text
        and "MMIO_SUMMARY" not in text
    ):
        return
    raise MmioFailure(f"{label}: watchdog run unexpectedly terminated")


def _run_verilator_negatives(binary: Path, build_dir: Path) -> None:
    for plusarg, reason in PRODUCER_INJECTIONS.items():
        result = _run_unit_binary(
            binary, build_dir, [f"+{plusarg}"], f"unit_{plusarg}.log"
        )
        validate_injection_run(
            _combined(result), result.returncode, plusarg, reason,
            "Verilator unit",
        )
        print(f"MMIO_NEGATIVE_PASS tool=verilator {plusarg} -> {reason}")
    _check_watchdog(binary, build_dir, "unit")
    print("MMIO_NEGATIVE_PASS tool=verilator inject_watchdog -> timeout")


def _run_icarus_negatives(
    binary: Path, windows_tool: bool, build_dir: Path
) -> None:
    for plusarg, reason in {**XZ_INJECTIONS, **PRODUCER_INJECTIONS}.items():
        result = _run_icarus(
            binary, windows_tool, build_dir, [f"+{plusarg}"],
            f"sim4_{plusarg}.log", ICARUS_RUN_TIMEOUT_S,
        )
        validate_injection_run(
            _combined(result), result.returncode, plusarg, reason,
            "Icarus sim4",
        )
        print(f"MMIO_NEGATIVE_PASS tool=icarus {plusarg} -> {reason}")
    try:
        _run_icarus(
            binary, windows_tool, build_dir, ["+inject_watchdog"],
            "sim4_watchdog.log", WATCHDOG_TIMEOUT_S,
        )
    except MmioTimeout:
        _validate_watchdog_log(build_dir / "sim4_watchdog.log", "Icarus sim4")
    else:
        text = (build_dir / "sim4_watchdog.log").read_text(
            encoding="utf-8", errors="replace"
        )
        if not (
            "MMIO_ASSERT_FAIL reason=watchdog" in text
            and "MMIO_UNIT_PASS" not in text
            and "MMIO_SUMMARY" not in text
        ):
            raise MmioFailure(
                "Icarus watchdog run unexpectedly terminated"
            )
    print("MMIO_NEGATIVE_PASS tool=icarus inject_watchdog -> timeout")


def check_unit(build_dir: Path) -> dict[str, int]:
    """Unit phase: Verilator 2-state and Icarus 4-state unit runs with their
    full negative matrices, plus the Yosys synthesis check."""
    prepare_build_dir(build_dir, BUILD_ROOT, MmioFailure)
    binary = _verilator_compile_unit(build_dir)
    normal = _run_unit_binary(binary, build_dir, [], "unit_normal.log")
    if normal.returncode != 0:
        raise MmioFailure(
            f"unit simulation failed with exit {normal.returncode}; "
            f"see unit_normal.log"
        )
    counts = validate_unit_run(_combined(normal), "Verilator unit")
    print(
        f"MMIO_UNIT_PASS tool=verilator checks={counts['checks']} "
        f"transactions={counts['transactions']}"
    )
    _run_verilator_negatives(binary, build_dir)
    check_synth(build_dir)

    sim4_dir = BUILD_ROOT / SIM4_BUILD.name
    prepare_build_dir(sim4_dir, BUILD_ROOT, MmioFailure)
    sim4_binary, windows_tool = _icarus_compile(sim4_dir)
    sim4_normal = _run_icarus(
        sim4_binary, windows_tool, sim4_dir, [], "sim4_normal.log",
        ICARUS_RUN_TIMEOUT_S,
    )
    if sim4_normal.returncode != 0:
        raise MmioFailure(
            f"Icarus normal run failed with exit {sim4_normal.returncode}; "
            f"see sim4_normal.log"
        )
    sim4_counts = validate_unit_run(_combined(sim4_normal), "Icarus sim4")
    print(
        f"MMIO_UNIT_PASS tool=icarus checks={sim4_counts['checks']} "
        f"transactions={sim4_counts['transactions']}"
    )
    _run_icarus_negatives(sim4_binary, windows_tool, sim4_dir)
    return counts


def check_synth(build_dir: Path) -> None:
    state = _require_state()
    yosys = shutil.which("yosys")
    if yosys is None:
        raise ToolMissing("yosys not found on PATH")
    log_path = build_dir / "yosys.log"
    script = (
        f"read_verilog -sv -DSYNTHESIS -I{RTL_CORE} "
        f"{RTL_SOC / 'npu_mmio.sv'}; synth -top npu_mmio"
    )
    try:
        cp = run_and_log(
            [yosys, "-q", "-p", script],
            ROOT,
            SYNTH_TIMEOUT_S,
            log_path,
        )
    except subprocess.TimeoutExpired as exc:
        raise MmioTimeout(f"yosys synthesis timed out; see {log_path}") from exc
    except FileNotFoundError as exc:
        raise ToolMissing(f"yosys missing: {yosys}") from exc
    text = _combined(cp)
    if cp.returncode != 0 or "ERROR" in text:
        raise MmioFailure(
            f"yosys synthesis of npu_mmio failed; see {log_path}"
        )
    print("MMIO_SYNTH_PASS tool=yosys top=npu_mmio")


# ---------------------------------------------------------------------------
# Icarus 4-state helpers: normal run, X/Z injections, producer
# violations and watchdog
# ---------------------------------------------------------------------------


def _four_state_paths() -> tuple[Path, Path, bool]:
    try:
        compiler, vvp, windows_tool = check_array._find_four_state_tool()
    except FileNotFoundError as exc:
        raise ToolMissing(str(exc)) from exc
    return Path(compiler), Path(vvp), windows_tool


def _tool_path(path: Path, windows_tool: bool) -> str:
    if windows_tool:
        return check_array._to_windows_path(path)
    return str(path)


def _icarus_compile(build_dir: Path) -> tuple[Path, bool]:
    compiler, vvp, windows_tool = _four_state_paths()
    binary = build_dir / "sim_mmio4.vvp"
    incdir = _tool_path(RTL_CORE, windows_tool)
    compile_log = build_dir / "icarus_compile.log"
    argv = [
        str(compiler),
        "-g2012",
        "-Wall",
        "-I",
        incdir,
        "-o",
        _tool_path(binary, windows_tool),
        _tool_path(RTL_CORE / "npu_types.sv", windows_tool),
        _tool_path(RTL_SOC / "npu_mmio.sv", windows_tool),
        _tool_path(TB_SOC / "tb_npu_mmio.sv", windows_tool),
    ]
    try:
        cp = run_and_log(argv, ROOT, ICARUS_COMPILE_TIMEOUT_S, compile_log)
    except subprocess.TimeoutExpired as exc:
        raise MmioTimeout(f"Icarus compile timed out; see {compile_log}") from exc
    except FileNotFoundError as exc:
        raise ToolMissing(f"Icarus missing: {compiler}") from exc
    text = _combined(cp)
    if cp.returncode != 0:
        raise MmioFailure(
            f"Icarus compile failed with exit {cp.returncode}; "
            f"see {compile_log}"
        )
    if re.search(r"^\S+:\s+error", text, re.MULTILINE) is not None:
        raise MmioFailure(f"Icarus compile reported errors; see {compile_log}")
    if not binary.is_file():
        raise MmioFailure(f"Icarus binary missing: {binary}")
    warnings = len(
        re.findall(r"sorry: constant selects", text)
    )
    return binary, windows_tool


def _run_icarus(
    binary: Path,
    windows_tool: bool,
    build_dir: Path,
    args: list[str],
    log_name: str,
    timeout_s: float,
) -> CompletedProcess[str]:
    _, vvp, _ = _four_state_paths()
    try:
        return run_and_log(
            [str(vvp), _tool_path(binary, windows_tool), *args],
            build_dir,
            timeout_s,
            build_dir / log_name,
        )
    except subprocess.TimeoutExpired as exc:
        raise MmioTimeout(f"Icarus run timed out; see {log_name}") from exc
    except FileNotFoundError as exc:
        raise ToolMissing(f"vvp missing: {vvp}") from exc


# ---------------------------------------------------------------------------
# firmware build, ELF structure and disassembly checks
# ---------------------------------------------------------------------------


def _mmio_firmware_lock(lock: dict) -> dict:
    view = {key: value for key, value in lock.items()}
    view["firmware"] = {
        "sources": [
            "sw/npu_mmio/start.S",
            "sw/npu_mmio/npu_mmio_test.c",
            "sw/npu_mmio/link.ld",
        ],
        "isa": FW_ISA,
        "abi": FW_ABI,
        "expected_entry": hex(FW_ENTRY),
        "expected_vectors_vma": hex(FW_VECTORS_VMA),
        "expected_stack_section": hex(FW_STACK_SECTION),
        "expected_stack_start": hex(FW_STACK_START),
        "expected_ram_base": hex(FW_RAM_BASE),
        "expected_checks": 986,
    }
    return view


def _build_firmware(
    state: check_ibex.DependencyState,
    build_dir: Path,
    lock: dict,
    *,
    label: str,
    defines: tuple[str, ...] = (),
) -> tuple[Path, str]:
    fw_dir = build_dir / "fw"
    fw_dir.mkdir(parents=True, exist_ok=True)
    elf = fw_dir / f"mmio_test_{label}.elf"
    link_ld = FW_DIR / "link.ld"
    sources = [FW_DIR / "start.S", FW_DIR / "npu_mmio_test.c"]
    for path in (link_ld, *sources):
        if not path.is_file():
            raise MmioFailure(f"firmware source missing: {path}")
    argv = [str(state.gcc)]
    for directory in state.b_dirs:
        argv += ["-B", str(directory)]
    argv += [str(flag) for flag in lock["firmware"]["gcc_flags"]]
    argv += [str(define) for define in defines]
    argv += [
        "-T",
        str(link_ld),
        *(str(path) for path in sources),
        "-o",
        str(elf),
        f"-Wl,-Map,{fw_dir / f'mmio_test_{label}.map'}",
    ]
    log_path = build_dir / f"firmware_{label}.log"
    try:
        cp = run_and_log(argv, ROOT, FIRMWARE_TIMEOUT_S, log_path)
    except subprocess.TimeoutExpired as exc:
        raise MmioTimeout(f"firmware build timed out; see {log_path}") from exc
    except FileNotFoundError as exc:
        raise ToolMissing(f"firmware compiler missing: {state.gcc}") from exc
    if cp.returncode != 0:
        raise MmioFailure(
            f"firmware build ({label}) failed with exit {cp.returncode}; "
            f"see {log_path}"
        )
    meta = check_ibex._check_firmware_elf(
        state, elf, build_dir, _mmio_firmware_lock(lock)
    )
    print(
        f"MMIO_FIRMWARE_PASS variant={label} entry={meta['entry']} "
        f"arch={meta['arch']} elf_sha256={meta['sha256']}"
    )
    return elf, str(meta["sha256"])


@dataclass(frozen=True)
class _Instruction:
    addr: int
    word: int
    mnemonic: str
    operands: str


@dataclass(frozen=True)
class _Event:
    kind: str
    offset: int | None
    width: int
    addr: int
    word: int = 0


@dataclass(frozen=True)
class _Value:
    kind: str
    value: int | None


_ABI_TO_X = {
    "zero": "x0", "ra": "x1", "sp": "x2", "gp": "x3", "tp": "x4",
    "t0": "x5", "t1": "x6", "t2": "x7", "s0": "x8", "fp": "x8",
    "s1": "x9", "a0": "x10", "a1": "x11", "a2": "x12", "a3": "x13",
    "a4": "x14", "a5": "x15", "a6": "x16", "a7": "x17", "s2": "x18",
    "s3": "x19", "s4": "x20", "s5": "x21", "s6": "x22", "s7": "x23",
    "s8": "x24", "s9": "x25", "s10": "x26", "s11": "x27", "t3": "x28",
    "t4": "x29", "t5": "x30", "t6": "x31",
}
_XREG_RE = re.compile(r"^x(?:[0-9]|[12][0-9]|3[01])$")
_LOAD_WIDTHS = {"lb": 1, "lbu": 1, "lh": 2, "lhu": 2, "lw": 4}
_STORE_WIDTHS = {"sb": 1, "sh": 2, "sw": 4}
_NO_DEST = frozenset(
    {
        "beq", "bne", "beqz", "bnez", "blt", "bge", "bltu", "bgeu",
        "bltz", "bgez", "blez", "bgtz", "j", "jr", "ret", "ecall",
        "ebreak", "mret", "wfi", "nop", "fence", "fence.i",
    }
)


def _xreg(name: str) -> str | None:
    name = name.strip()
    if name in _ABI_TO_X:
        return _ABI_TO_X[name]
    if _XREG_RE.match(name):
        return name
    return None


def _operands(insn: _Instruction) -> list[str]:
    if not insn.operands:
        return []
    return [part.strip() for part in insn.operands.split(",")]


def _norm_operands(insn: _Instruction) -> str:
    return re.sub(r"\s+", "", insn.operands)


def _mem_operand(operands: str) -> tuple[str, int, str] | None:
    match = MEM_OPERAND_RE.match(operands)
    if match is None:
        return None
    return match.group("reg"), int(match.group("off"), 0), match.group("base")


def _operand_registers(token: str) -> list[str]:
    """Registers read by one operand token, including ``off(base)``."""
    token = token.strip()
    ref = _MEM_REF_RE.match(token)
    if ref is not None:
        return [ref.group("base")]
    return [] if _xreg(token) is None else [token]


def _parse_disassembly(
    text: str,
) -> tuple[dict[str, list[_Instruction]], dict[str, int]]:
    funcs: dict[str, list[_Instruction]] = {}
    addrs: dict[str, int] = {}
    current: str | None = None
    for raw in text.splitlines():
        label = FUNC_LABEL_RE.match(raw)
        if label:
            current = label.group(2)
            funcs.setdefault(current, [])
            addrs.setdefault(current, int(label.group(1), 16))
            continue
        match = INSN_RE.match(raw)
        if match is None or current is None:
            continue
        operands = match.group(4).split("#", 1)[0].strip()
        funcs[current].append(
            _Instruction(
                int(match.group(1), 16),
                int(match.group(2), 16),
                match.group(3),
                operands,
            )
        )
    return funcs, addrs


def _parse_nm(text: str) -> dict[str, int]:
    symbols: dict[str, int] = {}
    for raw in text.splitlines():
        match = NM_RE.match(raw.strip())
        if match is not None:
            symbols[match.group(2)] = int(match.group(1), 16)
    return symbols


_MAX_CFG_PATHS = 4096
_MAX_CFG_STEPS = 500_000

_COND_BRANCHES = frozenset(
    {
        "beq", "bne", "beqz", "bnez", "blt", "bge", "bltu", "bgeu",
        "bltz", "bgez", "blez", "bgtz",
    }
)
_UNSUPPORTED_CONTROL = frozenset(
    {"jal", "jalr", "jr", "call", "tail", "ecall", "ebreak", "mret", "wfi"}
)
_TARGET_RE = re.compile(r"^\s*(?:0x)?([0-9a-fA-F]+)\b")


def _insn_len(insn: _Instruction) -> int:
    return 2 if (insn.word & 0x3) != 0x3 else 4


def _branch_target(insn: _Instruction) -> int | None:
    parts = _operands(insn)
    if not parts:
        return None
    match = _TARGET_RE.match(parts[-1])
    return None if match is None else int(match.group(1), 16)


_U32_MASK = 0xFFFF_FFFF


def _u32(value: int) -> int:
    """RV32 register write-back: keep the low 32 bits."""
    return value & _U32_MASK


def _s32(value: int) -> int:
    """RV32 signed interpretation of a 32-bit register value."""
    value = _u32(value)
    return value - 0x1_0000_0000 if value & 0x8000_0000 else value


def _reg_value(regs: dict[str, _Value], name: str) -> _Value | None:
    xreg = _xreg(name)
    if xreg is None:
        return None
    if xreg == "x0":
        return _Value("const", 0)
    return regs.get(xreg)


def _reg_const(regs: dict[str, _Value], name: str) -> int | None:
    value = _reg_value(regs, name)
    if value is not None and value.kind == "const":
        return value.value
    return None


def _branch_taken(
    insn: _Instruction, regs: dict[str, _Value]
) -> bool | None:
    """Evaluate a branch when all operands are known constants.

    ``None`` means "unknown": both successors are explored. Only provably
    constant conditions are pruned, so an unreachable fence cannot hide
    behind a fabricated constant branch. Constants are 32-bit register
    values: signed comparisons use ``_s32`` and unsigned ones ``_u32``,
    exactly as the RV32 hardware does.
    """
    mnemonic = insn.mnemonic
    parts = _operands(insn)
    if not parts:
        return None
    operands = parts[:-1]
    if mnemonic in ("beqz", "bnez", "bltz", "bgez", "blez", "bgtz"):
        if len(operands) != 1:
            return None
        value = _reg_const(regs, operands[0])
        if value is None:
            return None
        signed = _s32(value)
        if mnemonic == "beqz":
            return _u32(value) == 0
        if mnemonic == "bnez":
            return _u32(value) != 0
        if mnemonic == "bltz":
            return signed < 0
        if mnemonic == "bgez":
            return signed >= 0
        if mnemonic == "blez":
            return signed <= 0
        return signed > 0
    if len(operands) != 2:
        return None
    left = _reg_const(regs, operands[0])
    right = _reg_const(regs, operands[1])
    if left is None or right is None:
        return None
    if mnemonic == "beq":
        return _u32(left) == _u32(right)
    if mnemonic == "bne":
        return _u32(left) != _u32(right)
    if mnemonic == "blt":
        return _s32(left) < _s32(right)
    if mnemonic == "bge":
        return _s32(left) >= _s32(right)
    if mnemonic == "bltu":
        return _u32(left) < _u32(right)
    if mnemonic == "bgeu":
        return _u32(left) >= _u32(right)
    return None


def _state_key(regs: dict[str, _Value]) -> tuple[tuple[str, str, int], ...]:
    return tuple(
        sorted(
            (name, value.kind, value.value)
            for name, value in regs.items()
            if value.value is not None
        )
    )


def _access_window(
    base_value: _Value | None, offset: int
) -> tuple[bool, int | None]:
    """Classify a memory access as MMIO and resolve its window offset.

    A base carrying the MMIO tag from ``lui 0x40`` is MMIO by definition and
    keeps its possibly out-of-window offset for the later range checks. A
    base that is a known constant is MMIO when the RV32 effective address
    ``u32(base + offset)`` falls inside the NPU window, so arithmetically
    computed addresses are audited like tagged pointers.
    """
    if base_value is None:
        return False, None
    if base_value.kind == "mmio":
        if base_value.value is None:
            return True, None
        return True, base_value.value + offset
    if base_value.kind == "const" and base_value.value is not None:
        absolute = _u32(base_value.value + offset)
        if MMIO_BASE <= absolute < MMIO_BASE + MMIO_SIZE:
            return True, absolute - MMIO_BASE
    return False, None


def _untracked_window_pointer(value: _Value | None) -> bool:
    """True when storing ``value`` to ordinary memory loses a pointer the
    audit would resolve into the NPU window.

    An MMIO-tagged value is a window pointer. A known constant is one when
    it lies in the window, or when a 12-bit load/store displacement could
    move it into the window: there is no memory model, so a reload would
    silently drop the address.
    """
    if value is None:
        return False
    if value.kind == "mmio":
        return True
    return (
        value.kind == "const"
        and value.value is not None
        and MMIO_BASE - _MEM_DISP <= value.value
        < MMIO_BASE + MMIO_SIZE + _MEM_DISP
    )


def _step_insn(
    insn: _Instruction,
    regs: dict[str, _Value],
    func: str,
    label: str,
) -> _Event | None:
    """Abstract execution of one instruction (taint/constant propagation).

    Pointer bases are MMIO when they carry the ``lui 0x40`` tag or when a
    known constant base resolves into the NPU window; ordinary memory
    accesses on argument pointers stay invisible to the sequence checker.
    An MMIO-derived access with an unresolvable offset keeps ``None`` and
    is rejected later instead of being silently ignored, an unsupported
    operation that would destroy an MMIO pointer tag fails immediately, and
    an MMIO window pointer stored into ordinary memory fails before the tag
    is lost (there is no memory model to reload it from).
    """
    mnemonic = insn.mnemonic

    def fail(what: str) -> MmioFailure:
        return MmioFailure(
            f"{label}: {func} @0x{insn.addr:x}: {what}; unsupported address "
            "propagation"
        )

    def get(name: str) -> _Value | None:
        return _reg_value(regs, name)

    def put(name: str, value: _Value | None) -> None:
        xreg = _xreg(name)
        if xreg is None or xreg == "x0":
            return
        if value is None:
            old = regs.pop(xreg, None)
            if old is not None and old.kind == "mmio":
                raise fail(f"'{mnemonic}' destroys the MMIO pointer tag")
        elif value.kind == "const" and value.value is not None:
            # Every write-back is an RV32 register value: wrap to 32 bits.
            regs[xreg] = _Value("const", _u32(value.value))
        else:
            regs[xreg] = value

    def source_mmio(*names: str) -> _Value | None:
        for name in names:
            value = get(name)
            if value is not None and value.kind == "mmio":
                return value
        return None

    if mnemonic == "fence":
        return _Event("F", None, 0, insn.addr, word=insn.word)
    if mnemonic in _LOAD_WIDTHS:
        mem = _mem_operand(insn.operands)
        if mem is None:
            raise fail(f"cannot parse the '{mnemonic}' memory operand")
        dest, offset, base = mem
        is_mmio, window_offset = _access_window(get(base), offset)
        event = None
        if is_mmio:
            event = _Event(
                "R", window_offset, _LOAD_WIDTHS[mnemonic], insn.addr
            )
        xreg = _xreg(dest)
        if xreg is not None and xreg != "x0":
            # Modeled load: the destination loses its tag by definition.
            regs.pop(xreg, None)
        return event
    if mnemonic in _STORE_WIDTHS:
        mem = _mem_operand(insn.operands)
        if mem is None:
            raise fail(f"cannot parse the '{mnemonic}' memory operand")
        source, offset, base = mem
        is_mmio, window_offset = _access_window(get(base), offset)
        source_value = get(source)
        if _untracked_window_pointer(source_value) and not is_mmio:
            raise MmioFailure(
                f"{label}: {func} @0x{insn.addr:x}: '{mnemonic}' stores an "
                "MMIO-window pointer value into ordinary memory; the pointer "
                "cannot be tracked through a reload"
            )
        if is_mmio:
            return _Event(
                "W", window_offset, _STORE_WIDTHS[mnemonic], insn.addr
            )
        return None
    parts = _operands(insn)
    if mnemonic == "lui" and len(parts) == 2:
        try:
            value = _u32(int(parts[1], 0) << 12)
        except ValueError:
            put(parts[0], None)
            return None
        if value == MMIO_BASE:
            put(parts[0], _Value("mmio", 0))
        else:
            put(parts[0], _Value("const", value))
        return None
    if mnemonic == "li" and len(parts) == 2:
        try:
            value = int(parts[1], 0)
        except ValueError:
            put(parts[0], None)
            return None
        put(parts[0], _Value("const", value))
        return None
    if mnemonic == "mv" and len(parts) == 2:
        put(parts[0], get(parts[1]))
        return None
    if mnemonic == "addi" and len(parts) == 3:
        source = get(parts[1])
        try:
            immediate = int(parts[2], 0)
        except ValueError:
            if source is not None and source.kind == "mmio":
                raise fail(
                    f"'{mnemonic}' has an unparsable immediate and cannot "
                    "preserve the MMIO pointer tag"
                )
            put(parts[0], None)
            return None
        if source is None:
            put(parts[0], None)
        elif source.kind == "const":
            put(
                parts[0],
                _Value("const", (source.value or 0) + immediate),
            )
        else:
            offset = (
                None if source.value is None else source.value + immediate
            )
            put(parts[0], _Value("mmio", offset))
        return None
    if mnemonic == "add" and len(parts) == 3:
        left = get(parts[1])
        right = get(parts[2])
        if left is not None and left.kind == "mmio":
            if (
                right is None
                or right.kind != "const"
                or left.value is None
                or right.value is None
            ):
                put(parts[0], _Value("mmio", None))
            else:
                put(parts[0], _Value("mmio", left.value + right.value))
        elif right is not None and right.kind == "mmio":
            if (
                left is None
                or left.kind != "const"
                or right.value is None
                or left.value is None
            ):
                put(parts[0], _Value("mmio", None))
            else:
                put(parts[0], _Value("mmio", right.value + left.value))
        elif (
            left is not None
            and right is not None
            and left.kind == "const"
            and right.kind == "const"
            and left.value is not None
            and right.value is not None
        ):
            put(parts[0], _Value("const", left.value + right.value))
        else:
            put(parts[0], None)
        return None
    if mnemonic in ("andi", "ori", "xori") and len(parts) == 3:
        source = get(parts[1])
        try:
            immediate = int(parts[2], 0)
        except ValueError:
            if source is not None and source.kind == "mmio":
                raise fail(
                    f"'{mnemonic}' has an unparsable immediate and cannot "
                    "preserve the MMIO pointer tag"
                )
            put(parts[0], None)
            return None
        if source is not None and source.kind == "mmio":
            identity = (
                (mnemonic == "andi" and _u32(immediate) == _U32_MASK)
                or (mnemonic != "andi" and _u32(immediate) == 0)
            )
            if not identity:
                raise fail(
                    f"'{mnemonic}' with immediate {immediate} cannot "
                    "preserve the MMIO pointer tag"
                )
            put(parts[0], _Value("mmio", source.value))
            return None
        if source is None or source.value is None:
            put(parts[0], None)
            return None
        value = {
            "andi": source.value & immediate,
            "ori": source.value | immediate,
            "xori": source.value ^ immediate,
        }[mnemonic]
        put(parts[0], _Value("const", value))
        return None
    if mnemonic in ("slli", "srli", "srai") and len(parts) == 3:
        source = get(parts[1])
        try:
            shift = int(parts[2], 0)
        except ValueError:
            if source is not None and source.kind == "mmio":
                raise fail(
                    f"'{mnemonic}' has an unparsable shift and cannot "
                    "preserve the MMIO pointer tag"
                )
            put(parts[0], None)
            return None
        if source is not None and source.kind == "mmio":
            if (shift & 0x1F) != 0:
                raise fail(
                    f"'{mnemonic}' by {shift} cannot preserve the MMIO "
                    "pointer tag"
                )
            put(parts[0], _Value("mmio", source.value))
            return None
        if source is None or source.value is None:
            put(parts[0], None)
            return None
        if mnemonic == "slli":
            value = _u32(source.value << shift)
        elif mnemonic == "srli":
            value = _u32(source.value) >> shift
        else:
            value = _u32(_s32(source.value) >> shift)
        put(parts[0], _Value("const", value))
        return None
    if mnemonic in ("sll", "srl", "sra", "or", "and", "xor", "sub") and len(
        parts
    ) == 3:
        left = get(parts[1])
        right = get(parts[2])
        mmio = left if left is not None and left.kind == "mmio" else None
        other = right
        if mmio is None and right is not None and right.kind == "mmio":
            mmio = right
            other = left
        if mmio is not None:
            other_const = (
                other.value
                if other is not None and other.kind == "const"
                else None
            )
            if mnemonic == "or":
                identity = other_const is not None and _u32(other_const) == 0
            elif mnemonic == "and":
                identity = (
                    other_const is not None
                    and _u32(other_const) == _U32_MASK
                )
            elif mnemonic == "xor":
                identity = other_const is not None and _u32(other_const) == 0
            elif mnemonic == "sub":
                identity = (
                    mmio is left
                    and other_const is not None
                    and _u32(other_const) == 0
                )
            else:
                identity = (
                    mmio is left
                    and other_const is not None
                    and (other_const & 0x1F) == 0
                )
            if not identity:
                raise fail(
                    f"'{mnemonic}' cannot preserve a value derived from the "
                    "MMIO pointer tag"
                )
            put(parts[0], _Value("mmio", mmio.value))
            return None
        if (
            left is None
            or right is None
            or left.kind != "const"
            or right.kind != "const"
            or left.value is None
            or right.value is None
        ):
            put(parts[0], None)
            return None
        value = {
            "sll": _u32(left.value << (right.value & 0x1F)),
            "srl": _u32(left.value) >> (right.value & 0x1F),
            "sra": _u32(_s32(left.value) >> (right.value & 0x1F)),
            "or": _u32(left.value | right.value),
            "and": _u32(left.value & right.value),
            "xor": _u32(left.value ^ right.value),
            "sub": _u32(left.value - right.value),
        }[mnemonic]
        put(parts[0], _Value("const", value))
        return None
    if mnemonic in _NO_DEST:
        return None
    if parts:
        for token in parts[1:]:
            for name in _operand_registers(token):
                if source_mmio(name) is not None:
                    raise fail(
                        f"'{mnemonic}' cannot model a value derived from "
                        "the MMIO pointer tag"
                    )
        put(parts[0], None)
    return None


def _successors(
    insn: _Instruction,
    regs: dict[str, _Value],
    by_addr: dict[int, _Instruction],
    end: int,
    func: str,
    label: str,
) -> list[int]:
    mnemonic = insn.mnemonic
    fallthrough = insn.addr + _insn_len(insn)

    def target_of(what: str) -> int:
        target = _branch_target(insn)
        if target is None:
            raise MmioFailure(
                f"{label}: {func} @0x{insn.addr:x}: cannot resolve the "
                f"{what} target; unsupported control flow"
            )
        if target not in by_addr:
            raise MmioFailure(
                f"{label}: {func} @0x{insn.addr:x}: {what} target "
                f"0x{target:x} is not an instruction inside the audited "
                "symbol; unsupported control flow"
            )
        return target

    def next_pc() -> int | None:
        if fallthrough == end:
            return None
        if fallthrough not in by_addr:
            raise MmioFailure(
                f"{label}: {func} @0x{insn.addr:x}: fallthrough "
                f"0x{fallthrough:x} is not an instruction inside the "
                "audited symbol; unsupported control flow"
            )
        return fallthrough

    if mnemonic in _COND_BRANCHES:
        target = target_of("branch")
        taken = _branch_taken(insn, regs)
        if taken is True:
            return [target]
        if taken is False:
            nxt = next_pc()
            return [] if nxt is None else [nxt]
        nxt = next_pc()
        if nxt is None:
            return [target]
        if nxt == target:
            return [target]
        return [nxt, target]
    if mnemonic == "j":
        return [target_of("jump")]
    if mnemonic == "ret":
        return []
    if mnemonic in ("jr", "jalr"):
        norm = re.sub(r"\s+", "", insn.operands)
        if norm in ("ra", "zero,0(ra)", "x0,0(ra)", "0(ra)"):
            return []
        raise MmioFailure(
            f"{label}: {func} @0x{insn.addr:x}: unsupported indirect "
            f"control flow '{insn.mnemonic} {insn.operands}'"
        )
    if mnemonic in _UNSUPPORTED_CONTROL:
        raise MmioFailure(
            f"{label}: {func} @0x{insn.addr:x}: unsupported control "
            f"flow '{insn.mnemonic} {insn.operands}'"
        )
    nxt = next_pc()
    return [] if nxt is None else [nxt]


def _simulate_paths(
    insns: list[_Instruction], func: str, label: str
) -> list[tuple[bool, tuple[_Event, ...]]]:
    """Enumerate reachable paths through one audited driver body.

    Returns ``(terminal, events)`` per path. ``terminal=False`` marks a
    path cut at an already-seen (pc, abstract-state) pair, i.e. a loop
    iteration; its prefix is still checked. Unsupported target/register
    control flow raises instead of being ignored.
    """
    by_addr = {insn.addr: insn for insn in insns}
    if len(by_addr) != len(insns):
        raise MmioFailure(
            f"{label}: {func}: duplicate instruction addresses in the "
            "audited symbol"
        )
    end = insns[-1].addr + _insn_len(insns[-1])
    paths: list[tuple[bool, tuple[_Event, ...]]] = []
    stack: list[
        tuple[int, dict[str, _Value], list[_Event], set[tuple[int, tuple]]]
    ] = [(insns[0].addr, {}, [], set())]
    steps = 0
    while stack:
        pc, regs, events, visited = stack.pop()
        while True:
            steps += 1
            if steps > _MAX_CFG_STEPS:
                raise MmioFailure(
                    f"{label}: {func}: control-flow exploration exceeded "
                    f"{_MAX_CFG_STEPS} steps; unsupported loop shape"
                )
            if len(paths) > _MAX_CFG_PATHS:
                raise MmioFailure(
                    f"{label}: {func}: more than {_MAX_CFG_PATHS} "
                    "control-flow paths; unsupported control flow"
                )
            key = (pc, _state_key(regs))
            if key in visited:
                paths.append((False, tuple(events)))
                break
            visited.add(key)
            insn = by_addr.get(pc)
            if insn is None:
                raise MmioFailure(
                    f"{label}: {func}: control flow reached unmapped "
                    f"address 0x{pc:x}"
                )
            event = _step_insn(insn, regs, func, label)
            if event is not None:
                events.append(event)
            successors = _successors(insn, regs, by_addr, end, func, label)
            if not successors:
                paths.append((True, tuple(events)))
                break
            for alternative in successors[1:]:
                stack.append(
                    (
                        alternative,
                        dict(regs),
                        list(events),
                        set(visited),
                    )
                )
            pc = successors[0]
    return paths


def _sig(event: _Event) -> tuple[str, int | None, int]:
    return event.kind, event.offset, event.width


def _check_driver_events(
    events: list[_Event], func: str, label: str
) -> None:
    for event in events:
        if event.kind == "F":
            if event.word != FENCE_IORW_IORW:
                raise MmioFailure(
                    f"{label}: {func} @0x{event.addr:x}: fence encoding "
                    f"0x{event.word:08x} is not fence iorw,iorw "
                    f"(0x{FENCE_IORW_IORW:08x})"
                )
            continue
        if event.width != 4:
            raise MmioFailure(
                f"{label}: {func} @0x{event.addr:x}: {event.width}-byte "
                "MMIO access; the driver must use 32-bit lw/sw only"
            )
        if event.offset is None:
            raise MmioFailure(
                f"{label}: {func} @0x{event.addr:x}: MMIO offset could not "
                "be resolved by constant propagation; unsupported address "
                "propagation"
            )
        if event.offset < 0 or event.offset + event.width > MMIO_SIZE:
            raise MmioFailure(
                f"{label}: {func} @0x{event.addr:x}: MMIO offset "
                f"0x{event.offset:x} outside the NPU window"
            )
        if event.offset % 4 != 0:
            raise MmioFailure(
                f"{label}: {func} @0x{event.addr:x}: unaligned MMIO "
                f"offset 0x{event.offset:x}"
            )


def _validate_driver_sequence(
    func: str, events: list[_Event], label: str
) -> None:
    fences = [index for index, event in enumerate(events) if event.kind == "F"]
    if len(fences) != 2:
        raise MmioFailure(
            f"{label}: {func}: expected exactly two fence instructions "
            f"for the MMIO access, got {len(fences)}"
        )
    first, second = fences
    head = [_sig(event) for event in events[:first]]
    middle = [_sig(event) for event in events[first + 1:second]]
    tail = [_sig(event) for event in events[second + 1:]]

    if func == "npu_submit":
        index = 0
        while index < len(head) and head[index] == ("R", MMIO_STATUS, 4):
            index += 1
        if index == 0:
            raise MmioFailure(
                f"{label}: npu_submit: missing STATUS read before TASK_ID"
            )
        if index >= len(head) or head[index] != ("W", MMIO_TASK_ID, 4):
            raise MmioFailure(
                f"{label}: npu_submit: expected TASK_ID write after the "
                "idle STATUS check"
            )
        staging = head[index + 1:]
        if not staging:
            raise MmioFailure(
                f"{label}: npu_submit: no staging writes before the first "
                "fence"
            )
        for kind, offset, _ in staging:
            if (
                kind != "W"
                or offset is None
                or not (MMIO_STAGING_FIRST <= offset <= MMIO_STAGING_LAST)
            ):
                raise MmioFailure(
                    f"{label}: npu_submit: unexpected MMIO event between "
                    "TASK_ID and the first fence"
                )
        if middle != [("W", MMIO_COMMIT, 4)]:
            raise MmioFailure(
                f"{label}: npu_submit: the first fence must bracket exactly "
                "the COMMIT write"
            )
        if tail != [("R", MMIO_STATUS, 4)]:
            raise MmioFailure(
                f"{label}: npu_submit: the second fence must be followed by "
                "exactly one STATUS read"
            )
    elif func == "npu_read_result":
        if head != [("R", MMIO_STATUS, 4)]:
            raise MmioFailure(
                f"{label}: npu_read_result: expected exactly one STATUS read "
                "before the first fence"
            )
        if middle != [
            ("R", MMIO_RESULT_ID, 4),
            ("R", MMIO_RESULT_META, 4),
            ("R", MMIO_RESULT_VALUE, 4),
        ]:
            raise MmioFailure(
                f"{label}: npu_read_result: the first fence must bracket "
                "exactly the ID/META/VALUE reads"
            )
        if tail != [("R", MMIO_STATUS, 4)]:
            raise MmioFailure(
                f"{label}: npu_read_result: the second fence must be "
                "followed by exactly one STATUS read"
            )
    elif func == "npu_ack_result":
        if head != [("R", MMIO_STATUS, 4)]:
            raise MmioFailure(
                f"{label}: npu_ack_result: expected exactly one STATUS read "
                "before the first fence"
            )
        if middle != [("W", MMIO_RESULT_ACK, 4)]:
            raise MmioFailure(
                f"{label}: npu_ack_result: the first fence must bracket "
                "exactly the ACK write"
            )
        if tail:
            raise MmioFailure(
                f"{label}: npu_ack_result: no MMIO event may follow the "
                "second fence"
            )
    else:
        raise AssertionError(func)


def _is_status_read(event: _Event) -> bool:
    return (
        event.kind == "R"
        and event.offset == MMIO_STATUS
        and event.width == 4
    )


def _is_staging_write(event: _Event) -> bool:
    return (
        event.kind == "W"
        and event.offset is not None
        and MMIO_STAGING_FIRST <= event.offset <= MMIO_STAGING_LAST
        and event.width == 4
    )


def _is_fence(event: _Event) -> bool:
    return event.kind == "F"


def _legal_prefix(func: str, events: list[_Event]) -> bool:
    """True when ``events`` is a prefix of the required MMIO fence sequence.

    Only used for loop-cut paths: every terminal path must match the full
    sequence exactly or be a legal early exit (a STATUS check followed by
    return).
    """
    index = 0
    while index < len(events) and _is_status_read(events[index]):
        index += 1
    if index == len(events):
        return True
    if func == "npu_submit":
        if (
            events[index].kind != "W"
            or events[index].offset != MMIO_TASK_ID
        ):
            return False
        index += 1
        if index == len(events):
            return True
        while index < len(events) and _is_staging_write(events[index]):
            index += 1
        if index == len(events):
            return True
        if not _is_fence(events[index]):
            return False
        index += 1
        if index == len(events):
            return True
        if (
            events[index].kind != "W"
            or events[index].offset != MMIO_COMMIT
        ):
            return False
        index += 1
        if index == len(events):
            return True
        if not _is_fence(events[index]):
            return False
        index += 1
        if index == len(events):
            return True
        return (
            _is_status_read(events[index]) and index + 1 == len(events)
        )
    if func == "npu_read_result":
        if not _is_fence(events[index]):
            return False
        index += 1
        for expected in (MMIO_RESULT_ID, MMIO_RESULT_META, MMIO_RESULT_VALUE):
            if index == len(events):
                return True
            if (
                events[index].kind != "R"
                or events[index].offset != expected
            ):
                return False
            index += 1
        if index == len(events):
            return True
        if not _is_fence(events[index]):
            return False
        index += 1
        if index == len(events):
            return True
        return (
            _is_status_read(events[index]) and index + 1 == len(events)
        )
    if func == "npu_ack_result":
        if not _is_fence(events[index]):
            return False
        index += 1
        if index == len(events):
            return True
        if (
            events[index].kind != "W"
            or events[index].offset != MMIO_RESULT_ACK
        ):
            return False
        index += 1
        if index == len(events):
            return True
        if not _is_fence(events[index]):
            return False
        index += 1
        return index == len(events)
    raise AssertionError(func)


def _validate_driver_paths(
    func: str, paths: list[tuple[bool, tuple[_Event, ...]]], label: str
) -> None:
    full_paths = 0
    for terminal, path_events in paths:
        events = list(path_events)
        _check_driver_events(events, func, label)
        if all(_is_status_read(event) for event in events):
            continue
        if terminal:
            _validate_driver_sequence(func, events, label)
            full_paths += 1
        elif not _legal_prefix(func, events):
            raise MmioFailure(
                f"{label}: {func}: a reachable control-flow path leaves "
                "the MMIO fence sequence before returning to a loop head; "
                "fence ordering cannot be proven"
            )
    if full_paths == 0:
        raise MmioFailure(
            f"{label}: {func}: no reachable control-flow path executes "
            "the complete MMIO fence sequence"
        )


def _sp_adjust(
    insn: _Instruction, delta: int, label: str, what: str
) -> None:
    parts = _operands(insn)
    try:
        immediate = int(parts[2], 0) if len(parts) == 3 else None
    except ValueError:
        immediate = None
    if (
        insn.mnemonic != "addi"
        or len(parts) != 3
        or parts[0] != "sp"
        or parts[1] != "sp"
        or immediate != delta
    ):
        raise MmioFailure(
            f"{label}: trap_entry must {what} via addi sp,sp,{delta}"
        )


def _validate_trap_stack(
    funcs: dict[str, list[_Instruction]],
    addrs: dict[str, int],
    syms: dict[str, int],
    label: str,
) -> int:
    missing = [name for name in TRAP_STACK_SYMBOLS if name not in syms]
    if missing:
        raise MmioFailure(
            f"{label}: trap-stack symbols missing from the final ELF: "
            f"{missing}"
        )
    layout_names = (
        "trap_stack_guard_bottom",
        "trap_stack_bottom",
        "trap_stack_top",
        "trap_stack_guard_top",
        "trap_stack_guard_top_end",
        "_stack_bottom",
        "_stack_start",
    )
    for name in layout_names:
        if syms[name] % 16 != 0:
            raise MmioFailure(
                f"{label}: {name}=0x{syms[name]:x} is not 16-byte aligned"
            )
    guard_lo = syms["trap_stack_guard_bottom"]
    bottom = syms["trap_stack_bottom"]
    top = syms["trap_stack_top"]
    guard_top = syms["trap_stack_guard_top"]
    guard_end = syms["trap_stack_guard_top_end"]
    stack_lo = syms["_stack_bottom"]
    stack_hi = syms["_stack_start"]
    if guard_lo + 16 != bottom:
        raise MmioFailure(
            f"{label}: low guard must be exactly 16 bytes below the usable "
            "trap stack"
        )
    if guard_top != top:
        raise MmioFailure(
            f"{label}: high guard must start at trap_stack_top"
        )
    if guard_end != top + 16:
        raise MmioFailure(
            f"{label}: high guard must be exactly 16 bytes"
        )
    if bottom >= top:
        raise MmioFailure(f"{label}: empty trap stack")
    stack_bytes = top - bottom
    if stack_bytes < TRAP_FRAME_BYTES + TRAP_C_STACK_MIN:
        raise MmioFailure(
            f"{label}: trap stack is {stack_bytes} bytes; need at least "
            f"{TRAP_FRAME_BYTES} frame + {TRAP_C_STACK_MIN} C stack"
        )
    if guard_lo < FW_RAM_BASE or guard_end > FW_RAM_BASE + FW_RAM_SIZE:
        raise MmioFailure(
            f"{label}: trap stack lies outside the firmware RAM window"
        )
    if stack_lo >= stack_hi:
        raise MmioFailure(f"{label}: main stack region is empty")
    if not (guard_end <= stack_lo or stack_hi <= guard_lo):
        raise MmioFailure(
            f"{label}: trap stack overlaps the main stack region"
        )

    entry_addr = addrs.get("trap_entry")
    if entry_addr is None or entry_addr != syms["trap_entry"]:
        raise MmioFailure(
            f"{label}: trap_entry label/address does not match the symbol"
        )
    if entry_addr % 256 != 0:
        raise MmioFailure(
            f"{label}: trap_entry=0x{entry_addr:x} is not 256-byte aligned "
            "(Ibex masks mtvec[7:0])"
        )
    insns = funcs.get("trap_entry", [])
    if len(insns) < 10:
        raise MmioFailure(f"{label}: trap_entry disassembly is too short")
    if (
        insns[0].mnemonic != "csrrw"
        or _norm_operands(insns[0]) != "sp,mscratch,sp"
    ):
        raise MmioFailure(
            f"{label}: trap_entry must begin with csrrw sp,mscratch,sp"
        )
    _sp_adjust(
        insns[1], -TRAP_FRAME_BYTES, label, "reserve the register frame"
    )

    calls = [
        index
        for index, insn in enumerate(insns)
        if insn.mnemonic == "jal" and "trap_c_handler" in insn.operands
    ]
    if len(calls) != 1:
        raise MmioFailure(
            f"{label}: trap_entry must call trap_c_handler exactly once"
        )
    call_index = calls[0]
    target = TRAP_CALL_RE.match(insns[call_index].operands)
    if target is None or int(target.group(1), 16) != syms["trap_c_handler"]:
        raise MmioFailure(
            f"{label}: trap_entry call target does not match trap_c_handler"
        )
    if not any(
        insn.mnemonic in ("csrw", "csrrw")
        and "mepc" in insn.operands
        and "a0" in insn.operands
        for insn in insns[call_index + 1:]
    ):
        raise MmioFailure(
            f"{label}: trap_entry must write the handler return value to mepc"
        )

    stores: list[tuple[int, int, str]] = []
    loads: list[tuple[int, int, str]] = []
    for index, insn in enumerate(insns):
        is_load = insn.mnemonic in _LOAD_WIDTHS
        is_store = insn.mnemonic in _STORE_WIDTHS
        if not (is_load or is_store):
            continue
        mem = _mem_operand(insn.operands)
        if mem is None:
            continue
        reg, offset, base = mem
        if _xreg(base) != "x2":
            continue
        if index < 2:
            raise MmioFailure(
                f"{label}: trap_entry accesses the frame before switching "
                "stacks and reserving it"
            )
        width = (
            _LOAD_WIDTHS[insn.mnemonic]
            if is_load
            else _STORE_WIDTHS[insn.mnemonic]
        )
        if width != 4:
            raise MmioFailure(
                f"{label}: trap frame access must be word-sized"
            )
        if offset < 0 or offset + width > TRAP_FRAME_BYTES:
            raise MmioFailure(
                f"{label}: trap_entry {insn.mnemonic} at {offset}(sp) "
                f"escapes the {TRAP_FRAME_BYTES}-byte frame"
            )
        if is_store:
            stores.append((index, offset, reg))
        else:
            if _xreg(reg) == "x2":
                raise MmioFailure(
                    f"{label}: trap_entry must restore the original sp from "
                    "mscratch, not load it from the frame"
                )
            loads.append((index, offset, reg))

    expected = ["x1"] + [f"x{i}" for i in range(3, 32)]
    if any(index > call_index for index, _, _ in stores):
        raise MmioFailure(
            f"{label}: register frame store after the C handler call"
        )
    if any(index < call_index for index, _, _ in loads):
        raise MmioFailure(
            f"{label}: register frame load before the C handler call"
        )
    normal_stores = [item for item in stores if item[1] != 124]
    old_sp_stores = [item for item in stores if item[1] == 124]
    if len(old_sp_stores) != 1:
        raise MmioFailure(
            f"{label}: trap_entry must save the original sp exactly once "
            "at frame[31] (offset 124)"
        )
    saved = [_xreg(reg) for _, _, reg in normal_stores]
    if sorted(saved) != sorted(expected):
        raise MmioFailure(
            f"{label}: trap_entry must save x1 and x3..x31 exactly once "
            f"(got {saved})"
        )
    store_offsets = [offset for _, offset, _ in normal_stores]
    if len(set(store_offsets)) != len(store_offsets):
        raise MmioFailure(f"{label}: duplicate trap-frame store slot")
    old_index, _, old_reg = old_sp_stores[0]
    previous = insns[old_index - 1]
    if (
        previous.mnemonic != "csrr"
        or _norm_operands(previous) != f"{old_reg},mscratch"
    ):
        raise MmioFailure(
            f"{label}: frame[31] must receive the original sp read from "
            "mscratch"
        )

    normal_loads = [item for item in loads if item[1] != 124]
    restored = [_xreg(reg) for _, _, reg in normal_loads]
    if sorted(restored) != sorted(expected):
        raise MmioFailure(
            f"{label}: trap_entry must restore x1 and x3..x31 exactly once "
            f"(got {restored})"
        )
    load_offsets = [offset for _, offset, _ in normal_loads]
    if len(set(load_offsets)) != len(load_offsets):
        raise MmioFailure(f"{label}: duplicate trap-frame load slot")

    if insns[-1].mnemonic != "mret":
        raise MmioFailure(f"{label}: trap_entry must end with mret")
    if (
        insns[-2].mnemonic != "csrrw"
        or _norm_operands(insns[-2]) != "sp,mscratch,sp"
    ):
        raise MmioFailure(
            f"{label}: trap_entry must restore sp with csrrw sp,mscratch,sp "
            "immediately before mret"
        )
    _sp_adjust(
        insns[-3], TRAP_FRAME_BYTES, label, "release the register frame"
    )
    switches = [
        index
        for index, insn in enumerate(insns)
        if insn.mnemonic == "csrrw"
        and _norm_operands(insn) == "sp,mscratch,sp"
    ]
    if switches != [0, len(insns) - 2]:
        raise MmioFailure(
            f"{label}: trap_entry must switch stacks exactly twice"
        )
    if [index for index, insn in enumerate(insns) if insn.mnemonic == "mret"] != [
        len(insns) - 1
    ]:
        raise MmioFailure(f"{label}: trap_entry must contain one mret")
    return stack_bytes


def validate_firmware_disasm(
    disasm: str, nm_text: str, label: str
) -> dict[str, int]:
    funcs, addrs = _parse_disassembly(disasm)
    syms = _parse_nm(nm_text)
    accesses: set[int] = set()
    fences: set[int] = set()
    for name in DRIVER_SYMBOLS:
        insns = funcs.get(name, [])
        if not insns:
            raise MmioFailure(
                f"{label}: audit symbol {name} missing/empty in the final "
                "ELF; keep the driver body out-of-line (npu_mmio.h audit "
                "entry)"
            )
        paths = _simulate_paths(insns, name, label)
        _validate_driver_paths(name, paths, label)
        for _, path_events in paths:
            for event in path_events:
                if event.kind == "F":
                    fences.add(event.addr)
                else:
                    accesses.add(event.addr)
    stack_bytes = _validate_trap_stack(funcs, addrs, syms, label)
    return {
        "word_accesses": len(accesses),
        "fences": len(fences),
        "trap_entry": addrs["trap_entry"],
        "frame_bytes": TRAP_FRAME_BYTES,
        "trap_stack_bytes": stack_bytes,
    }


def _read_firmware_disassembly(
    state: check_ibex.DependencyState, elf: Path, build_dir: Path, label: str
) -> tuple[str, str]:
    objdump = check_ibex._tool_path(
        state.gcc.parent, "riscv64-unknown-elf-objdump"
    )
    nm = check_ibex._tool_path(state.gcc.parent, "riscv64-unknown-elf-nm")
    outputs: dict[str, str] = {}
    for name, tool, args in (
        ("objdump", objdump, ["-d", str(elf)]),
        ("nm", nm, [str(elf)]),
    ):
        log_path = build_dir / f"{name}_{label}.log"
        try:
            cp = run_and_log(
                [str(tool), *args], ROOT, FIRMWARE_TIMEOUT_S, log_path
            )
        except subprocess.TimeoutExpired as exc:
            raise MmioTimeout(f"{name} timed out; see {log_path}") from exc
        except FileNotFoundError as exc:
            raise ToolMissing(f"{name} missing: {tool}") from exc
        if cp.returncode != 0:
            raise MmioFailure(
                f"{name} failed with exit {cp.returncode}; see {log_path}"
            )
        outputs[name] = _combined(cp)
    return outputs["objdump"], outputs["nm"]


def check_firmware_disasm(
    state: check_ibex.DependencyState, elf: Path, build_dir: Path, label: str
) -> None:
    disasm, nm_text = _read_firmware_disassembly(state, elf, build_dir, label)
    stats = validate_firmware_disasm(disasm, nm_text, label)
    print(
        f"MMIO_DISASM_PASS variant={label} drivers=3 "
        f"fences={stats['fences']} word_mmio={stats['word_accesses']} "
        f"fence_encoding=iorw_iorw "
        f"trap_entry=0x{stats['trap_entry']:x} "
        f"frame={stats['frame_bytes']} "
        f"trap_stack={stats['trap_stack_bytes']}"
    )


_NEGATIVE_REASONS = {
    "disasm_jump": "two fence",
    "disasm_signed_branch": "two fence",
    "disasm_add_wrap": "two fence",
    "disasm_taint": "32-bit lw/sw only",
    "disasm_store_ptr": "ordinary memory",
    "disasm_const_window": "32-bit lw/sw only",
}


def check_firmware_disasm_negative(
    state: check_ibex.DependencyState, elf: Path, build_dir: Path, label: str
) -> None:
    """Negative control on a real final ELF: the mutated driver must be
    rejected by ``validate_firmware_disasm`` for the expected reason."""
    disasm, nm_text = _read_firmware_disassembly(state, elf, build_dir, label)
    try:
        stats = validate_firmware_disasm(disasm, nm_text, label)
    except MmioFailure as exc:
        expected = _NEGATIVE_REASONS.get(label)
        if expected is None:
            raise AssertionError(f"no expected reason for {label}") from exc
        if expected not in str(exc):
            raise MmioFailure(
                f"{label}: the negative control was rejected for an "
                f"unexpected reason ({exc}); expected '{expected}'"
            ) from exc
        print(f"MMIO_DISASM_NEGATIVE_PASS variant={label} reason={exc}")
        return
    raise MmioFailure(
        f"{label}: the disassembly gate accepted a mutated final ELF "
        f"(fences={stats['fences']} word_mmio={stats['word_accesses']}); "
        "the negative control must be rejected"
    )


def _build_firmware_variants(build_dir: Path) -> dict[str, Path]:
    state = _require_state()
    lock = state.lock
    specs = {
        "normal": (),
        "timeout": ("-DMMIO_TIMEOUT_VARIANT",),
        "unexpected_trap": ("-DMMIO_UNEXPECTED_TRAP_VARIANT",),
        "disasm_jump": ("-DMMIO_DISASM_JUMP_VARIANT",),
        "disasm_signed_branch": (
            "-DMMIO_DISASM_SIGNED_BRANCH_VARIANT",
        ),
        "disasm_add_wrap": ("-DMMIO_DISASM_ADD_WRAP_VARIANT",),
        "disasm_taint": ("-DMMIO_DISASM_TAINT_VARIANT",),
        "disasm_store_ptr": ("-DMMIO_DISASM_STORE_PTR_VARIANT",),
        "disasm_const_window": ("-DMMIO_DISASM_CONST_WINDOW_VARIANT",),
    }
    elfs: dict[str, Path] = {}
    for label, defines in specs.items():
        elf, _ = _build_firmware(
            state, build_dir, lock, label=label, defines=defines
        )
        elfs[label] = elf
    for label, elf in elfs.items():
        if label.startswith("disasm_"):
            check_firmware_disasm_negative(state, elf, build_dir, label)
        else:
            check_firmware_disasm(state, elf, build_dir, label)
    return elfs


# ---------------------------------------------------------------------------
# check_system: Verilator system build + three real-Ibex runs
# ---------------------------------------------------------------------------


def _system_source_entries(lock: dict) -> tuple[list[str], list[str]]:
    build = lock["build"]
    excluded_rtl = "@IBEX@/examples/simple_system/rtl/ibex_simple_system.sv"
    excluded_cpp = {
        "@IBEX@/examples/simple_system/ibex_simple_system.cc",
        "@IBEX@/examples/simple_system/ibex_simple_system_main.cc",
    }
    extra_rtl = [
        str(RTL_SOC / "ibex_npu_system.sv"),
        str(RTL_SOC / "npu_mmio.sv"),
        str(RTL_CORE / "pe_ws.sv"),
        str(RTL_CORE / "systolic_array_4x4.sv"),
        str(TB_SOC / "tb_ibex_npu_system.sv"),
    ]
    extra_cpp = [
        str(TB_SOC / "ibex_npu_system.cc"),
        str(TB_SOC / "ibex_npu_system_main.cc"),
    ]
    rtl = [
        str(entry["fs_path"])
        for entry in build["sources"]
        if entry["fs_path"] != excluded_rtl
    ]
    cpp = [
        str(entry["fs_path"])
        for entry in build["cpp_sources"]
        if entry["fs_path"] not in excluded_cpp
    ]
    return rtl + extra_rtl, cpp + extra_cpp


def _write_system_filelist(
    state: check_ibex.DependencyState, build_dir: Path
) -> Path:
    ibex_root = state.ibex_root
    lines: list[str] = []
    for incdir in state.lock["build"]["incdirs"]:
        lines.append("+incdir+" + str(ibex_root / str(incdir)))
    lines.append(f"+incdir+{RTL_CORE}")
    rtl, cpp = _system_source_entries(state.lock)
    for entry in rtl:
        if entry.startswith("@IBEX@/"):
            lines.append(str(ibex_root / entry[len("@IBEX@/"):]))
        elif entry.startswith("@REPO@/"):
            lines.append(str(ROOT / entry[len("@REPO@/"):]))
        else:
            lines.append(entry)
    lines += ["--top-module", SYS_TOP, "--exe"]
    for entry in cpp:
        if entry.startswith("@IBEX@/"):
            lines.append(str(ibex_root / entry[len("@IBEX@/"):]))
        elif entry.startswith("@REPO@/"):
            lines.append(str(ROOT / entry[len("@REPO@/"):]))
        else:
            lines.append(entry)
    lines += [str(define) for define in state.lock["build"]["defines"]]
    path = build_dir / "verilator.f"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _build_system(build_dir: Path) -> Path:
    state = _require_state()
    lock = state.lock
    filelist = _write_system_filelist(state, build_dir)
    obj_dir = build_dir / "obj_dir"
    obj_dir.mkdir(parents=True, exist_ok=True)
    libelf_include = BUILD_ROOT / "ibex_deps/libelf" / str(
        lock["libelf"]["include_subdir"]
    )
    libelf_lib = BUILD_ROOT / "ibex_deps/libelf" / str(
        lock["libelf"]["lib_subdir"]
    )
    cflags_parts = [
        "-std=c++14 -Wall -DTOPLEVEL_NAME=tb_ibex_npu_system -g",
        f"-I{libelf_include}",
    ]
    for incdir in lock["build"]["incdirs"]:
        cflags_parts.append("-I" + str(state.ibex_root / str(incdir)))
    cflags = " ".join(cflags_parts)
    ldflags = (
        f"-pthread -lutil -lelf -L{libelf_lib} -Wl,-rpath,{libelf_lib}"
    )
    argv = [
        str(state.verilator),
        "--cc",
        "--assert",
        "-f",
        str(filelist),
        "--unroll-count",
        "72",
        "-Wall",
        "-Wwarn-IMPERFECTSCH",
        # Enabling upstream assertions exposes three Ibex combinational
        # scheduling cycles. Keep diagnostics visible; Verilator settles them.
        "-Wno-fatal",
        # npu RTL/TB carry `timescale 1ns/1ps (inert here: no delays in the
        # system build); upstream Ibex modules have none.
        "-Wno-TIMESCALEMOD",
        # npu_types.sv's V1 array enum value IDLE hides the internal IDLE
        # enums of two upstream Ibex modules (name-only, no functional link).
        "-Wno-VARHIDDEN",
        # the injected reset is a synchronous pulse (sim-only, by design);
        # downstream upstream modules use it as an async reset input.
        "-Wno-SYNCASYNCNET",
        "--Mdir",
        str(obj_dir),
        "-CFLAGS",
        cflags,
        "-LDFLAGS",
        ldflags,
    ]
    log_path = build_dir / "verilator_build.log"
    try:
        cp = run_and_log(argv, build_dir, SYS_VERILATOR_TIMEOUT_S, log_path)
    except subprocess.TimeoutExpired as exc:
        raise MmioTimeout(f"system Verilator build timed out; see {log_path}") from exc
    except FileNotFoundError as exc:
        raise ToolMissing(f"verilator missing: {state.verilator}") from exc
    if cp.returncode != 0:
        raise MmioFailure(
            f"system Verilator build failed with exit {cp.returncode}; "
            f"see {log_path}"
        )
    for line in _combined(cp).splitlines():
        if line.startswith("%Warning-"):
            allowed = (line.startswith("%Warning-UNOPTFLAT:") and
                       str(state.ibex_root / "rtl") + "/" in line and
                       any(line.endswith("." + name + "'") for name in
                           ("en_wb", "instr_executing_spec", "id_in_ready")))
            if not allowed:
                raise MmioFailure(f"unreviewed system Verilator warning: {line}")
    make_log = build_dir / "make_build.log"
    make_argv = [
        "make",
        "-C",
        str(obj_dir),
        f"-f{SYS_SIMULATOR}.mk",
        f"-j{os.cpu_count() or 2}",
    ]
    try:
        make_cp = run_and_log(make_argv, build_dir, SYS_VERILATOR_TIMEOUT_S, make_log)
    except subprocess.TimeoutExpired as exc:
        raise MmioTimeout(f"system make timed out; see {make_log}") from exc
    except FileNotFoundError as exc:
        raise ToolMissing("make not found") from exc
    if make_cp.returncode != 0:
        raise MmioFailure(
            f"system make failed with exit {make_cp.returncode}; "
            f"see {make_log}"
        )
    simulator = obj_dir / SYS_SIMULATOR
    if not simulator.is_file():
        raise MmioFailure(f"system simulator missing: {simulator}")
    return simulator


def _run_system(
    simulator: Path,
    build_dir: Path,
    elf: Path,
    *,
    run_name: str,
    extra_args: tuple[str, ...] = (),
    allow_fail: bool = False,
) -> tuple[str, str]:
    run_dir = build_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in (SIM_LOG, "ibex_npu_system_pcount.csv", "trace_core_0.log"):
        candidate = run_dir / name
        if candidate.is_file():
            candidate.unlink()
    argv = [
        str(simulator),
        f"--meminit=ram,{elf}",
        # per-instruction traces are not part of the acceptance criteria and
        # would grow to multi-GB artifacts on these longer runs
        "+ibex_tracer_enable=0",
        *extra_args,
    ]
    log_path = run_dir / "console.log"
    try:
        cp = run_and_log(argv, run_dir, SYS_RUN_TIMEOUT_S, log_path)
    except subprocess.TimeoutExpired as exc:
        raise MmioTimeout(f"system run {run_name} timed out; see {log_path}") from exc
    except FileNotFoundError as exc:
        raise ToolMissing(f"system simulator missing: {simulator}") from exc
    console = _combined(cp)
    if cp.returncode != 0:
        raise MmioFailure(
            f"system run {run_name} failed with exit {cp.returncode}; "
            f"see {log_path}"
        )
    for pattern in FORBIDDEN_SYSTEM:
        if pattern in console:
            raise MmioFailure(
                f"system run {run_name} emitted forbidden {pattern!r}"
            )
    if not allow_fail and FAIL_PREFIX in console:
        raise MmioFailure(
            f"system run {run_name} emitted forbidden {FAIL_PREFIX!r}"
        )
    return console, str(run_dir)


def _validate_system_console(
    console: str,
    *,
    run_name: str,
    injected_resets: int,
    armed: bool,
) -> dict[str, int]:
    console = _normalize(console)
    if SIM_BANNER not in console:
        raise MmioFailure(f"run {run_name}: simulator banner missing")
    if console.count(TERMINATION_MARKER) != 1:
        raise MmioFailure(
            f"run {run_name}: expected exactly one termination marker"
        )
    cycles = CYCLES_RE.findall(console)
    instret = INSTRET_RE.findall(console)
    if len(cycles) != 1 or len(instret) != 1:
        raise MmioFailure(
            f"run {run_name}: performance counters missing from execution"
        )
    if int(cycles[0]) < 100 or int(instret[0]) < 100:
        raise MmioFailure(f"run {run_name}: implausibly low counters")
    markers = SYS_INJECT_RE.findall(console)
    expected = {
        "reset_triggered": injected_resets,
        "reset_pulse": injected_resets,
    }
    if armed:
        expected["issue_block armed"] = 1
        expected["issue_block disarmed"] = 1
    seen: dict[str, int] = {}
    for marker in markers:
        seen[marker] = seen.get(marker, 0) + 1
    for marker, want in expected.items():
        if seen.get(marker, 0) != want:
            raise MmioFailure(
                f"run {run_name}: expected {marker} x{want}, "
                f"got {seen.get(marker, 0)} (all: {seen})"
            )
    stray = set(seen) - set(expected)
    if stray:
        raise MmioFailure(
            f"run {run_name}: unexpected NPU_SYS_INJECT markers {sorted(stray)}"
        )
    return {"cycles": int(cycles[0]), "instructions": int(instret[0])}


def _validate_sim_log(
    run_dir: Path,
    run_name: str,
    expected_lines: list[str],
    *,
    allow_fail: bool = False,
) -> None:
    log_path = Path(run_dir) / SIM_LOG
    if not log_path.is_file():
        raise MmioFailure(f"run {run_name}: no {SIM_LOG} device log")
    text = _normalize(
        log_path.read_text(encoding="utf-8", errors="replace")
    )
    lines = [line for line in text.splitlines() if line.strip()]
    if lines != expected_lines:
        raise MmioFailure(
            f"run {run_name}: device log must be exactly {expected_lines!r}, "
            f"got {lines!r}"
        )
    if not allow_fail and FAIL_PREFIX in text:
        raise MmioFailure(f"run {run_name}: device log contains a fail marker")


def _system_positive(
    simulator: Path, build_dir: Path, normal_elf: Path
) -> None:
    console, run_dir = _run_system(
        simulator, build_dir, normal_elf, run_name="runA"
    )
    metrics = _validate_system_console(
        console, run_name="runA", injected_resets=2, armed=False
    )
    _validate_sim_log(run_dir, "runA", [NORMAL_PASS_LINE])
    if not (Path(run_dir) / "ibex_npu_system_pcount.csv").is_file():
        raise MmioFailure("runA: performance counter CSV missing")
    print(
        f"MMIO_SYSTEM_PASS run=normal checks=986 "
        f"resets=2 cycles={metrics['cycles']} "
        f"instructions={metrics['instructions']} "
        f"elf_sha256={_sha256(normal_elf)}"
    )


def _system_negative(
    simulator: Path, build_dir: Path, variant_elf: Path
) -> None:
    console, run_dir = _run_system(
        simulator,
        build_dir,
        variant_elf,
        run_name="runB",
        extra_args=("+npu_block_issue",),
    )
    metrics = _validate_system_console(
        console, run_name="runB", injected_resets=1, armed=True
    )
    _validate_sim_log(
        run_dir, "runB", [TIMEOUT_DETECTED_LINE, VARIANT_PASS_LINE]
    )
    print(
        f"MMIO_SYSTEM_PASS run=timeout_variant checks=150 "
        f"block=held resets=1 cycles={metrics['cycles']} "
        f"instructions={metrics['instructions']} "
        f"elf_sha256={_sha256(variant_elf)}"
    )


def _system_unexpected_trap(
    simulator: Path, build_dir: Path, variant_elf: Path
) -> None:
    console, run_dir = _run_system(
        simulator,
        build_dir,
        variant_elf,
        run_name="runC",
        allow_fail=True,
    )
    metrics = _validate_system_console(
        console, run_name="runC", injected_resets=0, armed=False
    )
    _validate_sim_log(
        run_dir,
        "runC",
        [UNEXPECTED_TRAP_FAIL_LINE],
        allow_fail=True,
    )
    print(
        f"MMIO_SYSTEM_PASS run=unexpected_trap fail=200 "
        f"resets=0 cycles={metrics['cycles']} "
        f"instructions={metrics['instructions']} "
        f"elf_sha256={_sha256(variant_elf)}"
    )


def _system_assertion_negative(simulator: Path, build_dir: Path, elf: Path) -> None:
    run_dir = build_dir / "run_assert_negative"
    run_dir.mkdir(parents=True, exist_ok=True)
    cp = run_and_log([str(simulator), f"--meminit=ram,{elf}",
                      "+ibex_tracer_enable=0", "+npu_assert_negative"],
                     run_dir, SYS_RUN_TIMEOUT_S, run_dir / "console.log")
    console = _combined(cp)
    if cp.returncode == 0 or console.count(
            "PE_RTL_ASSERT_FAIL reason=weight_we_and_pipe_en") != 1:
        raise MmioFailure("system RTL assertion negative did not fail as expected")
    if "MMIO_TEST_PASS" in console:
        raise MmioFailure("system assertion negative emitted success")
    print("MMIO_SYSTEM_ASSERT_NEGATIVE_PASS")


def check_system(build_dir: Path) -> None:
    """System phase: firmware builds with structural/disassembly checks, the
    Verilator system build and the three real-Ibex runs (positive, timeout
    recovery and unexpected-trap negative)."""
    prepare_build_dir(build_dir, BUILD_ROOT, MmioFailure)
    elfs = _build_firmware_variants(build_dir)
    simulator = _build_system(build_dir)
    _system_assertion_negative(simulator, build_dir, elfs["normal"])
    _system_positive(simulator, build_dir, elfs["normal"])
    _system_negative(simulator, build_dir, elfs["timeout"])
    _system_unexpected_trap(simulator, build_dir, elfs["unexpected_trap"])


def check_negative(
    unit_build_dir: Path, sim4_build_dir: Path, sys_build_dir: Path
) -> None:
    """Negative phase: unit injection matrices (both tools) and the system
    timeout-recovery and unexpected-trap runs, each rebuilt from an empty
    build directory."""
    prepare_build_dir(unit_build_dir, BUILD_ROOT, MmioFailure)
    unit_binary = _verilator_compile_unit(unit_build_dir)
    _run_verilator_negatives(unit_binary, unit_build_dir)

    prepare_build_dir(sim4_build_dir, BUILD_ROOT, MmioFailure)
    sim4_binary, windows_tool = _icarus_compile(sim4_build_dir)
    _run_icarus_negatives(sim4_binary, windows_tool, sim4_build_dir)

    prepare_build_dir(sys_build_dir, BUILD_ROOT, MmioFailure)
    elfs = _build_firmware_variants(sys_build_dir)
    simulator = _build_system(sys_build_dir)
    _system_assertion_negative(simulator, sys_build_dir, elfs["normal"])
    _system_negative(simulator, sys_build_dir, elfs["timeout"])
    _system_unexpected_trap(simulator, sys_build_dir, elfs["unexpected_trap"])


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        nargs="?",
        choices=("unit", "system", "negative", "all"),
        default="all",
        help=(
            "unit: Verilator + Icarus unit runs with negatives and Yosys; "
            "system: firmware + system build + three real-Ibex runs; "
            "negative: negative matrices only (clean rebuild); "
            "all: everything from empty build directories"
        ),
    )
    args = parser.parse_args()
    try:
        verify_dependencies(check_ibex.LOCK_PATH)
        unit_counts: dict[str, int] | None = None
        if args.phase in ("unit", "all"):
            unit_counts = check_unit(UNIT_BUILD)
        if args.phase in ("system", "all"):
            check_system(SYS_BUILD)
        if args.phase == "negative":
            check_negative(UNIT_BUILD, SIM4_BUILD, SYS_BUILD)
        if args.phase == "all":
            assert unit_counts is not None
            print(
                f"MMIO_PASS unit_checks={unit_counts['checks']} "
                f"system_runs=3 phases=unit+system"
            )
    except (subprocess.TimeoutExpired, MmioTimeout) as exc:
        print(f"MMIO_TIMEOUT: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ToolMissing) as exc:
        print(f"MMIO_BLOCKED: {exc}", file=sys.stderr)
        return 3
    except MmioFailure as exc:
        print(f"MMIO_FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
