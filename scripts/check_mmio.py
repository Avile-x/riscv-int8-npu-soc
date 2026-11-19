#!/usr/bin/env python3
"""V2-T02-B NPU MMIO gate: unit (Verilator 2-state + Icarus 4-state + Yosys),
firmware structural checks and real-Ibex system co-verification."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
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
FW_ISA = "rv32imc_zicsr"
FW_ABI = "ilp32"
FENCE_MIN = 3
LW_MIN = 30
SW_MIN = 30
SUBWORD_MAX = 40
NPU_BASE_LUI_MIN = 1

NORMAL_PASS_LINE = "MMIO_TEST_PASS checks=947"
TIMEOUT_DETECTED_LINE = "MMIO_TIMEOUT_DETECTED rc=-6"
VARIANT_PASS_LINE = "MMIO_TEST_PASS checks=150 variant=timeout_recovery"
FAIL_PREFIX = "MMIO_TEST_FAIL status="

PASS_RE = re.compile(r"^MMIO_UNIT_PASS checks=(\d+)$", re.MULTILINE)
SUMMARY_RE = re.compile(
    r"^MMIO_SUMMARY transactions=(\d+) checks=(\d+) illegal_cases=(\d+) "
    r"reset_cases=(\d+) random_cases=(\d+) backpressure_cases=(\d+) "
    r"staging_cases=(\d+) continuous_cases=(\d+)$",
    re.MULTILINE,
)
FENCE_RE = re.compile(r"\bfence\b")
LW_RE = re.compile(r"^\s*[0-9a-f]+:\s+[0-9a-f]+\s+lw\b", re.MULTILINE)
SW_RE = re.compile(r"^\s*[0-9a-f]+:\s+[0-9a-f]+\s+sw\b", re.MULTILINE)
SUBWORD_RE = re.compile(
    r"^\s*[0-9a-f]+:\s+[0-9a-f]+\s+(?:lb|lbu|lh|lhu|sb|sh)\b",
    re.MULTILINE,
)
NPU_LUI_RE = re.compile(r"lui\s+\S+,0x40\b")
SYS_INJECT_RE = re.compile(r"^NPU_SYS_INJECT (\S+(?: \S+)?)$", re.MULTILINE)
CYCLES_RE = re.compile(r"^Cycles:\s+(\d+)\s*$", re.MULTILINE)
INSTRET_RE = re.compile(r"^Instructions Retired:\s+(\d+)\s*$", re.MULTILINE)

FORBIDDEN_UNIT = ("MMIO_ASSERT_FAIL",)
FORBIDDEN_SYSTEM = ("SYS_ASSERT_FAIL", "MMIO_TEST_FAIL", "MMIO_ASSERT_FAIL")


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
        "expected_checks": 947,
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


def check_firmware_disasm(
    state: check_ibex.DependencyState, elf: Path, build_dir: Path, label: str
) -> None:
    objdump = check_ibex._tool_path(
        state.gcc.parent, "riscv64-unknown-elf-objdump"
    )
    log_path = build_dir / f"objdump_{label}.log"
    try:
        cp = run_and_log(
            [str(objdump), "-d", str(elf)], ROOT, FIRMWARE_TIMEOUT_S, log_path
        )
    except subprocess.TimeoutExpired as exc:
        raise MmioTimeout(f"objdump timed out; see {log_path}") from exc
    except FileNotFoundError as exc:
        raise ToolMissing(f"objdump missing: {objdump}") from exc
    text = _combined(cp)
    if cp.returncode != 0:
        raise MmioFailure(
            f"objdump failed with exit {cp.returncode}; see {log_path}"
        )
    fences = len(FENCE_RE.findall(text))
    loads = len(LW_RE.findall(text))
    stores = len(SW_RE.findall(text))
    subwords = len(SUBWORD_RE.findall(text))
    npu_bases = len(NPU_LUI_RE.findall(text))
    if fences < FENCE_MIN:
        raise MmioFailure(
            f"{label}: only {fences} fence instruction(s) in the final ELF, "
            f"expected >= {FENCE_MIN} (spec §10.6 sequences)"
        )
    if loads < LW_MIN or stores < SW_MIN:
        raise MmioFailure(
            f"{label}: lw={loads} sw={stores}; expected >= "
            f"{LW_MIN}/{SW_MIN} word accesses"
        )
    if subwords > SUBWORD_MAX:
        raise MmioFailure(
            f"{label}: {subwords} byte/halfword accesses; expected <= "
            f"{SUBWORD_MAX} (sanity bound; the trap-suite checks enforce "
            "the spec §13.2 no-split-access rule at runtime)"
        )
    if npu_bases < NPU_BASE_LUI_MIN:
        raise MmioFailure(
            f"{label}: no NPU-window base materialization found "
            "(lui 0x40...)"
        )
    print(
        f"MMIO_DISASM_PASS variant={label} fence={fences} lw={loads} "
        f"sw={stores} subword={subwords} npu_base_refs={npu_bases}"
    )


def _build_firmware_pair(
    build_dir: Path,
) -> tuple[Path, Path]:
    state = _require_state()
    lock = state.lock
    normal_elf, _ = _build_firmware(state, build_dir, lock, label="normal")
    variant_elf, _ = _build_firmware(
        state, build_dir, lock, label="timeout",
        defines=("-DMMIO_TIMEOUT_VARIANT",),
    )
    check_firmware_disasm(state, normal_elf, build_dir, "normal")
    check_firmware_disasm(state, variant_elf, build_dir, "timeout")
    return normal_elf, variant_elf


# ---------------------------------------------------------------------------
# check_system: Verilator system build + two real-Ibex runs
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
        "-f",
        str(filelist),
        "--unroll-count",
        "72",
        "-Wall",
        "-Wwarn-IMPERFECTSCH",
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
    run_dir: Path, run_name: str, expected_lines: list[str]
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
    if FAIL_PREFIX in text:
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
        f"MMIO_SYSTEM_PASS run=normal checks=947 "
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


def check_system(build_dir: Path) -> None:
    """System phase: firmware builds with structural/disassembly checks, the
    Verilator system build and both real-Ibex runs (positive + negative)."""
    prepare_build_dir(build_dir, BUILD_ROOT, MmioFailure)
    normal_elf, variant_elf = _build_firmware_pair(build_dir)
    simulator = _build_system(build_dir)
    _system_positive(simulator, build_dir, normal_elf)
    _system_negative(simulator, build_dir, variant_elf)


def check_negative(
    unit_build_dir: Path, sim4_build_dir: Path, sys_build_dir: Path
) -> None:
    """Negative phase: unit injection matrices (both tools) and the system
    timeout/recovery run, each rebuilt from an empty build directory."""
    prepare_build_dir(unit_build_dir, BUILD_ROOT, MmioFailure)
    unit_binary = _verilator_compile_unit(unit_build_dir)
    _run_verilator_negatives(unit_binary, unit_build_dir)

    prepare_build_dir(sim4_build_dir, BUILD_ROOT, MmioFailure)
    sim4_binary, windows_tool = _icarus_compile(sim4_build_dir)
    _run_icarus_negatives(sim4_binary, windows_tool, sim4_build_dir)

    prepare_build_dir(sys_build_dir, BUILD_ROOT, MmioFailure)
    _, variant_elf = _build_firmware_pair(sys_build_dir)
    simulator = _build_system(sys_build_dir)
    _system_negative(simulator, sys_build_dir, variant_elf)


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
            "system: firmware + system build + both real-Ibex runs; "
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
                f"system_runs=2 phases=unit+system"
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
