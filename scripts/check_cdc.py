#!/usr/bin/env python3
"""V3-T03 bridge gate: simulation, four-state, synthesis and mutation checks."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from subprocess import CompletedProcess

import check_ibex
import check_mmio
from check_fifo import _find_four_state_tool, _to_windows_path
from runner_common import prepare_build_dir, run_and_log

ROOT = Path(__file__).resolve().parents[1]
BUILD_ROOT = ROOT / "build"

SIM_TOP = "tb_npu_cdc_bridge"
SYS_TOP = "tb_ibex_npu_dualclock_system"
SYS_SIMULATOR = "Vtb_ibex_npu_dualclock_system"
FW_DIR = ROOT / "sw/npu_v3"
FW_ENTRY = 0x100080
FW_VECTORS_VMA = 0x100000
FW_STACK_SECTION = 0x130000
FW_STACK_START = 0x138000
FW_RAM_BASE = 0x100000
SIM_COMPILE_TIMEOUT_S = 600.0
SIM_RUN_TIMEOUT_S = 180.0
IVERILOG_COMPILE_TIMEOUT_S = 300.0
IVERILOG_RUN_TIMEOUT_S = 180.0
SYNTH_TIMEOUT_S = 300.0
FW_TIMEOUT_S = 180.0
SYS_BUILD_TIMEOUT_S = 3600.0
SYS_RUN_TIMEOUT_S = 1800.0

CASE_RE = re.compile(
    r"^CDC_CASE_PASS case=(\d+) mode=(\d+) checks=(\d+) "
    r"cmds=(\d+) beats=(\d+) bp=(\d+) cfull=(\d+)$"
)
DONE_RE = re.compile(r"^CDC_SIM_DONE checks=(\d+) cases=(\d+)$")

ERROR_MARKER = r"\bERROR\b"
SIM_FORBIDDEN = (
    ERROR_MARKER,
    r"CDC_CASE_FAIL",
    r"CDC_SIM_FAIL",
    r"CDC_TB_FAIL",
    r"\bFATAL\b",
    r"%Error",
)
SYNTH_ALLOWED_WARNING_RE = re.compile(
    r"^Warning: (?:"
    r"Replacing memory \\mem with list of registers\. See "
    r"(?:[^ ]*/)?rtl/cdc/async_fifo\.sv:77"
    r"|Complex async reset for dff `\\(?:single_cpu_q|cpu_single_fault_q|"
    r"single_npu_q|npu_single_fault_q)'\."
    r")$"
)

EXPECTED_CASES = {
    0: (0, 48, 1, 1),
    1: (1, 48, 1, 1),
    2: (2, 48, 1, 1),
    3: (3, 32, 1, 1),
    4: (4, 16, 1, 0),
    5: (5, 16, 1, 0),
    6: (6, 16, 1, 0),
    7: (7, 16, 1, 0),
    8: (8, 16, 1, 0),
    9: (9, 16, 1, 0),
    10: (10, 16, 1, 0),
    11: (5, 16, 0, 0),
    12: (9, 16, 1, 0),
}


class CdcFailure(RuntimeError):
    pass


def _combined(cp: CompletedProcess[str]) -> str:
    return cp.stdout + cp.stderr


def _fail_on_patterns(text: str, patterns: tuple[str, ...], label: str) -> None:
    for pattern in patterns:
        if re.search(pattern, text):
            raise CdcFailure(f"{label} emitted forbidden pattern {pattern!r}")


def _parse_bridge_log(text: str) -> int:
    done = []
    cases = {}
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("CDC_SIM_DONE"):
            done.append(line)
        elif line.startswith("CDC_CASE_PASS"):
            match = CASE_RE.fullmatch(line)
            if match is None:
                raise CdcFailure(f"malformed CDC_CASE_PASS: {line!r}")
            case = int(match.group(1))
            if case in cases:
                raise CdcFailure(f"duplicate CDC_CASE_PASS case={case}")
            cases[case] = tuple(int(x) for x in match.groups()[1:])
    if len(done) != 1:
        raise CdcFailure(f"expected one CDC_SIM_DONE, got {done!r}")
    match = DONE_RE.fullmatch(done[0])
    if match is None:
        raise CdcFailure(f"malformed CDC_SIM_DONE: {done[0]!r}")
    if sorted(cases) != sorted(EXPECTED_CASES):
        raise CdcFailure(f"expected cases {sorted(EXPECTED_CASES)}, got {sorted(cases)}")
    total = 0
    for case, (mode, beats, bp, cfull) in EXPECTED_CASES.items():
        got_mode, checks, cmds, got_beats, got_bp, got_cfull = cases[case]
        if got_mode != mode or checks <= 0 or cmds <= 0:
            raise CdcFailure(f"invalid case marker: {cases[case]!r}")
        if got_beats != beats or got_bp != bp or got_cfull != cfull:
            raise CdcFailure(
                f"case {case} coverage mismatch: {cases[case]!r}, "
                f"expected mode={mode} beats={beats} bp={bp} cfull={cfull}"
            )
        total += checks
    if int(match.group(1)) != total or int(match.group(2)) != len(EXPECTED_CASES):
        raise CdcFailure(f"CDC_SIM_DONE mismatch: {done[0]!r}, checks={total}")
    return total


def _require_vcd(path: Path, label: str) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise CdcFailure(f"{label} VCD missing or empty: {path}")


def _rtl_files() -> list[str]:
    return [
        str(ROOT / "rtl/cdc/async_fifo.sv"),
        str(ROOT / "rtl/cdc/npu_cdc_bridge.sv"),
    ]


def _verilator_common() -> list[str]:
    return [
        "--binary",
        "--assert",
        "--timing",
        "--trace",
        "-Wall",
        "-Wno-fatal",
        "-Wno-DECLFILENAME",
        "-Wno-PINCONNECTEMPTY",
        "-Wno-SYNCASYNCNET",
        "-Wno-UNUSEDSIGNAL",
        "-Wno-BLKSEQ",
    ]


def check_bridge(build_dir: Path) -> int:
    prepare_build_dir(build_dir, BUILD_ROOT, CdcFailure)
    obj_dir = build_dir / "obj"
    log = build_dir / "compile.log"
    sim_log = build_dir / "sim.log"
    binary = obj_dir / "sim_bridge"
    argv = (
        ["verilator"]
        + _verilator_common()
        + [
            f"-I{ROOT / 'rtl/cdc'}",
            "--top-module",
            SIM_TOP,
            "--Mdir",
            str(obj_dir),
            "-o",
            "sim_bridge",
            *_rtl_files(),
            str(ROOT / "tb/cdc/tb_npu_cdc_bridge.sv"),
        ]
    )
    cp = run_and_log(argv, ROOT, SIM_COMPILE_TIMEOUT_S, log)
    if cp.returncode != 0:
        raise CdcFailure(f"Verilator compile failed; see {log}")
    _fail_on_patterns(_combined(cp), SIM_FORBIDDEN, "Verilator compile")
    if not binary.is_file():
        raise CdcFailure(f"bridge simulator missing: {binary}")
    run = run_and_log([str(binary)], build_dir, SIM_RUN_TIMEOUT_S, sim_log)
    text = _combined(run)
    if run.returncode != 0:
        raise CdcFailure(f"bridge simulation failed; see {sim_log}")
    _fail_on_patterns(text, SIM_FORBIDDEN, "bridge simulation")
    total = _parse_bridge_log(text)
    _require_vcd(build_dir / "npu_cdc_bridge.vcd", "bridge")
    print(f"bridge PASS: checks={total} cases={len(EXPECTED_CASES)}")
    return total


def _icarus() -> tuple[Path, Path, bool]:
    return _find_four_state_tool()


def check_bridge4(build_dir: Path) -> int:
    compiler, vvp, windows_tool = _icarus()
    origin = "Windows Icarus via WSL interop" if windows_tool else "native Icarus"
    print(f"four-state tool: {compiler} ({origin})")
    prepare_build_dir(build_dir, BUILD_ROOT, CdcFailure)
    compile_log = build_dir / "compile.log"
    binary = build_dir / "sim_bridge4.vvp"

    def tool_path(path: Path) -> str:
        return _to_windows_path(path) if windows_tool else str(path)

    argv = [
        str(compiler),
        "-g2012",
        "-o",
        tool_path(binary),
        *[tool_path(Path(p)) for p in _rtl_files()],
        tool_path(ROOT / "tb/cdc/tb_npu_cdc_bridge.sv"),
    ]
    cp = run_and_log(argv, ROOT, IVERILOG_COMPILE_TIMEOUT_S, compile_log)
    if cp.returncode != 0:
        raise CdcFailure(f"Icarus compile failed; see {compile_log}")
    if not binary.is_file():
        raise CdcFailure(f"four-state binary missing: {binary}")
    run_log = build_dir / "run.log"
    run = run_and_log(
        [str(vvp), tool_path(binary)],
        build_dir,
        IVERILOG_RUN_TIMEOUT_S,
        run_log,
    )
    text = _combined(run)
    if run.returncode != 0:
        raise CdcFailure(f"four-state simulation failed; see {run_log}")
    _fail_on_patterns(text, SIM_FORBIDDEN, "four-state simulation")
    total = _parse_bridge_log(text)
    _require_vcd(build_dir / "npu_cdc_bridge.vcd", "four-state")
    print(f"four-state PASS: checks={total} cases={len(EXPECTED_CASES)}")
    return total


def check_synthesis(build_dir: Path) -> None:
    prepare_build_dir(build_dir, BUILD_ROOT, CdcFailure)
    log = build_dir / "yosys.log"
    source = ROOT / "rtl/cdc/npu_cdc_bridge.sv"
    fifo = ROOT / "rtl/cdc/async_fifo.sv"
    script = (
        f"read_verilog -sv -DSYNTHESIS -I{ROOT / 'rtl/cdc'} {fifo} {source}; "
        "hierarchy -check -top npu_cdc_bridge; "
        "proc; opt; check -assert; "
        "select -assert-none t:$dlatch t:$_DLATCH_*; "
        "synth -top npu_cdc_bridge; check -assert; "
        "select -assert-none t:$dlatch t:$_DLATCH_*; stat"
    )
    cp = run_and_log(["yosys", "-p", script], ROOT, SYNTH_TIMEOUT_S, log)
    text = log.read_text(encoding="utf-8", errors="replace")
    if cp.returncode != 0:
        raise CdcFailure(f"Yosys failed; see {log}")
    for pattern in (r"ERROR:", r"undriven", r"has no driver", r"conflicting driver"):
        if re.search(pattern, text):
            raise CdcFailure(f"Yosys emitted {pattern!r}; see {log}")
    warnings = re.findall(r"^Warning:.*$", text, flags=re.MULTILINE)
    unexpected = [
        line for line in warnings if not SYNTH_ALLOWED_WARNING_RE.fullmatch(line)
    ]
    if unexpected:
        raise CdcFailure("unexpected Yosys warnings: " + " | ".join(unexpected[:3]))
    if re.search(r"Top module:\s+\\?npu_cdc_bridge\b", text) is None:
        raise CdcFailure("synthesis report missing npu_cdc_bridge top")
    if re.search(r"Number of memories:\s+0", text) is None:
        raise CdcFailure("synthesis report missing zero-memory statistic")
    cells = re.findall(r"Number of cells:\s+(\d+)", text)
    if not cells or int(cells[-1]) <= 0:
        raise CdcFailure("synthesis report missing non-zero cells")
    if "$_SR_PP_" not in text:
        raise CdcFailure("expected intentional sticky-event SR cells missing")
    print(f"synthesis PASS: top=npu_cdc_bridge cells={cells[-1]}")


MUTATIONS = (
    (
        "disconnect_c12",
        "    assign fault_req      = inj_suppress_c12 ? 1'b0 : fault_req_q;\n"
        "    assign fault_code_npu = inj_suppress_c12 ? 4'd0 : fault_code_q;",
        "    assign fault_req      = 1'b0;\n"
        "    assign fault_code_npu = 4'd0;",
    ),
    (
        "disconnect_c14",
        "    assign single_npu_seen = single_npu_sync_q[1] && !inj_suppress_c14;",
        "    assign single_npu_seen = 1'b0;",
    ),
    (
        "disconnect_c18",
        "    assign cpu_halt_sync = cpu_halt_sync_q[1];",
        "    assign cpu_halt_sync = 1'b0;",
    ),
)


def check_mutations() -> None:
    source = (ROOT / "rtl/cdc/npu_cdc_bridge.sv").read_text(encoding="utf-8")
    compiler, vvp, windows_tool = _icarus()
    tb = ROOT / "tb/cdc/tb_npu_cdc_bridge.sv"

    def tool_path(path: Path) -> str:
        return _to_windows_path(path) if windows_tool else str(path)

    for name, old, new in MUTATIONS:
        mutated = source.replace(old, new, 1)
        if mutated == source:
            raise CdcFailure(f"mutation {name} pattern not found")
        build_dir = BUILD_ROOT / f"bridge_mut_{name}"
        prepare_build_dir(build_dir, BUILD_ROOT, CdcFailure)
        mutated_path = build_dir / "npu_cdc_bridge_mut.sv"
        mutated_path.write_text(mutated, encoding="utf-8")
        binary = build_dir / "sim_mut.vvp"
        compile_log = build_dir / "compile.log"
        run_log = build_dir / "run.log"
        argv = [
            str(compiler),
            "-g2012",
            "-o",
            tool_path(binary),
            tool_path(ROOT / "rtl/cdc/async_fifo.sv"),
            tool_path(mutated_path),
            tool_path(tb),
        ]
        cp = run_and_log(argv, ROOT, IVERILOG_COMPILE_TIMEOUT_S, compile_log)
        if cp.returncode != 0:
            raise CdcFailure(f"mutation {name} failed to compile; see {compile_log}")
        run = run_and_log(
            [str(vvp), tool_path(binary)],
            build_dir,
            IVERILOG_RUN_TIMEOUT_S,
            run_log,
        )
        text = _combined(run)
        if run.returncode == 0:
            raise CdcFailure(f"mutation {name} unexpectedly passed; see {run_log}")
        if "CDC_CASE_FAIL" not in text and "CDC_SIM_FAIL" not in text:
            raise CdcFailure(
                f"mutation {name} did not fail through scoreboard; see {run_log}"
            )
        if "CDC_SIM_DONE" in text:
            raise CdcFailure(f"mutation {name} emitted completion marker")
        print(f"mutation REJECT: {name}")


def _require_state() -> check_ibex.DependencyState:
    if check_ibex._RESOLVED is None:
        check_ibex.verify_dependencies(ROOT / "deps/ibex.lock.json")
    if check_ibex._RESOLVED is None:
        raise CdcFailure("Ibex dependency state unresolved")
    return check_ibex._RESOLVED


def _firmware_lock(lock: dict) -> dict:
    view = {key: value for key, value in lock.items()}
    view["firmware"] = {
        "sources": [
            "sw/npu_v3/start.S",
            "sw/npu_v3/npu_v3_test.c",
            "sw/npu_v3/link.ld",
        ],
        "isa": "rv32imc_zicsr",
        "abi": "ilp32",
        "expected_entry": hex(FW_ENTRY),
        "expected_vectors_vma": hex(FW_VECTORS_VMA),
        "expected_stack_section": hex(FW_STACK_SECTION),
        "expected_stack_start": hex(FW_STACK_START),
        "expected_ram_base": hex(FW_RAM_BASE),
        "expected_checks": 0,
    }
    return view


def _build_firmware(state: check_ibex.DependencyState, build_dir: Path) -> tuple[Path, str]:
    fw_dir = build_dir / "fw"
    fw_dir.mkdir(parents=True, exist_ok=True)
    elf = fw_dir / "npu_v3_test.elf"
    link_ld = FW_DIR / "link.ld"
    sources = [FW_DIR / "start.S", FW_DIR / "npu_v3_test.c"]
    for path in (link_ld, *sources):
        if not path.is_file():
            raise CdcFailure(f"firmware source missing: {path}")
    argv = [str(state.gcc)]
    for directory in state.b_dirs:
        argv += ["-B", str(directory)]
    argv += [str(flag) for flag in state.lock["firmware"]["gcc_flags"]]
    argv += [
        f"-I{FW_DIR}",
        "-T",
        str(link_ld),
        *(str(path) for path in sources),
        "-o",
        str(elf),
        f"-Wl,-Map,{fw_dir / 'npu_v3_test.map'}",
    ]
    log = build_dir / "firmware.log"
    try:
        cp = run_and_log(argv, ROOT, FW_TIMEOUT_S, log)
    except FileNotFoundError as exc:
        raise CdcFailure(f"firmware compiler missing: {state.gcc}") from exc
    if cp.returncode != 0:
        raise CdcFailure(f"firmware build failed; see {log}")
    meta = check_ibex._check_firmware_elf(
        state, elf, build_dir, _firmware_lock(state.lock)
    )
    print(
        f"firmware PASS entry={meta['entry']} arch={meta['arch']} "
        f"elf_sha256={meta['sha256']}"
    )
    return elf, str(meta["sha256"])


def _system_entries(lock: dict) -> tuple[list[str], list[str]]:
    build = lock["build"]
    excluded_rtl = "@IBEX@/examples/simple_system/rtl/ibex_simple_system.sv"
    excluded_cpp = {
        "@IBEX@/examples/simple_system/ibex_simple_system.cc",
        "@IBEX@/examples/simple_system/ibex_simple_system_main.cc",
    }
    extra_rtl = [
        str(ROOT / "rtl/soc/ibex_npu_dualclock_system.sv"),
        str(ROOT / "rtl/soc/npu_mmio_v3.sv"),
        str(ROOT / "rtl/soc/v3_array_adapter.sv"),
        str(ROOT / "rtl/cdc/npu_cdc_bridge.sv"),
        str(ROOT / "rtl/cdc/async_fifo.sv"),
        str(ROOT / "rtl/core/pe_ws.sv"),
        str(ROOT / "rtl/core/systolic_array_4x4.sv"),
        str(ROOT / "tb/soc/tb_ibex_npu_dualclock_system.sv"),
    ]
    extra_cpp = [
        str(ROOT / "tb/soc/ibex_npu_dualclock_system.cc"),
        str(ROOT / "tb/soc/ibex_npu_dualclock_system_main.cc"),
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


def _write_system_filelist(state: check_ibex.DependencyState, build_dir: Path) -> Path:
    lines: list[str] = []
    for incdir in state.lock["build"]["incdirs"]:
        lines.append("+incdir+" + str(state.ibex_root / str(incdir)))
    for incdir in ("rtl/core", "rtl/soc", "rtl/cdc", "tb/soc"):
        lines.append("+incdir+" + str(ROOT / incdir))
    rtl, cpp = _system_entries(state.lock)
    for entry in rtl:
        if entry.startswith("@IBEX@/"):
            lines.append(str(state.ibex_root / entry[len("@IBEX@/"):]))
        elif entry.startswith("@REPO@/"):
            lines.append(str(ROOT / entry[len("@REPO@/"):]))
        else:
            lines.append(entry)
    lines += ["--top-module", SYS_TOP, "--exe"]
    for entry in cpp:
        if entry.startswith("@IBEX@/"):
            lines.append(str(state.ibex_root / entry[len("@IBEX@/"):]))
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
    libelf_include = BUILD_ROOT / "ibex_deps/libelf" / str(lock["libelf"]["include_subdir"])
    libelf_lib = BUILD_ROOT / "ibex_deps/libelf" / str(lock["libelf"]["lib_subdir"])
    cflags_parts = [
        f"-std=c++14 -Wall -DTOPLEVEL_NAME={SYS_TOP} -g",
        f"-I{libelf_include}",
    ]
    for incdir in lock["build"]["incdirs"]:
        cflags_parts.append("-I" + str(state.ibex_root / str(incdir)))
    cflags = " ".join(cflags_parts)
    ldflags = f"-pthread -lutil -lelf -L{libelf_lib} -Wl,-rpath,{libelf_lib}"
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
        "-Wno-fatal",
        "-Wno-TIMESCALEMOD",
        "-Wno-VARHIDDEN",
        "-Wno-SYNCASYNCNET",
        "-Wno-DECLFILENAME",
        "--Mdir",
        str(obj_dir),
        "-CFLAGS",
        cflags,
        "-LDFLAGS",
        ldflags,
    ]
    build_log = build_dir / "verilator_build.log"
    try:
        cp = run_and_log(argv, build_dir, SYS_BUILD_TIMEOUT_S, build_log)
    except FileNotFoundError as exc:
        raise CdcFailure(f"verilator missing: {state.verilator}") from exc
    if cp.returncode != 0:
        raise CdcFailure(f"system Verilator generation failed; see {build_log}")
    make_log = build_dir / "make.log"
    make_argv = [
        "make",
        "-C",
        str(obj_dir),
        "-f",
        f"{SYS_SIMULATOR}.mk",
        "-j",
        str(min(4, os.cpu_count() or 1)),
    ]
    make_cp = run_and_log(make_argv, build_dir, SYS_BUILD_TIMEOUT_S, make_log)
    if make_cp.returncode != 0:
        raise CdcFailure(f"system make failed; see {make_log}")
    simulator = obj_dir / SYS_SIMULATOR
    if not simulator.is_file():
        raise CdcFailure(f"system simulator missing: {simulator}")
    return simulator


def _run_system(
    simulator: Path,
    build_dir: Path,
    elf: Path,
    *,
    variant: str,
    cpu_half: int,
    npu_half: int,
    phase: int,
) -> int:
    run_dir = build_dir / f"run_{variant}"
    run_dir.mkdir(parents=True, exist_ok=True)
    argv = [
        str(simulator),
        f"--elf={elf}",
        f"--cpu-half={cpu_half}",
        f"--npu-half={npu_half}",
        f"--npu-phase={phase}",
        "--max-ticks=20000000",
    ]
    log = run_dir / "console.log"
    cp = run_and_log(argv, run_dir, SYS_RUN_TIMEOUT_S, log)
    text = _combined(cp)
    if cp.returncode != 0:
        raise CdcFailure(f"system run {variant} failed; see {log}")
    for pattern in (r"V3_SYSTEM_FAIL", r"\bERROR\b", r"FATAL", r"%Error"):
        if re.search(pattern, text):
            raise CdcFailure(f"system run {variant} emitted {pattern!r}")
    uart = run_dir / "ibex_npu_dualclock_system.log"
    if not uart.is_file():
        raise CdcFailure(f"system run {variant} UART log missing")
    uart_text = uart.read_text(encoding="utf-8", errors="replace")
    for pattern in (r"V3_SYSTEM_FAIL", r"\bERROR\b", r"FATAL"):
        if re.search(pattern, uart_text):
            raise CdcFailure(f"system run {variant} UART emitted {pattern!r}")
    matches = re.findall(
        r"V3_SYSTEM_PASS tasks=(\d+) beats=(\d+) checks=(\d+) epoch=(\d+)",
        uart_text,
    )
    if len(matches) != 1:
        raise CdcFailure(f"system run {variant} PASS marker count {len(matches)}")
    tasks, beats, checks, epoch = (int(x) for x in matches[0])
    if (tasks, beats, epoch) != (6, 96, 1) or checks <= 0:
        raise CdcFailure(f"system run {variant} malformed PASS {matches[0]!r}")
    txn = run_dir / "v3_sys_txn.log"
    if not txn.is_file():
        raise CdcFailure(f"system run {variant} transaction log missing")
    txn_text = txn.read_text(encoding="utf-8", errors="replace")
    done = re.findall(
        r"^DONE commits=(\d+) array_accepts=(\d+) result_writes=(\d+) acks=(\d+)$",
        txn_text,
        re.MULTILINE,
    )
    if len(done) != 1:
        raise CdcFailure(f"system run {variant} DONE count {len(done)}")
    if tuple(int(x) for x in done[0]) != (6, 6, 96, 96):
        raise CdcFailure(f"system run {variant} transaction mismatch {done[0]}")
    if "V3_SYS_TB_DONE" not in text:
        raise CdcFailure(f"system run {variant} TB DONE marker missing")
    print(
        f"V3_SYSTEM_RUN_PASS variant={variant} cpu_half={cpu_half} "
        f"npu_half={npu_half} phase={phase} checks={checks}"
    )
    return checks


def check_mmio_v3_unit(build_dir: Path) -> int:
    prepare_build_dir(build_dir, BUILD_ROOT, CdcFailure)
    obj_dir = build_dir / "obj"
    compile_log = build_dir / "compile.log"
    run_log = build_dir / "run.log"
    binary = obj_dir / "sim_mmio_v3"
    argv = [
        "verilator",
        "--binary",
        "--assert",
        "-Wall",
        "-Wno-fatal",
        "-Wno-BLKSEQ",
        "--top-module",
        "tb_npu_mmio_v3",
        "--Mdir",
        str(obj_dir),
        "-o",
        "sim_mmio_v3",
        str(ROOT / "rtl/soc/npu_mmio_v3.sv"),
        str(ROOT / "tb/soc/tb_npu_mmio_v3.sv"),
    ]
    cp = run_and_log(argv, ROOT, SIM_COMPILE_TIMEOUT_S, compile_log)
    if cp.returncode != 0:
        raise CdcFailure(f"MMIO V3 unit compile failed; see {compile_log}")
    run = run_and_log([str(binary)], build_dir, SIM_RUN_TIMEOUT_S, run_log)
    text = _combined(run)
    if run.returncode != 0:
        raise CdcFailure(f"MMIO V3 unit run failed; see {run_log}")
    for pattern in (r"NPU_MMIO_V3_FAIL", r"\bERROR\b", r"%Error", r"FATAL"):
        if re.search(pattern, text):
            raise CdcFailure(f"MMIO V3 unit emitted {pattern!r}")
    match = re.findall(r"^NPU_MMIO_V3_PASS checks=(\d+)$", text, re.MULTILINE)
    if len(match) != 1 or int(match[0]) <= 0:
        raise CdcFailure(f"MMIO V3 unit marker malformed: {match!r}")
    checks = int(match[0])
    print(f"MMIO V3 unit PASS: checks={checks}")
    return checks


def check_system(build_dir: Path) -> int:
    prepare_build_dir(build_dir, BUILD_ROOT, CdcFailure)
    state = _require_state()
    elf, _ = _build_firmware(state, build_dir)
    simulator = _build_system(build_dir)
    variants = (
        ("normal", 5, 7, 1),
        ("ratio_3_5", 3, 5, 2),
        ("cpu_fast", 1, 9, 0),
        ("npu_fast", 9, 1, 1),
        ("cpu_100", 1, 100, 0),
        ("npu_100", 100, 1, 0),
    )
    checks = 0
    for variant, cpu_half, npu_half, phase in variants:
        checks = _run_system(
            simulator,
            build_dir,
            elf,
            variant=variant,
            cpu_half=cpu_half,
            npu_half=npu_half,
            phase=phase,
        )
    print(f"CDC_SYSTEM_PASS checks={checks} variants={len(variants)}")
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the V3-T03 bridge and dual-clock system verification gate."
    )
    parser.add_argument(
        "kind",
        choices=("bridge", "bridge4", "synth", "mutations", "unit", "system", "all"),
    )
    args = parser.parse_args()
    try:
        counts = None
        system_checks = None
        unit_checks = None
        if args.kind in ("bridge", "all"):
            counts = check_bridge(BUILD_ROOT / "bridge_sim")
        if args.kind in ("bridge4", "all"):
            counts4 = check_bridge4(BUILD_ROOT / "bridge_sim4")
            if counts is not None and counts4 != counts:
                raise CdcFailure(
                    f"two-state/four-state checks differ: {counts} vs {counts4}"
                )
            counts = counts4
        if args.kind in ("synth", "all"):
            check_synthesis(BUILD_ROOT / "bridge_synth")
        if args.kind in ("mutations", "all"):
            check_mutations()
        if args.kind in ("unit", "all"):
            unit_checks = check_mmio_v3_unit(BUILD_ROOT / "mmio_v3_unit")
        if args.kind in ("system", "all"):
            system_checks = check_system(BUILD_ROOT / "v3_system")
        if args.kind == "all":
            assert counts is not None
            assert system_checks is not None
            assert unit_checks is not None
            print(
                f"CDC_PASS bridge_checks={counts} system_checks={system_checks} "
                f"unit_checks={unit_checks} variants=6 cases={len(EXPECTED_CASES)}"
            )
        elif args.kind == "bridge":
            print(f"CDC_BRIDGE_SIM_PASS checks={counts}")
        elif args.kind == "bridge4":
            print(f"CDC_BRIDGE_SIM4_PASS checks={counts}")
        elif args.kind == "unit":
            print(f"CDC_MMIO_UNIT_PASS checks={unit_checks}")
    except CdcFailure as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"PASS: {args.kind}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
