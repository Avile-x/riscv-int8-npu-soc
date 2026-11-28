#!/usr/bin/env python3
"""V2-T04-B real-layer integration gate.

Runs the native C contract test, generates firmware data from the accepted
V2-T03 package/baseline through the host WorkloadSpec validator, builds the
real Ibex system firmware, and executes normal, timeout-recovery and negative
variants. Only a complete pass prints LAYER_INTEGRATION_PASS.

SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

THIRD_PARTY_IMPORTS = frozenset(
    {"numpy", "tflite", "flatbuffers", "ai_edge_litert"})
DEPENDENCY_ERROR = None

try:
    import check_ibex
    import check_mmio
    import gen_layer_data
except ModuleNotFoundError as exc:
    top_level = (exc.name or "").split(".", 1)[0]
    if top_level not in THIRD_PARTY_IMPORTS:
        raise
    DEPENDENCY_ERROR = exc
    check_ibex = None
    check_mmio = None
    gen_layer_data = None
else:
    DEPENDENCY_ERROR = getattr(gen_layer_data, "DEPENDENCY_ERROR", None)

from runner_common import prepare_build_dir, run_and_log

BUILD_ROOT = ROOT / "build"
DEFAULT_BUILD = BUILD_ROOT / "layer_check"
DEFAULT_PACKAGE = BUILD_ROOT / "export"
FW_DIR = ROOT / "sw" / "layer_integration"
NPU_DIR = ROOT / "sw" / "npu_mmio"
FIXTURES_DIR = ROOT / "tests" / "fixtures"
LINKER = FW_DIR / "link.ld"
STACK_BOTTOM = 0x136000
STACK_START = 0x138000
FRAME_LIMIT = 1024
EXPECTED_JOBS = 96
EXPECTED_VALID = 336
TXN_LOG = "npu_txn.log"
PASS_RE = re.compile(
    r"^LAYER_TEST_PASS checks=(\d+) jobs=96 valid=336( recovery=1)?$")
TIMEOUT_LINE = "LAYER_TIMEOUT_DETECTED rc=-4 valid=0 completed=0"
SOFTWARE_ONLY_RE = re.compile(
    r"^LAYER_SOFTWARE_ONLY_PASS checks=(\d+) jobs=96 valid=336$")
BEAT_FAIL_RE = re.compile(
    r"^LAYER_TEST_FAIL status=(\d+) reason=([a-z_]+) "
    r"valid=0 completed=0 job=0 index=5 "
    r"seen_id=(\d+) seen_index=(\d+) seen_last=(\d+) "
    r"seen_value=(-?\d+)$")
FAIL_RE = re.compile(r"^LAYER_TEST_FAIL status=(\d+) reason=([a-z_]+)$")
UNIT_RE = re.compile(r"^LAYER_UNIT_PASS checks=(\d+)$")


class LayerFailure(RuntimeError):
    pass


class LayerTimeout(RuntimeError):
    pass


class LayerToolMissing(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LayerFailure(message)


def _deps() -> check_ibex.DependencyState:
    try:
        check_ibex.verify_dependencies(check_ibex.LOCK_PATH)
    except check_ibex.ToolMissing as exc:
        raise LayerToolMissing(str(exc)) from exc
    except check_ibex.IbexTimeout as exc:
        raise LayerTimeout(str(exc)) from exc
    except check_ibex.IbexGateFailure as exc:
        raise LayerFailure(str(exc)) from exc
    return check_ibex._RESOLVED


def _firmware_lock() -> dict:
    return {
        "firmware": {
            "sources": [],
            "isa": check_mmio.FW_ISA,
            "abi": check_mmio.FW_ABI,
            "expected_entry": hex(check_mmio.FW_ENTRY),
            "expected_vectors_vma": hex(check_mmio.FW_VECTORS_VMA),
            "expected_stack_section": hex(STACK_BOTTOM),
            "expected_stack_start": hex(STACK_START),
            "expected_ram_base": hex(check_mmio.FW_RAM_BASE),
            "expected_checks": 0,
        }
    }


def _build_unit(build_dir: Path) -> int:
    compiler = os.environ.get("CC", "gcc")
    binary = build_dir / "test_layer"
    argv = [
        compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
        "-DLAYER_HOST_TEST", "-I", str(FW_DIR),
        str(ROOT / "tests" / "test_layer.c"),
        str(FW_DIR / "layer.c"),
        "-o", str(binary),
    ]
    log_path = build_dir / "unit_build.log"
    try:
        cp = run_and_log(argv, ROOT, 120.0, log_path)
    except FileNotFoundError as exc:
        raise LayerToolMissing(f"host compiler missing: {compiler}") from exc
    except subprocess.TimeoutExpired as exc:
        raise LayerTimeout("native unit build timed out") from exc
    if cp.returncode != 0:
        raise LayerFailure(
            f"native unit build failed ({cp.returncode}); see {log_path}")
    run_log = build_dir / "unit_run.log"
    try:
        run = run_and_log([str(binary)], ROOT, 60.0, run_log)
    except subprocess.TimeoutExpired as exc:
        raise LayerTimeout("native unit run timed out") from exc
    if run.returncode != 0:
        raise LayerFailure(
            f"native unit failed ({run.returncode}); see {run_log}")
    lines = [line for line in run.stdout.splitlines() if line.strip()]
    matches = [UNIT_RE.fullmatch(line) for line in lines]
    matches = [m for m in matches if m is not None]
    _require(len(matches) == 1 and len(lines) == 1,
             f"native unit marker must appear exactly once: {lines!r}")
    checks = int(matches[0].group(1))
    print(f"LAYER_UNIT_PASS checks={checks}")
    return checks


def _build_firmware(state: check_ibex.DependencyState, build_dir: Path,
                    data_dir: Path, label: str,
                    defines: tuple[str, ...] = (),
                    include_dirs: tuple[Path, ...] = ()) -> Path:
    fw_dir = build_dir / "fw"
    fw_dir.mkdir(parents=True, exist_ok=True)
    elf = fw_dir / f"layer_{label}.elf"
    argv = [str(state.gcc)]
    for directory in state.b_dirs:
        argv += ["-B", str(directory)]
    argv += [str(flag) for flag in state.lock["firmware"]["gcc_flags"]]
    argv += ["-fstack-usage", "-Wstack-usage=1024"]
    argv += list(defines)
    argv += ["-I", str(FW_DIR), "-I", str(NPU_DIR), "-I", str(data_dir)]
    for directory in include_dirs:
        argv += ["-I", str(directory)]
    argv += [
        "-T", str(LINKER),
        str(FW_DIR / "start.S"), str(FW_DIR / "layer.c"),
        str(FW_DIR / "main.c"),
        "-o", str(elf),
        f"-Wl,-Map,{fw_dir / f'layer_{label}.map'}",
    ]
    log_path = fw_dir / f"build_{label}.log"
    try:
        cp = run_and_log(argv, ROOT, 120.0, log_path)
    except FileNotFoundError as exc:
        raise LayerToolMissing(f"firmware compiler missing: {state.gcc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise LayerTimeout(f"firmware build {label} timed out") from exc
    if cp.returncode != 0:
        raise LayerFailure(
            f"firmware build {label} failed ({cp.returncode}); see {log_path}")
    try:
        meta = check_ibex._check_firmware_elf(
            state, elf, fw_dir, _firmware_lock())
    except check_ibex.ToolMissing as exc:
        raise LayerToolMissing(str(exc)) from exc
    except check_ibex.IbexTimeout as exc:
        raise LayerTimeout(str(exc)) from exc
    except check_ibex.IbexGateFailure as exc:
        raise LayerFailure(str(exc)) from exc
    print(
        f"LAYER_FIRMWARE_PASS variant={label} entry={meta['entry']} "
        f"elf_sha256={meta['sha256']}")
    return elf


def _check_budget(state: check_ibex.DependencyState, elf: Path,
                  fw_dir: Path) -> int:
    try:
        nm = check_ibex._run_tool(
            state, state.nm, [str(elf)], 30.0, fw_dir / "nm.log",
            "layer nm")
    except check_ibex.ToolMissing as exc:
        raise LayerToolMissing(str(exc)) from exc
    except check_ibex.IbexTimeout as exc:
        raise LayerTimeout(str(exc)) from exc
    except check_ibex.IbexGateFailure as exc:
        raise LayerFailure(str(exc)) from exc

    def symbol(name: str) -> int:
        match = re.search(rf"^([0-9A-Fa-f]+)\s+\S\s+{re.escape(name)}$",
                          nm, re.MULTILINE)
        _require(match is not None, f"missing symbol {name}")
        return int(match.group(1), 16)

    bss_end = symbol("_bss_end")
    stack_bottom = symbol("_stack_bottom")
    stack_start = symbol("_stack_start")
    _require(stack_bottom == STACK_BOTTOM,
             f"_stack_bottom {stack_bottom:#x} != {STACK_BOTTOM:#x}")
    _require(stack_start == STACK_START,
             f"_stack_start {stack_start:#x} != {STACK_START:#x}")
    _require(stack_start % 16 == 0, "_stack_start is not 16-byte aligned")
    _require(bss_end <= STACK_BOTTOM,
             f"_bss_end {bss_end:#x} overlaps stack at {STACK_BOTTOM:#x}")
    _require(bss_end - check_mmio.FW_RAM_BASE <= 0x36000,
             f"static data ends beyond RAM budget: {bss_end:#x}")

    frames = []
    for su in sorted(fw_dir.glob("*.su")):
        for line in su.read_text(encoding="utf-8").splitlines():
            match = re.search(r"\t(\d+)\t", line)
            if match:
                frames.append((int(match.group(1)), line.split("\t")[0]))
    _require(bool(frames), "no stack-usage records produced")
    max_frame, where = max(frames)
    _require(max_frame <= FRAME_LIMIT,
             f"stack frame {max_frame} at {where} exceeds {FRAME_LIMIT}")
    _require("sw/layer_integration/" in where,
             f"stack-usage record from unexpected source: {where}")
    print(f"LAYER_STACK_OK bss_end=0x{bss_end:x} stack_bottom=0x{stack_bottom:x} "
          f"stack_start=0x{stack_start:x} max_frame={max_frame}")
    return max_frame


def _check_software_isolation() -> None:
    text = (FW_DIR / "layer.c").read_text(encoding="utf-8")
    start = text.index("int layer_run_software")
    end = text.index("int layer_run_npu")
    software = text[start:end]
    for token in ("npu_submit", "npu_wait_result", "npu_read_result",
                  "npu_ack_result"):
        _require(token not in software,
                 f"software path references {token}")
    npu = text[end:]
    for token in ("npu_submit", "npu_wait_result", "npu_read_result",
                  "npu_ack_result"):
        _require(token in npu, f"NPU path missing {token}")
    print("LAYER_SOFTWARE_ISOLATION_OK")


def _dev_lines(run_dir: str) -> list[str]:
    log = Path(run_dir) / check_mmio.SIM_LOG
    text = log.read_text(encoding="utf-8", errors="replace").replace(
        "\r\n", "\n").replace("\r", "\n")
    return [line for line in text.splitlines() if line.strip()]


def _run_variant(simulator: Path, sys_dir: Path, elf: Path, name: str,
                 *, extra_args: tuple[str, ...] = (),
                 injected_resets: int = 0, armed: bool = False,
                 allow_fail: bool = False,
                 trace: bool = False) -> tuple[list[str], dict, list[str]]:
    run_dir = sys_dir / name
    args = list(extra_args)
    txn_path = run_dir / TXN_LOG
    if trace:
        run_dir.mkdir(parents=True, exist_ok=True)
        if txn_path.is_file():
            txn_path.unlink()
        args.append("+npu_txn_trace")
    try:
        console, run_dir_text = check_mmio._run_system(
            simulator, sys_dir, elf, run_name=name,
            extra_args=tuple(args), allow_fail=allow_fail)
    except check_mmio.MmioTimeout as exc:
        raise LayerTimeout(str(exc)) from exc
    except check_mmio.ToolMissing as exc:
        raise LayerToolMissing(str(exc)) from exc
    except check_mmio.MmioFailure as exc:
        raise LayerFailure(str(exc)) from exc
    try:
        metrics = check_mmio._validate_system_console(
            console, run_name=name, injected_resets=injected_resets,
            armed=armed)
    except check_mmio.MmioFailure as exc:
        raise LayerFailure(str(exc)) from exc
    txn_lines: list[str] = []
    if trace:
        path = Path(run_dir_text) / TXN_LOG
        _require(path.is_file(), f"transaction log missing: {path}")
        txn_lines = [line for line in path.read_text(
            encoding="utf-8", errors="replace").splitlines() if line.strip()]
        _require(bool(txn_lines), f"transaction log empty: {path}")
    return _dev_lines(run_dir_text), metrics, txn_lines


def _expect_pass(lines: list[str], recovery: bool) -> int:
    _require(len(lines) == 1, f"expected one pass line, got {lines!r}")
    match = PASS_RE.fullmatch(lines[0])
    _require(match is not None, f"bad pass marker: {lines[0]!r}")
    got_recovery = match.group(2) is not None
    _require(got_recovery == recovery,
             f"recovery marker mismatch: {lines[0]!r}")
    return int(match.group(1))


def _expect_fail(lines: list[str], status: int, reason: str) -> None:
    _require(len(lines) == 1, f"expected one fail line, got {lines!r}")
    match = FAIL_RE.fullmatch(lines[0])
    _require(match is not None, f"bad fail marker: {lines[0]!r}")
    _require(int(match.group(1)) == status and match.group(2) == reason,
             f"unexpected fail reason: {lines[0]!r}")


def _s8(value: int) -> int:
    return value - 256 if value >= 128 else value


def _s32(value: int) -> int:
    return value - (1 << 32) if value >= (1 << 31) else value


def _pack_word(values: list[int]) -> int:
    word = 0
    for index, value in enumerate(values):
        word |= (value & 0xFF) << (8 * index)
    return word


def _expected_stream(package_dir: Path) -> tuple[list[tuple], list[tuple]]:
    input_raw = (package_dir / "dense_1_input_p16.bin").read_bytes()
    weight_raw = (package_dir / "dense_1_weight_transposed.bin").read_bytes()
    _require(len(input_raw) == 256 and len(weight_raw) == 256,
             "baseline activation/weight payload size mismatch")
    inputs = [[_s8(input_raw[p * 16 + k]) for k in range(16)]
              for p in range(16)]
    weights = [[_s8(weight_raw[k * 16 + n]) for n in range(16)]
               for k in range(16)]
    commands: list[tuple] = []
    beats: list[tuple] = []
    z_x = -128
    for batch in (16, 4, 1):
        m_tiles = (batch + 3) // 4
        for m in range(m_tiles):
            for n_tile in range(4):
                for k_tile in range(4):
                    a = [0] * 16
                    b = [0] * 16
                    for r in range(4):
                        for c in range(4):
                            row = m * 4 + r
                            if row < batch:
                                a[r * 4 + c] = inputs[row][k_tile * 4 + c]
                            else:
                                a[r * 4 + c] = z_x
                            b[r * 4 + c] = weights[k_tile * 4 + r][
                                n_tile * 4 + c]
                    job_id = (m * 4 + n_tile) * 4 + k_tile
                    a_words = tuple(
                        _pack_word(a[r * 4:r * 4 + 4]) for r in range(4))
                    b_words = tuple(
                        _pack_word(b[r * 4:r * 4 + 4]) for r in range(4))
                    commands.append((job_id, a_words, b_words))
                    for index in range(16):
                        r = index // 4
                        c = index % 4
                        value = sum(a[r * 4 + kk] * b[kk * 4 + c]
                                    for kk in range(4))
                        beats.append((job_id, index,
                                      1 if index == 15 else 0, value))
    return commands, beats


def _parse_txn(txn: list[str]) -> tuple[list, list, list, list]:
    commands: list[tuple] = []
    beats: list[tuple] = []
    acks: list[tuple] = []
    accesses: list[tuple] = []
    for line in txn:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "CMD":
            _require(len(parts) == 10, f"bad CMD line: {line!r}")
            commands.append((
                int(parts[1], 16),
                tuple(int(word, 16) for word in parts[2:6]),
                tuple(int(word, 16) for word in parts[6:10]),
            ))
        elif parts[0] == "RSP":
            _require(len(parts) == 5, f"bad RSP line: {line!r}")
            beats.append((int(parts[1], 16), int(parts[2]),
                          int(parts[3]), _s32(int(parts[4], 16))))
        elif parts[0] == "ACK":
            _require(len(parts) == 5, f"bad ACK line: {line!r}")
            acks.append((int(parts[1], 16), int(parts[2]),
                         int(parts[3]), _s32(int(parts[4], 16))))
        elif parts[0] == "ACCESS":
            _require(len(parts) == 4, f"bad ACCESS line: {line!r}")
            accesses.append((int(parts[1], 16), int(parts[2]),
                             int(parts[3], 16)))
    return commands, beats, acks, accesses


def _uart_text(txn: list[str]) -> tuple[str, list[int]]:
    chars: list[str] = []
    positions: list[int] = []
    for index, line in enumerate(txn):
        parts = line.split()
        if parts and parts[0] == "UART" and len(parts) == 2:
            chars.append(chr(int(parts[1], 16)))
            positions.append(index)
    return "".join(chars), positions


def _marker_end_line(txn: list[str], marker: str) -> int:
    text, positions = _uart_text(txn)
    offset = text.find(marker)
    _require(offset >= 0, f"missing UART marker: {marker!r}")
    end = offset + len(marker)
    _require(end <= len(positions), "UART marker offset out of range")
    return positions[end - 1]


def _require_no_npu_events(lines: list[str], where: str) -> None:
    for line in lines:
        if line.split()[0] in ("ACCESS", "CMD", "RSP", "ACK"):
            raise LayerFailure(f"{where} contains NPU event: {line!r}")


def _compare_stream(got: tuple[list, list, list], package_dir: Path) -> None:
    commands, beats = _expected_stream(package_dir)
    got_commands, got_beats, got_acks = got
    _require(len(got_commands) == len(commands),
             f"command count {len(got_commands)} != {len(commands)}")
    for index, (got_cmd, want_cmd) in enumerate(zip(got_commands, commands)):
        _require(got_cmd == want_cmd,
                 f"command {index} mismatch: {got_cmd!r} != {want_cmd!r}")
    _require(len(got_beats) == len(beats),
             f"result count {len(got_beats)} != {len(beats)}")
    for index, (got_beat, want_beat) in enumerate(zip(got_beats, beats)):
        _require(got_beat == want_beat,
                 f"result {index} mismatch: {got_beat!r} != {want_beat!r}")
    _require(len(got_acks) == len(beats),
             f"ACK count {len(got_acks)} != {len(beats)}")
    for index, (got_ack, want_beat) in enumerate(zip(got_acks, beats)):
        _require(got_ack == want_beat,
                 f"ACK {index} mismatch: {got_ack!r} != {want_beat!r}")


def _check_normal_txn(txn: list[str], package_dir: Path) -> None:
    commands, beats, acks, _ = _parse_txn(txn)
    _compare_stream((commands, beats, acks), package_dir)
    print(f"LAYER_TXN_OK commands={len(commands)} beats={len(beats)} "
          f"acks={len(acks)}")


def _check_timeout_txn(txn: list[str], package_dir: Path) -> None:
    marker_end = _marker_end_line(txn, TIMEOUT_LINE)
    reset_lines = [i for i, line in enumerate(txn) if line == "RESET"]
    _require(len(reset_lines) == 1,
             f"expected one RESET line, got {reset_lines!r}")
    reset_line = reset_lines[0]
    _require(marker_end < reset_line,
             "timeout marker must precede the injected reset")
    before = txn[:marker_end + 1]
    between = txn[marker_end + 1:reset_line]
    after = txn[reset_line + 1:]
    commits_before = sum(
        1 for line in before
        if line == "ACCESS 00040008 1 00000001")
    _require(commits_before == 1,
             f"first boot must issue exactly one COMMIT, got {commits_before}")
    _require(sum(1 for line in before if line.startswith("CMD ")) == 0,
             "blocked first boot must not complete a command handshake")
    _require(sum(1 for line in before if line.startswith("ACK ")) == 0,
             "first boot must not ACK a result")
    _require_no_npu_events(between, "post-timeout pre-reset interval")
    after_parsed = _parse_txn(after)
    _compare_stream(after_parsed[:3], package_dir)
    print("LAYER_TIMEOUT_TXN_OK commits_before=1 post_error_accesses=0")


def _check_beat_fault_txn(txn: list[str], package_dir: Path) -> None:
    marker_prefix = "LAYER_TEST_FAIL status="
    text, _ = _uart_text(txn)
    _require(marker_prefix in text, "beat fault marker missing from UART log")
    marker = text[text.index(marker_prefix):].split("\n", 1)[0]
    marker_end = _marker_end_line(txn, marker)
    before = txn[:marker_end + 1]
    after = txn[marker_end + 1:]
    _require_no_npu_events(after, "post-beat-error interval")
    commands, beats, acks, _ = _parse_txn(before)
    expected_commands, expected_beats = _expected_stream(package_dir)
    _require(len(commands) == 1, f"beat fault command count {len(commands)}")
    _require(commands[0] == expected_commands[0],
             "beat fault command payload mismatch")
    _require(len(beats) == 6, f"beat fault result count {len(beats)}")
    _require(len(acks) == 5, f"beat fault ACK count {len(acks)}")
    _require(beats == expected_beats[:6],
             "RTL result stream mismatch before beat fault")
    _require(acks == expected_beats[:5],
             "pre-fault ACK stream mismatch")
    print("LAYER_BEAT_TXN_OK results_before=6 acks_before=5 "
          "post_error_events=0")


def _check_software_only_txn(txn: list[str]) -> None:
    commands, beats, acks, accesses = _parse_txn(txn)
    _require(not commands and not beats and not acks and not accesses,
             "software-only run observed NPU MMIO activity")
    print("LAYER_SOFTWARE_MMIO_ZERO")


def _expect_software_only(lines: list[str]) -> int:
    _require(len(lines) == 1,
             f"expected one software-only line, got {lines!r}")
    match = SOFTWARE_ONLY_RE.fullmatch(lines[0])
    _require(match is not None, f"bad software-only marker: {lines[0]!r}")
    return int(match.group(1))


def _expect_beat_fail(lines: list[str], status: int, reason: str,
                      seen: tuple[int, int, int, int]) -> None:
    _require(len(lines) == 1, f"expected one beat fail line, got {lines!r}")
    match = BEAT_FAIL_RE.fullmatch(lines[0])
    _require(match is not None, f"bad beat fail marker: {lines[0]!r}")
    _require(int(match.group(1)) == status and match.group(2) == reason,
             f"unexpected beat fail reason: {lines[0]!r}")
    got = tuple(int(match.group(i)) for i in (3, 4, 5, 6))
    _require(got == seen,
             f"beat fault seen fields {got!r} != {seen!r}")


def _generate_data(package_dir: Path, data_dir: Path) -> None:
    rc = gen_layer_data.main([
        "--package-dir", str(package_dir),
        "--output-dir", str(data_dir),
    ])
    if rc == 0:
        return
    if rc == 2:
        raise LayerTimeout("data generation timed out")
    if rc == 3:
        raise LayerToolMissing("data generation environment failure")
    raise LayerFailure("data generation rejected the package or baseline")


def check_unit(build_dir: Path) -> int:
    build_dir.mkdir(parents=True, exist_ok=True)
    return _build_unit(build_dir)


def _check_paths(build_dir: Path, package_dir: Path) -> None:
    build_dir = build_dir.resolve()
    package_dir = package_dir.resolve()
    _require(
        build_dir != package_dir
        and package_dir not in build_dir.parents
        and build_dir not in package_dir.parents,
        "build root and input package must be disjoint",
    )


def check_all(build_dir: Path, package_dir: Path) -> None:
    _check_paths(build_dir, package_dir)
    prepare_build_dir(build_dir, BUILD_ROOT, LayerFailure)
    state = _deps()
    _check_software_isolation()
    data_dir = build_dir / "data"
    _generate_data(package_dir, data_dir)
    provenance = (data_dir / "layer_data.json").read_text(encoding="utf-8")
    _require(gen_layer_data.BASELINE_ID in provenance,
             "generated provenance lacks baseline_id")
    _require(provenance.count('"name"') == 8,
             "generated provenance lacks 8 payloads")
    print(f"LAYER_DATA_OK baseline_id={gen_layer_data.BASELINE_ID}")

    unit_checks = _build_unit(build_dir)

    normal = _build_firmware(state, build_dir, data_dir, "normal")
    timeout = _build_firmware(state, build_dir, data_dir, "timeout",
                              ("-DLAYER_TIMEOUT_VARIANT",))
    software_only = _build_firmware(
        state, build_dir, data_dir, "software_only",
        ("-DLAYER_SOFTWARE_ONLY_VARIANT",))
    transpose = _build_firmware(state, build_dir, data_dir, "transpose",
                                ("-DLAYER_TRANSPOSE_VARIANT",))
    transpose_undo = _build_firmware(
        state, build_dir, data_dir, "transpose_undo",
        ("-DLAYER_TRANSPOSE_VARIANT", "-DLAYER_NEGATIVE_UNDO"))
    duplicate = _build_firmware(state, build_dir, data_dir, "duplicate",
                                ("-DLAYER_DUPLICATE_BIAS_VARIANT",))
    duplicate_undo = _build_firmware(
        state, build_dir, data_dir, "duplicate_undo",
        ("-DLAYER_DUPLICATE_BIAS_VARIANT", "-DLAYER_NEGATIVE_UNDO"))
    multiplier = _build_firmware(state, build_dir, data_dir, "multiplier",
                                 ("-DLAYER_MULTIPLIER_VARIANT",))
    beat_variants = (
        (1, 120, "bad_id"),
        (2, 121, "bad_index"),
        (3, 122, "bad_last"),
    )
    beat_elves = {}
    for mode, _status, reason in beat_variants:
        beat_elves[mode] = _build_firmware(
            state, build_dir, data_dir, f"beat_{reason}",
            ("-DLAYER_BEAT_FAULT_VARIANT", "-DLAYER_FAULT_NPU_READ",
             f"-DLAYER_FAULT_MODE={mode}", "-DLAYER_FAULT_BEAT=5"),
            include_dirs=(FIXTURES_DIR,))
    max_frame = _check_budget(state, normal, normal.parent)

    try:
        check_mmio.check_firmware_disasm(state, normal, normal.parent,
                                         "layer_normal")
    except check_mmio.MmioFailure as exc:
        raise LayerFailure(str(exc)) from exc
    except check_mmio.ToolMissing as exc:
        raise LayerToolMissing(str(exc)) from exc
    except check_mmio.MmioTimeout as exc:
        raise LayerTimeout(str(exc)) from exc

    sys_dir = build_dir / "system"
    sys_dir.mkdir(parents=True, exist_ok=True)
    try:
        simulator = check_mmio._build_system(sys_dir)
    except check_mmio.MmioTimeout as exc:
        raise LayerTimeout(str(exc)) from exc
    except check_mmio.ToolMissing as exc:
        raise LayerToolMissing(str(exc)) from exc
    except check_mmio.MmioFailure as exc:
        raise LayerFailure(str(exc)) from exc

    lines, _, txn = _run_variant(simulator, sys_dir, normal, "run_normal",
                                 trace=True)
    normal_checks = _expect_pass(lines, recovery=False)
    _check_normal_txn(txn, package_dir)
    lines, _, txn = _run_variant(
        simulator, sys_dir, timeout, "run_timeout",
        extra_args=("+npu_block_issue",), injected_resets=1, armed=True,
        trace=True)
    _require(len(lines) == 2 and lines[0] == TIMEOUT_LINE,
             f"timeout log mismatch: {lines!r}")
    _expect_pass(lines[1:], recovery=True)
    _check_timeout_txn(txn, package_dir)
    lines, _, txn = _run_variant(
        simulator, sys_dir, software_only, "run_software_only", trace=True)
    software_checks = _expect_software_only(lines)
    _check_software_only_txn(txn)
    for elf, status, reason, name in (
        (transpose, 110, "transpose", "run_transpose"),
        (duplicate, 111, "duplicate_bias", "run_duplicate"),
        (multiplier, 112, "multiplier", "run_multiplier"),
    ):
        lines, _, _ = _run_variant(simulator, sys_dir, elf, name,
                                   allow_fail=True)
        _require(not any(line.startswith("LAYER_TEST_PASS") for line in lines),
                 f"{name} emitted a success marker: {lines!r}")
        _expect_fail(lines, status, reason)
    for elf, status, reason, name in (
        (transpose_undo, 190, "transpose_not_detected", "run_transpose_undo"),
        (duplicate_undo, 191, "duplicate_bias_not_detected",
         "run_duplicate_undo"),
    ):
        lines, _, _ = _run_variant(simulator, sys_dir, elf, name,
                                   allow_fail=True)
        _require(not any(line.startswith("LAYER_TEST_PASS") for line in lines),
                 f"{name} emitted a success marker: {lines!r}")
        _expect_fail(lines, status, reason)
        print(f"LAYER_NEGATIVE_UNDO_REJECTED variant={name} status={status}")
    for mode, status, reason in beat_variants:
        lines, _, txn = _run_variant(
            simulator, sys_dir, beat_elves[mode], f"run_beat_{reason}",
            allow_fail=True, trace=True)
        want = _expected_stream(package_dir)[1][5]
        if mode == 1:
            seen = (want[0] ^ 1, want[1], want[2], want[3])
        elif mode == 2:
            seen = (want[0], (want[1] + 1) & 0xF, want[2], want[3])
        else:
            seen = (want[0], want[1], 1 - want[2], want[3])
        _expect_beat_fail(lines, status, reason, seen)
        _check_beat_fault_txn(txn, package_dir)
    print(
        f"LAYER_INTEGRATION_PASS jobs={EXPECTED_JOBS} valid={EXPECTED_VALID} "
        f"p16=64 p4=16 p1=16 normal_checks={normal_checks} "
        f"timeout_recovery=1 negatives=3 undo_rejected=2 beat_faults=3 "
        f"software_checks={software_checks} software_mmio=0 "
        f"frame_max={max_frame} unit_checks={unit_checks}")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="V2-T04-B layer integration gate (native unit + real Ibex).")
    parser.add_argument("--build-root", type=Path, default=DEFAULT_BUILD)
    parser.add_argument("--package-dir", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--phase", choices=("unit", "all"), default="all")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    if DEPENDENCY_ERROR is not None:
        print(f"LAYER_BLOCKED: missing dependency: {DEPENDENCY_ERROR.name}",
              file=sys.stderr)
        return 3
    try:
        args = _parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 3
    build_dir = args.build_root.resolve()
    try:
        if args.phase == "unit":
            build_dir.mkdir(parents=True, exist_ok=True)
            _build_unit(build_dir)
        else:
            check_all(build_dir, args.package_dir.resolve())
    except (LayerTimeout, subprocess.TimeoutExpired) as exc:
        print(f"LAYER_TIMEOUT: {exc}", file=sys.stderr)
        return 2
    except (LayerToolMissing, FileNotFoundError) as exc:
        print(f"LAYER_BLOCKED: {exc}", file=sys.stderr)
        return 3
    except LayerFailure as exc:
        print(f"LAYER_FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
