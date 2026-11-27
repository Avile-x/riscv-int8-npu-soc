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

import check_ibex
import check_mmio
import gen_layer_data
from runner_common import prepare_build_dir, run_and_log

BUILD_ROOT = ROOT / "build"
DEFAULT_BUILD = BUILD_ROOT / "layer_check"
DEFAULT_PACKAGE = BUILD_ROOT / "export"
FW_DIR = ROOT / "sw" / "layer_integration"
NPU_DIR = ROOT / "sw" / "npu_mmio"
LINKER = FW_DIR / "link.ld"
STACK_BOTTOM = 0x136000
STACK_START = 0x138000
FRAME_LIMIT = 1024
EXPECTED_JOBS = 96
EXPECTED_VALID = 336
PASS_RE = re.compile(
    r"^LAYER_TEST_PASS checks=(\d+) jobs=96 valid=336( recovery=1)?$")
TIMEOUT_LINE = "LAYER_TIMEOUT_DETECTED rc=-6"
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
                    defines: tuple[str, ...] = ()) -> Path:
    fw_dir = build_dir / "fw"
    fw_dir.mkdir(parents=True, exist_ok=True)
    elf = fw_dir / f"layer_{label}.elf"
    argv = [str(state.gcc)]
    for directory in state.b_dirs:
        argv += ["-B", str(directory)]
    argv += [str(flag) for flag in state.lock["firmware"]["gcc_flags"]]
    argv += ["-fstack-usage", "-Wstack-usage=1024"]
    argv += list(defines)
    argv += [
        "-I", str(FW_DIR), "-I", str(NPU_DIR), "-I", str(data_dir),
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
                 allow_fail: bool = False) -> tuple[list[str], dict]:
    try:
        console, run_dir = check_mmio._run_system(
            simulator, sys_dir, elf, run_name=name,
            extra_args=extra_args, allow_fail=allow_fail)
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
    return _dev_lines(run_dir), metrics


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


def check_all(build_dir: Path, package_dir: Path) -> None:
    _require(build_dir != package_dir and package_dir not in build_dir.parents,
             "build root must not contain or equal the input package")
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
    transpose = _build_firmware(state, build_dir, data_dir, "transpose",
                                ("-DLAYER_TRANSPOSE_VARIANT",))
    duplicate = _build_firmware(state, build_dir, data_dir, "duplicate",
                                ("-DLAYER_DUPLICATE_BIAS_VARIANT",))
    multiplier = _build_firmware(state, build_dir, data_dir, "multiplier",
                                 ("-DLAYER_MULTIPLIER_VARIANT",))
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

    lines, _ = _run_variant(simulator, sys_dir, normal, "run_normal")
    normal_checks = _expect_pass(lines, recovery=False)
    lines, _ = _run_variant(
        simulator, sys_dir, timeout, "run_timeout",
        extra_args=("+npu_block_issue",), injected_resets=1, armed=True)
    _require(len(lines) == 2 and lines[0] == TIMEOUT_LINE,
             f"timeout log mismatch: {lines!r}")
    _expect_pass(lines[1:], recovery=True)
    for elf, status, reason, name in (
        (transpose, 110, "transpose", "run_transpose"),
        (duplicate, 111, "duplicate_bias", "run_duplicate"),
        (multiplier, 112, "multiplier", "run_multiplier"),
    ):
        lines, _ = _run_variant(simulator, sys_dir, elf, name,
                                allow_fail=True)
        _require(not any(line.startswith("LAYER_TEST_PASS") for line in lines),
                 f"{name} emitted a success marker: {lines!r}")
        _expect_fail(lines, status, reason)
    print(
        f"LAYER_INTEGRATION_PASS jobs={EXPECTED_JOBS} valid={EXPECTED_VALID} "
        f"p16=64 p4=16 p1=16 normal_checks={normal_checks} "
        f"timeout_recovery=1 negatives=3 frame_max={max_frame} "
        f"unit_checks={unit_checks}")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="V2-T04-B layer integration gate (native unit + real Ibex).")
    parser.add_argument("--build-root", type=Path, default=DEFAULT_BUILD)
    parser.add_argument("--package-dir", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--phase", choices=("unit", "all"), default="all")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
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
