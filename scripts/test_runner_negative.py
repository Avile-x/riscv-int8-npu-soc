#!/usr/bin/env python3
"""Isolated negative-path checks for the V1 check runners."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import runner_common

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "check_smoke.py"
PE_RUNNER = ROOT / "scripts" / "check_pe.py"
ARRAY_RUNNER = ROOT / "scripts" / "check_array.py"
V1_RUNNER = ROOT / "scripts" / "check_v1.py"
RUNNER_COMMON = ROOT / "scripts" / "runner_common.py"


def _patch(text: str, old: str, new: str, what: str) -> str:
    """Replace exactly once; fail loudly if the anchor is gone or ambiguous."""
    occurrences = text.count(old)
    if occurrences != 1:
        raise RuntimeError(
            f"negative-control anchor for {what!r} matched {occurrences} times"
        )
    return text.replace(old, new)

def _copy_runner_common(root: Path) -> None:
    shutil.copy2(RUNNER_COMMON, root / "scripts" / "runner_common.py")

ARRAY_PASS_LINE = (
    "ARRAY_PASS checks=16144 formal_cases=1009 "
    "formal_elements=16144 mapping_cases=64"
)
ARRAY_SUMMARY_LINE = (
    "ARRAY_SUMMARY formal_cases=1009 formal_elements=16144 "
    "mapping_cases=64 transactions=1700 checks=20000 "
    "protocol_checks=500 alignment_checks=500 pe_checks=1400000 "
    "capture_checks=100 reset_cases=6 stale_cases=3"
)

FAKE_VERILATOR = r"""#!/bin/sh
set -eu
mdir=""
out="sim_smoke"
while [ "$#" -gt 0 ]; do
    case "$1" in
        --Mdir) mdir="$2"; shift 2 ;;
        -o) out="$2"; shift 2 ;;
        *) shift ;;
    esac
done
mkdir -p "$mdir"
{
    printf '%s\n' '#!/bin/sh'
    if [ -n "${FAKE_SIM_SLEEP:-}" ]; then
        printf 'sleep %s\n' "$FAKE_SIM_SLEEP"
    fi
    printf '%s\n' 'printf "%b\n" "$FAKE_SIM_OUTPUT"'
    printf '%s\n' 'exit 0'
} > "$mdir/$out"
chmod +x "$mdir/$out"
exit 0
"""

FAKE_IVERILOG = r"""#!/bin/sh
set -eu
out=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        -o) out="$2"; shift 2 ;;
        *) shift ;;
    esac
done
[ -n "$out" ] || exit 1
printf 'fake vvp\n' > "$out"
printf '%s\n' 'pe_ws.sv:30: warning: System task ($fatal) cannot be synthesized in an always_ff process.'
printf '%s\n' 'pe_ws.sv:35: warning: System task ($fatal) cannot be synthesized in an always_ff process.'
exit 0
"""

FAKE_VVP_TB_ONLY = r"""#!/bin/sh
set -eu
binary="$1"
shift
case "${1:-}" in
    +inject_x)
        printf '%s\n' 'PE_FAIL reason=inject_x got_psum=xxxxxxxx'
        exit 1
        ;;
    +inject_z)
        printf '%s\n' 'PE_FAIL reason=inject_z got_psum=zzzzzzzz'
        exit 1
        ;;
    +inject_act_only)
        printf '%s\n' 'PE_PROTOCOL_FAIL cycle=1 reason=act_valid_without_psum act_valid=1 psum_valid=0'
        exit 1
        ;;
    +inject_psum_only)
        printf '%s\n' 'PE_PROTOCOL_FAIL cycle=1 reason=psum_valid_without_act act_valid=0 psum_valid=1'
        exit 1
        ;;
    +inject_illegal_control)
        printf '%s\n' 'PE_PROTOCOL_FAIL cycle=1 reason=weight_we_and_pipe_en weight_we=1 pipe_en=1'
        exit 1
        ;;
    *)
        exit 0
        ;;
esac
"""


FAKE_YOSYS = r"""#!/bin/sh
set -eu
if [ "${1:-}" = "-V" ]; then
    echo "Yosys 0.52 (fake)"
    exit 0
fi
script=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        -s) script="$2"; shift 2 ;;
        *) shift ;;
    esac
done
if [ -n "${FAKE_YOSYS_SLEEP:-}" ]; then
    sleep "$FAKE_YOSYS_SLEEP"
fi
target=pe
module=pe_ws
case "$script" in
    *array*) target=array; module=systolic_array_4x4 ;;
esac
echo "Yosys 0.52 (fake)"
echo "Top module:  \\$module"
mode="${FAKE_YOSYS_MODE:-valid}"
case "$mode" in
    array_undriven)
        echo "Warning: Wire systolic_array_4x4.unused_net is used but has no driver."
        ;;
    array_multi_driven)
        echo "Warning: multiple conflicting drivers for wire systolic_array_4x4.foo."
        ;;
    array_unexpected_warning)
        echo "Warning: Fake unexpected warning."
        ;;
    array_error)
        echo "ERROR: Fake synthesis failure."
        ;;
esac
echo "PREMAP_BEGIN"
if [ "$target" = "array" ]; then
    echo "=== systolic_array_4x4 ==="
    echo "   Number of cells: 133"
    echo "=== design hierarchy ==="
    echo "   systolic_array_4x4 1"
    echo "     pe_ws 16"
    echo "   Number of wire bits: 5349"
    echo "   Number of cells: 117"
    echo "     \$mul 16"
    echo "     \$sdffe 117"
else
    echo "=== pe_ws ==="
    echo "   Number of wire bits: 219"
    echo "   Number of cells: 6"
    echo "     \$mul 1"
    case "$mode" in
        pe_missing_sdffe)
            ;;
        pe_duplicate_sdffe)
            echo "     \$sdffe 5"
            echo "     \$sdffe 5"
            ;;
        *)
            echo "     \$sdffe 5"
            ;;
    esac
fi
echo "PREMAP_END"
echo "FINAL_BEGIN"
if [ "$target" = "array" ]; then
    echo "=== design hierarchy ==="
    echo "   systolic_array_4x4 1"
    if [ "$mode" = "array_pe_count" ]; then
        echo "     pe_ws 15"
    else
        echo "     pe_ws 16"
    fi
fi
if [ "$mode" = "zero_cells" ] && [ "$target" = "array" ]; then
    echo "   Number of wire bits: 0"
    echo "   Number of cells: 0"
elif [ "$mode" = "pe_bad_cells" ] && [ "$target" = "pe" ]; then
    echo "   Number of wire bits: 1198"
    echo "   Number of cells: 10"
    echo "     \$_AND_ 10"
elif [ "$mode" = "array_bad_wire" ] && [ "$target" = "array" ]; then
    echo "   Number of wire bits: 10"
    echo "   Number of cells: 18246"
    echo "     \$_AND_ 18230"
elif [ "$mode" = "pe_latch" ] && [ "$target" = "pe" ]; then
    echo "   Number of wire bits: 1198"
    echo "   Number of cells: 1144"
    echo "     \$dlatch 1"
    echo "     \$_AND_ 1143"
elif [ "$mode" = "array_pe_count" ] && [ "$target" = "array" ]; then
    echo "   Number of wire bits: 20378"
    echo "   Number of cells: 18246"
    echo "     \$_AND_ 18231"
elif [ "$target" = "array" ]; then
    echo "   Number of wire bits: 20378"
    echo "   Number of cells: 18246"
    echo "     \$_AND_ 18230"
else
    echo "   Number of wire bits: 1198"
    echo "   Number of cells: 1144"
    echo "     \$_AND_ 1143"
fi
echo "FINAL_END"
case "$mode" in
    no_marker)
        ;;
    dup_marker)
        echo "SYNTH_DONE top=$module"
        echo "SYNTH_DONE top=$module"
        ;;
    array_no_marker)
        if [ "$target" = "array" ]; then
            :
        else
            echo "SYNTH_DONE top=$module"
        fi
        ;;
    *)
        echo "SYNTH_DONE top=$module"
        ;;
esac
exit 0
"""


def _make_root(*, strip_four_state_defaults: bool = False) -> Path:
    root = Path(tempfile.mkdtemp(prefix="smoke-runner-negative-"))
    (root / "scripts").mkdir()
    runner_copy = root / "scripts" / "check_smoke.py"
    shutil.copy2(RUNNER, runner_copy)
    _copy_runner_common(root)
    if strip_four_state_defaults:
        text = runner_copy.read_text(encoding="utf-8")
        text = text.replace(
            'Path("/mnt/d/Software/iverilog/bin/iverilog.exe")',
            'Path("/nonexistent/iverilog.exe")',
        )
        text = text.replace(
            'Path("/mnt/c/iverilog/bin/iverilog.exe")',
            'Path("/nonexistent/iverilog.exe")',
        )
        runner_copy.write_text(text, encoding="utf-8")
    (root / "rtl" / "smoke").mkdir(parents=True)
    (root / "tb" / "smoke").mkdir(parents=True)
    (root / "rtl" / "smoke" / "smoke_counter.sv").write_text(
        "", encoding="utf-8"
    )
    (root / "tb" / "smoke" / "tb_smoke_counter.sv").write_text(
        "", encoding="utf-8"
    )
    return root


def _run_case(
    name: str,
    kind: str,
    fake_output: str | None,
    expected_code: int,
    expected_text: str,
    *,
    strip_four_state_defaults: bool = False,
) -> None:
    root = _make_root(strip_four_state_defaults=strip_four_state_defaults)
    try:
        bin_dir = root / "bin"
        bin_dir.mkdir()
        env = os.environ.copy()
        env["PATH"] = str(bin_dir)
        env.pop("FOUR_STATE_IVERILOG", None)

        if fake_output is not None:
            fake = bin_dir / "verilator"
            fake.write_text(FAKE_VERILATOR, encoding="utf-8")
            fake.chmod(0o755)
            for tool in ("mkdir", "chmod"):
                target = shutil.which(tool)
                if target is None:
                    raise RuntimeError(f"required host tool not found: {tool}")
                os.symlink(target, bin_dir / tool)
            env["FAKE_SIM_OUTPUT"] = fake_output

        if strip_four_state_defaults:
            env["FOUR_STATE_IVERILOG"] = "/nonexistent/iverilog"

        result = subprocess.run(
            [sys.executable, str(root / "scripts" / "check_smoke.py"), kind],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = (result.stdout or "") + (result.stderr or "")
        if result.returncode != expected_code:
            raise AssertionError(
                f"{name}: expected exit {expected_code}, "
                f"got {result.returncode}\n{output}"
            )
        if expected_text not in output:
            raise AssertionError(
                f"{name}: expected text {expected_text!r} not found\n{output}"
            )
        print(f"PASS {name}: exit={result.returncode}, message matched")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _write_wslpath_tools(bin_dir: Path, mode: str) -> Path:
    compiler = bin_dir / "fake_iverilog.exe"
    compiler.write_text("", encoding="utf-8")
    (bin_dir / "vvp.exe").write_text("", encoding="utf-8")
    if mode == "timeout":
        wslpath = bin_dir / "wslpath"
        wslpath.write_text("#!/bin/sh\nsleep 2\nexit 0\n", encoding="utf-8")
        wslpath.chmod(0o755)
        sleep_tool = shutil.which("sleep")
        if sleep_tool is None:
            raise RuntimeError("required host tool not found: sleep")
        os.symlink(sleep_tool, bin_dir / "sleep")
    elif mode != "missing":
        raise ValueError(f"unknown wslpath mode: {mode}")
    return compiler


def _patch_wslpath_timeout(runner: Path) -> None:
    text = runner.read_text(encoding="utf-8")
    if "WSLPATH_TIMEOUT_S = 10.0" not in text:
        raise RuntimeError(f"WSLPATH_TIMEOUT_S constant not found in {runner}")
    runner.write_text(
        text.replace("WSLPATH_TIMEOUT_S = 10.0", "WSLPATH_TIMEOUT_S = 0.5"),
        encoding="utf-8",
    )


def _run_wslpath_case(
    name: str,
    root_factory,
    runner_name: str,
    kind: str,
    mode: str,
    expected_code: int,
    expected_text: str,
) -> None:
    root = root_factory()
    try:
        bin_dir = root / "bin"
        bin_dir.mkdir()
        compiler = _write_wslpath_tools(bin_dir, mode)
        if mode == "timeout":
            _patch_wslpath_timeout(root / "scripts" / runner_name)

        env = os.environ.copy()
        env["PATH"] = str(bin_dir)
        env["FOUR_STATE_IVERILOG"] = str(compiler)
        result = subprocess.run(
            [sys.executable, str(root / "scripts" / runner_name), kind],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = (result.stdout or "") + (result.stderr or "")
        if result.returncode != expected_code:
            raise AssertionError(
                f"{name}: expected exit {expected_code}, "
                f"got {result.returncode}\n{output}"
            )
        if expected_text not in output:
            raise AssertionError(
                f"{name}: expected text {expected_text!r} not found\n{output}"
            )
        print(f"PASS {name}: exit={result.returncode}, message matched")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _make_pe_root(
    *,
    strip_four_state_defaults: bool = False,
    patch_timeout: bool = False,
) -> Path:
    root = Path(tempfile.mkdtemp(prefix="pe-runner-negative-"))
    (root / "scripts").mkdir()
    runner_copy = root / "scripts" / "check_pe.py"
    shutil.copy2(PE_RUNNER, runner_copy)
    _copy_runner_common(root)
    if strip_four_state_defaults:
        text = runner_copy.read_text(encoding="utf-8")
        text = text.replace(
            'Path("/mnt/d/Software/iverilog/bin/iverilog.exe")',
            'Path("/nonexistent/iverilog.exe")',
        )
        text = text.replace(
            'Path("/mnt/c/iverilog/bin/iverilog.exe")',
            'Path("/nonexistent/iverilog.exe")',
        )
        runner_copy.write_text(text, encoding="utf-8")
    if patch_timeout:
        text = runner_copy.read_text(encoding="utf-8")
        text = text.replace(
            "SIM_RUN_TIMEOUT_S = 120.0",
            "SIM_RUN_TIMEOUT_S = 1.0",
        )
        runner_copy.write_text(text, encoding="utf-8")
    (root / "rtl" / "core").mkdir(parents=True)
    (root / "tb" / "core").mkdir(parents=True)
    (root / "rtl" / "core" / "npu_types.sv").write_text("", encoding="utf-8")
    (root / "rtl" / "core" / "pe_ws.sv").write_text("", encoding="utf-8")
    (root / "tb" / "core" / "tb_pe_ws.sv").write_text("", encoding="utf-8")
    return root


def _run_pe_case(
    name: str,
    kind: str,
    fake_output: str | None,
    expected_code: int,
    expected_text: str,
    *,
    strip_four_state_defaults: bool = False,
    patch_timeout: bool = False,
    fake_sleep: bool = False,
) -> None:
    root = _make_pe_root(
        strip_four_state_defaults=strip_four_state_defaults,
        patch_timeout=patch_timeout,
    )
    try:
        bin_dir = root / "bin"
        bin_dir.mkdir()
        env = os.environ.copy()
        env["PATH"] = str(bin_dir)
        env.pop("FOUR_STATE_IVERILOG", None)

        if fake_output is not None:
            fake = bin_dir / "verilator"
            fake.write_text(FAKE_VERILATOR, encoding="utf-8")
            fake.chmod(0o755)
            targets = ["mkdir", "chmod"]
            if fake_sleep:
                targets.append("sleep")
            for tool in targets:
                target = shutil.which(tool)
                if target is None:
                    raise RuntimeError(f"required host tool not found: {tool}")
                os.symlink(target, bin_dir / tool)
            env["FAKE_SIM_OUTPUT"] = fake_output
            if fake_sleep:
                env["FAKE_SIM_SLEEP"] = "2"

        if strip_four_state_defaults:
            env["FOUR_STATE_IVERILOG"] = "/nonexistent/iverilog"

        result = subprocess.run(
            [sys.executable, str(root / "scripts" / "check_pe.py"), kind],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = (result.stdout or "") + (result.stderr or "")
        if result.returncode != expected_code:
            raise AssertionError(
                f"{name}: expected exit {expected_code}, "
                f"got {result.returncode}\n{output}"
            )
        if expected_text not in output:
            raise AssertionError(
                f"{name}: expected text {expected_text!r} not found\n{output}"
            )
        print(f"PASS {name}: exit={result.returncode}, message matched")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _run_pe_rtl_marker_case() -> None:
    root = _make_pe_root()
    try:
        bin_dir = root / "bin"
        bin_dir.mkdir()
        for name, body in (
            ("iverilog", FAKE_IVERILOG),
            ("vvp", FAKE_VVP_TB_ONLY),
        ):
            tool = bin_dir / name
            tool.write_text(body, encoding="utf-8")
            tool.chmod(0o755)

        env = os.environ.copy()
        env["PATH"] = str(bin_dir)
        env.pop("FOUR_STATE_IVERILOG", None)
        result = subprocess.run(
            [sys.executable, str(root / "scripts" / "check_pe.py"), "sim4"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = (result.stdout or "") + (result.stderr or "")
        if result.returncode != 1:
            raise AssertionError(
                f"pe-sim4-rtl-marker-missing: expected exit 1, "
                f"got {result.returncode}\n{output}"
            )
        expected = "did not report 'PE_RTL_ASSERT_FAIL'"
        if expected not in output:
            raise AssertionError(
                f"pe-sim4-rtl-marker-missing: expected {expected!r}\n{output}"
            )
        print(
            "PASS pe-sim4-rtl-marker-missing: exit=1, "
            "TB-only markers rejected"
        )
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _make_array_root(
    *,
    strip_four_state_defaults: bool = False,
    patch_timeout: bool = False,
) -> Path:
    root = Path(tempfile.mkdtemp(prefix="array-runner-negative-"))
    (root / "scripts").mkdir()
    runner_copy = root / "scripts" / "check_array.py"
    shutil.copy2(ARRAY_RUNNER, runner_copy)
    _copy_runner_common(root)
    if strip_four_state_defaults:
        text = runner_copy.read_text(encoding="utf-8")
        text = text.replace(
            'Path("/mnt/d/Software/iverilog/bin/iverilog.exe")',
            'Path("/nonexistent/iverilog.exe")',
        )
        text = text.replace(
            'Path("/mnt/c/iverilog/bin/iverilog.exe")',
            'Path("/nonexistent/iverilog.exe")',
        )
        runner_copy.write_text(text, encoding="utf-8")
    if patch_timeout:
        text = runner_copy.read_text(encoding="utf-8")
        text = text.replace(
            "SIM_RUN_TIMEOUT_S = 300.0",
            "SIM_RUN_TIMEOUT_S = 1.0",
        )
        runner_copy.write_text(text, encoding="utf-8")
    (root / "vectors").mkdir()
    shutil.copy2(
        ROOT / "vectors" / "v1_gemm4x4.json",
        root / "vectors" / "v1_gemm4x4.json",
    )
    (root / "model").mkdir()
    shutil.copy2(ROOT / "model" / "golden.py", root / "model" / "golden.py")
    (root / "rtl" / "core").mkdir(parents=True)
    (root / "tb" / "core").mkdir(parents=True)
    (root / "rtl" / "core" / "npu_types.sv").write_text("", encoding="utf-8")
    (root / "rtl" / "core" / "pe_ws.sv").write_text("", encoding="utf-8")
    (root / "rtl" / "core" / "systolic_array_4x4.sv").write_text(
        "", encoding="utf-8"
    )
    (root / "tb" / "core" / "tb_systolic_array_4x4.sv").write_text(
        "", encoding="utf-8"
    )
    return root


def _run_array_case(
    name: str,
    kind: str,
    fake_output: str | None,
    expected_code: int,
    expected_text: str,
    *,
    strip_four_state_defaults: bool = False,
    patch_timeout: bool = False,
    fake_sleep: bool = False,
) -> None:
    root = _make_array_root(
        strip_four_state_defaults=strip_four_state_defaults,
        patch_timeout=patch_timeout,
    )
    try:
        bin_dir = root / "bin"
        bin_dir.mkdir()
        env = os.environ.copy()
        env["PATH"] = str(bin_dir)
        env.pop("FOUR_STATE_IVERILOG", None)

        if fake_output is not None:
            fake = bin_dir / "verilator"
            fake.write_text(FAKE_VERILATOR, encoding="utf-8")
            fake.chmod(0o755)
            targets = ["mkdir", "chmod"]
            if fake_sleep:
                targets.append("sleep")
            for tool in targets:
                target = shutil.which(tool)
                if target is None:
                    raise RuntimeError(f"required host tool not found: {tool}")
                os.symlink(target, bin_dir / tool)
            env["FAKE_SIM_OUTPUT"] = fake_output
            if fake_sleep:
                env["FAKE_SIM_SLEEP"] = "2"

        if strip_four_state_defaults:
            env["FOUR_STATE_IVERILOG"] = "/nonexistent/iverilog"

        result = subprocess.run(
            [sys.executable, str(root / "scripts" / "check_array.py"), kind],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        output = (result.stdout or "") + (result.stderr or "")
        if result.returncode != expected_code:
            raise AssertionError(
                f"{name}: expected exit {expected_code}, "
                f"got {result.returncode}\n{output}"
            )
        if expected_text not in output:
            raise AssertionError(
                f"{name}: expected text {expected_text!r} not found\n{output}"
            )
        print(f"PASS {name}: exit={result.returncode}, message matched")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _make_v1_root(
    *,
    patch_timeout: bool = False,
    patch_regression_timeout: bool = False,
) -> Path:
    root = Path(tempfile.mkdtemp(prefix="v1-runner-negative-"))
    (root / "scripts").mkdir()
    runner_copy = root / "scripts" / "check_v1.py"
    shutil.copy2(V1_RUNNER, runner_copy)
    _copy_runner_common(root)
    if patch_timeout:
        text = runner_copy.read_text(encoding="utf-8")
        text = text.replace(
            "SYNTH_TIMEOUT_S = 180.0",
            "SYNTH_TIMEOUT_S = 1.0",
        )
        runner_copy.write_text(text, encoding="utf-8")
    if patch_regression_timeout:
        (root / "scripts" / "fake_regression_timeout.py").write_text(
            "import sys\n\nsys.exit(2)\n", encoding="utf-8"
        )
        text = runner_copy.read_text(encoding="utf-8")
        text = _patch(
            text,
            '(sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"),',
            '(sys.executable, "scripts/fake_regression_timeout.py"),',
            "unittest regression command",
        )
        runner_copy.write_text(text, encoding="utf-8")
    for relative in (
        "rtl/core/npu_types.sv",
        "rtl/core/pe_ws.sv",
        "rtl/core/systolic_array_4x4.sv",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    return root


def _run_v1_case(
    name: str,
    fake_mode: str | None,
    expected_code: int,
    expected_text: str,
    *,
    phase: str = "synth",
    patch_timeout: bool = False,
    patch_regression_timeout: bool = False,
    fake_sleep: str | None = None,
) -> None:
    root = _make_v1_root(
        patch_timeout=patch_timeout,
        patch_regression_timeout=patch_regression_timeout,
    )
    try:
        bin_dir = root / "bin"
        bin_dir.mkdir()
        env = os.environ.copy()
        env["PATH"] = str(bin_dir)

        if fake_mode is not None:
            fake = bin_dir / "yosys"
            fake.write_text(FAKE_YOSYS, encoding="utf-8")
            fake.chmod(0o755)
            sleep_tool = shutil.which("sleep")
            if sleep_tool is None:
                raise RuntimeError("required host tool not found: sleep")
            os.symlink(sleep_tool, bin_dir / "sleep")
            env["FAKE_YOSYS_MODE"] = fake_mode
            if fake_sleep is not None:
                env["FAKE_YOSYS_SLEEP"] = fake_sleep

        result = subprocess.run(
            [sys.executable, str(root / "scripts" / "check_v1.py"), phase],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        output = (result.stdout or "") + (result.stderr or "")
        if result.returncode != expected_code:
            raise AssertionError(
                f"{name}: expected exit {expected_code}, "
                f"got {result.returncode}\n{output}"
            )
        if expected_text not in output:
            raise AssertionError(
                f"{name}: expected text {expected_text!r} not found\n{output}"
            )
        print(f"PASS {name}: exit={result.returncode}, message matched")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _read_pid(path: Path) -> int:
    return int(path.read_text(encoding="utf-8").strip())


def _pid_alive(pid: int) -> bool:
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        fields = stat_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return False
    state = fields.rsplit(")", 1)[1].split()[0]
    return state != "Z"


def _live_group_pids(pgid: int) -> list[int]:
    result = subprocess.run(
        ["ps", "-eo", "pid=,pgid=,stat="],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ps failed: {result.stderr.strip()}")
    live: list[int] = []
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) != 3:
            continue
        pid, group, state = int(fields[0]), int(fields[1]), fields[2]
        if group == pgid and not state.startswith("Z"):
            live.append(pid)
    return live


def _run_process_tree_timeout_case() -> None:
    if os.name != "posix":
        raise RuntimeError("process-tree timeout case requires POSIX")

    root = Path(tempfile.mkdtemp(prefix="process-tree-negative-"))
    try:
        scripts = {
            "parent.sh": """#!/bin/sh
set -eu
dir="$1"
echo $$ > "$dir/parent.pid"
ps -o pgid= -p $$ | tr -d ' ' > "$dir/pgid.txt"
sh "$dir/child.sh" "$dir" &
wait
""",
            "child.sh": """#!/bin/sh
set -eu
dir="$1"
echo $$ > "$dir/child.pid"
sh "$dir/grandchild.sh" "$dir" &
sh "$dir/late.sh" "$dir" &
wait
""",
            "grandchild.sh": """#!/bin/sh
dir="$1"
echo $$ > "$dir/grandchild.pid"
sleep 30
""",
            "late.sh": """#!/bin/sh
dir="$1"
sleep 2
echo late > "$dir/late.txt"
""",
        }
        for name, body in scripts.items():
            path = root / name
            path.write_text(body, encoding="utf-8")
            path.chmod(0o755)

        log_path = root / "timeout.log"
        started = time.monotonic()
        try:
            runner_common.run_and_log(
                ["sh", str(root / "parent.sh"), str(root)],
                root,
                1.5,
                log_path,
            )
        except subprocess.TimeoutExpired as exc:
            if exc.timeout != 1.5:
                raise AssertionError(
                    f"process-tree-timeout: timeout field {exc.timeout!r} != 1.5"
                ) from exc
        else:
            raise AssertionError("process-tree-timeout: command did not time out")
        elapsed = time.monotonic() - started
        if elapsed > 8.0:
            raise AssertionError(
                f"process-tree-timeout: termination took {elapsed:.2f}s"
            )

        log_text = log_path.read_text(encoding="utf-8")
        for expected in (
            "TIMEOUT after 1.5s",
            "process_group: posix session",
            "start_new_session=True",
            "output_complete: true",
            "post_terminate_drain: complete",
            "direct_child_state: exited",
            "local_pipes: closed",
            "cleanup_scope: direct child and POSIX process group; "
            "detached descendants not guaranteed",
        ):
            if expected not in log_text:
                raise AssertionError(
                    f"process-tree-timeout: log missing {expected!r}\n"
                    f"{log_text}"
                )

        pids = {
            name: _read_pid(root / f"{name}.pid")
            for name in ("parent", "child", "grandchild")
        }
        pgid = int((root / "pgid.txt").read_text(encoding="utf-8").strip())

        time.sleep(3.0)
        if (root / "late.txt").exists():
            raise AssertionError(
                "process-tree-timeout: descendant wrote a marker after timeout"
            )
        alive = [
            f"{name}={pid}"
            for name, pid in pids.items()
            if _pid_alive(pid)
        ]
        if alive:
            raise AssertionError(
                "process-tree-timeout: live descendants remain: "
                + ", ".join(alive)
            )
        group_alive = _live_group_pids(pgid)
        if group_alive:
            raise AssertionError(
                "process-tree-timeout: live process-group members remain: "
                f"{group_alive}"
            )

        interop_desc = runner_common._process_group_description(
            123, "/mnt/d/fake-interop.exe"
        )
        for expected in (
            "wsl_interop: true",
            "Windows-side descendants are not guaranteed",
        ):
            if expected not in interop_desc:
                raise AssertionError(
                    "process-tree-timeout: WSL interop annotation missing "
                    f"{expected!r}: {interop_desc!r}"
                )

        print(
            "PASS process-tree-timeout: exit=timeout, group reaped, "
            "no delayed write"
        )
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _write_detached_fixture(root: Path) -> None:
    (root / "scripts").mkdir()
    _copy_runner_common(root)
    scripts = {
        "detached_parent.py": textwrap.dedent(
            """\
            import subprocess
            import sys
            from pathlib import Path

            root = Path(sys.argv[1])
            print("DETACHED_PARENT_OUTPUT", flush=True)
            child = subprocess.Popen(
                [sys.executable, str(root / "detached_child.py"), str(root)],
                start_new_session=True,
            )
            (root / "escaped-child.pid").write_text(
                str(child.pid), encoding="utf-8"
            )
            print("DETACHED_PARENT_DONE", flush=True)
            """
        ),
        "detached_child.py": textwrap.dedent(
            """\
            import subprocess
            import sys
            import time
            from pathlib import Path

            root = Path(sys.argv[1])
            print("DETACHED_CHILD_OUTPUT", flush=True)
            grandchild = subprocess.Popen(
                [
                    sys.executable,
                    str(root / "detached_grandchild.py"),
                    str(root),
                ],
                start_new_session=True,
            )
            (root / "escaped-grandchild.pid").write_text(
                str(grandchild.pid), encoding="utf-8"
            )
            time.sleep(30)
            """
        ),
        "detached_grandchild.py": textwrap.dedent(
            """\
            import time

            print("DETACHED_GRANDCHILD_OUTPUT", flush=True)
            time.sleep(30)
            """
        ),
    }
    driver = textwrap.dedent(
        """\
        import os
        import signal
        import subprocess
        import sys
        import threading
        import time
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import runner_common

        mode = sys.argv[1]
        root = Path(sys.argv[2])
        timeout_s = 1.5 if mode == "timeout" else 60.0
        log_path = root / (
            "timeout.log" if mode == "timeout" else "interrupt.log"
        )


        def interrupt_when_ready() -> None:
            deadline = time.monotonic() + 5.0
            child_pid = root / "escaped-child.pid"
            grandchild_pid = root / "escaped-grandchild.pid"
            while time.monotonic() < deadline:
                if child_pid.exists() and grandchild_pid.exists():
                    break
                time.sleep(0.02)
            time.sleep(0.2)
            os.kill(os.getpid(), signal.SIGINT)


        if mode == "interrupt":
            threading.Thread(
                target=interrupt_when_ready, daemon=True
            ).start()

        try:
            runner_common.run_and_log(
                [
                    sys.executable,
                    str(root / "detached_parent.py"),
                    str(root),
                ],
                root,
                timeout_s,
                log_path,
            )
        except subprocess.TimeoutExpired as exc:
            print(
                f"DRIVER_TIMEOUT_RETURNED timeout={exc.timeout}",
                flush=True,
            )
            raise SystemExit(0)
        except KeyboardInterrupt:
            print("DRIVER_INTERRUPT_RETURNED", flush=True)
            raise SystemExit(0)

        print("DRIVER_UNEXPECTED_RETURN", flush=True)
        raise SystemExit(1)
        """
    )
    for name, body in scripts.items():
        (root / name).write_text(body, encoding="utf-8")
    (root / "scripts" / "detached_driver.py").write_text(
        driver, encoding="utf-8"
    )


def _cleanup_escaped_processes(root: Path) -> None:
    pids: list[int] = []
    for name in ("escaped-child.pid", "escaped-grandchild.pid"):
        path = root / name
        if not path.exists():
            continue
        try:
            pids.append(_read_pid(path))
        except (OSError, ValueError):
            continue
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if not any(_pid_alive(pid) for pid in pids):
            return
        time.sleep(0.05)
    remaining = [pid for pid in pids if _pid_alive(pid)]
    if remaining:
        raise RuntimeError(
            f"failed to clean escaped descendants: {remaining}"
        )


def _run_detached_descendant_case(mode: str) -> None:
    if os.name != "posix":
        raise RuntimeError("detached descendant case requires POSIX")

    root = Path(tempfile.mkdtemp(prefix=f"process-detached-{mode}-"))
    try:
        _write_detached_fixture(root)
        driver = root / "scripts" / "detached_driver.py"
        started = time.monotonic()
        proc = subprocess.Popen(
            [sys.executable, str(driver), mode, str(root)],
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate(timeout=5)
            raise AssertionError(
                f"process-tree-detached-{mode}: outer watchdog expired "
                f"after {time.monotonic() - started:.2f}s\n"
                f"stdout:\n{stdout}\nstderr:\n{stderr}"
            ) from exc

        elapsed = time.monotonic() - started
        output = (stdout or "") + (stderr or "")
        if proc.returncode != 0:
            raise AssertionError(
                f"process-tree-detached-{mode}: driver exit "
                f"{proc.returncode}\n{output}"
            )
        expected_marker = (
            "DRIVER_TIMEOUT_RETURNED timeout=1.5"
            if mode == "timeout"
            else "DRIVER_INTERRUPT_RETURNED"
        )
        if expected_marker not in output:
            raise AssertionError(
                f"process-tree-detached-{mode}: missing {expected_marker!r}\n"
                f"{output}"
            )
        if elapsed > 8.0:
            raise AssertionError(
                f"process-tree-detached-{mode}: runner returned after "
                f"{elapsed:.2f}s"
            )

        log_path = root / (
            "timeout.log" if mode == "timeout" else "interrupt.log"
        )
        log_text = log_path.read_text(encoding="utf-8")
        expected_log = [
            "TIMEOUT after 1.5s" if mode == "timeout" else "INTERRUPTED",
            "DETACHED_PARENT_OUTPUT",
            "DETACHED_CHILD_OUTPUT",
            "cleanup_scope: direct child and POSIX process group; "
            "detached descendants not guaranteed",
            "output_complete: false",
            "post_terminate_drain: timeout",
            "direct_child_state: exited",
            "local_pipes: forced-closed",
        ]
        for expected in expected_log:
            if expected not in log_text:
                raise AssertionError(
                    f"process-tree-detached-{mode}: log missing "
                    f"{expected!r}\n{log_text}"
                )

        for name in ("escaped-child", "escaped-grandchild"):
            pid = _read_pid(root / f"{name}.pid")
            if not _pid_alive(pid):
                raise AssertionError(
                    f"process-tree-detached-{mode}: {name} exited before "
                    "cleanup; pipe-holding scenario was not exercised"
                )

        print(
            f"PASS process-tree-detached-{mode}: bounded return, "
            "partial output retained"
        )
    finally:
        _cleanup_escaped_processes(root)
        shutil.rmtree(root, ignore_errors=True)


def main() -> int:
    try:
        _run_process_tree_timeout_case()
        _run_detached_descendant_case("timeout")
        _run_detached_descendant_case("interrupt")
        _run_case(
            "sim-tool-missing",
            "sim",
            None,
            3,
            "required tool not found",
        )
        _run_case(
            "sim4-tool-missing",
            "sim4",
            None,
            3,
            "required tool not found",
            strip_four_state_defaults=True,
        )
        _run_wslpath_case(
            "sim4-wslpath-missing",
            _make_root,
            "check_smoke.py",
            "sim4",
            "missing",
            3,
            "required tool not found",
        )
        _run_wslpath_case(
            "sim4-wslpath-timeout",
            _make_root,
            "check_smoke.py",
            "sim4",
            "timeout",
            2,
            "timed out after",
        )
        _run_case(
            "missing-marker",
            "sim",
            "no marker here",
            1,
            "expected exactly one valid SMOKE_PASS marker",
        )
        _run_case(
            "duplicate-marker",
            "sim",
            "SMOKE_PASS checks=1\nSMOKE_PASS checks=1",
            1,
            "expected exactly one valid SMOKE_PASS marker",
        )
        _run_pe_case(
            "pe-sim-tool-missing",
            "sim",
            None,
            3,
            "required tool not found",
        )
        _run_pe_case(
            "pe-sim4-tool-missing",
            "sim4",
            None,
            3,
            "required tool not found",
            strip_four_state_defaults=True,
        )
        _run_wslpath_case(
            "pe-sim4-wslpath-missing",
            _make_pe_root,
            "check_pe.py",
            "sim4",
            "missing",
            3,
            "required tool not found",
        )
        _run_wslpath_case(
            "pe-sim4-wslpath-timeout",
            _make_pe_root,
            "check_pe.py",
            "sim4",
            "timeout",
            2,
            "timed out after",
        )
        _run_pe_case(
            "pe-synth-tool-missing",
            "synth",
            None,
            3,
            "required tool not found",
        )
        _run_pe_case(
            "pe-sim-timeout",
            "sim",
            "PE_PASS checks=1",
            2,
            "timed out after",
            patch_timeout=True,
            fake_sleep=True,
        )
        _run_pe_case(
            "pe-sim-missing-marker",
            "sim",
            "no marker here",
            1,
            "expected exactly one valid PE_PASS marker",
        )
        _run_pe_case(
            "pe-sim-duplicate-marker",
            "sim",
            "PE_PASS checks=1\nPE_PASS checks=1",
            1,
            "expected exactly one valid PE_PASS marker",
        )
        _run_pe_rtl_marker_case()
        _run_array_case(
            "array-sim-tool-missing",
            "sim",
            None,
            3,
            "required tool not found",
        )
        _run_array_case(
            "array-sim4-tool-missing",
            "sim4",
            None,
            3,
            "required tool not found",
            strip_four_state_defaults=True,
        )
        _run_wslpath_case(
            "array-sim4-wslpath-missing",
            _make_array_root,
            "check_array.py",
            "sim4",
            "missing",
            3,
            "required tool not found",
        )
        _run_wslpath_case(
            "array-sim4-wslpath-timeout",
            _make_array_root,
            "check_array.py",
            "sim4",
            "timeout",
            2,
            "timed out after",
        )
        _run_array_case(
            "array-sim-timeout",
            "sim",
            ARRAY_PASS_LINE + "\n" + ARRAY_SUMMARY_LINE,
            2,
            "timed out after",
            patch_timeout=True,
            fake_sleep=True,
        )
        _run_array_case(
            "array-sim-missing-marker",
            "sim",
            "no marker here",
            1,
            "expected exactly one valid ARRAY_PASS marker",
        )
        _run_array_case(
            "array-sim-duplicate-marker",
            "sim",
            ARRAY_PASS_LINE + "\n" + ARRAY_PASS_LINE,
            1,
            "expected exactly one valid ARRAY_PASS marker",
        )
        _run_array_case(
            "array-sim-missing-summary",
            "sim",
            ARRAY_PASS_LINE,
            1,
            "expected exactly one ARRAY_SUMMARY line",
        )
        _run_array_case(
            "array-sim-summary-mismatch",
            "sim",
            ARRAY_PASS_LINE
            + "\n"
            + ARRAY_SUMMARY_LINE.replace(
                "formal_cases=1009", "formal_cases=1008", 1
            ),
            1,
            "formal case count 1008 != 1009",
        )
        _run_v1_case(
            "v1-synth-tool-missing",
            None,
            3,
            "required tool not found",
        )
        _run_v1_case(
            "v1-synth-timeout",
            "valid",
            2,
            "timed out after",
            patch_timeout=True,
            fake_sleep="5",
        )
        _run_v1_case(
            "v1-synth-missing-marker",
            "no_marker",
            1,
            "expected exactly one 'SYNTH_DONE top=pe_ws' completion marker",
        )
        _run_v1_case(
            "v1-synth-duplicate-marker",
            "dup_marker",
            1,
            "expected exactly one 'SYNTH_DONE top=pe_ws' completion marker",
        )
        _run_v1_case(
            "v1-synth-zero-cell-report",
            "zero_cells",
            1,
            "zero cell or wire statistics",
        )
        _run_v1_case(
            "v1-synth-array-missing-marker",
            "array_no_marker",
            1,
            "expected exactly one 'SYNTH_DONE top=systolic_array_4x4'",
        )
        _run_v1_case(
            "v1-synth-pe-cell-baseline-mismatch",
            "pe_bad_cells",
            0,
            "RESOURCE_BASELINE_MISMATCH top=pe_ws",
        )
        _run_v1_case(
            "v1-synth-array-wire-baseline-mismatch",
            "array_bad_wire",
            0,
            "RESOURCE_BASELINE_MISMATCH top=systolic_array_4x4",
        )
        _run_v1_case(
            "v1-synth-pe-missing-sdffe-audit",
            "pe_missing_sdffe",
            0,
            "RESOURCE_BASELINE_MISMATCH top=pe_ws",
        )
        _run_v1_case(
            "v1-synth-pe-duplicate-sdffe-audit",
            "pe_duplicate_sdffe",
            1,
            "expected at most one $sdffe statistic",
        )
        _run_v1_case(
            "v1-synth-pe-latch",
            "pe_latch",
            1,
            "contains 1 latch cells",
        )
        _run_v1_case(
            "v1-synth-array-pe-count",
            "array_pe_count",
            1,
            "pe_ws counts ['15'] != 16",
        )
        _run_v1_case(
            "v1-synth-array-undriven",
            "array_undriven",
            1,
            "1 undriven-net warnings",
        )
        _run_v1_case(
            "v1-synth-array-multi-driven",
            "array_multi_driven",
            1,
            "1 multi-driven-net warnings",
        )
        _run_v1_case(
            "v1-synth-array-error",
            "array_error",
            1,
            "Yosys reported errors",
        )
        _run_v1_case(
            "v1-synth-array-unexpected-warning",
            "array_unexpected_warning",
            1,
            "non-allowlisted warnings",
        )
        _run_v1_case(
            "v1-regress-child-timeout",
            "valid",
            2,
            "reported timeout exit=2",
            phase="regress",
            patch_regression_timeout=True,
        )
        _run_v1_case(
            "v1-all-child-timeout",
            "valid",
            2,
            "reported timeout exit=2",
            phase="all",
            patch_regression_timeout=True,
        )
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print("runner negative paths PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())