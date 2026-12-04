#!/usr/bin/env python3
"""V3-T02 asynchronous FIFO build and boundary verification entry."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from subprocess import CompletedProcess

from runner_common import prepare_build_dir, run_and_log

ROOT = Path(__file__).resolve().parents[1]
BUILD_ROOT = ROOT / "build"

SIM_TOP = "tb_async_fifo"
SIM_COMPILE_TIMEOUT_S = 300.0
SIM_RUN_TIMEOUT_S = 120.0
FOUR_STATE_COMPILE_TIMEOUT_S = 120.0
FOUR_STATE_RUN_TIMEOUT_S = 120.0
SYNTH_TIMEOUT_S = 120.0
WSLPATH_TIMEOUT_S = 10.0

SIM_DONE_RE = re.compile(
    r"^ASYNC_FIFO_SIM_DONE checks=(\d+) depth2=(\d+) depth4=(\d+) "
    r"depth8=(\d+)$"
)
CASE_PASS_RE = re.compile(
    r"^ASYNC_FIFO_CASE_PASS case=(\d+) depth=(\d+) checks=(\d+) "
    r"overlap=(\d+) same_edge=(\d+) expect_same_edge=(\d+)$"
)
ACCEPT_TIME_RE = re.compile(
    r"^ASYNC_FIFO_DEBUG case=(\d+) ([wr])_accept t=(\d+)$"
)

ERROR_MARKER = r"\bERROR\b"
SIM_FORBIDDEN = (
    ERROR_MARKER,
    r"ASYNC_FIFO_FAIL",
    r"\bFATAL\b",
)
SIM4_FORBIDDEN = (
    ERROR_MARKER,
    r"ASYNC_FIFO_FAIL",
    r"\bFATAL\b",
)
SYNTH_FORBIDDEN = (
    r"ERROR:",
    r"undriven",
    r"has no driver",
    r"not driven",
    r"conflicting driver",
)
SYNTH_ALLOWED_WARNING_RE = re.compile(
    r"^Warning: Replacing memory \\mem with list of registers\. See .*$"
)


class FifoFailure(RuntimeError):
    pass


def _combined(cp: CompletedProcess[str]) -> str:
    return cp.stdout + cp.stderr


def _fail_on_patterns(text: str, patterns: tuple[str, ...], label: str) -> None:
    for pattern in patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            raise FifoFailure(
                f"{label} emitted forbidden pattern {pattern!r}; see build log"
            )


def _parse_sim_log(text: str) -> tuple[int, int, int]:
    done_lines = []
    case_lines = []
    accept_times: dict[int, dict[str, list[int]]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("ASYNC_FIFO_SIM_DONE"):
            done_lines.append(line)
        elif line.startswith("ASYNC_FIFO_CASE_PASS"):
            case_lines.append(line)
        else:
            accept = ACCEPT_TIME_RE.fullmatch(line)
            if accept is not None:
                case_id = int(accept.group(1))
                per_case = accept_times.setdefault(
                    case_id, {"w": [], "r": []}
                )
                per_case[accept.group(2)].append(int(accept.group(3)))

    if len(done_lines) != 1:
        raise FifoFailure(
            f"expected exactly one ASYNC_FIFO_SIM_DONE marker, got {done_lines!r}"
        )
    done = SIM_DONE_RE.fullmatch(done_lines[0])
    if done is None:
        raise FifoFailure(f"malformed ASYNC_FIFO_SIM_DONE: {done_lines[0]!r}")

    cases = []
    for line in case_lines:
        match = CASE_PASS_RE.fullmatch(line)
        if match is None:
            raise FifoFailure(f"malformed ASYNC_FIFO_CASE_PASS: {line!r}")
        cases.append(
            (
                int(match.group(1)),
                int(match.group(2)),
                int(match.group(3)),
                int(match.group(4)),
                int(match.group(5)),
                int(match.group(6)),
            )
        )
    if len(cases) != 3:
        raise FifoFailure(f"expected three case PASS markers, got {cases!r}")
    by_depth = {
        depth: (case, checks, overlap, same_edge, expect_same_edge)
        for case, depth, checks, overlap, same_edge, expect_same_edge in cases
    }
    if sorted(by_depth) != [2, 4, 8]:
        raise FifoFailure(f"expected depth 2, 4 and 8 cases, got {cases!r}")
    for depth, (
        case,
        checks,
        overlap,
        same_edge,
        expect_same_edge,
    ) in by_depth.items():
        if case != depth or checks <= 0 or overlap <= 0:
            raise FifoFailure(f"invalid case marker for depth {depth}: {cases!r}")
        accepted = accept_times.get(case)
        if accepted is None or not accepted["w"] or not accepted["r"]:
            raise FifoFailure(
                f"case {case} did not log both-domain acceptance timestamps"
            )
        timestamp_same_edge = sum(
            1
            for w_time in accepted["w"]
            for r_time in accepted["r"]
            if w_time == r_time
        )
        if timestamp_same_edge != same_edge:
            raise FifoFailure(
                f"case {case} same_edge={same_edge} does not match "
                f"acceptance timestamps {accepted!r}"
            )
        if depth == 8:
            if expect_same_edge != 1 or same_edge <= 0:
                raise FifoFailure(
                    f"same-edge case lacks same-edge coverage: {cases!r}"
                )
        else:
            if expect_same_edge != 0 or same_edge != 0:
                raise FifoFailure(
                    f"async case reports unexpected same-edge coverage: {cases!r}"
                )

    total = int(done.group(1))
    d2 = int(done.group(2))
    d4 = int(done.group(3))
    d8 = int(done.group(4))
    if (
        d2 != by_depth[2][1]
        or d4 != by_depth[4][1]
        or d8 != by_depth[8][1]
        or total != d2 + d4 + d8
    ):
        raise FifoFailure(
            "ASYNC_FIFO_SIM_DONE checks do not match case checks: "
            f"done={done_lines[0]!r} cases={cases!r}"
        )
    return total, d2, d4


def _require_nonempty_vcd(path: Path, label: str) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise FifoFailure(f"{label} VCD trace missing or empty: {path}")


def _find_four_state_tool() -> tuple[Path, Path, bool]:
    candidates: list[Path] = []
    override = os.environ.get("FOUR_STATE_IVERILOG")
    if override:
        match = re.fullmatch(r"([A-Za-z]):[\\/](.*)", override)
        if match:
            drive = match.group(1).lower()
            rest = match.group(2).replace("\\", "/")
            candidates.append(Path(f"/mnt/{drive}/{rest}"))
        else:
            candidates.append(Path(override))

    native = shutil.which("iverilog")
    if native:
        candidates.append(Path(native))
    candidates.extend(
        [
            Path("/mnt/d/Software/iverilog/bin/iverilog.exe"),
            Path("/mnt/c/iverilog/bin/iverilog.exe"),
        ]
    )

    for compiler in candidates:
        if not compiler.is_file():
            continue
        if compiler.suffix.lower() == ".exe":
            vvp = compiler.with_name("vvp.exe")
            windows_tool = True
        else:
            native_vvp = shutil.which("vvp")
            if native_vvp is None:
                continue
            vvp = Path(native_vvp)
            windows_tool = False
        if vvp.is_file():
            return compiler, vvp, windows_tool

    raise FileNotFoundError("iverilog")


def _to_windows_path(path: Path) -> str:
    result = subprocess.run(
        ["wslpath", "-w", str(path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=WSLPATH_TIMEOUT_S,
    )
    converted = result.stdout.strip()
    if result.returncode != 0 or not converted:
        raise FifoFailure(
            f"wslpath failed for {path}: {result.stderr.strip()}"
        )
    return converted


def check_simulation(build_dir: Path) -> tuple[int, int, int]:
    prepare_build_dir(build_dir, BUILD_ROOT, FifoFailure)

    obj_dir = build_dir / "obj"
    compile_log = build_dir / "compile.log"
    sim_log = build_dir / "sim.log"
    vcd_path = build_dir / "async_fifo.vcd"
    binary = obj_dir / "sim_fifo"

    compile_argv = [
        "verilator",
        "--binary",
        "--assert",
        "--timing",
        "--trace",
        "-Wall",
        "-Wno-fatal",
        f"-I{ROOT / 'rtl/cdc'}",
        "--top-module",
        SIM_TOP,
        "--Mdir",
        str(obj_dir),
        "-o",
        "sim_fifo",
        str(ROOT / "rtl/cdc/async_fifo.sv"),
        str(ROOT / "tb/cdc/tb_async_fifo.sv"),
    ]
    compile_result = run_and_log(
        compile_argv, ROOT, SIM_COMPILE_TIMEOUT_S, compile_log
    )
    if compile_result.returncode != 0:
        raise FifoFailure(
            f"Verilator compile failed with exit "
            f"{compile_result.returncode}; see {compile_log}"
        )
    _fail_on_patterns(
        _combined(compile_result), SIM_FORBIDDEN, "Verilator compile"
    )

    if not binary.is_file():
        raise FifoFailure(f"simulation binary missing: {binary}")

    run_result = run_and_log(
        [str(binary)], build_dir, SIM_RUN_TIMEOUT_S, sim_log
    )
    if run_result.returncode != 0:
        raise FifoFailure(
            f"simulation failed with exit {run_result.returncode}; see {sim_log}"
        )
    run_text = _combined(run_result)
    _fail_on_patterns(run_text, SIM_FORBIDDEN, "simulation")
    counts = _parse_sim_log(run_text)
    _require_nonempty_vcd(vcd_path, "simulation")
    print(
        "simulation PASS: checks=%0d depth2=%0d depth4=%0d" % counts
    )
    return counts


def check_four_state(build_dir: Path) -> tuple[int, int, int]:
    compiler, vvp, windows_tool = _find_four_state_tool()
    origin = "Windows Icarus via WSL interop" if windows_tool else "native Icarus"
    print(f"four-state tool: {compiler} ({origin})")

    prepare_build_dir(build_dir, BUILD_ROOT, FifoFailure)

    compile_log = build_dir / "compile.log"
    binary = build_dir / "sim_fifo4.vvp"
    rtl = ROOT / "rtl/cdc/async_fifo.sv"
    tb = ROOT / "tb/cdc/tb_async_fifo.sv"

    def tool_path(path: Path) -> str:
        return _to_windows_path(path) if windows_tool else str(path)

    compile_argv = [
        str(compiler),
        "-g2012",
        "-o",
        tool_path(binary),
        tool_path(rtl),
        tool_path(tb),
    ]
    compile_result = run_and_log(
        compile_argv, ROOT, FOUR_STATE_COMPILE_TIMEOUT_S, compile_log
    )
    compile_text = _combined(compile_result)
    if compile_result.returncode != 0:
        raise FifoFailure(
            f"Icarus compile failed with exit {compile_result.returncode}; "
            f"see {compile_log}"
        )
    _fail_on_patterns(compile_text, SIM4_FORBIDDEN, "Icarus compile")
    if not binary.is_file():
        raise FifoFailure(f"four-state simulation binary missing: {binary}")

    run_log = build_dir / "run.log"
    run_result = run_and_log(
        [str(vvp), tool_path(binary)],
        build_dir,
        FOUR_STATE_RUN_TIMEOUT_S,
        run_log,
    )
    run_text = _combined(run_result)
    if run_result.returncode != 0:
        raise FifoFailure(
            f"four-state simulation failed with exit "
            f"{run_result.returncode}; see {run_log}"
        )
    _fail_on_patterns(run_text, SIM4_FORBIDDEN, "Icarus run")
    counts = _parse_sim_log(run_text)
    _require_nonempty_vcd(build_dir / "async_fifo.vcd", "four-state")
    print(
        "four-state PASS: checks=%0d depth2=%0d depth4=%0d" % counts
    )
    return counts


def check_synthesis(build_dir: Path) -> None:
    prepare_build_dir(build_dir, BUILD_ROOT, FifoFailure)

    log_path = build_dir / "yosys.log"
    source = ROOT / "rtl/cdc/async_fifo.sv"
    yosys_script = (
        f"read_verilog -sv -DSYNTHESIS {source}; "
        "hierarchy -check -top async_fifo; "
        "proc; opt; check -assert; "
        "select -assert-none t:$dlatch t:$_DLATCH_*; "
        "synth -top async_fifo; "
        "check -assert; "
        "select -assert-none t:$dlatch t:$_DLATCH_*; "
        "stat"
    )
    argv = ["yosys", "-p", yosys_script]
    result = run_and_log(argv, ROOT, SYNTH_TIMEOUT_S, log_path)
    text = log_path.read_text(encoding="utf-8", errors="replace")

    if result.returncode != 0:
        raise FifoFailure(
            f"Yosys synthesis failed with exit {result.returncode}; "
            f"see {log_path}"
        )
    _fail_on_patterns(text, SYNTH_FORBIDDEN, "Yosys")
    warnings = re.findall(r"^Warning:.*$", text, flags=re.MULTILINE)
    unexpected = [
        line for line in warnings if not SYNTH_ALLOWED_WARNING_RE.fullmatch(line)
    ]
    if unexpected:
        raise FifoFailure(
            "Yosys emitted unexpected warnings: " + " | ".join(unexpected[:3])
        )
    if re.search(r"Top module:\s+\\?async_fifo\b", text) is None:
        raise FifoFailure("synthesis report does not identify async_fifo top")
    if re.search(r"Number of wire bits:\s+\d+", text) is None:
        raise FifoFailure("synthesis report is missing wire-bit statistics")
    cells = re.search(r"Number of cells:\s+(\d+)", text)
    if cells is None or int(cells.group(1)) <= 0:
        raise FifoFailure("synthesis report is missing non-zero cell statistics")
    print("synthesis PASS: top=async_fifo")


MUTATIONS = (
    (
        "read_data_invert",
        "assign rdata_o = mem[rbin_q[ADDR_W-1:0]];",
        "assign rdata_o = rinc_i ? ~mem[rbin_q[ADDR_W-1:0]] : "
        "mem[rbin_q[ADDR_W-1:0]];",
    ),
    (
        "write_data_invert_during_read",
        "if (wfire)\n                mem[wbin_q[ADDR_W-1:0]] <= wdata_i;",
        "if (wfire)\n                mem[wbin_q[ADDR_W-1:0]] <= "
        "(rinc_i ? ~wdata_i : wdata_i);",
    ),
)


def check_mutations() -> None:
    source = (ROOT / "rtl/cdc/async_fifo.sv").read_text(encoding="utf-8")
    tb = ROOT / "tb/cdc/tb_async_fifo.sv"
    for name, old, new in MUTATIONS:
        mutated = source.replace(old, new, 1)
        if mutated == source:
            raise FifoFailure(f"mutation {name} pattern not found")
        build_dir = BUILD_ROOT / f"fifo_mut_{name}"
        prepare_build_dir(build_dir, BUILD_ROOT, FifoFailure)
        mutated_path = build_dir / "async_fifo_mut.sv"
        mutated_path.write_text(mutated, encoding="utf-8")
        obj_dir = build_dir / "obj"
        compile_log = build_dir / "compile.log"
        run_log = build_dir / "run.log"
        binary = obj_dir / "sim_mut"
        compile_argv = [
            "verilator",
            "--binary",
            "--assert",
            "--timing",
            "--trace",
            "-Wall",
            "-Wno-fatal",
            f"-I{ROOT / 'rtl/cdc'}",
            "--top-module",
            SIM_TOP,
            "--Mdir",
            str(obj_dir),
            "-o",
            "sim_mut",
            str(mutated_path),
            str(tb),
        ]
        compile_result = run_and_log(
            compile_argv, ROOT, SIM_COMPILE_TIMEOUT_S, compile_log
        )
        if compile_result.returncode != 0:
            raise FifoFailure(
                f"mutation {name} failed to compile; see {compile_log}"
            )
        _fail_on_patterns(
            _combined(compile_result),
            (r"%Error",),
            f"mutation {name} compile",
        )
        if not binary.is_file():
            raise FifoFailure(f"mutation {name} binary missing")
        run_result = run_and_log(
            [str(binary)], build_dir, SIM_RUN_TIMEOUT_S, run_log
        )
        run_text = _combined(run_result)
        if run_result.returncode == 0:
            raise FifoFailure(
                f"mutation {name} unexpectedly passed; see {run_log}"
            )
        if "ASYNC_FIFO_FAIL" not in run_text or "ASYNC_FIFO_SIM_DONE" in run_text:
            raise FifoFailure(
                f"mutation {name} did not fail through TB scoreboard; "
                f"see {run_log}"
            )
        print(f"mutation REJECT: {name}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the V3-T02 asynchronous FIFO simulation, four-state, or synthesis check."
    )
    parser.add_argument(
        "kind", choices=("sim", "sim4", "synth", "mutations", "all")
    )
    args = parser.parse_args()

    try:
        counts = None
        if args.kind in ("sim", "all"):
            counts = check_simulation(BUILD_ROOT / "fifo_sim")
        if args.kind in ("sim4", "all"):
            sim4_counts = check_four_state(BUILD_ROOT / "fifo_sim4")
            if counts is not None and sim4_counts != counts:
                raise FifoFailure(
                    f"two-state/four-state check counts differ: "
                    f"{counts!r} vs {sim4_counts!r}"
                )
            if counts is None:
                counts = sim4_counts
        if args.kind in ("synth", "all"):
            check_synthesis(BUILD_ROOT / "fifo_synth")
        if args.kind in ("mutations", "all"):
            check_mutations()
        if args.kind == "all":
            assert counts is not None
            print(
                "ASYNC_FIFO_PASS checks=%0d depth2=%0d depth4=%0d" % counts
            )
        elif args.kind == "sim":
            assert counts is not None
            print("ASYNC_FIFO_SIM_PASS checks=%0d depth2=%0d depth4=%0d" % counts)
        elif args.kind == "sim4":
            assert counts is not None
            print("ASYNC_FIFO_SIM4_PASS checks=%0d depth2=%0d depth4=%0d" % counts)
    except subprocess.TimeoutExpired as exc:
        print(
            f"FAIL: '{args.kind}' timed out after {exc.timeout}s",
            file=sys.stderr,
        )
        return 2
    except FileNotFoundError as exc:
        print(f"FAIL: required tool not found: {exc.filename}", file=sys.stderr)
        return 3
    except FifoFailure as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    print(f"PASS: {args.kind}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
