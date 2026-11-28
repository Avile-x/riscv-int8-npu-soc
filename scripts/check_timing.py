#!/usr/bin/env python3
"""V2-T05-B cycle-measurement gate.

Builds six timing firmware variants (software/end-to-end x P16/P4/P1),
runs three clean boots each, observes the accepted array handshakes through
the passive TB trace, validates every TimingRecord and only then prints the
single TIMING_PASS marker.

SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_ibex
import check_mmio
import check_layer
import gen_layer_data
from runner_common import prepare_build_dir, run_and_log

BUILD_ROOT = ROOT / "build"
DEFAULT_BUILD = BUILD_ROOT / "timing_check"
DEFAULT_PACKAGE = BUILD_ROOT / "export_e09"
FW_DIR = ROOT / "sw" / "layer_timing"
LAYER_DIR = ROOT / "sw" / "layer_integration"
NPU_DIR = ROOT / "sw" / "npu_mmio"
LINKER = LAYER_DIR / "link.ld"
STACK_BOTTOM = 0x136000
STACK_START = 0x138000
FRAME_LIMIT = 1024
BATCHES = (16, 4, 1)
SCENARIOS = ("software", "end_to_end")
SCENARIO_VALUE = {"software": 1, "end_to_end": 2}
SAMPLE_COUNT = 3
TXN_LOG = "npu_timing.log"
SIM_LOG = check_mmio.SIM_LOG
PASS_RE = re.compile(r"^TIMING_PASS records=9 samples=27 array_tasks=288$")
SAMPLE_RE = re.compile(
    r"^TIMING_SAMPLE schema=(\d+) scenario=(software|end_to_end) "
    r"batch=(\d+) jobs=(\d+) valid=(\d+) "
    r"raw_start=([0-9a-f]{16}) raw_end=([0-9a-f]{16}) "
    r"raw_delta=([0-9a-f]{16}) read_overhead=([0-9a-f]{16}) "
    r"overhead0=([0-9a-f]{16}) overhead1=([0-9a-f]{16}) "
    r"overhead2=([0-9a-f]{16}) cycles=([0-9a-f]{16}) "
    r"retries_start=(\d+) retries_end=(\d+) "
    r"reset_epoch=(\d+) inclusion=(\d+) function_ok=1$")
FUNCTION_RE = re.compile(
    r"^TIMING_FUNCTION_PASS checks=(\d+) jobs=(\d+) valid=(\d+)$")
MARKER_RE = re.compile(r"^TIMING_(BEGIN|END) scenario=(software|end_to_end) "
                       r"batch=(\d+)$")
INT_RE = re.compile(r"^[0-9]+$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class TimingFailure(RuntimeError):
    pass


class TimingTimeout(RuntimeError):
    pass


class TimingToolMissing(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TimingFailure(message)


def _deps() -> check_ibex.DependencyState:
    try:
        check_ibex.verify_dependencies(check_ibex.LOCK_PATH)
    except check_ibex.ToolMissing as exc:
        raise TimingToolMissing(str(exc)) from exc
    except check_ibex.IbexTimeout as exc:
        raise TimingTimeout(str(exc)) from exc
    except check_ibex.IbexGateFailure as exc:
        raise TimingFailure(str(exc)) from exc
    return check_ibex._RESOLVED


def _firmware_lock() -> dict:
    return check_layer._firmware_lock()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _expected_jobs(batch: int) -> int:
    return ((batch + 3) // 4) * 16


def _expected_valid(batch: int) -> int:
    return batch * 16


def _expected_checks(batch: int) -> int:
    rows = ((batch + 3) // 4) * 4
    return 2 * batch * 16 + (rows - batch) * 16 + 3


def measure_array_cycles(trace: dict[str, Any], batch: int,
                         where: str = "array") -> list[dict[str, int]]:
    """Host-side measure_array_cycles: pair by TB sequence, not task_id."""
    return _pair_array_tasks(trace, batch, where)


def validate_timing_record(record: dict[str, Any],
                           expected_version: dict[str, str],
                           expected_cycles: list[int] | None = None) -> None:
    """Public strict validator used by the gate and negative tests."""
    _validate_record(record, expected_version, expected_cycles)


def _disasm_audit(state: check_ibex.DependencyState, elf: Path,
                  build_dir: Path, label: str) -> None:
    objdump = state.gcc.parent / "riscv64-unknown-elf-objdump"
    try:
        text = check_ibex._run_tool(
            state, objdump, ["-d", str(elf)], 30.0,
            build_dir / f"objdump_{label}.log", "timing objdump")
    except FileNotFoundError as exc:
        raise TimingToolMissing(f"objdump missing: {objdump}") from exc
    except check_ibex.ToolMissing as exc:
        raise TimingToolMissing(str(exc)) from exc
    except check_ibex.IbexTimeout as exc:
        raise TimingTimeout(str(exc)) from exc
    except check_ibex.IbexGateFailure as exc:
        raise TimingFailure(str(exc)) from exc

    def body(name: str) -> str:
        match = re.search(
            rf"^[0-9a-f]+ <{re.escape(name)}>:\n(.*?)(?=\n[0-9a-f]+ <|\Z)",
            text, re.MULTILINE | re.DOTALL)
        _require(match is not None, f"missing disassembly symbol {name}")
        return match.group(1)

    read = body("timing_read_mcycle64")
    _require("csrr" in read and "mcycleh" in read and "mcycle" in read and
             "mcountinhibit" in read,
             "timing_read_mcycle64 lacks CSR sequence")
    measure = body("timing_measure")
    _require(measure.count("timing_read_mcycle64") >= 2,
             "timing_measure does not bracket the call with two CSR reads")
    _require("layer_run_software" in measure and "layer_run_npu" in measure,
             "timing_measure does not call both accepted layer paths")
    for wrapper in ("measure_software_cycles", "measure_end_to_end_cycles"):
        wrap = body(wrapper)
        _require("timing_measure" in wrap,
                 f"{wrapper} does not call timing_measure")
    print(f"TIMING_DISASM_PASS variant={label} csr_reads=2 paths=2 wrappers=2")


def _expected_task_ids(batch: int) -> list[int]:
    return list(range(_expected_jobs(batch)))


def _expected_inclusion(scenario: str) -> int:
    return 0x18F if scenario == "software" else 0x1FF


def _build_firmware(state: check_ibex.DependencyState, build_dir: Path,
                    data_dir: Path, scenario: str, batch: int) -> Path:
    fw_dir = build_dir / "fw"
    fw_dir.mkdir(parents=True, exist_ok=True)
    label = f"{scenario}_{batch}"
    elf = fw_dir / f"timing_{label}.elf"
    argv = [str(state.gcc)]
    for directory in state.b_dirs:
        argv += ["-B", str(directory)]
    argv += [str(flag) for flag in state.lock["firmware"]["gcc_flags"]]
    argv += ["-fstack-usage", "-Wstack-usage=1024"]
    argv += [f"-DTIMING_BATCH={batch}",
             f"-DTIMING_SCENARIO={SCENARIO_VALUE[scenario]}"]
    argv += ["-I", str(FW_DIR), "-I", str(LAYER_DIR), "-I", str(NPU_DIR),
             "-I", str(data_dir)]
    argv += ["-T", str(LINKER), str(LAYER_DIR / "start.S"),
             str(LAYER_DIR / "layer.c"), str(FW_DIR / "timing.c"),
             str(FW_DIR / "main.c"), "-o", str(elf),
             f"-Wl,-Map,{fw_dir / f'timing_{label}.map'}"]
    log_path = fw_dir / f"build_{label}.log"
    try:
        cp = run_and_log(argv, ROOT, 120.0, log_path)
    except FileNotFoundError as exc:
        raise TimingToolMissing(f"firmware compiler missing: {state.gcc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise TimingTimeout(f"firmware build {label} timed out") from exc
    if cp.returncode != 0:
        raise TimingFailure(
            f"firmware build {label} failed ({cp.returncode}); see {log_path}")
    try:
        meta = check_ibex._check_firmware_elf(
            state, elf, fw_dir, _firmware_lock())
    except check_ibex.ToolMissing as exc:
        raise TimingToolMissing(str(exc)) from exc
    except check_ibex.IbexTimeout as exc:
        raise TimingTimeout(str(exc)) from exc
    except check_ibex.IbexGateFailure as exc:
        raise TimingFailure(str(exc)) from exc
    print(f"TIMING_FIRMWARE_PASS variant={label} entry={meta['entry']} "
          f"elf_sha256={meta['sha256']}")
    return elf


def _parse_trace(path: Path) -> dict[str, Any]:
    _require(path.is_file(), f"timing trace missing: {path}")
    lines = [line for line in path.read_text(
        encoding="utf-8", errors="replace").splitlines() if line.strip()]
    _require(bool(lines), f"timing trace empty: {path}")
    _require(lines[0] == "HEADER schema=v2-timing-trace/1",
             f"bad timing header: {lines[0]!r}")
    events = {"CMD": [], "ARRAY_DONE": [], "UART": [],
              "RESET": [], "TRAP": [], "MCOUNTINHIBIT": []}
    uart_chars: list[int] = []
    uart_cycles: list[int] = []
    for line in lines[1:]:
        parts = line.split()
        kind = parts[0]
        _require(kind in events, f"unknown timing trace line: {line!r}")
        fields: dict[str, str] = {}
        for part in parts[1:]:
            _require("=" in part, f"bad timing field: {line!r}")
            key, value = part.split("=", 1)
            _require(key not in fields, f"duplicate timing field: {line!r}")
            fields[key] = value
        if kind == "UART":
            _require("value" in fields and "cycle" in fields,
                     f"bad UART trace: {line!r}")
            uart_chars.append(int(fields["value"], 16))
            uart_cycles.append(int(fields["cycle"]))
        else:
            events[kind].append(fields)
    uart_text = "".join(chr(value) for value in uart_chars)
    return {"events": events, "uart_text": uart_text,
            "uart_chars": uart_chars, "uart_cycles": uart_cycles}


def _uart_marker_cycles(trace: dict[str, Any], marker: str,
                        *, last: bool) -> tuple[int, int]:
    text = trace["uart_text"]
    offset = text.find(marker)
    _require(offset >= 0, f"UART marker missing: {marker!r}")
    end = offset + len(marker)
    _require(end <= len(trace["uart_cycles"]),
             f"UART marker out of range: {marker!r}")
    first_cycle = trace["uart_cycles"][offset]
    last_cycle = trace["uart_cycles"][end - 1] if last else first_cycle
    return first_cycle, last_cycle


def _event_int(event: dict[str, str], key: str) -> int:
    _require(key in event and INT_RE.fullmatch(event[key]) is not None,
             f"missing/invalid {key}: {event!r}")
    return int(event[key])


def _event_task(event: dict[str, str]) -> int:
    _require("task_id" in event and re.fullmatch(r"[0-9a-fA-F]{1,8}",
                                                 event["task_id"]) is not None,
             f"bad task_id: {event!r}")
    return int(event["task_id"], 16)


def _require_no_reset_trap(trace: dict[str, Any], where: str) -> None:
    _require(not trace["events"]["RESET"], f"{where}: RESET observed")
    _require(not trace["events"]["TRAP"], f"{where}: TRAP observed")


def _require_inhibit_zero(trace: dict[str, Any], where: str) -> None:
    for event in trace["events"]["MCOUNTINHIBIT"]:
        value = _event_int(event, "value")
        _require(value == 0, f"{where}: counter inhibited: {event!r}")
    for kind in ("CMD", "ARRAY_DONE"):
        for event in trace["events"][kind]:
            value = _event_int(event, "inhibit")
            _require(value == 0, f"{where}: inhibited {kind}: {event!r}")


def _pair_array_tasks(trace: dict[str, Any], batch: int,
                      where: str) -> list[dict[str, int]]:
    commands = trace["events"]["CMD"]
    dones = trace["events"]["ARRAY_DONE"]
    jobs = _expected_jobs(batch)
    _require(len(commands) == jobs,
             f"{where}: CMD count {len(commands)} != {jobs}")
    _require(len(dones) == jobs,
             f"{where}: ARRAY_DONE count {len(dones)} != {jobs}")
    expected_ids = _expected_task_ids(batch)
    tasks = []
    for index in range(jobs):
        cmd = commands[index]
        done = dones[index]
        _require(_event_int(cmd, "seq") == index,
                 f"{where}: CMD seq mismatch at {index}")
        _require(_event_int(done, "seq") == index,
                 f"{where}: ARRAY_DONE seq mismatch at {index}")
        _require(_event_task(cmd) == expected_ids[index],
                 f"{where}: task sequence mismatch at {index}")
        _require(_event_task(done) == expected_ids[index],
                 f"{where}: ARRAY_DONE task mismatch at {index}")
        accept = _event_int(cmd, "cycle")
        done_cycle = _event_int(done, "cycle")
        _require(done_cycle > accept,
                 f"{where}: non-positive array interval at {index}")
        tasks.append({"seq": index, "task_id": expected_ids[index],
                      "accept_cycle": accept, "done_cycle": done_cycle,
                      "cycles": done_cycle - accept})
    return tasks


def _parse_device_log(run_dir: Path, scenario: str, batch: int) -> dict[str, Any]:
    path = run_dir / SIM_LOG
    _require(path.is_file(), f"device log missing: {path}")
    lines = [line for line in path.read_text(
        encoding="utf-8", errors="replace").replace("\r\n", "\n").replace(
            "\r", "\n").splitlines() if line.strip()]
    _require(not any("TIMING_TEST_FAIL" in line for line in lines),
             f"timing firmware failure: {lines!r}")
    samples = [m for line in lines for m in [SAMPLE_RE.fullmatch(line)] if m]
    _require(len(samples) == 1, f"timing sample marker count {len(samples)}")
    sample = samples[0]
    _require(sample.group(2) == scenario and int(sample.group(3)) == batch,
             f"timing sample scenario/batch mismatch: {sample.group(0)!r}")
    functions = [m for line in lines for m in [FUNCTION_RE.fullmatch(line)] if m]
    _require(len(functions) == 1,
             f"timing function marker count {len(functions)}")
    function = functions[0]
    jobs = _expected_jobs(batch)
    valid = _expected_valid(batch)
    _require(int(function.group(1)) == _expected_checks(batch),
             f"function check count {function.group(1)} != {_expected_checks(batch)}")
    _require(int(function.group(2)) == jobs and int(function.group(3)) == valid,
             f"function marker counts: {function.group(0)!r}")
    _require("TIMING_BEGIN" in "\n".join(lines) and
             "TIMING_END" in "\n".join(lines),
             "timing begin/end marker missing")
    return {
        "scenario": scenario,
        "batch": batch,
        "jobs": jobs,
        "valid": valid,
        "raw_start": int(sample.group(6), 16),
        "raw_end": int(sample.group(7), 16),
        "raw_delta": int(sample.group(8), 16),
        "read_overhead": int(sample.group(9), 16),
        "overhead_samples": [int(sample.group(i), 16) for i in (10, 11, 12)],
        "cycles": int(sample.group(13), 16),
        "retries_start": int(sample.group(14)),
        "retries_end": int(sample.group(15)),
        "reset_epoch": int(sample.group(16)),
        "inclusion": int(sample.group(17)),
        "function_ok": True,
    }


def _write_record(path: Path, record: dict[str, Any]) -> None:
    path.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8")


def _median(values: list[int]) -> int:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _validate_sample(sample: dict[str, Any], scenario: str, batch: int,
                     trace: dict[str, Any] | None,
                     where: str) -> None:
    _require(sample.get("scenario") == scenario and sample.get("batch") == batch,
             f"{where}: scenario/batch mismatch")
    _require(sample.get("jobs") == _expected_jobs(batch) and
             sample.get("valid") == _expected_valid(batch),
             f"{where}: jobs/valid mismatch")
    for key in ("raw_start", "raw_end", "raw_delta", "read_overhead", "cycles",
                "retries_start", "retries_end", "reset_epoch", "inclusion"):
        _require(type(sample.get(key)) is int, f"{where}: {key} not int")
        _require(sample[key] >= 0, f"{where}: negative {key}")
    _require(sample["raw_end"] >= sample["raw_start"],
             f"{where}: end before start")
    _require(sample["raw_delta"] == sample["raw_end"] - sample["raw_start"],
             f"{where}: raw_delta mismatch")
    _require(sample["cycles"] == sample["raw_delta"] - sample["read_overhead"],
             f"{where}: cycles/overhead mismatch")
    samples = sample.get("overhead_samples")
    _require(isinstance(samples, list) and len(samples) == 3 and
             all(type(value) is int and value >= 0 for value in samples),
             f"{where}: overhead calibration samples")
    _require(sorted(samples)[1] == sample["read_overhead"],
             f"{where}: overhead median mismatch")
    _require(sample["cycles"] > 0, f"{where}: zero cycles")
    _require(sample["retries_start"] <= 2 and sample["retries_end"] <= 2,
             f"{where}: counter retry overflow")
    _require(sample["reset_epoch"] == 0, f"{where}: unexpected reset epoch")
    _require(sample["inclusion"] == _expected_inclusion(scenario),
             f"{where}: inclusion mask mismatch")
    _require(sample.get("function_ok") is True, f"{where}: function not OK")
    if trace is None:
        return
    _require_no_reset_trap(trace, where)
    _require_inhibit_zero(trace, where)
    begin, _ = _uart_marker_cycles(trace, f"TIMING_BEGIN scenario={scenario} "
                                          f"batch={batch}", last=False)
    _, end = _uart_marker_cycles(trace, "TIMING_END", last=True)
    _require(end > begin, f"{where}: non-positive TB interval")
    tb_elapsed = end - begin
    _require(tb_elapsed >= sample["cycles"],
             f"{where}: TB elapsed {tb_elapsed} < mcycle {sample['cycles']}")
    _require(tb_elapsed <= sample["cycles"] + 65536,
             f"{where}: TB elapsed {tb_elapsed} implausibly large")
    if scenario == "software":
        _require(not trace["events"]["CMD"] and not trace["events"]["ARRAY_DONE"],
                 f"{where}: software path emitted NPU events")
    else:
        _require(len(trace["events"]["CMD"]) == _expected_jobs(batch) and
                 len(trace["events"]["ARRAY_DONE"]) == _expected_jobs(batch),
                 f"{where}: end-to-end NPU event count")


def _validate_external_summary(sample: dict[str, Any], scenario: str,
                               batch: int, where: str) -> None:
    summary = sample.get("trace")
    _require(isinstance(summary, dict), f"{where}: missing external summary")
    _require(summary.get("reset_events") == 0 and
             summary.get("trap_events") == 0 and
             summary.get("inhibit_events", 0) >= 0,
             f"{where}: reset/trap/inhibit evidence")
    _require(type(summary.get("tb_elapsed")) is int and
             summary["tb_elapsed"] >= sample["cycles"] and
             summary["tb_elapsed"] <= sample["cycles"] + 65536,
             f"{where}: external TB elapsed mismatch")
    if scenario == "software":
        _require(summary.get("command_count") == 0 and
                 summary.get("array_done_count") == 0,
                 f"{where}: software external NPU events")
    else:
        _require(summary.get("command_count") == _expected_jobs(batch) and
                 summary.get("array_done_count") == _expected_jobs(batch),
                 f"{where}: end-to-end external count")


def _validate_array_sample(sample: dict[str, Any], batch: int,
                           where: str) -> None:
    _require(sample.get("scenario") == "array_compute" and
             sample.get("batch") == batch, f"{where}: scenario/batch")
    _require(sample.get("jobs") == _expected_jobs(batch) and
             sample.get("valid") == _expected_valid(batch),
             f"{where}: jobs/valid")
    for key in ("raw_start", "raw_end", "raw_delta", "read_overhead", "cycles",
                "retries_start", "retries_end", "reset_epoch", "inclusion"):
        _require(type(sample.get(key)) is int, f"{where}: {key} not int")
        _require(sample[key] >= 0, f"{where}: negative {key}")
    _require(sample["read_overhead"] == 0 and sample["retries_start"] == 0 and
             sample["retries_end"] == 0 and sample["reset_epoch"] == 0 and
             sample["inclusion"] == 0, f"{where}: array scalar fields")
    tasks = sample.get("tasks")
    _require(isinstance(tasks, list) and
             len(tasks) == _expected_jobs(batch), f"{where}: task list")
    expected_ids = _expected_task_ids(batch)
    for index, task in enumerate(tasks):
        _require(task.get("seq") == index and
                 task.get("task_id") == expected_ids[index],
                 f"{where}: task sequence at {index}")
        for key in ("accept_cycle", "done_cycle", "cycles"):
            _require(type(task.get(key)) is int and task[key] >= 0,
                     f"{where}: task {key}")
        _require(task["done_cycle"] > task["accept_cycle"], f"{where}: task order")
        _require(task["cycles"] == task["done_cycle"] - task["accept_cycle"],
                 f"{where}: task cycles")
    _require(sample["cycles"] == sum(task["cycles"] for task in tasks),
             f"{where}: array sum")
    _require(sample["raw_start"] == tasks[0]["accept_cycle"] and
             sample["raw_end"] == tasks[-1]["done_cycle"],
             f"{where}: array span")
    _require(sample["raw_delta"] == sample["raw_end"] - sample["raw_start"],
             f"{where}: array raw delta")
    _require(sample.get("function_ok") is True, f"{where}: function not OK")
    summary = sample.get("trace")
    _require(isinstance(summary, dict), f"{where}: missing external summary")
    _require(summary.get("reset_events") == 0 and
             summary.get("trap_events") == 0 and
             summary.get("inhibit_events", 0) >= 0,
             f"{where}: array reset/trap/inhibit evidence")
    _require(summary.get("command_count") == _expected_jobs(batch) and
             summary.get("array_done_count") == _expected_jobs(batch),
             f"{where}: array external counts")
    _require(type(summary.get("tb_elapsed")) is int and summary["tb_elapsed"] > 0,
             f"{where}: array external elapsed")


def _validate_record(record: dict[str, Any], expected_version: dict[str, str],
                     expected_cycles: list[int] | None = None) -> None:
    _require(record.get("schema") == "v2-timing/1", "record schema")
    _require(record.get("scenario") in (*SCENARIOS, "array_compute"),
             "record scenario")
    _require(record.get("batch") in BATCHES, "record batch")
    scenario = record["scenario"]
    source = "tb_cycle" if scenario == "array_compute" else "mcycle"
    _require(record.get("source") == source and
             record.get("unit") == "cycles" and record.get("width") == 64,
             "record source/unit/width")
    _require(type(record.get("samples")) is list and
             len(record["samples"]) >= SAMPLE_COUNT, "record sample count")
    expected_inclusion = 0 if scenario == "array_compute" else \
        _expected_inclusion(scenario)
    _require(record.get("inclusion") == expected_inclusion,
             "record inclusion")
    _require(record.get("status") == "PASS", "record status")
    version = record.get("version")
    _require(isinstance(version, dict), "record version")
    for key, value in expected_version.items():
        _require(version.get(key) == value, f"record version mismatch: {key}")
    for key in ("image_sha256", "simulator_sha256", "manifest_sha256",
                "input_sha256", "lock_sha256", "config_sha256"):
        _require(isinstance(version.get(key), str) and
                 HEX64_RE.fullmatch(version[key]) is not None,
                 f"record version hash: {key}")
    _require(isinstance(version.get("source_commit"), str) and
             re.fullmatch(r"[0-9a-f]{40}", version["source_commit"]) is not None,
             "record source commit")
    cycles = [sample.get("cycles") for sample in record["samples"]]
    _require(all(type(value) is int for value in cycles), "record cycle type")
    _require(record.get("min_cycles") == min(cycles), "record min")
    _require(record.get("max_cycles") == max(cycles), "record max")
    _require(record.get("median_cycles") == _median(cycles), "record median")
    if expected_cycles is not None:
        _require(cycles == expected_cycles, "record cycle samples mismatch")
    if scenario == "array_compute":
        for index, sample in enumerate(record["samples"]):
            _validate_array_sample(sample, record["batch"],
                                   f"array_compute[{index}]")
    else:
        for index, sample in enumerate(record["samples"]):
            _validate_sample(sample, scenario, record["batch"], None,
                             f"{scenario}[{index}]")
            _validate_external_summary(sample, scenario, record["batch"],
                                       f"{scenario}[{index}]")


def _run_sample(simulator: Path, sys_dir: Path, elf: Path, scenario: str,
                batch: int, sample_index: int) -> tuple[dict[str, Any],
                                                        dict[str, Any], Path]:
    name = f"run_{scenario}_{batch}_{sample_index}"
    run_dir = sys_dir / name
    if run_dir.exists():
        import shutil
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    trace_path = run_dir / TXN_LOG
    if trace_path.exists():
        trace_path.unlink()
    try:
        console, run_dir_text = check_mmio._run_system(
            simulator, sys_dir, elf, run_name=name,
            extra_args=("+npu_timing_trace",))
        check_mmio._validate_system_console(
            console, run_name=name, injected_resets=0, armed=False)
    except check_mmio.MmioTimeout as exc:
        raise TimingTimeout(str(exc)) from exc
    except check_mmio.ToolMissing as exc:
        raise TimingToolMissing(str(exc)) from exc
    except check_mmio.MmioFailure as exc:
        raise TimingFailure(str(exc)) from exc
    rd = Path(run_dir_text)
    sample = _parse_device_log(rd, scenario, batch)
    trace = _parse_trace(rd / TXN_LOG)
    _validate_sample(sample, scenario, batch, trace, name)
    sample["trace"] = {
        "session": name,
        "tb_elapsed": (_uart_marker_cycles(
            trace, "TIMING_END", last=True)[1] -
            _uart_marker_cycles(trace,
                                f"TIMING_BEGIN scenario={scenario} batch={batch}",
                                last=False)[0]),
        "reset_events": len(trace["events"]["RESET"]),
        "trap_events": len(trace["events"]["TRAP"]),
        "inhibit_events": len(trace["events"]["MCOUNTINHIBIT"]),
        "command_count": len(trace["events"]["CMD"]),
        "array_done_count": len(trace["events"]["ARRAY_DONE"]),
    }
    if scenario == "end_to_end":
        sample["tasks"] = measure_array_cycles(trace, batch, name)
    return sample, trace, rd


def _array_record(batch: int, samples: list[dict[str, Any]],
                  version: dict[str, str]) -> dict[str, Any]:
    array_samples = []
    for sample in samples:
        tasks = sample["tasks"]
        array_samples.append({
            "scenario": "array_compute",
            "batch": batch,
            "jobs": _expected_jobs(batch),
            "valid": _expected_valid(batch),
            "raw_start": tasks[0]["accept_cycle"],
            "raw_end": tasks[-1]["done_cycle"],
            "raw_delta": tasks[-1]["done_cycle"] - tasks[0]["accept_cycle"],
            "read_overhead": 0,
            "cycles": sum(task["cycles"] for task in tasks),
            "retries_start": 0,
            "retries_end": 0,
            "reset_epoch": 0,
            "inclusion": 0,
            "function_ok": True,
            "tasks": tasks,
            "trace": sample["trace"],
        })
    cycles = [sample["cycles"] for sample in array_samples]
    return {
        "schema": "v2-timing/1",
        "scenario": "array_compute",
        "batch": batch,
        "jobs": _expected_jobs(batch),
        "valid": _expected_valid(batch),
        "source": "tb_cycle",
        "unit": "cycles",
        "width": 64,
        "inclusion": 0,
        "samples": array_samples,
        "min_cycles": min(cycles),
        "median_cycles": _median(cycles),
        "max_cycles": max(cycles),
        "version": version,
        "status": "PASS",
    }


def _record(scenario: str, batch: int, samples: list[dict[str, Any]],
            version: dict[str, str]) -> dict[str, Any]:
    cycles = [sample["cycles"] for sample in samples]
    return {
        "schema": "v2-timing/1",
        "scenario": scenario,
        "batch": batch,
        "jobs": _expected_jobs(batch),
        "valid": _expected_valid(batch),
        "source": "mcycle",
        "unit": "cycles",
        "width": 64,
        "inclusion": _expected_inclusion(scenario),
        "samples": samples,
        "min_cycles": min(cycles),
        "median_cycles": _median(cycles),
        "max_cycles": max(cycles),
        "version": version,
        "status": "PASS",
    }


def check_all(build_dir: Path, package_dir: Path) -> None:
    check_layer._check_paths(build_dir, package_dir)
    prepare_build_dir(build_dir, BUILD_ROOT, TimingFailure)
    state = _deps()
    data_dir = build_dir / "data"
    check_layer._generate_data(package_dir, data_dir)
    unit_checks = _build_unit(build_dir)
    sys_dir = build_dir / "system"
    sys_dir.mkdir(parents=True, exist_ok=True)
    try:
        simulator = check_mmio._build_system(sys_dir)
    except check_mmio.MmioTimeout as exc:
        raise TimingTimeout(str(exc)) from exc
    except check_mmio.ToolMissing as exc:
        raise TimingToolMissing(str(exc)) from exc
    except check_mmio.MmioFailure as exc:
        raise TimingFailure(str(exc)) from exc

    config_text = "P16/P4/P1;TIMING_SCHEMA_VERSION=1;RV32IMC;Verilator5.032"
    source_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
        stderr=subprocess.DEVNULL).strip()
    version = {
        "image_sha256": "",
        "simulator_sha256": _sha256_file(simulator),
        "manifest_sha256": _sha256_file(package_dir / "manifest.sha256"),
        "input_sha256": _sha256_file(package_dir / "dense_1_input_p16.bin"),
        "baseline_id": gen_layer_data.BASELINE_ID,
        "lock_sha256": state.lock_sha256,
        "source_commit": source_commit,
        "config": config_text,
        "config_sha256": _sha256_bytes(config_text.encode()),
    }
    records: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        for batch in BATCHES:
            elf = _build_firmware(state, build_dir, data_dir, scenario, batch)
            if batch == 16:
                _disasm_audit(state, elf, build_dir, scenario)
            version_for_variant = dict(version)
            version_for_variant["image_sha256"] = _sha256_file(elf)
            samples = []
            for sample_index in range(SAMPLE_COUNT):
                sample, _, _ = _run_sample(
                    simulator, sys_dir, elf, scenario, batch, sample_index)
                samples.append(sample)
            record = _record(scenario, batch, samples, version_for_variant)
            _validate_record(record, version_for_variant)
            records.append(record)
            _write_record(build_dir / f"timing_{scenario}_{batch}.json", record)
            print(f"TIMING_RECORD_OK scenario={scenario} batch={batch} "
                  f"min={record['min_cycles']} median={record['median_cycles']} "
                  f"max={record['max_cycles']}")
            if scenario == "end_to_end":
                array = _array_record(batch, samples, version_for_variant)
                _validate_record(array, version_for_variant)
                records.append(array)
                _write_record(build_dir / f"timing_array_compute_{batch}.json",
                              array)
                print(f"TIMING_RECORD_OK scenario=array_compute batch={batch} "
                      f"min={array['min_cycles']} "
                      f"median={array['median_cycles']} "
                      f"max={array['max_cycles']}")
    _write_record(build_dir / "timing_records.json", {
        "schema": "v2-timing-set/1", "records": records})
    print(PASS_RE.pattern.replace("^", "").replace("$", ""))


def _build_unit(build_dir: Path) -> int:
    compiler = os.environ.get("CC", "gcc")
    binary = build_dir / "test_timing"
    argv = [
        compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
        "-DLAYER_HOST_TEST", "-DTIMING_HOST_TEST",
        "-I", str(FW_DIR), "-I", str(LAYER_DIR),
        str(ROOT / "tests" / "test_timing.c"),
        str(FW_DIR / "timing.c"),
        "-o", str(binary),
    ]
    log_path = build_dir / "unit_build.log"
    try:
        cp = run_and_log(argv, ROOT, 120.0, log_path)
    except FileNotFoundError as exc:
        raise TimingToolMissing(f"host compiler missing: {compiler}") from exc
    except subprocess.TimeoutExpired as exc:
        raise TimingTimeout("timing unit build timed out") from exc
    if cp.returncode != 0:
        raise TimingFailure(
            f"timing unit build failed ({cp.returncode}); see {log_path}")
    run_log = build_dir / "unit_run.log"
    try:
        run = run_and_log([str(binary)], ROOT, 60.0, run_log)
    except subprocess.TimeoutExpired as exc:
        raise TimingTimeout("timing unit run timed out") from exc
    if run.returncode != 0:
        raise TimingFailure(
            f"timing unit failed ({run.returncode}); see {run_log}")
    lines = [line for line in run.stdout.splitlines() if line.strip()]
    match = re.fullmatch(r"TIMING_UNIT_PASS checks=(\d+)", lines[0]) \
        if len(lines) == 1 else None
    _require(match is not None,
             f"timing unit marker must appear once: {lines!r}")
    checks = int(match.group(1))
    print(f"TIMING_UNIT_PASS checks={checks}")
    return checks


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="V2-T05-B cycle measurement gate.")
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
    except (TimingTimeout, subprocess.TimeoutExpired) as exc:
        print(f"TIMING_TIMEOUT: {exc}", file=sys.stderr)
        return 2
    except (TimingToolMissing, FileNotFoundError) as exc:
        print(f"TIMING_BLOCKED: {exc}", file=sys.stderr)
        return 3
    except TimingFailure as exc:
        print(f"TIMING_FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
