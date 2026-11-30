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
import tempfile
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
    r"reset_epoch=(\d+) inclusion=(\d+) wrap_count=(\d+) "
    r"output_hash=(\d+) output_count=(\d+) function_ok=1$")
FUNCTION_RE = re.compile(
    r"^TIMING_FUNCTION_PASS checks=(\d+) jobs=(\d+) valid=(\d+)$")
MARKER_RE = re.compile(r"^TIMING_(BEGIN|END) scenario=(software|end_to_end) "
                       r"batch=(\d+)$")
INT_RE = re.compile(r"^[0-9]+$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
# Reviewed timing_measure instruction channel, relative to its symbol start.
# These are fixed policy constants, not re-derived from the ELF under test.
MEASURE_CHANNEL = {
    "software": {
        "pre": [(0x0D2, 0xF17D), (0x0D4, 0x03499863),
                (0x0D8, 0x85CA), (0x0DA, 0x8526),
                (0x0DC, None)],
        "post": [(0x0E0, 0x84AA), (0x0E2, 0x006C),
                 (0x0E4, 0x02040513), (0x0E8, None)],
    },
    "end_to_end": {
        "pre": [(0x0D2, 0xF17D), (0x0D4, 0x03499863),
                (0x104, 0x000F4637), (0x108, 0x24060613),
                (0x10C, 0x85CA), (0x10E, 0x8526),
                (0x110, None)],
        "post": [(0x112, 0xB7F9), (0x0E0, 0x84AA),
                 (0x0E2, 0x006C), (0x0E4, 0x02040513),
                 (0x0E8, None)],
    },
}
# Fixed reviewed sampling path contracts, relative to each symbol start.
# These include the max-three-attempt retry loop and the decoder checks,
# two-word writeback and return values; they are not read from the ELF.
SAMPLING_CONTRACTS = {
    "timing_read_mcycle64": [
        (0x00, 0xC921), (0x02, 0x1101), (0x04, 0xCA26),
        (0x06, 0xC84A), (0x08, 0xCE06), (0x0A, 0xCC22),
        (0x0C, 0xC64E), (0x0E, 0x892A), (0x10, 0x84AE),
        (0x12, 0x32002473), (0x16, 0x8805), (0x18, 0x498D),
        (0x1A, 0xE80D), (0x1C, 0xB8002573), (0x20, 0xB00025F3),
        (0x24, 0xB8002673), (0x28, 0x86CA), (0x2A, 0x3F71),
        (0x2C, 0xE911), (0x2E, 0xC091), (0x30, 0xC080),
        (0x32, 0x40F2), (0x34, 0x4462), (0x36, 0x44D2),
        (0x38, 0x4942), (0x3A, 0x49B2), (0x3C, 0x6105),
        (0x3E, 0x8082), (0x40, 0x0405), (0x42, 0xFD341DE3),
        (0x46, 0xC099), (0x48, 0x4789), (0x4A, 0xC09C),
        (0x4C, 0x5579), (0x4E, 0xB7D5), (0x50, 0x557D),
        (0x52, 0x8082),
    ],
    "timing_decode_mcycle_triplet": [
        (0x00, 0x87AA), (0x02, 0x5579), (0x04, 0xC699),
        (0x06, 0x00C79663), (0x0A, 0xC28C), (0x0C, 0xC2DC),
        (0x0E, 0x4501), (0x10, 0x8082), (0x12, 0x8082),
    ],
}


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
                           expected_output_hash: int | None = None,
                           expected_cycles: list[int] | None = None, *,
                           elf: Path | None = None,
                           traces: dict[str, tuple[Path, str]] | None = None) -> None:
    """Replay caller-trusted ELF and session trace paths/hashes."""
    _validate_record(record, expected_version, expected_output_hash,
                     expected_cycles)
    _require(elf is not None and traces is not None,
             "trusted ELF and session traces required")
    image = elf.read_bytes()
    _require(_sha256_bytes(image) == expected_version["image_sha256"],
             "trusted ELF hash mismatch")
    with tempfile.TemporaryDirectory(prefix="timing_replay_") as temp:
        snapshot = Path(temp) / "timing.elf"
        snapshot.write_bytes(image)
        disasm = _disasm_audit(_deps(), snapshot, Path(temp), "public_replay")
    _sampling_contract_ok(disasm, "trusted ELF")
    _require(json.dumps(disasm, sort_keys=True) ==
             json.dumps(record["evidence"], sort_keys=True),
             "record evidence differs from trusted ELF")
    _require(set(traces) == set(record["sessions"]), "trusted trace sessions")
    scenario = record["scenario"]
    source_scenario = "end_to_end" if scenario == "array_compute" else scenario
    for sample in record["samples"]:
        session = sample["session"]
        path, digest = traces[session]
        raw = path.read_bytes()
        _require(isinstance(digest, str) and HEX64_RE.fullmatch(digest) is not None
                 and _sha256_bytes(raw) == digest, "trusted trace hash mismatch")
        trace = _parse_trace_bytes(raw)
        parsed = _parse_device_text(trace["uart_text"], source_scenario, record["batch"])
        replay = _sample_from_trace(parsed, trace, session, disasm,
                                    source_scenario, record["batch"],
                                    expected_output_hash)
        if scenario == "array_compute":
            replay = _array_record(record["batch"], [replay],
                                   expected_version, disasm)["samples"][0]
        _require(json.dumps(replay, sort_keys=True) ==
                 json.dumps(sample, sort_keys=True),
                 f"{session}: trusted trace/sample mismatch")


def _disasm_audit(state: check_ibex.DependencyState, elf: Path,
                  build_dir: Path, label: str) -> dict[str, Any]:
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

    def symbol_pc(name: str) -> int:
        match = re.search(rf"^([0-9a-f]+) <{re.escape(name)}>:",
                          text, re.MULTILINE)
        _require(match is not None, f"missing disassembly symbol {name}")
        return int(match.group(1), 16)

    def body(name: str) -> str:
        match = re.search(
            rf"^[0-9a-f]+ <{re.escape(name)}>:\n(.*?)(?=\n[0-9a-f]+ <|\Z)",
            text, re.MULTILINE | re.DOTALL)
        _require(match is not None, f"missing disassembly symbol {name}")
        return match.group(1)

    def insn_map(name: str) -> list[tuple[int, int]]:
        start = symbol_pc(name)
        result: list[tuple[int, int]] = []
        for line in body(name).splitlines():
            match = re.match(r"^\s*([0-9a-f]+):\s+([0-9a-f]+)\s+", line)
            if match:
                result.append((int(match.group(1), 16) - start,
                               int(match.group(2), 16)))
        return result

    sampling_error = None
    for name, expected in SAMPLING_CONTRACTS.items():
        if insn_map(name) != expected:
            sampling_error = f"{name} sampling path contract mismatch"
            break

    layer_entry_pcs = {
        "software": symbol_pc("layer_run_software"),
        "npu": symbol_pc("layer_run_npu"),
    }
    read = body("timing_read_mcycle64")
    _require("csrr" in read and "mcycleh" in read and "mcycle" in read and
             "mcountinhibit" in read,
             "timing_read_mcycle64 lacks CSR sequence")
    for line in read.splitlines():
        if re.search(r"\bjal\b", line):
            _require("timing_decode_mcycle_triplet" in line,
                     "timing_read_mcycle64 has an unapproved call")
        _require(re.search(r"\bjalr\b", line) is None,
                 "timing_read_mcycle64 has an unapproved indirect call")
        memory = re.search(
            r"\b(?:lw|lb|lh|lbu|lhu|sw|sb|sh)\b\s+[^,]+,(.*)", line)
        if memory:
            operand = memory.group(1).strip()
            _require("sp" in operand or "(s1)" in operand,
                     "timing_read_mcycle64 has an unapproved memory access")
    csr_pcs: list[tuple[int, int]] = []
    for line in read.splitlines():
        match = re.match(
            r"^\s*([0-9a-f]+):.*csrr\s+\w+,(mcycleh|mcycle|mcountinhibit)",
            line)
        if match:
            csr = {"mcycleh": 0xB80, "mcycle": 0xB00,
                   "mcountinhibit": 0x320}[match.group(2)]
            csr_pcs.append((int(match.group(1), 16), csr))
    _require(len(csr_pcs) >= 3, "timing_read_mcycle64 CSR PCs incomplete")
    mci_pc = next(pc for pc, csr in csr_pcs if csr == 0x320)
    measure = body("timing_measure")
    _require(measure.count("timing_read_mcycle64") >= 2,
             "timing_measure does not bracket the call with two CSR reads")
    read_call_pcs: list[int] = []
    for line in measure.splitlines():
        match = re.match(
            r"^\s*([0-9a-f]+):.*\bjal\b.*<timing_read_mcycle64>", line)
        if match:
            read_call_pcs.append(int(match.group(1), 16))
    _require(len(read_call_pcs) == 2,
             "timing_measure must contain start/end read calls")
    start_read_pc, end_read_pc = sorted(read_call_pcs)
    symbol_starts = sorted(int(pc, 16) for pc in re.findall(
        r"^([0-9a-f]+) <[^>]+>:", text, re.MULTILINE))
    measure_lo = symbol_pc("timing_measure")
    following = [pc for pc in symbol_starts if pc > measure_lo]
    _require(bool(following), "timing_measure has no following symbol")
    measure_hi = following[0]
    _require("layer_run_software" in measure and "layer_run_npu" in measure,
             "timing_measure does not call both accepted layer paths")
    direct_mci: list[int] = []
    for line in measure.splitlines():
        match = re.match(
            r"^\s*([0-9a-f]+):.*csrr\s+\w+,mcountinhibit", line)
        if match:
            pc = int(match.group(1), 16)
            csr_pcs.append((pc, 0x320))
            direct_mci.append(pc)
    _require(len(direct_mci) == 1,
             "timing_measure must contain exactly one direct mcountinhibit read")
    _require(direct_mci[0] != mci_pc,
             "direct mcountinhibit read must not alias the helper read")
    layer_pcs: dict[str, int] = {}
    for line in measure.splitlines():
        match = re.match(
            r"^\s*([0-9a-f]+):.*\bjal\b.*<layer_run_(software|npu)>", line)
        if match:
            layer_pcs[match.group(2)] = int(match.group(1), 16)
    _require(set(layer_pcs) == {"software", "npu"},
             "layer call PCs incomplete")
    for wrapper in ("measure_software_cycles", "measure_end_to_end_cycles"):
        wrap = body(wrapper)
        _require("timing_measure" in wrap,
                 f"{wrapper} does not call timing_measure")
    print(f"TIMING_DISASM_PASS variant={label} csr_reads={len(csr_pcs)} "
          f"paths=2 wrappers=2")
    csr_insns = {}
    for line in text.splitlines():
        match = re.match(r"^\s*([0-9a-f]+):\s+([0-9a-f]+)\s+", line)
        if match and int(match.group(1), 16) in {pc for pc, _ in csr_pcs}:
            csr_insns[str(int(match.group(1), 16))] = int(match.group(2), 16)
    return {"csr_pcs": csr_pcs, "csr_insns": csr_insns,
            "layer_call_pcs": layer_pcs,
            "layer_entry_pcs": layer_entry_pcs,
            "mci_pc": mci_pc, "direct_mci_pc": direct_mci[0],
            "measure_lo": measure_lo, "measure_hi": measure_hi,
            "start_read_pc": start_read_pc, "end_read_pc": end_read_pc,
            "read_entry_pc": symbol_pc("timing_read_mcycle64"),
            "sampling_contract_error": sampling_error,
            "image_sha256": _sha256_file(elf)}


def _fnv_step(hash_value: int, value: int) -> int:
    return ((hash_value ^ (value & 0xFF)) * 16777619) & 0xFFFFFFFF


def _expected_output_hash(package_dir: Path, batch: int) -> int:
    reference = json.loads((package_dir / "dense_1_reference.json").read_text(
        encoding="utf-8"))
    raw_rows = reference["output"]["raw_accum"]["rows"][:batch]
    final_bytes = (package_dir / "dense_1_output_p16.bin").read_bytes()[:batch * 16]
    hash_value = 2166136261
    index = 0
    for row in raw_rows:
        for raw in row:
            raw &= 0xFFFFFFFF
            for shift in (0, 8, 16, 24):
                hash_value = _fnv_step(hash_value, (raw >> shift) & 0xFF)
            hash_value = _fnv_step(hash_value, final_bytes[index])
            index += 1
    return hash_value


def _expected_task_ids(batch: int) -> list[int]:
    return list(range(_expected_jobs(batch)))


def _expected_inclusion(scenario: str) -> int:
    return 0x18F if scenario == "software" else 0x1FF


def _build_firmware(state: check_ibex.DependencyState, build_dir: Path,
                    data_dir: Path, scenario: str, batch: int,
                    defines: tuple[str, ...] = (),
                    label_suffix: str = "") -> Path:
    fw_dir = build_dir / "fw"
    fw_dir.mkdir(parents=True, exist_ok=True)
    label = f"{scenario}_{batch}{label_suffix}"
    elf = fw_dir / f"timing_{label}.elf"
    argv = [str(state.gcc)]
    for directory in state.b_dirs:
        argv += ["-B", str(directory)]
    argv += [str(flag) for flag in state.lock["firmware"]["gcc_flags"]]
    argv += ["-fstack-usage", "-Wstack-usage=1024"]
    argv += [f"-DTIMING_BATCH={batch}",
             f"-DTIMING_SCENARIO={SCENARIO_VALUE[scenario]}"]
    argv += list(defines)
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
    return _parse_trace_bytes(path.read_bytes())


def _parse_trace_bytes(raw: bytes) -> dict[str, Any]:
    lines = [line for line in raw.decode("utf-8").splitlines() if line.strip()]
    _require(bool(lines), "timing trace empty")
    _require(lines[0] == "HEADER schema=v2-timing-trace/1",
             f"bad timing header: {lines[0]!r}")
    events = {"CMD": [], "ARRAY_DONE": [], "UART": [], "RESET": [],
              "TRAP": [], "MCOUNTINHIBIT": [], "CSR": [], "CALL": [],
              "RET": [], "INSN": []}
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


def _event_hex(event: dict[str, str], key: str) -> int:
    _require(key in event and re.fullmatch(r"[0-9a-fA-F]{1,8}",
                                          event[key]) is not None,
             f"missing/invalid hex {key}: {event!r}")
    return int(event[key], 16)


def _csr_events(trace: dict[str, Any]) -> list[dict[str, int]]:
    result = []
    for event in trace["events"]["CSR"]:
        insn = _event_hex(event, "insn")
        csr = (insn >> 20) & 0xFFF
        if csr not in (0xB00, 0xB80, 0x320):
            continue
        result.append({
            "pc": _event_hex(event, "pc"),
            "csr": csr,
            "rd": _event_hex(event, "rd"),
            "cycle": _event_int(event, "cycle"),
            "insn": insn,
        })
    return result


def _csr_groups(events: list[dict[str, int]],
                expected_csr_pcs: list[tuple[int, int]],
                mci_pc: int, expected_groups: int = 8,
                require_tail: bool = True) -> list[dict[str, int]]:
    allowed = {(pc, csr) for pc, csr in expected_csr_pcs}
    direct_pcs = {pc for pc, csr in allowed
                  if csr == 0x320 and pc != mci_pc}
    _require(not require_tail or bool(direct_pcs),
             "CSR evidence lacks a direct mcountinhibit PC")
    for event in events:
        if event["csr"] == 0x320:
            _require(event["rd"] == 0, "mcountinhibit is not zero")
        _require((event["pc"], event["csr"]) in allowed,
                 f"CSR read at unapproved PC/CSR: {event!r}")
    groups: list[dict[str, int]] = []
    index = 0
    while len(groups) < expected_groups:
        _require(index < len(events),
                 f"missing mcycle read group {len(groups)}")
        head = events[index]
        _require(head["csr"] == 0x320 and head["pc"] == mci_pc,
                 f"CSR group {len(groups)} does not start with mcountinhibit")
        index += 1
        timestamp = None
        retries = 0
        while True:
            _require(index + 2 < len(events),
                     f"CSR group {len(groups)} has an incomplete attempt")
            h0 = events[index]
            lo = events[index + 1]
            h1 = events[index + 2]
            _require(h0["csr"] == 0xB80 and lo["csr"] == 0xB00 and
                     h1["csr"] == 0xB80,
                     "CSR attempt is not mcycleh,mcycle,mcycleh")
            index += 3
            if h0["rd"] == h1["rd"]:
                timestamp = (h1["rd"] << 32) | lo["rd"]
                break
            retries += 1
            _require(retries <= 2, "CSR retry exhausted in trace")
        groups.append({"timestamp": timestamp, "retries": retries,
                       "cycle": h0["cycle"]})
    if require_tail:
        _require(index == len(events) - 1,
                 "unexpected CSR events after final mcycle group")
        tail = events[index]
        _require(tail["csr"] == 0x320 and tail["pc"] in direct_pcs,
                 "missing post-call mcountinhibit read")
        _require(tail["cycle"] > groups[-1]["cycle"],
                 "post-call mcountinhibit read is out of order")
    else:
        _require(index == len(events),
                 "unexpected CSR events after final mcycle group")
    return groups


def _call_events(trace: dict[str, Any]) -> list[dict[str, int]]:
    result = []
    for event in trace["events"]["CALL"]:
        result.append({"pc": _event_hex(event, "pc"),
                       "insn": _event_hex(event, "insn"),
                       "rd": _event_hex(event, "rd"),
                       "target": _event_hex(event, "target"),
                       "cycle": _event_int(event, "cycle")})
    return result


def _ret_events(trace: dict[str, Any]) -> list[dict[str, int]]:
    result = []
    for event in trace["events"]["RET"]:
        result.append({"pc": _event_hex(event, "pc"),
                       "insn": _event_hex(event, "insn"),
                       "target": _event_hex(event, "target"),
                       "cycle": _event_int(event, "cycle")})
    return result


def _uart_events(trace: dict[str, Any]) -> list[dict[str, int]]:
    return [{"cycle": cycle, "value": value}
            for cycle, value in zip(trace["uart_cycles"],
                                    trace["uart_chars"])]


def _insn_events(trace: dict[str, Any]) -> list[dict[str, int]]:
    result = []
    for event in trace["events"]["INSN"]:
        result.append({"pc": _event_hex(event, "pc"),
                       "insn": _event_hex(event, "insn"),
                       "cycle": _event_int(event, "cycle")})
    return result


def _layer_call_events(trace: dict[str, Any],
                       disasm: dict[str, Any]) -> list[dict[str, int]]:
    approved = set(disasm["layer_entry_pcs"].values())
    return [event for event in _call_events(trace)
            if event["target"] in approved]


def _validate_csr_events(events: Any, where: str) -> list[dict[str, int]]:
    _require(isinstance(events, list) and bool(events),
             f"{where}: missing CSR event evidence")
    result = []
    for event in events:
        _require(isinstance(event, dict), f"{where}: CSR event not an object")
        for key in ("pc", "csr", "rd", "cycle", "insn"):
            _require(type(event.get(key)) is int and event[key] >= 0,
                     f"{where}: CSR event {key} not int")
        _require(event["pc"] < (1 << 32) and event["rd"] < (1 << 32) and
                 event["insn"] < (1 << 32) and event["cycle"] < (1 << 64),
                 f"{where}: CSR event out of range")
        _require(event["csr"] in (0xB00, 0xB80, 0x320),
                 f"{where}: CSR event unknown CSR")
        _require((event["insn"] & 0x7F) == 0x73 and
                 ((event["insn"] >> 20) & 0xFFF) == event["csr"],
                 f"{where}: CSR event instruction mismatch")
        _require(((event["insn"] >> 12) & 7) == 2 and
                 ((event["insn"] >> 15) & 31) == 0 and
                 ((event["insn"] >> 7) & 31) != 0,
                 f"{where}: CSR instruction is not a pure read")
        _require(not result or event["cycle"] > result[-1]["cycle"],
                 f"{where}: CSR event cycle order")
        result.append(dict(event))
    return result


def _is_call_insn(insn: int) -> bool:
    if (insn & 0x7F) in (0x6F, 0x67):
        return True
    return ((insn & 0x3) == 0x1 and
            ((insn >> 13) & 0x7) in (0x1, 0x4))


def _insn_length(insn: int) -> int:
    return 2 if (insn & 0x3) != 0x3 else 4


def _is_return_insn(insn: int) -> bool:
    if (insn & 0x7F) == 0x67:
        return ((insn >> 7) & 0x1F) == 0
    return ((insn & 0x3) == 0x2 and
            ((insn >> 13) & 0x7) == 0x4 and
            ((insn >> 12) & 0x1) == 0 and
            ((insn >> 2) & 0x1F) == 0)


def _validate_call_events(events: Any, where: str) -> list[dict[str, int]]:
    _require(isinstance(events, list) and bool(events),
             f"{where}: missing call event evidence")
    result = []
    for event in events:
        _require(isinstance(event, dict), f"{where}: call event not an object")
        for key in ("pc", "insn", "rd", "target", "cycle"):
            _require(type(event.get(key)) is int and event[key] >= 0,
                     f"{where}: call event {key} not int")
        _require(event["pc"] < (1 << 32) and event["insn"] < (1 << 32) and
                 event["rd"] < (1 << 32) and event["target"] < (1 << 32) and
                 event["cycle"] < (1 << 64),
                 f"{where}: call event out of range")
        _require(_is_call_insn(event["insn"]),
                 f"{where}: call event instruction")
        result.append(dict(event))
    return result


def _validate_return_events(events: Any, where: str) -> list[dict[str, int]]:
    _require(isinstance(events, list),
             f"{where}: return event evidence")
    result = []
    for event in events:
        _require(isinstance(event, dict), f"{where}: return event not an object")
        for key in ("pc", "insn", "target", "cycle"):
            _require(type(event.get(key)) is int and event[key] >= 0,
                     f"{where}: return event {key} not int")
        _require(event["pc"] < (1 << 32) and event["insn"] < (1 << 32) and
                 event["target"] < (1 << 32) and event["cycle"] < (1 << 64),
                 f"{where}: return event out of range")
        _require(_is_return_insn(event["insn"]),
                 f"{where}: return event instruction")
        result.append(dict(event))
    return result


def _validate_uart_events(events: Any, where: str) -> list[dict[str, int]]:
    _require(isinstance(events, list), f"{where}: missing UART evidence")
    result = []
    for event in events:
        _require(isinstance(event, dict), f"{where}: UART event not an object")
        for key in ("cycle", "value"):
            _require(type(event.get(key)) is int and event[key] >= 0,
                     f"{where}: UART event {key} not int")
        _require(event["cycle"] < (1 << 64) and event["value"] < 256,
                 f"{where}: UART event out of range")
        result.append(dict(event))
    return result


def _validate_insn_events(events: Any, where: str) -> list[dict[str, int]]:
    _require(isinstance(events, list), f"{where}: missing instruction evidence")
    result = []
    for event in events:
        _require(isinstance(event, dict),
                 f"{where}: instruction event not an object")
        for key in ("pc", "insn", "cycle"):
            _require(type(event.get(key)) is int and event[key] >= 0,
                     f"{where}: instruction event {key} not int")
        _require(event["pc"] < (1 << 32) and event["insn"] < (1 << 32) and
                 event["cycle"] < (1 << 64),
                 f"{where}: instruction event out of range")
        result.append(dict(event))
    return result


def _validate_channel_events(events: Any, where: str) -> list[dict[str, int]]:
    _require(isinstance(events, list) and bool(events),
             f"{where}: missing channel evidence")
    result = []
    for event in events:
        _require(isinstance(event, dict),
                 f"{where}: channel event not an object")
        _require(event.get("window") in ("pre", "post"),
                 f"{where}: channel window")
        for key in ("pc", "insn", "cycle"):
            _require(type(event.get(key)) is int and event[key] >= 0,
                     f"{where}: channel event {key} not int")
        _require(event["pc"] < (1 << 32) and event["insn"] < (1 << 32) and
                 event["cycle"] < (1 << 64),
                 f"{where}: channel event out of range")
        result.append(dict(event))
    return result


def _read_call_events(trace: dict[str, Any],
                      evidence: dict[str, Any]) -> tuple[dict[str, int],
                                                         dict[str, int]]:
    calls = _call_events(trace)
    read_pc = evidence["read_entry_pc"]
    starts = [event for event in calls
              if event["pc"] == evidence["start_read_pc"] and
              event["target"] == read_pc]
    ends = [event for event in calls
            if event["pc"] == evidence["end_read_pc"] and
            event["target"] == read_pc]
    _require(len(starts) == 1 and len(ends) == 1,
             "timing read call evidence count")
    return starts[0], ends[0]


def _extract_channel(insns: list[dict[str, int]],
                     start_call: dict[str, int],
                     end_call: dict[str, int],
                     call: dict[str, int],
                     ret: dict[str, int]) -> list[dict[str, Any]]:
    pre = [{"window": "pre", **event} for event in insns
           if start_call["cycle"] < event["cycle"] <= call["cycle"]]
    post = [{"window": "post", **event} for event in insns
            if ret["cycle"] < event["cycle"] <= end_call["cycle"]]
    return pre + post


def _normalized_word(insn: int) -> int:
    return insn & 0xFFFF if _insn_length(insn) == 2 else insn


def _verify_channel(channel_events: Any, evidence: dict[str, Any],
                    scenario: str, call: dict[str, int],
                    ret: dict[str, int], start_cycle: int,
                    end_cycle: int, where: str) -> None:
    events = _validate_channel_events(channel_events, where)
    expected = MEASURE_CHANNEL[scenario]
    measure_lo = evidence["measure_lo"]
    pre = [event for event in events if event["window"] == "pre"]
    post = [event for event in events if event["window"] == "post"]
    actual_pre = [(event["pc"] - measure_lo,
                   _normalized_word(event["insn"])) for event in pre]
    actual_post = [(event["pc"] - measure_lo,
                    _normalized_word(event["insn"])) for event in post]

    def channel_match(actual: list[tuple[int, int]],
                      wanted: list[tuple[int, int | None]]) -> bool:
        if len(actual) != len(wanted):
            return False
        for (actual_off, actual_word), (want_off, want_word) in zip(
                actual, wanted):
            if actual_off != want_off:
                return False
            if want_word is None:
                if not _is_call_insn(actual_word):
                    return False
            elif actual_word != want_word:
                return False
        return True

    _require(channel_match(actual_pre, expected["pre"]),
             f"{where}: pre-call instruction channel mismatch")
    _require(channel_match(actual_post, expected["post"]),
             f"{where}: post-return instruction channel mismatch")
    _require(pre and pre[-1]["pc"] == call["pc"],
             f"{where}: pre-call channel does not end at layer call")
    _require(post and post[-1]["pc"] == evidence["end_read_pc"],
             f"{where}: post-return channel does not end at end read")
    _require(pre[0]["cycle"] > start_cycle,
             f"{where}: pre-call channel starts before start read")
    _require(pre[-1]["cycle"] <= call["cycle"],
             f"{where}: pre-call channel extends past layer call")
    _require(post[0]["cycle"] > ret["cycle"],
             f"{where}: post-return channel starts before return")
    _require(post[-1]["cycle"] <= end_cycle,
             f"{where}: post-return channel extends past end read")


def _sampling_contract_ok(evidence: Any, where: str) -> None:
    _require(isinstance(evidence, dict), f"{where}: missing disassembly evidence")
    _require("sampling_contract_error" in evidence,
             f"{where}: missing sampling contract result")
    value = evidence["sampling_contract_error"]
    if value is None:
        return
    _require(isinstance(value, str) and bool(value),
             f"{where}: invalid sampling contract result type")
    raise TimingFailure(f"{where}: {value}")


def _evidence_parts(evidence: Any, version: Any,
                    where: str) -> tuple[list[tuple[int, int]], int, int,
                                          dict[str, int], dict[str, int]]:
    _require(isinstance(evidence, dict), f"{where}: missing disassembly evidence")
    raw_pairs = evidence.get("csr_pcs")
    _require(isinstance(raw_pairs, list) and len(raw_pairs) >= 3,
             f"{where}: CSR PC evidence")
    pairs: list[tuple[int, int]] = []
    for item in raw_pairs:
        _require(isinstance(item, (list, tuple)) and len(item) == 2,
                 f"{where}: CSR PC pair")
        pc, csr = item
        _require(type(pc) is int and type(csr) is int and
                 0 <= pc < (1 << 32) and csr in (0xB00, 0xB80, 0x320),
                 f"{where}: CSR PC pair value")
        pairs.append((pc, csr))
    _require(len(set(pairs)) == len(pairs), f"{where}: duplicate CSR PC pair")
    mci_pc = evidence.get("mci_pc")
    _require(type(mci_pc) is int and (mci_pc, 0x320) in pairs,
             f"{where}: helper mcountinhibit PC")
    direct = sorted({pc for pc, csr in pairs
                     if csr == 0x320 and pc != mci_pc})
    _require(len(direct) == 1 and evidence.get("direct_mci_pc") == direct[0],
             f"{where}: direct mcountinhibit PC")
    calls = evidence.get("layer_call_pcs")
    _require(isinstance(calls, dict) and
             set(calls) == {"software", "npu"} and
             all(type(value) is int and 0 <= value < (1 << 32)
                 for value in calls.values()),
             f"{where}: layer call PCs")
    entries = evidence.get("layer_entry_pcs")
    _require(isinstance(entries, dict) and
             set(entries) == {"software", "npu"} and
             all(type(value) is int and 0 <= value < (1 << 32)
                 for value in entries.values()),
             f"{where}: layer entry PCs")
    measure_lo = evidence.get("measure_lo")
    measure_hi = evidence.get("measure_hi")
    start_read_pc = evidence.get("start_read_pc")
    end_read_pc = evidence.get("end_read_pc")
    read_entry_pc = evidence.get("read_entry_pc")
    _require(type(measure_lo) is int and type(measure_hi) is int and
             type(start_read_pc) is int and type(end_read_pc) is int and
             type(read_entry_pc) is int and
             0 <= measure_lo < measure_hi < (1 << 32) and
             measure_lo <= start_read_pc < end_read_pc < measure_hi and
             0 <= read_entry_pc < (1 << 32),
             f"{where}: measure instruction range")
    _require(isinstance(version, dict) and
             evidence.get("image_sha256") == version.get("image_sha256"),
             f"{where}: evidence/ELF hash mismatch")
    return pairs, mci_pc, direct[0], calls, entries


def _verify_csr_evidence(sample: dict[str, Any],
                         csr_events: list[dict[str, int]],
                         call_events: list[dict[str, int]],
                         return_events: list[dict[str, int]],
                         uart_events: list[dict[str, int]],
                         evidence: Any, scenario: str, version: Any,
                         where: str) -> tuple[dict[str, int], dict[str, int]]:
    pairs, mci_pc, direct_pc, layer_pcs, entry_pcs = _evidence_parts(
        evidence, version, where)
    words = evidence.get("csr_insns")
    _require(isinstance(words, dict) and set(words) == {str(pc) for pc, _ in pairs},
             f"{where}: missing approved CSR instructions")
    for event in csr_events:
        _require(str(event["pc"]) in words,
                 f"{where}: CSR read at unapproved PC")
        _require(type(words[str(event["pc"])]) is int and
                 words[str(event["pc"])] == event["insn"],
                 f"{where}: CSR instruction differs from ELF")
    groups = _csr_groups(csr_events, pairs, mci_pc)
    observed = {(event["pc"], event["csr"]) for event in csr_events}
    _require(observed == set(pairs),
             f"{where}: unreachable or unobserved CSR read PC")
    _require(len(groups) == 8,
             f"{where}: expected 8 mcycle read groups, got {len(groups)}")
    overhead = [groups[i + 1]["timestamp"] - groups[i]["timestamp"]
                for i in (0, 2, 4)]
    _require(overhead == sample["overhead_samples"],
             f"{where}: calibration evidence mismatch {overhead!r}")
    _require(groups[6]["timestamp"] == sample["raw_start"] and
             groups[7]["timestamp"] == sample["raw_end"],
             f"{where}: start/end evidence mismatch")
    _require(groups[6]["retries"] == sample["retries_start"] and
             groups[7]["retries"] == sample["retries_end"],
             f"{where}: retry evidence mismatch")
    for first, second in ((0, 1), (2, 3), (4, 5), (6, 7)):
        start = groups[first]["cycle"]
        end = groups[second]["cycle"]
        _require(not any(start < event["cycle"] < end
                         for event in uart_events),
                 f"{where}: UART inside sampling interval {first}/{second}")
    layer_key = "software" if scenario == "software" else "npu"
    _require(len(call_events) == 1 and
             call_events[0]["pc"] == layer_pcs[layer_key] and
             call_events[0]["target"] == entry_pcs[layer_key],
             f"{where}: layer call evidence count/PC/entry")
    call = call_events[0]
    _require(call["rd"] == call["pc"] + _insn_length(call["insn"]),
             f"{where}: layer call return address mismatch")
    returns = [event for event in return_events
               if event["target"] == call["rd"]]
    _require(len(returns) == 1,
             f"{where}: layer return evidence count")
    _require(groups[6]["cycle"] < call["cycle"] < returns[0]["cycle"] <
             groups[7]["cycle"],
             f"{where}: complete layer call not between start/end reads")
    _require(csr_events[-1]["pc"] == direct_pc and
             csr_events[-1]["cycle"] > groups[7]["cycle"],
             f"{where}: post-call mcountinhibit evidence")
    return call, returns[0]


def _check_csr_evidence(sample: dict[str, Any], trace: dict[str, Any],
                        disasm: dict[str, Any], scenario: str,
                        where: str) -> list[dict[str, Any]]:
    csr_events = _validate_csr_events(_csr_events(trace), where)
    call_events = _validate_call_events(
        _layer_call_events(trace, disasm), where)
    return_events = _validate_return_events(_ret_events(trace), where)
    uart_events = _validate_uart_events(_uart_events(trace), where)
    call, ret = _verify_csr_evidence(
        sample, csr_events, call_events, return_events, uart_events,
        disasm, scenario, disasm, where)
    _sampling_contract_ok(disasm, where)
    start_call, end_call = _read_call_events(trace, disasm)
    insns = _validate_insn_events(_insn_events(trace), where)
    channel = _extract_channel(insns, start_call, end_call, call, ret)
    _verify_channel(channel, disasm, scenario, call, ret,
                    start_call["cycle"], end_call["cycle"], where)
    _require(not trace["events"]["RESET"], f"{where}: RESET observed")
    _require(not trace["events"]["TRAP"], f"{where}: TRAP observed")
    return channel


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
    return _parse_device_text(path.read_text(encoding="utf-8"), scenario, batch)


def _parse_device_text(text: str, scenario: str, batch: int) -> dict[str, Any]:
    lines = [line for line in text.replace("\r", "\n").splitlines() if line.strip()]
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
    begin = f"TIMING_BEGIN scenario={scenario} batch={batch}"
    _require(sum(1 for line in lines if line == begin) == 1,
             "timing begin marker count")
    _require(sum(1 for line in lines if line == "TIMING_END") == 1,
             "timing end marker count")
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
        "wrap_count": int(sample.group(18)),
        "output_hash": int(sample.group(19)),
        "output_count": int(sample.group(20)),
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
                     where: str,
                     expected_output_hash: int | None = None) -> None:
    _require(sample.get("scenario") == scenario and
             type(sample.get("batch")) is int and sample["batch"] == batch,
             f"{where}: scenario/batch mismatch")
    _require(type(sample.get("jobs")) is int and
             sample["jobs"] == _expected_jobs(batch) and
             type(sample.get("valid")) is int and
             sample["valid"] == _expected_valid(batch),
             f"{where}: jobs/valid mismatch")
    for key in ("raw_start", "raw_end", "raw_delta", "read_overhead", "cycles",
                "retries_start", "retries_end", "reset_epoch", "inclusion",
                "wrap_count", "output_hash", "output_count",
                "start_read_cycle", "end_read_cycle"):
        _require(key in sample, f"{where}: missing {key}")
        _require(type(sample[key]) is int, f"{where}: {key} not int")
        _require(sample[key] >= 0, f"{where}: negative {key}")
    _require(sample["start_read_cycle"] < sample["end_read_cycle"],
             f"{where}: read cycle order")
    for key in ("raw_start", "raw_end", "raw_delta", "read_overhead", "cycles"):
        _require(sample[key] < (1 << 64), f"{where}: {key} exceeds uint64")
    _require(sample["raw_end"] >= sample["raw_start"],
             f"{where}: end before start")
    _require(sample["raw_delta"] == sample["raw_end"] - sample["raw_start"],
             f"{where}: raw_delta mismatch")
    _require(sample["cycles"] == sample["raw_delta"] - sample["read_overhead"],
             f"{where}: cycles/overhead mismatch")
    samples = sample.get("overhead_samples")
    _require(isinstance(samples, list) and len(samples) == 3 and
             all(type(value) is int and 0 <= value < (1 << 64)
                 for value in samples),
             f"{where}: overhead calibration samples")
    _require(sorted(samples)[1] == sample["read_overhead"],
             f"{where}: overhead median mismatch")
    _require(sample["cycles"] > 0, f"{where}: zero cycles")
    _require(sample["retries_start"] <= 2 and sample["retries_end"] <= 2,
             f"{where}: counter retry overflow")
    _require(sample["reset_epoch"] == 0, f"{where}: unexpected reset epoch")
    _require(sample["wrap_count"] == 0, f"{where}: unexpected counter wrap")
    _require(sample["inclusion"] == _expected_inclusion(scenario),
             f"{where}: inclusion mask mismatch")
    _require(sample["output_hash"] < (1 << 32),
             f"{where}: output hash range")
    _require(sample["output_count"] == batch * 16,
             f"{where}: output count")
    if expected_output_hash is not None:
        _require(sample["output_hash"] == expected_output_hash,
                 f"{where}: output hash/reference mismatch")
    _require(sample.get("function_ok") is True, f"{where}: function not OK")
    if trace is None:
        return
    _require_no_reset_trap(trace, where)
    _require_inhibit_zero(trace, where)
    # The UART interval is diagnostic only. Endpoint correctness is bound to
    # the per-sample CSR events, not to this coarse interval.
    _uart_marker_cycles(trace, f"TIMING_BEGIN scenario={scenario} "
                               f"batch={batch}", last=False)
    _uart_marker_cycles(trace, "TIMING_END", last=True)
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
    for key in ("reset_events", "trap_events", "inhibit_events",
                "command_count", "array_done_count", "tb_elapsed"):
        _require(type(summary.get(key)) is int and
                 0 <= summary[key] < (1 << 64), f"{where}: trace {key} not uint64")
    _require(summary.get("reset_events") == 0 and
             summary.get("trap_events") == 0 and
             type(summary.get("inhibit_events")) is int and
             summary["inhibit_events"] >= 1,
             f"{where}: reset/trap/inhibit evidence")
    _require(type(summary.get("tb_elapsed")) is int and
             summary["tb_elapsed"] >= 0,
             f"{where}: external TB diagnostic interval")
    if scenario == "software":
        _require(summary.get("command_count") == 0 and
                 summary.get("array_done_count") == 0,
                 f"{where}: software external NPU events")
    else:
        _require(summary.get("command_count") == _expected_jobs(batch) and
                 summary.get("array_done_count") == _expected_jobs(batch),
                 f"{where}: end-to-end external count")


def _validate_array_sample(sample: dict[str, Any], batch: int,
                           where: str,
                           expected_output_hash: int | None = None) -> None:
    _require(sample.get("scenario") == "array_compute" and
             type(sample.get("batch")) is int and sample["batch"] == batch,
             f"{where}: scenario/batch")
    _require(type(sample.get("jobs")) is int and
             sample["jobs"] == _expected_jobs(batch) and
             type(sample.get("valid")) is int and
             sample["valid"] == _expected_valid(batch),
             f"{where}: jobs/valid")
    for key in ("raw_start", "raw_end", "raw_delta", "read_overhead", "cycles",
                "retries_start", "retries_end", "reset_epoch", "inclusion",
                "wrap_count", "output_hash", "output_count"):
        _require(key in sample, f"{where}: missing {key}")
        _require(type(sample[key]) is int, f"{where}: {key} not int")
        _require(sample[key] >= 0, f"{where}: negative {key}")
    _require(sample["read_overhead"] == 0 and sample["retries_start"] == 0 and
             sample["retries_end"] == 0 and sample["reset_epoch"] == 0 and
             sample["inclusion"] == 0 and sample["wrap_count"] == 0,
             f"{where}: array scalar fields")
    _require(sample["raw_start"] < (1 << 64) and
             sample["raw_end"] < (1 << 64) and
             sample["cycles"] < (1 << 64), f"{where}: array uint64 range")
    tasks = sample.get("tasks")
    _require(isinstance(tasks, list) and
             len(tasks) == _expected_jobs(batch), f"{where}: task list")
    expected_ids = _expected_task_ids(batch)
    for index, task in enumerate(tasks):
        _require(isinstance(task, dict), f"{where}: task {index} not object")
        _require(type(task.get("seq")) is int and
                 task["seq"] == index, f"{where}: task seq at {index}")
        _require(type(task.get("task_id")) is int and
                 0 <= task["task_id"] < (1 << 32) and
                 task["task_id"] == expected_ids[index],
                 f"{where}: task id at {index}")
        for key in ("accept_cycle", "done_cycle", "cycles"):
            _require(key in task, f"{where}: task {index} missing {key}")
            _require(type(task[key]) is int and task[key] >= 0,
                     f"{where}: task {key}")
            _require(task[key] < (1 << 64),
                     f"{where}: task {key} exceeds uint64")
        _require(task["done_cycle"] > task["accept_cycle"],
                 f"{where}: task order")
        _require(task["cycles"] == task["done_cycle"] - task["accept_cycle"],
                 f"{where}: task cycles")
        if index != 0:
            _require(task["accept_cycle"] > tasks[index - 1]["done_cycle"],
                     f"{where}: task time order at {index}")
    _require(sample["cycles"] == sum(task["cycles"] for task in tasks),
             f"{where}: array sum")
    _require(sample["raw_start"] == tasks[0]["accept_cycle"] and
             sample["raw_end"] == tasks[-1]["done_cycle"],
             f"{where}: array span")
    _require(sample["raw_delta"] == sample["raw_end"] - sample["raw_start"],
             f"{where}: array raw delta")
    _require(sample.get("function_ok") is True, f"{where}: function not OK")
    _require(sample["output_hash"] < (1 << 32),
             f"{where}: output hash range")
    _require(sample.get("output_count") == batch * 16, f"{where}: output count")
    if expected_output_hash is not None:
        _require(sample.get("output_hash") == expected_output_hash,
                 f"{where}: output hash/reference mismatch")
    summary = sample.get("trace")
    _require(isinstance(summary, dict), f"{where}: missing external summary")
    _require(isinstance(summary.get("session"), str) and
             summary["session"] == sample["session"],
             f"{where}: array trace/session binding")
    for key in ("reset_events", "trap_events", "inhibit_events",
                "command_count", "array_done_count", "tb_elapsed"):
        _require(type(summary.get(key)) is int and
                 0 <= summary[key] < (1 << 64), f"{where}: trace {key} not uint64")
    _require(summary.get("reset_events") == 0 and
             summary.get("trap_events") == 0 and
             type(summary.get("inhibit_events")) is int and
             summary["inhibit_events"] >= 1,
             f"{where}: array reset/trap/inhibit evidence")
    _require(summary.get("command_count") == _expected_jobs(batch) and
             summary.get("array_done_count") == _expected_jobs(batch),
             f"{where}: array external counts")
    _require(type(summary.get("tb_elapsed")) is int and
             summary["tb_elapsed"] >= 0,
             f"{where}: array external diagnostic interval")


def _validate_record(record: dict[str, Any], expected_version: dict[str, str],
                     expected_output_hash: int | None = None,
                     expected_cycles: list[int] | None = None) -> None:
    _require(record.get("schema") == "v2-timing/1", "record schema")
    _require(record.get("scenario") in (*SCENARIOS, "array_compute"),
             "record scenario")
    _require(type(record.get("batch")) is int and record["batch"] in BATCHES,
             "record batch")
    scenario = record["scenario"]
    source = "tb_cycle" if scenario == "array_compute" else "mcycle"
    _require(record.get("source") == source and
             record.get("unit") == "cycles" and
             type(record.get("width")) is int and record["width"] == 64,
             "record source/unit/width")
    _require(type(record.get("samples")) is list and
             len(record["samples"]) >= SAMPLE_COUNT and
             all(isinstance(sample, dict) for sample in record["samples"]),
             "record sample count")
    _require(type(record.get("jobs")) is int and
             record.get("jobs") == _expected_jobs(record["batch"]) and
             type(record.get("valid")) is int and
             record.get("valid") == _expected_valid(record["batch"]),
             "record jobs/valid")
    sessions = record.get("sessions")
    _require(isinstance(sessions, list) and
             len(sessions) == len(record["samples"]) and
             all(isinstance(value, str) and value for value in sessions),
             "record sessions")
    _require(len(set(sessions)) == len(sessions),
             "record session uniqueness")
    _require(sessions == [sample.get("session")
                          for sample in record["samples"]],
             "record session/sample binding")
    evidence = record.get("evidence")
    version = record.get("version")
    _require(isinstance(version, dict), "record version")
    _evidence_parts(evidence, version, "record")
    _sampling_contract_ok(evidence, "record")
    expected_inclusion = 0 if scenario == "array_compute" else \
        _expected_inclusion(scenario)
    _require(type(record.get("inclusion")) is int and
             record.get("inclusion") == expected_inclusion,
             "record inclusion")
    _require(record.get("status") == "PASS", "record status")
    _require(type(expected_output_hash) is int and
             0 <= expected_output_hash < (1 << 32),
             "record output reference hash required")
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
    _require(type(record.get("min_cycles")) is int and
             record.get("min_cycles") == min(cycles), "record min")
    _require(type(record.get("max_cycles")) is int and
             record.get("max_cycles") == max(cycles), "record max")
    _require(type(record.get("median_cycles")) is int and
             record.get("median_cycles") == _median(cycles), "record median")
    if expected_cycles is not None:
        _require(cycles == expected_cycles, "record cycle samples mismatch")
    if scenario == "array_compute":
        for index, sample in enumerate(record["samples"]):
            _require(sample.get("session") == sessions[index],
                     f"array_compute[{index}]: session binding")
            _validate_array_sample(sample, record["batch"],
                                   f"array_compute[{index}]",
                                   expected_output_hash)
    else:
        for index, sample in enumerate(record["samples"]):
            where = f"{scenario}[{index}]"
            _require(isinstance(sample.get("session"), str) and
                     sample["session"] == sessions[index],
                     f"{where}: session binding")
            _validate_sample(sample, scenario, record["batch"], None,
                             where, expected_output_hash)
            csr_events = _validate_csr_events(
                sample.get("csr_events"), where)
            call_events = _validate_call_events(
                sample.get("call_events"), where)
            return_events = _validate_return_events(
                sample.get("return_events"), where)
            uart_events = _validate_uart_events(
                sample.get("uart_events"), where)
            _require(len(return_events) == 1,
                     f"{where}: return event record count")
            call, ret = _verify_csr_evidence(
                sample, csr_events, call_events, return_events, uart_events,
                evidence, scenario, version, where)
            channel = _validate_channel_events(
                sample.get("channel_events"), where)
            _verify_channel(channel, evidence, scenario, call, ret,
                            sample["start_read_cycle"],
                            sample["end_read_cycle"], where)
            summary = sample.get("trace")
            _require(isinstance(summary, dict) and
                     summary.get("session") == sample["session"],
                     f"{where}: external session binding")
            _validate_external_summary(sample, scenario, record["batch"],
                                       where)


def _run_sample(simulator: Path, sys_dir: Path, elf: Path, scenario: str,
                batch: int, sample_index: int, disasm: dict[str, Any],
                expected_output_hash: int) -> tuple[dict[str, Any],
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
            extra_args=("+npu_timing_trace",
                        f"+npu_timing_insn_lo={disasm['measure_lo']:08x}",
                        f"+npu_timing_insn_hi={disasm['measure_hi']:08x}"))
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
    sample = _sample_from_trace(sample, trace, name, disasm, scenario, batch,
                                expected_output_hash)
    return sample, trace, rd


def _sample_from_trace(sample: dict[str, Any], trace: dict[str, Any],
                       session: str, disasm: dict[str, Any], scenario: str,
                       batch: int, expected_output_hash: int) -> dict[str, Any]:
    sample["csr_events"] = _validate_csr_events(_csr_events(trace), session)
    calls = _validate_call_events(_layer_call_events(trace, disasm), session)
    returns = _validate_return_events(_ret_events(trace), session)
    sample["call_events"] = calls
    sample["return_events"] = [
        event for event in returns
        if len(calls) == 1 and event["target"] == calls[0]["rd"]]
    sample["uart_events"] = _validate_uart_events(_uart_events(trace), session)
    start_call, end_call = _read_call_events(trace, disasm)
    sample["start_read_cycle"] = start_call["cycle"]
    sample["end_read_cycle"] = end_call["cycle"]
    sample["session"] = session
    _validate_sample(sample, scenario, batch, trace, session,
                     expected_output_hash)
    sample["channel_events"] = _check_csr_evidence(
        sample, trace, disasm, scenario, session)
    sample["trace"] = {
        "session": session,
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
        sample["tasks"] = measure_array_cycles(trace, batch, session)
    return sample


def _run_evidence_negative(simulator: Path, sys_dir: Path, elf: Path,
                           disasm: dict[str, Any], scenario: str, batch: int,
                           expected_hash: int, expected_reason: str,
                           name: str) -> None:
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
            extra_args=("+npu_timing_trace",
                        f"+npu_timing_insn_lo={disasm['measure_lo']:08x}",
                        f"+npu_timing_insn_hi={disasm['measure_hi']:08x}"))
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
    sample["csr_events"] = _validate_csr_events(_csr_events(trace), name)
    sample["call_events"] = _validate_call_events(
        _layer_call_events(trace, disasm), name)
    start_call, end_call = _read_call_events(trace, disasm)
    sample["start_read_cycle"] = start_call["cycle"]
    sample["end_read_cycle"] = end_call["cycle"]
    sample["session"] = name
    _validate_sample(sample, scenario, batch, trace, name, expected_hash)
    try:
        _check_csr_evidence(sample, trace, disasm, scenario, name)
    except TimingFailure as exc:
        _require(expected_reason in str(exc),
                 f"{name}: unexpected rejection reason: {exc}")
        print(f"TIMING_EVIDENCE_NEGATIVE_PASS variant={name} "
              f"reason={expected_reason}")
        return
    raise TimingFailure(f"{name}: evidence negative was accepted")


def _array_record(batch: int, samples: list[dict[str, Any]],
                  version: dict[str, str],
                  evidence: dict[str, Any]) -> dict[str, Any]:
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
            "wrap_count": 0,
            "inclusion": 0,
            "function_ok": True,
            "output_hash": sample["output_hash"],
            "output_count": sample["output_count"],
            "session": sample["session"],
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
        "sessions": [sample["session"] for sample in array_samples],
        "evidence": evidence,
        "min_cycles": min(cycles),
        "median_cycles": _median(cycles),
        "max_cycles": max(cycles),
        "version": version,
        "status": "PASS",
    }


def _record(scenario: str, batch: int, samples: list[dict[str, Any]],
            version: dict[str, str],
            evidence: dict[str, Any]) -> dict[str, Any]:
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
        "sessions": [sample["session"] for sample in samples],
        "evidence": evidence,
        "min_cycles": min(cycles),
        "median_cycles": _median(cycles),
        "max_cycles": max(cycles),
        "version": version,
        "status": "PASS",
    }


def _run_reset_negative(simulator: Path, sys_dir: Path, elf: Path) -> None:
    name = "run_reset_negative"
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
            console, run_name=name, injected_resets=1, armed=False)
    except check_mmio.MmioTimeout as exc:
        raise TimingTimeout(str(exc)) from exc
    except check_mmio.ToolMissing as exc:
        raise TimingToolMissing(str(exc)) from exc
    except check_mmio.MmioFailure as exc:
        raise TimingFailure(str(exc)) from exc
    rd = Path(run_dir_text)
    lines = [line for line in (rd / SIM_LOG).read_text(
        encoding="utf-8", errors="replace").replace("\r", "").splitlines()
        if line.strip()]
    _require(sum(1 for line in lines if line == "TIMING_RESET_OBSERVED") == 1,
             "reset negative did not emit TIMING_RESET_OBSERVED once")
    _require(not any(line.startswith("TIMING_SAMPLE") for line in lines),
             "reset negative emitted a timing sample")
    _require(not any(line.startswith("TIMING_PASS") for line in lines),
             "reset negative emitted TIMING_PASS")
    trace = _parse_trace(rd / TXN_LOG)
    reset = trace["events"]["RESET"]
    _require(len(reset) == 1, "reset negative RESET evidence count")
    epochs = [_event_int(event, "epoch") for event in reset]
    _require(epochs == [1], "reset negative epoch did not advance exactly once")
    begin, _ = _uart_marker_cycles(
        trace, "TIMING_BEGIN scenario=end_to_end batch=16", last=False)
    _require(_event_int(reset[0], "cycle") >= begin,
             "reset negative fired before the measured interval")
    _uart_marker_cycles(trace, "TIMING_RESET_OBSERVED", last=False)
    _require(not trace["events"]["TRAP"], "reset negative observed a trap")
    print(f"TIMING_RESET_NEGATIVE_PASS epoch={epochs[0]}")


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
            disasm = _disasm_audit(state, elf, build_dir, f"{scenario}_{batch}")
            version_for_variant = dict(version)
            version_for_variant["image_sha256"] = _sha256_file(elf)
            expected_hash = _expected_output_hash(package_dir, batch)
            samples = []
            traces = {}
            for sample_index in range(SAMPLE_COUNT):
                sample, _, run_dir = _run_sample(
                    simulator, sys_dir, elf, scenario, batch, sample_index,
                    disasm, expected_hash)
                samples.append(sample)
                trace_path = run_dir / TXN_LOG
                traces[sample["session"]] = (trace_path, _sha256_file(trace_path))
            record = _record(scenario, batch, samples, version_for_variant,
                             disasm)
            validate_timing_record(record, version_for_variant, expected_hash,
                                   elf=elf, traces=traces)
            _write_record(build_dir / f"trusted_{scenario}_{batch}.json", {
                "elf": str(elf), "image_sha256": version_for_variant["image_sha256"],
                "traces": {key: {"path": str(path), "sha256": sha}
                           for key, (path, sha) in traces.items()}})
            records.append(record)
            _write_record(build_dir / f"timing_{scenario}_{batch}.json", record)
            print(f"TIMING_RECORD_OK scenario={scenario} batch={batch} "
                  f"min={record['min_cycles']} median={record['median_cycles']} "
                  f"max={record['max_cycles']}")
            if scenario == "end_to_end":
                array = _array_record(batch, samples, version_for_variant,
                                      disasm)
                validate_timing_record(array, version_for_variant, expected_hash,
                                       elf=elf, traces=traces)
                records.append(array)
                _write_record(build_dir / f"timing_array_compute_{batch}.json",
                              array)
                print(f"TIMING_RECORD_OK scenario=array_compute batch={batch} "
                      f"min={array['min_cycles']} "
                      f"median={array['median_cycles']} "
                      f"max={array['max_cycles']}")
    expected_hash16 = _expected_output_hash(package_dir, 16)
    bypass_elf = _build_firmware(
        state, build_dir, data_dir, "software", 16,
        ("-DTIMING_BYPASS_NEGATIVE",), "_bypass")
    bypass_disasm = _disasm_audit(
        state, bypass_elf, build_dir, "software_16_bypass")
    _run_evidence_negative(
        simulator, sys_dir, bypass_elf, bypass_disasm, "software", 16,
        expected_hash16, "unapproved PC", "run_evidence_bypass")
    order_elf = _build_firmware(
        state, build_dir, data_dir, "software", 16,
        ("-DTIMING_ORDER_NEGATIVE",), "_order")
    order_disasm = _disasm_audit(
        state, order_elf, build_dir, "software_16_order")
    _run_evidence_negative(
        simulator, sys_dir, order_elf, order_disasm, "software", 16,
        expected_hash16, "not between", "run_evidence_order")
    unreachable_elf = _build_firmware(
        state, build_dir, data_dir, "software", 16,
        ("-DTIMING_UNREACHABLE_NEGATIVE",), "_unreachable")
    unreachable_disasm = _disasm_audit(
        state, unreachable_elf, build_dir, "software_16_unreachable")
    _run_evidence_negative(
        simulator, sys_dir, unreachable_elf, unreachable_disasm, "software",
        16, expected_hash16, "unreachable or unobserved",
        "run_evidence_unreachable")
    uart_elf = _build_firmware(
        state, build_dir, data_dir, "software", 16,
        ("-DTIMING_UART_NEGATIVE",), "_uart")
    uart_disasm = _disasm_audit(
        state, uart_elf, build_dir, "software_16_uart")
    _run_evidence_negative(
        simulator, sys_dir, uart_elf, uart_disasm, "software", 16,
        expected_hash16, "UART inside sampling interval",
        "run_evidence_uart")
    refcheck_elf = _build_firmware(
        state, build_dir, data_dir, "software", 16,
        ("-DTIMING_REFCHECK_NEGATIVE",), "_refcheck")
    refcheck_disasm = _disasm_audit(
        state, refcheck_elf, build_dir, "software_16_refcheck")
    _run_evidence_negative(
        simulator, sys_dir, refcheck_elf, refcheck_disasm, "software", 16,
        expected_hash16, "instruction channel", "run_evidence_refcheck")
    precall_elf = _build_firmware(
        state, build_dir, data_dir, "software", 16,
        ("-DTIMING_PRE_CALL_WORK_NEGATIVE",), "_precall")
    precall_disasm = _disasm_audit(
        state, precall_elf, build_dir, "software_16_precall")
    _run_evidence_negative(
        simulator, sys_dir, precall_elf, precall_disasm, "software", 16,
        expected_hash16, "instruction channel", "run_evidence_precall")
    decoder_elf = _build_firmware(
        state, build_dir, data_dir, "software", 16,
        ("-DTIMING_DECODER_WORK_NEGATIVE",), "_decoderwork")
    decoder_disasm = _disasm_audit(
        state, decoder_elf, build_dir, "software_16_decoderwork")
    _run_evidence_negative(
        simulator, sys_dir, decoder_elf, decoder_disasm, "software", 16,
        expected_hash16, "sampling path contract",
        "run_evidence_decoderwork")
    reset_elf = _build_firmware(
        state, build_dir, data_dir, "end_to_end", 16,
        ("-DTIMING_RESET_NEGATIVE",), "_reset")
    _run_reset_negative(simulator, sys_dir, reset_elf)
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
