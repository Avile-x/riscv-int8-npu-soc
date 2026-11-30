#!/usr/bin/env python3
"""V2-T05-B tests for timing records, TB pairing and strict validation."""

from __future__ import annotations

import copy
import json
from unittest import mock
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_timing as ct


def _version() -> dict[str, str]:
    zero = "0" * 64
    return {
        "image_sha256": zero,
        "simulator_sha256": zero,
        "manifest_sha256": zero,
        "input_sha256": zero,
        "baseline_id": "v2-t03-payload-baseline/1",
        "lock_sha256": zero,
        "source_commit": "1" * 40,
        "config": "P16/P4/P1;TIMING_SCHEMA_VERSION=1;RV32IMC;Verilator5.032",
        "config_sha256": zero,
    }


MCI_PC = 0x101
H_PC = 0x102
L_PC = 0x103
DIRECT_MCI_PC = 0x104
MEASURE_LO = 0x1000
LAYER_PCS = {"software": 0x10DC, "npu": 0x1110}
LAYER_ENTRY_PCS = {"software": 0x1080, "npu": 0x1090}


def _insn(csr: int) -> int:
    return (csr << 20) | 0x20F3


def _summary(scenario: str, batch: int, cycles: int = 100) -> dict:
    jobs = ct._expected_jobs(batch)
    return {
        "session": f"run_{scenario}_{batch}_0",
        "tb_elapsed": cycles + 100,
        "reset_events": 0,
        "trap_events": 0,
        "inhibit_events": 1,
        "command_count": 0 if scenario == "software" else jobs,
        "array_done_count": 0 if scenario == "software" else jobs,
    }


def _group_events(timestamp: int, high: int | None = None,
                  cycle: int | None = None) -> list[dict[str, int]]:
    high = timestamp >> 32 if high is None else high
    low = timestamp & 0xFFFFFFFF
    base = timestamp if cycle is None else cycle
    return [
        {"pc": MCI_PC, "csr": 0x320, "rd": 0, "cycle": base,
         "insn": _insn(0x320)},
        {"pc": H_PC, "csr": 0xB80, "rd": high, "cycle": base + 1,
         "insn": _insn(0xB80)},
        {"pc": L_PC, "csr": 0xB00, "rd": low, "cycle": base + 2,
         "insn": _insn(0xB00)},
        {"pc": H_PC, "csr": 0xB80, "rd": high, "cycle": base + 3,
         "insn": _insn(0xB80)},
    ]


def _attach_evidence(sample: dict, scenario: str) -> None:
    calibration = [100, 110, 200, 210, 300, 310]
    events: list[dict[str, int]] = []
    for timestamp in calibration:
        events.extend(_group_events(timestamp))
    events.extend(_group_events(sample["raw_start"]))
    events.extend(_group_events(sample["raw_end"]))
    events.append({"pc": DIRECT_MCI_PC, "csr": 0x320, "rd": 0,
                   "cycle": sample["raw_end"] + 4, "insn": _insn(0x320)})
    sample["csr_events"] = events
    key = "software" if scenario == "software" else "npu"
    midpoint = (sample["raw_start"] + sample["raw_end"]) // 2
    sample["call_events"] = [{
        "pc": LAYER_PCS[key],
        "insn": 0x0000006F,
        "rd": LAYER_PCS[key] + 4,
        "target": LAYER_ENTRY_PCS[key],
        "cycle": midpoint,
    }]
    sample["return_events"] = [{
        "pc": 0x400,
        "insn": 0x00008067,
        "target": LAYER_PCS[key] + 4,
        "cycle": midpoint + 10,
    }]
    sample["uart_events"] = []
    sample["start_read_cycle"] = sample["raw_start"] - 20
    sample["end_read_cycle"] = sample["raw_end"] - 1
    channel_key = "software" if scenario == "software" else "end_to_end"
    call_words = {0x0DC: 0x871FF0EF, 0x110: 0x3271, 0x0E8: 0x3BC9}
    channel = []
    cycle = sample["start_read_cycle"] + 1
    for offset, word in ct.MEASURE_CHANNEL[channel_key]["pre"]:
        channel.append({"window": "pre", "pc": MEASURE_LO + offset,
                        "insn": call_words[offset] if word is None else word,
                        "cycle": cycle})
        cycle += 1
    cycle = sample["return_events"][0]["cycle"] + 1
    for offset, word in ct.MEASURE_CHANNEL[channel_key]["post"]:
        channel.append({"window": "post", "pc": MEASURE_LO + offset,
                        "insn": call_words[offset] if word is None else word,
                        "cycle": cycle})
        cycle += 1
    sample["channel_events"] = channel


def _evidence() -> dict:
    return {
        "csr_pcs": [[MCI_PC, 0x320], [H_PC, 0xB80], [L_PC, 0xB00],
                    [DIRECT_MCI_PC, 0x320]],
        "csr_insns": {str(pc): _insn(csr) for pc, csr in
                      ((MCI_PC, 0x320), (H_PC, 0xB80), (L_PC, 0xB00),
                       (DIRECT_MCI_PC, 0x320))},
        "mci_pc": MCI_PC,
        "direct_mci_pc": DIRECT_MCI_PC,
        "layer_call_pcs": dict(LAYER_PCS),
        "layer_entry_pcs": dict(LAYER_ENTRY_PCS),
        "measure_lo": MEASURE_LO,
        "measure_hi": 0x1200,
        "start_read_pc": MEASURE_LO + 0x0D0,
        "end_read_pc": MEASURE_LO + 0x0E8,
        "read_entry_pc": 0x1150,
        "sampling_contract_error": None,
        "image_sha256": _version()["image_sha256"],
    }


def _sample(scenario: str, batch: int, cycles: int = 100) -> dict:
    sample = {
        "scenario": scenario,
        "batch": batch,
        "jobs": ct._expected_jobs(batch),
        "valid": ct._expected_valid(batch),
        "raw_start": 1000,
        "raw_end": 1000 + cycles + 10,
        "raw_delta": cycles + 10,
        "read_overhead": 10,
        "overhead_samples": [10, 10, 10],
        "cycles": cycles,
        "retries_start": 0,
        "retries_end": 0,
        "reset_epoch": 0,
        "wrap_count": 0,
        "inclusion": ct._expected_inclusion(scenario),
        "output_hash": 0x12345678,
        "output_count": batch * 16,
        "function_ok": True,
        "session": f"run_{scenario}_{batch}_0",
        "trace": _summary(scenario, batch, cycles),
    }
    _attach_evidence(sample, scenario)
    return sample


def _record(scenario: str, batch: int = 16,
            cycles: list[int] | None = None) -> dict:
    values = cycles or [100, 100, 100]
    samples = [_sample(scenario, batch, value) for value in values]
    for index, sample in enumerate(samples):
        sample["session"] = f"run_{scenario}_{batch}_{index}"
        sample["trace"]["session"] = sample["session"]
    return {
        "schema": "v2-timing/1",
        "scenario": scenario,
        "batch": batch,
        "jobs": ct._expected_jobs(batch),
        "valid": ct._expected_valid(batch),
        "source": "mcycle",
        "unit": "cycles",
        "width": 64,
        "inclusion": ct._expected_inclusion(scenario),
        "samples": samples,
        "sessions": [sample["session"] for sample in samples],
        "evidence": _evidence(),
        "min_cycles": min(values),
        "median_cycles": sorted(values)[1],
        "max_cycles": max(values),
        "version": _version(),
        "status": "PASS",
    }


def _tasks(batch: int = 1) -> list[dict[str, int]]:
    return [
        {"seq": index, "task_id": index, "accept_cycle": 100 + index * 30,
         "done_cycle": 125 + index * 30, "cycles": 25}
        for index in range(ct._expected_jobs(batch))
    ]


def _array_sample(batch: int = 1) -> dict:
    tasks = _tasks(batch)
    return {
        "scenario": "array_compute",
        "batch": batch,
        "jobs": ct._expected_jobs(batch),
        "valid": ct._expected_valid(batch),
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
        "output_hash": 0x12345678,
        "output_count": batch * 16,
        "function_ok": True,
        "session": f"run_end_to_end_{batch}_0",
        "tasks": tasks,
        "trace": _summary("end_to_end", batch),
    }


def _array_record(batch: int = 1) -> dict:
    samples = [_array_sample(batch) for _ in range(3)]
    for index, sample in enumerate(samples):
        sample["session"] = f"run_end_to_end_{batch}_{index}"
        sample["trace"]["session"] = sample["session"]
    cycles = [sample["cycles"] for sample in samples]
    return {
        "schema": "v2-timing/1",
        "scenario": "array_compute",
        "batch": batch,
        "jobs": ct._expected_jobs(batch),
        "valid": ct._expected_valid(batch),
        "source": "tb_cycle",
        "unit": "cycles",
        "width": 64,
        "inclusion": 0,
        "samples": samples,
        "sessions": [sample["session"] for sample in samples],
        "evidence": _evidence(),
        "min_cycles": min(cycles),
        "median_cycles": sorted(cycles)[1],
        "max_cycles": max(cycles),
        "version": _version(),
        "status": "PASS",
    }


class RecordValidatorTests(unittest.TestCase):
    def test_accepts_good_records(self) -> None:
        ct._validate_record(_record("software"), _version(), 0x12345678)
        ct._validate_record(_record("end_to_end"), _version(), 0x12345678)
        ct._validate_record(_array_record(), _version(), 0x12345678)

    def test_record_schema_sampling_contract_result(self) -> None:
        ct._validate_record(_record("software"), _version(), 0x12345678)
        record = _record("software")
        record["evidence"]["sampling_contract_error"] = \
            "timing_read_mcycle64 sampling path contract mismatch"
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        for value in (False, 0, [], {}, ""):
            record = _record("software")
            record["evidence"]["sampling_contract_error"] = value
            with self.assertRaises(ct.TimingFailure):
                ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["evidence"].pop("sampling_contract_error")
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _array_record()
        record["evidence"]["sampling_contract_error"] = "sampling path contract"
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)

    def test_record_schema_rejects_real_decoderwork_record(self) -> None:
        path = Path(__file__).resolve().parent / "fixtures" / \
            "timing_decoderwork_rejected.json"
        self.assertTrue(path.is_file(), f"missing fixture: {path}")
        record = json.loads(path.read_text(encoding="utf-8"))
        with self.assertRaises(ct.TimingFailure) as caught:
            ct._validate_record(record, record["version"],
                                      record["samples"][0]["output_hash"])
        self.assertIn("sampling path contract", str(caught.exception))

    def test_rejects_bad_arithmetic_and_sample_count(self) -> None:
        record = _record("software")
        record["samples"][0]["cycles"] = 99
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["raw_end"] += 1
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software", cycles=[100, 100])
        record["min_cycles"] = record["median_cycles"] = record["max_cycles"] = 100
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)

    def test_rejects_tampered_summary(self) -> None:
        record = _record("software")
        record["median_cycles"] = 101
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software", cycles=[100, 200, 300])
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678,
                                      [100, 100, 100])

    def test_rejects_version_and_function(self) -> None:
        record = _record("software")
        record["version"]["image_sha256"] = "1" * 64
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["function_ok"] = False
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)

    def test_rejects_source_inclusion_and_external_evidence(self) -> None:
        record = _record("end_to_end")
        record["inclusion"] = 0
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["trace"]["reset_events"] = 1
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["trace"]["command_count"] = 1
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)

    def test_array_record_rejects_bad_tasks(self) -> None:
        record = _array_record()
        record["samples"][0]["tasks"][0]["cycles"] = 24
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _array_record()
        record["samples"][0]["tasks"].pop()
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)


class TracePairingTests(unittest.TestCase):
    def _trace(self, batch: int = 1) -> dict:
        commands = []
        dones = []
        for task in _tasks(batch):
            commands.append({"seq": str(task["seq"]),
                             "task_id": f"{task['task_id']:08x}",
                             "cycle": str(task["accept_cycle"]),
                             "inhibit": "0"})
            dones.append({"seq": str(task["seq"]),
                          "task_id": f"{task['task_id']:08x}",
                          "cycle": str(task["done_cycle"]),
                          "inhibit": "0"})
        return {"events": {"CMD": commands, "ARRAY_DONE": dones,
                           "UART": [], "RESET": [], "TRAP": [],
                           "MCOUNTINHIBIT": []},
                "uart_text": "", "uart_chars": [], "uart_cycles": []}

    def test_pairs_by_sequence(self) -> None:
        tasks = ct.measure_array_cycles(self._trace(), 1)
        self.assertEqual(len(tasks), 16)
        self.assertEqual(tasks[0]["cycles"], 25)

    def test_rejects_missing_duplicate_and_mismatched_done(self) -> None:
        trace = self._trace()
        trace["events"]["ARRAY_DONE"].pop()
        with self.assertRaises(ct.TimingFailure):
            ct.measure_array_cycles(trace, 1)
        trace = self._trace()
        trace["events"]["ARRAY_DONE"][0]["seq"] = "1"
        with self.assertRaises(ct.TimingFailure):
            ct.measure_array_cycles(trace, 1)
        trace = self._trace()
        trace["events"]["ARRAY_DONE"][0]["task_id"] = "00000001"
        with self.assertRaises(ct.TimingFailure):
            ct.measure_array_cycles(trace, 1)

    def test_rejects_nonpositive_interval(self) -> None:
        trace = self._trace()
        trace["events"]["ARRAY_DONE"][0]["cycle"] = trace["events"]["CMD"][0]["cycle"]
        with self.assertRaises(ct.TimingFailure):
            ct.measure_array_cycles(trace, 1)



    def test_rejects_strict_types_range_wrap_output_and_sessions(self) -> None:
        record = _record("software")
        record["samples"][0]["cycles"] = True
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["raw_start"] = 1 << 64
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["wrap_count"] = 1
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["output_hash"] ^= 1
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["sessions"][1] = record["sessions"][0]
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0].pop("csr_events")
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)

    def test_rejects_schema_source_reset_retry_and_wrap(self) -> None:
        record = _record("software")
        record["schema"] = "v2-timing/0"
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["source"] = "tb_cycle"
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["reset_epoch"] = 1
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["retries_start"] = 3
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["raw_start"] = 2000
        record["samples"][0]["raw_end"] = 1500
        record["samples"][0]["raw_delta"] = 0
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)

    def test_rejects_extra_instruction_channel_work(self) -> None:
        record = _record("software")
        pre = copy.deepcopy(record["samples"][0]["channel_events"])
        pre.insert(2, {"window": "pre", "pc": MEASURE_LO + 0xD6,
                       "insn": 0x00000013, "cycle": 1005})
        record["samples"][0]["channel_events"] = pre
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        post = copy.deepcopy(record["samples"][0]["channel_events"])
        post.append({"window": "post", "pc": MEASURE_LO + 0x0EC,
                     "insn": 0x00000013, "cycle": 1080})
        record["samples"][0]["channel_events"] = post
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["channel_events"] = [
            event for event in record["samples"][0]["channel_events"]
            if event["window"] != "pre"]
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)

    def test_rejects_uart_inside_sampling_and_calibration(self) -> None:
        record = _record("software")
        record["samples"][0]["uart_events"] = [
            {"cycle": 105, "value": 0x58}]
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["uart_events"] = [
            {"cycle": 1055, "value": 0x58}]
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)

    def test_rejects_incomplete_layer_call_or_return(self) -> None:
        record = _record("software")
        record["samples"][0]["return_events"] = []
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["return_events"][0]["target"] = 0x999
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["return_events"][0]["cycle"] = 1200
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["call_events"][0]["target"] = 0x999
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["call_events"][0]["rd"] = 0
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)

    def test_array_type_range_order_and_binding_mutations(self) -> None:
        ct._validate_record(_array_record(), _version(), 0x12345678)
        record = _array_record()
        record["samples"][0]["tasks"][1]["seq"] = True
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _array_record()
        task = record["samples"][0]["tasks"][1]
        task["accept_cycle"] = 1 << 64
        task["done_cycle"] = (1 << 64) + task["cycles"]
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _array_record()
        tasks = record["samples"][0]["tasks"]
        tasks[1]["accept_cycle"] = 90
        tasks[1]["done_cycle"] = 95
        tasks[1]["cycles"] = 5
        record["samples"][0]["cycles"] = sum(
            item["cycles"] for item in tasks)
        record["min_cycles"] = record["median_cycles"] = \
            record["max_cycles"] = record["samples"][0]["cycles"]
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _array_record()
        record["samples"][0]["trace"]["session"] = "other"
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)

    def test_rejects_cycle_shortening_with_unchanged_trace(self) -> None:
        record = _record("software")
        sample = record["samples"][0]
        sample["raw_end"] -= 5
        sample["raw_delta"] -= 5
        sample["cycles"] -= 5
        record["min_cycles"] = 95
        record["median_cycles"] = 100
        record["max_cycles"] = 100
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        sample = record["samples"][0]
        sample["overhead_samples"] = [9, 9, 9]
        sample["read_overhead"] = 9
        sample["cycles"] = sample["raw_delta"] - 9
        record["min_cycles"] = 100
        record["median_cycles"] = 100
        record["max_cycles"] = 101
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)

    def test_rejects_missing_or_moved_csr_and_call_evidence(self) -> None:
        record = _record("software")
        record["samples"][0]["csr_events"].pop()
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["csr_events"].pop(4 * 2)
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        sample = record["samples"][0]
        sample["call_events"][0]["cycle"] = sample["raw_start"] - 1
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["call_events"][0]["pc"] += 4
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["csr_events"].append(
            {"pc": 0x999, "csr": 0xB00, "rd": 1, "cycle": 1,
             "insn": _insn(0xB00)})
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["evidence"]["csr_pcs"].append([0x999, 0xB00])
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)

    def test_rejects_evidence_image_session_and_missing_reference(self) -> None:
        record = _record("software")
        record["evidence"]["image_sha256"] = "1" * 64
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["sessions"][0] = "other"
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        record = _record("software")
        record["samples"][0]["trace"]["session"] = "other"
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(record, _version(), 0x12345678)
        with self.assertRaises(ct.TimingFailure):
            ct._validate_record(_record("software"), _version())

    def test_public_validator_requires_external_artifacts(self) -> None:
        for record in (_record("software"), _array_record()):
            with self.assertRaisesRegex(ct.TimingFailure, "trusted ELF"):
                ct.validate_timing_record(record, _version(), 0x12345678)

    def test_strict_csr_semantics_and_record_scalar_types(self) -> None:
        mutations = [
            lambda r: r.update(width=64.0),
            lambda r: r["samples"][0]["trace"].update(reset_events=False),
            lambda r: r["samples"][0]["trace"].update(command_count=False),
            lambda r: r["samples"][0]["csr_events"][0].update(rd=1),
            lambda r: r["samples"][0]["csr_events"][1].update(cycle=999999),
            lambda r: r["samples"][0]["csr_events"][1].update(insn=(0xB80 << 20) | 0x10F3),
            lambda r: r["samples"][0]["csr_events"][1].update(insn=(0xB80 << 20) | 0x2173),
        ]
        for mutate in mutations:
            record = _record("software")
            mutate(record)
            with self.assertRaises(ct.TimingFailure):
                ct._validate_record(record, _version(), 0x12345678)
        for key in ("reset_events", "trap_events"):
            record = _array_record()
            record["samples"][0]["trace"][key] = False
            with self.assertRaises(ct.TimingFailure):
                ct._validate_record(record, _version(), 0x12345678)

    def test_csr_retry_success_exhaustion_and_low32_wrap(self) -> None:
        expected = [(1, 0x320), (2, 0xB80), (3, 0xB00), (4, 0xB80)]
        events = [
            {"pc": 1, "csr": 0x320, "rd": 0, "cycle": 10},
            {"pc": 2, "csr": 0xB80, "rd": 0x10, "cycle": 11},
            {"pc": 3, "csr": 0xB00, "rd": 0x100, "cycle": 12},
            {"pc": 4, "csr": 0xB80, "rd": 0x11, "cycle": 13},
            {"pc": 2, "csr": 0xB80, "rd": 0x11, "cycle": 14},
            {"pc": 3, "csr": 0xB00, "rd": 0x101, "cycle": 15},
            {"pc": 4, "csr": 0xB80, "rd": 0x11, "cycle": 16},
        ]
        groups = ct._csr_groups(events, expected, 1, expected_groups=1,
                                require_tail=False)
        self.assertEqual(groups[0]["retries"], 1)
        self.assertEqual(groups[0]["timestamp"], (0x11 << 32) | 0x101)
        exhausted = events[:1] + [
            {"pc": 2, "csr": 0xB80, "rd": 1, "cycle": 1},
            {"pc": 3, "csr": 0xB00, "rd": 1, "cycle": 2},
            {"pc": 4, "csr": 0xB80, "rd": 2, "cycle": 3},
            {"pc": 2, "csr": 0xB80, "rd": 3, "cycle": 4},
            {"pc": 3, "csr": 0xB00, "rd": 2, "cycle": 5},
            {"pc": 4, "csr": 0xB80, "rd": 4, "cycle": 6},
            {"pc": 2, "csr": 0xB80, "rd": 5, "cycle": 7},
            {"pc": 3, "csr": 0xB00, "rd": 3, "cycle": 8},
            {"pc": 4, "csr": 0xB80, "rd": 6, "cycle": 9},
        ]
        with self.assertRaises(ct.TimingFailure):
            ct._csr_groups(exhausted, expected, 1, expected_groups=1,
                           require_tail=False)
        # Low 32-bit wrap: first high pair differs, retry observes high=2,
        # low=5, so the timestamp is 0x2_00000005.
        wrap_events = events[:1] + [
            {"pc": 2, "csr": 0xB80, "rd": 1, "cycle": 1},
            {"pc": 3, "csr": 0xB00, "rd": 0xFFFFFFFE, "cycle": 2},
            {"pc": 4, "csr": 0xB80, "rd": 2, "cycle": 3},
            {"pc": 2, "csr": 0xB80, "rd": 2, "cycle": 4},
            {"pc": 3, "csr": 0xB00, "rd": 5, "cycle": 5},
            {"pc": 4, "csr": 0xB80, "rd": 2, "cycle": 6},
        ]
        groups = ct._csr_groups(wrap_events, expected, 1, expected_groups=1,
                                require_tail=False)
        self.assertEqual(groups[0]["timestamp"], 0x200000005)

    def test_csr_unapproved_order_and_pc_rejected(self) -> None:
        expected = [(1, 0x320), (2, 0xB80), (3, 0xB00), (4, 0xB80)]
        with self.assertRaises(ct.TimingFailure):
            ct._csr_groups([{"pc": 9, "csr": 0xB00, "rd": 1, "cycle": 1}],
                           expected, 1, expected_groups=1,
                           require_tail=False)
        with self.assertRaises(ct.TimingFailure):
            ct._csr_groups([
                {"pc": 1, "csr": 0x320, "rd": 0, "cycle": 1},
                {"pc": 2, "csr": 0xB80, "rd": 1, "cycle": 2},
                {"pc": 3, "csr": 0xB80, "rd": 1, "cycle": 3},
                {"pc": 4, "csr": 0xB00, "rd": 1, "cycle": 4},
            ], expected, 1, expected_groups=1, require_tail=False)
        with self.assertRaises(ct.TimingFailure):
            ct._csr_groups([
                {"pc": 1, "csr": 0x320, "rd": 0, "cycle": 1},
                {"pc": 2, "csr": 0xB80, "rd": 1, "cycle": 2},
                {"pc": 3, "csr": 0xB00, "rd": 1, "cycle": 3},
                {"pc": 4, "csr": 0xB80, "rd": 1, "cycle": 4},
            ], expected, 1, expected_groups=2, require_tail=False)


class TrustedArtifactTests(unittest.TestCase):
    def test_public_replay_and_self_consistent_forgery_rejection(self) -> None:
        for scenario in ("software", "end_to_end"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                elf = root / "timing.elf"
                elf.write_bytes(b"unit ELF; objdump boundary mocked")
                version = _version()
                version["image_sha256"] = ct._sha256_file(elf)
                evidence = _evidence()
                evidence["image_sha256"] = version["image_sha256"]
                traces = {}
                samples = []
                for index in range(3):
                    base = _sample(scenario, 16)
                    session = f"run_{scenario}_16_{index}"
                    events = base["csr_events"]
                    lines = ["HEADER schema=v2-timing-trace/1"]
                    for e in events:
                        lines.append(f"CSR pc={e['pc']:x} insn={e['insn']:x} "
                                     f"rd={e['rd']:x} cycle={e['cycle']}")
                    calls = base["call_events"] + [
                        {"pc": evidence["start_read_pc"], "insn": 0xef, "rd": 1,
                         "target": evidence["read_entry_pc"],
                         "cycle": base["start_read_cycle"]},
                        {"pc": evidence["end_read_pc"], "insn": 0xef, "rd": 1,
                         "target": evidence["read_entry_pc"],
                         "cycle": base["end_read_cycle"]}]
                    for kind, es in (("CALL", calls), ("RET", base["return_events"]),
                                     ("INSN", base["channel_events"])):
                        for e in es:
                            fields = [f"{k}={v if k == 'cycle' else format(v, 'x')}"
                                      for k, v in e.items() if k != "window"]
                            lines.append(kind + " " + " ".join(fields))
                    lines.append("MCOUNTINHIBIT cycle=0 value=0")
                    if scenario == "end_to_end":
                        for t in _tasks(16):
                            lines.append(f"CMD seq={t['seq']} task_id={t['task_id']:x} "
                                         f"cycle={t['accept_cycle']} inhibit=0")
                            lines.append(f"ARRAY_DONE seq={t['seq']} task_id={t['task_id']:x} "
                                         f"cycle={t['done_cycle']} inhibit=0")
                    fields = [f"{k}={base[k]:016x}" for k in
                              ("raw_start", "raw_end", "raw_delta", "read_overhead")]
                    text = (f"TIMING_BEGIN scenario={scenario} batch=16\n"
                            f"TIMING_SAMPLE schema=1 scenario={scenario} batch=16 jobs=64 valid=256 "
                            + " ".join(fields) + " overhead0=000000000000000a "
                            "overhead1=000000000000000a overhead2=000000000000000a "
                            f"cycles={base['cycles']:016x} retries_start=0 retries_end=0 "
                            f"reset_epoch=0 inclusion={base['inclusion']} wrap_count=0 "
                            "output_hash=305419896 output_count=256 function_ok=1\n"
                            f"TIMING_FUNCTION_PASS checks={ct._expected_checks(16)} jobs=64 valid=256\n"
                            "TIMING_END\n")
                    for c, char in enumerate(text):
                        lines.append(f"UART cycle={2000+c} value={ord(char):02x}")
                    path = root / f"{session}.log"
                    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    traces[session] = (path, ct._sha256_file(path))
                    trace = ct._parse_trace(path)
                    parsed = ct._parse_device_text(text, scenario, 16)
                    samples.append(ct._sample_from_trace(parsed, trace, session,
                                   evidence, scenario, 16, 0x12345678))
                record = ct._record(scenario, 16, samples, version, evidence)
                with mock.patch.object(ct, "_deps"), mock.patch.object(
                        ct, "_disasm_audit", return_value=evidence):
                    ct.validate_timing_record(record, version, 0x12345678,
                                              elf=elf, traces=traces)
                    if scenario == "end_to_end":
                        array = ct._array_record(16, copy.deepcopy(samples), version, evidence)
                        ct.validate_timing_record(array, version, 0x12345678,
                                                  elf=elf, traces=traces)
                        for sample in array["samples"]:
                            for task in sample["tasks"]:
                                task["done_cycle"] -= 1
                                task["cycles"] -= 1
                            sample["raw_end"] -= 1
                            sample["raw_delta"] -= 1
                            sample["cycles"] -= 64
                        for key in ("min_cycles", "median_cycles", "max_cycles"):
                            array[key] -= 64
                        ct._validate_record(array, version, 0x12345678)
                        with self.assertRaisesRegex(ct.TimingFailure, "trusted trace/sample"):
                            ct.validate_timing_record(array, version, 0x12345678,
                                                      elf=elf, traces=traces)
                    bad_disasm = dict(evidence, sampling_contract_error="sampling path contract")
                    with mock.patch.object(ct, "_disasm_audit", return_value=bad_disasm):
                        with self.assertRaisesRegex(ct.TimingFailure, "sampling path contract"):
                            ct.validate_timing_record(record, version, 0x12345678,
                                                      elf=elf, traces=traces)
                    session = record["sessions"][0]
                    path, sha = traces[session]
                    path.write_bytes(path.read_bytes() + b"\n")
                    with self.assertRaisesRegex(ct.TimingFailure, "trusted trace hash"):
                        ct.validate_timing_record(record, version, 0x12345678,
                                                  elf=elf, traces=traces)


class ParserTests(unittest.TestCase):
    def _device(self, body: str) -> Path:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / ct.SIM_LOG
        path.write_text(body, encoding="utf-8")
        return path

    def _line(self, scenario: str = "software", batch: int = 16) -> str:
        return (
            f"TIMING_SAMPLE schema=1 scenario={scenario} batch={batch} "
            f"jobs={ct._expected_jobs(batch)} valid={ct._expected_valid(batch)} "
            "raw_start=0000000000001000 raw_end=0000000000001100 "
            "raw_delta=0000000000000100 read_overhead=0000000000000010 "
            "overhead0=0000000000000010 overhead1=0000000000000010 "
            "overhead2=0000000000000010 "
            "cycles=00000000000000f0 retries_start=0 retries_end=0 "
            "reset_epoch=0 "
            f"inclusion={ct._expected_inclusion(scenario)} wrap_count=0 "
            "output_hash=305419896 output_count=256 function_ok=1")

    def test_parses_exact_device_log(self) -> None:
        path = self._device(
            "TIMING_BEGIN scenario=software batch=16\n" + self._line() + "\n"
            f"TIMING_FUNCTION_PASS checks={ct._expected_checks(16)} "
            "jobs=64 valid=256\nTIMING_END\n")
        sample = ct._parse_device_log(path.parent, "software", 16)
        self.assertEqual(sample["cycles"], 0xF0)

    def test_rejects_failure_duplicate_and_wrong_count(self) -> None:
        for body in (
            "TIMING_BEGIN scenario=software batch=16\n"
            "TIMING_TEST_FAIL status=30 reason=measure\nTIMING_END\n",
            "TIMING_BEGIN scenario=software batch=16\n" + self._line() + "\n"
            + self._line() + "\nTIMING_END\n",
            "TIMING_BEGIN scenario=software batch=16\n" + self._line() + "\n"
            "TIMING_FUNCTION_PASS checks=1 jobs=64 valid=256\nTIMING_END\n",
        ):
            path = self._device(body)
            with self.assertRaises(ct.TimingFailure):
                ct._parse_device_log(path.parent, "software", 16)

    def test_rejects_timeout_failure(self) -> None:
        path = self._device(
            "TIMING_BEGIN scenario=end_to_end batch=16\n"
            "TIMING_TEST_FAIL status=36 reason=measure\nTIMING_END\n")
        with self.assertRaises(ct.TimingFailure):
            ct._parse_device_log(path.parent, "end_to_end", 16)

    def test_trace_rejects_unknown_duplicate_and_missing_marker(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.log"
            path.write_text("HEADER schema=v2-timing-trace/1\nBOGUS x=1\n",
                            encoding="utf-8")
            with self.assertRaises(ct.TimingFailure):
                ct._parse_trace(path)
            path.write_text("HEADER schema=v2-timing-trace/1\n"
                            "CMD seq=0 seq=1 task_id=0 cycle=1 inhibit=0\n",
                            encoding="utf-8")
            with self.assertRaises(ct.TimingFailure):
                ct._parse_trace(path)
        trace = {"uart_text": "nothing", "uart_cycles": [1]}
        with self.assertRaises(ct.TimingFailure):
            ct._uart_marker_cycles(trace, "TIMING_BEGIN scenario=software batch=16",
                                   last=False)


if __name__ == "__main__":
    unittest.main()
