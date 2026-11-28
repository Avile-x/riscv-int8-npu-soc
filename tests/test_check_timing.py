#!/usr/bin/env python3
"""V2-T05-B tests for timing records, TB pairing and strict validation."""

from __future__ import annotations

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


def _summary(scenario: str, batch: int, cycles: int = 100) -> dict:
    jobs = ct._expected_jobs(batch)
    return {
        "tb_elapsed": cycles + 100,
        "reset_events": 0,
        "trap_events": 0,
        "inhibit_events": 1,
        "command_count": 0 if scenario == "software" else jobs,
        "array_done_count": 0 if scenario == "software" else jobs,
    }


def _sample(scenario: str, batch: int, cycles: int = 100) -> dict:
    return {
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
        "inclusion": ct._expected_inclusion(scenario),
        "function_ok": True,
        "trace": _summary(scenario, batch, cycles),
    }


def _record(scenario: str, batch: int = 16,
            cycles: list[int] | None = None) -> dict:
    values = cycles or [100, 100, 100]
    samples = [_sample(scenario, batch, value) for value in values]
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
        "inclusion": 0,
        "function_ok": True,
        "tasks": tasks,
        "trace": _summary("end_to_end", batch),
    }


def _array_record(batch: int = 1) -> dict:
    samples = [_array_sample(batch) for _ in range(3)]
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
        "min_cycles": min(cycles),
        "median_cycles": sorted(cycles)[1],
        "max_cycles": max(cycles),
        "version": _version(),
        "status": "PASS",
    }


class RecordValidatorTests(unittest.TestCase):
    def test_accepts_good_records(self) -> None:
        ct.validate_timing_record(_record("software"), _version())
        ct.validate_timing_record(_record("end_to_end"), _version())
        ct.validate_timing_record(_array_record(), _version())

    def test_rejects_bad_arithmetic_and_sample_count(self) -> None:
        record = _record("software")
        record["samples"][0]["cycles"] = 99
        with self.assertRaises(ct.TimingFailure):
            ct.validate_timing_record(record, _version())
        record = _record("software")
        record["samples"][0]["raw_end"] += 1
        with self.assertRaises(ct.TimingFailure):
            ct.validate_timing_record(record, _version())
        record = _record("software", cycles=[100, 100])
        record["min_cycles"] = record["median_cycles"] = record["max_cycles"] = 100
        with self.assertRaises(ct.TimingFailure):
            ct.validate_timing_record(record, _version())

    def test_rejects_tampered_summary(self) -> None:
        record = _record("software")
        record["median_cycles"] = 101
        with self.assertRaises(ct.TimingFailure):
            ct.validate_timing_record(record, _version())
        record = _record("software", cycles=[100, 200, 300])
        with self.assertRaises(ct.TimingFailure):
            ct.validate_timing_record(record, _version(), [100, 100, 100])

    def test_rejects_version_and_function(self) -> None:
        record = _record("software")
        record["version"]["image_sha256"] = "1" * 64
        with self.assertRaises(ct.TimingFailure):
            ct.validate_timing_record(record, _version())
        record = _record("software")
        record["samples"][0]["function_ok"] = False
        with self.assertRaises(ct.TimingFailure):
            ct.validate_timing_record(record, _version())

    def test_rejects_source_inclusion_and_external_evidence(self) -> None:
        record = _record("end_to_end")
        record["inclusion"] = 0
        with self.assertRaises(ct.TimingFailure):
            ct.validate_timing_record(record, _version())
        record = _record("software")
        record["samples"][0]["trace"]["reset_events"] = 1
        with self.assertRaises(ct.TimingFailure):
            ct.validate_timing_record(record, _version())
        record = _record("software")
        record["samples"][0]["trace"]["command_count"] = 1
        with self.assertRaises(ct.TimingFailure):
            ct.validate_timing_record(record, _version())

    def test_array_record_rejects_bad_tasks(self) -> None:
        record = _array_record()
        record["samples"][0]["tasks"][0]["cycles"] = 24
        with self.assertRaises(ct.TimingFailure):
            ct.validate_timing_record(record, _version())
        record = _array_record()
        record["samples"][0]["tasks"].pop()
        with self.assertRaises(ct.TimingFailure):
            ct.validate_timing_record(record, _version())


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
            f"inclusion={ct._expected_inclusion(scenario)} function_ok=1")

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
