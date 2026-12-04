#!/usr/bin/env python3
"""Unit tests for the V3-T03 bridge gate log parser."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_cdc
from check_cdc import CdcFailure, _parse_bridge_log

EXPECTED = {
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


def case_line(case: int, mode: int, checks: int, beats: int,
              bp: int, cfull: int) -> str:
    return (
        f"CDC_CASE_PASS case={case} mode={mode} checks={checks} "
        f"cmds=1 beats={beats} bp={bp} cfull={cfull}\n"
    )


GOOD_CASES = "".join(
    case_line(case, mode, 100 + case, beats, bp, cfull)
    for case, (mode, beats, bp, cfull) in EXPECTED.items()
)
GOOD_TOTAL = sum(100 + case for case in EXPECTED)
GOOD_LOG = GOOD_CASES + f"CDC_SIM_DONE checks={GOOD_TOTAL} cases=13\n"


class BridgeLogTests(unittest.TestCase):
    def test_good_log(self) -> None:
        self.assertEqual(_parse_bridge_log(GOOD_LOG), GOOD_TOTAL)

    def test_missing_done_rejected(self) -> None:
        with self.assertRaises(CdcFailure):
            _parse_bridge_log(GOOD_CASES)

    def test_duplicate_done_rejected(self) -> None:
        with self.assertRaises(CdcFailure):
            _parse_bridge_log(GOOD_LOG + GOOD_LOG.splitlines()[-1] + "\n")

    def test_missing_case_rejected(self) -> None:
        cases = "".join(
            case_line(case, mode, 100 + case, beats, bp, cfull)
            for case, (mode, beats, bp, cfull) in EXPECTED.items()
            if case != 5
        )
        with self.assertRaises(CdcFailure):
            _parse_bridge_log(cases + f"CDC_SIM_DONE checks={GOOD_TOTAL} cases=13\n")

    def test_case_mode_mismatch_rejected(self) -> None:
        bad = GOOD_CASES.replace("case=7 mode=7", "case=7 mode=6", 1)
        with self.assertRaises(CdcFailure):
            _parse_bridge_log(bad + f"CDC_SIM_DONE checks={GOOD_TOTAL} cases=13\n")

    def test_beats_mismatch_rejected(self) -> None:
        bad = GOOD_CASES.replace("case=4 mode=4 checks=104 cmds=1 beats=16",
                                 "case=4 mode=4 checks=104 cmds=1 beats=15", 1)
        with self.assertRaises(CdcFailure):
            _parse_bridge_log(bad + f"CDC_SIM_DONE checks={GOOD_TOTAL} cases=13\n")

    def test_zero_checks_rejected(self) -> None:
        bad = GOOD_CASES.replace("case=0 mode=0 checks=100",
                                 "case=0 mode=0 checks=0", 1)
        with self.assertRaises(CdcFailure):
            _parse_bridge_log(bad + f"CDC_SIM_DONE checks={GOOD_TOTAL} cases=13\n")

    def test_zero_backpressure_rejected(self) -> None:
        bad = GOOD_CASES.replace("case=1 mode=1 checks=101 cmds=1 beats=48 bp=1",
                                 "case=1 mode=1 checks=101 cmds=1 beats=48 bp=0", 1)
        with self.assertRaises(CdcFailure):
            _parse_bridge_log(bad + f"CDC_SIM_DONE checks={GOOD_TOTAL} cases=13\n")

    def test_unexpected_cfull_rejected(self) -> None:
        bad = GOOD_CASES.replace("case=5 mode=5 checks=105 cmds=1 beats=16 bp=1 cfull=0",
                                 "case=5 mode=5 checks=105 cmds=1 beats=16 bp=1 cfull=1", 1)
        with self.assertRaises(CdcFailure):
            _parse_bridge_log(bad + f"CDC_SIM_DONE checks={GOOD_TOTAL} cases=13\n")

    def test_total_mismatch_rejected(self) -> None:
        with self.assertRaises(CdcFailure):
            _parse_bridge_log(GOOD_CASES + f"CDC_SIM_DONE checks={GOOD_TOTAL + 1} cases=13\n")

    def test_case_count_mismatch_rejected(self) -> None:
        with self.assertRaises(CdcFailure):
            _parse_bridge_log(GOOD_CASES + f"CDC_SIM_DONE checks={GOOD_TOTAL} cases=10\n")

    def test_forbidden_failure_marker_rejected(self) -> None:
        with self.assertRaises(CdcFailure):
            check_cdc._fail_on_patterns(
                GOOD_LOG + "CDC_CASE_FAIL case=2 code=3\n",
                check_cdc.SIM_FORBIDDEN,
                "test",
            )

    def test_missing_or_empty_vcd_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.vcd"
            empty = Path(tmp) / "empty.vcd"
            empty.write_bytes(b"")
            with self.assertRaises(CdcFailure):
                check_cdc._require_vcd(missing, "test")
            with self.assertRaises(CdcFailure):
                check_cdc._require_vcd(empty, "test")


if __name__ == "__main__":
    unittest.main()
