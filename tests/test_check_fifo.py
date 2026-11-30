#!/usr/bin/env python3
"""Unit tests for the V3-T02 asynchronous FIFO gate parser.

Only pure log validation is exercised here; the real toolchain runs happen in
``scripts/check_fifo.py all``. Nothing here proves RTL behaviour.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_fifo
from check_fifo import FifoFailure, _parse_sim_log


GOOD_LOG = (
    "ASYNC_FIFO_CASE_PASS case=2 depth=2 checks=41\n"
    "ASYNC_FIFO_CASE_PASS case=4 depth=4 checks=53\n"
    "ASYNC_FIFO_SIM_DONE checks=94 depth2=41 depth4=53\n"
)


class SimLogTests(unittest.TestCase):
    def test_good_log(self) -> None:
        self.assertEqual(_parse_sim_log(GOOD_LOG), (94, 41, 53))

    def test_missing_done_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                "ASYNC_FIFO_CASE_PASS case=2 depth=2 checks=41\n"
                "ASYNC_FIFO_CASE_PASS case=4 depth=4 checks=53\n"
            )

    def test_duplicate_done_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(GOOD_LOG + GOOD_LOG.splitlines()[-1] + "\n")

    def test_missing_case_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                "ASYNC_FIFO_CASE_PASS case=2 depth=2 checks=41\n"
                "ASYNC_FIFO_SIM_DONE checks=41 depth2=41 depth4=0\n"
            )

    def test_depth_mismatch_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                "ASYNC_FIFO_CASE_PASS case=2 depth=2 checks=41\n"
                "ASYNC_FIFO_CASE_PASS case=4 depth=3 checks=53\n"
                "ASYNC_FIFO_SIM_DONE checks=94 depth2=41 depth4=53\n"
            )

    def test_checks_mismatch_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                "ASYNC_FIFO_CASE_PASS case=2 depth=2 checks=41\n"
                "ASYNC_FIFO_CASE_PASS case=4 depth=4 checks=53\n"
                "ASYNC_FIFO_SIM_DONE checks=95 depth2=41 depth4=53\n"
            )

    def test_zero_checks_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                "ASYNC_FIFO_CASE_PASS case=2 depth=2 checks=0\n"
                "ASYNC_FIFO_CASE_PASS case=4 depth=4 checks=53\n"
                "ASYNC_FIFO_SIM_DONE checks=53 depth2=0 depth4=53\n"
            )

    def test_forbidden_failure_marker_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            check_fifo._fail_on_patterns(
                GOOD_LOG + "ASYNC_FIFO_FAIL case=2 code=3\n",
                check_fifo.SIM_FORBIDDEN,
                "test",
            )


if __name__ == "__main__":
    unittest.main()
