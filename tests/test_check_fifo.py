#!/usr/bin/env python3
"""Unit tests for the V3-T02 asynchronous FIFO gate parser.

Only pure log validation is exercised here; the real toolchain runs happen in
``scripts/check_fifo.py all``. Nothing here proves RTL behaviour.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_fifo
from check_fifo import FifoFailure, _parse_sim_log


def case_log(
    case: int,
    depth: int,
    checks: int,
    overlap: int,
    same_edge: int,
    expect_same_edge: int,
    w_times: tuple[int, ...],
    r_times: tuple[int, ...],
) -> str:
    lines = []
    for timestamp in w_times:
        lines.append(
            f"ASYNC_FIFO_DEBUG case={case} w_accept t={timestamp}\n"
        )
    for timestamp in r_times:
        lines.append(
            f"ASYNC_FIFO_DEBUG case={case} r_accept t={timestamp}\n"
        )
    lines.append(
        f"ASYNC_FIFO_CASE_PASS case={case} depth={depth} checks={checks} "
        f"overlap={overlap} same_edge={same_edge} "
        f"expect_same_edge={expect_same_edge}\n"
    )
    return "".join(lines)


def done_line(total: int, d2: int, d4: int, d8: int) -> str:
    return (
        f"ASYNC_FIFO_SIM_DONE checks={total} depth2={d2} depth4={d4} "
        f"depth8={d8}\n"
    )


def good_case(
    case: int,
    checks: int,
    same_edge: int,
    expect_same_edge: int,
    w_times: tuple[int, ...],
    r_times: tuple[int, ...],
) -> str:
    return case_log(
        case,
        case,
        checks,
        2,
        same_edge,
        expect_same_edge,
        w_times,
        r_times,
    )


GOOD_LOG = (
    good_case(2, 94, 0, 0, (2145000,), (2150000,))
    + good_case(4, 126, 0, 0, (3339000,), (3338000,))
    + good_case(8, 190, 1, 1, (3705000,), (3705000,))
    + done_line(410, 94, 126, 190)
)


class SimLogTests(unittest.TestCase):
    def test_good_log(self) -> None:
        self.assertEqual(_parse_sim_log(GOOD_LOG), (410, 94, 126))

    def test_missing_done_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(GOOD_LOG.rsplit("\n", 2)[0] + "\n")

    def test_duplicate_done_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(GOOD_LOG + GOOD_LOG.splitlines()[-1] + "\n")

    def test_missing_case_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                good_case(2, 94, 0, 0, (2145000,), (2150000,))
                + done_line(94, 94, 0, 0)
            )

    def test_depth_mismatch_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                good_case(2, 94, 0, 0, (2145000,), (2150000,))
                + case_log(4, 3, 126, 2, 0, 0, (3339000,), (3338000,))
                + good_case(8, 190, 1, 1, (3705000,), (3705000,))
                + done_line(410, 94, 126, 190)
            )

    def test_depth5_label_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                good_case(2, 94, 0, 0, (2145000,), (2150000,))
                + good_case(4, 126, 0, 0, (3339000,), (3338000,))
                + case_log(5, 5, 190, 2, 1, 1, (3705000,), (3705000,))
                + done_line(410, 94, 126, 190)
            )

    def test_checks_mismatch_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                good_case(2, 94, 0, 0, (2145000,), (2150000,))
                + good_case(4, 126, 0, 0, (3339000,), (3338000,))
                + good_case(8, 190, 1, 1, (3705000,), (3705000,))
                + done_line(411, 94, 126, 190)
            )

    def test_done_depth8_mismatch_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                good_case(2, 94, 0, 0, (2145000,), (2150000,))
                + good_case(4, 126, 0, 0, (3339000,), (3338000,))
                + good_case(8, 190, 1, 1, (3705000,), (3705000,))
                + done_line(410, 94, 126, 189)
            )

    def test_zero_checks_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                good_case(2, 0, 0, 0, (2145000,), (2150000,))
                + good_case(4, 126, 0, 0, (3339000,), (3338000,))
                + good_case(8, 190, 1, 1, (3705000,), (3705000,))
                + done_line(316, 0, 126, 190)
            )

    def test_zero_overlap_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                case_log(2, 2, 94, 0, 0, 0, (2145000,), (2150000,))
                + good_case(4, 126, 0, 0, (3339000,), (3338000,))
                + good_case(8, 190, 1, 1, (3705000,), (3705000,))
                + done_line(410, 94, 126, 190)
            )

    def test_same_edge_case_without_coverage_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                good_case(2, 94, 0, 0, (2145000,), (2150000,))
                + good_case(4, 126, 0, 0, (3339000,), (3338000,))
                + good_case(8, 190, 0, 1, (3705000,), (3705001,))
                + done_line(410, 94, 126, 190)
            )

    def test_same_edge_case_flag_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                good_case(2, 94, 0, 0, (2145000,), (2150000,))
                + good_case(4, 126, 0, 0, (3339000,), (3338000,))
                + good_case(8, 190, 1, 0, (3705000,), (3705000,))
                + done_line(410, 94, 126, 190)
            )

    def test_async_case_with_same_edge_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                good_case(2, 94, 1, 0, (2145000,), (2145000,))
                + good_case(4, 126, 0, 0, (3339000,), (3338000,))
                + good_case(8, 190, 1, 1, (3705000,), (3705000,))
                + done_line(410, 94, 126, 190)
            )

    def test_async_case_expect_flag_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                good_case(2, 94, 0, 1, (2145000,), (2150000,))
                + good_case(4, 126, 0, 0, (3339000,), (3338000,))
                + good_case(8, 190, 1, 1, (3705000,), (3705000,))
                + done_line(410, 94, 126, 190)
            )

    def test_malformed_case_line_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                "ASYNC_FIFO_DEBUG case=2 w_accept t=2145000\n"
                "ASYNC_FIFO_DEBUG case=2 r_accept t=2150000\n"
                "ASYNC_FIFO_CASE_PASS case=2 depth=2 checks=94 overlap=2\n"
                + GOOD_LOG.split("ASYNC_FIFO_CASE_PASS", 2)[2]
            )

    def test_missing_accept_timestamps_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                "ASYNC_FIFO_CASE_PASS case=2 depth=2 checks=94 overlap=2 "
                "same_edge=0 expect_same_edge=0\n"
                + good_case(4, 126, 0, 0, (3339000,), (3338000,))
                + good_case(8, 190, 1, 1, (3705000,), (3705000,))
                + done_line(410, 94, 126, 190)
            )

    def test_accept_timestamps_must_match_same_edge(self) -> None:
        with self.assertRaises(FifoFailure):
            _parse_sim_log(
                good_case(2, 94, 0, 0, (2145000,), (2150000,))
                + good_case(4, 126, 0, 0, (3339000,), (3338000,))
                + good_case(8, 190, 1, 1, (3705000,), (3706000,))
                + done_line(410, 94, 126, 190)
            )

    def test_forbidden_failure_marker_rejected(self) -> None:
        with self.assertRaises(FifoFailure):
            check_fifo._fail_on_patterns(
                GOOD_LOG + "ASYNC_FIFO_FAIL case=2 code=3\n",
                check_fifo.SIM_FORBIDDEN,
                "test",
            )

    def test_error_markers_rejected_on_both_paths(self) -> None:
        for text in (
            "ERROR: injected scoreboard mismatch\n",
            "ERROR injected scoreboard mismatch\n",
            "%Error: injected scoreboard mismatch\n",
        ):
            for patterns in (
                check_fifo.SIM_FORBIDDEN,
                check_fifo.SIM4_FORBIDDEN,
            ):
                with self.assertRaises(FifoFailure):
                    check_fifo._fail_on_patterns(text, patterns, "test")

    def test_missing_or_empty_vcd_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.vcd"
            empty = Path(tmp) / "empty.vcd"
            empty.write_bytes(b"")
            with self.assertRaises(FifoFailure):
                check_fifo._require_nonempty_vcd(missing, "test")
            with self.assertRaises(FifoFailure):
                check_fifo._require_nonempty_vcd(empty, "test")


if __name__ == "__main__":
    unittest.main()
