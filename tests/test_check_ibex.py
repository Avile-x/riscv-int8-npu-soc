#!/usr/bin/env python3
"""Negative-path tests for the V2-T01 Ibex baseline gate.

These tests replace the Verilator-built simulator with a small executable
script so the gate's acceptance/rejection logic is exercised without a
multi-minute RTL build. The real simulator is only accepted in
``scripts/check_ibex.py all``; nothing here proves CPU behaviour.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_ibex
from check_ibex import (
    IbexGateFailure,
    IbexTimeout,
    ToolMissing,
    _verify_manifest,
    run_baseline,
)

LOCK = {
    "firmware": {"expected_checks": 65},
    "simulation": {
        "termination_marker": "Terminating simulation by software request.",
        "min_cycles": 100,
        "min_instructions": 100,
        "meminit_arg": "--meminit=ram,{elf}",
    },
}

CONSOLE_OK = """\
print("Simulation of Ibex")
print("Terminating simulation by software request.")
print("Cycles: 2716")
print("Instructions Retired: 1426")
"""


def _state() -> check_ibex.DependencyState:
    return check_ibex.DependencyState(
        lock=LOCK,
        lock_sha256="0" * 64,
        ibex_root=Path("/nonexistent-ibex"),
        gcc=Path("/bin/true"),
        assembler=Path("/bin/true"),
        readelf=Path("/bin/true"),
        nm=Path("/bin/true"),
        b_dirs=(),
        libelf_include=Path("/usr/include"),
        libelf_lib=Path("/usr/lib"),
        verilator=Path("/bin/true"),
        verilator_version="test",
        gcc_version="test",
        assembler_version="test",
    )


class RunBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ibex_gate_test_"))
        self.build = self.tmp / "build"
        (self.build / "obj_dir").mkdir(parents=True)
        self.elf = self.build / "firmware" / "ibex_smoke.elf"
        self.elf.parent.mkdir()
        self.elf.write_bytes(b"not a real ELF")
        self.sim = self.build / "obj_dir" / "Vibex_simple_system"
        self._saved_state = check_ibex._RESOLVED
        self._saved_run = check_ibex._LAST_RUN
        self._saved_timeout = check_ibex.RUN_TIMEOUT_S
        check_ibex._RESOLVED = _state()
        check_ibex._LAST_RUN = None

    def tearDown(self) -> None:
        check_ibex._RESOLVED = self._saved_state
        check_ibex._LAST_RUN = self._saved_run
        check_ibex.RUN_TIMEOUT_S = self._saved_timeout
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _script(self, body: str) -> None:
        self.sim.write_text(
            "#!/usr/bin/env python3\n" + textwrap.dedent(body),
            encoding="utf-8",
        )
        self.sim.chmod(0o755)

    def _accepting_sim(self) -> None:
        self._script(
            CONSOLE_OK
            + 'open("ibex_simple_system.log", "w").write('
            '"IBEX_SMOKE_PASS checks=65\\n")\n'
        )

    def test_accepts_exact_protocol_from_simulator_log(self) -> None:
        self._accepting_sim()
        run_baseline(self.build, self.elf)
        assert check_ibex._LAST_RUN is not None
        self.assertEqual(check_ibex._LAST_RUN["checks"], 65)
        self.assertEqual(check_ibex._LAST_RUN["cycles"], 2716)
        self.assertEqual(check_ibex._LAST_RUN["instructions"], 1426)
        meta = json.loads(
            (self.build / "ibex_run.json").read_text(encoding="utf-8")
        )
        self.assertEqual(meta["elf_sha256"], check_ibex._sha256(self.elf))

    def test_rejects_pass_printed_only_to_stdout(self) -> None:
        self._script(
            CONSOLE_OK + 'print("IBEX_SMOKE_PASS checks=65")\n'
        )
        with self.assertRaises(IbexGateFailure) as ctx:
            run_baseline(self.build, self.elf)
        self.assertIn("no SimCtrl output log", str(ctx.exception))

    def test_rejects_missing_termination_marker(self) -> None:
        self._script(
            'print("Simulation of Ibex")\n'
            'print("Cycles: 2716")\n'
            'print("Instructions Retired: 1426")\n'
            'open("ibex_simple_system.log", "w").write('
            '"IBEX_SMOKE_PASS checks=65\\n")\n'
        )
        with self.assertRaises(IbexGateFailure) as ctx:
            run_baseline(self.build, self.elf)
        self.assertIn("termination marker", str(ctx.exception))

    def test_rejects_duplicate_pass_markers(self) -> None:
        self._script(
            CONSOLE_OK
            + 'open("ibex_simple_system.log", "w").write('
            '"IBEX_SMOKE_PASS checks=65\\nIBEX_SMOKE_PASS checks=65\\n")\n'
        )
        with self.assertRaises(IbexGateFailure):
            run_baseline(self.build, self.elf)

    def test_rejects_failure_marker(self) -> None:
        self._script(
            CONSOLE_OK
            + 'open("ibex_simple_system.log", "w").write('
            '"IBEX_SMOKE_PASS checks=65\\nIBEX_SMOKE_FAIL status=9\\n")\n'
        )
        with self.assertRaises(IbexGateFailure) as ctx:
            run_baseline(self.build, self.elf)
        self.assertIn("IBEX_SMOKE_FAIL", str(ctx.exception))

    def test_rejects_wrong_check_count(self) -> None:
        self._script(
            CONSOLE_OK
            + 'open("ibex_simple_system.log", "w").write('
            '"IBEX_SMOKE_PASS checks=64\\n")\n'
        )
        with self.assertRaises(IbexGateFailure):
            run_baseline(self.build, self.elf)

    def test_rejects_nonzero_simulator_exit(self) -> None:
        self._script(
            CONSOLE_OK
            + 'open("ibex_simple_system.log", "w").write('
            '"IBEX_SMOKE_PASS checks=65\\n")\n'
            "raise SystemExit(1)\n"
        )
        with self.assertRaises(IbexGateFailure) as ctx:
            run_baseline(self.build, self.elf)
        self.assertIn("exit 1", str(ctx.exception))

    def test_rejects_missing_performance_counters(self) -> None:
        self._script(
            'print("Simulation of Ibex")\n'
            'print("Terminating simulation by software request.")\n'
            'open("ibex_simple_system.log", "w").write('
            '"IBEX_SMOKE_PASS checks=65\\n")\n'
        )
        with self.assertRaises(IbexGateFailure) as ctx:
            run_baseline(self.build, self.elf)
        self.assertIn("performance counters", str(ctx.exception))

    def test_timeout_is_bounded_and_reported(self) -> None:
        self._script("import time\ntime.sleep(30)\n")
        check_ibex.RUN_TIMEOUT_S = 0.5
        with self.assertRaises(IbexTimeout):
            run_baseline(self.build, self.elf)
        timeout_log = (self.build / "run" / "console.log").read_text(
            encoding="utf-8"
        )
        self.assertIn("TIMEOUT after 0.5s", timeout_log)
        self.assertIn("cleanup_scope:", timeout_log)

    def test_rejects_missing_simulator(self) -> None:
        with self.assertRaises(ToolMissing):
            run_baseline(self.build, self.elf)

    def test_rejects_missing_or_empty_elf(self) -> None:
        self._accepting_sim()
        self.elf.unlink()
        with self.assertRaises(IbexGateFailure):
            run_baseline(self.build, self.elf)


class ManifestTests(unittest.TestCase):
    def test_manifest_detects_hash_drift_and_missing_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "present.sv").write_text("module m; endmodule\n")
            good = check_ibex._sha256(root / "present.sv")
            _verify_manifest(
                root,
                [{"fs_path": "@IBEX@/present.sv", "sha256": good}],
                "probe",
            )
            with self.assertRaises(IbexGateFailure):
                _verify_manifest(
                    root,
                    [{"fs_path": "@IBEX@/present.sv", "sha256": "0" * 64}],
                    "probe",
                )
            with self.assertRaises(IbexGateFailure):
                _verify_manifest(
                    root,
                    [{"fs_path": "@IBEX@/absent.sv", "sha256": good}],
                    "probe",
                )


class ExitCodeTests(unittest.TestCase):
    def test_main_maps_timeout_blocked_and_gate_failures(self) -> None:
        saved_verify = check_ibex.verify_dependencies
        saved_argv = sys.argv

        def raising(exc: Exception):
            def _stub(_lock_path: Path) -> None:
                raise exc

            return _stub

        try:
            sys.argv = ["check_ibex.py", "deps"]
            check_ibex.verify_dependencies = raising(ToolMissing("missing"))
            self.assertEqual(check_ibex.main(), 3)
            check_ibex.verify_dependencies = raising(IbexTimeout("slow"))
            self.assertEqual(check_ibex.main(), 2)
            check_ibex.verify_dependencies = raising(IbexGateFailure("bad"))
            self.assertEqual(check_ibex.main(), 1)
            check_ibex.verify_dependencies = lambda _lock_path: None
            self.assertEqual(check_ibex.main(), 0)
        finally:
            check_ibex.verify_dependencies = saved_verify
            sys.argv = saved_argv


if __name__ == "__main__":
    unittest.main()
