#!/usr/bin/env python3
"""V2-T04-B tests for scripts/gen_layer_data.py (host data generator)."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_export as ce
import gen_layer_data as gen

PACKAGE = ROOT / "build" / "export_e09"
PACKAGE_AVAILABLE = (PACKAGE / "dense_1_manifest.json").is_file()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _swap_rows(rows):
    out = [list(r) for r in rows]
    out[0], out[1] = out[1], out[0]
    return out


def _mutated_package(source: Path, target: Path) -> None:
    shutil.copytree(source, target)
    for name in ("dense_1_input_p16.bin", "dense_1_output_p16.bin"):
        data = bytearray((target / name).read_bytes())
        data[0:16], data[16:32] = data[16:32], data[0:16]
        (target / name).write_bytes(bytes(data))
    reference = ce.load_strict_json(
        (target / "dense_1_reference.json").read_bytes(),
        "dense_1_reference.json")
    reference["input"]["activation"]["rows"] = _swap_rows(
        reference["input"]["activation"]["rows"])
    for key in ("raw_accum", "corrected_accum", "biased_accum",
                "exact_rational_output", "reference_output",
                "interpreter_output"):
        reference["output"][key]["rows"] = _swap_rows(
            reference["output"][key]["rows"])
    (target / "dense_1_reference.json").write_bytes(
        ce.canonical_bytes(reference))
    manifest = ce.load_strict_json(
        (target / "dense_1_manifest.json").read_bytes(),
        "dense_1_manifest.json")
    for name, key in (("dense_1_input_p16.bin", "input_p16"),
                      ("dense_1_output_p16.bin", "output_p16")):
        manifest["tensors"][key]["sha256"] = _sha(target / name)
    for item in manifest["artifacts"]:
        item["bytes"] = (target / item["name"]).stat().st_size
        item["sha256"] = _sha(target / item["name"])
    manifest_bytes = ce.canonical_bytes(manifest)
    (target / "dense_1_manifest.json").write_bytes(manifest_bytes)
    (target / "manifest.sha256").write_text(
        f"{hashlib.sha256(manifest_bytes).hexdigest()}  "
        "dense_1_manifest.json\n", encoding="utf-8")


class BaselineTests(unittest.TestCase):
    def test_baseline_constants(self) -> None:
        self.assertEqual(gen.BASELINE_ID, "v2-t03-payload-baseline/1")
        self.assertEqual(len(gen.BASELINE_PAYLOADS), 8)
        self.assertEqual(gen.BASELINE_PAYLOADS["dense_1_weights.bin"][0], 256)
        self.assertEqual(
            gen.BASELINE_PAYLOADS["dense_1_input_p16.bin"][1],
            "450bb4ea94155970a3eba246d6b790d7b9386efeeddfc2fdae17ba43b3e5dee0")
        self.assertEqual(
            gen.BASELINE_PAYLOADS["dense_1_reference.json"][0], 11229)


@unittest.skipUnless(PACKAGE_AVAILABLE, "accepted export package is missing")
class GeneratorTests(unittest.TestCase):
    def test_generate_data_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "data"
            code = gen.main([
                "--package-dir", str(PACKAGE),
                "--output-dir", str(out),
            ])
            self.assertEqual(code, 0)
            self.assertTrue((out / "layer_data.h").is_file())
            provenance = json.loads(
                (out / "layer_data.json").read_text(encoding="utf-8"))
            self.assertEqual(provenance["baseline_id"], gen.BASELINE_ID)
            self.assertEqual(len(provenance["payloads"]), 8)
            self.assertEqual(
                {item["name"] for item in provenance["payloads"]},
                set(gen.BASELINE_PAYLOADS))
            header = (out / "layer_data.h").read_text(encoding="utf-8")
            self.assertIn("kLayerWeightsB[256]", header)
            self.assertIn("kLayerRawRef[256]", header)
            self.assertIn("kLayerQuantizedMultiplier = 1561796795u", header)

    def test_swapped_package_rejected_before_host_validate(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            package = temp / "package"
            _mutated_package(PACKAGE, package)
            # The package is internally self-consistent after the row swap;
            # only the accepted payload baseline can reject it.
            ce.verify_package(package)
            out = temp / "data"
            with mock.patch.object(
                gen, "_run_host_validate",
                side_effect=AssertionError("host validator must not run"),
            ):
                code = gen.main([
                    "--package-dir", str(package),
                    "--output-dir", str(out),
                ])
            self.assertEqual(code, 1)
            self.assertFalse(out.exists())

    def test_non_empty_output_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "data"
            out.mkdir()
            (out / "keep.txt").write_text("keep", encoding="utf-8")
            code = gen.main([
                "--package-dir", str(PACKAGE),
                "--output-dir", str(out),
            ])
            self.assertEqual(code, 1)
            self.assertEqual((out / "keep.txt").read_text(encoding="utf-8"),
                             "keep")

    def test_bad_snapshot_not_repaired_by_later_good_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            package = temp / "package"
            _mutated_package(PACKAGE, package)
            bad = ce.verify_package(package)
            shutil.copytree(PACKAGE, package, dirs_exist_ok=True)
            with mock.patch.object(gen.ce, "verify_package", return_value=bad), \
                    mock.patch.object(gen, "_run_host_validate") as host:
                self.assertEqual(gen.main([
                    "--package-dir", str(package),
                    "--output-dir", str(temp / "data")]), 1)
                host.assert_not_called()
            self.assertFalse((temp / "data").exists())

    def test_good_snapshot_survives_later_file_swap(self) -> None:
        good = ce.verify_package(PACKAGE)
        expected_header, expected_meta = gen._build_outputs(
            good.manifest, good.reference, good.payloads)
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            package = temp / "package"
            _mutated_package(PACKAGE, package)
            with mock.patch.object(gen.ce, "verify_package", return_value=good), \
                    mock.patch.object(gen, "_run_host_validate", return_value=0):
                self.assertEqual(gen.main([
                    "--package-dir", str(package),
                    "--output-dir", str(temp / "data")]), 0)
            self.assertEqual((temp / "data/layer_data.h").read_text(
                encoding="utf-8"), expected_header)
            self.assertEqual(json.loads((temp / "data/layer_data.json").read_text(
                encoding="utf-8")), expected_meta)


if __name__ == "__main__":
    unittest.main()
