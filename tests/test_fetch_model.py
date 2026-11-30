#!/usr/bin/env python3
"""V2-T03-B tests for scripts/fetch_model.py.

Covers the fixed source/URL policy, redirect validation, content-addressed
cache behaviour, tamper/size rejection, timeouts, tool-missing and the main()
exit-code contract. No test touches the network: a local fake curl stands in.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import fetch_model
import probe_common
from fetch_model import (
    Artifact,
    FetchError,
    LICENSE_ARTIFACT,
    MAX_REDIRECTS,
    MODEL_ARTIFACT,
    TIMEOUTS,
    Timeouts,
    _redirect_target,
    _validate_https_url,
    fetch_artifact,
    main,
)

FAKE_CURL_SCRIPT = """#!/bin/sh
out=""
hdr=""
while [ $# -gt 0 ]; do
  case "$1" in
    --output) out="$2"; shift 2 ;;
    --dump-header) hdr="$2"; shift 2 ;;
    *) shift ;;
  esac
done
if [ -n "$FAKE_CURL_MARKER" ]; then
  printf 'called\\n' >> "$FAKE_CURL_MARKER"
fi
if [ -n "$FAKE_CURL_SLEEP" ]; then
  sleep "$FAKE_CURL_SLEEP"
fi
if [ -n "$FAKE_CURL_EXIT" ]; then
  if [ -n "$FAKE_CURL_STDERR" ]; then
    printf '%s' "$FAKE_CURL_STDERR" >&2
  fi
  exit "$FAKE_CURL_EXIT"
fi
status="${FAKE_CURL_STATUS:-200}"
{
  printf 'HTTP/1.1 %s Fake\\r\\n' "$status"
  if [ -n "$FAKE_CURL_LOCATION" ]; then
    printf 'Location: %s\\r\\n' "$FAKE_CURL_LOCATION"
  fi
  printf 'Content-Length: 0\\r\\n\\r\\n'
} > "$hdr"
if [ -n "$FAKE_CURL_BODY" ]; then
  cp "$FAKE_CURL_BODY" "$out"
else
  : > "$out"
fi
printf '%s' "$status"
"""

FAST_TIMEOUTS = Timeouts(
    connect_s=10.0, stall_s=30.0, total_s=0.2, runner_grace_s=0.2
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FetchModelTests(unittest.TestCase):
    def test_redirects_share_total_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            budgets = []
            def curl(*args, **kwargs):
                budgets.append(kwargs["timeouts"].total_s)
                return 302 if len(budgets) < 3 else 200
            with mock.patch.object(fetch_model.time, "monotonic",
                                   side_effect=[0, 0, 10, 10, 30, 30, 40]), \
                    mock.patch.object(fetch_model, "_run_curl", side_effect=curl), \
                    mock.patch.object(fetch_model, "_parse_location",
                                      side_effect=["/hop1", "/hop2"]):
                fetch_model._download(MODEL_ARTIFACT.url, path / "part",
                    path / "headers", curl="curl", timeouts=TIMEOUTS,
                    log_path=path / "log", ssl_no_revoke=False)
            self.assertEqual(budgets, [120, 110, 90])

    def test_deadline_rejects_redirect_and_late_success(self) -> None:
        for status in (302, 200):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as temp:
                path = Path(temp)
                with mock.patch.object(fetch_model.time, "monotonic",
                                       side_effect=[0, 0, 120]), \
                        mock.patch.object(fetch_model, "_run_curl",
                                          return_value=status) as curl:
                    with self.assertRaises(FetchError) as caught:
                        fetch_model._download(MODEL_ARTIFACT.url, path / "part",
                            path / "headers", curl="curl", timeouts=TIMEOUTS,
                            log_path=path / "log", ssl_no_revoke=False)
                    self.assertEqual(caught.exception.exit_code, 2)
                    self.assertEqual(curl.call_count, 1)

    def test_shared_deadline_failure_cleans_partial_files(self) -> None:
        artifact = Artifact("deadline.bin", MODEL_ARTIFACT.url, _sha(b"data"), 4)
        def curl(url, destination, headers, **kwargs):
            destination.write_bytes(b"partial")
            headers.write_text("Location: /next\n", encoding="utf-8")
            return 302
        with mock.patch.object(fetch_model.time, "monotonic",
                               side_effect=[0, 0, 120]), mock.patch.object(
                fetch_model, "_run_curl", side_effect=curl):
            with self.assertRaises(FetchError) as caught:
                fetch_artifact(artifact, cache_root=self.cache_root,
                               allow_fetch=True, curl="curl")
        self.assertEqual(caught.exception.exit_code, 2)
        self.assertFalse(list(self.cache_root.rglob("*.part")))
        self.assertFalse(list(self.cache_root.rglob("deadline.bin")))

    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.tmp = Path(self._temp.name)
        self.cache_root = self.tmp / "cache"
        self.fake_curl = self.tmp / "fake_curl"
        self.fake_curl.write_text(FAKE_CURL_SCRIPT, encoding="utf-8")
        self.fake_curl.chmod(0o755)

    def _body(self, data: bytes) -> Path:
        path = self.tmp / "body.bin"
        path.write_bytes(data)
        return path

    def _run(self, func, *args, env=None, **kwargs):
        with mock.patch.dict(os.environ, env or {}):
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.redirect_stderr(io.StringIO()):
                    return func(*args, **kwargs)

    def _assert_error(self, code, contains, func, *args, env=None, **kwargs):
        with self.assertRaises(FetchError) as caught:
            self._run(func, *args, env=env, **kwargs)
        self.assertEqual(caught.exception.exit_code, code)
        self.assertIn(contains, caught.exception.reason)
        return caught.exception

    def _synthetic(self, data: bytes, *, name: str = "synthetic.bin",
                   size: int | None = None) -> Artifact:
        return Artifact(
            name=name,
            url=MODEL_ARTIFACT.url,
            sha256=_sha(data),
            bytes=len(data) if size is None else size,
        )

    # ---- fixed source / constants -------------------------------------

    def test_constants_match_probe_common(self) -> None:
        self.assertEqual(fetch_model.SOURCE_REPO, probe_common.SOURCE_REPO)
        self.assertEqual(fetch_model.SOURCE_COMMIT, probe_common.SOURCE_COMMIT)
        self.assertEqual(
            fetch_model.SOURCE_MODEL_PATH, probe_common.SOURCE_PATH
        )
        self.assertEqual(fetch_model.MODEL_URL, probe_common.MODEL_URL)
        self.assertEqual(fetch_model.LICENSE_URL, probe_common.LICENSE_URL)
        self.assertEqual(
            fetch_model.EXPECTED_MODEL_SHA256,
            probe_common.EXPECTED_MODEL_SHA256,
        )
        self.assertEqual(
            fetch_model.EXPECTED_MODEL_BYTES,
            probe_common.EXPECTED_MODEL_BYTES,
        )
        self.assertEqual(
            fetch_model.EXPECTED_LICENSE_SHA256,
            probe_common.EXPECTED_LICENSE_SHA256,
        )
        self.assertEqual(fetch_model.EXPECTED_LICENSE_BYTES, 11358)
        self.assertEqual(fetch_model.LICENSE_ID, "Apache-2.0")
        self.assertEqual(fetch_model.SOURCE_LICENSE_PATH, "LICENSE")
        self.assertEqual(LICENSE_ARTIFACT.name, "LICENSE.tflite-micro")

    def test_fixed_urls(self) -> None:
        self.assertEqual(
            fetch_model.MODEL_URL,
            "https://raw.githubusercontent.com/tensorflow/tflite-micro/"
            "18aec279a0f35af82e4543feae00e1c87a75c8bf/"
            "tensorflow/lite/micro/examples/hello_world/models/"
            "hello_world_int8.tflite",
        )
        self.assertEqual(
            fetch_model.LICENSE_URL,
            "https://raw.githubusercontent.com/tensorflow/tflite-micro/"
            "18aec279a0f35af82e4543feae00e1c87a75c8bf/LICENSE",
        )

    def test_timeout_constants(self) -> None:
        self.assertEqual(TIMEOUTS, Timeouts(10.0, 30.0, 120.0, 10.0))
        self.assertEqual(MAX_REDIRECTS, 5)

    # ---- URL and redirect policy --------------------------------------

    def test_validate_url_accepts_fixed(self) -> None:
        self.assertEqual(
            _validate_https_url(fetch_model.MODEL_URL),
            fetch_model.MODEL_URL,
        )
        self.assertEqual(
            _validate_https_url(fetch_model.LICENSE_URL),
            fetch_model.LICENSE_URL,
        )

    def test_validate_url_rejects(self) -> None:
        cases = {
            "http://raw.githubusercontent.com/tensorflow/tflite-micro/x":
                "not HTTPS",
            "https://example.com/tensorflow/tflite-micro/x":
                "host not allowed",
            "https://raw.githubusercontent.com.evil.example/x":
                "host not allowed",
            "https://raw.githubusercontent.com:8443/x": "port not allowed",
            "https://user@raw.githubusercontent.com/x": "userinfo",
        }
        for url, reason in cases.items():
            with self.subTest(url=url):
                with self.assertRaises(FetchError) as caught:
                    _validate_https_url(url)
                self.assertEqual(caught.exception.exit_code, 1)
                self.assertIn(reason, caught.exception.reason)

    def test_redirect_target(self) -> None:
        current = fetch_model.MODEL_URL
        self.assertEqual(
            _redirect_target(current, "/new/path", {current}),
            "https://raw.githubusercontent.com/new/path",
        )
        with self.assertRaises(FetchError) as caught:
            _redirect_target(current, "http://raw.githubusercontent.com/x",
                             {current})
        self.assertIn("not HTTPS", caught.exception.reason)
        with self.assertRaises(FetchError) as caught:
            _redirect_target(current, "https://example.com/x", {current})
        self.assertIn("host not allowed", caught.exception.reason)
        with self.assertRaises(FetchError) as caught:
            _redirect_target(current, current, {current})
        self.assertIn("redirect loop", caught.exception.reason)

    # ---- cache behaviour ----------------------------------------------

    def _target(self, artifact: Artifact) -> Path:
        return self.cache_root / "sha256" / artifact.sha256 / artifact.name

    def test_cache_hit_does_not_use_tool(self) -> None:
        data = b"cached-bytes"
        artifact = self._synthetic(data)
        target = self._target(artifact)
        target.parent.mkdir(parents=True)
        target.write_bytes(data)
        path = self._run(
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=True,
            curl=str(self.tmp / "missing-curl"),
        )
        self.assertEqual(path, target)

    def test_corrupted_cache_not_repaired(self) -> None:
        data = b"cached-bytes"
        artifact = self._synthetic(data)
        target = self._target(artifact)
        target.parent.mkdir(parents=True)
        target.write_bytes(data + b"tampered")
        marker = self.tmp / "marker"
        self._assert_error(
            1,
            "size mismatch",
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=True,
            curl=str(self.fake_curl),
            env={"FAKE_CURL_MARKER": str(marker),
                 "FAKE_CURL_BODY": str(self._body(data))},
        )
        self.assertFalse(marker.exists())
        self.assertEqual(target.read_bytes(), data + b"tampered")

    def test_corrupted_cache_offline_is_integrity_failure(self) -> None:
        data = b"cached-bytes"
        artifact = self._synthetic(data)
        target = self._target(artifact)
        target.parent.mkdir(parents=True)
        target.write_bytes(b"wrong")
        self._assert_error(
            1,
            "size mismatch",
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=False,
            curl=str(self.fake_curl),
        )

    def test_offline_miss(self) -> None:
        artifact = self._synthetic(b"payload")
        marker = self.tmp / "marker"
        self._assert_error(
            3,
            "offline cache miss",
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=False,
            curl=str(self.fake_curl),
            env={"FAKE_CURL_MARKER": str(marker)},
        )
        self.assertFalse(marker.exists())
        self.assertFalse(self._target(artifact).parent.exists())

    def test_relative_cache_root_fetches_absolute_output(self) -> None:
        data = b"relative-cache-bytes"
        artifact = self._synthetic(data)
        previous = os.getcwd()
        os.chdir(self.tmp)
        try:
            path = self._run(
                fetch_artifact,
                artifact,
                cache_root=Path("cache"),
                allow_fetch=True,
                curl=str(self.fake_curl),
                env={"FAKE_CURL_BODY": str(self._body(data))},
            )
        finally:
            os.chdir(previous)
        self.assertTrue(path.is_absolute())
        self.assertEqual(path, self._target(artifact))
        self.assertEqual(path.read_bytes(), data)

    def test_fetch_success_and_atomic_layout(self) -> None:
        data = b"model-bytes-for-test"
        artifact = self._synthetic(data)
        path = self._run(
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=True,
            curl=str(self.fake_curl),
            env={"FAKE_CURL_BODY": str(self._body(data))},
        )
        self.assertEqual(path, self._target(artifact))
        self.assertEqual(path.read_bytes(), data)
        self.assertFalse(
            (path.parent / (artifact.name + ".part")).exists()
        )
        self.assertFalse(
            (path.parent / (artifact.name + ".headers.part")).exists()
        )
        self.assertTrue(
            (self.cache_root / "logs" / f"fetch_{artifact.name}.log").is_file()
        )

    def test_fetch_stale_part_removed(self) -> None:
        data = b"fresh"
        artifact = self._synthetic(data)
        target = self._target(artifact)
        target.parent.mkdir(parents=True)
        (target.parent / (artifact.name + ".part")).write_bytes(b"stale")
        (target.parent / (artifact.name + ".headers.part")).write_bytes(
            b"stale"
        )
        path = self._run(
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=True,
            curl=str(self.fake_curl),
            env={"FAKE_CURL_BODY": str(self._body(data))},
        )
        self.assertEqual(path.read_bytes(), data)
        self.assertFalse((target.parent / (artifact.name + ".part")).exists())

    def test_fetch_size_mismatch(self) -> None:
        data = b"short"
        artifact = self._synthetic(data, size=len(data) + 1)
        self._assert_error(
            1,
            "size mismatch",
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=True,
            curl=str(self.fake_curl),
            env={"FAKE_CURL_BODY": str(self._body(data))},
        )
        target = self._target(artifact)
        self.assertFalse(target.exists())
        self.assertFalse((target.parent / (artifact.name + ".part")).exists())

    def test_fetch_sha_mismatch(self) -> None:
        data = b"payload"
        artifact = Artifact(
            name="synthetic.bin",
            url=MODEL_ARTIFACT.url,
            sha256="0" * 64,
            bytes=len(data),
        )
        self._assert_error(
            1,
            "sha256 mismatch",
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=True,
            curl=str(self.fake_curl),
            env={"FAKE_CURL_BODY": str(self._body(data))},
        )
        self.assertFalse(self._target(artifact).exists())

    def test_fetch_http_error(self) -> None:
        data = b"payload"
        artifact = self._synthetic(data)
        self._assert_error(
            1,
            "unexpected HTTP status 404",
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=True,
            curl=str(self.fake_curl),
            env={"FAKE_CURL_STATUS": "404"},
        )
        self.assertFalse(self._target(artifact).exists())

    def test_fetch_illegal_redirect_scheme(self) -> None:
        data = b"payload"
        artifact = self._synthetic(data)
        self._assert_error(
            1,
            "not HTTPS",
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=True,
            curl=str(self.fake_curl),
            env={
                "FAKE_CURL_STATUS": "302",
                "FAKE_CURL_LOCATION": "http://raw.githubusercontent.com/x",
            },
        )
        self.assertFalse(self._target(artifact).exists())

    def test_fetch_cross_host_redirect(self) -> None:
        data = b"payload"
        artifact = self._synthetic(data)
        self._assert_error(
            1,
            "host not allowed",
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=True,
            curl=str(self.fake_curl),
            env={
                "FAKE_CURL_STATUS": "302",
                "FAKE_CURL_LOCATION": "https://example.com/x",
            },
        )

    def test_fetch_redirect_loop(self) -> None:
        data = b"payload"
        artifact = self._synthetic(data)
        self._assert_error(
            1,
            "redirect loop",
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=True,
            curl=str(self.fake_curl),
            env={
                "FAKE_CURL_STATUS": "302",
                "FAKE_CURL_LOCATION": MODEL_ARTIFACT.url,
            },
        )

    def test_fetch_curl_timeout_exit(self) -> None:
        artifact = self._synthetic(b"payload")
        self._assert_error(
            2,
            "timeout",
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=True,
            curl=str(self.fake_curl),
            env={"FAKE_CURL_EXIT": "28"},
        )
        target = self._target(artifact)
        self.assertFalse((target.parent / (artifact.name + ".part")).exists())

    def test_fetch_runner_timeout_kills_and_cleans(self) -> None:
        artifact = self._synthetic(b"payload")
        started = time.monotonic()
        self._assert_error(
            2,
            "timeout",
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=True,
            curl=str(self.fake_curl),
            timeouts=FAST_TIMEOUTS,
            env={"FAKE_CURL_SLEEP": "5"},
        )
        self.assertLess(time.monotonic() - started, 4.0)
        target = self._target(artifact)
        self.assertFalse((target.parent / (artifact.name + ".part")).exists())

    def test_fetch_tool_missing(self) -> None:
        artifact = self._synthetic(b"payload")
        self._assert_error(
            3,
            "curl tool missing",
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=True,
            curl=str(self.tmp / "no-such-curl"),
        )
        target = self._target(artifact)
        self.assertFalse((target.parent / (artifact.name + ".part")).exists())

    def test_fetch_other_curl_exit(self) -> None:
        artifact = self._synthetic(b"payload")
        self._assert_error(
            1,
            "curl failed",
            fetch_artifact,
            artifact,
            cache_root=self.cache_root,
            allow_fetch=True,
            curl=str(self.fake_curl),
            env={"FAKE_CURL_EXIT": "6", "FAKE_CURL_STDERR": "resolve failed"},
        )

    # ---- main() integration -------------------------------------------

    def test_main_offline_miss(self) -> None:
        code = self._run(
            main,
            ["--offline", "--cache-root", str(self.cache_root)],
        )
        self.assertEqual(code, 3)

    def test_main_fetch_rejects_wrong_model(self) -> None:
        body = self._body(b"not the model")
        marker = self.tmp / "marker"
        code = self._run(
            main,
            [
                "--fetch",
                "--cache-root",
                str(self.cache_root),
                "--curl",
                str(self.fake_curl),
            ],
            env={
                "FAKE_CURL_BODY": str(body),
                "FAKE_CURL_MARKER": str(marker),
            },
        )
        self.assertEqual(code, 1)
        target = (
            self.cache_root
            / "sha256"
            / fetch_model.EXPECTED_MODEL_SHA256
            / fetch_model.MODEL_ARTIFACT.name
        )
        self.assertFalse(target.exists())
        self.assertFalse(
            (target.parent / (target.name + ".part")).exists()
        )
        self.assertFalse(
            (target.parent / (target.name + ".headers.part")).exists()
        )

    def test_main_mutually_exclusive_modes(self) -> None:
        code = self._run(
            main,
            [
                "--fetch",
                "--offline",
                "--cache-root",
                str(self.cache_root),
                "--curl",
                str(self.fake_curl),
            ],
        )
        self.assertEqual(code, 3)


if __name__ == "__main__":
    unittest.main()
