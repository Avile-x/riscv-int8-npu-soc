#!/usr/bin/env python3
"""V2-T03-B fixed-source model fetcher (D-08 local scope).

Only ``--fetch`` may use the network. Every byte is verified against the
fixed size and SHA-256 from D-05 before it is moved into the content-addressed
cache; existing cache files are never overwritten or silently repaired.

Exit codes: 0 success, 1 integrity/redirect failure, 2 timeout, 3 tool or
offline-cache/environment failure.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence
from urllib.parse import urljoin, urlsplit

from runner_common import run_and_log

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_ROOT = ROOT / "build" / "model_cache"

SOURCE_REPO = "tensorflow/tflite-micro"
SOURCE_COMMIT = "18aec279a0f35af82e4543feae00e1c87a75c8bf"
SOURCE_MODEL_PATH = (
    "tensorflow/lite/micro/examples/hello_world/models/hello_world_int8.tflite"
)
SOURCE_LICENSE_PATH = "LICENSE"
LICENSE_ID = "Apache-2.0"
MODEL_URL = (
    f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}/"
    f"{SOURCE_MODEL_PATH}"
)
LICENSE_URL = (
    f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}/LICENSE"
)

EXPECTED_MODEL_SHA256 = (
    "505ee4fae7fa46ab67bea4c08b4969eb3eb8b9114c50595ec4a29d9a27993202"
)
EXPECTED_MODEL_BYTES = 2704
EXPECTED_LICENSE_SHA256 = (
    "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
)
EXPECTED_LICENSE_BYTES = 11358

ALLOWED_HOST = "raw.githubusercontent.com"
MAX_REDIRECTS = 5
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

_WSL_WINDOWS_EXE = re.compile(
    r"^/mnt/[A-Za-z]/.*\.(?:exe|bat|cmd)$", re.IGNORECASE
)
_WSL_MNT_PATH = re.compile(r"^/mnt/([A-Za-z])/(.*)$")


class FetchError(RuntimeError):
    def __init__(self, exit_code: int, reason: str) -> None:
        super().__init__(reason)
        self.exit_code = exit_code
        self.reason = reason


@dataclass(frozen=True)
class Timeouts:
    connect_s: float = 10.0
    stall_s: float = 30.0
    total_s: float = 120.0
    runner_grace_s: float = 10.0


TIMEOUTS = Timeouts()


@dataclass(frozen=True)
class Artifact:
    name: str
    url: str
    sha256: str
    bytes: int


MODEL_ARTIFACT = Artifact(
    name="hello_world_int8.tflite",
    url=MODEL_URL,
    sha256=EXPECTED_MODEL_SHA256,
    bytes=EXPECTED_MODEL_BYTES,
)
LICENSE_ARTIFACT = Artifact(
    name="LICENSE.tflite-micro",
    url=LICENSE_URL,
    sha256=EXPECTED_LICENSE_SHA256,
    bytes=EXPECTED_LICENSE_BYTES,
)


def _format_timeout(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return repr(float(value))


def _validate_https_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme.lower() != "https":
        raise FetchError(1, f"redirect/URL scheme is not HTTPS: {url}")
    if parts.hostname != ALLOWED_HOST:
        raise FetchError(1, f"redirect/URL host not allowed: {url}")
    if parts.port not in (None, 443):
        raise FetchError(1, f"redirect/URL port not allowed: {url}")
    if parts.username is not None or parts.password is not None:
        raise FetchError(1, f"redirect/URL userinfo not allowed: {url}")
    return url


def _redirect_target(current: str, location: str, visited: set[str]) -> str:
    target = urljoin(current, location)
    _validate_https_url(target)
    if target in visited:
        raise FetchError(1, f"redirect loop detected: {target}")
    return target


def _is_windows_binary(program: str) -> bool:
    resolved = shutil.which(program) or program
    return sys.platform.startswith("linux") and bool(
        _WSL_WINDOWS_EXE.match(resolved)
    )


def _to_windows_path(path: Path) -> str:
    text = str(path.resolve())
    match = _WSL_MNT_PATH.match(text)
    if match:
        suffix = match.group(2).replace("/", "\\")
        return f"{match.group(1).upper()}:\\{suffix}"
    try:
        completed = subprocess.run(
            ["wslpath", "-w", text],
            check=True,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise FetchError(
            3, f"cannot convert path for Windows curl: {text}: {exc}"
        ) from exc
    converted = completed.stdout.strip()
    if not converted:
        raise FetchError(3, f"empty path conversion for: {text}")
    return converted


def _cleanup_temp(*paths: Path) -> None:
    for path in paths:
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        except OSError as exc:
            print(
                f"fetch_model: warning cannot remove {path}: {exc}",
                file=sys.stderr,
            )


def _parse_location(headers_path: Path) -> str | None:
    try:
        text = headers_path.read_text(
            encoding="iso-8859-1", errors="replace"
        )
    except OSError:
        return None
    location: str | None = None
    for line in text.splitlines():
        if line.lower().startswith("location:"):
            location = line.split(":", 1)[1].strip()
    return location


def _run_curl(
    url: str,
    destination: Path,
    headers: Path,
    *,
    curl: str,
    timeouts: Timeouts,
    log_path: Path,
    ssl_no_revoke: bool,
) -> int:
    destination_arg = str(destination)
    headers_arg = str(headers)
    if _is_windows_binary(curl):
        destination_arg = _to_windows_path(destination)
        headers_arg = _to_windows_path(headers)
    argv = [
        curl,
        "--silent",
        "--show-error",
        "--connect-timeout",
        _format_timeout(timeouts.connect_s),
        "--max-time",
        _format_timeout(timeouts.total_s),
        "--speed-limit",
        "1",
        "--speed-time",
        _format_timeout(timeouts.stall_s),
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--output",
        destination_arg,
        "--dump-header",
        headers_arg,
        "--write-out",
        "%{http_code}",
    ]
    if ssl_no_revoke:
        argv.append("--ssl-no-revoke")
    argv.append(url)
    try:
        completed = run_and_log(
            argv,
            cwd=destination.parent,
            timeout_s=timeouts.total_s + timeouts.runner_grace_s,
            log_path=log_path,
        )
    except FileNotFoundError as exc:
        raise FetchError(3, f"curl tool missing: {curl}") from exc
    except subprocess.TimeoutExpired as exc:
        raise FetchError(2, f"curl timeout: {url}") from exc
    if completed.returncode != 0:
        reason = completed.stderr.strip() or f"exit {completed.returncode}"
        if completed.returncode == 28:
            raise FetchError(2, f"curl timeout: {url}: {reason}")
        raise FetchError(1, f"curl failed ({completed.returncode}): {reason}")
    status_text = completed.stdout.strip()
    if not status_text.isdigit():
        raise FetchError(1, f"curl returned no HTTP status for {url}")
    return int(status_text)


def _download(
    url: str,
    destination: Path,
    headers: Path,
    *,
    curl: str,
    timeouts: Timeouts,
    log_path: Path,
    ssl_no_revoke: bool,
) -> None:
    current = _validate_https_url(url)
    visited = {current}
    redirects = 0
    deadline = time.monotonic() + timeouts.total_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FetchError(2, f"download deadline exceeded: {url}")
        status = _run_curl(
            current,
            destination,
            headers,
            curl=curl,
            timeouts=replace(timeouts, total_s=remaining,
                             connect_s=min(timeouts.connect_s, remaining)),
            log_path=log_path,
            ssl_no_revoke=ssl_no_revoke,
        )
        if time.monotonic() >= deadline:
            raise FetchError(2, f"download deadline exceeded: {url}")
        if status == 200:
            return
        if status in REDIRECT_STATUSES:
            location = _parse_location(headers)
            if not location:
                raise FetchError(1, f"redirect without Location from {current}")
            redirects += 1
            if redirects > MAX_REDIRECTS:
                raise FetchError(1, f"too many redirects from {url}")
            current = _redirect_target(current, location, visited)
            visited.add(current)
            continue
        raise FetchError(1, f"unexpected HTTP status {status} from {current}")


def _verify_file(path: Path, artifact: Artifact) -> None:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise FetchError(
            1, f"{artifact.name}: cannot read {path}: {exc}"
        ) from exc
    if len(data) != artifact.bytes:
        raise FetchError(
            1,
            f"{artifact.name}: size mismatch: expected {artifact.bytes}, "
            f"got {len(data)}",
        )
    digest = hashlib.sha256(data).hexdigest()
    if digest != artifact.sha256:
        raise FetchError(
            1,
            f"{artifact.name}: sha256 mismatch: expected {artifact.sha256}, "
            f"got {digest}",
        )


def fetch_artifact(
    artifact: Artifact,
    *,
    cache_root: Path,
    allow_fetch: bool,
    curl: str,
    timeouts: Timeouts = TIMEOUTS,
    log_dir: Path | None = None,
    ssl_no_revoke: bool = False,
) -> Path:
    cache_root = cache_root.resolve()
    target_dir = cache_root / "sha256" / artifact.sha256
    target = target_dir / artifact.name
    if target.exists():
        _verify_file(target, artifact)
        print(
            f"fetch_model: cache_hit name={artifact.name} "
            f"bytes={artifact.bytes} sha256={artifact.sha256} path={target}"
        )
        return target
    if not allow_fetch:
        raise FetchError(3, f"offline cache miss: {target}")

    log_dir = log_dir if log_dir is not None else cache_root / "logs"
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise FetchError(3, f"cannot create cache directory: {exc}") from exc

    part = target_dir / (artifact.name + ".part")
    headers = target_dir / (artifact.name + ".headers.part")
    _cleanup_temp(part, headers)
    log_path = log_dir / f"fetch_{artifact.name}.log"
    try:
        _download(
            artifact.url,
            part,
            headers,
            curl=curl,
            timeouts=timeouts,
            log_path=log_path,
            ssl_no_revoke=ssl_no_revoke,
        )
        _verify_file(part, artifact)
        if target.exists():
            _verify_file(target, artifact)
        else:
            os.replace(part, target)
    finally:
        _cleanup_temp(part, headers)
    print(
        f"fetch_model: fetched name={artifact.name} bytes={artifact.bytes} "
        f"sha256={artifact.sha256} path={target}"
    )
    return target


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify (default) or explicitly fetch the fixed D-05 model and "
            "license into build/model_cache. Only --fetch uses the network."
        )
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--fetch",
        action="store_true",
        help="download missing artifacts; cached bytes are never overwritten",
    )
    mode.add_argument(
        "--offline",
        action="store_true",
        help="verify the cache only (default)",
    )
    parser.add_argument(
        "--curl",
        default="curl",
        help="curl executable (Windows curl.exe is accepted from WSL)",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=DEFAULT_CACHE_ROOT,
        help="cache root (default: build/model_cache)",
    )
    parser.add_argument(
        "--ssl-no-revoke",
        action="store_true",
        help="pass --ssl-no-revoke to the local curl (environment workaround)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 3

    print(
        f"fetch_model: source repo={SOURCE_REPO} commit={SOURCE_COMMIT} "
        f"model_path={SOURCE_MODEL_PATH}"
    )
    allow_fetch = bool(args.fetch)
    mode = "fetch" if allow_fetch else "offline"
    try:
        for artifact in (MODEL_ARTIFACT, LICENSE_ARTIFACT):
            fetch_artifact(
                artifact,
                cache_root=args.cache_root,
                allow_fetch=allow_fetch,
                curl=args.curl,
                ssl_no_revoke=args.ssl_no_revoke,
            )
    except FetchError as exc:
        print(
            f"fetch_model: error exit={exc.exit_code} reason={exc.reason}",
            file=sys.stderr,
        )
        return exc.exit_code
    except OSError as exc:
        print(f"fetch_model: error exit=3 reason={exc}", file=sys.stderr)
        return 3
    print(
        f"fetch_model: verified mode={mode} cache_root={args.cache_root} "
        f"model_sha256={EXPECTED_MODEL_SHA256} "
        f"license_sha256={EXPECTED_LICENSE_SHA256}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
