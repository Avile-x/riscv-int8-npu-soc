#!/usr/bin/env python3
"""Shared subprocess, logging, and build-directory helpers for check runners."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from subprocess import CompletedProcess

_POSIX = os.name == "posix"
_TERM_GRACE_S = 0.5
_GROUP_REAP_TIMEOUT_S = 2.0
_POST_TERMINATE_DRAIN_S = 1.0
_DIRECT_CHILD_REAP_S = 1.0
_WSL_INTEROP_RE = re.compile(
    r"^/mnt/[A-Za-z]/.*\.(?:exe|bat|cmd)$", re.IGNORECASE
)


def _as_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value


def _write_log(
    path: Path, argv: list[str], cp: CompletedProcess[str]
) -> None:
    path.write_text(
        f"$ {' '.join(argv)}\n"
        f"exit_code: {cp.returncode}\n"
        "--- stdout ---\n"
        f"{cp.stdout or ''}\n"
        "--- stderr ---\n"
        f"{cp.stderr or ''}\n",
        encoding="utf-8",
    )


def _is_wsl_interop(argv0: str) -> bool:
    return sys.platform.startswith("linux") and bool(
        _WSL_INTEROP_RE.match(argv0)
    )


def _process_group_description(pid: int, argv0: str) -> str:
    if _POSIX:
        line = (
            f"process_group: posix session pid={pid} "
            "(start_new_session=True)"
        )
    else:
        line = f"process_group: windows best-effort pid={pid}"
    if _is_wsl_interop(argv0):
        line += (
            "\nwsl_interop: true (POSIX group kill covers the WSL host "
            "process only; Windows-side descendants are not guaranteed)"
        )
    return line


def _cleanup_scope() -> str:
    if _POSIX:
        scope = "direct child and POSIX process group"
    else:
        scope = "direct child and Windows best-effort tree"
    return f"{scope}; detached descendants not guaranteed"


def _write_timeout_log(
    path: Path,
    argv: list[str],
    timeout_s: float,
    stdout: str,
    stderr: str,
    *,
    pid: int,
    interrupted: bool = False,
    group_state: str,
    output_complete: bool,
    drain_state: str,
    direct_child_state: str,
    local_pipes: str,
) -> None:
    reason = "INTERRUPTED" if interrupted else f"TIMEOUT after {timeout_s}s"
    path.write_text(
        f"$ {' '.join(argv)}\n"
        f"{reason}\n"
        f"{_process_group_description(pid, argv[0])}\n"
        f"process_group_state: {group_state}\n"
        f"cleanup_scope: {_cleanup_scope()}\n"
        f"output_complete: {'true' if output_complete else 'false'}\n"
        f"post_terminate_drain: {drain_state}\n"
        f"direct_child_state: {direct_child_state}\n"
        f"local_pipes: {local_pipes}\n"
        "--- stdout ---\n"
        f"{stdout}\n"
        "--- stderr ---\n"
        f"{stderr}\n",
        encoding="utf-8",
    )


def _popen_kwargs() -> dict[str, object]:
    if _POSIX:
        return {"start_new_session": True}
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    return {"creationflags": flags} if flags else {}


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _signal_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def _terminate_windows_tree(proc: subprocess.Popen) -> None:
    try:
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    if proc.poll() is None:
        proc.kill()


def _terminate_process_tree(proc: subprocess.Popen) -> str:
    if not _POSIX:
        _terminate_windows_tree(proc)
        try:
            proc.wait(timeout=_GROUP_REAP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            pass
        return "windows-best-effort"

    _signal_group(proc.pid, signal.SIGTERM)
    deadline = time.monotonic() + _TERM_GRACE_S
    while time.monotonic() < deadline:
        if proc.poll() is not None and not _group_alive(proc.pid):
            break
        time.sleep(0.02)
    _signal_group(proc.pid, signal.SIGKILL)
    try:
        proc.wait(timeout=_GROUP_REAP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        pass

    deadline = time.monotonic() + _GROUP_REAP_TIMEOUT_S
    while time.monotonic() < deadline:
        if not _group_alive(proc.pid):
            return "reaped"
        time.sleep(0.02)
    return "group-still-visible"


def _close_local_pipes(proc: subprocess.Popen) -> None:
    for stream in (proc.stdout, proc.stderr):
        if stream is None:
            continue
        try:
            stream.close()
        except OSError:
            pass


def _reap_direct_child(proc: subprocess.Popen) -> str:
    if proc.poll() is not None:
        return "exited"
    try:
        proc.wait(timeout=_DIRECT_CHILD_REAP_S)
        return "exited"
    except subprocess.TimeoutExpired:
        pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=_DIRECT_CHILD_REAP_S)
        return "killed"
    except subprocess.TimeoutExpired:
        return "still-running"


def _collect_terminated_output(
    proc: subprocess.Popen,
    timeout_s: float,
    fallback_stdout: str,
    fallback_stderr: str,
) -> tuple[str, str, bool, str, str, str]:
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        stdout = _as_text(exc.output) or fallback_stdout
        stderr = _as_text(exc.stderr) or fallback_stderr
        _close_local_pipes(proc)
        child_state = _reap_direct_child(proc)
        return stdout, stderr, False, "timeout", child_state, "forced-closed"
    except (OSError, ValueError) as exc:
        _close_local_pipes(proc)
        child_state = _reap_direct_child(proc)
        return (
            fallback_stdout,
            fallback_stderr,
            False,
            f"error:{type(exc).__name__}",
            child_state,
            "forced-closed",
        )
    return _as_text(stdout), _as_text(stderr), True, "complete", "exited", "closed"


def run_and_log(
    argv: list[str], cwd: Path, timeout_s: float, log_path: Path
) -> CompletedProcess[str]:
    try:
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **_popen_kwargs(),
        )
    except FileNotFoundError:
        log_path.write_text(
            f"$ {' '.join(argv)}\nTOOL_NOT_FOUND: {argv[0]}\n",
            encoding="utf-8",
        )
        raise

    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        partial_stdout = _as_text(exc.output)
        partial_stderr = _as_text(exc.stderr)
        group_state = _terminate_process_tree(proc)
        (
            stdout,
            stderr,
            output_complete,
            drain_state,
            direct_child_state,
            local_pipes,
        ) = _collect_terminated_output(
            proc,
            _POST_TERMINATE_DRAIN_S,
            partial_stdout,
            partial_stderr,
        )
        _write_timeout_log(
            log_path,
            argv,
            timeout_s,
            stdout,
            stderr,
            pid=proc.pid,
            group_state=group_state,
            output_complete=output_complete,
            drain_state=drain_state,
            direct_child_state=direct_child_state,
            local_pipes=local_pipes,
        )
        raise subprocess.TimeoutExpired(
            cmd=argv,
            timeout=timeout_s,
            output=stdout,
            stderr=stderr,
        ) from exc
    except KeyboardInterrupt:
        group_state = _terminate_process_tree(proc)
        (
            stdout,
            stderr,
            output_complete,
            drain_state,
            direct_child_state,
            local_pipes,
        ) = _collect_terminated_output(
            proc,
            _POST_TERMINATE_DRAIN_S,
            "",
            "",
        )
        _write_timeout_log(
            log_path,
            argv,
            timeout_s,
            stdout,
            stderr,
            pid=proc.pid,
            interrupted=True,
            group_state=group_state,
            output_complete=output_complete,
            drain_state=drain_state,
            direct_child_state=direct_child_state,
            local_pipes=local_pipes,
        )
        raise

    cp = CompletedProcess(
        args=argv,
        returncode=proc.returncode,
        stdout=_as_text(stdout),
        stderr=_as_text(stderr),
    )
    _write_log(log_path, argv, cp)
    return cp


def prepare_build_dir(
    build_dir: Path,
    build_root: Path,
    failure_type: type[Exception],
) -> None:
    resolved = build_dir.resolve()
    if resolved.parent != build_root.resolve():
        raise failure_type(
            f"refusing to clean unexpected build directory: {resolved}"
        )
    if resolved.exists():
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True)
