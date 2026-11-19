#!/usr/bin/env python3
"""V2-T01 Ibex bare-metal baseline: dependency lock, build and execution gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from subprocess import CompletedProcess
from urllib.parse import urlparse

from runner_common import prepare_build_dir, run_and_log

ROOT = Path(__file__).resolve().parents[1]
BUILD_ROOT = ROOT / "build"
IBEX_BUILD = BUILD_ROOT / "ibex_check"
DEPS_DIR = BUILD_ROOT / "ibex_deps"
CACHE_DIR = DEPS_DIR / "cache"
SRC_DIR = DEPS_DIR / "src"
TOOLCHAIN_DIR = DEPS_DIR / "toolchain"
LIBELF_DIR = DEPS_DIR / "libelf"
LOCK_PATH = ROOT / "deps/ibex.lock.json"
FIRMWARE_DIR = ROOT / "sw/ibex_smoke"

FETCH_DEADLINE_S = 600.0
FETCH_TIMEOUT_S = 60.0
EXTRACT_TIMEOUT_S = 180.0
VERSION_TIMEOUT_S = 30.0
FIRMWARE_TIMEOUT_S = 180.0
VERILATOR_TIMEOUT_S = 900.0
RUN_TIMEOUT_S = 120.0
NEGATIVE_RUN_TIMEOUT_S = 5.0
NEGATIVE_FORCED_FAIL_ID = 9

PASS_RE = re.compile(r"^IBEX_SMOKE_PASS checks=(\d+)$", re.MULTILINE)
FAIL_RE = re.compile(r"^IBEX_SMOKE_FAIL status=(\d+)$", re.MULTILINE)
TERMINATION_MARKER = "Terminating simulation by software request."
SIM_BANNER = "Simulation of Ibex"
TOP = "ibex_simple_system"
SIMULATOR_NAME = "Vibex_simple_system"


class IbexGateFailure(RuntimeError):
    pass


class ToolMissing(RuntimeError):
    pass


class IbexTimeout(RuntimeError):
    pass


@dataclass(frozen=True)
class DependencyState:
    lock: dict
    lock_sha256: str
    ibex_root: Path
    gcc: Path
    assembler: Path
    readelf: Path
    nm: Path
    b_dirs: tuple[Path, ...]
    libelf_include: Path
    libelf_lib: Path
    verilator: Path
    verilator_version: str
    gcc_version: str
    assembler_version: str


_RESOLVED: DependencyState | None = None
_LAST_RUN: dict[str, object] | None = None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _combined(cp: CompletedProcess[str]) -> str:
    return (cp.stdout or "") + (cp.stderr or "")


def _require_state() -> DependencyState:
    if _RESOLVED is None:
        raise IbexGateFailure("verify_dependencies must run before build/run")
    return _RESOLVED


def _load_lock(lock_path: Path) -> dict:
    if not lock_path.is_file():
        raise ToolMissing(f"dependency lock missing: {lock_path}")
    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IbexGateFailure(f"cannot parse dependency lock {lock_path}: {exc}") from exc
    if lock.get("schema") != "v2-t01-ibex-baseline-1":
        raise IbexGateFailure(
            f"unexpected lock schema {lock.get('schema')!r}"
        )
    for key in ("upstream", "toolchain", "libelf", "verilator", "build", "firmware", "simulation"):
        if key not in lock:
            raise IbexGateFailure(f"dependency lock is missing {key!r}")
    upstream = lock["upstream"]
    for key in ("version", "commit", "tarball_url", "tarball_sha256", "tarball_root", "license_sha256"):
        if key not in upstream:
            raise IbexGateFailure(f"upstream lock is missing {key!r}")
    build = lock["build"]
    for key in ("top", "incdirs", "sources", "cpp_sources", "defines", "verilator_flags", "cflags", "ldflags"):
        if key not in build:
            raise IbexGateFailure(f"build lock is missing {key!r}")
    if build["top"] != TOP:
        raise IbexGateFailure(f"locked top is {build['top']!r}, expected {TOP!r}")
    return lock


def _version_line(executable: Path, label: str) -> str:
    if not executable.is_file():
        raise ToolMissing(f"{label} not found at {executable}")
    try:
        cp = subprocess.run(
            [str(executable), "--version"],
            capture_output=True,
            text=True,
            timeout=VERSION_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ToolMissing(f"{label} not executable: {executable}") from exc
    except subprocess.TimeoutExpired as exc:
        raise IbexTimeout(f"{label} --version timed out") from exc
    text = _combined(cp).strip()
    if cp.returncode != 0 or not text:
        raise ToolMissing(
            f"{label} --version failed with exit {cp.returncode}: {text!r}"
        )
    return text.splitlines()[0].strip()


def _check_python(lock: dict) -> None:
    minimum = str(lock["python"]["minimum"])
    parts = tuple(int(part) for part in minimum.split("."))
    if sys.version_info[: len(parts)] < parts:
        raise ToolMissing(
            f"Python {minimum}+ required, running {sys.version.split()[0]}"
        )


def _check_verilator(lock: dict) -> tuple[Path, str]:
    which = shutil.which("verilator")
    if which is None:
        raise ToolMissing("verilator not found on PATH")
    path = Path(which)
    line = _version_line(path, "verilator")
    expected = lock["verilator"]["expected_version"]
    if line != expected:
        raise IbexGateFailure(
            f"verilator version drift: {line!r} != {expected!r}"
        )
    return path, line


def _is_timeout_exception(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    reason = getattr(exc, "reason", None)
    if isinstance(reason, BaseException) and reason is not exc:
        return _is_timeout_exception(reason)
    return False


def _download(url: str, dest: Path, sha256: str, size: int, label: str) -> Path:
    if dest.is_file():
        if dest.stat().st_size != size or _sha256(dest) != sha256:
            raise IbexGateFailure(
                f"{label} cache mismatch at {dest}; delete it to refetch"
            )
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    deadline = time.monotonic() + FETCH_DEADLINE_S
    total = 0
    try:
        try:
            with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_S) as response:
                with part.open("wb") as handle:
                    while True:
                        if time.monotonic() > deadline:
                            raise IbexTimeout(
                                f"download of {label} exceeded "
                                f"{FETCH_DEADLINE_S}s"
                            )
                        chunk = response.read(1 << 20)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > size:
                            raise IbexGateFailure(
                                f"{label} download exceeds locked size {size}"
                            )
                        handle.write(chunk)
        except IbexTimeout:
            raise
        except (
            urllib.error.URLError,
            TimeoutError,
            socket.timeout,
            OSError,
        ) as exc:
            if _is_timeout_exception(exc):
                raise IbexTimeout(
                    f"download of {label} from {url} timed out: {exc}; "
                    f"pre-place the verified file at {dest} to run offline"
                ) from exc
            raise ToolMissing(
                f"cannot fetch {label} from {url}: {exc}; "
                f"pre-place the verified file at {dest} to run offline"
            ) from exc
        actual = _sha256(part)
        if total != size or actual != sha256:
            raise IbexGateFailure(
                f"{label} download integrity failure: size={total} "
                f"sha256={actual} != {size}/{sha256}"
            )
        part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return dest


def _extract_tar(tarball: Path, dest_root: Path, label: str) -> None:
    dest_root.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(tarball, "r:gz") as archive:
            try:
                archive.extractall(dest_root, filter="data")
            except TypeError:
                base = dest_root.resolve()
                for member in archive.getmembers():
                    target = (dest_root / member.name).resolve()
                    if base not in target.parents and target != base:
                        raise IbexGateFailure(
                            f"{label} contains an unsafe member {member.name!r}"
                        )
                    if member.issym() or member.islnk():
                        raise IbexGateFailure(
                            f"{label} contains unsupported link {member.name!r}"
                        )
                archive.extractall(dest_root)
    except (tarfile.TarError, OSError) as exc:
        raise IbexGateFailure(f"cannot extract {label}: {exc}") from exc


def _extract_deb(deb: Path, dest: Path, marker: Path, label: str) -> None:
    if marker.is_file():
        return
    tool = shutil.which("dpkg-deb")
    if tool is None:
        raise ToolMissing("dpkg-deb not found; needed to unpack " + label)
    dest.mkdir(parents=True, exist_ok=True)
    try:
        cp = subprocess.run(
            [tool, "-x", str(deb), str(dest)],
            capture_output=True,
            text=True,
            timeout=EXTRACT_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise IbexTimeout(f"dpkg-deb extraction of {label} timed out") from exc
    except FileNotFoundError as exc:
        raise ToolMissing(f"dpkg-deb disappeared while unpacking {label}") from exc
    if cp.returncode != 0:
        raise IbexGateFailure(
            f"cannot unpack {label}: {_combined(cp).strip()[:400]}"
        )
    marker.write_text(_sha256(deb) + "\n", encoding="utf-8")


def _verify_manifest(root: Path, entries: list[dict], label: str) -> int:
    missing: list[str] = []
    mismatched: list[str] = []
    for entry in entries:
        fs_path = str(entry["fs_path"])
        expected = str(entry["sha256"])
        if fs_path.startswith("@REPO@/"):
            path = ROOT / fs_path[len("@REPO@/"):]
        elif fs_path.startswith("@IBEX@/"):
            path = root / fs_path[len("@IBEX@/"):]
        else:
            raise IbexGateFailure(f"{label} has a bad path {fs_path!r}")
        if not path.is_file():
            missing.append(fs_path)
            continue
        actual = _sha256(path)
        if actual != expected:
            mismatched.append(f"{fs_path}:{actual}!={expected}")
    if missing or mismatched:
        raise IbexGateFailure(
            f"{label} integrity failure: missing={missing[:3]} "
            f"mismatched={mismatched[:3]}"
        )
    return len(entries)


def _resolve_ibex_source(lock: dict) -> Path:
    override = os.environ.get("IBEX_SRC_DIR")
    if override:
        root = Path(override).expanduser().resolve()
        if not root.is_dir():
            raise ToolMissing(f"IBEX_SRC_DIR is not a directory: {root}")
        return root

    upstream = lock["upstream"]
    cache_dir = Path(
        os.environ.get("IBEX_DEPS_CACHE", str(CACHE_DIR))
    ).expanduser().resolve()
    cache_name = str(upstream.get("cache_name", "ibex-v2.1.0.tar.gz"))
    tarball = _download(
        str(upstream["tarball_url"]),
        cache_dir / cache_name,
        str(upstream["tarball_sha256"]),
        int(upstream["tarball_size"]),
        f"Ibex {upstream['version']} tarball",
    )
    root = SRC_DIR / str(upstream["tarball_root"])
    marker = SRC_DIR / f".{upstream['tarball_root']}.extracted"
    expected_marker = str(upstream["tarball_sha256"])
    if (
        not root.is_dir()
        or not marker.is_file()
        or marker.read_text(encoding="utf-8").strip() != expected_marker
    ):
        if root.exists():
            shutil.rmtree(root)
        _extract_tar(tarball, SRC_DIR, f"Ibex {upstream['version']}")
        marker.write_text(expected_marker + "\n", encoding="utf-8")
    return root


def _tool_path(base: Path, name: str) -> Path:
    local = base / name
    if local.is_file():
        return local
    which = shutil.which(name)
    if which is None:
        raise ToolMissing(f"{name} not found next to {base} or on PATH")
    return Path(which)


def _resolve_toolchain(lock: dict) -> tuple[Path, Path, Path, Path, tuple[Path, ...], str, str]:
    expected_gcc = str(lock["toolchain"]["expected_gcc"])
    expected_as = str(lock["toolchain"]["expected_as"])
    override = os.environ.get("IBEX_RISCV_GCC")
    gcc: Path | None = None
    if override:
        candidate = Path(override).expanduser()
        if not candidate.is_file():
            raise ToolMissing(f"IBEX_RISCV_GCC is not a file: {candidate}")
        gcc = candidate
    else:
        which = shutil.which("riscv64-unknown-elf-gcc")
        if which is not None:
            gcc = Path(which)

    if gcc is None:
        cache_dir = Path(
            os.environ.get("IBEX_DEPS_CACHE", str(CACHE_DIR))
        ).expanduser().resolve()
        for package in lock["toolchain"]["packages"]:
            deb = _download(
                str(package["url"]),
                cache_dir / str(package["cache_name"]),
                str(package["sha256"]),
                int(package["size"]),
                f"{package['name']} {package['version']}",
            )
            _extract_deb(
                deb,
                TOOLCHAIN_DIR,
                TOOLCHAIN_DIR / f".{package['sha256']}.done",
                f"{package['name']} {package['version']}",
            )
        gcc = TOOLCHAIN_DIR / str(lock["toolchain"]["prefix_subdir"]) / "bin" / "riscv64-unknown-elf-gcc"
        if not gcc.is_file():
            raise ToolMissing(f"locked toolchain did not provide {gcc}")

    gcc_line = _version_line(gcc, "riscv64-unknown-elf-gcc")
    if gcc_line != expected_gcc:
        raise IbexGateFailure(
            f"RISC-V GCC version drift: {gcc_line!r} != {expected_gcc!r}"
        )
    assembler = _tool_path(gcc.parent, "riscv64-unknown-elf-as")
    as_line = _version_line(assembler, "riscv64-unknown-elf-as")
    if as_line != expected_as:
        raise IbexGateFailure(
            f"RISC-V assembler version drift: {as_line!r} != {expected_as!r}"
        )
    readelf = _tool_path(gcc.parent, "riscv64-unknown-elf-readelf")
    nm = _tool_path(gcc.parent, "riscv64-unknown-elf-nm")
    b_dirs: list[Path] = [gcc.parent]
    riscv_bin = gcc.parent.parent / "riscv64-unknown-elf" / "bin"
    if riscv_bin.is_dir():
        b_dirs.append(riscv_bin)
    return gcc, assembler, readelf, nm, tuple(b_dirs), gcc_line, as_line


def _resolve_libelf(lock: dict) -> tuple[Path, Path]:
    cache_dir = Path(
        os.environ.get("IBEX_DEPS_CACHE", str(CACHE_DIR))
    ).expanduser().resolve()
    for package in lock["libelf"]["packages"]:
        deb = _download(
            str(package["url"]),
            cache_dir / str(package["cache_name"]),
            str(package["sha256"]),
            int(package["size"]),
            f"{package['name']} {package['version']}",
        )
        _extract_deb(
            deb,
            LIBELF_DIR,
            LIBELF_DIR / f".{package['sha256']}.done",
            f"{package['name']} {package['version']}",
        )
    include = LIBELF_DIR / str(lock["libelf"]["include_subdir"])
    lib = LIBELF_DIR / str(lock["libelf"]["lib_subdir"])
    required = (
        include / "libelf.h",
        lib / "libelf.so",
        lib / "libelf.so.1",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise ToolMissing(
            "locked libelf extraction is incomplete: " + ", ".join(missing)
        )
    return include, lib


def verify_dependencies(lock_path: Path) -> None:
    """Verify the pinned commit, dependencies, configuration and tools."""
    lock = _load_lock(lock_path)
    _check_python(lock)
    verilator, verilator_line = _check_verilator(lock)

    ibex_root = _resolve_ibex_source(lock)
    upstream = lock["upstream"]
    license_path = ibex_root / str(upstream["license_path"])
    if not license_path.is_file():
        raise IbexGateFailure(f"upstream license missing: {license_path}")
    if _sha256(license_path) != str(upstream["license_sha256"]):
        raise IbexGateFailure(
            f"upstream license hash mismatch: {license_path}"
        )
    source_count = _verify_manifest(
        ibex_root, lock["build"]["sources"], "RTL/waiver manifest"
    )
    cpp_count = _verify_manifest(
        ibex_root, lock["build"]["cpp_sources"], "C++ manifest"
    )

    gcc, assembler, readelf, nm, b_dirs, gcc_line, as_line = _resolve_toolchain(lock)
    libelf_include, libelf_lib = _resolve_libelf(lock)

    global _RESOLVED
    _RESOLVED = DependencyState(
        lock=lock,
        lock_sha256=_sha256(lock_path),
        ibex_root=ibex_root,
        gcc=gcc,
        assembler=assembler,
        readelf=readelf,
        nm=nm,
        b_dirs=b_dirs,
        libelf_include=libelf_include,
        libelf_lib=libelf_lib,
        verilator=verilator,
        verilator_version=verilator_line,
        gcc_version=gcc_line,
        assembler_version=as_line,
    )
    print(
        f"IBEX_DEPS_PASS upstream=ibex-{upstream['version']} "
        f"commit={upstream['commit']} sources={source_count} "
        f"cpp={cpp_count} gcc={gcc_line!r} as={as_line!r} "
        f"verilator={verilator_line!r} "
        f"libelf={lock['libelf']['packages'][1]['version']}"
    )


def _run_tool(
    state: DependencyState,
    tool: Path,
    args: list[str],
    timeout_s: float,
    log_path: Path,
    label: str,
) -> str:
    try:
        cp = run_and_log([str(tool), *args], ROOT, timeout_s, log_path)
    except subprocess.TimeoutExpired as exc:
        raise IbexTimeout(f"{label} timed out; see {log_path}") from exc
    except FileNotFoundError as exc:
        raise ToolMissing(f"{label} tool missing: {tool}") from exc
    if cp.returncode != 0:
        raise IbexGateFailure(
            f"{label} failed with exit {cp.returncode}; see {log_path}"
        )
    return cp.stdout or ""


def _check_firmware_elf(
    state: DependencyState,
    elf: Path,
    build_dir: Path,
    lock: dict,
) -> dict[str, object]:
    if not elf.is_file() or elf.stat().st_size == 0:
        raise IbexGateFailure(f"firmware ELF missing or empty: {elf}")
    firmware = lock["firmware"]

    header = _run_tool(
        state,
        state.readelf,
        ["-hW", str(elf)],
        VERSION_TIMEOUT_S,
        build_dir / "firmware_readelf_header.log",
        "firmware readelf header",
    )
    if re.search(r"Class:\s+ELF32\b", header) is None:
        raise IbexGateFailure("firmware ELF is not ELF32")
    if re.search(r"Machine:\s+RISC-V\b", header) is None:
        raise IbexGateFailure("firmware ELF is not RISC-V")
    entry_match = re.search(r"Entry point address:\s+0x([0-9A-Fa-f]+)", header)
    expected_entry = int(str(firmware["expected_entry"]), 16)
    if entry_match is None or int(entry_match.group(1), 16) != expected_entry:
        raise IbexGateFailure(
            f"firmware entry mismatch: {entry_match.group(1) if entry_match else None}"
        )

    attributes = _run_tool(
        state,
        state.readelf,
        ["-AW", str(elf)],
        VERSION_TIMEOUT_S,
        build_dir / "firmware_readelf_attrs.log",
        "firmware ISA attributes",
    )
    arch_match = re.search(r'Tag_RISCV_arch:\s+"([^"]+)"', attributes)
    if arch_match is None:
        raise IbexGateFailure("firmware has no Tag_RISCV_arch attribute")
    arch = arch_match.group(1)
    for token in ("rv32i2p1", "_m2p0", "_c2p0", "_zicsr2p0"):
        if token not in arch:
            raise IbexGateFailure(
                f"firmware ISA {arch!r} lacks {token!r} (locked {firmware['isa']}/{firmware['abi']})"
            )
    if re.search(r"Tag_RISCV_stack_align:\s+16-bytes", attributes) is None:
        raise IbexGateFailure("firmware stack alignment is not 16 bytes")

    sections = _run_tool(
        state,
        state.readelf,
        ["-SW", str(elf)],
        VERSION_TIMEOUT_S,
        build_dir / "firmware_readelf_sections.log",
        "firmware section layout",
    )

    def section_addr(name: str) -> int | None:
        match = re.search(
            rf"^\s*\[\s*\d+\]\s+{re.escape(name)}\s+\S+\s+([0-9A-Fa-f]+)\s",
            sections,
            re.MULTILINE,
        )
        return int(match.group(1), 16) if match else None

    vectors = section_addr(".vectors")
    stack = section_addr(".stack")
    expected_vectors = int(str(firmware["expected_vectors_vma"]), 16)
    expected_stack_section = int(str(firmware["expected_stack_section"]), 16)
    if vectors != expected_vectors:
        raise IbexGateFailure(
            f"firmware .vectors VMA {vectors:#x} != {firmware['expected_vectors_vma']}"
        )
    if stack != expected_stack_section:
        raise IbexGateFailure(
            f"firmware .stack VMA {stack:#x} != "
            f"{firmware['expected_stack_section']}"
        )
    for name in (".text", ".rodata", ".data", ".bss"):
        if section_addr(name) is None:
            raise IbexGateFailure(f"firmware ELF lacks {name}")

    segments = _run_tool(
        state,
        state.readelf,
        ["-lW", str(elf)],
        VERSION_TIMEOUT_S,
        build_dir / "firmware_readelf_segments.log",
        "firmware load segments",
    )
    loads = re.findall(
        r"^\s*LOAD\s+0x[0-9a-fA-F]+\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)\s+"
        r"0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)",
        segments,
        re.MULTILINE,
    )
    if not loads:
        raise IbexGateFailure("firmware ELF has no LOAD segments")
    first = loads[0]
    expected_ram_base = int(str(firmware["expected_ram_base"]), 16)
    if int(first[0], 16) != expected_ram_base or int(first[1], 16) != expected_ram_base:
        raise IbexGateFailure(
            f"first LOAD VMA/LMA is {first[0]}/{first[1]}, "
            f"expected {firmware['expected_ram_base']}"
        )
    if int(first[2], 16) == 0:
        raise IbexGateFailure("first LOAD segment is empty")
    expected_stack_load = expected_stack_section
    if not any(
        int(row[0], 16) == expected_stack_load
        and int(row[1], 16) == expected_stack_load
        for row in loads
    ):
        raise IbexGateFailure(
            f"firmware has no stack LOAD segment at {expected_stack_load:#x}"
        )

    symbols = _run_tool(
        state,
        state.nm,
        [str(elf)],
        VERSION_TIMEOUT_S,
        build_dir / "firmware_nm.log",
        "firmware symbol check",
    )
    undefined = [
        line for line in symbols.splitlines() if re.search(r"\bU\b", line)
    ]
    if undefined:
        raise IbexGateFailure(
            "firmware has undefined symbols: " + " | ".join(undefined[:4])
        )

    def symbol_addr(name: str) -> int | None:
        match = re.search(
            rf"^([0-9A-Fa-f]+)\s+\S\s+{re.escape(name)}$",
            symbols,
            re.MULTILINE,
        )
        return int(match.group(1), 16) if match else None

    expected_stack_start = int(str(firmware["expected_stack_start"]), 16)
    stack_start = symbol_addr("_stack_start")
    if stack_start != expected_stack_start:
        raise IbexGateFailure(
            f"_stack_start {stack_start} != {firmware['expected_stack_start']}"
        )
    if stack_start % 16 != 0:
        raise IbexGateFailure(f"_stack_start {stack_start:#x} is not 16-byte aligned")
    entry_symbol = symbol_addr("_entry_point")
    if entry_symbol != expected_entry:
        raise IbexGateFailure(
            f"_entry_point {entry_symbol} != {firmware['expected_entry']}"
        )

    meta = {
        "elf": str(elf),
        "sha256": _sha256(elf),
        "size": elf.stat().st_size,
        "entry": str(firmware["expected_entry"]),
        "vectors_vma": f"{vectors:#x}",
        "stack_start": f"{stack:#x}",
        "arch": arch,
        "abi": str(firmware["abi"]),
        "gcc": state.gcc_version,
    }
    (build_dir / "firmware.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def _build_firmware(
    state: DependencyState,
    build_dir: Path,
    lock: dict,
    *,
    defines: tuple[str, ...] = (),
    label: str | None = None,
) -> tuple[Path, dict[str, object]]:
    firmware = lock["firmware"]
    fw_dir = build_dir / "firmware"
    fw_dir.mkdir(parents=True, exist_ok=True)
    name = "ibex_smoke" if label is None else f"ibex_smoke_{label}"
    elf = fw_dir / f"{name}.elf"
    link_ld = FIRMWARE_DIR / "link.ld"
    starts = [FIRMWARE_DIR / "start.S", FIRMWARE_DIR / "main.c"]
    for path in (link_ld, *starts):
        if not path.is_file():
            raise IbexGateFailure(f"firmware source missing: {path}")
    argv = [str(state.gcc)]
    for directory in state.b_dirs:
        argv += ["-B", str(directory)]
    argv += [str(flag) for flag in firmware["gcc_flags"]]
    argv += [str(define) for define in defines]
    argv += [
        "-T",
        str(link_ld),
        *(str(path) for path in starts),
        "-o",
        str(elf),
        f"-Wl,-Map,{fw_dir / (name + '.map')}",
    ]
    log_path = build_dir / "firmware_build.log"
    try:
        cp = run_and_log(argv, ROOT, FIRMWARE_TIMEOUT_S, log_path)
    except subprocess.TimeoutExpired as exc:
        raise IbexTimeout(f"firmware build timed out; see {log_path}") from exc
    except FileNotFoundError as exc:
        raise ToolMissing(f"firmware compiler missing: {state.gcc}") from exc
    if cp.returncode != 0:
        raise IbexGateFailure(
            f"firmware build failed with exit {cp.returncode}; see {log_path}"
        )
    meta = _check_firmware_elf(state, elf, build_dir, lock)
    marker = "IBEX_FIRMWARE_PASS"
    if label is not None:
        marker = f"IBEX_NEGATIVE_FIRMWARE_PASS variant={label}"
    print(
        f"{marker} entry={meta['entry']} arch={meta['arch']} "
        f"elf_sha256={meta['sha256']}"
    )
    return elf, meta


def _write_verilator_filelist(
    state: DependencyState, build_dir: Path, lock: dict
) -> Path:
    build = lock["build"]
    lines: list[str] = []
    for incdir in build["incdirs"]:
        lines.append("+incdir+" + str(state.ibex_root / str(incdir)))
    for entry in build["sources"]:
        fs_path = str(entry["fs_path"])
        if fs_path.startswith("@REPO@/"):
            lines.append(str(ROOT / fs_path[len("@REPO@/"):]))
        else:
            lines.append(str(state.ibex_root / fs_path[len("@IBEX@/"):]))
    lines += ["--top-module", TOP, "--exe"]
    for entry in build["cpp_sources"]:
        fs_path = str(entry["fs_path"])
        if fs_path.startswith("@REPO@/"):
            lines.append(str(ROOT / fs_path[len("@REPO@/"):]))
        else:
            lines.append(str(state.ibex_root / fs_path[len("@IBEX@/"):]))
    lines += [str(define) for define in build["defines"]]
    path = build_dir / "verilator.f"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _build_simulator(
    state: DependencyState, build_dir: Path, lock: dict
) -> Path:
    build = lock["build"]
    filelist = _write_verilator_filelist(state, build_dir, lock)
    obj_dir = build_dir / "obj_dir"
    obj_dir.mkdir(parents=True, exist_ok=True)
    argv = [str(state.verilator), "--cc", "-f", str(filelist)]
    argv += [str(flag) for flag in build["verilator_flags"]]
    argv += ["--Mdir", str(obj_dir)]
    argv += [
        "-CFLAGS",
        f"{build['cflags']} -I{state.libelf_include}",
        "-LDFLAGS",
        f"{build['ldflags']} -L{state.libelf_lib} "
        f"-Wl,-rpath,{state.libelf_lib}",
    ]
    for incdir in build["incdirs"]:
        argv += ["-CFLAGS", "-I" + str(state.ibex_root / str(incdir))]
    log_path = build_dir / "verilator_build.log"
    try:
        cp = run_and_log(argv, build_dir, VERILATOR_TIMEOUT_S, log_path)
    except subprocess.TimeoutExpired as exc:
        raise IbexTimeout(
            f"verilator build timed out; see {log_path}"
        ) from exc
    except FileNotFoundError as exc:
        raise ToolMissing(f"verilator missing: {state.verilator}") from exc
    if cp.returncode != 0:
        raise IbexGateFailure(
            f"verilator build failed with exit {cp.returncode}; see {log_path}"
        )
    simulator = obj_dir / SIMULATOR_NAME
    if not simulator.is_file() or simulator.stat().st_size == 0:
        raise IbexGateFailure(
            f"verilator did not produce {simulator}; see {log_path}"
        )
    meta = {
        "top": TOP,
        "verilator": state.verilator_version,
        "filelist_sha256": _sha256(filelist),
        "sources": len(build["sources"]),
        "cpp_sources": len(build["cpp_sources"]),
        "simulator": str(simulator),
        "simulator_sha256": _sha256(simulator),
        "simulator_size": simulator.stat().st_size,
    }
    (build_dir / "verilator.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"IBEX_SIM_BUILD_PASS top={TOP} sources={meta['sources']} "
        f"cpp={meta['cpp_sources']} "
        f"simulator_sha256={meta['simulator_sha256']}"
    )
    return simulator


def build_baseline(build_dir: Path) -> Path:
    """Build the ISA/ABI/linker-compatible ELF and the Verilator simulator."""
    state = _require_state()
    prepare_build_dir(build_dir, BUILD_ROOT, IbexGateFailure)
    elf, _ = _build_firmware(state, build_dir, state.lock)
    _build_simulator(state, build_dir, state.lock)
    return elf


def _clear_run_artifacts(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    for pattern in ("ibex_simple_system.log", "trace_core_*.log", "console.log"):
        for path in run_dir.glob(pattern):
            if path.is_file():
                path.unlink()


def run_baseline(
    build_dir: Path,
    elf: Path,
    *,
    run_dir: Path | None = None,
    timeout_s: float | None = None,
    extra_args: tuple[str, ...] = (),
) -> None:
    """Bounded simulation plus real firmware completion/result checks."""
    state = _require_state()
    lock = state.lock
    simulation = lock["simulation"]
    firmware = lock["firmware"]
    expected_checks = int(firmware["expected_checks"])
    if run_dir is None:
        run_dir = build_dir / "run"
    if timeout_s is None:
        timeout_s = RUN_TIMEOUT_S
    _clear_run_artifacts(run_dir)
    simulator = build_dir / "obj_dir" / SIMULATOR_NAME
    if not simulator.is_file():
        raise ToolMissing(f"simulator not built: {simulator}")
    if not elf.is_file() or elf.stat().st_size == 0:
        raise IbexGateFailure(f"firmware ELF missing or empty: {elf}")

    argv = [
        str(simulator),
        str(simulation["meminit_arg"]).format(elf=elf),
        *extra_args,
    ]
    log_path = run_dir / "console.log"
    try:
        cp = run_and_log(argv, run_dir, timeout_s, log_path)
    except subprocess.TimeoutExpired as exc:
        raise IbexTimeout(
            f"simulation exceeded {timeout_s}s; see {log_path}"
        ) from exc
    except FileNotFoundError as exc:
        raise ToolMissing(f"simulator missing: {simulator}") from exc
    if cp.returncode != 0:
        raise IbexGateFailure(
            f"simulation failed with exit {cp.returncode}; see {log_path}"
        )

    console = _combined(cp)
    if console.count(str(simulation["termination_marker"])) != 1:
        raise IbexGateFailure(
            "expected exactly one software termination marker; "
            f"see {log_path}"
        )
    if SIM_BANNER not in console:
        raise IbexGateFailure(
            f"simulator banner missing from execution; see {log_path}"
        )
    cycles_match = re.search(r"^Cycles:\s+(\d+)\s*$", console, re.MULTILINE)
    instret_match = re.search(
        r"^Instructions Retired:\s+(\d+)\s*$", console, re.MULTILINE
    )
    if cycles_match is None or instret_match is None:
        raise IbexGateFailure(
            "simulator performance counters missing from execution; "
            f"see {log_path}"
        )
    cycles = int(cycles_match.group(1))
    instructions = int(instret_match.group(1))
    if cycles < int(simulation["min_cycles"]):
        raise IbexGateFailure(
            f"simulation cycles {cycles} < {simulation['min_cycles']}"
        )
    if instructions < int(simulation["min_instructions"]):
        raise IbexGateFailure(
            f"retired instructions {instructions} < "
            f"{simulation['min_instructions']}"
        )

    software_log = run_dir / "ibex_simple_system.log"
    if not software_log.is_file():
        raise IbexGateFailure(
            "firmware produced no SimCtrl output log "
            f"({software_log}); stdout is not accepted"
        )
    text = software_log.read_text(encoding="utf-8", errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]
    expected_line = f"IBEX_SMOKE_PASS checks={expected_checks}"
    if lines != [expected_line]:
        raise IbexGateFailure(
            f"firmware log must contain exactly {expected_line!r}, "
            f"got {lines[:4]!r}"
        )
    passes = PASS_RE.findall(text)
    if passes != [str(expected_checks)]:
        raise IbexGateFailure(
            f"expected one pass marker with checks={expected_checks}, "
            f"got {passes!r}"
        )
    if text.count("IBEX_SMOKE_PASS") != 1:
        raise IbexGateFailure("duplicate IBEX_SMOKE_PASS markers")
    fails = FAIL_RE.findall(text)
    if fails or "IBEX_SMOKE_FAIL" in text:
        raise IbexGateFailure(f"firmware reported failure markers: {fails!r}")

    global _LAST_RUN
    _LAST_RUN = {
        "checks": expected_checks,
        "cycles": cycles,
        "instructions": instructions,
        "elf": str(elf),
        "elf_sha256": _sha256(elf),
        "simulator": str(simulator),
        "simulator_sha256": _sha256(simulator),
        "termination_marker": str(simulation["termination_marker"]),
        "log": str(software_log),
    }
    (build_dir / "ibex_run.json").write_text(
        json.dumps(_LAST_RUN, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"IBEX_RUN_PASS checks={expected_checks} cycles={cycles} "
        f"instructions={instructions} elf_sha256={_LAST_RUN['elf_sha256']} "
        f"simulator_sha256={_LAST_RUN['simulator_sha256']}"
    )


def run_negative(build_dir: Path) -> None:
    """Real-CPU negative paths: forced check failure and a non-halting loop."""
    state = _require_state()
    lock = state.lock
    simulator = build_dir / "obj_dir" / SIMULATOR_NAME
    if not simulator.is_file():
        raise ToolMissing(f"simulator not built: {simulator}")
    formal_elf = build_dir / "firmware" / "ibex_smoke.elf"
    if not formal_elf.is_file():
        raise ToolMissing(f"formal firmware not built: {formal_elf}")
    formal_sha256 = _sha256(formal_elf)
    negative_root = build_dir / "negative"
    if negative_root.exists():
        shutil.rmtree(negative_root)
    negative_root.mkdir(parents=True)

    fail_dir = negative_root / "forced_fail"
    fail_dir.mkdir()
    fail_elf, fail_meta = _build_firmware(
        state,
        fail_dir,
        lock,
        defines=(f"-DIBEX_SMOKE_FORCE_FAIL_ID={NEGATIVE_FORCED_FAIL_ID}",),
        label="forced_fail",
    )
    fail_run = fail_dir / "run"
    try:
        run_baseline(
            build_dir,
            fail_elf,
            run_dir=fail_run,
            timeout_s=NEGATIVE_RUN_TIMEOUT_S,
        )
    except IbexGateFailure as exc:
        fail_reason = str(exc)
    else:
        raise IbexGateFailure("forced-fail firmware unexpectedly passed")
    fail_log = fail_run / "ibex_simple_system.log"
    if not fail_log.is_file():
        raise IbexGateFailure("forced-fail firmware produced no SimCtrl log")
    fail_text = fail_log.read_text(encoding="utf-8", errors="replace")
    fail_lines = [line for line in fail_text.splitlines() if line.strip()]
    expected_fail = f"IBEX_SMOKE_FAIL status={NEGATIVE_FORCED_FAIL_ID}"
    if fail_lines != [expected_fail]:
        raise IbexGateFailure(
            f"forced-fail firmware log must contain exactly {expected_fail!r}, "
            f"got {fail_lines[:4]!r}"
        )
    if "IBEX_SMOKE_PASS" in fail_text:
        raise IbexGateFailure("forced-fail firmware also printed a pass marker")
    fail_console = (fail_run / "console.log").read_text(
        encoding="utf-8", errors="replace"
    )
    marker = str(lock["simulation"]["termination_marker"])
    if fail_console.count(marker) != 1:
        raise IbexGateFailure(
            "forced-fail simulation did not stop through the SimCtrl halt"
        )
    if "IBEX_SMOKE_PASS" not in fail_reason:
        raise IbexGateFailure(
            f"forced-fail run failed for an unexpected reason: {fail_reason}"
        )
    print(
        f"IBEX_NEGATIVE_PASS variant=forced_fail exit=1 "
        f"marker={expected_fail!r} elf_sha256={fail_meta['sha256']}"
    )

    no_halt_dir = negative_root / "no_halt"
    no_halt_dir.mkdir()
    no_halt_elf, no_halt_meta = _build_firmware(
        state,
        no_halt_dir,
        lock,
        defines=("-DIBEX_SMOKE_NO_HALT",),
        label="no_halt",
    )
    no_halt_run = no_halt_dir / "run"
    try:
        run_baseline(
            build_dir,
            no_halt_elf,
            run_dir=no_halt_run,
            timeout_s=NEGATIVE_RUN_TIMEOUT_S,
            extra_args=("+ibex_tracer_enable=0",),
        )
    except IbexTimeout:
        pass
    else:
        raise IbexGateFailure("no-halt firmware unexpectedly terminated")
    no_halt_console_path = no_halt_run / "console.log"
    if not no_halt_console_path.is_file():
        raise IbexGateFailure(
            f"no-halt run left no timeout log at {no_halt_console_path}"
        )
    no_halt_console = no_halt_console_path.read_text(
        encoding="utf-8", errors="replace"
    )
    expected_timeout = f"TIMEOUT after {NEGATIVE_RUN_TIMEOUT_S}s"
    if expected_timeout not in no_halt_console:
        raise IbexGateFailure(
            f"no-halt log lacks {expected_timeout!r}: "
            f"{no_halt_console[:400]!r}"
        )
    if "cleanup_scope:" not in no_halt_console:
        raise IbexGateFailure("no-halt log lacks the cleanup scope record")
    if "+ibex_tracer_enable=0" not in no_halt_console:
        raise IbexGateFailure(
            "no-halt run did not request tracer disable; trace growth "
            "would be unbounded"
        )
    if any(no_halt_run.glob("trace_core_*.log")):
        raise IbexGateFailure(
            "no-halt run wrote an instruction trace despite disabling it"
        )
    if "IBEX_SMOKE_PASS" in no_halt_console:
        raise IbexGateFailure("no-halt simulation printed a pass marker")
    no_halt_software_log = no_halt_run / "ibex_simple_system.log"
    if no_halt_software_log.is_file():
        no_halt_text = no_halt_software_log.read_text(
            encoding="utf-8", errors="replace"
        )
        if "IBEX_SMOKE_PASS" in no_halt_text or "IBEX_SMOKE_FAIL" in no_halt_text:
            raise IbexGateFailure(
                "no-halt firmware wrote a completion marker before timing out"
            )
    if _sha256(formal_elf) != formal_sha256:
        raise IbexGateFailure("negative runs modified the formal firmware ELF")
    print(
        f"IBEX_NEGATIVE_PASS variant=no_halt exit=2 "
        f"timeout={NEGATIVE_RUN_TIMEOUT_S}s elf_sha256={no_halt_meta['sha256']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        nargs="?",
        choices=("deps", "build", "run", "negative", "all"),
        default="all",
    )
    parser.add_argument(
        "--lock", type=Path, default=LOCK_PATH, help="dependency lock JSON"
    )
    args = parser.parse_args()
    try:
        verify_dependencies(args.lock)
        if args.phase in ("build", "all"):
            elf = build_baseline(IBEX_BUILD)
        else:
            elf = IBEX_BUILD / "firmware" / "ibex_smoke.elf"
        if args.phase in ("run", "all"):
            run_baseline(IBEX_BUILD, elf)
        if args.phase in ("negative", "all"):
            run_negative(IBEX_BUILD)
        if args.phase == "all":
            assert _LAST_RUN is not None
            print(
                f"IBEX_GATE_PASS top={TOP} "
                f"checks={_LAST_RUN['checks']} negative_paths=2 "
                f"elf_sha256={_LAST_RUN['elf_sha256']} "
                f"simulator_sha256={_LAST_RUN['simulator_sha256']}"
            )
    except (subprocess.TimeoutExpired, IbexTimeout) as exc:
        print(f"IBEX_TIMEOUT: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ToolMissing) as exc:
        print(f"IBEX_BLOCKED: {exc}", file=sys.stderr)
        return 3
    except IbexGateFailure as exc:
        print(f"IBEX_FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
