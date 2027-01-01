"""Signed, resumable, atomic first-run model installation for Malbit."""
from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import json
import os
from startup_context import get_startup_context
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PureWindowsPath
from contextlib import contextmanager

from device_capabilities import detect_capabilities, select_certified_bootstrap_profile
from platform_paths import application_data_root, platform_id
from release_artifact_authority import (
    AuthorityError,
    load_json_bytes,
    validate_model_manifest,
    verify_release_authority,
    verified_profile_tuple,
    validate_failover_install_receipt,
)


INSTALL_RESERVE_BYTES = 64 * 1024**2  # Metadata transactions and emergency capture headroom.
CHUNK = 1024 * 1024
POINTER_SCHEMA_VERSION = 1
MAX_ARCHIVE_ENTRIES = 100_000
MAX_MEMBER_COMPRESSION_RATIO = 200
STABLE_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_POINTER_LOCK_STATE = threading.local()

# Windows filesystem access masks used by the shared-model DACL verifier.
# Shared enterprise models are an executable inference input, so a permissive
# DACL is an integrity failure even when every file still matches its signed
# hash at the instant of inspection.
_SYSTEM_SID = "S-1-5-18"
_ADMINISTRATORS_SID = "S-1-5-32-544"
_USERS_SID = "S-1-5-32-545"
_AUTHENTICATED_USERS_SID = "S-1-5-11"
_EVERYONE_SID = "S-1-1-0"
_TRUSTED_WRITER_SIDS = {_SYSTEM_SID, _ADMINISTRATORS_SID}
_LOW_PRIVILEGE_SIDS = {
    _USERS_SID, _AUTHENTICATED_USERS_SID, _EVERYONE_SID,
}
_WRITE_ACCESS = (
    0x00000002  # FILE_WRITE_DATA / FILE_ADD_FILE
    | 0x00000004  # FILE_APPEND_DATA / FILE_ADD_SUBDIRECTORY
    | 0x00000010  # FILE_WRITE_EA
    | 0x00000040  # FILE_DELETE_CHILD
    | 0x00000100  # FILE_WRITE_ATTRIBUTES
    | 0x00010000  # DELETE
    | 0x00040000  # WRITE_DAC
    | 0x00080000  # WRITE_OWNER
    | 0x10000000  # GENERIC_ALL
    | 0x40000000  # GENERIC_WRITE
)
_READ_DATA_ACCESS = 0x00000001
_READ_CONTROL_ACCESS = 0x00020000
_GENERIC_READ_ACCESS = 0x80000000
_READ_DENY_ACCESS = (
    _READ_DATA_ACCESS | _READ_CONTROL_ACCESS | _GENERIC_READ_ACCESS | 0x10000000
)


class ModelInstallError(RuntimeError):
    pass


def _evaluate_shared_model_acl(path: Path, report: dict) -> list[str]:
    """Return deterministic violations for one native Windows ACL report."""
    violations: list[str] = []
    owner = report.get("owner")
    if owner not in _TRUSTED_WRITER_SIDS:
        violations.append(
            f"{path}: owner must be SYSTEM or BUILTIN\\Administrators"
        )
    if not report.get("dacl_present") or report.get("null_dacl"):
        violations.append(f"{path}: a non-null DACL is required")
        return violations
    entries = report.get("entries")
    if not isinstance(entries, list):
        return violations + [f"{path}: DACL entries are unavailable"]

    trusted_writers: set[str] = set()
    users_can_read = False
    users_read_denied = False
    for entry in entries:
        if not isinstance(entry, dict):
            violations.append(f"{path}: malformed DACL entry")
            continue
        sid = entry.get("sid")
        kind = entry.get("type")
        mask = entry.get("mask")
        if not isinstance(sid, str) or kind not in {"allow", "deny"} \
                or not isinstance(mask, int):
            violations.append(f"{path}: malformed DACL entry")
            continue
        if kind == "allow" and mask & _WRITE_ACCESS:
            if sid not in _TRUSTED_WRITER_SIDS:
                violations.append(
                    f"{path}: write-capable access is granted to untrusted SID {sid}"
                )
            else:
                trusted_writers.add(sid)
        if sid in _LOW_PRIVILEGE_SIDS:
            if kind == "allow" and (
                mask & _GENERIC_READ_ACCESS
                or mask & _READ_DATA_ACCESS and mask & _READ_CONTROL_ACCESS
            ):
                users_can_read = True
            if kind == "deny" and mask & _READ_DENY_ACCESS:
                users_read_denied = True
    missing = _TRUSTED_WRITER_SIDS - trusted_writers
    if missing:
        violations.append(
            f"{path}: SYSTEM and BUILTIN\\Administrators must both retain write access"
        )
    if not users_can_read or users_read_denied:
        violations.append(f"{path}: Users must have effective read-only access")
    return violations


def _windows_acl_report(path: Path) -> dict:
    """Read owner and DACL with Win32 security APIs, without localized tools."""
    if os.name != "nt":
        raise ModelInstallError(
            "shared model ACL verification requires the native Windows runtime"
        )
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_security = advapi32.GetNamedSecurityInfoW
    get_security.argtypes = [
        wintypes.LPWSTR, ctypes.c_int, wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    get_security.restype = wintypes.DWORD
    convert_sid = advapi32.ConvertSidToStringSidW
    convert_sid.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    convert_sid.restype = wintypes.BOOL
    get_ace = advapi32.GetAce
    get_ace.argtypes = [ctypes.c_void_p, wintypes.DWORD,
                        ctypes.POINTER(ctypes.c_void_p)]
    get_ace.restype = wintypes.BOOL
    local_free = kernel32.LocalFree
    local_free.argtypes = [ctypes.c_void_p]
    local_free.restype = ctypes.c_void_p

    owner = ctypes.c_void_p()
    dacl = ctypes.c_void_p()
    descriptor = ctypes.c_void_p()
    status = get_security(
        str(path), 1, 0x00000001 | 0x00000004,
        ctypes.byref(owner), None, ctypes.byref(dacl), None,
        ctypes.byref(descriptor),
    )
    if status:
        raise ModelInstallError(
            f"cannot inspect shared model ACL for {path} (Win32 error {status})"
        )

    def sid_string(pointer: int | None) -> str:
        if not pointer:
            raise ModelInstallError(f"shared model ACL has a missing SID: {path}")
        rendered = ctypes.c_void_p()
        if not convert_sid(pointer, ctypes.byref(rendered)):
            raise ModelInstallError(
                f"cannot decode shared model SID for {path} "
                f"(Win32 error {ctypes.get_last_error()})"
            )
        try:
            return ctypes.wstring_at(rendered.value)
        finally:
            local_free(rendered)

    try:
        if not owner.value:
            raise ModelInstallError(f"shared model owner is unavailable: {path}")
        entries = []
        if dacl.value:
            # ACL header: revision, padding, byte size, ACE count, padding.
            ace_count = ctypes.c_ushort.from_address(dacl.value + 4).value
            for index in range(ace_count):
                ace = ctypes.c_void_p()
                if not get_ace(dacl, index, ctypes.byref(ace)):
                    raise ModelInstallError(
                        f"cannot inspect shared model DACL entry for {path} "
                        f"(Win32 error {ctypes.get_last_error()})"
                    )
                address = int(ace.value)
                ace_type = ctypes.c_ubyte.from_address(address).value
                if ace_type not in {0, 1, 5, 6, 9, 10, 11, 12}:
                    raise ModelInstallError(
                        f"unsupported shared model DACL entry type {ace_type}: {path}"
                    )
                mask = ctypes.c_uint32.from_address(address + 4).value
                sid_offset = 8
                if ace_type in {5, 6, 11, 12}:
                    object_flags = ctypes.c_uint32.from_address(address + 8).value
                    sid_offset = 12
                    if object_flags & 0x1:
                        sid_offset += 16
                    if object_flags & 0x2:
                        sid_offset += 16
                entries.append({
                    "type": "deny" if ace_type in {1, 6, 10, 12} else "allow",
                    "mask": mask,
                    "sid": sid_string(address + sid_offset),
                })
        return {
            "owner": sid_string(owner.value),
            "dacl_present": True,
            "null_dacl": not bool(dacl.value),
            "entries": entries,
        }
    finally:
        if descriptor.value:
            local_free(descriptor)


def verify_shared_model_acl(
    root: Path,
    inspector=None,
) -> dict:
    """Fail closed unless every shared-model object has the enterprise ACL."""
    inspect = inspector or _windows_acl_report
    try:
        root_stat = root.lstat()
    except OSError as exc:
        raise ModelInstallError("shared model root is missing or unreadable") from exc
    if not stat.S_ISDIR(root_stat.st_mode):
        raise ModelInstallError("shared model root must be a directory")
    paths = [root]
    try:
        paths.extend(sorted(root.rglob("*"), key=lambda item: item.as_posix()))
    except OSError as exc:
        raise ModelInstallError("shared model tree is unreadable") from exc
    violations: list[str] = []
    for path in paths:
        try:
            metadata = path.lstat()
        except OSError as exc:
            raise ModelInstallError(
                f"shared model object is missing or unreadable: {path}"
            ) from exc
        if stat.S_ISLNK(metadata.st_mode) or (
            getattr(metadata, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        ):
            raise ModelInstallError(
                f"shared model tree contains a link or reparse point: {path}"
            )
        try:
            report = inspect(path)
        except ModelInstallError:
            raise
        except Exception as exc:
            raise ModelInstallError(
                f"shared model ACL inspection failed for {path}"
            ) from exc
        violations.extend(_evaluate_shared_model_acl(path, report))
    if violations:
        detail = "; ".join(violations[:8])
        if len(violations) > 8:
            detail += f"; and {len(violations) - 8} more violation(s)"
        raise ModelInstallError(f"shared model ACL verification failed: {detail}")
    return {
        "valid": True,
        "checked_paths": len(paths),
        "owner_policy": "SYSTEM_or_BUILTIN_Administrators",
        "writer_policy": "SYSTEM_and_BUILTIN_Administrators_only",
        "reader_policy": "Users_read_only",
    }


def _write_progress(control: Path, phase: str, artifact: str | None = None,
                    downloaded: int = 0, total: int = 0,
                    detail: str | None = None) -> None:
    control.mkdir(parents=True, exist_ok=True)
    payload = {"phase": phase, "artifact": artifact,
               "downloaded_bytes": downloaded, "total_bytes": total,
               "detail": detail}
    temporary = control / "progress.json.tmp"
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, sort_keys=True)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, control / "progress.json")


def _read_release_pointer(root: Path, name: str) -> str | None:
    pointer = root / f"{name}.json"
    try:
        payload = json.loads(pointer.read_text(encoding="utf-8"))
        release = str(payload["release"])
        if (payload.get("schema_version") != POINTER_SCHEMA_VERSION
                or not release or release in {".", ".."}
                or "/" in release or "\\" in release):
            raise ModelInstallError(f"invalid {name} model pointer")
        return release
    except FileNotFoundError:
        pass
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ModelInstallError(f"invalid {name} model pointer") from exc
    # Permanent reader compatibility for v1's Unix symlinks.
    legacy = root / name
    if legacy.is_symlink():
        target = Path(os.readlink(legacy))
        if len(target.parts) == 2 and target.parts[0] == "versions":
            return target.parts[1]
        raise ModelInstallError(f"invalid legacy {name} model pointer")
    return None


def _pointer_bytes(root: Path, name: str) -> tuple[bytes | None, str | None, str]:
    """Read one pointer as an exact generation, rejecting links and loose schemas."""
    pointer = root / f"{name}.json"
    try:
        metadata = pointer.lstat()
        if (stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode)
                or metadata.st_nlink != 1):
            raise ModelInstallError(f"unsafe {name} model pointer")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(pointer, flags)
        try:
            opened = os.fstat(descriptor)
            if (opened.st_dev, opened.st_ino) != (metadata.st_dev, metadata.st_ino):
                raise ModelInstallError(f"changed {name} model pointer")
            with os.fdopen(descriptor, "rb", closefd=False) as handle:
                raw = handle.read()
        finally:
            os.close(descriptor)
    except FileNotFoundError:
        return None, None, hashlib.sha256(b"").hexdigest()
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelInstallError(f"invalid {name} model pointer") from exc
    if (not isinstance(payload, dict)
            or set(payload) != {"schema_version", "release"}
            or payload.get("schema_version") != POINTER_SCHEMA_VERSION):
        raise ModelInstallError(f"invalid {name} model pointer")
    release = payload.get("release")
    if (not isinstance(release, str) or not release or release in {".", ".."}
            or "/" in release or "\\" in release):
        raise ModelInstallError(f"invalid {name} model pointer")
    return raw, release, hashlib.sha256(raw).hexdigest()


@contextmanager
def _pointer_lock(root: Path, *, exclusive: bool):
    """Process-wide and OS-wide lock shared by every pointer reader/writer."""
    depth = getattr(_POINTER_LOCK_STATE, "depth", 0)
    if depth:
        _POINTER_LOCK_STATE.depth = depth + 1
        try:
            yield
        finally:
            _POINTER_LOCK_STATE.depth -= 1
        return
    control = root / "control"
    control.mkdir(parents=True, exist_ok=True)
    control_meta = control.lstat()
    if stat.S_ISLNK(control_meta.st_mode) or not stat.S_ISDIR(control_meta.st_mode):
        raise ModelInstallError("model pointer control directory is unsafe")
    path = control / "model-pointer.lock"
    descriptor = os.open(
        path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600
    )
    locked = False
    try:
        lock_meta = os.fstat(descriptor)
        if (not stat.S_ISREG(lock_meta.st_mode) or lock_meta.st_nlink != 1
                or lock_meta.st_uid != control_meta.st_uid
                or lock_meta.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
            raise ModelInstallError("model pointer lock file is unsafe")
        if os.name == "nt":
            import msvcrt
            os.lseek(descriptor, 0, os.SEEK_SET)
            if os.fstat(descriptor).st_size == 0:
                os.write(descriptor, b"0")
                os.fsync(descriptor)
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(descriptor, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        locked = True
        _POINTER_LOCK_STATE.depth = 1
        yield
    finally:
        _POINTER_LOCK_STATE.depth = 0
        if locked and os.name == "nt":
            import msvcrt
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
        elif locked:
            import fcntl
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _write_release_pointer_unlocked(root: Path, name: str, release: str) -> None:
    if not release or release in {".", ".."} or "/" in release or "\\" in release:
        raise ModelInstallError(f"invalid {name} release")
    temporary = root / f".{name}.json.tmp"
    with temporary.open("w", encoding="utf-8") as output:
        json.dump({"schema_version": POINTER_SCHEMA_VERSION, "release": release},
                  output, indent=2, sort_keys=True)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, root / f"{name}.json")
    _fsync_directory(root)


def _write_release_pointer(root: Path, name: str, release: str) -> None:
    with _pointer_lock(root, exclusive=True):
        _write_release_pointer_unlocked(root, name, release)


def _activate_release(root: Path, release: str) -> None:
    """Atomically make an already-verified release active.

    This is deliberately idempotent so a crash after moving the verified
    version into place but before switching active.json can be recovered by
    simply rerunning installation.
    """
    with _pointer_lock(root, exclusive=True):
        current = _read_release_pointer(root, "active")
        if current == release:
            return
        if current:
            _write_release_pointer(root, "previous", current)
        _write_release_pointer(root, "active", release)


def resolve_release_dir(root: Path, name: str = "active") -> Path | None:
    release = _read_release_pointer(root, name)
    if release is None:
        return None
    target = root / "versions" / release
    if not target.is_dir():
        raise ModelInstallError(f"{name} model target is missing")
    return target


def _safe_relative(value: str) -> Path:
    # Validate with both separator conventions regardless of the host running
    # the installer.  A ZIP made on Windows must not turn ``..\escape`` into a
    # harmless-looking literal filename when inspected on macOS (or vice
    # versa).  Colons are forbidden because they address NTFS alternate data
    # streams and drive-relative paths on Windows.
    if not value or "\x00" in value:
        raise ModelInstallError("artifact path escapes model root")
    portable = value.replace("\\", "/")
    windows = PureWindowsPath(value)
    parts = portable.split("/")
    if (portable.startswith("/") or windows.is_absolute() or windows.drive
            or not parts or any(part in {"", ".", ".."} for part in parts)
            or any(":" in part for part in parts)):
        raise ModelInstallError("artifact path escapes model root")
    return Path(*parts)


def _version_tuple(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in value.split("-")[0].split("."))
    except ValueError as exc:
        raise ModelInstallError(f"invalid semantic version: {value}") from exc


def _sysctl(name: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", name], text=True).strip()
    except Exception:
        return ""


def preflight(root: Path, capabilities: dict | None = None) -> dict:
    capabilities = capabilities or detect_capabilities(disk_root=root.parent)
    platform_name = capabilities.get("platform", platform_id())
    memory = int(capabilities.get("memory_bytes") or 0)
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    reasons = []
    if platform_name == "macos-arm64":
        macos = platform.mac_ver()[0]
        major = int(macos.split(".", 1)[0]) if macos else 0
        if major < 26:
            reasons.append("macOS 26 or newer is required")
    elif platform_name == "windows-x86_64":
        # Company distribution targets supported 64-bit Windows. Exact Windows
        # build policy is enforced by the signed release manifest/IT rollout;
        # this preflight rejects legacy/non-x64 platforms without relying on
        # Windows' historically ambiguous release string.
        if capabilities.get("os") != "windows":
            reasons.append("Windows capability detection is inconsistent")
        if (capabilities.get("hardware_authority") != "windows_native_dxgi_v1"
                or capabilities.get("hardware_authority_valid") is not True):
            reasons.append("native Win32/DXGI hardware authority is required")
        build = capabilities.get("windows_build")
        if not isinstance(build, int) or build < 26100:
            reasons.append("Windows 11 24H2 (build 26100) or newer is required")
    else:
        reasons.append(f"unsupported production platform: {platform_name}")
    return {"valid": not reasons, "reasons": reasons,
            "platform": platform_name,
            "os_version": capabilities.get("os_version"),
            "architecture": capabilities.get("architecture", platform.machine()),
            "memory_bytes": memory, "free_bytes": free,
            "gpus": capabilities.get("gpus", []),
            "inference_backends": capabilities.get("inference_backends", [])}


def _verify_manifest_version(manifest_path: Path, signature_path: Path,
                             public_key_path: Path, *, expected_version: int) -> dict:
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError as exc:
        raise ModelInstallError("cryptography runtime dependency is missing") from exc
    body = manifest_path.read_bytes()
    signature = base64.b64decode(signature_path.read_text(encoding="ascii").strip(),
                                 validate=True)
    raw_key = base64.b64decode(public_key_path.read_text(encoding="ascii").strip(),
                               validate=True)
    if len(raw_key) != 32:
        raise ModelInstallError("Ed25519 public key must be exactly 32 bytes")
    try:
        Ed25519PublicKey.from_public_bytes(raw_key).verify(signature, body)
    except Exception as exc:
        raise ModelInstallError("model manifest signature is invalid") from exc
    manifest = json.loads(body)
    schema_version = manifest.get("schema_version")
    required = ({"schema_version", "release_identity", "release", "artifacts", "smoke_tests"}
                if schema_version == 2 else {"schema_version", "release", "artifacts"})
    if not required <= manifest.keys() or not isinstance(manifest["artifacts"], list):
        raise ModelInstallError("model manifest schema is incomplete")
    if schema_version != expected_version or not manifest["artifacts"]:
        raise ModelInstallError("unsupported or empty model manifest")
    if schema_version == 2:
        try:
            validate_model_manifest(manifest, platform_id())
        except AuthorityError as exc:
            raise ModelInstallError(f"model manifest v2 authority is invalid: {exc}") from exc
    if not isinstance(manifest.get("smoke_tests"), list) or not manifest["smoke_tests"]:
        raise ModelInstallError("model manifest must declare fail-closed smoke tests")
    release = manifest.get("release")
    if not isinstance(release, str) or not STABLE_ID_PATTERN.fullmatch(release):
        raise ModelInstallError("model release must have a stable path-safe identity")
    if any(not isinstance(artifact, dict) for artifact in manifest["artifacts"]):
        raise ModelInstallError("model artifacts must be objects")

    ids: set[str] = set()
    destinations: set[str] = set()
    required_artifact_fields = {
        "id", "version", "platform", "bytes", "sha256", "license",
        "destination", "minimum_app_version",
    }
    if schema_version == 2:
        required_artifact_fields |= {"kind", "runtime_name"}
    for artifact in manifest["artifacts"]:
        if not required_artifact_fields <= artifact.keys():
            raise ModelInstallError(
                f"artifact schema incomplete: {artifact.get('id', '?')}"
            )
        identifier = artifact.get("id")
        destination = artifact.get("destination")
        if (not isinstance(identifier, str)
                or not STABLE_ID_PATTERN.fullmatch(identifier)
                or identifier.casefold() in ids):
            raise ModelInstallError(
                "model artifact IDs must be unique stable identities"
            )
        ids.add(identifier.casefold())
        if not isinstance(destination, str):
            raise ModelInstallError(
                "model artifact destinations must be unique safe paths"
            )
        destination_key = _safe_relative(destination).as_posix().casefold()
        if destination_key in destinations:
            raise ModelInstallError(
                "model artifact destinations must be unique safe paths"
            )
        destinations.add(destination_key)
        if (not isinstance(artifact.get("version"), str)
                or not artifact["version"]
                or not isinstance(artifact.get("license"), str)
                or not artifact["license"]
                or artifact.get("platform") not in {
                    "all", "macos-arm64", "windows-x86_64",
                }):
            raise ModelInstallError(
                f"artifact metadata is incomplete for {identifier}"
            )
        if schema_version == 2:
            if artifact.get("kind") not in {
                "asr-model", "translation-model", "runtime-helper",
            }:
                raise ModelInstallError(f"unsupported signed artifact kind for {identifier}")
            runtime_name = artifact.get("runtime_name")
            if not isinstance(runtime_name, str) or not runtime_name:
                raise ModelInstallError(f"signed runtime name is missing for {identifier}")

    smoke_paths: set[str] = set()
    normalized_smoke_tests: list[Path] = []
    for test in manifest["smoke_tests"]:
        if not isinstance(test, dict) or not isinstance(test.get("path"), str):
            raise ModelInstallError("invalid model smoke-test declaration")
        path = _safe_relative(test["path"])
        path_identity = path.as_posix().casefold()
        if path_identity in smoke_paths:
            raise ModelInstallError("model smoke-test paths must be unique")
        smoke_paths.add(path_identity)
        normalized_smoke_tests.append(path)
        minimum = test.get("minimum_bytes", 1)
        if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum <= 0:
            raise ModelInstallError("model smoke-test minimum_bytes must be positive")
        magic = test.get("magic_hex")
        if magic is not None:
            if (not isinstance(magic, str) or not magic
                    or len(magic) % 2 or not re.fullmatch(r"[0-9a-fA-F]+", magic)):
                raise ModelInstallError("invalid model smoke-test magic_hex")
    for artifact in manifest["artifacts"]:
        destination = _safe_relative(str(artifact["destination"]))
        if not any(
            test_path == destination or destination in test_path.parents
            for test_path in normalized_smoke_tests
        ):
            raise ModelInstallError(
                f"artifact {artifact['id']} lacks a signed smoke test"
            )

    part_ids: set[str] = set()
    source_urls: set[str] = set()
    app_version = get_startup_context().app_version
    for artifact in manifest["artifacts"]:
        identifier = str(artifact["id"])
        if not re.fullmatch(r"[0-9a-fA-F]{64}", str(artifact.get("sha256", ""))):
            raise ModelInstallError(f"invalid SHA-256 for {identifier}")
        artifact_bytes = _positive_byte_count(
            artifact.get("bytes"), f"model artifact {identifier}"
        )
        sources = _artifact_download_sources(artifact)
        for source in sources:
            url = _validate_signed_download_url(
                source["url"], what=f"model source {source['id']}"
            )
            url_identity = _download_url_identity(url)
            if url_identity in source_urls:
                raise ModelInstallError("model source URLs must be unique")
            source_urls.add(url_identity)
            if source["multipart"]:
                part_identity = source["id"].casefold()
                if part_identity in ids or part_identity in part_ids:
                    raise ModelInstallError(
                        "model part IDs must be globally unique stable identities"
                    )
                part_ids.add(part_identity)
        if sum(source["bytes"] for source in sources) != artifact_bytes:
            raise ModelInstallError(
                f"model source bytes do not reconstruct {identifier} exactly"
            )
        if _version_tuple(app_version) < _version_tuple(str(artifact.get("minimum_app_version", ""))):
            raise ModelInstallError(f"{identifier} requires a newer Malbit version")
        artifact_format = artifact.get("format", "file")
        if artifact_format not in {"file", "zip"}:
            raise ModelInstallError(
                f"unsupported model artifact format for {identifier}"
            )
        if artifact_format == "zip" and not re.fullmatch(
                r"[0-9a-fA-F]{64}", str(artifact.get("content_manifest_sha256", ""))):
            raise ModelInstallError(f"zip artifact {identifier} needs a signed content digest")
        if artifact_format == "zip":
            extracted_bytes = artifact.get("extracted_bytes")
            if (isinstance(extracted_bytes, bool)
                    or not isinstance(extracted_bytes, int)
                    or extracted_bytes <= 0):
                raise ModelInstallError(
                    f"zip artifact {identifier} needs a positive signed extracted_bytes"
                )
    return manifest


def verify_manifest(manifest_path: Path, signature_path: Path,
                    public_key_path: Path) -> dict:
    """Strict production parser: signed schema v2 only."""
    return _verify_manifest_version(
        manifest_path, signature_path, public_key_path, expected_version=2
    )


def verify_manifest_v1_development(manifest_path: Path, signature_path: Path,
                                   public_key_path: Path) -> dict:
    """Explicit legacy reader for development fixtures; never a strict fallback."""
    return _verify_manifest_version(
        manifest_path, signature_path, public_key_path, expected_version=1
    )


def _positive_byte_count(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ModelInstallError(f"{label} must declare a positive byte count")
    return value


def _artifact_download_sources(artifact: dict) -> list[dict]:
    """Return one legacy source or an exact, explicitly ordered part list.

    ``url`` remains the permanent legacy form. ``parts`` is a backward-
    compatible optional form in the signed v1 envelope: using both is rejected
    because there must be exactly one authoritative byte sequence. Part order
    is represented twice (array position plus ``index``) and the two must agree,
    preventing sparse, duplicate, or presentation-order ambiguity.
    """
    identifier = str(artifact.get("id", "?"))
    has_url = "url" in artifact
    has_parts = "parts" in artifact
    if has_url == has_parts:
        raise ModelInstallError(
            f"artifact {identifier} must declare exactly one of url or parts"
        )
    if has_url:
        url = artifact.get("url")
        if not isinstance(url, str) or not url:
            raise ModelInstallError(f"model URL for {identifier} is missing")
        return [{
            "id": identifier,
            "index": 0,
            "url": url,
            "bytes": _positive_byte_count(
                artifact.get("bytes"), f"model artifact {identifier}"
            ),
            "sha256": str(artifact.get("sha256", "")),
            "multipart": False,
        }]

    parts = artifact.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ModelInstallError(
            f"multipart artifact {identifier} must declare nonempty parts"
        )
    sources: list[dict] = []
    local_ids: set[str] = set()
    local_urls: set[str] = set()
    for expected_index, part in enumerate(parts):
        if not isinstance(part, dict):
            raise ModelInstallError(
                f"multipart artifact {identifier} has a malformed part"
            )
        part_id = part.get("id")
        index = part.get("index")
        if (not isinstance(part_id, str)
                or not STABLE_ID_PATTERN.fullmatch(part_id)):
            raise ModelInstallError(
                f"multipart artifact {identifier} has an invalid part identity"
            )
        folded_id = part_id.casefold()
        if folded_id in local_ids:
            raise ModelInstallError(
                f"multipart artifact {identifier} has duplicate part identities"
            )
        local_ids.add(folded_id)
        if (isinstance(index, bool) or not isinstance(index, int)
                or index != expected_index):
            raise ModelInstallError(
                f"multipart artifact {identifier} part indexes must be contiguous "
                "and match signed array order"
            )
        part_sha = str(part.get("sha256", ""))
        if not re.fullmatch(r"[0-9a-fA-F]{64}", part_sha):
            raise ModelInstallError(f"invalid SHA-256 for model part {part_id}")
        url = part.get("url")
        if not isinstance(url, str) or not url:
            raise ModelInstallError(f"model URL for part {part_id} is missing")
        if url in local_urls:
            raise ModelInstallError(
                f"multipart artifact {identifier} has duplicate part URLs"
            )
        local_urls.add(url)
        sources.append({
            "id": part_id,
            "index": index,
            "url": url,
            "bytes": _positive_byte_count(
                part.get("bytes"), f"model part {part_id}"
            ),
            "sha256": part_sha,
            "multipart": True,
        })
    return sources


def _validate_signed_download_url(value: str, *, what: str) -> str:
    """Require an absolute, credential-free HTTPS URL on the release hosts."""
    if value != value.strip() or any(ord(character) < 0x20 for character in value):
        raise ModelInstallError(f"{what} URL is malformed")
    parsed = urllib.parse.urlsplit(value)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ModelInstallError(f"{what} URL is malformed") from exc
    if (parsed.scheme.lower() != "https" or not parsed.netloc
            or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.fragment or port not in {None, 443}):
        raise ModelInstallError(
            f"{what} must use an absolute credential-free HTTPS URL"
        )
    _check_download_host(value, what=what)
    return value


def _download_url_identity(value: str) -> str:
    parsed = urllib.parse.urlsplit(value)
    host = (parsed.hostname or "").lower()
    authority = host if parsed.port in {None, 443} else f"{host}:{parsed.port}"
    return urllib.parse.urlunsplit((
        parsed.scheme.lower(), authority, parsed.path or "/", parsed.query, ""
    ))


def select_manifest_artifacts(manifest: dict, artifact_ids: list[str]) -> dict:
    """Derive a profile-specific install from a fully verified signed manifest.

    The signed document may advertise several certified device tiers. A laptop
    downloads only the exact ASR/MT artifacts selected for its hardware. The
    derived release ID includes the selection, preventing two different
    subsets from ever sharing an activation directory.
    """
    requested = list(dict.fromkeys(artifact_ids))
    if not requested:
        raise ModelInstallError("no model artifacts were selected for this device")
    available = {str(item.get("id")): item for item in manifest.get("artifacts", [])}
    missing = [identifier for identifier in requested if identifier not in available]
    if missing:
        raise ModelInstallError(
            "selected model artifacts are absent from the signed manifest: "
            + ", ".join(missing)
        )
    selected = [available[identifier] for identifier in requested]
    destinations = [Path(str(item["destination"])) for item in selected]
    smoke_tests = []
    for test in manifest.get("smoke_tests", []):
        test_path = Path(str(test.get("path", "")))
        if any(test_path == destination or destination in test_path.parents
               for destination in destinations):
            smoke_tests.append(test)
    if len(smoke_tests) < len(selected):
        covered = {
            str(item["id"]): any(
                Path(str(test.get("path", ""))) == Path(str(item["destination"]))
                or Path(str(item["destination"])) in Path(
                    str(test.get("path", ""))).parents
                for test in smoke_tests
            )
            for item in selected
        }
        uncovered = [identifier for identifier, present in covered.items() if not present]
        if uncovered:
            raise ModelInstallError(
                "selected artifacts lack signed smoke tests: " + ", ".join(uncovered)
            )
    selection_digest = hashlib.sha256(
        "\0".join(sorted(requested)).encode("utf-8")
    ).hexdigest()[:12]
    derived = dict(manifest)
    derived["source_release"] = manifest["release"]
    derived["release"] = f"{manifest['release']}--{selection_digest}"
    derived["selected_artifact_ids"] = requested
    derived["artifacts"] = selected
    derived["smoke_tests"] = smoke_tests
    return derived


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_downloaded_artifact(path: Path, expected_bytes: int,
                               expected_sha256: str, identifier: str) -> None:
    """Fail-closed byte envelope shared by model and hostile-update QA."""
    if not path.is_file() or path.stat().st_size != expected_bytes:
        raise ModelInstallError(f"size mismatch for {identifier}")
    if _sha256(path).lower() != expected_sha256.lower():
        raise ModelInstallError(f"SHA-256 mismatch for {identifier}")


def _directory_digest(root: Path) -> str:
    rows = []
    for path in sorted(root.rglob("*")):
        metadata = path.lstat()
        if stat.S_ISLNK(metadata.st_mode) or (
            getattr(metadata, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        ):
            raise ModelInstallError(
                f"model content contains a link or reparse point: "
                f"{path.relative_to(root).as_posix()}"
            )
        if stat.S_ISDIR(metadata.st_mode):
            continue
        if not stat.S_ISREG(metadata.st_mode):
            raise ModelInstallError(
                f"model content contains a non-regular file: "
                f"{path.relative_to(root).as_posix()}"
            )
        rows.append(f"{path.relative_to(root).as_posix()}\0{_sha256(path)}\n")
    return hashlib.sha256("".join(rows).encode("utf-8")).hexdigest()


def _directory_regular_bytes(root: Path) -> int:
    total = 0
    for path in root.rglob("*"):
        metadata = path.lstat()
        if stat.S_ISLNK(metadata.st_mode) or (
            getattr(metadata, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        ):
            raise ModelInstallError(
                f"model content contains a link or reparse point: "
                f"{path.relative_to(root).as_posix()}"
            )
        if stat.S_ISDIR(metadata.st_mode):
            continue
        if not stat.S_ISREG(metadata.st_mode):
            raise ModelInstallError(
                f"model content contains a non-regular file: "
                f"{path.relative_to(root).as_posix()}"
            )
        total += metadata.st_size
    return total


def _assert_no_link_components(root: Path, path: Path, label: str) -> None:
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ModelInstallError(f"{label} escapes the active model release") from exc
    current = root
    for part in relative.parts:
        current = current / part
        try:
            metadata = current.lstat()
        except OSError as exc:
            raise ModelInstallError(f"{label} is missing or unreadable") from exc
        if stat.S_ISLNK(metadata.st_mode) or (
            getattr(metadata, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        ):
            raise ModelInstallError(f"{label} contains a link or reparse point")


def verify_active_release(
    root: Path,
    trusted_public_key: Path,
    required_artifact_ids: list[str] | None = None,
    pointer_name: str = "active",
    require_shared_acl: bool = False,
) -> dict:
    """Re-establish ACL/signature authority and hash every active artifact.

    Per-user model trees remain user-writable, while managed Windows model
    roots must pass the native shared ACL policy before any manifest or model
    byte is trusted.  In either case neither ``installed-manifest.json`` nor
    the public key preserved beside it is a trust anchor.  Startup anchors
    verification in the public key shipped inside the signed application,
    verifies the preserved original release envelope, reconstructs the exact
    selected manifest, and then reads every byte of every active artifact.
    """
    if pointer_name not in {"active", "previous"}:
        raise ModelInstallError("unsupported model release pointer")
    acl_status = verify_shared_model_acl(root) if require_shared_acl else None
    release_name = _read_release_pointer(root, pointer_name)
    if release_name is None:
        raise ModelInstallError(f"no {pointer_name} model release is installed")
    active = root / "versions" / release_name
    if not active.is_dir():
        raise ModelInstallError(f"{pointer_name} model target is missing")
    _assert_no_link_components(root, active, "active model release")

    authority = active / "authority"
    _assert_no_link_components(active, authority, "model release authority")
    original_manifest = authority / "original-manifest.json"
    signature = authority / "manifest.sig"
    preserved_key = authority / "public-key.txt"
    for path in (original_manifest, signature, preserved_key, trusted_public_key):
        if path.is_symlink() or not path.is_file():
            raise ModelInstallError(
                f"model release authority file is missing or unsafe: {path.name}"
            )
    for path in (original_manifest, signature, preserved_key):
        _assert_no_link_components(active, path, "model release authority")
    if preserved_key.read_bytes() != trusted_public_key.read_bytes():
        raise ModelInstallError(
            "preserved model release authority does not match the signed application"
        )

    signed_manifest = verify_manifest_v1_development(
        original_manifest, signature, trusted_public_key
    )
    installed_path = active / "installed-manifest.json"
    _assert_no_link_components(active, installed_path, "installed model manifest")
    if installed_path.is_symlink() or not installed_path.is_file():
        raise ModelInstallError("installed model manifest is missing or unsafe")
    try:
        installed = json.loads(installed_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelInstallError("installed model manifest is unreadable") from exc
    selected_ids = installed.get("selected_artifact_ids")
    if selected_ids is None and installed == signed_manifest:
        selected_ids = [
            str(artifact["id"]) for artifact in signed_manifest["artifacts"]
        ]
        expected_installed = signed_manifest
    else:
        if (not isinstance(selected_ids, list) or not selected_ids
                or any(not isinstance(item, str) or not item for item in selected_ids)
                or len(set(selected_ids)) != len(selected_ids)):
            raise ModelInstallError(
                "installed model manifest has an invalid artifact selection"
            )
        expected_installed = select_manifest_artifacts(
            signed_manifest, selected_ids
        )
    if installed != expected_installed:
        raise ModelInstallError(
            "installed model manifest differs from the signed release authority"
        )

    required = set(required_artifact_ids or ())
    selected = set(selected_ids)
    if not required <= selected:
        missing = ", ".join(sorted(required - selected))
        raise ModelInstallError(
            f"active model release is missing required artifacts: {missing}"
        )

    verified = []
    for artifact in expected_installed["artifacts"]:
        identifier = str(artifact["id"])
        destination = active / _safe_relative(str(artifact["destination"]))
        _assert_no_link_components(
            active, destination, f"active artifact {identifier}"
        )
        artifact_format = artifact.get("format", "file")
        if artifact_format == "file":
            if destination.is_symlink() or not destination.is_file():
                raise ModelInstallError(
                    f"active artifact is missing or unsafe: {identifier}"
                )
            verify_downloaded_artifact(
                destination, int(artifact["bytes"]), str(artifact["sha256"]),
                identifier,
            )
        elif artifact_format == "zip":
            if destination.is_symlink() or not destination.is_dir():
                raise ModelInstallError(
                    f"active artifact content is missing or unsafe: {identifier}"
                )
            actual_bytes = _directory_regular_bytes(destination)
            if actual_bytes != int(artifact["extracted_bytes"]):
                raise ModelInstallError(
                    f"extracted size mismatch for {identifier}"
                )
            actual_digest = _directory_digest(destination)
            if actual_digest.lower() != str(
                    artifact["content_manifest_sha256"]).lower():
                raise ModelInstallError(
                    f"content manifest digest mismatch for {identifier}"
                )
        else:
            raise ModelInstallError(
                f"unsupported active artifact format: {artifact_format}"
            )
        verified.append(identifier)

    return {
        "status": "verified",
        "release": expected_installed["release"],
        "artifacts": verified,
        "shared_acl": acl_status,
    }


def _trusted_bundle_resources(asserted: Path | None) -> tuple[Path, int]:
    manager = Path(__file__)
    try:
        manager_meta = manager.lstat()
        resolved_manager = manager.resolve(strict=True)
    except OSError as exc:
        raise ModelInstallError("bundled model manager identity is unavailable") from exc
    if (manager.is_symlink() or not stat.S_ISREG(manager_meta.st_mode)
            or resolved_manager.parent.name != "sidecar"):
        raise ModelInstallError("model manager is not a regular bundled sidecar file")
    resources = resolved_manager.parent.parent
    if asserted is not None:
        try:
            if asserted.resolve(strict=True) != resources:
                raise ModelInstallError("caller authority root is not this model manager's bundle")
        except OSError as exc:
            raise ModelInstallError("caller bundle root is unavailable") from exc
    return resources, manager_meta.st_uid


def _trusted_bundle_file(resources: Path, relative: str, owner: int) -> Path:
    path = resources / relative
    _assert_no_link_components(resources, path, f"bundled authority {relative}")
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise ModelInstallError(f"bundled authority file is unavailable: {relative}") from exc
    if (path.is_symlink() or not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1
            or metadata.st_uid != owner
            or metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
        raise ModelInstallError(f"bundled authority file is unsafe: {relative}")
    return path


def _bundled_ollama_descriptor(authority: dict) -> dict:
    resources = Path(authority["bundle_resources"])
    if authority["platform"] == "macos-arm64":
        # Native caller forwards the existing compiled trusted-HEAD manifest hash.
        expected = authority.get("macos_runtime_inputs_sha256", "")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ModelInstallError("compiled macOS runtime input anchor required")
        manifest = _trusted_bundle_file(resources, "runtime/macos-runtime-inputs.json", resources.stat().st_uid)
        if manifest.stat().st_size > 1024 * 1024:
            raise ModelInstallError("macOS runtime input manifest bound")
        raw = manifest.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ModelInstallError("macOS runtime manifest differs from compiled anchor")
        payload = load_json_bytes(raw, "compiled macOS runtime inputs")
        components = [c for c in payload.get("components", []) if c.get("id") == "ollama"]
        if payload.get("schema_version") != 2 or len(components) != 1:
            raise ModelInstallError("macOS Ollama component identity")
        from ollama_payload import verify as verify_payload
        try:
            verify_payload(resources / "ollama", components[0])
        except (OSError, ValueError, RuntimeError) as exc:
            raise ModelInstallError("macOS Ollama whole payload refused") from exc
    executable_name = "ollama.exe" if authority["platform"] == "windows-x86_64" else "ollama"
    path = _trusted_bundle_file(resources, f"ollama/{executable_name}", resources.stat().st_uid)
    before = path.stat()
    digest = _sha256(path)
    after = path.stat()
    if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_nlink)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_nlink)):
        raise ModelInstallError("bundled Ollama executable changed during verification")
    return {"path": str(path.resolve(strict=True)), "sha256": digest, "bytes": after.st_size}


def load_bundled_authority(resources: Path | None, platform_name: str,
                           expected_identity: dict, *,
                           expected_macos_runtime_inputs_sha256: str | None = None,
                           profile_policy_version: int = 2,
                           bounded_metadata: bool = False) -> dict:
    """Verify this executable's fixed bundle keys; v3 is an explicit narrow route."""
    resources, owner = _trusted_bundle_resources(resources)
    if type(bounded_metadata) is not bool:
        raise ModelInstallError("bounded metadata mode refused")
    def control(path, limit=131072):
        if not bounded_metadata:
            return path.read_bytes()
        admitted = path.lstat()
        if admitted.st_uid != owner:
            raise ModelInstallError("bounded bundle authority owner changed")
        generation = (admitted.st_dev, admitted.st_ino, admitted.st_mode, admitted.st_nlink,
                      admitted.st_uid, admitted.st_size, admitted.st_mtime_ns, admitted.st_ctime_ns)
        return _read_repair_file(path, limit=limit, expected_generation=generation)
    def verify(**arguments):
        if not bounded_metadata:
            return verify_release_authority(**arguments)
        from release_artifact_authority import verify_release_authority_snapshots
        return verify_release_authority_snapshots(
            model_raw=control(arguments["model_path"], 1048576),
            model_signature=control(arguments["model_signature_path"], 1024),
            model_public_key=control(arguments["model_public_key_path"], 1024),
            profile_raw=control(arguments["profile_path"], 1048576),
            profile_signature=control(arguments["profile_signature_path"], 1024),
            profile_public_key=control(arguments["profile_public_key_path"], 1024),
            platform=arguments["platform"], expected_identity=arguments["expected_identity"],
            profile_policy_version=arguments["profile_policy_version"])
    if type(profile_policy_version) is not int or profile_policy_version not in (2, 3):
        raise ModelInstallError("unsupported bundled profile signature domain")
    if profile_policy_version == 3 and platform_name != "macos-arm64":
        raise ModelInstallError("owned portable acquisition currently supports macOS only")
    # The legacy contract always registers the unchanged ordinary v2 layout.
    profile_name = "model-profiles.v2"
    model_name = (
        "model-manifest.v2.json" if platform_name == "macos-arm64"
        else "model-manifest.windows-x86_64.v2.json"
    )
    paths = {
        "model": _trusted_bundle_file(resources, f"models/{model_name}", owner),
        "model_sig": _trusted_bundle_file(
            resources, f"models/{model_name.removesuffix('.json')}.sig", owner
        ),
        "model_key": _trusted_bundle_file(resources, "models/public-key.txt", owner),
        "profile": _trusted_bundle_file(resources, f"profiles/{profile_name}.json", owner),
        "profile_sig": _trusted_bundle_file(resources, f"profiles/{profile_name}.sig", owner),
        "profile_key": _trusted_bundle_file(resources, "profiles/public-key.txt", owner),
        "contract": _trusted_bundle_file(resources, "release-artifact-contract.v2.json", owner),
        "receipt": _trusted_bundle_file(resources, "release-artifact-authority.v1.json", owner),
    }
    contract = load_json_bytes(control(paths["contract"]), "release artifact contract")
    platform_contract = contract.get("platforms", {}).get(platform_name, {})
    if (contract.get("schema_version") != 2
            or contract.get("legacy_aliases_permitted") is not False
            or platform_contract.get("production_runtime_supported") is not True
            or platform_contract.get("staged_model") != f"models/{model_name}"
            or platform_contract.get("staged_model_signature")
            != f"models/{model_name.removesuffix('.json')}.sig"
            or contract.get("staged_profile") != f"profiles/{profile_name}.json"
            or contract.get("staged_profile_signature") != f"profiles/{profile_name}.sig"):
        raise ModelInstallError("bundled release artifact contract is not the exact registered layout")
    receipt = load_json_bytes(control(paths["receipt"]), "release artifact authority")
    receipt_expected = {
        "schema_version", "candidate_id", "release_sequence", "app_version",
        "release_tag", "model_releases",
    }
    if set(receipt) != receipt_expected or receipt.get("schema_version") != 1:
        raise ModelInstallError("bundled release artifact authority receipt is invalid")
    if (
        receipt.get("candidate_id") != expected_identity.get("candidate_id")
        or receipt.get("release_sequence") != expected_identity.get("release_sequence")
        or receipt.get("app_version") != expected_identity.get("app_version")
        or receipt.get("release_tag") != expected_identity.get("release_tag")
    ):
        raise ModelInstallError("running build identity differs from bundled release authority")
    authority = verify(
        model_path=paths["model"],
        model_signature_path=paths["model_sig"],
        model_public_key_path=paths["model_key"],
        profile_path=paths["profile"],
        profile_signature_path=paths["profile_sig"],
        profile_public_key_path=paths["profile_key"],
        platform=platform_name,
        expected_identity=expected_identity,
        profile_policy_version=2,
    )
    from profile_bundle_registration import (REGISTRATION_RELATIVE,
        validate_profile_bundle_registration)
    registration_path = resources / REGISTRATION_RELATIVE
    paired = registration_path.exists() or registration_path.is_symlink()
    if profile_policy_version == 3 and not paired:
        raise ModelInstallError("explicit v3 requires registered simultaneous v2/v3 bundle")
    if paired:
        registration_path = _trusted_bundle_file(resources, REGISTRATION_RELATIVE, owner)
        if registration_path.stat().st_size > 131072:
            raise ModelInstallError("dual profile registration bound")
        registration = load_json_bytes(control(registration_path), "dual profile registration")
        failover = verify(
            model_path=paths["model"], model_signature_path=paths["model_sig"],
            model_public_key_path=paths["model_key"],
            profile_path=_trusted_bundle_file(resources, "profiles/model-profiles.v3.json", owner),
            profile_signature_path=_trusted_bundle_file(resources, "profiles/model-profiles.v3.sig", owner),
            profile_public_key_path=paths["profile_key"], platform=platform_name,
            expected_identity=expected_identity, profile_policy_version=3,
        )
        validate_profile_bundle_registration(registration, authority, failover)
        failover["paired_primary_policy_canonical_sha256"] = authority["profile_policy_canonical_sha256"]
        authority["paired_failover_authority"] = failover
        if profile_policy_version == 3:
            authority = failover
    if receipt.get("model_releases", {}).get(platform_name) != authority["model_release"]:
        raise ModelInstallError("bundled model release differs from release authority receipt")
    if platform_name == "macos-arm64":
        authority["macos_runtime_inputs_sha256"] = expected_macos_runtime_inputs_sha256
    authority["bundle_resources"] = str(resources)
    authority["authority_provenance"] = f"current-executable-bundle-v{profile_policy_version}"
    return authority


def _selection_receipt(authority: dict, profile_tuple: dict) -> dict:
    installed_ids = [
        identifier for identifier in profile_tuple["artifact_ids"]
        if authority["artifacts"][identifier]["kind"] != "runtime-helper"
    ]
    return {
        "schema_version": 1,
        "release_identity": authority["release_identity"],
        "model_release": authority["model_release"],
        "model_manifest_canonical_sha256": authority[
            "model_manifest_canonical_sha256"
        ],
        "profile_policy_canonical_sha256": authority[
            "profile_policy_canonical_sha256"
        ],
        "profile_id": profile_tuple["profile_id"],
        "selected_profile_sha256": profile_tuple["selected_profile_sha256"],
        "selected_artifact_ids": installed_ids,
    }


def install_from_authority(authority: dict, profile_id: str, root: Path,
                           authority_files: tuple[Path, Path, Path]) -> dict:
    """Install only model artifacts selected by one certified v2 profile."""
    try:
        profile_tuple = verified_profile_tuple(authority, profile_id)
    except AuthorityError as exc:
        raise ModelInstallError(str(exc)) from exc
    receipt = _selection_receipt(authority, profile_tuple)
    selected = select_manifest_artifacts(
        authority["model_document"], receipt["selected_artifact_ids"]
    )
    # A digest component prevents a same-named, same-selection manifest from
    # colliding with a different generation under the same signing key.
    selected["release"] = (
        f"{selected['release']}--"
        f"{authority['model_manifest_canonical_sha256'][:12]}--"
        f"{hashlib.sha256(chr(0).join(sorted(receipt['selected_artifact_ids'])).encode()).hexdigest()[:12]}"
    )
    return install(selected, root, authority_files, selection_receipt=receipt)


def select_bootstrap_from_authority(authority: dict, resources: Path) -> dict:
    """Return the one fresh, signed, certified pre-calibration install choice.

    This report grants permission only to install and calibrate.  It is never
    accepted by runtime readiness or spawn admission, which continue to
    require a locally calibrated production ``selection`` and verify-active.
    """
    windows_helper = resources / "helpers/malbit-hardware-inventory.exe"
    capabilities = detect_capabilities(
        windows_hardware_helper=(windows_helper if authority["platform"] == "windows-x86_64" else None)
    )
    if capabilities.get("platform") != authority["platform"]:
        raise ModelInstallError("native hardware platform differs from signed bundle authority")
    selection = select_certified_bootstrap_profile(
        authority["profile_document"], capabilities
    )
    profile_id = selection.get("selected")
    if selection.get("valid") is not True or not isinstance(profile_id, str):
        raise ModelInstallError("no certified hardware-compatible bootstrap profile")
    try:
        profile = verified_profile_tuple(authority, profile_id)
    except AuthorityError as exc:
        raise ModelInstallError(str(exc)) from exc
    return {
        "schema_version": 1,
        "status": "verified-bootstrap-only",
        "authority_provenance": authority["authority_provenance"],
        "release_identity": authority["release_identity"],
        "model_release": authority["model_release"],
        "model_manifest_canonical_sha256": authority["model_manifest_canonical_sha256"],
        "profile_policy_canonical_sha256": authority["profile_policy_canonical_sha256"],
        "profile_id": profile_id,
        "selected_profile_sha256": profile["selected_profile_sha256"],
        "artifact_ids": profile["artifact_ids"],
        "asr_artifact_id": selection["models"]["asr"]["artifact_id"],
        "translation_artifact_id": selection["models"]["translation"]["artifact_id"],
        "runtime_artifact_id": selection["runtime"].get("runtime_artifact"),
        "capability_fingerprint": capabilities["hardware_fingerprint"],
    }


def _verify_directory_tree_fd(destination: Path, artifact: dict) -> None:
    """Verify one immutable directory generation through held no-follow fds."""
    if (os.name == "nt" or os.open not in os.supports_dir_fd
            or os.stat not in os.supports_dir_fd):
        raise ModelInstallError(
            f"secure directory verification is unavailable for {artifact['id']}"
        )
    identifier = str(artifact["id"])
    try:
        root_path_meta = destination.lstat()
        if (not stat.S_ISDIR(root_path_meta.st_mode)
                or stat.S_ISLNK(root_path_meta.st_mode)
                or root_path_meta.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
            raise ModelInstallError(
                f"active artifact content is missing or unsafe: {identifier}"
            )
        root_fd = os.open(
            destination,
            os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0),
        )
    except OSError as exc:
        raise ModelInstallError(
            f"active artifact content is missing or unsafe: {identifier}"
        ) from exc

    rows: list[str] = []
    total = 0
    held_directory_fds = [root_fd]
    directory_records: list[
        tuple[int, list[str], dict[str, tuple[int, int, int, int, int, int]]]
    ] = []

    def walk(directory_fd: int, prefix: str) -> None:
        nonlocal total
        directory_before = os.fstat(directory_fd)
        if (not stat.S_ISDIR(directory_before.st_mode)
                or directory_before.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
            raise ModelInstallError(f"unsafe directory in {identifier}: {prefix or '.'}")
        names = sorted(os.listdir(directory_fd))
        observed_members: dict[str, tuple[int, int, int, int, int, int]] = {}
        if any(not name or name in {".", ".."} or "/" in name or "\\" in name
               for name in names):
            raise ModelInstallError(f"unsafe directory member in {identifier}")
        for name in names:
            relative = f"{prefix}/{name}" if prefix else name
            before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            observed_members[name] = (
                before.st_dev, before.st_ino, before.st_mode,
                before.st_size, before.st_mtime_ns, before.st_nlink,
            )
            if stat.S_ISDIR(before.st_mode):
                if before.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                    raise ModelInstallError(f"unsafe directory in {identifier}: {relative}")
                child_fd = os.open(
                    name,
                    os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0),
                    dir_fd=directory_fd,
                )
                held_directory_fds.append(child_fd)
                opened = os.fstat(child_fd)
                if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
                    raise ModelInstallError(
                        f"directory changed during verification: {relative}"
                    )
                walk(child_fd, relative)
                after_path = os.stat(
                    name, dir_fd=directory_fd, follow_symlinks=False
                )
                if ((after_path.st_dev, after_path.st_ino)
                        != (opened.st_dev, opened.st_ino)):
                    raise ModelInstallError(
                        f"directory path changed during verification: {relative}"
                    )
            elif stat.S_ISREG(before.st_mode):
                if before.st_nlink != 1 or before.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                    raise ModelInstallError(f"unsafe file in {identifier}: {relative}")
                child_fd = os.open(
                    name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
                    dir_fd=directory_fd,
                )
                try:
                    opened = os.fstat(child_fd)
                    if ((opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
                            or not stat.S_ISREG(opened.st_mode)
                            or opened.st_nlink != 1):
                        raise ModelInstallError(
                            f"file changed during verification: {relative}"
                        )
                    digest = hashlib.sha256()
                    while True:
                        block = os.read(child_fd, CHUNK)
                        if not block:
                            break
                        digest.update(block)
                    opened_after = os.fstat(child_fd)
                    if ((opened_after.st_dev, opened_after.st_ino, opened_after.st_size,
                         opened_after.st_mtime_ns)
                            != (opened.st_dev, opened.st_ino, opened.st_size,
                                opened.st_mtime_ns)):
                        raise ModelInstallError(
                            f"file changed during verification: {relative}"
                        )
                    path_after = os.stat(
                        name, dir_fd=directory_fd, follow_symlinks=False
                    )
                    if ((path_after.st_dev, path_after.st_ino)
                            != (opened.st_dev, opened.st_ino)
                            or not stat.S_ISREG(path_after.st_mode)
                            or path_after.st_nlink != 1
                            or path_after.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
                        raise ModelInstallError(
                            f"file path changed during verification: {relative}"
                        )
                    total += opened.st_size
                    rows.append(f"{relative}\0{digest.hexdigest()}\n")
                finally:
                    os.close(child_fd)
            else:
                raise ModelInstallError(
                    f"special file in active artifact {identifier}: {relative}"
                )
        if sorted(os.listdir(directory_fd)) != names:
            raise ModelInstallError(
                f"directory membership changed during verification: {prefix or '.'}"
            )
        directory_records.append((directory_fd, names, observed_members))
        directory_after = os.fstat(directory_fd)
        if ((directory_after.st_dev, directory_after.st_ino,
             directory_after.st_mtime_ns)
                != (directory_before.st_dev, directory_before.st_ino,
                    directory_before.st_mtime_ns)):
            raise ModelInstallError(
                f"directory changed during verification: {prefix or '.'}"
            )

    try:
        opened_root = os.fstat(root_fd)
        if ((opened_root.st_dev, opened_root.st_ino)
                != (root_path_meta.st_dev, root_path_meta.st_ino)):
            raise ModelInstallError(f"active directory generation changed: {identifier}")
        walk(root_fd, "")
        # Re-observe every held directory and every child entry only after the
        # complete tree has been hashed. This detects a swap of an earlier
        # sibling while a later sibling was being read.
        for directory_fd, names, observed_members in directory_records:
            if sorted(os.listdir(directory_fd)) != names:
                raise ModelInstallError(
                    f"directory membership changed during final verification: {identifier}"
                )
            for name in names:
                current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                expected = observed_members[name]
                if ((current.st_dev, current.st_ino, current.st_mode,
                     current.st_size, current.st_mtime_ns, current.st_nlink)
                        != expected
                        or (stat.S_ISREG(current.st_mode)
                            and current.st_nlink != 1)):
                    raise ModelInstallError(
                        f"directory member changed during final verification: {name}"
                    )
        path_after = destination.lstat()
        if ((path_after.st_dev, path_after.st_ino)
                != (opened_root.st_dev, opened_root.st_ino)
                or not stat.S_ISDIR(path_after.st_mode)
                or stat.S_ISLNK(path_after.st_mode)
                or path_after.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
            raise ModelInstallError(f"active directory path changed: {identifier}")
    finally:
        for directory_fd in reversed(held_directory_fds):
            os.close(directory_fd)
    if total != int(artifact["extracted_bytes"]):
        raise ModelInstallError(f"extracted size mismatch for {identifier}")
    ordered_rows = sorted(rows, key=lambda row: Path(row.split("\0", 1)[0]))
    tree_digest = hashlib.sha256("".join(ordered_rows).encode("utf-8")).hexdigest()
    if tree_digest.lower() != str(artifact["content_manifest_sha256"]).lower():
        raise ModelInstallError(f"content manifest digest mismatch for {identifier}")


def _verify_selected_bytes(active: Path, artifacts: list[dict]) -> list[dict]:
    verified: list[dict] = []
    for artifact in artifacts:
        identifier = str(artifact["id"])
        destination = active / _safe_relative(str(artifact["destination"]))
        _assert_no_link_components(active, destination, f"active artifact {identifier}")
        if artifact["format"] == "file":
            try:
                before = destination.lstat()
                if (stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode)
                        or before.st_nlink != 1):
                    raise ModelInstallError(
                        f"active artifact is missing or unsafe: {identifier}"
                    )
                descriptor = os.open(
                    destination, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                )
                try:
                    opened = os.fstat(descriptor)
                    if ((opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
                            or opened.st_nlink != 1
                            or opened.st_size != int(artifact["bytes"])):
                        raise ModelInstallError(f"size mismatch for {identifier}")
                    digest = hashlib.sha256()
                    while True:
                        block = os.read(descriptor, CHUNK)
                        if not block:
                            break
                        digest.update(block)
                    if digest.hexdigest().lower() != str(artifact["sha256"]).lower():
                        raise ModelInstallError(f"SHA-256 mismatch for {identifier}")
                    after = os.fstat(descriptor)
                    if ((after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                            != (opened.st_dev, opened.st_ino, opened.st_size,
                                opened.st_mtime_ns)):
                        raise ModelInstallError(
                            f"active artifact changed during verification: {identifier}"
                        )
                    path_after = destination.lstat()
                    if ((path_after.st_dev, path_after.st_ino)
                            != (opened.st_dev, opened.st_ino)
                            or not stat.S_ISREG(path_after.st_mode)
                            or path_after.st_nlink != 1
                            or path_after.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
                        raise ModelInstallError(
                            f"active artifact path changed during verification: {identifier}"
                        )
                finally:
                    os.close(descriptor)
            except OSError as exc:
                raise ModelInstallError(
                    f"active artifact is missing or unsafe: {identifier}"
                ) from exc
        elif artifact["format"] == "zip":
            _verify_directory_tree_fd(destination, artifact)
        else:  # guarded by signed-v2 authority, retained as a local fail-close
            raise ModelInstallError(f"unsupported active artifact format: {artifact['format']}")
        verified.append({
            "id": identifier,
            "kind": artifact["kind"],
            "runtime_name": artifact["runtime_name"],
            "path": str(destination),
            "sha256": artifact["sha256"],
            "bytes": artifact["bytes"],
            "format": artifact["format"],
            **({"extracted_bytes": artifact["extracted_bytes"],
                "content_manifest_sha256": artifact["content_manifest_sha256"]}
               if artifact["format"] == "zip" else {}),
        })
    return verified


def _verify_release_v2_unlocked(root: Path, authority: dict, profile_id: str,
                                *, pointer_name: str,
                                require_shared_acl: bool,
                                release_override: str | None = None,
                                report_schema_version: int = 1) -> dict:
    """Verify one generation. Caller holds the shared pointer lock."""
    repair_journal = root / "control/model-repair-transaction.json"
    pending_repair = repair_journal.with_suffix(".tmp")
    if any(path.exists() or path.is_symlink() for path in (repair_journal, pending_repair)):
        raise ModelInstallError("model repair publication must finish before runtime admission")
    acl_status = verify_shared_model_acl(root) if require_shared_acl else None
    initial_raw = None
    initial_generation = None
    if release_override is None:
        initial_raw, pointer_release, initial_generation = _pointer_bytes(root, pointer_name)
    else:
        pointer_release = release_override
    if pointer_release is None:
        raise ModelInstallError(f"no {pointer_name} model release is installed")
    active = root / "versions" / pointer_release
    if not active.is_dir():
        raise ModelInstallError(f"{pointer_name} model target is missing")
    _assert_no_link_components(root, active, f"{pointer_name} model release")
    receipt_path = active / "installed-selection.json"
    _assert_no_link_components(active, receipt_path, "installed selection receipt")
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise ModelInstallError("installed selection receipt is missing or unsafe")
    if receipt_path.stat().st_nlink != 1:
        raise ModelInstallError("installed selection receipt must have exactly one hard link")
    try:
        receipt = load_json_bytes(receipt_path.read_bytes(), "installed selection receipt")
    except (OSError, AuthorityError) as exc:
        raise ModelInstallError("installed selection receipt is unreadable") from exc
    try:
        profile_tuple = verified_profile_tuple(authority, profile_id)
    except AuthorityError as exc:
        raise ModelInstallError(str(exc)) from exc
    expected = _selection_receipt(authority, profile_tuple)
    paired_receipt = False
    if receipt != expected:
        # A union is a distinct schema, never reinterpreted as a v1 receipt.
        # Its primary view is derived from the already verified real v2 tuple.
        companion = authority.get("paired_failover_authority")
        if companion is None:
            raise ModelInstallError("installed selection differs from current v2 authority")
        try:
            validate_failover_install_receipt(companion, profile_id, receipt)
            if (type(receipt.get("schema_version")) is not int
                    or receipt["schema_version"] != 3
                    or receipt.get("primary_profile_policy_canonical_sha256")
                    != authority["profile_policy_canonical_sha256"]):
                raise AuthorityError("installed union lacks exact current primary policy binding")
        except AuthorityError as exc:
            raise ModelInstallError("installed union differs from registered signed pair") from exc
        paired_receipt = True
    by_id = {
        str(row["id"]): row for row in authority["model_document"]["artifacts"]
    }
    selected = [by_id[identifier] for identifier in receipt["selected_artifact_ids"]]
    verified = _verify_selected_bytes(active, selected)
    if paired_receipt:
        # All union bytes were verified under the same pointer lock. Expose only
        # genuinely selected v2 rows to unchanged calibration/runtime consumers.
        verified_by_id = {row["id"]: row for row in verified}
        verified = [verified_by_id[identifier] for identifier in expected["selected_artifact_ids"]]
    if report_schema_version == 1:
        # Existing calibration and restore consumers retain their exact report.
        verified = [{key: row[key] for key in
                     ("id", "kind", "runtime_name", "path", "sha256", "bytes")}
                    for row in verified]
    runtime_helpers = [
        authority["artifacts"][identifier]
        for identifier in profile_tuple["artifact_ids"]
        if authority["artifacts"][identifier]["kind"] == "runtime-helper"
    ]
    if release_override is None:
        final_raw, final_release, final_generation = _pointer_bytes(root, pointer_name)
        if ((final_raw, final_release, final_generation)
                != (initial_raw, pointer_release, initial_generation)):
            raise ModelInstallError(
                f"{pointer_name} model pointer changed during verification"
            )
    return {
        "schema_version": report_schema_version,
        "status": "verified",
        "authority_provenance": authority.get("authority_provenance"),
        "release_identity": authority["release_identity"],
        "model_release": authority["model_release"],
        "model_manifest_canonical_sha256": authority[
            "model_manifest_canonical_sha256"
        ],
        "profile_policy_canonical_sha256": authority[
            "profile_policy_canonical_sha256"
        ],
        "profile_id": profile_id,
        "pointer_release": pointer_release,
        "pointer_generation": initial_generation,
        "selected_profile_sha256": profile_tuple["selected_profile_sha256"],
        "artifacts": verified,
        "runtime_helpers": runtime_helpers,
        "ollama_executable": _bundled_ollama_descriptor(authority),
        "shared_acl": acl_status,
    }


def verify_active_release_v2(root: Path, authority: dict, profile_id: str,
                             *, pointer_name: str = "active",
                             require_shared_acl: bool = False,
                             report_schema_version: int = 1) -> dict:
    """Bind installed bytes to the exact pointer generation and v2 authority.

    The returned tuple is a use-boundary proof, not a perpetual filesystem
    lease: a malicious same-user writer can mutate writable bytes after the
    final observation. Strict launchers must invoke this immediately before
    spawning the runtimes, consume the returned paths/digests directly, and
    never re-read writable installed metadata to reconstruct the selection.
    """
    if type(report_schema_version) is not int or report_schema_version not in (1, 2):
        raise ModelInstallError("unsupported active-runtime report schema")
    with _pointer_lock(root, exclusive=False):
        return _verify_release_v2_unlocked(
            root, authority, profile_id, pointer_name=pointer_name,
            require_shared_acl=require_shared_acl,
            report_schema_version=report_schema_version,
        )


def restore_previous_v2(root: Path, authority: dict, profile_id: str,
                        *, require_shared_acl: bool = False) -> dict:
    """Verify both generations, then switch both pointers under one transaction."""
    journal = root / "control/model-restore-transaction.json"

    def decode_snapshot(encoded: object, name: str) -> tuple[bytes, str, str]:
        if not isinstance(encoded, str):
            raise ModelInstallError(f"restore journal {name} snapshot is invalid")
        try:
            raw = base64.b64decode(encoded, validate=True)
            payload = json.loads(raw)
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelInstallError(f"restore journal {name} snapshot is invalid") from exc
        if (not isinstance(payload, dict)
                or set(payload) != {"schema_version", "release"}
                or payload.get("schema_version") != POINTER_SCHEMA_VERSION):
            raise ModelInstallError(f"restore journal {name} snapshot is invalid")
        release = payload.get("release")
        if (not isinstance(release, str) or not release or release in {".", ".."}
                or "/" in release or "\\" in release):
            raise ModelInstallError(f"restore journal {name} snapshot is invalid")
        return raw, release, hashlib.sha256(raw).hexdigest()

    def restore_snapshot(name: str, raw: bytes) -> None:
        temporary = root / f".{name}.json.restore-tmp"
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(descriptor, "wb", closefd=False) as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            os.close(descriptor)
        os.replace(temporary, root / f"{name}.json")

    def quarantine(reason: Exception) -> None:
        quarantine_path = journal.with_name(
            f"model-restore-transaction.quarantine-{os.urandom(8).hex()}.json"
        )
        try:
            os.replace(journal, quarantine_path)
            _fsync_directory(journal.parent)
        except OSError:
            pass
        raise ModelInstallError(f"unsafe stale restore journal quarantined: {reason}")

    with _pointer_lock(root, exclusive=True):
        if journal.exists():
            try:
                metadata = journal.lstat()
                root_owner = root.lstat().st_uid
                if (stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode)
                        or metadata.st_nlink != 1 or metadata.st_uid != root_owner
                        or metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
                    raise ModelInstallError("restore journal file metadata is unsafe")
                stale = load_json_bytes(journal.read_bytes(), "model restore transaction")
                required = {
                    "schema_version", "transaction_id", "original_active",
                    "original_previous", "original_active_generation",
                    "original_previous_generation", "target_active", "target_previous",
                    "model_manifest_canonical_sha256",
                    "profile_policy_canonical_sha256", "selected_profile_sha256",
                }
                if (not isinstance(stale, dict) or set(stale) != required
                        or stale.get("schema_version") != 2
                        or not isinstance(stale.get("transaction_id"), str)
                        or not re.fullmatch(r"[0-9a-f]{64}", stale["transaction_id"])):
                    raise ModelInstallError("restore journal schema is invalid")
                active_raw, active_release, active_generation = decode_snapshot(
                    stale["original_active"], "active"
                )
                previous_raw, previous_release, previous_generation = decode_snapshot(
                    stale["original_previous"], "previous"
                )
                profile_tuple = verified_profile_tuple(authority, profile_id)
                expected_bindings = (
                    authority["model_manifest_canonical_sha256"],
                    authority["profile_policy_canonical_sha256"],
                    profile_tuple["selected_profile_sha256"],
                )
                if ((stale["model_manifest_canonical_sha256"],
                     stale["profile_policy_canonical_sha256"],
                     stale["selected_profile_sha256"]) != expected_bindings
                        or stale["original_active_generation"] != active_generation
                        or stale["original_previous_generation"] != previous_generation
                        or stale["target_active"] != previous_release
                        or stale["target_previous"] != active_release):
                    raise ModelInstallError("restore journal authority/generation binding is invalid")
                current_active = _pointer_bytes(root, "active")
                current_previous = _pointer_bytes(root, "previous")
                def target_generation(release_name: str) -> str:
                    raw = (json.dumps(
                        {"schema_version": POINTER_SCHEMA_VERSION,
                         "release": release_name},
                        indent=2, sort_keys=True,
                    ) + "\n").encode("utf-8")
                    return hashlib.sha256(raw).hexdigest()

                target_active_generation = target_generation(previous_release)
                target_previous_generation = target_generation(active_release)
                allowed_generations = {
                    (active_generation, previous_generation),
                    (target_active_generation, previous_generation),
                    (target_active_generation, target_previous_generation),
                    (active_generation, target_previous_generation),
                }
                if (current_active[2], current_previous[2]) not in allowed_generations:
                    raise ModelInstallError("restore journal does not match current pointer generations")
                # Both generations must still be exact members of current authority
                # before stale state is allowed to alter either pointer.
                for release_name in (active_release, previous_release):
                    _verify_release_v2_unlocked(
                        root, authority, profile_id, pointer_name="journal",
                        require_shared_acl=require_shared_acl,
                        release_override=release_name,
                    )
                before_recovery = {
                    "active": current_active[0], "previous": current_previous[0]
                }
                try:
                    restore_snapshot("previous", previous_raw)
                    restore_snapshot("active", active_raw)
                except Exception:
                    for name in ("previous", "active"):
                        raw = before_recovery[name]
                        if raw is not None:
                            try:
                                restore_snapshot(name, raw)
                            except Exception:
                                pass
                    raise
                if (_pointer_bytes(root, "active")[0] != active_raw
                        or _pointer_bytes(root, "previous")[0] != previous_raw):
                    raise ModelInstallError("restore journal rollback did not commit exactly")
                journal.unlink()
                _fsync_directory(journal.parent)
            except Exception as exc:
                quarantine(exc)

        previous_report = _verify_release_v2_unlocked(
            root, authority, profile_id, pointer_name="previous",
            require_shared_acl=require_shared_acl,
        )
        active_report = _verify_release_v2_unlocked(
            root, authority, profile_id, pointer_name="active",
            require_shared_acl=require_shared_acl,
        )
        active_raw, active_release, active_generation = _pointer_bytes(root, "active")
        previous_raw, previous_release, previous_generation = _pointer_bytes(root, "previous")
        assert active_raw is not None and active_release is not None
        assert previous_raw is not None and previous_release is not None
        transaction = {
            "schema_version": 2,
            "transaction_id": os.urandom(32).hex(),
            "original_active": base64.b64encode(active_raw).decode("ascii"),
            "original_previous": base64.b64encode(previous_raw).decode("ascii"),
            "original_active_generation": active_generation,
            "original_previous_generation": previous_generation,
            "target_active": previous_release,
            "target_previous": active_release,
            "model_manifest_canonical_sha256": authority[
                "model_manifest_canonical_sha256"
            ],
            "profile_policy_canonical_sha256": authority[
                "profile_policy_canonical_sha256"
            ],
            "selected_profile_sha256": previous_report["selected_profile_sha256"],
        }
        journal.parent.mkdir(parents=True, exist_ok=True)
        temporary_journal = journal.with_suffix(".tmp")
        descriptor = os.open(
            temporary_journal, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", closefd=False) as handle:
                json.dump(transaction, handle, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            os.close(descriptor)
        os.replace(temporary_journal, journal)
        _fsync_directory(journal.parent)
        try:
            _write_release_pointer(root, "active", previous_release)
            _write_release_pointer(root, "previous", active_release)
        except Exception:
            restore_snapshot("previous", previous_raw)
            restore_snapshot("active", active_raw)
            if (_pointer_bytes(root, "active")[0] == active_raw
                    and _pointer_bytes(root, "previous")[0] == previous_raw):
                journal.unlink(missing_ok=True)
            raise
        journal.unlink(missing_ok=True)
        _fsync_directory(journal.parent)
        return {
            "status": "restored", "verified": True,
            "release": previous_release, "authority": previous_report,
            "replaced_authority": active_report,
        }


def _extract_zip(archive: Path, destination: Path, artifact: dict) -> None:
    expected_digest = str(artifact.get("content_manifest_sha256", ""))
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_digest):
        raise ModelInstallError(f"zip artifact {artifact['id']} lacks a signed content digest")
    expected_bytes = artifact.get("extracted_bytes")
    if (isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int)
            or expected_bytes <= 0):
        raise ModelInstallError(
            f"zip artifact {artifact['id']} lacks signed extracted_bytes"
        )
    if destination.exists():
        raise ModelInstallError(
            f"zip destination already exists for {artifact['id']}"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(
        prefix=f".{destination.name}.extract-", dir=destination.parent
    ))
    try:
        with zipfile.ZipFile(archive) as source:
            members = source.infolist()
            if not members or len(members) > MAX_ARCHIVE_ENTRIES:
                raise ModelInstallError(
                    f"unsafe zip member count in {artifact['id']}"
                )
            declared_total = 0
            seen: set[str] = set()
            file_paths: set[str] = set()
            directory_paths: set[str] = set()
            validated: list[tuple[zipfile.ZipInfo, Path]] = []
            for info in members:
                relative = _safe_relative(info.filename.rstrip("/\\"))
                canonical = relative.as_posix().casefold()
                if canonical in seen:
                    raise ModelInstallError(
                        f"duplicate zip member in {artifact['id']}: {info.filename}"
                    )
                seen.add(canonical)

                # Unix type bits reject symlinks, devices, sockets and FIFOs.
                # The DOS reparse bit rejects Windows junction/reparse entries
                # when an archiver preserves that metadata. ZIP has no
                # portable hardlink entry type; any vendor-specific special
                # Unix type is rejected by the same allowlist.
                unix_type = (info.external_attr >> 16) & 0o170000
                dos_attributes = info.external_attr & 0xFFFF
                is_directory = info.is_dir()
                expected_type = 0o040000 if is_directory else 0o100000
                if (unix_type not in {0, expected_type}
                        or dos_attributes & 0x0400
                        or info.flag_bits & 0x1):
                    raise ModelInstallError(
                        f"unsafe zip member in {artifact['id']}: {info.filename}"
                    )

                ancestors = {
                    parent.as_posix().casefold()
                    for parent in relative.parents if parent != Path(".")
                }
                if (is_directory and canonical in file_paths) or (
                        not is_directory and (
                            canonical in directory_paths
                            or any(parent in file_paths for parent in ancestors)
                            or any(
                                existing.startswith(canonical + "/")
                                for existing in seen if existing != canonical
                            )
                        )):
                    raise ModelInstallError(
                        f"conflicting zip member in {artifact['id']}: {info.filename}"
                    )
                if is_directory:
                    directory_paths.add(canonical)
                else:
                    file_paths.add(canonical)
                    declared_total += info.file_size
                    if declared_total > expected_bytes:
                        raise ModelInstallError(
                            f"expanded-size limit exceeded for {artifact['id']}"
                        )
                    if (info.file_size > 0 and info.compress_size == 0) or (
                        info.compress_size > 0
                        and info.file_size
                        > info.compress_size * MAX_MEMBER_COMPRESSION_RATIO
                    ):
                        raise ModelInstallError(
                            f"compression-ratio limit exceeded for {artifact['id']}"
                        )
                validated.append((info, relative))

            if declared_total != expected_bytes:
                raise ModelInstallError(
                    f"extracted-size mismatch for {artifact['id']}"
                )
            if shutil.disk_usage(destination.parent).free < expected_bytes:
                raise ModelInstallError(
                    f"insufficient disk space to extract {artifact['id']}"
                )

            written_total = 0
            for info, relative in validated:
                target = temporary / relative
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=False)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                member_written = 0
                with source.open(info) as reader, target.open("xb") as writer:
                    while True:
                        block = reader.read(CHUNK)
                        if not block:
                            break
                        member_written += len(block)
                        written_total += len(block)
                        if (member_written > info.file_size
                                or written_total > expected_bytes):
                            raise ModelInstallError(
                                f"expanded-size limit exceeded for {artifact['id']}"
                            )
                        writer.write(block)
                    writer.flush()
                    os.fsync(writer.fileno())
                if member_written != info.file_size:
                    raise ModelInstallError(
                        f"truncated zip member in {artifact['id']}: {info.filename}"
                    )
            if written_total != expected_bytes:
                raise ModelInstallError(
                    f"extracted-size mismatch for {artifact['id']}"
                )
        actual_digest = _directory_digest(temporary)
        if actual_digest.lower() != expected_digest.lower():
            raise ModelInstallError(
                f"extracted-content digest mismatch for {artifact['id']}"
            )
        os.replace(temporary, destination)
    except ModelInstallError:
        raise
    except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
        raise ModelInstallError(
            f"failed to extract zip artifact {artifact['id']}: {exc}"
        ) from exc
    finally:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)


# Only these hosts may serve a model artifact.
#
# The manifest is Ed25519-signed and every artifact is SHA-256 pinned, so the
# PAYLOAD could never be swapped. The DESTINATION was another matter: until
# 2026-08-02 the only constraint was `url.startswith("https://")`, so a validly
# signed manifest could direct downloads at any host on the internet. CLAUDE.md
# and docs/NETWORK.md both say the sole permitted egress is "the pinned release
# host" — the payload was pinned; the host was not. Signature verification does
# not help here, because the signature covers the URL rather than constraining
# it, and a leaked signing key would otherwise buy arbitrary outbound fetches.
#
# There is deliberately NO environment override. An env escape hatch on a
# network-destination allowlist is the same mistake as HF_HUB_OFFLINE's
# `setdefault`: it can be inherited from the surrounding environment and it
# disables the control silently. Tests patch this constant directly.
PERMITTED_DOWNLOAD_HOSTS = frozenset({
    "github.com",                     # the release repository itself
    "objects.githubusercontent.com",  # where GitHub redirects release assets
})


def _check_download_host(url: str, *, what: str) -> None:
    """Constrain where an artifact may be fetched FROM.

    Applies to network schemes only. A `file:` URL opens no socket, so it is
    not egress and the host pin has nothing to say about it; it stays reachable
    because `_download` is exercised against local fixtures. It cannot arrive
    from a real manifest, because manifest validation independently requires
    every artifact URL to start with `https://` — that check is the reason this
    one can afford to be narrow.
    """
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme == "file":
        return
    if scheme != "https":
        raise ModelInstallError(f"{what} must use HTTPS, not {scheme!r}")
    host = (parts.hostname or "").lower()
    if host not in PERMITTED_DOWNLOAD_HOSTS:
        raise ModelInstallError(
            f"{what} host {host!r} is not a permitted release host "
            f"(permitted: {sorted(PERMITTED_DOWNLOAD_HOSTS)})")


def _open_pinned(request, timeout: int = 60):
    """Open a request with redirects held to the same allowlist.

    Separate function so the redirect pin is exercised by the real code path
    rather than bypassed by a test that patches `urlopen`.
    """
    opener = urllib.request.build_opener(_PinnedRedirectHandler())
    return opener.open(request, timeout=timeout)


class _PinnedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """A redirect changes the destination, so it gets the same check.

    Pinning only the initial URL would be theatre: `urlopen` follows redirects
    by default, so a permitted host could bounce the download to anywhere at
    all and the pin would never notice.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_download_host(newurl, what="redirected model download")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fsync_directory(path: Path) -> None:
    """Persist a same-directory replace where the platform supports it."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        if os.name == "nt":
            return
        raise
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _regular_file_size(path: Path, *, what: str) -> int | None:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ModelInstallError(f"{what} is unreadable") from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise ModelInstallError(f"{what} must be a regular file")
    return metadata.st_size


def _check_install_control(
    control: Path,
    artifact_id: str,
    downloaded: int,
    total: int,
    detail: str | None,
) -> None:
    if (control / "cancel").exists():
        _write_progress(
            control, "cancelled", artifact_id, downloaded, total, detail
        )
        raise ModelInstallError("installation cancelled")
    if (control / "pause").exists():
        _write_progress(control, "paused", artifact_id, downloaded, total, detail)
        raise ModelInstallError("installation paused")


def _download_source(
    source: dict,
    destination: Path,
    control: Path,
    *,
    artifact_id: str,
    progress_offset: int = 0,
    progress_total: int | None = None,
    detail: str | None = None,
) -> None:
    """Download and verify one signed source, retaining only resumable bytes."""
    source_id = str(source["id"])
    expected_bytes = _positive_byte_count(
        source.get("bytes"), f"model source {source_id}"
    )
    expected_sha256 = str(source.get("sha256", ""))
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ModelInstallError(f"invalid SHA-256 for model source {source_id}")
    url = source.get("url")
    if not isinstance(url, str) or not url:
        raise ModelInstallError(f"model URL for source {source_id} is missing")
    total = progress_total if progress_total is not None else expected_bytes
    if total < progress_offset + expected_bytes:
        raise ModelInstallError("model download progress envelope is invalid")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination_size = _regular_file_size(
        destination, what=f"downloaded model source {source_id}"
    )
    if destination_size is not None:
        if destination_size == expected_bytes:
            try:
                verify_downloaded_artifact(
                    destination, expected_bytes, expected_sha256, source_id
                )
                _write_progress(
                    control, "downloading", artifact_id,
                    progress_offset + expected_bytes, total, detail,
                )
                return
            except ModelInstallError:
                pass
        destination.unlink()

    partial = destination.with_suffix(destination.suffix + ".partial")
    existing = _regular_file_size(
        partial, what=f"partial model source {source_id}"
    )
    existing = existing or 0
    if existing > expected_bytes:
        partial.unlink()
        existing = 0
    elif existing == expected_bytes:
        try:
            verify_downloaded_artifact(
                partial, expected_bytes, expected_sha256, source_id
            )
        except ModelInstallError:
            partial.unlink()
            existing = 0
        else:
            os.replace(partial, destination)
            _fsync_directory(destination.parent)
            _write_progress(
                control, "downloading", artifact_id,
                progress_offset + expected_bytes, total, detail,
            )
            return

    downloaded = progress_offset + existing
    _write_progress(
        control, "downloading", artifact_id, downloaded, total, detail
    )
    _check_install_control(control, artifact_id, downloaded, total, detail)
    _check_download_host(url, what=f"model download {source_id}")
    request = urllib.request.Request(url)
    if existing:
        request.add_header("Range", f"bytes={existing}-")
    response = _open_pinned(request, timeout=60)
    status_code = getattr(response, "status", None)
    if existing and status_code != 206:
        # A server may legally ignore Range. Restart from the full response;
        # never append it to the saved prefix.
        existing = 0
        downloaded = progress_offset
        partial.unlink(missing_ok=True)
    elif existing:
        headers = getattr(response, "headers", None)
        content_range = headers.get("Content-Range") if headers is not None else None
        match = re.fullmatch(
            r"bytes (\d+)-(\d+)/(\d+|\*)", str(content_range or "")
        )
        if (not match or int(match.group(1)) != existing
                or int(match.group(2)) < existing
                or match.group(3) == "*"
                or int(match.group(3)) != expected_bytes):
            response.close()
            raise ModelInstallError(
                f"invalid resume response for model source {source_id}"
            )

    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    flags |= getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(partial, flags, 0o600)
    except OSError as exc:
        response.close()
        raise ModelInstallError(
            f"cannot open partial model source {source_id} safely"
        ) from exc
    oversize = False
    try:
        with os.fdopen(descriptor, "ab", buffering=0) as target, response:
            while True:
                downloaded = progress_offset + existing
                _check_install_control(
                    control, artifact_id, downloaded, total, detail
                )
                block = response.read(CHUNK)
                if not block:
                    break
                if existing + len(block) > expected_bytes:
                    oversize = True
                    raise ModelInstallError(
                        f"download exceeded signed size for {source_id}"
                    )
                written = target.write(block)
                if written != len(block):
                    raise ModelInstallError(
                        f"short write while downloading model source {source_id}"
                    )
                existing += written
                _write_progress(
                    control, "downloading", artifact_id,
                    progress_offset + existing, total, detail,
                )
            os.fsync(target.fileno())
    except Exception:
        if oversize:
            partial.unlink(missing_ok=True)
        raise

    _write_progress(
        control, "verifying", artifact_id,
        progress_offset + existing, total, detail,
    )
    verify_downloaded_artifact(
        partial, expected_bytes, expected_sha256, source_id
    )
    os.replace(partial, destination)
    _fsync_directory(destination.parent)


def _clone_first_model_part(source: dict, path: Path, temporary: Path) -> bool:
    from platform_os import clone_file_descriptor

    def epoch(value):
        return tuple(getattr(value, field) for field in (
            "st_dev", "st_ino", "st_mode", "st_nlink", "st_size", "st_mtime_ns", "st_ctime_ns",
        ))

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)
    parent = None
    try:
        before = os.fstat(descriptor)
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                or epoch(path.lstat()) != epoch(before)):
            raise ModelInstallError("model clone source identity is unsafe")
        digest = hashlib.sha256()
        for block in iter(lambda: os.read(descriptor, CHUNK), b""):
            digest.update(block)
        if (before.st_size != int(source["bytes"])
                or digest.hexdigest().lower() != str(source["sha256"]).lower()
                or epoch(os.fstat(descriptor)) != epoch(before)
                or epoch(path.lstat()) != epoch(before)):
            raise ModelInstallError("model clone source changed before cloning")
        parent = os.open(temporary.parent, flags | getattr(os, "O_DIRECTORY", 0))
        parent_identity = os.fstat(parent)
        named_parent = temporary.parent.lstat()
        if (parent_identity.st_dev, parent_identity.st_ino) != (named_parent.st_dev, named_parent.st_ino):
            raise ModelInstallError("model clone staging directory changed")
        cloned = clone_file_descriptor(descriptor, parent, temporary.name)
        named_parent = temporary.parent.lstat()
        if (parent_identity.st_dev, parent_identity.st_ino) != (named_parent.st_dev, named_parent.st_ino):
            raise ModelInstallError("model clone staging directory changed")
        if (epoch(os.fstat(descriptor)) != epoch(before)
                or epoch(path.lstat()) != epoch(before)):
            raise ModelInstallError("model clone source changed during cloning")
        if not cloned:
            if os.path.lexists(temporary):
                raise ModelInstallError("unsupported model clone created an output")
            return False
        _regular_file_size(temporary, what="cloned model part")
        try:
            verify_downloaded_artifact(temporary, int(source["bytes"]), str(source["sha256"]), str(source["id"]))
        except ModelInstallError as exc:
            raise ModelInstallError("cloned model part failed signed verification") from exc
        return True
    finally:
        if parent is not None:
            os.close(parent)
        os.close(descriptor)


def _download_multipart(artifact: dict, destination: Path, control: Path) -> None:
    sources = _artifact_download_sources(artifact)
    if not sources or any(not source["multipart"] for source in sources):
        raise ModelInstallError("multipart download has no signed parts")
    identifier = str(artifact["id"])
    expected_bytes = _positive_byte_count(
        artifact.get("bytes"), f"model artifact {identifier}"
    )
    expected_sha256 = str(artifact.get("sha256", ""))
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ModelInstallError(f"invalid SHA-256 for {identifier}")
    if sum(source["bytes"] for source in sources) != expected_bytes:
        raise ModelInstallError(
            f"model source bytes do not reconstruct {identifier} exactly"
        )

    part_root = destination.parent / f".{destination.name}.parts"
    existing_size = _regular_file_size(
        destination, what=f"assembled model artifact {identifier}"
    )
    if existing_size is not None:
        valid_existing = False
        if existing_size == expected_bytes:
            try:
                verify_downloaded_artifact(
                    destination, expected_bytes, expected_sha256, identifier
                )
            except ModelInstallError:
                pass
            else:
                valid_existing = True
        if valid_existing:
            _remove_multipart_cache(part_root, identifier)
            return
        destination.unlink()

    try:
        metadata = part_root.lstat()
    except FileNotFoundError:
        part_root.mkdir(parents=True)
    else:
        if not stat.S_ISDIR(metadata.st_mode):
            raise ModelInstallError(
                f"multipart cache for {identifier} must be a directory"
            )

    part_paths: list[Path] = []
    completed = 0
    for source in sources:
        index = int(source["index"])
        part_path = _multipart_part_cache_path(part_root, source)
        part_paths.append(part_path)
        detail = f"part {index + 1}/{len(sources)} ({source['id']})"
        if os.environ.get("MALBIT_OFFLINE") == "1":
            _check_install_control(control, identifier, completed, expected_bytes, detail)
            _verify_offline_artifact(source, part_path, control.parent)
        else:
            _download_source(
                source,
                part_path,
                control,
                artifact_id=identifier,
                progress_offset=completed,
                progress_total=expected_bytes,
                detail=detail,
            )
        completed += int(source["bytes"])

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".{destination.name}.assembling"
    temporary_size = _regular_file_size(
        temporary, what=f"temporary assembled model artifact {identifier}"
    )
    if temporary_size is not None:
        temporary.unlink()
    _write_progress(
        control, "assembling", identifier, expected_bytes, expected_bytes,
        f"joining {len(sources)} verified parts",
    )
    try:
        cloned = _clone_first_model_part(sources[0], part_paths[0], temporary)
        flags = os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        flags |= os.O_APPEND if cloned else os.O_CREAT | os.O_EXCL
        with os.fdopen(os.open(temporary, flags, 0o600), "wb") as target:
            opened, named = os.fstat(target.fileno()), temporary.lstat()
            if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                    or (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino)
                    or opened.st_size != (int(sources[0]["bytes"]) if cloned else 0)):
                raise ModelInstallError("model assembly output identity changed")
            assembled_bytes = 0
            assembled_digest = hashlib.sha256()
            for source, part_path in zip(sources, part_paths, strict=True):
                verify_downloaded_artifact(
                    part_path, int(source["bytes"]), str(source["sha256"]),
                    str(source["id"]),
                )
                part_bytes = 0
                part_digest = hashlib.sha256()
                with part_path.open("rb") as part:
                    for block in iter(lambda: part.read(CHUNK), b""):
                        _check_install_control(
                            control, identifier, expected_bytes, expected_bytes,
                            f"joining {len(sources)} verified parts",
                        )
                        part_bytes += len(block)
                        part_digest.update(block)
                        assembled_bytes += len(block)
                        assembled_digest.update(block)
                        if assembled_bytes > expected_bytes:
                            raise ModelInstallError(
                                f"multipart assembly exceeded signed size for {identifier}"
                            )
                        written = len(block) if cloned and source["index"] == 0 else target.write(block)
                        if written != len(block):
                            raise ModelInstallError(
                                f"short write while assembling model artifact {identifier}"
                            )
                if (part_bytes != int(source["bytes"])
                        or part_digest.hexdigest().lower()
                        != str(source["sha256"]).lower()):
                    raise ModelInstallError(
                        f"model part changed during assembly: {source['id']}"
                    )
            target.flush()
            os.fsync(target.fileno())
        if (assembled_bytes != expected_bytes
                or assembled_digest.hexdigest().lower() != expected_sha256.lower()):
            raise ModelInstallError(
                f"final digest mismatch for multipart artifact {identifier}"
            )
        # Re-read the durable temporary file through the same envelope verifier
        # used for legacy artifacts before making it visible to extraction.
        verify_downloaded_artifact(
            temporary, expected_bytes, expected_sha256, identifier
        )
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
        _remove_multipart_cache(part_root, identifier)
    finally:
        temporary.unlink(missing_ok=True)


def _multipart_part_cache_path(part_root: Path, source: dict) -> Path:
    cache_identity = hashlib.sha256(
        (f"{source['id']}\0{source['url']}\0{source['bytes']}\0"
         f"{source['sha256']}").encode("utf-8")
    ).hexdigest()
    return part_root / f"{int(source['index']):06d}-{cache_identity}.part"


def _remove_multipart_cache(part_root: Path, identifier: str) -> None:
    try:
        metadata = part_root.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(metadata.st_mode):
        raise ModelInstallError(
            f"multipart cache for {identifier} must be a directory"
        )
    try:
        shutil.rmtree(part_root)
        _fsync_directory(part_root.parent)
    except OSError as exc:
        raise ModelInstallError(
            f"failed to clean multipart cache for {identifier}"
        ) from exc


def _verify_offline_artifact(artifact: dict, destination: Path, root: Path) -> bool:
    """Admit a whole cached archive or all exact signed transport parts."""
    try:
        if not os.path.lexists(destination) and artifact.get("parts"):
            sources = _artifact_download_sources(artifact)
            part_root = destination.parent / f".{destination.name}.parts"
            digest = hashlib.sha256()
            total = 0
            for source in sources:
                part = _multipart_part_cache_path(part_root, source)
                _assert_no_link_components(root, part, "offline model part cache")
                descriptor = os.open(part, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
                try:
                    before = os.fstat(descriptor)
                    if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                            or before.st_size != int(source["bytes"])):
                        raise ModelInstallError("cached model part is not the signed regular file")
                    observed = hashlib.sha256()
                    count = 0
                    for block in iter(lambda: os.read(descriptor, CHUNK), b""):
                        digest.update(block)
                        observed.update(block)
                        count += len(block)
                    after, named = os.fstat(descriptor), part.lstat()
                    fields = ("st_dev", "st_ino", "st_mode", "st_nlink", "st_size", "st_mtime_ns", "st_ctime_ns")
                    if (any(getattr(value, field) != getattr(before, field)
                            for value in (after, named) for field in fields)
                            or count != int(source["bytes"])
                            or observed.hexdigest().lower() != str(source["sha256"]).lower()):
                        raise ModelInstallError("cached model part changed during admission")
                    total += count
                finally:
                    os.close(descriptor)
            if total != int(artifact["bytes"]) or digest.hexdigest().lower() != str(artifact["sha256"]).lower():
                raise ModelInstallError("cached model parts do not match their signed archive")
            return False
        _assert_no_link_components(root, destination, "offline model cache")
        _regular_file_size(destination, what="offline model cache")
        verify_downloaded_artifact(
            destination, int(artifact["bytes"]), str(artifact["sha256"]), str(artifact["id"]),
        )
        return True
    except (ModelInstallError, OSError) as exc:
        raise ModelInstallError(
            f"offline install requires a complete verified cached artifact: {artifact['id']}"
        ) from exc


def _download(artifact: dict, destination: Path, control: Path) -> None:
    required = {"id", "version", "platform", "bytes", "sha256", "license",
                "destination", "minimum_app_version"}
    if not required <= artifact.keys():
        raise ModelInstallError(f"artifact schema incomplete: {artifact.get('id', '?')}")
    identifier = artifact.get("id")
    if not isinstance(identifier, str) or not STABLE_ID_PATTERN.fullmatch(identifier):
        raise ModelInstallError("artifact has an invalid stable identity")
    if artifact["platform"] not in {platform_id(), "all"}:
        raise ModelInstallError(f"unsupported artifact platform: {artifact['platform']}")
    sources = _artifact_download_sources(artifact)
    if os.environ.get("MALBIT_OFFLINE") == "1":
        _check_install_control(control, identifier, 0, int(artifact["bytes"]), None)
        complete = _verify_offline_artifact(artifact, destination, control.parent)
        if not complete:
            _download_multipart(artifact, destination, control)
        return
    if sources[0]["multipart"]:
        _download_multipart(artifact, destination, control)
        return
    _download_source(
        sources[0], destination, control, artifact_id=identifier,
        progress_total=int(artifact["bytes"]),
    )


def _smoke_test(staging: Path, manifest: dict) -> None:
    tests = manifest.get("smoke_tests")
    if not isinstance(tests, list) or not tests:
        raise ModelInstallError("no model smoke tests were declared")
    for test in tests:
        if not isinstance(test, dict) or not test.get("path"):
            raise ModelInstallError("invalid model smoke-test declaration")
        path = staging / _safe_relative(str(test["path"]))
        if not path.is_file():
            raise ModelInstallError(f"smoke-test artifact is missing: {test['path']}")
        minimum = int(test.get("minimum_bytes", 1))
        if path.stat().st_size < minimum:
            raise ModelInstallError(f"smoke-test artifact is truncated: {test['path']}")
        magic = test.get("magic_hex")
        if magic:
            try:
                expected = bytes.fromhex(str(magic))
            except ValueError as exc:
                raise ModelInstallError("invalid smoke-test magic_hex") from exc
            with path.open("rb") as handle:
                if handle.read(len(expected)) != expected:
                    raise ModelInstallError(f"smoke-test header mismatch: {test['path']}")


def _preserve_release_authority(
    staging: Path,
    authority_files: tuple[Path, Path, Path] | None,
) -> None:
    if authority_files is None:
        return
    authority = staging / "authority"
    authority.mkdir(parents=True, exist_ok=True)
    for source, name in zip(
        authority_files,
        ("original-manifest.json", "manifest.sig", "public-key.txt"),
        strict=True,
    ):
        if not source.is_file():
            raise ModelInstallError(f"release authority file is missing: {source}")
        target = authority / name
        if target.exists():
            if target.read_bytes() != source.read_bytes():
                raise ModelInstallError(
                    f"preserved release authority differs from signed input: {name}"
                )
            continue
        with source.open("rb") as reader, target.open("xb") as writer:
            shutil.copyfileobj(reader, writer, CHUNK)
            writer.flush()
            os.fsync(writer.fileno())


def _repair_identity(path: Path) -> list[int]:
    metadata = path.lstat()
    if (not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
        raise ModelInstallError("unsafe model repair directory")
    return [metadata.st_dev, metadata.st_ino]


def _read_repair_file(path: Path, *, limit: int = 65536, sync: bool = False,
                      expected_generation=None) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(descriptor)
        generation = lambda value: (value.st_dev, value.st_ino, value.st_mode,
                                    value.st_nlink, value.st_uid, value.st_size, value.st_mtime_ns,
                                    value.st_ctime_ns)
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                or before.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
                or before.st_size > limit
                or expected_generation is not None and generation(before) != expected_generation):
            raise ModelInstallError("unsafe model repair metadata")
        raw = os.read(descriptor, limit + 1)
        if sync:
            os.fsync(descriptor)
        after = os.fstat(descriptor)
        named = path.lstat()
        if len(raw) != before.st_size or generation(before) != generation(after) or generation(before) != generation(named):
            raise ModelInstallError("model repair metadata generation changed")
        return raw
    finally:
        os.close(descriptor)


def _sync_repair_tree(path: Path) -> None:
    """Flush the verified payload and every newly published directory name."""
    for directory, names, files, directory_fd in os.fwalk(path, topdown=False, follow_symlinks=False):
        for name in names:
            if not stat.S_ISDIR(os.stat(name, dir_fd=directory_fd, follow_symlinks=False).st_mode):
                raise ModelInstallError("link in model repair payload")
        for name in files:
            before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise ModelInstallError("unsafe model repair payload member")
            descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                                 dir_fd=directory_fd)
            try:
                opened = os.fstat(descriptor)
                if ((opened.st_dev, opened.st_ino, opened.st_mode, opened.st_nlink)
                        != (before.st_dev, before.st_ino, before.st_mode, 1)):
                    raise ModelInstallError("model repair member changed before flush")
                os.fsync(descriptor)
                after = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                if ((after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                        != (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns)):
                    raise ModelInstallError("model repair member changed during flush")
            finally:
                os.close(descriptor)
        os.fsync(directory_fd)


def _publish_repair_directory(source: str, destination: str, *,
                              src_dir_fd: int, dst_dir_fd: int) -> None:
    # Apple SDK sys/stdio.h and rename(2): RENAME_EXCL fails with EEXIST
    # without replacing either entry. Unsupported filesystems must refuse;
    # an existence check followed by ordinary rename is not equivalent.
    if sys.platform != "darwin":
        raise ModelInstallError("atomic no-replace model repair publication is unavailable")
    library = ctypes.CDLL(None, use_errno=True)
    try:
        rename = library.renameatx_np
    except AttributeError as exc:
        raise ModelInstallError("atomic no-replace model repair publication is unavailable") from exc
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(src_dir_fd, os.fsencode(source), dst_dir_fd, os.fsencode(destination), 0x00000004) != 0:
        error = ctypes.get_errno()
        raise OSError(error, "atomic no-replace model repair publication failed")


def _publish_first_directory(source: Path, destination: Path) -> None:
    # Windows rename refuses every existing destination; unlike replace it
    # never requests MOVEFILE_REPLACE_EXISTING. This is portable development
    # publication, not the held-handle strict Windows authority boundary.
    if os.name == "nt":
        os.rename(source, destination)
        return
    src_fd = os.open(source.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        dst_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if sys.platform == "darwin":
                _publish_repair_directory(source.name, destination.name,
                                          src_dir_fd=src_fd, dst_dir_fd=dst_fd)
            elif sys.platform.startswith("linux"):
                library = ctypes.CDLL(None, use_errno=True)
                try:
                    rename = library.renameat2
                except AttributeError as exc:
                    raise ModelInstallError("atomic no-replace first model publication is unavailable") from exc
                rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                                   ctypes.c_char_p, ctypes.c_uint]
                rename.restype = ctypes.c_int
                if rename(src_fd, os.fsencode(source.name), dst_fd,
                          os.fsencode(destination.name), 1) != 0:  # RENAME_NOREPLACE
                    raise OSError(ctypes.get_errno(), "atomic no-replace first model publication failed")
            else:
                raise ModelInstallError("atomic no-replace first model publication is unavailable")
        finally:
            os.close(dst_fd)
    finally:
        os.close(src_fd)


def _finish_model_repair(root: Path, manifest: dict, receipt: dict,
                         *, staging: Path | None = None,
                         authority_files: tuple[Path, Path, Path] | None = None) -> dict:
    """Roll forward one source-bound publication; never replace/delete old bytes."""
    if os.name == "nt":
        raise ModelInstallError("durable model repair publication is unavailable on Windows")
    release = manifest.get("release")
    if (not isinstance(release, str) or not release or release in {".", ".."}
            or "/" in release or "\\" in release or len(release.encode()) > 255):
        raise ModelInstallError("invalid model repair source locator")
    journal = root / "control/model-repair-transaction.json"
    temporary = journal.with_suffix(".tmp")
    versions = root / "versions"
    downloads = root / "downloads"
    def verify_payload(payload: Path) -> None:
        _verify_selected_bytes(payload, manifest["artifacts"])
        record = payload / "installed-selection.json"
        _assert_no_link_components(payload, record, "model repair receipt")
        if load_json_bytes(_read_repair_file(record), "model repair receipt") != receipt:
            raise ModelInstallError("model repair receipt changed")
        if authority_files is not None:
            for expected, name in zip(authority_files,
                    ("original-manifest.json", "manifest.sig", "public-key.txt"), strict=True):
                preserved = payload / "authority" / name
                _assert_no_link_components(payload, preserved, "model repair authority")
                expected_raw = expected.read_bytes()
                if _read_repair_file(preserved, limit=len(expected_raw)) != expected_raw:
                    raise ModelInstallError("model repair preserved authority changed")
    binding = hashlib.sha256(json.dumps(
        {"manifest": manifest, "receipt": receipt}, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()
    pending = not (journal.exists() or journal.is_symlink())
    if not pending or temporary.exists() or temporary.is_symlink():
        candidate = temporary if pending else journal
        if not pending and (temporary.exists() or temporary.is_symlink()):
            raise ModelInstallError("ambiguous model repair journals")
        if candidate.lstat().st_uid != root.stat().st_uid:
            raise ModelInstallError("unsafe model repair journal owner")
        raw = _read_repair_file(candidate, sync=True)
        try:
            transaction = load_json_bytes(raw, "model repair transaction")
        except (ValueError, UnicodeError, AuthorityError) as exc:
            raise ModelInstallError("invalid model repair journal") from exc
    else:
        if staging is None:
            raise ModelInstallError("model repair journal missing")
        verify_payload(staging)
        _sync_repair_tree(staging)
        verify_payload(staging)
        _fsync_directory(downloads)
        transaction = {
            "schema_version": 1, "binding": binding,
            "release": manifest["release"],
            "locator": "repair-" + os.urandom(16).hex(),
            "source_identity": _repair_identity(staging),
            "versions_identity": _repair_identity(versions),
            "downloads_identity": _repair_identity(downloads),
            "active": base64.b64encode(_pointer_bytes(root, "active")[0] or b"").decode(),
            "previous": base64.b64encode(_pointer_bytes(root, "previous")[0] or b"").decode(),
        }
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            raw = (json.dumps(transaction, sort_keys=True) + "\n").encode()
            with os.fdopen(descriptor, "wb", closefd=False) as output:
                output.write(raw)
                output.flush()
                os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(temporary, journal)
        _fsync_directory(journal.parent)
        pending = False
    required = {"schema_version", "binding", "release", "locator", "source_identity",
                "versions_identity", "downloads_identity", "active", "previous"}
    if (not isinstance(transaction, dict) or set(transaction) != required
            or type(transaction["schema_version"]) is not int
            or transaction["schema_version"] != 1 or transaction["binding"] != binding
            or transaction["release"] != manifest["release"]
            or not isinstance(transaction["locator"], str)
            or not re.fullmatch(r"repair-[0-9a-f]{32}", transaction["locator"])):
        raise ModelInstallError("model repair journal authority mismatch")
    for key in ("source_identity", "versions_identity", "downloads_identity"):
        if (not isinstance(transaction[key], list) or len(transaction[key]) != 2
                or any(type(value) is not int or value < 0 for value in transaction[key])):
            raise ModelInstallError("invalid model repair directory identity")
    try:
        old_active = base64.b64decode(transaction["active"], validate=True)
        old_previous = base64.b64decode(transaction["previous"], validate=True)
    except (ValueError, TypeError) as exc:
        raise ModelInstallError("invalid model repair pointer snapshot") from exc
    locator = transaction["locator"]
    destination = versions / locator
    new_active = (json.dumps({"schema_version": POINTER_SCHEMA_VERSION, "release": locator},
                             indent=2, sort_keys=True) + "\n").encode()
    if ((_pointer_bytes(root, "active")[0] or b"") not in (old_active, new_active)
            or (_pointer_bytes(root, "previous")[0] or b"") != old_previous
            or _repair_identity(versions) != transaction["versions_identity"]
            or _repair_identity(downloads) != transaction["downloads_identity"]):
        raise ModelInstallError("model repair transaction generation changed")
    source = downloads / str(manifest["release"])
    if pending:
        # A complete, source-bound temporary journal can be durably admitted;
        # truncated or foreign records above remain preserved and refused.
        if _repair_identity(source) != transaction["source_identity"] or destination.exists():
            raise ModelInstallError("unknown pending model repair state")
        verify_payload(source)
        os.replace(temporary, journal)
    # Re-admit a visible journal left by a failed initial directory flush.
    _fsync_directory(journal.parent)
    versions_fd = os.open(versions, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        downloads_fd = os.open(downloads, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for descriptor, key in ((versions_fd, "versions_identity"),
                                    (downloads_fd, "downloads_identity")):
                opened = os.fstat(descriptor)
                if [opened.st_dev, opened.st_ino] != transaction[key]:
                    raise ModelInstallError("model repair parent changed before publication")
            if destination.exists() or destination.is_symlink():
                if _repair_identity(destination) != transaction["source_identity"] or source.exists():
                    raise ModelInstallError("unknown model repair publication state")
            else:
                if _repair_identity(source) != transaction["source_identity"]:
                    raise ModelInstallError("model repair source generation changed")
                verify_payload(source)
                source_entry = os.stat(source.name, dir_fd=downloads_fd, follow_symlinks=False)
                if ([source_entry.st_dev, source_entry.st_ino] != transaction["source_identity"]
                        or not stat.S_ISDIR(source_entry.st_mode)):
                    raise ModelInstallError("model repair source entry changed")
                _publish_repair_directory(source.name, destination.name,
                                          src_dir_fd=downloads_fd, dst_dir_fd=versions_fd)
            published = os.stat(destination.name, dir_fd=versions_fd, follow_symlinks=False)
            if ([published.st_dev, published.st_ino] != transaction["source_identity"]
                    or not stat.S_ISDIR(published.st_mode)
                    or _repair_identity(destination) != transaction["source_identity"]):
                raise ModelInstallError("model repair published generation changed")
            verify_payload(destination)
            os.fsync(versions_fd)
            os.fsync(downloads_fd)
            if (_repair_identity(versions) != transaction["versions_identity"]
                    or _repair_identity(downloads) != transaction["downloads_identity"]):
                raise ModelInstallError("model repair named parents changed")
        finally:
            os.close(downloads_fd)
    finally:
        os.close(versions_fd)
    # The prior usable rollback pointer is retained, not replaced with corruption.
    _write_release_pointer_unlocked(root, "active", locator)
    if _pointer_bytes(root, "active")[0] != new_active:
        raise ModelInstallError("model repair pointer did not commit")
    journal.unlink()
    _fsync_directory(journal.parent)
    return {"status": "repaired", "release": manifest["release"],
            "path": str(destination), "active": True}


def _verified_install_cache_bytes(path: Path, artifact: dict, root: Path) -> int:
    # Walk without following an ancestor before any cache stat or content read.
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        try:
            current.lstat()
        except FileNotFoundError:
            return 0
        _assert_no_link_components(root, current, "model staging cache")
    size = _regular_file_size(path, what="model staging cache")
    if size != int(artifact["bytes"]):
        return 0
    try:
        verify_downloaded_artifact(path, size, str(artifact["sha256"]), str(artifact["id"]))
    except ModelInstallError:
        return 0
    return size


def _install_space_required(artifacts: list[dict], staging: Path, root: Path) -> int:
    """Peak additional bytes; verified cached transport bytes are already allocated."""
    growth = peak = 0
    for artifact in artifacts:
        size = _positive_byte_count(artifact.get("bytes"), "model artifact")
        zipped = artifact.get("format", "file") == "zip"
        destination = (staging / ".packages" / f"{artifact['id']}.zip" if zipped
                       else staging / _safe_relative(str(artifact["destination"])))
        cached = _verified_install_cache_bytes(destination, artifact, root)
        missing = size - cached
        if artifact.get("parts") and not cached:
            part_root = destination.parent / f".{destination.name}.parts"
            for source in _artifact_download_sources(artifact):
                part = _multipart_part_cache_path(part_root, source)
                cached += _verified_install_cache_bytes(part, source, root)
            missing = size - cached
            # All parts coexist with the assembled archive before transport cleanup.
            peak = max(peak, growth + missing + size)
            missing = size  # Deleting cached/COW parts does not guarantee recovered free bytes.
        extracted = (_positive_byte_count(artifact.get("extracted_bytes"), "extracted model")
                     if zipped else 0)
        peak = max(peak, growth + missing + extracted)
        growth += extracted if zipped else missing
    return peak + INSTALL_RESERVE_BYTES


def _admit_install_space(artifacts: list[dict], staging: Path, root: Path) -> None:
    required = _install_space_required(artifacts, staging, root)
    if shutil.disk_usage(root).free < required:
        raise ModelInstallError(f"insufficient disk space for model staging: {required} additional bytes required")


def install(
    manifest: dict,
    root: Path,
    authority_files: tuple[Path, Path, Path] | None = None,
    selection_receipt: dict | None = None,
) -> dict:
    # Serialize staging, publication and pointer changes across installers too.
    with _pointer_lock(root, exclusive=True):
        return _install_unlocked(manifest, root, authority_files, selection_receipt)


def _install_unlocked(
    manifest: dict,
    root: Path,
    authority_files: tuple[Path, Path, Path] | None = None,
    selection_receipt: dict | None = None,
) -> dict:
    control = root / "control"
    repair_journal = control / "model-repair-transaction.json"
    pending_repair = repair_journal.with_suffix(".tmp")
    if any(path.exists() or path.is_symlink() for path in (repair_journal, pending_repair)):
        if selection_receipt is None:
            raise ModelInstallError("model repair requires its original signed selection")
        return _finish_model_repair(root, manifest, selection_receipt, authority_files=authority_files)
    # A repaired locator is physical storage, not a new signed model identity.
    # Reuse it before revisiting the preserved corrupt default installation.
    current = _pointer_bytes(root, "active")[1]
    if selection_receipt is not None and current and re.fullmatch(r"repair-[0-9a-f]{32}", current):
        if os.name == "nt":
            raise ModelInstallError("durable model repair publication is unavailable on Windows")
        active = root / "versions" / current
        _assert_no_link_components(root, active, "repaired model generation")
        record = active / "installed-selection.json"
        _assert_no_link_components(active, record, "repaired model receipt")
        if load_json_bytes(_read_repair_file(record), "repaired model receipt") == selection_receipt:
            try:
                _verify_selected_bytes(active, manifest["artifacts"])
            except ModelInstallError:
                pass  # Preserve this corrupt generation too; publish another.
            else:
                return {"status": "already_installed", "release": manifest["release"],
                        "path": str(active), "active": True}
    _write_progress(control, "preflight", detail="Checking this device")
    check = preflight(root)
    if not check["valid"]:
        _write_progress(control, "failed", detail="; ".join(check["reasons"]))
        raise ModelInstallError("; ".join(check["reasons"]))
    release = str(manifest["release"])
    versions = root / "versions"
    target = versions / release
    if selection_receipt is not None and target.is_dir():
        record = target / "installed-selection.json"
        _assert_no_link_components(root, record, "existing model receipt")
        if (record.is_file() and
                load_json_bytes(_read_repair_file(record), "existing model receipt") == selection_receipt):
            try:
                _verify_selected_bytes(target, manifest["artifacts"])
            except ModelInstallError:
                pass  # Corrupt generations still follow the existing durable repair path.
            else:
                _activate_release(root, release)
                _write_progress(control, "installed", detail=f"Verified {release}")
                return {"status": "already_installed", "release": release,
                        "path": str(target), "active": True}
    versions.mkdir(parents=True, exist_ok=True)
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    staging = downloads / release
    try:
        _admit_install_space(manifest["artifacts"], staging, root)
    except ModelInstallError as exc:
        _write_progress(control, "failed", detail=str(exc))
        raise
    staging.mkdir(parents=True, exist_ok=True)
    control.mkdir(exist_ok=True)
    if os.environ.get("MALBIT_OFFLINE") == "1":
        # Admit the entire selected closure before consuming any cached archive.
        try:
            for artifact in manifest["artifacts"]:
                cached = (staging / ".packages" / f"{artifact['id']}.zip"
                          if artifact.get("format", "file") == "zip"
                          else staging / _safe_relative(str(artifact["destination"])))
                _verify_offline_artifact(artifact, cached, root)
        except ModelInstallError as exc:
            _write_progress(control, "failed", detail=str(exc))
            raise
    try:
        for index, artifact in enumerate(manifest["artifacts"]):
            _admit_install_space(manifest["artifacts"][index:], staging, root)
            relative = _safe_relative(str(artifact["destination"]))
            destination = staging / relative
            artifact_format = artifact.get("format", "file")
            if artifact_format == "file":
                destination.parent.mkdir(parents=True, exist_ok=True)
                _download(artifact, destination, control)
                _write_progress(control, "verifying", artifact["id"],
                                int(artifact["bytes"]), int(artifact["bytes"]))
            elif artifact_format == "zip":
                archive = staging / ".packages" / f"{artifact['id']}.zip"
                archive.parent.mkdir(parents=True, exist_ok=True)
                _download(artifact, archive, control)
                _write_progress(control, "verifying", artifact["id"],
                                int(artifact["bytes"]), int(artifact["bytes"]))
                _admit_install_space([artifact], staging, root)
                if destination.exists():
                    shutil.rmtree(destination)
                _extract_zip(archive, destination, artifact)
                archive.unlink()
            else:
                raise ModelInstallError(f"unsupported artifact format: {artifact_format}")
        _write_progress(control, "smoke_test", detail="Testing verified models")
        _smoke_test(staging, manifest)
        _preserve_release_authority(staging, authority_files)
        installed_record = staging / (
            "installed-selection.json" if selection_receipt is not None
            else "installed-manifest.json"
        )
        installed_record.write_text(json.dumps(
            selection_receipt if selection_receipt is not None else manifest,
            indent=2, sort_keys=True,
        ) + "\n", encoding="utf-8")
        with installed_record.open("rb") as handle:
            os.fsync(handle.fileno())
        if target.exists():
            _assert_no_link_components(root, target, "existing model release")
            existing_record = target / installed_record.name
            expected_record = selection_receipt if selection_receipt is not None else manifest
            if (existing_record.is_file() and
                    json.loads(existing_record.read_text(encoding="utf-8")) == expected_record):
                # Matching metadata is not proof that an existing generation
                # still contains the verified payload. Keep fresh staging and
                # both pointers unchanged if its installed bytes are corrupt.
                if selection_receipt is not None:
                    try:
                        _verify_selected_bytes(target, manifest["artifacts"])
                    except ModelInstallError:
                        return _finish_model_repair(root, manifest, selection_receipt,
                                                    staging=staging, authority_files=authority_files)
                else:
                    # The explicit development-v1 installer retains its
                    # portable verifier; strict v2 uses the held-fd path above.
                    for artifact in manifest["artifacts"]:
                        path = target / _safe_relative(str(artifact["destination"]))
                        _assert_no_link_components(target, path, "existing model artifact")
                        if artifact.get("format", "file") == "zip":
                            if (_directory_regular_bytes(path) != int(artifact["extracted_bytes"])
                                    or _directory_digest(path).lower()
                                    != str(artifact["content_manifest_sha256"]).lower()):
                                raise ModelInstallError("existing model content digest mismatch")
                        else:
                            verify_downloaded_artifact(path, int(artifact["bytes"]),
                                                       str(artifact["sha256"]), str(artifact["id"]))
                shutil.rmtree(staging, ignore_errors=True)
                _activate_release(root, release)
                _write_progress(control, "installed", detail=f"Verified {release}")
                return {"status": "already_installed", "release": release,
                        "path": str(target), "active": True}
            raise ModelInstallError("model release version already exists with different contents")
        _publish_first_directory(staging, target)
        _activate_release(root, release)
        _write_progress(control, "installed", detail=f"Installed {release}")
        return {"status": "installed", "release": release, "path": str(target)}
    except Exception as exc:
        # Pause keeps verified/partial downloads for Range resume. Cancellation
        # is a clean abort and removes the release staging tree.
        if "cancelled" in str(exc) and not repair_journal.exists():
            shutil.rmtree(staging, ignore_errors=True)
            (control / "cancel").unlink(missing_ok=True)
        elif "paused" not in str(exc):
            _write_progress(control, "failed", detail=str(exc))
        raise


def _restore_previous_unlocked(
    root: Path,
    trusted_public_key: Path | None = None,
    require_shared_acl: bool = False,
) -> dict:
    release = _read_release_pointer(root, "previous")
    if release is None:
        raise ModelInstallError("no verified previous model version exists")
    target = root / "versions" / release
    if not target.is_dir():
        raise ModelInstallError("previous model target is missing")
    if trusted_public_key is None:
        if os.environ.get("MALBIT_PRODUCTION") == "1":
            raise ModelInstallError(
                "production restore requires the signed application model authority"
            )
    else:
        verified = verify_active_release(
            root, trusted_public_key, pointer_name="previous",
            require_shared_acl=require_shared_acl,
        )
        installed = json.loads(
            (target / "installed-manifest.json").read_text(encoding="utf-8")
        )
        _smoke_test(target, installed)
    current = _read_release_pointer(root, "active")
    if current:
        _write_release_pointer(root, "previous", current)
    _write_release_pointer(root, "active", release)
    return {
        "status": "restored",
        "target": str(target),
        "verified": trusted_public_key is not None,
        "release": verified["release"] if trusted_public_key is not None else release,
    }


def restore_previous(
    root: Path,
    trusted_public_key: Path | None = None,
    require_shared_acl: bool = False,
) -> dict:
    """Development-v1 restore, serialized with all v2 pointer transactions."""
    with _pointer_lock(root, exclusive=True):
        return _restore_previous_unlocked(
            root, trusted_public_key, require_shared_acl
        )


def status(root: Path) -> dict:
    active = _read_release_pointer(root, "active")
    previous = _read_release_pointer(root, "previous")
    try:
        progress = json.loads((root / "control" / "progress.json").read_text())
    except (OSError, ValueError, json.JSONDecodeError):
        progress = {"phase": "idle", "downloaded_bytes": 0, "total_bytes": 0}
    return {"root": str(root),
            "active": f"versions/{active}" if active else None,
            "previous": f"versions/{previous}" if previous else None,
            "paused": (root / "control" / "pause").exists(),
            "progress": progress}


def main(argv=None) -> int:
    def add_identity_arguments(command) -> None:
        command.add_argument("--expected-candidate-id")
        command.add_argument("--expected-source-commit")
        command.add_argument("--expected-macos-runtime-inputs-sha256")
        command.add_argument("--expected-app-version")
        command.add_argument("--expected-release-sequence", type=int)

    def expected_identity(arguments) -> dict:
        values = {
            "candidate_id": arguments.expected_candidate_id,
            "source_git_commit": arguments.expected_source_commit,
            "app_version": arguments.expected_app_version,
            "release_sequence": arguments.expected_release_sequence,
        }
        if any(value is None for value in values.values()):
            raise ModelInstallError("strict v2 authority requires the embedded build identity")
        values["release_tag"] = f"v{values['app_version']}"
        return values

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=application_data_root() / "models")
    sub = parser.add_subparsers(dest="command", required=True)
    install_parser = sub.add_parser("install")
    install_parser.add_argument("--manifest", type=Path)
    install_parser.add_argument("--signature", type=Path)
    install_parser.add_argument("--public-key", type=Path)
    install_parser.add_argument("--artifact-id", action="append", default=[])
    install_parser.add_argument("--authority-root", type=Path)
    install_parser.add_argument("--platform", choices=["macos-arm64", "windows-x86_64"])
    install_parser.add_argument("--profile-id")
    add_identity_arguments(install_parser)
    authority_parser = sub.add_parser("verify-authority")
    authority_parser.add_argument("--authority-root", type=Path, required=True)
    authority_parser.add_argument("--platform", choices=["macos-arm64", "windows-x86_64"], required=True)
    add_identity_arguments(authority_parser)
    bootstrap_parser = sub.add_parser("select-bootstrap")
    bootstrap_parser.add_argument("--authority-root", type=Path, required=True)
    bootstrap_parser.add_argument("--platform", choices=["macos-arm64", "windows-x86_64"], required=True)
    add_identity_arguments(bootstrap_parser)
    sub.add_parser("status")
    sub.add_parser("preflight")
    verify_parser = sub.add_parser("verify-active")
    verify_parser.add_argument("--trusted-public-key", type=Path)
    verify_parser.add_argument("--artifact-id", action="append", default=[])
    verify_parser.add_argument("--require-shared-acl", action="store_true")
    verify_parser.add_argument("--authority-root", type=Path)
    verify_parser.add_argument("--platform", choices=["macos-arm64", "windows-x86_64"])
    verify_parser.add_argument("--profile-id")
    verify_parser.add_argument("--report-schema-version", type=int, choices=[1, 2], default=1)
    add_identity_arguments(verify_parser)
    restore_parser = sub.add_parser("restore-previous")
    restore_parser.add_argument("--trusted-public-key", type=Path)
    restore_parser.add_argument("--require-shared-acl", action="store_true")
    restore_parser.add_argument("--authority-root", type=Path)
    restore_parser.add_argument("--platform", choices=["macos-arm64", "windows-x86_64"])
    restore_parser.add_argument("--profile-id")
    add_identity_arguments(restore_parser)
    sub.add_parser("pause")
    sub.add_parser("resume")
    sub.add_parser("cancel")
    args = parser.parse_args(argv)
    try:
        if args.command == "install":
            if args.authority_root is not None:
                if not args.platform or not args.profile_id:
                    raise ModelInstallError("v2 authority install requires platform and profile-id")
                authority = load_bundled_authority(
                    args.authority_root, args.platform, expected_identity(args),
                    expected_macos_runtime_inputs_sha256=args.expected_macos_runtime_inputs_sha256
                )
                model_name = ("model-manifest.v2.json" if args.platform == "macos-arm64"
                              else "model-manifest.windows-x86_64.v2.json")
                model_path = args.authority_root / "models" / model_name
                result = install_from_authority(
                    authority, args.profile_id, args.root,
                    (model_path, model_path.with_suffix(".sig"),
                     args.authority_root / "models/public-key.txt"),
                )
            else:
                if os.environ.get("MALBIT_PRODUCTION") == "1":
                    raise ModelInstallError("strict production requires bundled v2 authority")
                if args.manifest is None or args.signature is None or args.public_key is None:
                    raise ModelInstallError("explicit development install authority is incomplete")
                manifest = verify_manifest(args.manifest, args.signature, args.public_key)
                if args.artifact_id:
                    manifest = select_manifest_artifacts(manifest, args.artifact_id)
                result = install(
                    manifest, args.root, (args.manifest, args.signature, args.public_key),
                )
        elif args.command == "verify-authority":
            authority = load_bundled_authority(
                args.authority_root, args.platform, expected_identity(args),
                    expected_macos_runtime_inputs_sha256=args.expected_macos_runtime_inputs_sha256
            )
            result = {key: authority[key] for key in (
                "schema_version", "valid", "platform", "release_identity",
                "model_release", "model_manifest_canonical_sha256",
                "profile_policy_canonical_sha256", "model_key_fingerprint",
                "profile_key_fingerprint", "artifacts",
            )}
        elif args.command == "select-bootstrap":
            authority = load_bundled_authority(
                args.authority_root, args.platform, expected_identity(args),
                    expected_macos_runtime_inputs_sha256=args.expected_macos_runtime_inputs_sha256
            )
            result = select_bootstrap_from_authority(authority, args.authority_root)
        elif args.command == "preflight":
            result = preflight(args.root)
            if not result["valid"]:
                print(json.dumps(result, indent=2))
                return 2
        elif args.command == "verify-active":
            if args.authority_root is not None:
                if not args.platform or not args.profile_id:
                    raise ModelInstallError("v2 active verification requires platform and profile-id")
                result = verify_active_release_v2(
                    args.root, load_bundled_authority(
                        args.authority_root, args.platform, expected_identity(args),
                    expected_macos_runtime_inputs_sha256=args.expected_macos_runtime_inputs_sha256
                    ),
                    args.profile_id, require_shared_acl=args.require_shared_acl,
                    report_schema_version=args.report_schema_version,
                )
            else:
                if os.environ.get("MALBIT_PRODUCTION") == "1":
                    raise ModelInstallError("strict production requires current bundled v2 authority")
                if args.trusted_public_key is None:
                    raise ModelInstallError("development active verification requires a public key")
                if args.report_schema_version != 1:
                    raise ModelInstallError("report schema 2 requires bundled v2 authority")
                result = verify_active_release(
                    args.root, args.trusted_public_key, args.artifact_id,
                    require_shared_acl=args.require_shared_acl,
                )
        elif args.command == "restore-previous":
            if args.authority_root is not None:
                if not args.platform or not args.profile_id:
                    raise ModelInstallError("v2 restore requires platform and profile-id")
                result = restore_previous_v2(
                    args.root, load_bundled_authority(
                        args.authority_root, args.platform, expected_identity(args),
                    expected_macos_runtime_inputs_sha256=args.expected_macos_runtime_inputs_sha256
                    ),
                    args.profile_id, require_shared_acl=args.require_shared_acl,
                )
            else:
                if os.environ.get("MALBIT_PRODUCTION") == "1":
                    raise ModelInstallError("strict production restore requires current bundled v2 authority")
                result = restore_previous(
                    args.root, args.trusted_public_key, args.require_shared_acl
                )
        elif args.command in {"pause", "cancel"}:
            control = args.root / "control"
            control.mkdir(parents=True, exist_ok=True)
            (control / args.command).touch()
            _write_progress(control, "paused" if args.command == "pause" else "cancelled",
                            detail=("Installation paused" if args.command == "pause"
                                    else "Installation cancelled"))
            result = {"status": args.command}
        elif args.command == "resume":
            (args.root / "control" / "pause").unlink(missing_ok=True)
            (args.root / "control" / "cancel").unlink(missing_ok=True)
            _write_progress(args.root / "control", "downloading",
                            detail="Resuming verified download")
            result = {"status": "resumed"}
        else:
            result = status(args.root)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, json.JSONDecodeError, ModelInstallError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
