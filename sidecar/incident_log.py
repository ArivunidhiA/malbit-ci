"""Content-free, bounded operational incident ledger for Malbit capture.

This is deliberately not an application log.  It accepts only a small schema
of machine tokens and numeric counters; transcript text, translations, notes,
device names, filesystem paths, and free-form exception strings have no field
in the format.  Both the Python sidecar and the Rust process supervisor append
the same schema to ``<application-support>/logs/capture-incidents.jsonl``.

Ledger failure is always best-effort.  Capture/seal/recovery correctness never
depends on diagnostics storage being writable.
"""
from __future__ import annotations

import json
import os
import re
import stat
import threading
import time
import uuid
from pathlib import Path

from platform_paths import application_data_root


SCHEMA_VERSION = 1
MAX_BYTES = 1024 * 1024
BACKUP_COUNT = 2
LOCK_WAIT_SECONDS = 0.25
STALE_LOCK_SECONDS = 30.0
_TOKEN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,79}$")
_LOCK = threading.Lock()


def _token(value: object, fallback: str = "unknown") -> str:
    candidate = str(value or "").strip().lower()
    return candidate if _TOKEN.fullmatch(candidate) else fallback


def _session_id(value: object) -> str | None:
    """Return only a canonical UUID; legacy/free-form directory names stay out."""
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, TypeError, AttributeError):
        return None


def _bounded_integer(value: object, *, minimum: int, maximum: int) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if minimum <= number <= maximum else None


def _u64(value: object) -> int | None:
    return _bounded_integer(value, minimum=0, maximum=2 ** 64 - 1)


def _u32(value: object) -> int | None:
    return _bounded_integer(value, minimum=0, maximum=2 ** 32 - 1)


def _i32(value: object) -> int | None:
    return _bounded_integer(value, minimum=-(2 ** 31), maximum=2 ** 31 - 1)


def _ledger_path(root: str | os.PathLike[str] | None = None) -> Path:
    base = Path(root) if root is not None else application_data_root()
    return base / "logs" / "capture-incidents.jsonl"


def _rotated(path: Path, index: int) -> Path:
    return path.with_name(f"capture-incidents.{index}.jsonl")


def _rotate(path: Path, *, max_bytes: int, backups: int, incoming: int) -> None:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISREG(metadata.st_mode):
        raise OSError("incident ledger is not a regular file")
    current = metadata.st_size
    if current + incoming <= max_bytes:
        return
    for index in range(backups, 0, -1):
        source = path if index == 1 else _rotated(path, index - 1)
        destination = _rotated(path, index)
        try:
            os.replace(source, destination)
        except FileNotFoundError:
            pass


def _acquire_process_lock(directory: Path) -> Path | None:
    """Atomic mkdir lock shared with Rust; stale after a crashed writer."""
    lock = directory / "capture-incidents.lock"
    deadline = time.monotonic() + LOCK_WAIT_SECONDS
    while True:
        try:
            lock.mkdir()
            return lock
        except FileExistsError:
            try:
                stale = time.time() - lock.stat().st_mtime > STALE_LOCK_SECONDS
            except OSError:
                stale = False
            if stale:
                try:
                    lock.rmdir()
                    continue
                except OSError:
                    pass
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.01)
        except OSError:
            return None


def append_capture_incident(
    event: str,
    outcome: str,
    *,
    source: str | None = None,
    session_id: str | None = None,
    stream_epoch: int | None = None,
    next_stream_epoch: int | None = None,
    code: int | None = None,
    reason: str | None = None,
    restart_budget_before: int | None = None,
    restart_budget_after: int | None = None,
    root: str | os.PathLike[str] | None = None,
    now_unix_ms: int | None = None,
    max_bytes: int = MAX_BYTES,
    backups: int = BACKUP_COUNT,
) -> bool:
    """Append one privacy-safe incident row; return False on any I/O failure."""
    explicit_timestamp = _u64(now_unix_ms)
    row = {
        "schema_version": SCHEMA_VERSION,
        "ts_unix_ms": (explicit_timestamp if explicit_timestamp is not None
                       else int(time.time() * 1000)),
        "event": _token(event),
        "outcome": _token(outcome),
    }
    optional = {
        "source": _token(source) if source is not None else None,
        "session_id": _session_id(session_id),
        "stream_epoch": _u64(stream_epoch),
        "next_stream_epoch": _u64(next_stream_epoch),
        "code": _i32(code),
        "reason": _token(reason, "redacted-noncanonical-reason")
        if reason is not None else None,
        "restart_budget_before": _u32(restart_budget_before),
        "restart_budget_after": _u32(restart_budget_after),
    }
    row.update({key: value for key, value in optional.items() if value is not None})
    line = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    if len(line) > 2048 or max_bytes <= 0 or backups < 1:
        return False
    path = _ledger_path(root)
    try:
        with _LOCK:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            if path.parent.is_symlink() or not path.parent.is_dir():
                return False
            try:
                os.chmod(path.parent, 0o700)
            except OSError:
                pass
            process_lock = _acquire_process_lock(path.parent)
            if process_lock is None:
                return False
            try:
                _rotate(path, max_bytes=max_bytes, backups=backups, incoming=len(line))
                descriptor = os.open(
                    path,
                    os.O_WRONLY | os.O_CREAT | os.O_APPEND
                    | getattr(os, "O_CLOEXEC", 0)
                    | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                )
                try:
                    written = os.write(descriptor, line)
                    if written != len(line):
                        return False
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
            finally:
                try:
                    process_lock.rmdir()
                except OSError:
                    pass
        return True
    except OSError:
        return False
