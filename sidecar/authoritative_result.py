"""Crash-consistent authoritative MT result commits.

An admitted translation used to be committed through unrelated appends to
``transcript.txt`` and ``utterances.jsonl``.  A process loss after either
append but before its event-ledger marker made the retry append the same row a
second time.  This module makes the selected translation a single SQLite
commit and treats the two human-facing files as idempotent projections.

The database is deliberately session-local.  It contains meeting text and has
the same confidentiality boundary as the transcript.  SQLite supplies the
atomic result selection; explicit offsets and payload digests make a killed
projection detectable and recoverable without guessing from natural language.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


DB_NAME = "authoritative_mt_results.sqlite3"
SCHEMA_VERSION = 2
# The result-bundle digest is a wire/storage authority of its own.  It must not
# silently change when an unrelated SQLite schema migration adds recovery
# indexes.  Version 2 is the digest emitted by the first v2 writer; version 1
# remains accepted so the explicit v1 -> v2 database migration is usable.
RESULT_BUNDLE_SCHEMA_VERSION = 2
_SUPPORTED_RESULT_BUNDLE_SCHEMA_VERSIONS = (1, RESULT_BUNDLE_SCHEMA_VERSION)
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_WINDOWS = os.name == "nt"
try:  # pragma: no cover - platform split
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None
try:  # pragma: no cover - platform split
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - POSIX
    _msvcrt = None
RESULT_EVENT_SCAN_MAX_BYTES = 4 * 1024 * 1024
RESULT_EVENT_SCAN_MAX_ROWS = 20_000
PROJECTION_RECOVERY_MAX_BYTES = 1024 * 1024
PROJECTION_RECOVERY_MAX_ROWS = 512
MAX_SESSION_ID_BYTES = 512
MAX_JOB_ID_BYTES = 1024
MAX_UTTERANCE_ID_BYTES = 512
MAX_SOURCE_TEXT_BYTES = 64 * 1024
MAX_TRANSLATION_BYTES = 64 * 1024
MAX_SPEAKER_BYTES = 512
MAX_LANGUAGE_BYTES = 64
MAX_WALL_TS_BYTES = 128
MAX_MANIFEST_RECORD_BYTES = 128 * 1024
MAX_JSON_NODES = 16_384
MAX_JSON_DEPTH = 32
MAX_JSON_KEY_BYTES = 512
MAX_JSON_INTEGER_BITS = 256
MAX_COUNTER_VALUE = (1 << 63) - 1
TRANSLATION_PRECOMMIT_SCHEMA_VERSION = 1
TRANSLATION_PRECOMMIT_PREFIX = ".authoritative_mt_precommit."
TRANSLATION_PRECOMMIT_LOCK = ".authoritative_mt_precommit"
MAX_TRANSLATION_PRECOMMIT_BYTES = 196 * 1024
MAX_TRANSLATION_PRECOMMIT_FILES = 4096
MAX_TRANSLATION_PRECOMMIT_TOTAL_BYTES = 128 * 1024 * 1024
_TRANSLATION_PRECOMMIT_NAME_RE = re.compile(
    rf"{re.escape(TRANSLATION_PRECOMMIT_PREFIX)}[0-9a-f]{{64}}\.json(?:\.tmp)?\Z"
)
_TRANSLATION_PRECOMMIT_LOCKS_GUARD = threading.Lock()
_TRANSLATION_PRECOMMIT_LOCKS: dict[
    tuple[int, int], tuple[threading.Lock, int]
] = {}
_TRANSLATION_PRECOMMIT_POLL = threading.Event()
_PROJECTION_FINGERPRINT_KEYS = {
    "transcript.txt": "projection_fingerprint_transcript",
    "utterances.jsonl": "projection_fingerprint_manifest",
}
_PRIVATE_ASR_MANIFEST_FIELDS = frozenset(
    {"decoder_text", "asr_decision", "asr_lineage"}
)


class AuthoritativeResultError(RuntimeError):
    """The exact durable result/projection state cannot be proven."""


class AuthoritativeResultRetry(AuthoritativeResultError):
    """A bounded recovery pass advanced; the caller must retry."""


def _bounded_utf8(
    value: object,
    *,
    label: str,
    maximum: int,
    allow_empty: bool = False,
) -> int:
    """Validate a public text field without first allocating an oversized copy."""
    if not isinstance(value, str) or (not allow_empty and not value):
        raise AuthoritativeResultError(f"authoritative result {label} is invalid")
    # Every Unicode code point occupies at least one UTF-8 byte.  This cheap
    # character check prevents encode() itself from duplicating a huge input.
    if len(value) > maximum:
        raise AuthoritativeResultError(
            f"authoritative result {label} exceeds its byte bound"
        )
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise AuthoritativeResultError(
            f"authoritative result {label} is invalid"
        ) from exc
    if size > maximum:
        raise AuthoritativeResultError(
            f"authoritative result {label} exceeds its byte bound"
        )
    return size


def _validate_json_tree(
    value: Any,
    *,
    label: str,
    max_string_bytes: int,
) -> None:
    """Bound JSON shape before canonicalization allocates a second full tree."""
    stack: list[tuple[Any, int]] = [(value, 0)]
    nodes = 0
    while stack:
        current, depth = stack.pop()
        nodes += 1
        if nodes > MAX_JSON_NODES or depth > MAX_JSON_DEPTH:
            raise AuthoritativeResultError(
                f"authoritative result {label} exceeds its structural bound"
            )
        if current is None or isinstance(current, bool):
            continue
        if isinstance(current, str):
            _bounded_utf8(
                current,
                label=f"{label} string",
                maximum=max_string_bytes,
                allow_empty=True,
            )
            continue
        if isinstance(current, int):
            if current.bit_length() > MAX_JSON_INTEGER_BITS:
                raise AuthoritativeResultError(
                    f"authoritative result {label} integer exceeds its bound"
                )
            continue
        if isinstance(current, float):
            if not math.isfinite(current):
                raise AuthoritativeResultError(
                    f"authoritative result {label} number is invalid"
                )
            continue
        if isinstance(current, dict):
            if len(current) > MAX_JSON_NODES - nodes - len(stack):
                raise AuthoritativeResultError(
                    f"authoritative result {label} exceeds its structural bound"
                )
            for key, child in current.items():
                _bounded_utf8(
                    key,
                    label=f"{label} key",
                    maximum=MAX_JSON_KEY_BYTES,
                    allow_empty=True,
                )
                stack.append((child, depth + 1))
            continue
        if isinstance(current, (list, tuple)):
            if len(current) > MAX_JSON_NODES - nodes - len(stack):
                raise AuthoritativeResultError(
                    f"authoritative result {label} exceeds its structural bound"
                )
            stack.extend((child, depth + 1) for child in current)
            continue
        raise AuthoritativeResultError(
            f"authoritative result {label} contains a non-JSON value"
        )


def _bounded_canonical_json(
    value: Any,
    *,
    label: str,
    maximum: int,
) -> str:
    _validate_json_tree(value, label=label, max_string_bytes=maximum)
    try:
        rendered = _canonical_json(value)
    except (RecursionError, TypeError, ValueError) as exc:
        raise AuthoritativeResultError(
            f"authoritative result {label} is not canonicalizable"
        ) from exc
    if len(rendered) > maximum:
        raise AuthoritativeResultError(
            f"authoritative result {label} exceeds its byte bound"
        )
    try:
        encoded_size = len(rendered.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise AuthoritativeResultError(
            f"authoritative result {label} is invalid"
        ) from exc
    if encoded_size > maximum:
        raise AuthoritativeResultError(
            f"authoritative result {label} exceeds its byte bound"
        )
    return rendered


def _reject_private_asr_manifest_fields(value: Any) -> None:
    """Keep decoder candidates and decision traces out of public artifacts."""
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            if _PRIVATE_ASR_MANIFEST_FIELDS.intersection(current):
                raise AuthoritativeResultError(
                    "authoritative manifest contains private ASR provenance"
                )
            stack.extend(current.values())
        elif isinstance(current, (list, tuple)):
            stack.extend(current)


_RESULT_DIRECTIONS = frozenset({"ko-en", "en-ko", "zh-en", "zh-ko"})


def _validate_lookup_inputs(
    *,
    session_id: object,
    job_id: object,
    source_text: object,
    direction: object,
) -> None:
    _bounded_utf8(session_id, label="session identity", maximum=MAX_SESSION_ID_BYTES)
    _bounded_utf8(job_id, label="job identity", maximum=MAX_JOB_ID_BYTES)
    _bounded_utf8(source_text, label="source text", maximum=MAX_SOURCE_TEXT_BYTES)
    if not isinstance(direction, str) or direction not in _RESULT_DIRECTIONS:
        raise AuthoritativeResultError("authoritative result direction is invalid")


def _validate_counter(value: object) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > MAX_COUNTER_VALUE
    ):
        raise AuthoritativeResultError(
            "authoritative result counter baseline is invalid"
        )


def _validate_event_identity(
    *,
    event: object,
    result_bundle_sha256: object,
    manifest_sha256: object,
) -> None:
    if (
        not isinstance(event, str)
        or event not in {"authoritative_transcript", "authoritative_result"}
        or not isinstance(result_bundle_sha256, str)
        or not _SHA256_RE.fullmatch(result_bundle_sha256)
        or (
            event == "authoritative_result"
            and (
                not isinstance(manifest_sha256, str)
                or not _SHA256_RE.fullmatch(manifest_sha256)
            )
        )
        or (event == "authoritative_transcript" and manifest_sha256 is not None)
    ):
        raise AuthoritativeResultError("authoritative result event identity is invalid")


@dataclass(frozen=True)
class _SessionAnchor:
    directory: Path
    descriptor: int
    identity: tuple[int, int]
    pathname_mutation_guarded: bool = False

    def validate(self) -> None:
        _assert_path_identity(self.directory, self.identity, "session")

    def open(self, name: str, flags: int, mode: int = 0o600) -> int:
        if not name or Path(name).name != name:
            raise AuthoritativeResultError(
                "authoritative result anchored filename is invalid"
            )
        self.validate()
        supports_anchored_open = os.open in os.supports_dir_fd
        if not supports_anchored_open and not self.pathname_mutation_guarded:
            raise AuthoritativeResultError(
                "authoritative anchored child open is unavailable"
            )
        kwargs: dict[str, Any] = (
            {"dir_fd": self.descriptor} if supports_anchored_open else {}
        )
        # Projection offsets and digests describe raw bytes, including LF.
        flags |= getattr(os, "O_BINARY", 0)
        try:
            if _WINDOWS and flags & os.O_CREAT:
                # ``mode`` does nothing here: create with an owner-only DACL.
                from windows_session_output import create_private_file

                if not create_private_file(self.directory / name) and flags & os.O_EXCL:
                    raise FileExistsError(errno.EEXIST, "file exists", name)
                flags &= ~(os.O_CREAT | os.O_EXCL)
            descriptor = os.open(
                name if kwargs else self.directory / name, flags, mode, **kwargs
            )
        except (FileExistsError, FileNotFoundError):
            raise
        except OSError as exc:
            raise AuthoritativeResultError(
                f"authoritative anchored file cannot be opened: {name}"
            ) from exc
        try:
            self.validate()
        except BaseException:
            os.close(descriptor)
            raise
        return descriptor


@contextlib.contextmanager
def _anchored_session(directory: Path, session_id: str):
    expected_identity = _validate_session_directory(directory, session_id)
    descriptor, identity, guarded = _open_session_anchor(
        directory, expected_identity=expected_identity
    )
    anchor = _SessionAnchor(directory, descriptor, identity, guarded)
    try:
        anchor.validate()
        yield anchor
        anchor.validate()
    finally:
        os.close(descriptor)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _translation_precommit_name(session_id: str, job_id: str) -> str:
    identity = _canonical_json({"job_id": job_id, "session_id": session_id})
    return f"{TRANSLATION_PRECOMMIT_PREFIX}{_sha256(identity.encode('utf-8'))}.json"


def _translation_precommit_attempt(
    *,
    utterance_id: str,
    source_text: str,
    direction: str,
) -> str:
    identity = _canonical_json(
        {
            "direction": direction,
            "source_text": source_text,
            "utterance_id": utterance_id,
        }
    )
    return _sha256(identity.encode("utf-8"))


def _validated_translation_precommit(
    value: Any,
    *,
    session_id: str,
    job_id: str,
    utterance_id: str,
    source_text: str,
    direction: str,
) -> dict[str, str | int]:
    """Validate the exact bounded retry input selected before result commit."""
    if not isinstance(value, dict) or set(value) != {
        "schema_version",
        "session_id",
        "job_id",
        "utterance_id",
        "source_text",
        "source_sha256",
        "direction",
        "translation",
        "translation_sha256",
        "speaker",
        "language",
        "wall_ts",
        "attempt_sha256",
    }:
        raise AuthoritativeResultError(
            "authoritative translation precommit fields are invalid"
        )
    translation = value.get("translation")
    speaker = value.get("speaker")
    language = value.get("language")
    wall_ts = value.get("wall_ts")
    _bounded_utf8(translation, label="translation", maximum=MAX_TRANSLATION_BYTES)
    _bounded_utf8(speaker, label="speaker", maximum=MAX_SPEAKER_BYTES)
    _bounded_utf8(language, label="language", maximum=MAX_LANGUAGE_BYTES)
    _bounded_utf8(
        wall_ts,
        label="wall timestamp",
        maximum=MAX_WALL_TS_BYTES,
        allow_empty=True,
    )
    expected_attempt = _translation_precommit_attempt(
        utterance_id=utterance_id,
        source_text=source_text,
        direction=direction,
    )
    if (
        type(value.get("schema_version")) is not int
        or value.get("schema_version") != TRANSLATION_PRECOMMIT_SCHEMA_VERSION
        or value.get("session_id") != session_id
        or value.get("job_id") != job_id
        or value.get("utterance_id") != utterance_id
        or value.get("source_text") != source_text
        or value.get("source_sha256") != _sha256(source_text.encode("utf-8"))
        or value.get("direction") != direction
        or value.get("translation_sha256")
        != _sha256(str(translation).encode("utf-8"))
        or value.get("attempt_sha256") != expected_attempt
    ):
        raise AuthoritativeResultError(
            "authoritative translation precommit identity conflicts"
        )
    return value


def _others_can_access(metadata: os.stat_result, descriptor: int) -> bool:
    if not _WINDOWS:
        return bool(metadata.st_mode & 0o077)
    from windows_session_output import require_private

    try:
        require_private(descriptor)
    except OSError:
        return True
    return False


def _read_translation_precommit_file(
    anchor: _SessionAnchor,
    name: str,
    *,
    session_id: str,
    job_id: str,
    utterance_id: str,
    source_text: str,
    direction: str,
) -> dict[str, str | int] | None:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = anchor.open(name, flags)
    except FileNotFoundError:
        return None
    except AuthoritativeResultError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            return None
        raise
    path = anchor.directory / name
    try:
        metadata = os.fstat(descriptor)
        identity = _identity(metadata)
        size = int(metadata.st_size)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or _others_can_access(metadata, descriptor)
            or size <= 0
            or size > MAX_TRANSLATION_PRECOMMIT_BYTES
        ):
            raise AuthoritativeResultError(
                "authoritative translation precommit file is unsafe"
            )
        _assert_private_file_identity(path, descriptor, identity, "translation precommit")
        payload = bytearray()
        while len(payload) < size:
            chunk = os.read(descriptor, min(64 * 1024, size - len(payload)))
            if not chunk:
                raise AuthoritativeResultError(
                    "authoritative translation precommit is truncated"
                )
            payload.extend(chunk)
        if os.read(descriptor, 1):
            raise AuthoritativeResultError(
                "authoritative translation precommit changed during read"
            )
        _assert_private_file_identity(path, descriptor, identity, "translation precommit")
        anchor.validate()
        try:
            value = json.loads(bytes(payload).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AuthoritativeResultError(
                "authoritative translation precommit is invalid"
            ) from exc
        validated = _validated_translation_precommit(
            value,
            session_id=session_id,
            job_id=job_id,
            utterance_id=utterance_id,
            source_text=source_text,
            direction=direction,
        )
        expected = (_canonical_json(validated) + "\n").encode("utf-8")
        if bytes(payload) != expected:
            raise AuthoritativeResultError(
                "authoritative translation precommit is not canonical"
            )
        return validated
    except OSError as exc:
        raise AuthoritativeResultError(
            "authoritative translation precommit cannot be read"
        ) from exc
    finally:
        os.close(descriptor)


def _replace_anchored(anchor: _SessionAnchor, source: str, destination: str) -> None:
    anchor.validate()
    # ``os.replace`` shares rename(2)'s dir-fd implementation but CPython
    # advertises the capability under ``os.rename`` in ``supports_dir_fd``.
    if os.rename in os.supports_dir_fd:
        os.replace(
            source,
            destination,
            src_dir_fd=anchor.descriptor,
            dst_dir_fd=anchor.descriptor,
        )
    elif anchor.pathname_mutation_guarded:  # pragma: no cover - native Windows
        os.replace(anchor.directory / source, anchor.directory / destination)
    else:  # pragma: no cover - supported POSIX builds expose dir_fd replace
        raise AuthoritativeResultError(
            "authoritative translation precommit replace is unavailable"
        )
    anchor.validate()


def _unlink_anchored(anchor: _SessionAnchor, name: str) -> None:
    anchor.validate()
    if os.unlink in os.supports_dir_fd:
        os.unlink(name, dir_fd=anchor.descriptor)
    elif anchor.pathname_mutation_guarded:  # pragma: no cover - native Windows
        os.unlink(anchor.directory / name)
    else:  # pragma: no cover - supported POSIX builds expose dir_fd unlink
        raise AuthoritativeResultError(
            "authoritative translation precommit cleanup is unavailable"
        )
    anchor.validate()


@contextlib.contextmanager
def _translation_precommit_lock(
    anchor: _SessionAnchor,
    *,
    timeout_sec: float = 5.0,
):
    """Serialize receipts using a lock opened only through the session dirfd."""
    timeout = max(0.0, float(timeout_sec))
    deadline = time.monotonic() + timeout
    with _TRANSLATION_PRECOMMIT_LOCKS_GUARD:
        registered = _TRANSLATION_PRECOMMIT_LOCKS.get(anchor.identity)
        if registered is None:
            thread_lock = threading.Lock()
            references = 1
        else:
            thread_lock, references = registered
            references += 1
        _TRANSLATION_PRECOMMIT_LOCKS[anchor.identity] = (
            thread_lock,
            references,
        )

    def release_registry_reference() -> None:
        with _TRANSLATION_PRECOMMIT_LOCKS_GUARD:
            current = _TRANSLATION_PRECOMMIT_LOCKS.get(anchor.identity)
            if current is None or current[0] is not thread_lock:
                raise AuthoritativeResultError(
                    "authoritative translation precommit lock registry changed"
                )
            if current[1] == 1:
                del _TRANSLATION_PRECOMMIT_LOCKS[anchor.identity]
            else:
                _TRANSLATION_PRECOMMIT_LOCKS[anchor.identity] = (
                    thread_lock,
                    current[1] - 1,
                )

    acquired_thread = (
        thread_lock.acquire(blocking=False)
        if timeout == 0.0
        else thread_lock.acquire(timeout=timeout)
    )
    if not acquired_thread:
        try:
            raise AuthoritativeResultError(
                "authoritative translation precommit lock timed out"
            )
        finally:
            release_registry_reference()

    descriptor: int | None = None
    acquired_process = False
    try:
        flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        lock_name = f"{TRANSLATION_PRECOMMIT_LOCK}.lock"
        try:
            # Do not let two O_CREAT opens race on Darwin's dirfd path. One
            # process publishes the private inode atomically; every loser
            # reopens that exact anchored name without creation authority.
            descriptor = anchor.open(
                lock_name,
                flags | os.O_CREAT | os.O_EXCL,
                0o600,
            )
        except FileExistsError:
            descriptor = anchor.open(lock_name, flags)
        metadata = os.fstat(descriptor)
        identity = _identity(metadata)
        path = anchor.directory / lock_name
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or _others_can_access(metadata, descriptor)
        ):
            raise AuthoritativeResultError(
                "authoritative translation precommit lock is unsafe"
            )
        _assert_private_file_identity(path, descriptor, identity, "precommit lock")
        if _msvcrt is not None and _fcntl is None:  # pragma: no cover - Windows
            if metadata.st_size == 0:
                os.write(descriptor, b"\0")
                os.fsync(descriptor)
        last_contention: OSError | None = None
        while True:
            try:
                if _fcntl is not None:
                    _fcntl.flock(descriptor, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                elif _msvcrt is not None:  # pragma: no cover - Windows
                    os.lseek(descriptor, 0, os.SEEK_SET)
                    _msvcrt.locking(descriptor, _msvcrt.LK_NBLCK, 1)
                else:  # pragma: no cover - supported targets are POSIX/Windows
                    raise AuthoritativeResultError(
                        "authoritative translation precommit process lock unavailable"
                    )
                acquired_process = True
                break
            except InterruptedError:
                pass
            except BlockingIOError as exc:
                last_contention = exc
            except OSError as exc:
                if _fcntl is not None and exc.errno not in (
                    errno.EACCES,
                    errno.EAGAIN,
                ):
                    raise AuthoritativeResultError(
                        "authoritative translation precommit process lock failed"
                    ) from exc
                last_contention = exc
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                error = AuthoritativeResultError(
                    "authoritative translation precommit lock timed out"
                )
                if last_contention is None:
                    raise error
                raise error from last_contention
            _TRANSLATION_PRECOMMIT_POLL.wait(min(0.01, remaining))
        anchor.validate()
        _assert_private_file_identity(path, descriptor, identity, "precommit lock")
        yield
        anchor.validate()
        _assert_private_file_identity(path, descriptor, identity, "precommit lock")
    except OSError as exc:
        raise AuthoritativeResultError(
            "authoritative translation precommit lock is unavailable"
        ) from exc
    finally:
        if descriptor is not None:
            try:
                if acquired_process:
                    if _fcntl is not None:
                        _fcntl.flock(descriptor, _fcntl.LOCK_UN)
                    elif _msvcrt is not None:  # pragma: no cover - Windows
                        os.lseek(descriptor, 0, os.SEEK_SET)
                        _msvcrt.locking(descriptor, _msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            finally:
                os.close(descriptor)
        thread_lock.release()
        release_registry_reference()
def _enforce_translation_precommit_storage_bound(
    anchor: _SessionAnchor,
    *,
    additional_files: int = 0,
    additional_bytes: int = 0,
) -> None:
    """Bound private retry content independently of meeting/journal length."""
    anchor.validate()
    count = 0
    total = 0
    target: int | Path = (
        anchor.descriptor if os.scandir in os.supports_fd else anchor.directory
    )
    try:
        with os.scandir(target) as entries:
            for entry in entries:
                if _TRANSLATION_PRECOMMIT_NAME_RE.fullmatch(entry.name) is None:
                    continue
                if _WINDOWS:
                    # DirEntry.stat reports no link count or DACL on Windows.
                    path = anchor.directory / entry.name
                    metadata = os.lstat(path)
                    descriptor = os.open(path, os.O_RDONLY)
                    try:
                        exposed = _others_can_access(metadata, descriptor)
                    finally:
                        os.close(descriptor)
                else:
                    metadata = entry.stat(follow_symlinks=False)
                    exposed = bool(metadata.st_mode & 0o077)
                if (
                    not stat.S_ISREG(metadata.st_mode)
                    or metadata.st_nlink != 1
                    or exposed
                ):
                    raise AuthoritativeResultError(
                        "authoritative translation precommit inventory is unsafe"
                    )
                count += 1
                total += int(metadata.st_size)
        count += additional_files
        total += additional_bytes
        if (
            count > MAX_TRANSLATION_PRECOMMIT_FILES
            or total > MAX_TRANSLATION_PRECOMMIT_TOTAL_BYTES
        ):
            raise AuthoritativeResultError(
                "authoritative translation precommit storage bound exceeded"
            )
    except AuthoritativeResultError:
        raise
    except OSError as exc:
        raise AuthoritativeResultError(
            "authoritative translation precommit inventory is unavailable"
        ) from exc
    anchor.validate()


def load_translation_precommit(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    job_id: str,
    utterance_id: str,
    source_text: str,
    direction: str,
) -> dict[str, str | int] | None:
    """Load exact retry bytes, promoting a complete crash-left temp atomically."""
    _validate_lookup_inputs(
        session_id=session_id,
        job_id=job_id,
        source_text=source_text,
        direction=direction,
    )
    _bounded_utf8(
        utterance_id,
        label="utterance identity",
        maximum=MAX_UTTERANCE_ID_BYTES,
    )
    session = Path(directory)
    name = _translation_precommit_name(session_id, job_id)
    temporary = name + ".tmp"
    with _anchored_session(session, session_id) as anchor:
        with _translation_precommit_lock(anchor):
            anchor.validate()
            _enforce_translation_precommit_storage_bound(anchor)
            selected = _read_translation_precommit_file(
                anchor,
                name,
                session_id=session_id,
                job_id=job_id,
                utterance_id=utterance_id,
                source_text=source_text,
                direction=direction,
            )
            if selected is not None:
                return selected
            staged = _read_translation_precommit_file(
                anchor,
                temporary,
                session_id=session_id,
                job_id=job_id,
                utterance_id=utterance_id,
                source_text=source_text,
                direction=direction,
            )
            if staged is None:
                return None
            # A killed writer may have completed and synchronized the temp but
            # died before rename. Re-publish those exact validated bytes; a
            # partial/corrupt temp fails closed above and is never discarded.
            _replace_anchored(anchor, temporary, name)
            _fsync_directory(session, anchor=anchor)
            return _read_translation_precommit_file(
                anchor,
                name,
                session_id=session_id,
                job_id=job_id,
                utterance_id=utterance_id,
                source_text=source_text,
                direction=direction,
            )


def freeze_translation_precommit(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    job_id: str,
    utterance_id: str,
    source_text: str,
    direction: str,
    translation: str,
    speaker: str,
    language: str,
    wall_ts: str | None = None,
) -> dict[str, str | int]:
    """Durably select exact completed MT bytes before result DB mutation."""
    _validate_lookup_inputs(
        session_id=session_id,
        job_id=job_id,
        source_text=source_text,
        direction=direction,
    )
    _bounded_utf8(
        utterance_id,
        label="utterance identity",
        maximum=MAX_UTTERANCE_ID_BYTES,
    )
    _bounded_utf8(translation, label="translation", maximum=MAX_TRANSLATION_BYTES)
    _bounded_utf8(speaker, label="speaker", maximum=MAX_SPEAKER_BYTES)
    _bounded_utf8(language, label="language", maximum=MAX_LANGUAGE_BYTES)
    stable_ts = wall_ts or time.strftime("%H:%M:%S")
    _bounded_utf8(
        stable_ts,
        label="wall timestamp",
        maximum=MAX_WALL_TS_BYTES,
        allow_empty=True,
    )
    session = Path(directory)
    existing = load_translation_precommit(
        session,
        session_id=session_id,
        job_id=job_id,
        utterance_id=utterance_id,
        source_text=source_text,
        direction=direction,
    )
    if existing is not None:
        # First durable target wins. A concurrent/retried model sample cannot
        # replace it and the caller must continue with these returned bytes.
        return existing
    record: dict[str, str | int] = {
        "schema_version": TRANSLATION_PRECOMMIT_SCHEMA_VERSION,
        "session_id": session_id,
        "job_id": job_id,
        "utterance_id": utterance_id,
        "source_text": source_text,
        "source_sha256": _sha256(source_text.encode("utf-8")),
        "direction": direction,
        "translation": translation,
        "translation_sha256": _sha256(translation.encode("utf-8")),
        "speaker": speaker,
        "language": language,
        "wall_ts": stable_ts,
        "attempt_sha256": _translation_precommit_attempt(
            utterance_id=utterance_id,
            source_text=source_text,
            direction=direction,
        ),
    }
    body = (_canonical_json(record) + "\n").encode("utf-8")
    if len(body) > MAX_TRANSLATION_PRECOMMIT_BYTES:
        raise AuthoritativeResultError(
            "authoritative translation precommit exceeds its byte bound"
        )
    name = _translation_precommit_name(session_id, job_id)
    temporary = name + ".tmp"
    with _anchored_session(session, session_id) as anchor:
        with _translation_precommit_lock(anchor):
            anchor.validate()
            _enforce_translation_precommit_storage_bound(
                anchor,
                additional_files=1,
                additional_bytes=len(body),
            )
            selected = _read_translation_precommit_file(
                anchor,
                name,
                session_id=session_id,
                job_id=job_id,
                utterance_id=utterance_id,
                source_text=source_text,
                direction=direction,
            )
            if selected is not None:
                return selected
            staged = _read_translation_precommit_file(
                anchor,
                temporary,
                session_id=session_id,
                job_id=job_id,
                utterance_id=utterance_id,
                source_text=source_text,
                direction=direction,
            )
            if staged is None:
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(
                    os, "O_CLOEXEC", 0
                )
                if hasattr(os, "O_NOFOLLOW"):
                    flags |= os.O_NOFOLLOW
                try:
                    descriptor = anchor.open(temporary, flags, 0o600)
                    try:
                        view = memoryview(body)
                        while view:
                            written = os.write(descriptor, view)
                            if written <= 0:
                                raise OSError("precommit write made no progress")
                            view = view[written:]
                        os.fsync(descriptor)
                    finally:
                        os.close(descriptor)
                except (OSError, AuthoritativeResultError) as exc:
                    raise AuthoritativeResultError(
                        "authoritative translation precommit cannot be written"
                    ) from exc
                staged = _read_translation_precommit_file(
                    anchor,
                    temporary,
                    session_id=session_id,
                    job_id=job_id,
                    utterance_id=utterance_id,
                    source_text=source_text,
                    direction=direction,
                )
            _replace_anchored(anchor, temporary, name)
            _fsync_directory(session, anchor=anchor)
            selected = _read_translation_precommit_file(
                anchor,
                name,
                session_id=session_id,
                job_id=job_id,
                utterance_id=utterance_id,
                source_text=source_text,
                direction=direction,
            )
            if selected is None:
                raise AuthoritativeResultError(
                    "authoritative translation precommit disappeared"
                )
            return selected


def discard_translation_precommit(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    job_id: str,
    utterance_id: str,
    source_text: str,
    direction: str,
    result: dict[str, Any],
    delivery: dict[str, Any],
) -> bool:
    """Remove retry bytes only after exact result and terminal outbox proof."""
    selected = load_translation_precommit(
        directory,
        session_id=session_id,
        job_id=job_id,
        utterance_id=utterance_id,
        source_text=source_text,
        direction=direction,
    )
    if selected is None:
        return False
    if (
        result.get("session_id") != session_id
        or result.get("job_id") != job_id
        or result.get("utterance_id") != utterance_id
        or result.get("source_text") != source_text
        or result.get("direction") != direction
        or result.get("translation") != selected.get("translation")
    ):
        raise AuthoritativeResultError(
            "authoritative translation precommit result proof conflicts"
        )
    try:
        import terminal_delivery

        payload = terminal_delivery.verify_translation_delivery(directory, row=delivery)
    except Exception as exc:
        raise AuthoritativeResultError(
            "authoritative translation precommit delivery proof is unavailable"
        ) from exc
    if (
        payload.get("session_id") != session_id
        or payload.get("job_id") != job_id
        or payload.get("text") != source_text
        or payload.get("direction") != direction
        or payload.get("translation") != selected.get("translation")
        or delivery.get("result_bundle_sha256") != result.get("bundle_sha256")
        or delivery.get("manifest_sha256") != result.get("manifest_sha256")
    ):
        raise AuthoritativeResultError(
            "authoritative translation precommit delivery proof conflicts"
        )
    session = Path(directory)
    name = _translation_precommit_name(session_id, job_id)
    with _anchored_session(session, session_id) as anchor:
        with _translation_precommit_lock(anchor):
            anchor.validate()
            current = _read_translation_precommit_file(
                anchor,
                name,
                session_id=session_id,
                job_id=job_id,
                utterance_id=utterance_id,
                source_text=source_text,
                direction=direction,
            )
            if current is None:
                return False
            if current != selected:
                raise AuthoritativeResultError(
                    "authoritative translation precommit changed before cleanup"
                )
            _unlink_anchored(anchor, name)
            _fsync_directory(session, anchor=anchor)
            return True


def _db_path(directory: str | os.PathLike[str]) -> Path:
    return Path(directory) / DB_NAME


def _validate_session_directory(
    directory: Path,
    session_id: str,
) -> tuple[int, int]:
    if not session_id or directory.name != session_id:
        raise AuthoritativeResultError(
            "authoritative result session identity is invalid"
        )
    try:
        metadata = directory.lstat()
    except OSError as exc:
        raise AuthoritativeResultError(
            "authoritative result session is unavailable"
        ) from exc
    # Windows directory junctions and other name-surrogate reparse points are
    # not guaranteed to report true from ``Path.is_symlink()``. They are still
    # aliases, so child opens underneath them cannot establish session-local
    # authority. ``st_reparse_tag`` is absent on POSIX and defaults to zero.
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or directory.is_symlink()
        or int(getattr(metadata, "st_reparse_tag", 0) or 0) != 0
    ):
        raise AuthoritativeResultError(
            "authoritative result session is not a real directory"
        )
    return _identity(metadata)


def _identity(metadata: os.stat_result) -> tuple[int, int]:
    device, inode = int(metadata.st_dev), int(metadata.st_ino)
    if _WINDOWS:  # 64-bit unsigned there; SQLite holds only signed values
        device, inode = device & (2**63 - 1), inode & (2**63 - 1)
    return device, inode


def _open_windows_directory_descriptor(directory: Path) -> int:
    """Open a Win32 directory handle and transfer ownership to a Python fd."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel32.CreateFileW(
        str(directory),
        0x80000000,
        0x00000003,
        None,
        3,
        0x02000000 | 0x80000000,
        None,
    )
    invalid = wintypes.HANDLE(-1).value
    if handle == invalid:
        raise OSError(
            ctypes.get_last_error(),
            "could not open authoritative session directory",
        )
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY)
    except BaseException:
        kernel32.CloseHandle(handle)
        raise
    return descriptor


def _open_session_anchor(
    directory: Path,
    *,
    expected_identity: tuple[int, int] | None = None,
) -> tuple[int, tuple[int, int], bool]:
    """Hold the validated session inode while SQLite resolves its DB path.

    Session directories are private application-owned directories. Holding an
    ``O_NOFOLLOW`` directory descriptor and checking its identity again after
    SQLite opens the database detects a rename/symlink path swap at this
    security boundary instead of silently committing into another session.
    """
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    pathname_mutation_guarded = False
    try:
        try:
            descriptor = os.open(directory, flags)
        except OSError:
            if not _WINDOWS:
                raise
            descriptor = _open_windows_directory_descriptor(directory)
            # CreateFileW omitted FILE_SHARE_DELETE, so a native Win32 handle
            # prevents the directory name from being renamed or replaced for
            # this descriptor's lifetime. A simulated fallback on another OS
            # has no such kernel guarantee and must keep pathname opens off.
            pathname_mutation_guarded = os.name == "nt"
        metadata = os.fstat(descriptor)
    except OSError as exc:
        raise AuthoritativeResultError(
            "authoritative result session cannot be anchored"
        ) from exc
    if not stat.S_ISDIR(metadata.st_mode):
        os.close(descriptor)
        raise AuthoritativeResultError(
            "authoritative result session anchor is not a directory"
        )
    identity = _identity(metadata)
    if expected_identity is not None and identity != expected_identity:
        os.close(descriptor)
        raise AuthoritativeResultError(
            "authoritative result session identity changed before anchor"
        )
    return descriptor, identity, pathname_mutation_guarded


def _open_database_anchor(
    path: Path,
    *,
    anchor: _SessionAnchor | None = None,
) -> tuple[int, tuple[int, int], bool]:
    """Open/create the private DB without following a final-component link."""
    if anchor is not None:
        anchor.validate()
    flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    created = False
    try:
        try:
            descriptor = (
                anchor.open(path.name, flags | os.O_CREAT | os.O_EXCL)
                if anchor is not None
                else os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o600)
            )
            created = True
        except FileExistsError:
            descriptor = (
                anchor.open(path.name, flags)
                if anchor is not None
                else os.open(path, flags)
            )
        metadata = os.fstat(descriptor)
    except (OSError, AuthoritativeResultError) as exc:
        raise AuthoritativeResultError(
            "authoritative result database cannot be anchored"
        ) from exc
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        os.close(descriptor)
        raise AuthoritativeResultError(
            "authoritative result database is not a private file"
        )
    return descriptor, _identity(metadata), created


def _assert_path_identity(path: Path, expected: tuple[int, int], label: str) -> None:
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise AuthoritativeResultError(
            f"authoritative result {label} identity disappeared"
        ) from exc
    if _identity(metadata) != expected:
        raise AuthoritativeResultError(
            f"authoritative result {label} identity changed during open"
        )


def _assert_private_file_identity(
    path: Path,
    descriptor: int,
    expected: tuple[int, int],
    label: str,
) -> None:
    """Bind a live descriptor to a regular, single-link pathname.

    POSIX does not offer a lock that prevents another same-credential process
    from linking an open file between syscalls.  We therefore check both views
    before and after every SQLite operation/commit boundary and fail closed on
    every persistent link or replacement visible at one of those boundaries.
    """
    try:
        descriptor_metadata = os.fstat(descriptor)
        path_metadata = path.lstat()
    except OSError as exc:
        raise AuthoritativeResultError(
            f"authoritative result {label} identity disappeared"
        ) from exc
    if (
        not stat.S_ISREG(descriptor_metadata.st_mode)
        or not stat.S_ISREG(path_metadata.st_mode)
        or int(getattr(path_metadata, "st_reparse_tag", 0) or 0) != 0
        or descriptor_metadata.st_nlink != 1
        or path_metadata.st_nlink != 1
        or _identity(descriptor_metadata) != expected
        or _identity(path_metadata) != expected
    ):
        raise AuthoritativeResultError(
            f"authoritative result {label} is not the private anchored file"
        )


def _assert_private_path_identity(
    path: Path,
    expected: tuple[int, int],
    label: str,
) -> None:
    """Prove a pathname still names one private regular file."""
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise AuthoritativeResultError(
            f"authoritative result {label} identity disappeared"
        ) from exc
    if (
        not stat.S_ISREG(metadata.st_mode)
        or int(getattr(metadata, "st_reparse_tag", 0) or 0) != 0
        or metadata.st_nlink != 1
        or _identity(metadata) != expected
    ):
        raise AuthoritativeResultError(
            f"authoritative result {label} is not the private anchored file"
        )


class _AnchoredConnection:
    """SQLite connection whose lifetime pins the exact session directory."""

    def __init__(
        self,
        raw: sqlite3.Connection,
        anchor: _SessionAnchor,
        *,
        owns_anchor: bool,
        database_path: Path,
        database_descriptor: int,
        database_identity: tuple[int, int],
        owns_database: bool,
    ):
        self.raw = raw
        self.anchor = anchor
        self.owns_anchor = owns_anchor
        self.database_path = database_path
        self.database_descriptor = database_descriptor
        self.database_identity = database_identity
        self.owns_database = owns_database
        self._bound_files: dict[Path, tuple[tuple[int, int], str]] = {}

    def validate(self) -> None:
        self.anchor.validate()
        _assert_private_file_identity(
            self.database_path,
            self.database_descriptor,
            self.database_identity,
            "database",
        )
        for path, (identity, label) in self._bound_files.items():
            _assert_private_path_identity(path, identity, label)

    def bind_private_file(
        self,
        path: Path,
        identity: tuple[int, int],
        label: str,
    ) -> None:
        existing = self._bound_files.get(path)
        if existing is not None and existing[0] != identity:
            raise AuthoritativeResultError(
                f"authoritative result {label} identity changed"
            )
        self._bound_files[path] = (identity, label)
        self.validate()

    def execute(self, *args, **kwargs):
        self.validate()
        try:
            result = self.raw.execute(*args, **kwargs)
        except BaseException:
            self.validate()
            raise
        self.validate()
        return result

    def executemany(self, *args, **kwargs):
        self.validate()
        try:
            result = self.raw.executemany(*args, **kwargs)
        except BaseException:
            self.validate()
            raise
        self.validate()
        return result

    def close(self) -> None:
        try:
            self.validate()
        finally:
            try:
                self.raw.close()
            finally:
                if self.owns_database:
                    os.close(self.database_descriptor)
                    self.owns_database = False
                if self.owns_anchor:
                    os.close(self.anchor.descriptor)
                    self.owns_anchor = False


def _connection_anchor(conn: Any) -> _SessionAnchor:
    current = conn
    for _ in range(4):
        anchor = getattr(current, "anchor", None)
        if isinstance(anchor, _SessionAnchor):
            return anchor
        current = getattr(current, "raw", None)
        if current is None:
            break
    raise AuthoritativeResultError("authoritative result session anchor is unavailable")


def _bind_connection_file(
    conn: Any,
    path: Path,
    identity: tuple[int, int],
    label: str,
) -> None:
    current = conn
    for _ in range(4):
        if isinstance(current, _AnchoredConnection):
            current.bind_private_file(path, identity, label)
            return
        current = getattr(current, "raw", None)
        if current is None:
            break
    _assert_private_path_identity(path, identity, label)


@contextlib.contextmanager
def _sqlite_read_snapshot(conn: Any, name: str):
    """Keep a metadata preflight and its bounded row load on one DB view.

    A savepoint is deliberately used instead of ``BEGIN`` so the primitive is
    safe both inside the write transactions used by result commits and at the
    post-commit read sites.  Outside a transaction the first SELECT establishes
    a read snapshot which remains pinned until RELEASE; inside one, the caller's
    stronger snapshot remains authoritative.
    """
    savepoint = f"malbit_{name}_snapshot"
    conn.execute(f"SAVEPOINT {savepoint}")
    try:
        yield
    except BaseException:
        # Preserve the original integrity failure.  Closing the owning
        # connection remains the final rollback if SQLite itself cannot clean
        # up a damaged transaction.
        with contextlib.suppress(sqlite3.Error, AuthoritativeResultError):
            conn.execute(f"ROLLBACK TO {savepoint}")
        with contextlib.suppress(sqlite3.Error, AuthoritativeResultError):
            conn.execute(f"RELEASE {savepoint}")
        raise
    else:
        conn.execute(f"RELEASE {savepoint}")


def _load_metadata_value(
    conn: Any,
    key: str,
    *,
    maximum: int,
) -> str | None:
    """Load one metadata scalar only after a no-copy storage preflight."""
    with _sqlite_read_snapshot(conn, "authoritative_metadata_value"):
        metadata = conn.execute(
            "SELECT typeof(value) AS value_type,"
            "CASE WHEN typeof(value)='text' THEN octet_length(value) END "
            "AS value_bytes FROM metadata WHERE key=?",
            (key,),
        ).fetchone()
        if metadata is None:
            return None
        if metadata["value_type"] != "text":
            raise AuthoritativeResultError(
                "authoritative result metadata storage type is invalid"
            )
        length = metadata["value_bytes"]
        if not isinstance(length, int) or length < 0 or length > maximum:
            raise AuthoritativeResultError(
                "authoritative result metadata exceeds its storage bound"
            )
        row = conn.execute(
            "SELECT value FROM metadata WHERE key=?",
            (key,),
        ).fetchone()
        if row is None or not isinstance(row["value"], str):
            raise AuthoritativeResultError(
                "authoritative result metadata changed during validation"
            )
        return row["value"]


def _connect(
    directory: Path,
    *,
    session_id: str | None = None,
    anchor: _SessionAnchor | None = None,
    expected_session_identity: tuple[int, int] | None = None,
) -> Any:
    path = _db_path(directory)
    owns_session_fd = anchor is None
    if anchor is None:
        if session_id is None:
            raise AuthoritativeResultError(
                "authoritative result session identity is required"
            )
        expected_identity = _validate_session_directory(directory, session_id)
        if expected_session_identity is not None and expected_identity != expected_session_identity:
            raise AuthoritativeResultError("authoritative result session changed before verification")
        session_fd, session_identity, guarded = _open_session_anchor(
            directory, expected_identity=expected_identity
        )
    else:
        anchor.validate()
        session_fd, session_identity = anchor.descriptor, anchor.identity
        guarded = anchor.pathname_mutation_guarded
    effective_anchor = anchor or _SessionAnchor(
        directory, session_fd, session_identity, guarded
    )
    try:
        database_fd, database_identity, _created_database = _open_database_anchor(
            path, anchor=effective_anchor
        )
    except BaseException:
        if owns_session_fd:
            os.close(session_fd)
        raise
    conn: sqlite3.Connection | None = None
    guarded_connection: _AnchoredConnection | None = None
    try:
        # The descriptor-relative create above establishes the file in the
        # anchored session. Revalidate before SQLite resolves the pathname, and
        # use mode=rw so a concurrent path swap can never make sqlite3 create a
        # second database in a replacement directory.
        effective_anchor.validate()
        connection_uri = f"{path.absolute().as_uri()}?mode=rw"
        conn = sqlite3.connect(
            connection_uri, timeout=1.0, isolation_level=None, uri=True
        )
        _assert_path_identity(directory, session_identity, "session")
        _assert_private_file_identity(path, database_fd, database_identity, "database")
        conn.row_factory = sqlite3.Row
        guarded_connection = _AnchoredConnection(
            conn,
            effective_anchor,
            owns_anchor=False,
            database_path=path,
            database_descriptor=database_fd,
            database_identity=database_identity,
            owns_database=False,
        )
        guarded_connection.execute("PRAGMA synchronous=FULL")
        guarded_connection.execute("PRAGMA journal_mode=DELETE")
        guarded_connection.execute(
            "CREATE TABLE IF NOT EXISTS metadata ("
            "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        guarded_connection.execute(
            "CREATE TABLE IF NOT EXISTS results ("
            "ordinal INTEGER PRIMARY KEY AUTOINCREMENT,"
            "job_id TEXT NOT NULL UNIQUE,"
            "session_id TEXT NOT NULL,"
            "utterance_id TEXT NOT NULL,"
            "source_text TEXT NOT NULL,"
            "source_sha256 TEXT NOT NULL,"
            "direction TEXT NOT NULL,"
            "translation TEXT NOT NULL,"
            "translation_sha256 TEXT NOT NULL,"
            "wall_ts TEXT NOT NULL,"
            "transcript_offset INTEGER NOT NULL,"
            "transcript_payload BLOB NOT NULL,"
            "transcript_sha256 TEXT NOT NULL,"
            "transcript_materialized INTEGER NOT NULL DEFAULT 0,"
            "manifest_offset INTEGER,"
            "manifest_payload BLOB,"
            "manifest_sha256 TEXT,"
            "manifest_json TEXT,"
            "manifest_materialized INTEGER NOT NULL DEFAULT 0,"
            "bundle_sha256 TEXT NOT NULL)"
        )
        guarded_connection.execute(
            "CREATE TABLE IF NOT EXISTS result_events ("
            "job_id TEXT NOT NULL,"
            "event TEXT NOT NULL,"
            "scan_offset INTEGER NOT NULL,"
            "result_bundle_sha256 TEXT NOT NULL,"
            "manifest_sha256 TEXT,"
            "scan_cursor INTEGER NOT NULL,"
            "materialized INTEGER NOT NULL DEFAULT 0,"
            "event_offset INTEGER,"
            "event_length INTEGER,"
            "event_sha256 TEXT,"
            "ledger_dev INTEGER,"
            "ledger_ino INTEGER,"
            "PRIMARY KEY(job_id,event),"
            "FOREIGN KEY(job_id) REFERENCES results(job_id))"
        )
        guarded_connection.execute(
            "INSERT OR IGNORE INTO metadata(key,value) VALUES('schema_version',?)",
            (str(SCHEMA_VERSION),),
        )
        version = _load_metadata_value(guarded_connection, "schema_version", maximum=16)
        if version == "1":
            columns = {
                str(row[1])
                for row in guarded_connection.execute(
                    "PRAGMA table_info(result_events)"
                )
            }
            additions = {
                "scan_cursor": "INTEGER NOT NULL DEFAULT 0",
                "event_offset": "INTEGER",
                "event_length": "INTEGER",
                "event_sha256": "TEXT",
                "ledger_dev": "INTEGER",
                "ledger_ino": "INTEGER",
            }
            for column, declaration in additions.items():
                if column not in columns:
                    guarded_connection.execute(
                        f"ALTER TABLE result_events ADD COLUMN {column} {declaration}"
                    )
            guarded_connection.execute(
                "UPDATE result_events SET scan_cursor=scan_offset "
                "WHERE scan_cursor=0 AND scan_offset<>0"
            )
            # v1's materialized bit had no exact byte index. Re-prove it from
            # the original reservation using bounded v2 cursor pages.
            guarded_connection.execute("UPDATE result_events SET materialized=0")
            guarded_connection.execute(
                "UPDATE metadata SET value=? WHERE key='schema_version'",
                (str(SCHEMA_VERSION),),
            )
            version = _load_metadata_value(
                guarded_connection, "schema_version", maximum=16
            )
        if version != str(SCHEMA_VERSION):
            raise AuthoritativeResultError("authoritative result schema is unsupported")
        _assert_path_identity(directory, session_identity, "session")
        guarded_connection.validate()
        if not _WINDOWS:  # no fchmod there; the file is created owner-only
            try:
                os.fchmod(database_fd, 0o600)
            except OSError:
                pass
        # This marker is written only AFTER fsync(file)+fsync(parent). If a
        # prior process created the name and then died (or directory fsync
        # failed), the next connection sees the missing marker and repeats the
        # barrier. Existing, proven names do not pay a directory fsync on every
        # result.
        guarded_connection.execute("BEGIN IMMEDIATE")
        durable_name = _load_metadata_value(
            guarded_connection,
            "database_directory_entry_durable",
            maximum=1,
        )
        if durable_name is None:
            _fsync_new_file(path, descriptor=database_fd, anchor=effective_anchor)
            guarded_connection.execute(
                "INSERT INTO metadata(key,value) VALUES("
                "'database_directory_entry_durable','1')"
            )
        elif durable_name != "1":
            raise AuthoritativeResultError(
                "authoritative result database durability marker is invalid"
            )
        guarded_connection.execute("COMMIT")
        guarded_connection.validate()
        guarded_connection.owns_anchor = owns_session_fd
        guarded_connection.owns_database = True
        owns_session_fd = False
        database_fd = -1
        return guarded_connection
    except AuthoritativeResultError:
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()
        raise
    except sqlite3.Error as exc:
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()
        # A path swap can make mode=rw fail before SQLite returns a connection.
        # Preserve the more precise inode-authority failure in that case.
        effective_anchor.validate()
        raise AuthoritativeResultError(
            "authoritative result database is unavailable"
        ) from exc
    finally:
        if database_fd >= 0:
            os.close(database_fd)
        if owns_session_fd:
            os.close(session_fd)


def _bundle_digest(
    row: dict[str, Any],
    *,
    schema_version: int | None = None,
) -> str:
    if schema_version is None:
        schema_version = RESULT_BUNDLE_SCHEMA_VERSION
    authority = {
        "schema_version": schema_version,
        "session_id": row["session_id"],
        "job_id": row["job_id"],
        "utterance_id": row["utterance_id"],
        "source_sha256": row["source_sha256"],
        "direction": row["direction"],
        "translation_sha256": row["translation_sha256"],
        "wall_ts": row["wall_ts"],
        "transcript_offset": row["transcript_offset"],
        "transcript_sha256": row["transcript_sha256"],
    }
    return _sha256(_canonical_json(authority).encode("utf-8"))


def _bundle_digest_is_valid(row: dict[str, Any]) -> bool:
    observed = row.get("bundle_sha256")
    return isinstance(observed, str) and any(
        observed == _bundle_digest(row, schema_version=version)
        for version in _SUPPORTED_RESULT_BUNDLE_SCHEMA_VERSIONS
    )


_RESULT_FIELD_LIMITS: dict[str, tuple[int, bool, str]] = {
    "ordinal": (20, False, "integer"),
    "job_id": (MAX_JOB_ID_BYTES, False, "text"),
    "session_id": (MAX_SESSION_ID_BYTES, False, "text"),
    "utterance_id": (MAX_UTTERANCE_ID_BYTES, False, "text"),
    "source_text": (MAX_SOURCE_TEXT_BYTES, False, "text"),
    "source_sha256": (64, False, "text"),
    "direction": (5, False, "text"),
    "translation": (MAX_TRANSLATION_BYTES, False, "text"),
    "translation_sha256": (64, False, "text"),
    "wall_ts": (MAX_WALL_TS_BYTES, False, "text"),
    "transcript_offset": (20, False, "integer"),
    "transcript_payload": (PROJECTION_RECOVERY_MAX_BYTES, False, "blob"),
    "transcript_sha256": (64, False, "text"),
    "transcript_materialized": (1, False, "integer"),
    "manifest_offset": (20, True, "integer"),
    "manifest_payload": (PROJECTION_RECOVERY_MAX_BYTES, True, "blob"),
    "manifest_sha256": (64, True, "text"),
    "manifest_json": (PROJECTION_RECOVERY_MAX_BYTES, True, "text"),
    "manifest_materialized": (1, False, "integer"),
    "bundle_sha256": (64, False, "text"),
}


def _storage_preflight_select(
    limits: dict[str, tuple[int, bool, str]],
) -> str:
    """Build bounded scalar metadata expressions.

    ``octet_length`` reads SQLite's stored byte count without copying the
    value.  The CASE guard is important: a wrong-typed multi-megabyte value is
    rejected from ``typeof`` alone and is never cast merely to measure it.
    Integer range checks likewise only evaluate for actual SQLite integers.
    """
    expressions: list[str] = []
    for field, (maximum, _nullable, expected_type) in limits.items():
        expressions.append(f"typeof({field}) AS {field}_type")
        if expected_type in {"text", "blob"}:
            expressions.append(
                f"CASE WHEN typeof({field})='{expected_type}' "
                f"THEN octet_length({field}) END AS {field}_bytes"
            )
        else:
            integer_maximum = (
                1
                if field.endswith("_materialized") or field == "materialized"
                else MAX_COUNTER_VALUE
            )
            expressions.append(
                f"CASE WHEN typeof({field})='integer' THEN "
                f"({field}>=0 AND {field}<={integer_maximum}) END "
                f"AS {field}_in_range"
            )
    return ",".join(expressions)


_RESULT_PREFLIGHT_SELECT = _storage_preflight_select(_RESULT_FIELD_LIMITS)


def _preflight_result_key_domain(
    conn: Any,
    *,
    expected_session_id: str | None = None,
) -> None:
    """Reject corrupt indexed identities before any keyed lookup can miss.

    SQLite permits a damaged/private database to contain storage classes that
    the table declaration did not intend. Looking up ``WHERE job_id=?`` first
    would make a zero-length BLOB or TEXT key invisible and allow a second row
    to become authority for the same logical job. These predicates inspect
    scalar metadata only; they never CAST or return the key value itself.
    """
    wrong_ordinal_type = conn.execute(
        "SELECT 1 FROM results WHERE typeof(ordinal)<>'integer' LIMIT 1"
    ).fetchone()
    if wrong_ordinal_type is not None:
        raise AuthoritativeResultError(
            "authoritative result ordinal storage type is invalid"
        )
    invalid_ordinal = conn.execute(
        "SELECT 1 FROM results WHERE ordinal<1 OR ordinal>? LIMIT 1",
        (MAX_COUNTER_VALUE,),
    ).fetchone()
    if invalid_ordinal is not None:
        raise AuthoritativeResultError(
            "authoritative result ordinal exceeds its storage bound"
        )
    for field, maximum in (
        ("job_id", MAX_JOB_ID_BYTES),
        ("session_id", MAX_SESSION_ID_BYTES),
    ):
        wrong_type = conn.execute(
            f"SELECT 1 FROM results WHERE typeof({field})<>'text' LIMIT 1"
        ).fetchone()
        if wrong_type is not None:
            raise AuthoritativeResultError(
                f"authoritative result {field} storage type is invalid"
            )
        invalid_length = conn.execute(
            f"SELECT 1 FROM results WHERE octet_length({field})<1 OR "
            f"octet_length({field})>? LIMIT 1",
            (maximum,),
        ).fetchone()
        if invalid_length is not None:
            raise AuthoritativeResultError(
                f"authoritative result {field} exceeds its storage bound"
            )
    if expected_session_id is not None:
        foreign = conn.execute(
            "SELECT 1 FROM results WHERE session_id<>? LIMIT 1",
            (expected_session_id,),
        ).fetchone()
        if foreign is not None:
            raise AuthoritativeResultError(
                "authoritative result session identity conflicts"
            )


def _preflight_result_event_key_domain(conn: Any) -> None:
    """Reject event-key corruption before its composite lookup can miss."""
    for field, maximum in (
        ("job_id", MAX_JOB_ID_BYTES),
        ("event", 32),
    ):
        wrong_type = conn.execute(
            f"SELECT 1 FROM result_events WHERE typeof({field})<>'text' LIMIT 1"
        ).fetchone()
        if wrong_type is not None:
            raise AuthoritativeResultError(
                f"authoritative result event {field} storage type is invalid"
            )
        invalid_length = conn.execute(
            f"SELECT 1 FROM result_events WHERE octet_length({field})<1 OR "
            f"octet_length({field})>? LIMIT 1",
            (maximum,),
        ).fetchone()
        if invalid_length is not None:
            raise AuthoritativeResultError(
                f"authoritative result event {field} exceeds its storage bound"
            )
    unsupported = conn.execute(
        "SELECT 1 FROM result_events WHERE event NOT IN "
        "('authoritative_transcript','authoritative_result') LIMIT 1"
    ).fetchone()
    if unsupported is not None:
        raise AuthoritativeResultError(
            "authoritative result event indexed identity is invalid"
        )


def _preflight_result_metadata(metadata: sqlite3.Row) -> None:
    for field, (maximum, nullable, expected_type) in _RESULT_FIELD_LIMITS.items():
        storage_type = metadata[f"{field}_type"]
        if nullable and storage_type == "null":
            continue
        if storage_type != expected_type:
            raise AuthoritativeResultError(
                f"authoritative result {field} storage type is invalid"
            )
        if expected_type == "integer":
            if metadata[f"{field}_in_range"] != 1:
                raise AuthoritativeResultError(
                    f"authoritative result {field} exceeds its storage bound"
                )
            continue
        length = metadata[f"{field}_bytes"]
        if not isinstance(length, int) or length < 0 or length > maximum:
            raise AuthoritativeResultError(
                f"authoritative result {field} exceeds its storage bound"
            )


def _load_result_row(
    conn: Any,
    *,
    job_id: str | None = None,
    ordinal: int | None = None,
    rowid: int | None = None,
) -> sqlite3.Row | None:
    if sum(value is not None for value in (job_id, ordinal, rowid)) != 1:
        raise AuthoritativeResultError(
            "authoritative result lookup identity is invalid"
        )
    if job_id is not None:
        column, value = "job_id", job_id
    elif ordinal is not None:
        column, value = "ordinal", ordinal
    else:
        column, value = "rowid", rowid
    with _sqlite_read_snapshot(conn, "authoritative_result_row"):
        anchor = _connection_anchor(conn)
        _preflight_result_key_domain(conn, expected_session_id=anchor.directory.name)
        metadata = conn.execute(
            f"SELECT rowid AS _locator,{_RESULT_PREFLIGHT_SELECT} FROM results "
            f"WHERE {column}=?",
            (value,),
        ).fetchone()
        if metadata is None:
            return None
        _preflight_result_metadata(metadata)
        return conn.execute(
            "SELECT * FROM results WHERE rowid=?",
            (metadata["_locator"],),
        ).fetchone()


_RESULT_EVENT_FIELD_LIMITS: dict[str, tuple[int, bool, str]] = {
    "job_id": (MAX_JOB_ID_BYTES, False, "text"),
    "event": (32, False, "text"),
    "scan_offset": (20, False, "integer"),
    "result_bundle_sha256": (64, False, "text"),
    "manifest_sha256": (64, True, "text"),
    "scan_cursor": (20, False, "integer"),
    "materialized": (1, False, "integer"),
    "event_offset": (20, True, "integer"),
    "event_length": (20, True, "integer"),
    "event_sha256": (64, True, "text"),
    "ledger_dev": (20, True, "integer"),
    "ledger_ino": (20, True, "integer"),
}
_RESULT_EVENT_PREFLIGHT_SELECT = _storage_preflight_select(_RESULT_EVENT_FIELD_LIMITS)


def _load_result_event_row(
    conn: Any,
    *,
    job_id: str,
    event: str,
) -> sqlite3.Row | None:
    with _sqlite_read_snapshot(conn, "authoritative_result_event_row"):
        _preflight_result_event_key_domain(conn)
        metadata = conn.execute(
            f"SELECT {_RESULT_EVENT_PREFLIGHT_SELECT} FROM result_events "
            "WHERE job_id=? AND event=?",
            (job_id, event),
        ).fetchone()
        if metadata is None:
            return None
        for field, limits in _RESULT_EVENT_FIELD_LIMITS.items():
            maximum, nullable, expected_type = limits
            storage_type = metadata[f"{field}_type"]
            if nullable and storage_type == "null":
                continue
            if storage_type != expected_type:
                raise AuthoritativeResultError(
                    f"authoritative result event {field} storage type is invalid"
                )
            if expected_type == "integer":
                if metadata[f"{field}_in_range"] != 1:
                    raise AuthoritativeResultError(
                        f"authoritative result event {field} exceeds its storage bound"
                    )
                continue
            length = metadata[f"{field}_bytes"]
            if not isinstance(length, int) or length < 0 or length > maximum:
                raise AuthoritativeResultError(
                    f"authoritative result event {field} exceeds its storage bound"
                )
        row = conn.execute(
            "SELECT * FROM result_events WHERE job_id=? AND event=?",
            (job_id, event),
        ).fetchone()
    if row is None:
        raise AuthoritativeResultError(
            "authoritative result event row disappeared during validation"
        )
    if (
        row["job_id"] != job_id
        or row["event"] != event
        or not isinstance(row["scan_offset"], int)
        or row["scan_offset"] < 0
        or row["scan_offset"] > MAX_COUNTER_VALUE
        or not isinstance(row["scan_cursor"], int)
        or row["scan_cursor"] < row["scan_offset"]
        or row["scan_cursor"] > MAX_COUNTER_VALUE
        or row["materialized"] not in {0, 1}
        or not isinstance(row["materialized"], int)
        or (row["ledger_dev"] is None) != (row["ledger_ino"] is None)
        or (
            row["ledger_dev"] is not None
            and (
                not isinstance(row["ledger_dev"], int)
                or row["ledger_dev"] < 0
                or not isinstance(row["ledger_ino"], int)
                or row["ledger_ino"] < 0
            )
        )
    ):
        raise AuthoritativeResultError(
            "authoritative result event authority is inconsistent"
        )
    _validate_event_identity(
        event=row["event"],
        result_bundle_sha256=row["result_bundle_sha256"],
        manifest_sha256=row["manifest_sha256"],
    )
    index_values = (row["event_offset"], row["event_length"], row["event_sha256"])
    if row["materialized"] == 0:
        if any(value is not None for value in index_values):
            raise AuthoritativeResultError(
                "authoritative result event index is inconsistent"
            )
    elif (
        not isinstance(row["event_offset"], int)
        or row["event_offset"] < row["scan_offset"]
        or not isinstance(row["event_length"], int)
        or row["event_length"] < 1
        or row["event_length"] > RESULT_EVENT_SCAN_MAX_BYTES
        or row["event_offset"] + row["event_length"] > row["scan_cursor"]
        or not isinstance(row["event_sha256"], str)
        or not _SHA256_RE.fullmatch(row["event_sha256"])
        or row["ledger_dev"] is None
    ):
        raise AuthoritativeResultError(
            "authoritative result event index is inconsistent"
        )
    return row


def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    payload = result.get("manifest_json")
    try:
        result["manifest_record"] = json.loads(payload) if payload else None
        if result["manifest_record"] is not None:
            _validate_json_tree(
                result["manifest_record"],
                label="stored manifest",
                max_string_bytes=PROJECTION_RECOVERY_MAX_BYTES,
            )
    except (
        AuthoritativeResultError,
        TypeError,
        json.JSONDecodeError,
        RecursionError,
    ) as exc:
        raise AuthoritativeResultError(
            "authoritative manifest authority is invalid"
        ) from exc
    return result


def _validate_row(
    row: dict[str, Any],
    *,
    session_id: str,
    job_id: str,
    source_text: str,
    direction: str,
) -> None:
    transcript_payload = row.get("transcript_payload")
    transcript_materialized = row.get("transcript_materialized")
    manifest_materialized = row.get("manifest_materialized")
    manifest_fields = (
        row.get("manifest_offset"),
        row.get("manifest_payload"),
        row.get("manifest_sha256"),
        row.get("manifest_json"),
    )
    if (
        isinstance(row.get("ordinal"), bool)
        or not isinstance(row.get("ordinal"), int)
        or row["ordinal"] < 1
        or row["ordinal"] > MAX_COUNTER_VALUE
        or not isinstance(transcript_payload, bytes)
        or isinstance(transcript_materialized, bool)
        or transcript_materialized not in {0, 1}
        or isinstance(manifest_materialized, bool)
        or manifest_materialized not in {0, 1}
        or (
            any(value is None for value in manifest_fields)
            and any(value is not None for value in manifest_fields)
        )
        or (manifest_fields[0] is None and manifest_materialized != 0)
        or row.get("session_id") != session_id
        or row.get("job_id") != job_id
        or row.get("source_text") != source_text
        or row.get("source_sha256") != _sha256(source_text.encode("utf-8"))
        or row.get("direction") != direction
        or direction not in _RESULT_DIRECTIONS
        or not isinstance(row.get("translation"), str)
        or not row["translation"]
        or row.get("translation_sha256") != _sha256(row["translation"].encode("utf-8"))
        or row.get("transcript_sha256") != _sha256(transcript_payload)
        or not _bundle_digest_is_valid(row)
        or not isinstance(row.get("transcript_offset"), int)
        or row["transcript_offset"] < 0
    ):
        raise AuthoritativeResultError("authoritative result authority is inconsistent")
    if row.get("manifest_json") is not None:
        manifest = row.get("manifest_record")
        manifest_payload = row.get("manifest_payload")
        try:
            canonical_manifest = _bounded_canonical_json(
                manifest,
                label="stored manifest",
                maximum=PROJECTION_RECOVERY_MAX_BYTES - 1,
            )
        except AuthoritativeResultError as exc:
            raise AuthoritativeResultError(
                "authoritative manifest authority is invalid"
            ) from exc
        if (
            not isinstance(manifest, dict)
            or not isinstance(manifest_payload, bytes)
            or manifest.get("mt_job_id") != job_id
            or manifest.get("session_id") != session_id
            or manifest.get("id") != row.get("utterance_id")
            or manifest.get("asr_text") != source_text
            or manifest.get("mt_text") != row.get("translation")
            or manifest.get("direction") != direction
            or manifest.get("result_bundle_sha256") != row.get("bundle_sha256")
            or row.get("manifest_sha256") != _sha256(manifest_payload)
            or manifest_payload != (canonical_manifest + "\n").encode("utf-8")
            or not isinstance(row.get("manifest_offset"), int)
            or row["manifest_offset"] < 0
        ):
            raise AuthoritativeResultError(
                "authoritative manifest authority is inconsistent"
            )


def _file_metadata(
    path: Path,
    *,
    anchor: _SessionAnchor | None = None,
) -> os.stat_result | None:
    if anchor is None:
        try:
            return path.lstat()
        except FileNotFoundError:
            return None
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = anchor.open(path.name, flags)
    except FileNotFoundError:
        return None
    except AuthoritativeResultError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            return None
        raise
    try:
        metadata = os.fstat(fd)
        identity = _identity(metadata)
        if anchor is not None:
            anchor.validate()
        _assert_private_file_identity(path, fd, identity, f"file {path.name}")
        if anchor is not None:
            anchor.validate()
        return metadata
    finally:
        os.close(fd)


def _result_event_reservation_boundary(
    directory: Path,
    *,
    anchor: _SessionAnchor,
) -> tuple[int, tuple[int, int] | None, bool]:
    """Return the last committed newline without trusting a torn file tail.

    Journal appenders discard an unterminated final fragment before writing
    the next record.  Reserving the raw EOF would therefore point beyond the
    appended result after that repair.  This bounded reverse scan normally
    finds the exact stable boundary.  The final boolean is false only when an
    exceptionally large torn fragment exceeds one scan page; callers then
    persist a zero cursor but let the journal appender remove the fragment
    before attempting a forward scan.
    """
    path = directory / "events.jsonl"
    from session_recovery import _journal_file_lock

    with _journal_file_lock(str(path)):
        anchor.validate()
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            fd = anchor.open(path.name, flags)
        except FileNotFoundError:
            return 0, None, True
        except AuthoritativeResultError as exc:
            if isinstance(exc.__cause__, FileNotFoundError):
                return 0, None, True
            raise
        try:
            metadata = os.fstat(fd)
            identity = _identity(metadata)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                raise AuthoritativeResultError(
                    "authoritative result event ledger is not a private file"
                )
            _assert_private_file_identity(path, fd, identity, "event ledger")
            size = int(metadata.st_size)
            if size == 0:
                return 0, identity, True
            scan_end = size
            remaining = min(size, RESULT_EVENT_SCAN_MAX_BYTES)
            boundary = 0
            boundary_proven = size <= RESULT_EVENT_SCAN_MAX_BYTES
            while remaining > 0:
                chunk_size = min(64 * 1024, remaining)
                chunk_start = scan_end - chunk_size
                os.lseek(fd, chunk_start, os.SEEK_SET)
                chunk = os.read(fd, chunk_size)
                if len(chunk) != chunk_size:
                    raise AuthoritativeResultError(
                        "authoritative result event ledger cannot be read"
                    )
                newline = chunk.rfind(b"\n")
                if newline >= 0:
                    boundary = chunk_start + newline + 1
                    boundary_proven = True
                    break
                scan_end = chunk_start
                remaining -= chunk_size
            _assert_private_file_identity(path, fd, identity, "event ledger")
            anchor.validate()
            return boundary, identity, boundary_proven
        except OSError as exc:
            raise AuthoritativeResultError(
                "authoritative result event ledger cannot be read"
            ) from exc
        finally:
            os.close(fd)


def _file_size(path: Path, *, anchor: _SessionAnchor | None = None) -> int:
    metadata = _file_metadata(path, anchor=anchor)
    if metadata is None:
        return 0
    if (
        not stat.S_ISREG(metadata.st_mode)
        or stat.S_ISLNK(metadata.st_mode)
        or metadata.st_nlink != 1
    ):
        raise AuthoritativeResultError(
            f"authoritative projection is unsafe: {path.name}"
        )
    return int(metadata.st_size)


def _projection_fingerprint(
    path: Path,
    *,
    anchor: _SessionAnchor | None = None,
) -> str:
    """Cheap invalidation key for the expensive exact projection audit."""
    metadata = _file_metadata(path, anchor=anchor)
    if metadata is None:
        return "missing"
    if (
        not stat.S_ISREG(metadata.st_mode)
        or stat.S_ISLNK(metadata.st_mode)
        or metadata.st_nlink != 1
    ):
        raise AuthoritativeResultError(
            f"authoritative projection is unsafe: {path.name}"
        )
    return ":".join(
        str(value)
        for value in (
            int(metadata.st_dev),
            int(metadata.st_ino),
            int(metadata.st_size),
            int(metadata.st_mtime_ns),
        )
    )


def _fsync_windows_directory(directory: Path) -> None:
    """Issue a real metadata flush for a writable Win32 directory handle."""
    import ctypes
    from ctypes import wintypes

    class _IoStatusBlock(ctypes.Structure):
        _fields_ = [
            ("status", ctypes.c_void_p),
            ("information", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll", use_last_error=True)
    flush_buffers = getattr(ntdll, "NtFlushBuffersFileEx", None)
    if flush_buffers is None:
        raise OSError(
            errno.ENOSYS,
            "native directory durability is unavailable on this Windows version",
        )
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    flush_buffers.argtypes = [
        wintypes.HANDLE,
        wintypes.ULONG,
        wintypes.LPVOID,
        wintypes.ULONG,
        ctypes.POINTER(_IoStatusBlock),
    ]
    flush_buffers.restype = wintypes.LONG
    ntdll.RtlNtStatusToDosError.argtypes = [wintypes.LONG]
    ntdll.RtlNtStatusToDosError.restype = wintypes.ULONG

    # FILE_WRITE_DATA is FILE_ADD_FILE for a directory. NtFlushBuffersFileEx
    # requires write or append access; unlike the former GENERIC_READ handle,
    # this access is both sufficient for the flush and naturally available to
    # a caller that just created a file in this directory.
    handle = kernel32.CreateFileW(
        str(directory),
        0x00000002 | 0x00100000,
        0x00000007,
        None,
        3,
        0x02000000 | 0x00200000,
        None,
    )
    invalid = wintypes.HANDLE(-1).value
    if handle == invalid:
        raise OSError(
            ctypes.get_last_error(),
            "could not open authoritative directory for durability",
        )
    try:
        status_block = _IoStatusBlock()
        status = int(flush_buffers(handle, 0, None, 0, ctypes.byref(status_block)))
        if status < 0:
            error = int(ntdll.RtlNtStatusToDosError(status))
            raise OSError(error, "could not flush authoritative directory")
    finally:
        kernel32.CloseHandle(handle)


def _fsync_directory(
    directory: Path,
    *,
    anchor: _SessionAnchor | None = None,
) -> None:
    """Durably publish directory metadata on POSIX and native Windows."""
    if anchor is not None:
        anchor.validate()
    descriptor: int | None = None
    try:
        if _WINDOWS:
            _fsync_windows_directory(directory)
        elif anchor is not None:
            os.fsync(anchor.descriptor)
        else:
            flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            if hasattr(os, "O_DIRECTORY"):
                flags |= os.O_DIRECTORY
            descriptor = os.open(directory, flags)
            os.fsync(descriptor)
    except OSError as exc:
        raise AuthoritativeResultError(
            "authoritative result directory cannot be synchronized"
        ) from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if anchor is not None:
        anchor.validate()


def _fsync_new_file(
    path: Path,
    *,
    descriptor: int | None = None,
    anchor: _SessionAnchor | None = None,
) -> None:
    # Windows only flushes a handle that may write.
    flags = (os.O_RDWR if _WINDOWS else os.O_RDONLY) | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    close_descriptor = descriptor is None
    if descriptor is None:
        try:
            descriptor = (
                anchor.open(path.name, flags)
                if anchor is not None
                else os.open(path, flags)
            )
        except (OSError, AuthoritativeResultError) as exc:
            raise AuthoritativeResultError(
                f"authoritative file cannot be synchronized: {path.name}"
            ) from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise AuthoritativeResultError(f"authoritative file is unsafe: {path.name}")
        os.fsync(descriptor)
    except OSError as exc:
        raise AuthoritativeResultError(
            f"authoritative file cannot be synchronized: {path.name}"
        ) from exc
    finally:
        if close_descriptor:
            os.close(descriptor)
    if anchor is not None:
        anchor.validate()
    _fsync_directory(path.parent, anchor=anchor)
    if anchor is not None:
        anchor.validate()


def _ensure_projection(
    path: Path,
    offset: int,
    payload: bytes,
) -> None:
    with _anchored_session(path.parent, path.parent.name) as anchor:
        _ensure_projection_anchored(path, offset, payload, anchor=anchor)


def _ensure_projection_anchored(
    path: Path,
    offset: int,
    payload: bytes,
    *,
    anchor: _SessionAnchor,
) -> tuple[int, int]:
    """Append once, or prove/recover a killed append at its exact offset."""
    size = _file_size(path, anchor=anchor)
    if size < offset:
        raise AuthoritativeResultError(
            f"authoritative projection boundary regressed: {path.name}"
        )
    flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    created = False
    try:
        try:
            fd = (
                anchor.open(path.name, flags | os.O_CREAT | os.O_EXCL)
                if anchor is not None
                else os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o600)
            )
            created = True
        except FileExistsError:
            fd = (
                anchor.open(path.name, flags)
                if anchor is not None
                else os.open(path, flags)
            )
    except OSError as exc:
        raise AuthoritativeResultError(
            f"authoritative projection cannot be opened: {path.name}"
        ) from exc
    try:
        metadata = os.fstat(fd)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise AuthoritativeResultError(
                f"authoritative projection is unsafe: {path.name}"
            )
        projection_identity = _identity(metadata)

        def validate_projection() -> None:
            anchor.validate()
            _assert_private_file_identity(
                path,
                fd,
                projection_identity,
                f"projection {path.name}",
            )
            anchor.validate()

        validate_projection()
        size = int(metadata.st_size)
        if size >= offset + len(payload):
            os.lseek(fd, offset, os.SEEK_SET)
            if os.read(fd, len(payload)) != payload:
                raise AuthoritativeResultError(
                    f"authoritative projection bytes conflict: {path.name}"
                )
            # The prior process may have died after write(2) but before its
            # fsync. Re-observing the full payload is not enough; make the
            # recovered projection durable before publishing materialized=1.
            os.fsync(fd)
            # This function is called only for a DB row whose materialized bit
            # is still false. The prior process may have died during the
            # parent-directory barrier for a newly created projection, so the
            # recovery barrier must include the directory as well. Once the DB
            # bit commits, ordinary reads never repeat it.
            if anchor is not None:
                anchor.validate()
            _fsync_directory(path.parent, anchor=anchor)
            validate_projection()
            return projection_identity
        if size > offset:
            os.lseek(fd, offset, os.SEEK_SET)
            prefix = os.read(fd, size - offset)
            if prefix != payload[: len(prefix)]:
                raise AuthoritativeResultError(
                    f"authoritative projection partial bytes conflict: {path.name}"
                )
            # No later result is allowed past an unmaterialized predecessor;
            # this is therefore a killed tail, not somebody else's data.
            os.ftruncate(fd, offset)
        elif size != offset:
            raise AuthoritativeResultError(
                f"authoritative projection offset is unavailable: {path.name}"
            )
        os.lseek(fd, offset, os.SEEK_SET)
        view = memoryview(payload)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("projection write made no progress")
            view = view[written:]
        os.fsync(fd)
        if created:
            # fsync(file) does not make its new directory entry durable.
            if anchor is not None:
                anchor.validate()
            _fsync_directory(path.parent, anchor=anchor)
        validate_projection()
        return projection_identity
    except OSError as exc:
        raise AuthoritativeResultError(
            f"authoritative projection write failed: {path.name}"
        ) from exc
    finally:
        os.close(fd)


def _preflight_projection_ordering(
    conn: Any,
    *,
    payload_column: str,
    offset_column: str,
    materialized_column: str,
) -> None:
    """Reject corrupt sorter keys without selecting or sorting their values."""
    for field in ("ordinal", offset_column, materialized_column):
        wrong_type = conn.execute(
            f"SELECT 1 FROM results WHERE {payload_column} IS NOT NULL "
            f"AND typeof({field})<>'integer' LIMIT 1"
        ).fetchone()
        if wrong_type is not None:
            raise AuthoritativeResultError(
                f"authoritative result {field} storage type is invalid"
            )
        maximum = 1 if field == materialized_column else MAX_COUNTER_VALUE
        out_of_range = conn.execute(
            f"SELECT 1 FROM results WHERE {payload_column} IS NOT NULL "
            f"AND ({field}<{1 if field == 'ordinal' else 0} OR {field}>?) LIMIT 1",
            (maximum,),
        ).fetchone()
        if out_of_range is not None:
            raise AuthoritativeResultError(
                f"authoritative result {field} exceeds its storage bound"
            )


def _repair_materialized_projection_tail(
    conn: sqlite3.Connection,
    directory: Path,
    *,
    filename: str,
    offset_column: str,
    payload_column: str,
    materialized_column: str,
) -> bool:
    """Audit/repair one projection using a durable, bounded page cursor."""
    path = directory / filename
    anchor = _connection_anchor(conn)
    fingerprint_key = _PROJECTION_FINGERPRINT_KEYS[filename]
    fingerprint = _projection_fingerprint(path, anchor=anchor)
    trusted = _load_metadata_value(conn, fingerprint_key, maximum=256)
    if trusted == fingerprint:
        return True
    state_key = f"projection_audit_state_{filename}"
    raw_state = _load_metadata_value(conn, state_key, maximum=1024)
    try:
        state = json.loads(raw_state) if raw_state else None
    except (TypeError, json.JSONDecodeError):
        state = None
    if not isinstance(state, dict) or state.get("fingerprint") != fingerprint:
        state = {
            "fingerprint": fingerprint,
            "phase": "verify",
            "offset": -1,
            "ordinal": -1,
        }

    def save_state() -> None:
        conn.execute(
            "INSERT INTO metadata(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (state_key, _canonical_json(state)),
        )

    def state_integer(key: str, *, minimum: int = -1) -> int:
        value = state.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < minimum
            or value > MAX_COUNTER_VALUE
        ):
            raise AuthoritativeResultError(
                "authoritative projection recovery state is invalid"
            )
        return value

    def candidate_metadata(
        *,
        cursor_sql: str,
        cursor_values: tuple[Any, ...],
        require_unmaterialized: bool = False,
    ) -> list[sqlite3.Row]:
        # Sorting a wrong-typed multi-megabyte BLOB can make SQLite retain the
        # corrupt value in its sorter.  Reject order/cursor columns using only
        # typeof/range predicates before asking SQLite to order them.
        _preflight_projection_ordering(
            conn,
            payload_column=payload_column,
            offset_column=offset_column,
            materialized_column=materialized_column,
        )
        materialized_sql = (
            f"AND {materialized_column}=0 " if require_unmaterialized else ""
        )
        metadata_rows = conn.execute(
            f"SELECT rowid AS _locator,{_RESULT_PREFLIGHT_SELECT} "
            f"FROM results WHERE {payload_column} IS NOT NULL "
            f"{materialized_sql}AND {cursor_sql} "
            f"ORDER BY {offset_column},ordinal LIMIT ?",
            (*cursor_values, PROJECTION_RECOVERY_MAX_ROWS + 1),
        ).fetchall()
        for metadata in metadata_rows:
            _preflight_result_metadata(metadata)
        return metadata_rows

    def authority_row(metadata: sqlite3.Row) -> dict[str, Any]:
        raw = _load_result_row(conn, rowid=metadata["_locator"])
        if raw is None:
            raise AuthoritativeResultError(
                "authoritative result row disappeared during recovery"
            )
        authority = _row_dict(raw)
        _validate_row(
            authority,
            session_id=directory.name,
            job_id=authority["job_id"],
            source_text=authority["source_text"],
            direction=authority["direction"],
        )
        return authority

    if state.get("phase") == "repair":
        last_offset = state_integer("offset")
        last_ordinal = state_integer("ordinal")
        comparator = ">=" if bool(state.get("inclusive")) else ">"
        rows = candidate_metadata(
            cursor_sql=(
                f"({offset_column}>? OR ({offset_column}=? AND ordinal{comparator}?))"
            ),
            cursor_values=(last_offset, last_offset, last_ordinal),
        )
        page = rows[:PROJECTION_RECOVERY_MAX_ROWS]
        expected = state_integer("expected", minimum=0)
        for metadata in page:
            authority = authority_row(metadata)
            row_offset = authority[offset_column]
            payload_length = len(authority[payload_column])
            if payload_length < 0 or row_offset != expected:
                raise AuthoritativeResultError(
                    f"authoritative projection corruption is not a safe tail: {filename}"
                )
            expected += payload_length
            state["offset"] = row_offset
            state["ordinal"] = authority["ordinal"]
            state["inclusive"] = False
        state["expected"] = expected
        if len(rows) > PROJECTION_RECOVERY_MAX_ROWS:
            save_state()
            return False
        start = state_integer("start", minimum=0)
        size = _file_size(path, anchor=anchor)
        if size < start or size > expected:
            raise AuthoritativeResultError(
                f"authoritative projection corruption overlaps unknown bytes: {filename}"
            )
        if _file_metadata(path, anchor=anchor) is not None:
            flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            try:
                fd = anchor.open(filename, flags)
                try:
                    metadata = os.fstat(fd)
                    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                        raise AuthoritativeResultError(
                            f"authoritative projection is unsafe: {filename}"
                        )
                    projection_identity = _identity(metadata)
                    _assert_private_file_identity(
                        path,
                        fd,
                        projection_identity,
                        f"projection {filename}",
                    )
                    _bind_connection_file(
                        conn,
                        path,
                        projection_identity,
                        f"projection {filename}",
                    )
                    os.ftruncate(fd, start)
                    os.fsync(fd)
                    _assert_private_file_identity(
                        path,
                        fd,
                        projection_identity,
                        f"projection {filename}",
                    )
                finally:
                    os.close(fd)
            except OSError as exc:
                raise AuthoritativeResultError(
                    f"authoritative projection tail cannot be repaired: {filename}"
                ) from exc
        conn.execute(
            f"UPDATE results SET {materialized_column}=0 "
            f"WHERE {payload_column} IS NOT NULL AND {offset_column}>=?",
            (start,),
        )
        conn.execute("DELETE FROM metadata WHERE key=?", (state_key,))
        conn.execute(
            "INSERT INTO metadata(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (fingerprint_key, _projection_fingerprint(path, anchor=anchor)),
        )
        return True

    last_offset = state_integer("offset")
    last_ordinal = state_integer("ordinal")
    rows = candidate_metadata(
        cursor_sql=(f"({offset_column}>? OR ({offset_column}=? AND ordinal>?))"),
        cursor_values=(last_offset, last_offset, last_ordinal),
    )
    processed = 0
    bytes_read = 0
    for metadata in rows[:PROJECTION_RECOVERY_MAX_ROWS]:
        authority = authority_row(metadata)
        payload_length = len(authority[payload_column])
        authority_length = len(authority["transcript_payload"]) + len(
            authority["manifest_payload"] or b""
        )
        if payload_length < 0 or payload_length > PROJECTION_RECOVERY_MAX_BYTES:
            raise AuthoritativeResultError(
                f"authoritative projection payload exceeds recovery bound: {filename}"
            )
        if authority_length < 0 or authority_length > 2 * PROJECTION_RECOVERY_MAX_BYTES:
            raise AuthoritativeResultError(
                "authoritative result row exceeds recovery bound"
            )
        if (
            authority[materialized_column] == 1
            and bytes_read + authority_length > 2 * PROJECTION_RECOVERY_MAX_BYTES
            and processed
        ):
            break
        row_offset = authority[offset_column]
        row_ordinal = authority["ordinal"]
        if authority[materialized_column] == 1:
            payload = bytes(authority[payload_column])
            bytes_read += authority_length
            if not _projection_matches(
                path,
                row_offset,
                payload,
                anchor=anchor,
            ):
                state.update(
                    {
                        "phase": "repair",
                        "start": row_offset,
                        "expected": row_offset,
                        "offset": row_offset,
                        "ordinal": row_ordinal,
                        "inclusive": True,
                    }
                )
                save_state()
                return _repair_materialized_projection_tail(
                    conn,
                    directory,
                    filename=filename,
                    offset_column=offset_column,
                    payload_column=payload_column,
                    materialized_column=materialized_column,
                )
        state["offset"] = row_offset
        state["ordinal"] = row_ordinal
        processed += 1
    if len(rows) > processed:
        save_state()
        return False
    if _projection_fingerprint(path, anchor=anchor) != fingerprint:
        conn.execute("DELETE FROM metadata WHERE key=?", (state_key,))
        return False
    conn.execute("DELETE FROM metadata WHERE key=?", (state_key,))
    conn.execute(
        "INSERT INTO metadata(key,value) VALUES(?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (fingerprint_key, fingerprint),
    )
    return True


def _materialize_projection_page(
    conn: sqlite3.Connection,
    directory: Path,
    *,
    filename: str,
    offset_column: str,
    payload_column: str,
    materialized_column: str,
) -> bool:
    path = directory / filename
    anchor = _connection_anchor(conn)
    _preflight_projection_ordering(
        conn,
        payload_column=payload_column,
        offset_column=offset_column,
        materialized_column=materialized_column,
    )
    rows = conn.execute(
        f"SELECT rowid AS _locator,{_RESULT_PREFLIGHT_SELECT} FROM results "
        f"WHERE {payload_column} IS NOT NULL AND {materialized_column}=0 "
        f"ORDER BY {offset_column},ordinal LIMIT ?",
        (PROJECTION_RECOVERY_MAX_ROWS + 1,),
    ).fetchall()
    for metadata in rows:
        _preflight_result_metadata(metadata)
    processed = 0
    bytes_read = 0
    for metadata in rows[:PROJECTION_RECOVERY_MAX_ROWS]:
        raw = _load_result_row(conn, rowid=metadata["_locator"])
        if raw is None:
            raise AuthoritativeResultError(
                "authoritative result row disappeared during recovery"
            )
        authority = _row_dict(raw)
        _validate_row(
            authority,
            session_id=directory.name,
            job_id=authority["job_id"],
            source_text=authority["source_text"],
            direction=authority["direction"],
        )
        payload_length = len(authority[payload_column])
        authority_length = len(authority["transcript_payload"]) + len(
            authority["manifest_payload"] or b""
        )
        if payload_length < 0 or payload_length > PROJECTION_RECOVERY_MAX_BYTES:
            raise AuthoritativeResultError(
                f"authoritative projection payload exceeds recovery bound: {filename}"
            )
        if authority_length < 0 or authority_length > 2 * PROJECTION_RECOVERY_MAX_BYTES:
            raise AuthoritativeResultError(
                "authoritative result row exceeds recovery bound"
            )
        if (
            bytes_read + authority_length > 2 * PROJECTION_RECOVERY_MAX_BYTES
            and processed
        ):
            break
        payload = bytes(authority[payload_column])
        bytes_read += authority_length
        anchor.validate()
        projection_identity = _ensure_projection_anchored(
            path,
            authority[offset_column],
            payload,
            anchor=anchor,
        )
        _bind_connection_file(conn, path, projection_identity, f"projection {filename}")
        anchor.validate()
        conn.execute(
            f"UPDATE results SET {materialized_column}=1 WHERE ordinal=?",
            (authority["ordinal"],),
        )
        processed += 1
    conn.execute(
        "INSERT INTO metadata(key,value) VALUES(?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (
            _PROJECTION_FINGERPRINT_KEYS[filename],
            _projection_fingerprint(path, anchor=anchor),
        ),
    )
    return len(rows) <= processed


def _reconcile_pending(conn: sqlite3.Connection, directory: Path) -> bool:
    transcript_audited = _repair_materialized_projection_tail(
        conn,
        directory,
        filename="transcript.txt",
        offset_column="transcript_offset",
        payload_column="transcript_payload",
        materialized_column="transcript_materialized",
    )
    manifest_audited = _repair_materialized_projection_tail(
        conn,
        directory,
        filename="utterances.jsonl",
        offset_column="manifest_offset",
        payload_column="manifest_payload",
        materialized_column="manifest_materialized",
    )
    if not transcript_audited or not manifest_audited:
        return False
    transcript_complete = _materialize_projection_page(
        conn,
        directory,
        filename="transcript.txt",
        offset_column="transcript_offset",
        payload_column="transcript_payload",
        materialized_column="transcript_materialized",
    )
    manifest_complete = _materialize_projection_page(
        conn,
        directory,
        filename="utterances.jsonl",
        offset_column="manifest_offset",
        payload_column="manifest_payload",
        materialized_column="manifest_materialized",
    )
    return transcript_complete and manifest_complete


def _reconcile_or_checkpoint(conn: Any, directory: Path) -> None:
    try:
        complete = _reconcile_pending(conn, directory)
    except AuthoritativeResultError:
        raise
    except (
        sqlite3.Error,
        TypeError,
        ValueError,
        OverflowError,
        UnicodeError,
    ) as exc:
        raise AuthoritativeResultError(
            "authoritative projection recovery authority is invalid"
        ) from exc
    if complete:
        return
    conn.execute("COMMIT")
    raise AuthoritativeResultRetry(
        "authoritative projection recovery advanced; retry required"
    )


def begin_result(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    job_id: str,
    utterance_id: str,
    source_text: str,
    direction: str,
    translation: str,
    speaker: str,
    language: str,
    wall_ts: str | None = None,
    baseline_transcript_completed: int = 0,
    baseline_mt_completed: int = 0,
) -> dict[str, Any]:
    """Select the exact output once and materialize its transcript line."""
    _validate_lookup_inputs(
        session_id=session_id,
        job_id=job_id,
        source_text=source_text,
        direction=direction,
    )
    _bounded_utf8(
        utterance_id,
        label="utterance identity",
        maximum=MAX_UTTERANCE_ID_BYTES,
    )
    _bounded_utf8(translation, label="translation", maximum=MAX_TRANSLATION_BYTES)
    _bounded_utf8(speaker, label="speaker", maximum=MAX_SPEAKER_BYTES)
    _bounded_utf8(language, label="language", maximum=MAX_LANGUAGE_BYTES)
    if wall_ts is not None:
        _bounded_utf8(
            wall_ts,
            label="wall timestamp",
            maximum=MAX_WALL_TS_BYTES,
            allow_empty=True,
        )
    _validate_counter(baseline_transcript_completed)
    _validate_counter(baseline_mt_completed)
    session = Path(directory)
    conn = _connect(session, session_id=session_id)
    try:
        # Repair every earlier authority before measuring a new projection
        # tail. Otherwise a killed predecessor and this row could both reserve
        # the same end offset even though SQLite serialized their inserts.
        # Reconciliation and the new offset reservation are one serialized
        # transaction.  Splitting these across two BEGINs leaves a lock-free
        # gap: two connections can both finish reconciliation, one can reserve
        # an offset, and the other can then reserve the same still-unprojected
        # file tail.
        conn.execute("BEGIN IMMEDIATE")
        for key, value in (
            ("baseline_transcript_completed", baseline_transcript_completed),
            ("baseline_mt_completed", baseline_mt_completed),
        ):
            existing = _load_metadata_value(conn, key, maximum=20)
            if existing is None:
                conn.execute(
                    "INSERT INTO metadata(key,value) VALUES(?,?)",
                    (key, str(value)),
                )
            elif existing != str(value):
                raise AuthoritativeResultError(
                    f"authoritative result {key} baseline conflicts"
                )
        _reconcile_or_checkpoint(conn, session)
        raw = _load_result_row(conn, job_id=job_id)
        if raw is None:
            stable_ts = wall_ts or time.strftime("%H:%M:%S")
            transcript = (
                f"[{stable_ts}] {speaker} ({language}): {source_text}\n"
                f"    -> {translation}\n"
            ).encode("utf-8")
            if len(transcript) > PROJECTION_RECOVERY_MAX_BYTES:
                raise AuthoritativeResultError(
                    "authoritative transcript payload exceeds storage bound"
                )
            row = {
                "session_id": session_id,
                "job_id": job_id,
                "utterance_id": utterance_id,
                "source_text": source_text,
                "source_sha256": _sha256(source_text.encode("utf-8")),
                "direction": direction,
                "translation": translation,
                "translation_sha256": _sha256(translation.encode("utf-8")),
                "wall_ts": stable_ts,
                "transcript_offset": _file_size(
                    session / "transcript.txt",
                    anchor=_connection_anchor(conn),
                ),
                "transcript_payload": transcript,
                "transcript_sha256": _sha256(transcript),
            }
            row["bundle_sha256"] = _bundle_digest(row)
            conn.execute(
                "INSERT INTO results("
                "job_id,session_id,utterance_id,source_text,source_sha256,"
                "direction,translation,translation_sha256,wall_ts,"
                "transcript_offset,transcript_payload,transcript_sha256,"
                "bundle_sha256) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    job_id,
                    session_id,
                    utterance_id,
                    source_text,
                    row["source_sha256"],
                    direction,
                    translation,
                    row["translation_sha256"],
                    stable_ts,
                    row["transcript_offset"],
                    transcript,
                    row["transcript_sha256"],
                    row["bundle_sha256"],
                ),
            )
            raw = _load_result_row(conn, job_id=job_id)
        row = _row_dict(raw)
        _validate_row(
            row,
            session_id=session_id,
            job_id=job_id,
            source_text=source_text,
            direction=direction,
        )
        # First durable translation wins. A retry must use it rather than a
        # newly sampled model answer.
        if row["utterance_id"] != utterance_id:
            raise AuthoritativeResultError(
                "authoritative result utterance identity conflicts"
            )
        # Authority commits BEFORE either projection. A kill after a physical
        # append can therefore recover from the retained offset/payload; it
        # can never lose the row and choose a new end offset (the duplicate
        # failure this transaction exists to prevent).
        conn.execute("COMMIT")
        conn.execute("BEGIN IMMEDIATE")
        _reconcile_or_checkpoint(conn, session)
        conn.execute("COMMIT")
        committed = _load_result_row(conn, job_id=job_id)
        if committed is None:
            raise AuthoritativeResultError(
                "authoritative result disappeared after commit"
            )
        return _row_dict(committed)
    except BaseException:
        with contextlib.suppress(sqlite3.Error):
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def finish_result(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    job_id: str,
    source_text: str,
    direction: str,
    manifest_record: dict[str, Any],
) -> dict[str, Any]:
    """Bind and materialize the exact manifest for a selected result."""
    _validate_lookup_inputs(
        session_id=session_id,
        job_id=job_id,
        source_text=source_text,
        direction=direction,
    )
    if not isinstance(manifest_record, dict):
        raise AuthoritativeResultError("authoritative manifest input is not an object")
    # Snapshot and bound the caller's tree before opening the authority DB.
    _reject_private_asr_manifest_fields(manifest_record)
    manifest_template_json = _bounded_canonical_json(
        manifest_record,
        label="manifest input",
        maximum=MAX_MANIFEST_RECORD_BYTES,
    )
    manifest_template = json.loads(manifest_template_json)
    session = Path(directory)
    conn = _connect(session, session_id=session_id)
    try:
        conn.execute("BEGIN IMMEDIATE")
        _reconcile_or_checkpoint(conn, session)
        raw = _load_result_row(conn, job_id=job_id)
        if raw is None:
            raise AuthoritativeResultError("authoritative result was not selected")
        row = _row_dict(raw)
        _validate_row(
            row,
            session_id=session_id,
            job_id=job_id,
            source_text=source_text,
            direction=direction,
        )
        if row.get("manifest_json") is None:
            canonical_record = {
                **manifest_template,
                "id": row["utterance_id"],
                "session_id": session_id,
                "direction": direction,
                "asr_text": source_text,
                "mt_text": row["translation"],
                "mt_job_id": job_id,
                "result_bundle_sha256": row["bundle_sha256"],
                "wall_ts": row["wall_ts"],
            }
            manifest_json = _bounded_canonical_json(
                canonical_record,
                label="manifest",
                maximum=PROJECTION_RECOVERY_MAX_BYTES - 1,
            )
            payload = (manifest_json + "\n").encode("utf-8")
            if len(payload) > PROJECTION_RECOVERY_MAX_BYTES:
                raise AuthoritativeResultError(
                    "authoritative manifest payload exceeds storage bound"
                )
            conn.execute(
                "UPDATE results SET manifest_offset=?,manifest_payload=?,"
                "manifest_sha256=?,manifest_json=? WHERE job_id=?",
                (
                    _file_size(
                        session / "utterances.jsonl",
                        anchor=_connection_anchor(conn),
                    ),
                    payload,
                    _sha256(payload),
                    manifest_json,
                    job_id,
                ),
            )
        # Same write-ahead rule as begin_result: the manifest bytes and their
        # exact target offset become durable authority before the JSONL append.
        conn.execute("COMMIT")
        conn.execute("BEGIN IMMEDIATE")
        _reconcile_or_checkpoint(conn, session)
        conn.execute("COMMIT")
        committed = _load_result_row(conn, job_id=job_id)
        if committed is None:
            raise AuthoritativeResultError(
                "authoritative result disappeared after manifest commit"
            )
        result = _row_dict(committed)
        _validate_row(
            result,
            session_id=session_id,
            job_id=job_id,
            source_text=source_text,
            direction=direction,
        )
        return result
    except BaseException:
        with contextlib.suppress(sqlite3.Error):
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def load_result(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    job_id: str,
    source_text: str,
    direction: str,
) -> dict[str, Any] | None:
    """Return a previously selected result after validating its authority."""
    _validate_lookup_inputs(
        session_id=session_id,
        job_id=job_id,
        source_text=source_text,
        direction=direction,
    )
    session = Path(directory)
    if not _db_path(session).exists():
        return None
    conn = _connect(session, session_id=session_id)
    try:
        conn.execute("BEGIN IMMEDIATE")
        _reconcile_or_checkpoint(conn, session)
        raw = _load_result_row(conn, job_id=job_id)
        conn.execute("COMMIT")
        if raw is None:
            return None
        row = _row_dict(raw)
        _validate_row(
            row,
            session_id=session_id,
            job_id=job_id,
            source_text=source_text,
            direction=direction,
        )
        return row
    except BaseException:
        with contextlib.suppress(sqlite3.Error):
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def _projection_matches(
    path: Path,
    offset: int,
    expected: bytes,
    *,
    anchor: _SessionAnchor | None = None,
) -> bool:
    """Read exact projection bytes without following a swapped symlink."""
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = (
            anchor.open(path.name, flags)
            if anchor is not None
            else os.open(path, flags)
        )
    except (OSError, AuthoritativeResultError):
        return False
    try:
        metadata = os.fstat(fd)
        projection_identity = _identity(metadata)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_size < offset + len(expected)
        ):
            return False
        if anchor is not None:
            anchor.validate()
        _assert_private_file_identity(
            path, fd, projection_identity, f"projection {path.name}"
        )
        os.lseek(fd, offset, os.SEEK_SET)
        observed = bytearray()
        while len(observed) < len(expected):
            chunk = os.read(fd, len(expected) - len(observed))
            if not chunk:
                return False
            observed.extend(chunk)
        matched = bytes(observed) == expected
        _assert_private_file_identity(
            path, fd, projection_identity, f"projection {path.name}"
        )
        if anchor is not None:
            anchor.validate()
        return matched
    except (OSError, AuthoritativeResultError):
        return False
    finally:
        os.close(fd)


def _open_projection_proof(
    path: Path,
    offset: int,
    expected: bytes,
    *,
    anchor: _SessionAnchor,
) -> tuple[int, tuple[int, int]] | None:
    """Open and retain one exact projection descriptor for a joint proof.

    ``_projection_matches`` is appropriate for an isolated recovery check but
    closes its descriptor before the next resource is examined. Completion is
    a cross-resource assertion: keep both projection descriptors and the DB
    descriptor live until all three names have been revalidated together.
    """
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = anchor.open(path.name, flags)
    except (OSError, AuthoritativeResultError):
        return None
    retained = False
    try:
        metadata = os.fstat(descriptor)
        identity = _identity(metadata)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_size < offset + len(expected)
        ):
            return None
        _assert_private_file_identity(
            path, descriptor, identity, f"projection {path.name}"
        )
        os.lseek(descriptor, offset, os.SEEK_SET)
        observed = bytearray()
        while len(observed) < len(expected):
            chunk = os.read(descriptor, len(expected) - len(observed))
            if not chunk:
                return None
            observed.extend(chunk)
        if bytes(observed) != expected:
            return None
        _assert_private_file_identity(
            path, descriptor, identity, f"projection {path.name}"
        )
        anchor.validate()
        retained = True
        return descriptor, identity
    except (OSError, AuthoritativeResultError):
        return None
    finally:
        if not retained:
            os.close(descriptor)


def _mutation_token(metadata: os.stat_result) -> tuple[int, ...]:
    """Return attributes that change for replacement or in-place mutation."""
    return (
        int(metadata.st_mode),
        int(metadata.st_dev),
        int(metadata.st_ino),
        int(metadata.st_nlink),
        int(metadata.st_size),
        int(getattr(metadata, "st_mtime_ns", metadata.st_mtime * 1e9)),
        int(getattr(metadata, "st_ctime_ns", metadata.st_ctime * 1e9)),
    )


def _directory_mutation_token(anchor: _SessionAnchor) -> tuple[int, ...]:
    """Bind child-name observations to one unchanged directory generation."""
    descriptor_metadata = os.fstat(anchor.descriptor)
    pathname_metadata = anchor.directory.lstat()
    if (
        not stat.S_ISDIR(descriptor_metadata.st_mode)
        or not stat.S_ISDIR(pathname_metadata.st_mode)
        or _identity(descriptor_metadata) != anchor.identity
        or _identity(pathname_metadata) != anchor.identity
        # Windows: st_ctime of a path is the creation time and of a handle the
        # change time, so the last field only compares over time, not across.
        or _mutation_token(descriptor_metadata)[: -1 if _WINDOWS else None]
        != _mutation_token(pathname_metadata)[: -1 if _WINDOWS else None]
    ):
        raise AuthoritativeResultError(
            "authoritative result session mutated during joint proof"
        )
    return _mutation_token(descriptor_metadata)


def _joint_completion_proof(
    connection: Any,
    projections: list[tuple[Path, int, tuple[int, int], int, bytes]],
    *,
    initial_epoch: tuple[tuple[int, ...], tuple[int, ...]],
) -> None:
    """Prove the DB and both exact projections in one stable interval.

    Retaining descriptors prevents pathname swaps from changing what is read.
    Comparing inode mutation tokens and the parent directory generation before
    and after every exact segment read closes the remaining sequential-check
    window: an in-place write changes the file token, while rename/link/name
    replacement changes the directory token even if another name was already
    checked.
    """
    anchor = _connection_anchor(connection)
    resources = [
        (
            connection.database_path,
            connection.database_descriptor,
            connection.database_identity,
            "database",
        ),
        *[
            (path, descriptor, identity, f"projection {path.name}")
            for path, descriptor, identity, _offset, _payload in projections
        ],
    ]
    directory_before, database_before = initial_epoch
    if _directory_mutation_token(anchor) != directory_before:
        raise AuthoritativeResultError(
            "authoritative result session mutated before joint proof"
        )
    resource_before = [database_before]
    for path, descriptor, identity, label in resources[1:]:
        _assert_private_file_identity(path, descriptor, identity, label)
        resource_before.append(_mutation_token(os.fstat(descriptor)))

    for _path, descriptor, _identity_value, offset, expected in projections:
        os.lseek(descriptor, offset, os.SEEK_SET)
        cursor = 0
        while cursor < len(expected):
            chunk = os.read(descriptor, min(64 * 1024, len(expected) - cursor))
            if not chunk or chunk != expected[cursor : cursor + len(chunk)]:
                raise AuthoritativeResultError(
                    "authoritative result projection changed during joint proof"
                )
            cursor += len(chunk)

    resource_after = []
    for path, descriptor, identity, label in resources:
        _assert_private_file_identity(path, descriptor, identity, label)
        resource_after.append(_mutation_token(os.fstat(descriptor)))
    directory_after = _directory_mutation_token(anchor)
    if resource_after != resource_before or directory_after != directory_before:
        raise AuthoritativeResultError(
            "authoritative result resources mutated during joint proof"
        )


def _completion_proof_epoch(
    connection: Any,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Capture the DB/directory generation before reading the authority row."""
    anchor = _connection_anchor(connection)
    directory_before = _directory_mutation_token(anchor)
    _assert_private_file_identity(
        connection.database_path,
        connection.database_descriptor,
        connection.database_identity,
        "database",
    )
    database_before = _mutation_token(os.fstat(connection.database_descriptor))
    if _directory_mutation_token(anchor) != directory_before:
        raise AuthoritativeResultError(
            "authoritative result session mutated during proof epoch"
        )
    return directory_before, database_before


def verified_completion_binding(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    job_id: str,
    source_text: str,
    direction: str,
    expected_result_bundle_sha256: str | None = None,
    expected_manifest_sha256: str | None = None,
    expected_session_identity: tuple[int, int] | None = None,
) -> dict[str, str] | None:
    """Return exact completion digests only when both projections are proven.

    Terminal writers persist the returned result-bundle and manifest digests.
    Restart folds supply both as expected values, binding a done marker to the
    same exact bytes rather than trusting job identity alone.
    """
    if (
        expected_result_bundle_sha256 is not None
        and (
            not isinstance(expected_result_bundle_sha256, str)
            or not _SHA256_RE.fullmatch(expected_result_bundle_sha256)
        )
    ) or (
        expected_manifest_sha256 is not None
        and (
            not isinstance(expected_manifest_sha256, str)
            or not _SHA256_RE.fullmatch(expected_manifest_sha256)
        )
    ):
        return None
    connection = None
    projection_proofs: list[tuple[Path, int, tuple[int, int], int, bytes]] = []
    binding = None
    try:
        _validate_lookup_inputs(
            session_id=session_id,
            job_id=job_id,
            source_text=source_text,
            direction=direction,
        )
        session = Path(directory)
        try:
            _db_path(session).lstat()
        except FileNotFoundError:
            return None
        connection = _connect(
            session, session_id=session_id,
            expected_session_identity=expected_session_identity,
        )
        connection.execute("BEGIN IMMEDIATE")
        _reconcile_or_checkpoint(connection, session)
        # Projection repair may have changed flags or bytes.  Commit that work
        # first, then prove only durable state from a pinned read snapshot.
        connection.execute("COMMIT")
        connection.execute("BEGIN")
        initial_epoch = _completion_proof_epoch(connection)
        raw = _load_result_row(connection, job_id=job_id)
        if raw is None:
            connection.execute("COMMIT")
            return None
        row = _row_dict(raw)
        _validate_row(
            row,
            session_id=session_id,
            job_id=job_id,
            source_text=source_text,
            direction=direction,
        )
        if (
            row.get("transcript_materialized") != 1
            or row.get("manifest_materialized") != 1
            or row.get("manifest_record") is None
        ):
            return None
        bundle_sha256 = row.get("bundle_sha256")
        manifest_sha256 = row.get("manifest_sha256")
        if (
            not isinstance(bundle_sha256, str)
            or not _SHA256_RE.fullmatch(bundle_sha256)
            or not isinstance(manifest_sha256, str)
            or not _SHA256_RE.fullmatch(manifest_sha256)
            or (
                expected_result_bundle_sha256 is not None
                and bundle_sha256 != expected_result_bundle_sha256
            )
            or (
                expected_manifest_sha256 is not None
                and manifest_sha256 != expected_manifest_sha256
            )
        ):
            return None
        transcript_payload = bytes(row["transcript_payload"])
        manifest_payload = bytes(row["manifest_payload"])
        anchor = _connection_anchor(connection)
        for path, offset, payload in (
            (
                session / "transcript.txt",
                int(row["transcript_offset"]),
                transcript_payload,
            ),
            (
                session / "utterances.jsonl",
                int(row["manifest_offset"]),
                manifest_payload,
            ),
        ):
            proof = _open_projection_proof(path, offset, payload, anchor=anchor)
            if proof is None:
                return None
            descriptor, identity = proof
            projection_proofs.append((path, descriptor, identity, offset, payload))
            _bind_connection_file(connection, path, identity, f"projection {path.name}")

        _joint_completion_proof(
            connection, projection_proofs, initial_epoch=initial_epoch
        )
        connection.execute("COMMIT")
        binding = {
            "result_bundle_sha256": bundle_sha256,
            "manifest_sha256": manifest_sha256,
            "transcript_sha256": str(row["transcript_sha256"]),
            "translation_sha256": str(row["translation_sha256"]),
        }
    except (
        OSError,
        sqlite3.Error,
        AuthoritativeResultError,
        ValueError,
        TypeError,
        OverflowError,
        UnicodeError,
    ):
        if connection is not None:
            with contextlib.suppress(sqlite3.Error, AuthoritativeResultError):
                connection.execute("ROLLBACK")
        binding = None
    finally:
        for _path, descriptor, _identity_value, _offset, _payload in projection_proofs:
            with contextlib.suppress(OSError):
                os.close(descriptor)
        if connection is not None:
            try:
                connection.close()
            except (OSError, sqlite3.Error, AuthoritativeResultError):
                binding = None
    return binding


def _scan_result_event_projection(
    directory: Path,
    *,
    scan_offset: int,
    session_id: str,
    job_id: str,
    event: str,
    result_bundle_sha256: str,
    manifest_sha256: str | None,
    anchor: _SessionAnchor | None = None,
    expected_ledger_identity: tuple[int, int] | None = None,
) -> tuple[
    bool,
    int,
    int,
    int,
    bool,
    int | None,
    int | None,
    str | None,
    int | None,
    int | None,
]:
    """Scan one bounded page and return an exact durable resume cursor."""
    path = directory / "events.jsonl"
    from session_recovery import _journal_file_lock

    with _journal_file_lock(str(path)):
        if anchor is not None:
            anchor.validate()
        observed_metadata = _file_metadata(path, anchor=anchor)
        observed_identity = (
            _identity(observed_metadata) if observed_metadata is not None else None
        )
        if (
            expected_ledger_identity is not None
            and observed_identity != expected_ledger_identity
        ):
            raise AuthoritativeResultError(
                "authoritative result event ledger identity changed"
            )
        size = int(observed_metadata.st_size) if observed_metadata is not None else 0
        if scan_offset < 0 or scan_offset > size:
            raise AuthoritativeResultError(
                "authoritative result event boundary regressed"
            )
        if scan_offset == size:
            return (
                False,
                0,
                0,
                scan_offset,
                True,
                None,
                None,
                None,
                observed_identity[0] if observed_identity else None,
                observed_identity[1] if observed_identity else None,
            )
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            fd = (
                anchor.open(path.name, flags)
                if anchor is not None
                else os.open(path, flags)
            )
        except (OSError, AuthoritativeResultError) as exc:
            raise AuthoritativeResultError(
                "authoritative result event ledger cannot be opened"
            ) from exc
        consumed = 0
        row_count = 0
        try:
            metadata = os.fstat(fd)
            identity = _identity(metadata)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_nlink != 1
                or (observed_identity is not None and identity != observed_identity)
                or (
                    expected_ledger_identity is not None
                    and identity != expected_ledger_identity
                )
            ):
                raise AuthoritativeResultError(
                    "authoritative result event ledger identity changed"
                )
            _assert_private_file_identity(path, fd, identity, "event ledger")
            with os.fdopen(fd, "rb", closefd=False) as handle:
                handle.seek(scan_offset)
                while handle.tell() < size:
                    if (
                        consumed >= RESULT_EVENT_SCAN_MAX_BYTES
                        or row_count >= RESULT_EVENT_SCAN_MAX_ROWS
                    ):
                        return (
                            False,
                            consumed,
                            row_count,
                            handle.tell(),
                            False,
                            None,
                            None,
                            None,
                            identity[0],
                            identity[1],
                        )
                    remaining = RESULT_EVENT_SCAN_MAX_BYTES - consumed
                    row_offset = handle.tell()
                    raw = handle.readline(remaining + 1)
                    consumed += len(raw)
                    if len(raw) > remaining:
                        raise AuthoritativeResultError(
                            "authoritative result event row exceeds its bound"
                        )
                    if not raw.endswith(b"\n"):
                        # An unterminated tail is not committed. The journal's
                        # next append will truncate it under the same file lock.
                        return (
                            False,
                            consumed,
                            row_count,
                            row_offset,
                            True,
                            None,
                            None,
                            None,
                            identity[0],
                            identity[1],
                        )
                    row_count += 1
                    try:
                        row = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise AuthoritativeResultError(
                            "authoritative result event ledger is malformed"
                        ) from exc
                    if not isinstance(row, dict):
                        raise AuthoritativeResultError(
                            "authoritative result event row is invalid"
                        )
                    if row.get("event") == event and row.get("mt_job_id") == job_id:
                        if (
                            row.get("session_id") != session_id
                            or row.get("result_bundle_sha256") != result_bundle_sha256
                            or (
                                event == "authoritative_result"
                                and row.get("manifest_sha256") != manifest_sha256
                            )
                        ):
                            raise AuthoritativeResultError(
                                "authoritative result event conflicts with result bytes"
                            )
                        return (
                            True,
                            consumed,
                            row_count,
                            handle.tell(),
                            True,
                            row_offset,
                            len(raw),
                            _sha256(raw),
                            identity[0],
                            identity[1],
                        )
        except OSError as exc:
            raise AuthoritativeResultError(
                "authoritative result event ledger cannot be read"
            ) from exc
        finally:
            try:
                if "identity" in locals():
                    _assert_private_file_identity(path, fd, identity, "event ledger")
            finally:
                os.close(fd)
    return (
        False,
        consumed,
        row_count,
        scan_offset + consumed,
        True,
        None,
        None,
        None,
        identity[0],
        identity[1],
    )


def _indexed_result_event_matches(
    directory: Path,
    stored: sqlite3.Row,
    *,
    anchor: _SessionAnchor,
) -> bool:
    event_length = stored["event_length"]
    event_offset = stored["event_offset"]
    event_sha256 = stored["event_sha256"]
    if (
        not isinstance(event_length, int)
        or event_length <= 0
        or event_length > RESULT_EVENT_SCAN_MAX_BYTES
        or not isinstance(event_offset, int)
        or event_offset < 0
        or not isinstance(event_sha256, str)
        or not _SHA256_RE.fullmatch(event_sha256)
        or not isinstance(stored["ledger_dev"], int)
        or not isinstance(stored["ledger_ino"], int)
    ):
        return False
    path = directory / "events.jsonl"
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = anchor.open(path.name, flags)
        try:
            metadata = os.fstat(fd)
            identity = _identity(metadata)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_nlink != 1
                or identity != (int(stored["ledger_dev"]), int(stored["ledger_ino"]))
                or metadata.st_size < event_offset + event_length
            ):
                return False
            _assert_private_file_identity(path, fd, identity, "event ledger")
            os.lseek(fd, event_offset, os.SEEK_SET)
            raw = os.read(fd, event_length)
            matched = len(raw) == event_length and _sha256(raw) == event_sha256
            _assert_private_file_identity(path, fd, identity, "event ledger")
            return matched
        finally:
            os.close(fd)
    except (OSError, AuthoritativeResultError):
        return False


def _result_event_projection(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    job_id: str,
    source_text: str,
    direction: str,
    event: str,
    result_bundle_sha256: str,
    manifest_sha256: str | None,
    require_materialized: bool,
) -> bool:
    _validate_lookup_inputs(
        session_id=session_id,
        job_id=job_id,
        source_text=source_text,
        direction=direction,
    )
    _validate_event_identity(
        event=event,
        result_bundle_sha256=result_bundle_sha256,
        manifest_sha256=manifest_sha256,
    )
    session = Path(directory)
    conn = _connect(session, session_id=session_id)
    try:
        conn.execute("BEGIN IMMEDIATE")
        _reconcile_or_checkpoint(conn, session)
        raw_result = _load_result_row(conn, job_id=job_id)
        if raw_result is None:
            raise AuthoritativeResultError(
                "authoritative result event has no result authority"
            )
        result = _row_dict(raw_result)
        _validate_row(
            result,
            session_id=session_id,
            job_id=job_id,
            source_text=source_text,
            direction=direction,
        )
        if (
            result["bundle_sha256"] != result_bundle_sha256
            or result.get("transcript_materialized") != 1
            or (
                event == "authoritative_result"
                and (
                    result.get("manifest_materialized") != 1
                    or result.get("manifest_sha256") != manifest_sha256
                )
            )
        ):
            raise AuthoritativeResultError(
                "authoritative result event does not match projected bytes"
            )
        stored = _load_result_event_row(conn, job_id=job_id, event=event)
        anchor = _connection_anchor(conn)
        reservation_needs_tail_repair = False
        if stored is None:
            (
                scan_offset,
                ledger_identity,
                boundary_proven,
            ) = _result_event_reservation_boundary(session, anchor=anchor)
            reservation_needs_tail_repair = not boundary_proven
            if ledger_identity is not None:
                _bind_connection_file(
                    conn,
                    session / "events.jsonl",
                    ledger_identity,
                    "event ledger",
                )
            conn.execute(
                "INSERT INTO result_events("
                "job_id,event,scan_offset,scan_cursor,"
                "result_bundle_sha256,manifest_sha256,ledger_dev,ledger_ino"
                ") VALUES(?,?,?,?,?,?,?,?)",
                (
                    job_id,
                    event,
                    scan_offset,
                    scan_offset,
                    result_bundle_sha256,
                    manifest_sha256,
                    ledger_identity[0] if ledger_identity else None,
                    ledger_identity[1] if ledger_identity else None,
                ),
            )
            stored = _load_result_event_row(conn, job_id=job_id, event=event)
        else:
            if (
                stored["result_bundle_sha256"] != result_bundle_sha256
                or stored["manifest_sha256"] != manifest_sha256
            ):
                raise AuthoritativeResultError(
                    "authoritative result event authority conflicts"
                )
        if int(stored["materialized"]) == 1:
            if not isinstance(stored["ledger_dev"], int) or not isinstance(
                stored["ledger_ino"], int
            ):
                raise AuthoritativeResultError(
                    "authoritative result event ledger identity is invalid"
                )
            _bind_connection_file(
                conn,
                session / "events.jsonl",
                (int(stored["ledger_dev"]), int(stored["ledger_ino"])),
                "event ledger",
            )
            if not _indexed_result_event_matches(
                session,
                stored,
                anchor=anchor,
            ):
                raise AuthoritativeResultError(
                    "authoritative result event index no longer matches ledger"
                )
            conn.execute("COMMIT")
            return True
        if reservation_needs_tail_repair and not require_materialized:
            # The append callback owns the identical journal lock and removes
            # the over-page torn tail.  Scanning it first would misclassify the
            # uncommitted fragment as an oversized committed row.
            conn.execute("COMMIT")
            return False
        scan_cursor = int(stored["scan_cursor"])
        expected_identity = None
        if stored["ledger_dev"] is not None or stored["ledger_ino"] is not None:
            if not isinstance(stored["ledger_dev"], int) or not isinstance(
                stored["ledger_ino"], int
            ):
                raise AuthoritativeResultError(
                    "authoritative result event ledger identity is invalid"
                )
            expected_identity = (int(stored["ledger_dev"]), int(stored["ledger_ino"]))
            _bind_connection_file(
                conn,
                session / "events.jsonl",
                expected_identity,
                "event ledger",
            )
        conn.execute("COMMIT")
        scan = _scan_result_event_projection(
            session,
            scan_offset=scan_cursor,
            session_id=session_id,
            job_id=job_id,
            event=event,
            result_bundle_sha256=result_bundle_sha256,
            manifest_sha256=manifest_sha256,
            anchor=anchor,
            expected_ledger_identity=expected_identity,
        )
        (
            found,
            _bytes_read,
            _rows_read,
            next_cursor,
            reached_end,
            event_offset,
            event_length,
            event_sha256,
            ledger_dev,
            ledger_ino,
        ) = scan
        if ledger_dev is not None or ledger_ino is not None:
            if not isinstance(ledger_dev, int) or not isinstance(ledger_ino, int):
                raise AuthoritativeResultError(
                    "authoritative result event ledger identity is invalid"
                )
            _bind_connection_file(
                conn,
                session / "events.jsonl",
                (ledger_dev, ledger_ino),
                "event ledger",
            )
        conn.execute("BEGIN IMMEDIATE")
        if found:
            conn.execute(
                "UPDATE result_events SET materialized=1,scan_cursor=?,"
                "event_offset=?,event_length=?,event_sha256=?,"
                "ledger_dev=?,ledger_ino=? WHERE job_id=? AND event=?",
                (
                    next_cursor,
                    event_offset,
                    event_length,
                    event_sha256,
                    ledger_dev,
                    ledger_ino,
                    job_id,
                    event,
                ),
            )
            conn.execute("COMMIT")
            return True
        conn.execute(
            "UPDATE result_events SET scan_cursor=?,ledger_dev=COALESCE("
            "ledger_dev,?),ledger_ino=COALESCE(ledger_ino,?) "
            "WHERE job_id=? AND event=?",
            (next_cursor, ledger_dev, ledger_ino, job_id, event),
        )
        conn.execute("COMMIT")
        if not reached_end:
            raise AuthoritativeResultRetry(
                "authoritative result event scan advanced; retry required"
            )
        if require_materialized:
            raise AuthoritativeResultError(
                "authoritative result event was not durably appended"
            )
        return False
    except BaseException:
        with contextlib.suppress(sqlite3.Error):
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def _result_event_needs_append(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    job_id: str,
    source_text: str,
    direction: str,
    event: str,
    result_bundle_sha256: str,
    manifest_sha256: str | None = None,
) -> bool:
    """Reserve a bounded tail boundary; return false if the event exists."""
    return not _result_event_projection(
        directory,
        session_id=session_id,
        job_id=job_id,
        source_text=source_text,
        direction=direction,
        event=event,
        result_bundle_sha256=result_bundle_sha256,
        manifest_sha256=manifest_sha256,
        require_materialized=False,
    )


def _confirm_result_event(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    job_id: str,
    source_text: str,
    direction: str,
    event: str,
    result_bundle_sha256: str,
    manifest_sha256: str | None = None,
) -> None:
    """Prove the exact event exists after the caller's durable append."""
    _result_event_projection(
        directory,
        session_id=session_id,
        job_id=job_id,
        source_text=source_text,
        direction=direction,
        event=event,
        result_bundle_sha256=result_bundle_sha256,
        manifest_sha256=manifest_sha256,
        require_materialized=True,
    )


def ensure_result_event(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    job_id: str,
    source_text: str,
    direction: str,
    event: str,
    result_bundle_sha256: str,
    append_event: Callable[[], None],
    manifest_sha256: str | None = None,
) -> None:
    """Append one result event exactly once under a crash-released lock."""
    _validate_lookup_inputs(
        session_id=session_id,
        job_id=job_id,
        source_text=source_text,
        direction=direction,
    )
    _validate_event_identity(
        event=event,
        result_bundle_sha256=result_bundle_sha256,
        manifest_sha256=manifest_sha256,
    )
    if not callable(append_event):
        raise AuthoritativeResultError("authoritative result event appender is invalid")
    session = Path(directory)
    from session_recovery import _journal_file_lock

    projection_lock = session / ".authoritative_result_event_projection"
    with _anchored_session(session, session_id) as anchor:
        with _journal_file_lock(str(projection_lock)):
            anchor.validate()
            if _result_event_needs_append(
                session,
                session_id=session_id,
                job_id=job_id,
                source_text=source_text,
                direction=direction,
                event=event,
                result_bundle_sha256=result_bundle_sha256,
                manifest_sha256=manifest_sha256,
            ):
                anchor.validate()
                append_event()
                anchor.validate()
            _confirm_result_event(
                session,
                session_id=session_id,
                job_id=job_id,
                source_text=source_text,
                direction=direction,
                event=event,
                result_bundle_sha256=result_bundle_sha256,
                manifest_sha256=manifest_sha256,
            )
            anchor.validate()


def verify_result(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    job_id: str,
    source_text: str,
    direction: str,
) -> bool:
    """Prove completion is bound to one exact result and both projections."""
    return (
        verified_completion_binding(
            directory,
            session_id=session_id,
            job_id=job_id,
            source_text=source_text,
            direction=direction,
        )
        is not None
    )


def summary_audio_bindings(
    directory: str | os.PathLike[str], *, session_id: str, transcript: bytes,
) -> dict[int, dict[str, Any]]:
    """Read exact materialized transcript/manifest bindings without repair writes."""
    session = Path(directory)
    bindings: dict[int, dict[str, Any]] = {}
    identities: dict[str, int] = {}
    claims: list[tuple[int, int]] = []
    with _anchored_session(session, session_id) as anchor:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            descriptor = anchor.open(DB_NAME, flags)
        except FileNotFoundError:
            return {}
        except AuthoritativeResultError as exc:
            if isinstance(exc.__cause__, FileNotFoundError):
                return {}
            raise
        raw = None
        try:
            identity = _identity(os.fstat(descriptor))
            _assert_private_file_identity(_db_path(session), descriptor, identity, "database")
            raw = sqlite3.connect(
                f"{_db_path(session).absolute().as_uri()}?mode=ro", uri=True,
                timeout=1.0, isolation_level=None,
            )
            raw.row_factory = sqlite3.Row
            conn = _AnchoredConnection(
                raw, anchor, owns_anchor=False, database_path=_db_path(session),
                database_descriptor=descriptor, database_identity=identity, owns_database=False,
            )
            with _sqlite_read_snapshot(conn, "summary_audio_bindings"):
                if _load_metadata_value(conn, "schema_version", maximum=16) != str(SCHEMA_VERSION):
                    raise AuthoritativeResultError("summary result schema is unsupported")
                _preflight_result_key_domain(conn, expected_session_id=session_id)
                ordinal = 0
                while True:
                    page = conn.execute(
                        f"SELECT rowid AS _locator,{_RESULT_PREFLIGHT_SELECT} FROM results "
                        "WHERE ordinal>? ORDER BY ordinal LIMIT ?",
                        (ordinal, PROJECTION_RECOVERY_MAX_ROWS),
                    ).fetchall()
                    if not page:
                        break
                    for metadata in page:
                        _preflight_result_metadata(metadata)
                        row = _row_dict(conn.execute(
                            "SELECT * FROM results WHERE rowid=?", (metadata["_locator"],),
                        ).fetchone())
                        _validate_row(row, session_id=session_id, job_id=row["job_id"],
                                      source_text=row["source_text"], direction=row["direction"])
                        ordinal = row["ordinal"]
                        utterance = row["utterance_id"]
                        identities[utterance] = identities.get(utterance, 0) + 1
                        offset, payload = row["transcript_offset"], row["transcript_payload"]
                        manifest = row.get("manifest_record")
                        if (not row["transcript_materialized"] or not row["manifest_materialized"]
                                or transcript[offset:offset + len(payload)] != payload
                                or not isinstance(manifest, dict)):
                            continue
                        claims.append((offset, offset + len(payload)))
                        if (not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", utterance)
                                or manifest.get("channel") not in ("mic", "system")):
                            continue
                        start, end = manifest.get("audio_start"), manifest.get("audio_end")
                        if (any(isinstance(value, bool) or not isinstance(value, (int, float))
                                for value in (start, end))
                                or not 0 <= start < end <= 8 * 3600 or end - start > 30
                                or not _projection_matches(session / "utterances.jsonl",
                                    row["manifest_offset"], row["manifest_payload"], anchor=anchor)):
                            continue
                        binding = dict(session_id=session_id, utterance_id=utterance,
                                       channel=manifest["channel"], audio_start=start, audio_end=end)
                        if isinstance(manifest.get("speaker"), str):
                            binding["speaker"] = manifest["speaker"]
                        bindings[offset] = binding
                conn.validate()
        except sqlite3.Error as exc:
            raise AuthoritativeResultError("summary result authority is unavailable") from exc
        finally:
            if raw is not None:
                raw.close()
            os.close(descriptor)
    ambiguous = set()
    furthest_end, furthest_offset = -1, None
    for start, end in sorted(claims):
        if start < furthest_end:
            ambiguous.update((start, furthest_offset))
        if end > furthest_end:
            furthest_end, furthest_offset = end, start
    return {offset: row for offset, row in bindings.items()
            if offset not in ambiguous and identities[row["utterance_id"]] == 1}


def stored_projection_baselines(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
) -> tuple[int, int] | None:
    """Return the immutable pre-authority counters without creating the DB."""
    _bounded_utf8(session_id, label="session identity", maximum=MAX_SESSION_ID_BYTES)
    session = Path(directory)
    try:
        _db_path(session).lstat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise AuthoritativeResultError(
            "authoritative result baseline database is unavailable"
        ) from exc
    conn = _connect(session, session_id=session_id)
    try:
        conn.execute("BEGIN")
        with _sqlite_read_snapshot(conn, "stored_projection_baselines"):
            values = {
                key: value
                for key in ("baseline_transcript_completed", "baseline_mt_completed")
                if (value := _load_metadata_value(conn, key, maximum=20)) is not None
            }
        if not values:
            return None
        if set(values) != {
            "baseline_transcript_completed",
            "baseline_mt_completed",
        }:
            raise AuthoritativeResultError(
                "authoritative result counter baseline is incomplete"
            )
        transcript = int(values["baseline_transcript_completed"])
        mt = int(values["baseline_mt_completed"])
        if (
            transcript < 0
            or mt < 0
            or transcript > MAX_COUNTER_VALUE
            or mt > MAX_COUNTER_VALUE
            or values["baseline_transcript_completed"] != str(transcript)
            or values["baseline_mt_completed"] != str(mt)
        ):
            raise AuthoritativeResultError(
                "authoritative result counter baseline is invalid"
            )
        conn.execute("COMMIT")
        return transcript, mt
    except (sqlite3.Error, TypeError, ValueError) as exc:
        with contextlib.suppress(sqlite3.Error, AuthoritativeResultError):
            conn.execute("ROLLBACK")
        raise AuthoritativeResultError(
            "authoritative result counter baseline is invalid"
        ) from exc
    except BaseException:
        with contextlib.suppress(sqlite3.Error, AuthoritativeResultError):
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def projection_counts(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
) -> tuple[int, int]:
    """Exact ledger targets: legacy baseline + committed DB projections."""
    _bounded_utf8(session_id, label="session identity", maximum=MAX_SESSION_ID_BYTES)
    session = Path(directory)
    conn = _connect(session, session_id=session_id)
    try:
        conn.execute("BEGIN")
        with _sqlite_read_snapshot(conn, "projection_counts"):
            values = {
                key: value
                for key in ("baseline_transcript_completed", "baseline_mt_completed")
                if (value := _load_metadata_value(conn, key, maximum=20)) is not None
            }
            if values and set(values) != {
                "baseline_transcript_completed",
                "baseline_mt_completed",
            }:
                raise AuthoritativeResultError(
                    "authoritative result counter baseline is incomplete"
                )
            transcript_raw = values.get("baseline_transcript_completed", "0")
            mt_raw = values.get("baseline_mt_completed", "0")
            transcript_base = int(transcript_raw)
            mt_base = int(mt_raw)
            if (
                transcript_base < 0
                or mt_base < 0
                or transcript_base > MAX_COUNTER_VALUE
                or mt_base > MAX_COUNTER_VALUE
                or transcript_raw != str(transcript_base)
                or mt_raw != str(mt_base)
            ):
                raise AuthoritativeResultError(
                    "authoritative result counter baseline is invalid"
                )
            _preflight_result_key_domain(conn, expected_session_id=session_id)
            invalid_flags = conn.execute(
                "SELECT 1 FROM results WHERE "
                "typeof(transcript_materialized)<>'integer' OR "
                "transcript_materialized NOT IN (0,1) OR "
                "typeof(manifest_materialized)<>'integer' OR "
                "manifest_materialized NOT IN (0,1) LIMIT 1"
            ).fetchone()
            if invalid_flags is not None:
                raise AuthoritativeResultError(
                    "authoritative result materialized flags are invalid"
                )
            transcript_new = int(
                conn.execute(
                    "SELECT COUNT(*) FROM results WHERE transcript_materialized=1"
                ).fetchone()[0]
            )
            mt_new = int(
                conn.execute(
                    "SELECT COUNT(*) FROM results WHERE manifest_materialized=1"
                ).fetchone()[0]
            )
            if (
                transcript_new < 0
                or mt_new < 0
                or transcript_new > MAX_COUNTER_VALUE - transcript_base
                or mt_new > MAX_COUNTER_VALUE - mt_base
            ):
                raise AuthoritativeResultError(
                    "authoritative result counters exceed their bound"
                )
            counts = transcript_base + transcript_new, mt_base + mt_new
        conn.execute("COMMIT")
        return counts
    except (sqlite3.Error, TypeError, ValueError, OverflowError) as exc:
        with contextlib.suppress(sqlite3.Error, AuthoritativeResultError):
            conn.execute("ROLLBACK")
        raise AuthoritativeResultError(
            "authoritative result counters are invalid"
        ) from exc
    except BaseException:
        with contextlib.suppress(sqlite3.Error, AuthoritativeResultError):
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()
