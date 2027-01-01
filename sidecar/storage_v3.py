"""D0.001 / D0.002 / D0.003 / D0.007 — session format v3.

This module is deliberately built ALONGSIDE `session_recovery.py`'s v2
`DurableSessionRecorder`, not as a replacement for it. v2 currently holds real,
irreplaceable meeting recordings and is covered by the existing suite; a
big-bang cutover of a storage layer is how user data gets destroyed. So:

* nothing here is wired into the live capture path;
* v2 remains the shipped format. The `session_v3_mirror` startup option enables v3
  and this module never changes that default;
* the v1 and v2 READERS are first-class, permanent, and never write back.

## What each item in this file is for

**`D0.001` complete v3 session schema.** The acceptance says *"Not 'additions';
all required fields defined"* — i.e. the master plan's §36.1 block is written
as a diff against v2 ("session.json additions") and that is explicitly not
acceptable. `SESSION_V3_FIELDS` below is therefore the WHOLE record: every
field, its type, whether it is required, and its baseline disposition. A
record with an unknown field or a missing required field is rejected, so the
schema cannot quietly drift back into being a pile of additions.

**`D0.002` v1/v2 readers and v3 writer.** v1 is the original
`SessionRecorder` layout (`recordings/<timestamp>/`, no `session.json` at
all), so its reader must SYNTHESISE a record from what is on disk. v2 is
`sessions/<uuid>/session.json` with `schema_version: 2`. Both are migrated on
READ into the v3 shape and returned in memory; `write_session_record()`
refuses to overwrite a legacy `session.json`, which is what makes "never
rewritten in place" a mechanical guarantee rather than a convention.

**`D0.003` single-writer append + `StorageCodec`.** `SingleWriterAppendLog`
takes an exclusive OS-level lock for its whole lifetime (so "single writer" is
enforced across processes, not just within one), frames every record through
`storage_codec`, fsyncs the file AND the parent directory, and heals a torn
tail by truncating to the last complete record before the first append. The
"no plaintext temp" clause is honoured by `atomic_write_record()`: the
temporary file is written through the SAME codec as the final file, so the
encrypted profile never lands cleartext on disk even transiently.

**`D0.007` session lifecycle reducer.** A pure `(state, event) -> outcome`
function with no I/O, so Start/Stop/reconnect idempotency is decided by a
table that can be exhaustively tested, instead of by the order in which
callbacks happened to fire.
"""
from __future__ import annotations

import datetime as _datetime
import json
import os
from startup_context import get_startup_context
import sys
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable

import storage_codec
import storage_faults
from storage_codec import (
    StorageCodec,
    StorageCodecError,
    encode_record,
    scan_stream,
)

try:                                        # POSIX; macOS is the target here
    import fcntl as _fcntl
except ImportError:                         # pragma: no cover - Windows is D0W
    _fcntl = None

SESSION_SCHEMA_VERSION = 3

_P_APPEND = storage_faults.register_point("log.append", byte_point=True)
_P_APPEND_FSYNC = storage_faults.register_point("log.fsync")
_P_LOG_CREATE = storage_faults.register_point("log.create")
_P_LOG_DIR_FSYNC = storage_faults.register_point("log.dir_fsync")
_P_ATOMIC_WRITE = storage_faults.register_point("atomic.write", byte_point=True)
_P_ATOMIC_FSYNC = storage_faults.register_point("atomic.fsync")
_P_ATOMIC_RENAME = storage_faults.register_point("atomic.rename")
_P_ATOMIC_DIR_FSYNC = storage_faults.register_point("atomic.dir_fsync")


class SessionSchemaError(ValueError):
    """A record that does not satisfy the v3 schema. Never written."""


class SessionStorageError(RuntimeError):
    """A durable write or read failed in a way the caller must surface."""


class WriterConflict(SessionStorageError):
    """Another writer already holds this log. Fail closed: two appenders to one
    append-only file is exactly how a journal ends up unreplayable."""


# --------------------------------------------------------------------------
# Durable I/O primitives.
# --------------------------------------------------------------------------

def fsync_dir(path: str) -> None:
    """Make a directory entry itself durable.

    Creating or renaming a file is a directory mutation; fsyncing the FILE does
    not make its name durable. Without this, a crash can leave a session
    directory in which the journal exists in the inode table but not in any
    directory, i.e. an unrecoverable meeting.
    """
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:                          # pragma: no cover - platform
        return
    try:
        os.fsync(fd)
    except OSError:                          # pragma: no cover - some FSes
        pass
    finally:
        os.close(fd)


def _write_all(fd: int, data: bytes, point: str) -> int:
    """Write bytes, honouring an injected short write (D0.012a).

    Returns the number of bytes actually written. Callers must treat a short
    return as a torn record, which is precisely the condition the append log's
    tail healing exists to survive.
    """
    budget = storage_faults.write_budget(point, len(data))
    view = data[:budget]
    written = 0
    while written < len(view):
        written += os.write(fd, view[written:])
    return written


def atomic_write_record(path: str, payload: bytes, codec: StorageCodec, *,
                        sequence: int = 1) -> None:
    """Replace `path` with one framed record, atomically and durably.

    D0.003's "no plaintext temp": the temp file is written through the same
    codec as the destination, so under the encrypted profile there is no
    window in which cleartext meeting content exists on disk. Writing the temp
    in the clear "because it gets renamed anyway" is the exact anti-pattern
    the acceptance names.
    """
    directory = os.path.dirname(os.path.abspath(path)) or "."
    tmp = f"{path}.tmp-{os.getpid()}"
    blob = encode_record(codec, sequence, payload)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        storage_faults.checkpoint(_P_ATOMIC_WRITE)
        written = _write_all(fd, blob, _P_ATOMIC_WRITE)
        storage_faults.checkpoint(_P_ATOMIC_FSYNC)
        os.fsync(fd)
    finally:
        os.close(fd)
    if written != len(blob):
        os.unlink(tmp)
        raise SessionStorageError(
            f"short write to {path}: {written}/{len(blob)} bytes")
    storage_faults.checkpoint(_P_ATOMIC_RENAME)
    os.replace(tmp, path)
    storage_faults.checkpoint(_P_ATOMIC_DIR_FSYNC)
    fsync_dir(directory)


def read_atomic_record(path: str, codec: StorageCodec) -> bytes | None:
    """Read back an `atomic_write_record` file. None when absent."""
    try:
        with open(path, "rb") as handle:
            blob = handle.read()
    except FileNotFoundError:
        return None
    scan = scan_stream(codec, blob, strict_sequence=False)
    if not scan.records:
        return None
    return scan.records[-1].payload


# --------------------------------------------------------------------------
# D0.003 — the single-writer append-only log.
# --------------------------------------------------------------------------

@dataclass
class TailRepair:
    """What opening the log had to discard, and why. Surfaced (never
    swallowed) so a session that lost its last append says so."""

    dropped_bytes: int = 0
    reason: str | None = None

    @property
    def occurred(self) -> bool:
        return self.dropped_bytes > 0


class SingleWriterAppendLog:
    """One process, one open handle, append-only, fsynced, torn-tail healing.

    The exclusive `flock` is held for the object's whole lifetime rather than
    per append. A lock taken and released around each write would still allow
    two writers to interleave whole records, and interleaved sequence numbers
    make the journal unreplayable — which defeats the point of having one.
    """

    def __init__(self, path: str, codec: StorageCodec, *,
                 create: bool = True, repair_tail: bool = True):
        self.path = os.path.abspath(path)
        self.codec = codec
        self.repair = TailRepair()
        self._sequence = 0
        self._closed = False
        directory = os.path.dirname(self.path) or "."
        existed = os.path.exists(self.path)
        if not existed and not create:
            raise SessionStorageError(f"append log does not exist: {self.path}")
        flags = os.O_RDWR | (os.O_CREAT if create else 0)
        storage_faults.checkpoint(_P_LOG_CREATE)
        self._fd = os.open(self.path, flags, 0o600)
        try:
            self._lock()
            if not existed:
                # The file's NAME must be durable before anything trusts it.
                storage_faults.checkpoint(_P_LOG_DIR_FSYNC)
                fsync_dir(directory)
            if repair_tail:
                self._heal_tail()
            else:
                self._sequence = len(self.read_all())
        except BaseException:
            os.close(self._fd)
            raise

    # -- locking ---------------------------------------------------------
    def _lock(self) -> None:
        if _fcntl is None:                   # pragma: no cover - Windows is D0W
            return
        try:
            _fcntl.flock(self._fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        except OSError as exc:
            raise WriterConflict(
                f"another writer holds {self.path}") from exc

    # -- tail healing ----------------------------------------------------
    def _heal_tail(self) -> None:
        os.lseek(self._fd, 0, os.SEEK_SET)
        blob = _read_fd(self._fd)
        scan = scan_stream(self.codec, blob)
        self._sequence = len(scan.records)
        if scan.torn_bytes:
            # Truncating is the only correct move: the fragment was never
            # fsynced, so nothing was ever told it existed, and leaving it in
            # place would make the NEXT append unparseable.
            os.ftruncate(self._fd, scan.good_bytes)
            os.fsync(self._fd)
            self.repair = TailRepair(dropped_bytes=scan.torn_bytes,
                                     reason=scan.torn_reason)
        os.lseek(self._fd, 0, os.SEEK_END)

    # -- append ----------------------------------------------------------
    def append(self, payload: bytes) -> int:
        """Durably append one record. Returns its sequence number.

        Returning only after fsync is the contract every caller depends on: an
        id handed back from here means the record is on stable storage, so a
        crash-recovery pass is entitled to assume it exists.
        """
        if self._closed:
            raise SessionStorageError("append on a closed log")
        sequence = self._sequence + 1
        blob = encode_record(self.codec, sequence, payload)
        os.lseek(self._fd, 0, os.SEEK_END)
        storage_faults.checkpoint(_P_APPEND)
        written = _write_all(self._fd, blob, _P_APPEND)
        if written != len(blob):
            # A short write leaves a fragment. Heal immediately so the log is
            # never left in a state where the next append fuses onto it.
            os.ftruncate(self._fd, os.lseek(self._fd, 0, os.SEEK_END) - written)
            os.fsync(self._fd)
            raise SessionStorageError(
                f"short append to {self.path}: {written}/{len(blob)} bytes")
        storage_faults.checkpoint(_P_APPEND_FSYNC)
        os.fsync(self._fd)
        self._sequence = sequence
        return sequence

    def append_json(self, obj: dict) -> int:
        return self.append(canonical_json_bytes(obj))

    # -- read ------------------------------------------------------------
    def read_all(self) -> list[bytes]:
        position = os.lseek(self._fd, 0, os.SEEK_CUR)
        try:
            os.lseek(self._fd, 0, os.SEEK_SET)
            blob = _read_fd(self._fd)
        finally:
            os.lseek(self._fd, position, os.SEEK_SET)
        return [record.payload for record in scan_stream(self.codec, blob).records]

    @property
    def sequence(self) -> int:
        return self._sequence

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if _fcntl is not None:
                _fcntl.flock(self._fd, _fcntl.LOCK_UN)
        finally:
            os.close(self._fd)

    def __enter__(self) -> "SingleWriterAppendLog":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _read_fd(fd: int) -> bytes:
    chunks: list[bytes] = []
    while True:
        chunk = os.read(fd, 1 << 20)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)


def read_log(path: str, codec: StorageCodec) -> tuple[list[bytes], TailRepair]:
    """Read a log WITHOUT taking the writer lock or modifying it.

    Recovery and projection rebuilds are readers; making them take the writer
    lock would mean a crashed process's stale lock blocks recovery, which is
    the opposite of what recovery is for.
    """
    try:
        with open(path, "rb") as handle:
            blob = handle.read()
    except FileNotFoundError:
        return [], TailRepair()
    scan = scan_stream(codec, blob)
    repair = TailRepair(dropped_bytes=scan.torn_bytes, reason=scan.torn_reason)
    return [record.payload for record in scan.records], repair


def canonical_json_bytes(obj: Any) -> bytes:
    """The declared encoding for every JSON record in this layer.

    `sort_keys` + no whitespace + `ensure_ascii=False` makes the byte string a
    pure function of the object, which is what `D0.005`'s "journal replay
    byte-stable within declared encoding" is asserting. `ensure_ascii=False`
    matters specifically here: Korean meeting content escaped to `\\uXXXX`
    would triple the size of every transcript record.
    """
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


# --------------------------------------------------------------------------
# D0.001 — the complete v3 session schema.
# --------------------------------------------------------------------------

LIFECYCLE_STATES = (
    "starting", "recording", "paused", "quiescing", "sealed", "finalizing",
    "complete", "complete_degraded", "failed",
)
TERMINAL_STATES = frozenset({"complete", "complete_degraded", "failed"})

PHASES = ("capture", "final_asr", "final_mt", "audio_encode", "diarization",
          "summary", "ledger")

MEETING_TYPES = ("quality_review", "change_control", "daily_production",
                 "supplier", "maintenance", "other")

IDENTITY_STATUSES = ("unconfirmed", "human_confirmed")

LEDGER_REVIEW_STATES = ("pending", "in_review", "approved")

ARTIFACT_NAMES = ("asr", "mt", "transcript", "summary", "ledger")
ARTIFACT_STATUSES = ("pending", "in_progress", "complete", "deferred",
                     "failed", "disabled")

CHANNELS = ("mic", "system")


@dataclass(frozen=True)
class FieldSpec:
    """One field of the v3 record.

    `baseline` is what `D0.001`'s "baseline disposition proven" asks for: for
    every field, the value a session gets when nothing sets it, written down
    once and asserted by the test suite. Without this, "optional" degenerates
    into "sometimes absent, sometimes null, sometimes empty string" and no
    reader can be written against it.
    """

    name: str
    types: tuple[type, ...]
    required: bool
    baseline: Any
    note: str = ""


def _spec(name, types, required, baseline, note=""):
    return FieldSpec(name, types if isinstance(types, tuple) else (types,),
                     required, baseline, note)


SESSION_V3_FIELDS: tuple[FieldSpec, ...] = (
    # --- identity and provenance ---------------------------------------
    _spec("schema_version", int, True, SESSION_SCHEMA_VERSION),
    _spec("session_id", str, True, None, "uuid4, assigned at start"),
    _spec("created_at", str, True, None, "RFC3339 UTC"),
    _spec("updated_at", str, True, None, "RFC3339 UTC"),
    _spec("app_version", str, True, "0.1.0"),
    _spec("runtime_version", str, True, None, "python version at capture"),
    _spec("boot_id", str, True, None, "opaque; scopes monotonic timestamps"),
    _spec("process_epoch", str, True, None, "uuid4 per sidecar process"),
    _spec("content_version", int, True, 1, "bumped on every content mutation"),
    # --- capture configuration -----------------------------------------
    _spec("mode", str, True, "meeting"),
    _spec("language_policy", str, True, "auto"),
    _spec("sample_rate", int, True, 16000),
    _spec("channels", list, True, list(CHANNELS)),
    _spec("channel_sample_counts", dict, True, {c: 0 for c in CHANNELS}),
    _spec("storage_profile", str, True, storage_codec.DEFAULT_STORAGE_PROFILE,
          "which StorageCodec wrote this session's records"),
    # --- lifecycle ------------------------------------------------------
    _spec("lifecycle_state", str, True, "starting"),
    _spec("phase", str, True, "capture"),
    _spec("capture_epoch", int, True, 1,
          "increments on each resume; pins evidence spans to a timeline"),
    _spec("artifact_status", dict, True, None),
    _spec("recoverable_work", list, True, []),
    _spec("capture_faults", list, True, []),
    _spec("processing_faults", list, True, []),
    _spec("audio_write_error", (str, type(None)), False, None),
    _spec("stop_reason_code", (str, type(None)), False, None),
    # --- meeting context (master plan §36.1) ----------------------------
    _spec("title", str, False, ""),
    _spec("project_id", (str, type(None)), False, None),
    _spec("meeting_type", str, False, "other"),
    _spec("customer", (str, type(None)), False, None),
    _spec("supplier", (str, type(None)), False, None),
    _spec("plant", (str, type(None)), False, None),
    _spec("part_numbers", list, False, []),
    _spec("documents", list, False, []),
    _spec("participants", list, False, []),
    # --- governance -----------------------------------------------------
    _spec("classification", str, False, "company_confidential"),
    _spec("retention_profile", str, False, "until_user_deletes",
          "matches session_context.RetentionPolicy's real behaviour"),
    _spec("consent_policy_id", (str, type(None)), False, None),
    _spec("consent_record_id", (str, type(None)), False, None),
    _spec("ledger_review_state", str, False, "pending"),
    _spec("approved_by", (str, type(None)), False, None),
    _spec("approved_at", (str, type(None)), False, None),
    # --- model provenance ------------------------------------------------
    _spec("model_provenance", dict, True, None),
    # --- migration bookkeeping -------------------------------------------
    _spec("migrated_from", (int, type(None)), False, None,
          "set by the v1/v2 readers; never written by a native v3 session"),
    _spec("source_layout", (str, type(None)), False, None,
          "where a migrated record was read from; diagnostic only"),
)

SESSION_V3_FIELD_MAP = {spec.name: spec for spec in SESSION_V3_FIELDS}
REQUIRED_V3_FIELDS = tuple(s.name for s in SESSION_V3_FIELDS if s.required)

MODEL_PROVENANCE_KEYS = ("asr_digest", "mt_digest", "extractor_digest",
                         "prompt_version", "validator_version",
                         "glossary_digest")


def _now() -> str:
    return _datetime.datetime.now(_datetime.timezone.utc).isoformat()


OPTIONAL_POST_JOBS = frozenset({"minutes", "open_items", "meeting_memory"})


def summary_choice_ready(state: dict) -> bool:
    """Unknown summary authority never authorizes optional creation."""
    jobs = state.get("post_jobs")
    return isinstance(jobs, dict) and jobs.get("summary") in (
        "complete", "failed", "disabled"
    )


def post_job_requested(state: dict, kind: str) -> bool:
    """Persistent preferences and legacy queues are not a per-meeting choice."""
    if kind not in OPTIONAL_POST_JOBS:
        return True
    post_job_requests = state.get("post_job_requests")
    return (
        isinstance(post_job_requests, dict)
        and isinstance(post_job_requests.get(kind), str)
        and bool(post_job_requests[kind].strip())
    )


def auto_summary_enabled() -> bool:
    """Resolve the startup policy used by both recording formats."""
    return get_startup_context().auto_summary


def initial_artifact_status() -> dict:
    """Baseline disposition for the artifact ledger.

    `summary` starts `disabled` only when explicitly opted out
    (`auto_summary=false` in startup context). The default is on,
    since the owner requirement (summary shown at meeting end) cannot be met
    by a flag that defaults off. `ledger` starts complete because the events
    journal is created and fsynced before the session is acknowledged, so it
    genuinely exists by then.
    """
    def entry(status):
        return {'status': status, 'expected': 0, 'completed': 0}
    return {
        "asr": entry("pending"),
        "mt": entry("pending"),
        "transcript": entry("pending"),
        "summary": entry("deferred" if auto_summary_enabled() else "disabled"),
        "ledger": {"status": "complete", "expected": 1, "completed": 1},
    }


def initial_model_provenance() -> dict:
    return {
        "asr_digest": get_startup_context().models.asr_digest,
        "mt_digest": get_startup_context().models.llm_digest,
        "extractor_digest": "unknown",
        "prompt_version": "unknown",
        "validator_version": "unknown",
        "glossary_digest": "unknown",
    }


def new_session_record(session_id: str | None = None, *, mode: str = "meeting",
                       language_policy: str = "auto",
                       storage_profile: str | None = None,
                       boot_id: str | None = None,
                       process_epoch: str | None = None,
                       **context: Any) -> dict:
    """A complete, valid v3 record at its baseline disposition."""
    now = _now()
    record: dict[str, Any] = {}
    for spec in SESSION_V3_FIELDS:
        if spec.baseline is None and spec.required:
            continue
        record[spec.name] = (list(spec.baseline) if isinstance(spec.baseline, list)
                             else dict(spec.baseline) if isinstance(spec.baseline, dict)
                             else spec.baseline)
    record.update({
        "schema_version": SESSION_SCHEMA_VERSION,
        "session_id": session_id or str(uuid.uuid4()),
        "created_at": now,
        "updated_at": now,
        "runtime_version": sys.version.split()[0],
        "app_version": get_startup_context().app_version,
        "boot_id": boot_id or _boot_id(),
        "process_epoch": process_epoch or str(uuid.uuid4()),
        "mode": mode,
        "language_policy": language_policy,
        "storage_profile": storage_codec.storage_profile(storage_profile),
        "artifact_status": initial_artifact_status(),
        "model_provenance": initial_model_provenance(),
    })
    for key, value in context.items():
        if key not in SESSION_V3_FIELD_MAP:
            raise SessionSchemaError(f"unknown v3 session field: {key!r}")
        record[key] = value
    validate_session_record(record)
    return record


_BOOT_ID: str | None = None


def _boot_id() -> str:
    """An id that is stable for this process's boot and meaningless across
    reboots. Monotonic timestamps recorded under one boot_id must never be
    compared to another's — the master plan says so explicitly, and this is
    the value that makes the rule checkable."""
    global _BOOT_ID
    if _BOOT_ID is None:
        try:
            _BOOT_ID = str(uuid.UUID(bytes=os.urandom(16)))
        except Exception:                     # pragma: no cover - defensive
            _BOOT_ID = str(uuid.uuid4())
    return _BOOT_ID


def validate_session_record(record: Any) -> None:
    """Fail closed on anything that is not exactly a v3 record."""
    if not isinstance(record, dict):
        raise SessionSchemaError(
            f"session record is not an object: {type(record).__name__}")
    if record.get("schema_version") != SESSION_SCHEMA_VERSION:
        raise SessionSchemaError(
            f"not a v3 record: schema_version={record.get('schema_version')!r}")
    unknown = sorted(set(record) - set(SESSION_V3_FIELD_MAP))
    if unknown:
        raise SessionSchemaError(f"unknown v3 session fields: {unknown}")
    missing = [name for name in REQUIRED_V3_FIELDS if name not in record]
    if missing:
        raise SessionSchemaError(f"missing required v3 fields: {missing}")
    for name, value in record.items():
        spec = SESSION_V3_FIELD_MAP[name]
        if isinstance(value, bool) and bool not in spec.types:
            raise SessionSchemaError(f"{name} must not be a bool")
        if not isinstance(value, spec.types):
            raise SessionSchemaError(
                f"{name} must be {'/'.join(t.__name__ for t in spec.types)}, "
                f"got {type(value).__name__}")
    if record["lifecycle_state"] not in LIFECYCLE_STATES:
        raise SessionSchemaError(
            f"invalid lifecycle_state: {record['lifecycle_state']!r}")
    if record["phase"] not in PHASES:
        raise SessionSchemaError(f"invalid phase: {record['phase']!r}")
    if record.get("meeting_type", "other") not in MEETING_TYPES:
        raise SessionSchemaError(
            f"invalid meeting_type: {record.get('meeting_type')!r}")
    if record.get("ledger_review_state", "pending") not in LEDGER_REVIEW_STATES:
        raise SessionSchemaError("invalid ledger_review_state")
    if int(record["capture_epoch"]) < 1:
        raise SessionSchemaError("capture_epoch starts at 1")
    _validate_artifacts(record["artifact_status"])
    _validate_counts(record["channel_sample_counts"])
    _validate_participants(record.get("participants", []))
    provenance = record["model_provenance"]
    missing_prov = [k for k in MODEL_PROVENANCE_KEYS if k not in provenance]
    if missing_prov:
        raise SessionSchemaError(f"model_provenance missing {missing_prov}")


def _validate_artifacts(artifacts: Any) -> None:
    if not isinstance(artifacts, dict) or set(artifacts) != set(ARTIFACT_NAMES):
        raise SessionSchemaError(
            f"artifact_status must have exactly {list(ARTIFACT_NAMES)}")
    for name, entry in artifacts.items():
        if not isinstance(entry, dict):
            raise SessionSchemaError(f"artifact_status.{name} is not an object")
        if entry.get("status") not in ARTIFACT_STATUSES:
            raise SessionSchemaError(
                f"artifact_status.{name}.status invalid: {entry.get('status')!r}")
        for count in ("expected", "completed"):
            value = entry.get(count)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise SessionSchemaError(
                    f"artifact_status.{name}.{count} must be a non-negative int")


def _validate_counts(counts: Any) -> None:
    if not isinstance(counts, dict):
        raise SessionSchemaError("channel_sample_counts must be an object")
    for channel, value in counts.items():
        if channel not in CHANNELS:
            raise SessionSchemaError(f"unknown channel: {channel!r}")
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise SessionSchemaError(
                f"channel_sample_counts.{channel} must be a non-negative int")


def _validate_participants(participants: Any) -> None:
    if not isinstance(participants, list):
        raise SessionSchemaError("participants must be a list")
    for entry in participants:
        if not isinstance(entry, dict):
            raise SessionSchemaError("participant entries must be objects")
        if not entry.get("participant_id"):
            raise SessionSchemaError("participant is missing participant_id")
        status = entry.get("identity_status", "unconfirmed")
        if status not in IDENTITY_STATUSES:
            # Fail closed: an unrecognised identity status must not be read as
            # "confirmed", because confirmed identities drive speaker labels
            # that end up in an exported meeting record.
            raise SessionSchemaError(f"invalid identity_status: {status!r}")


# --------------------------------------------------------------------------
# D0.002 — v1 / v2 readers and the v3 writer.
# --------------------------------------------------------------------------

SESSION_RECORD_NAME = "session.json"
V3_RECORD_NAME = "session.v3"


def detect_session_format(directory: str) -> int | None:
    """1, 2, 3, or None when the directory is not a session at all.

    v1 has no `session.json` — it is recognised by the artefacts the original
    `SessionRecorder` produced. That is why this is a directory probe rather
    than a version field lookup.
    """
    if not os.path.isdir(directory):
        return None
    if os.path.isfile(os.path.join(directory, V3_RECORD_NAME)):
        return 3
    record_path = os.path.join(directory, SESSION_RECORD_NAME)
    if os.path.isfile(record_path):
        try:
            with open(record_path, encoding="utf-8") as handle:
                raw = json.load(handle)
        except (OSError, ValueError):
            return None
        version = raw.get("schema_version") if isinstance(raw, dict) else None
        if version in (1, 2, 3):
            return int(version)
        return 2 if isinstance(raw, dict) else None
    v1_markers = ("transcript.txt", "audio.wav", "audio.mp3",
                  "utterances.jsonl", "mic.pcm", "system.pcm")
    if any(os.path.isfile(os.path.join(directory, name)) for name in v1_markers):
        return 1
    return None


def read_session_record(directory: str, *, codec: StorageCodec | None = None
                        ) -> dict:
    """Read a session of ANY version into the v3 shape, in memory only.

    Migration happens on read and the result is deliberately NOT written back.
    An old session's `session.json` is the record of what that meeting
    actually was; rewriting it to satisfy a newer schema destroys evidence and
    risks corrupting a recording that is currently readable.
    """
    version = detect_session_format(directory)
    if version is None:
        raise SessionStorageError(f"not a Malbit session directory: {directory}")
    if version == 3:
        codec = codec or storage_codec.select_codec()
        payload = read_atomic_record(os.path.join(directory, V3_RECORD_NAME), codec)
        if payload is None:
            raise SessionStorageError(f"v3 record unreadable: {directory}")
        record = json.loads(payload.decode("utf-8"))
        validate_session_record(record)
        return record
    if version == 2:
        return _read_v2(directory)
    return _read_v1(directory)


def _read_v2(directory: str) -> dict:
    with open(os.path.join(directory, SESSION_RECORD_NAME), encoding="utf-8") as h:
        raw = json.load(h)
    record = new_session_record(
        session_id=str(raw.get("session_id") or os.path.basename(directory)),
        mode=str(raw.get("mode") or "meeting"),
        language_policy=str(raw.get("language_policy") or "auto"),
        storage_profile="plaintext",     # v2 never encrypted anything
    )
    record["created_at"] = str(raw.get("created_at") or record["created_at"])
    record["updated_at"] = str(raw.get("updated_at") or record["updated_at"])
    record["app_version"] = str(raw.get("app_version") or record["app_version"])
    record["runtime_version"] = str(
        raw.get("runtime_version") or record["runtime_version"])
    counts = raw.get("channel_sample_counts") or {}
    record["channel_sample_counts"] = {
        channel: int(counts.get(channel, 0) or 0) for channel in CHANNELS}
    state = str(raw.get("lifecycle_state") or "failed")
    # An unknown state from a newer or damaged writer must not be guessed at
    # as "complete": that would tell the user their meeting finished when it
    # may not have. `failed` is the fail-closed reading.
    record["lifecycle_state"] = state if state in LIFECYCLE_STATES else "failed"
    phase = str(raw.get("phase") or "capture")
    record["phase"] = phase if phase in PHASES else "capture"
    artifacts = raw.get("artifact_status")
    if isinstance(artifacts, dict):
        merged = initial_artifact_status()
        for name in ARTIFACT_NAMES:
            entry = artifacts.get(name)
            if isinstance(entry, dict) and entry.get("status") in ARTIFACT_STATUSES:
                merged[name] = {
                    "status": entry["status"],
                    "expected": max(0, int(entry.get("expected", 0) or 0)),
                    "completed": max(0, int(entry.get("completed", 0) or 0)),
                }
        record["artifact_status"] = merged
    work = raw.get("recoverable_work")
    record["recoverable_work"] = [str(item) for item in work] if isinstance(
        work, list) else []
    models = raw.get("models") or {}
    record["model_provenance"] = {
        **initial_model_provenance(),
        "asr_digest": str(models.get("whisper", "unknown")),
        "mt_digest": str(models.get("qwen", "unknown")),
    }
    if raw.get("audio_write_error"):
        record["audio_write_error"] = str(raw["audio_write_error"])
    record["migrated_from"] = 2
    record["source_layout"] = SESSION_RECORD_NAME
    validate_session_record(record)
    return record


def _read_v1(directory: str) -> dict:
    """Synthesise a v3 record from a pre-`session.json` recording folder.

    There is no metadata to migrate — v1 stored none — so everything except
    what can be MEASURED from the files is left at its baseline. Sample counts
    come from the `.pcm` sizes, which is the only honest source; where a v1
    session was cleanly stopped the `.pcm` files were deleted, so the counts
    read 0 and `audio.wav` is the evidence the audio exists. That is stated
    rather than papered over with a guess.
    """
    session_id = os.path.basename(os.path.abspath(directory))
    record = new_session_record(session_id=session_id, mode="meeting",
                                storage_profile="plaintext")
    counts: dict[str, int] = {}
    for channel in CHANNELS:
        pcm = os.path.join(directory, f"{channel}.pcm")
        counts[channel] = (os.path.getsize(pcm) // 2) if os.path.isfile(pcm) else 0
    record["channel_sample_counts"] = counts
    has_audio = any(os.path.isfile(os.path.join(directory, name))
                    for name in ("audio.wav", "audio.mp3", "mic.wav"))
    has_transcript = os.path.isfile(os.path.join(directory, "transcript.txt"))
    clean_stop = has_audio and not any(counts.values())
    record["lifecycle_state"] = "complete" if clean_stop else "complete_degraded"
    record["artifact_status"]["transcript"] = {
        "status": "complete" if has_transcript else "failed",
        "expected": 1, "completed": 1 if has_transcript else 0,
    }
    if not clean_stop:
        # Leftover .pcm with no wav is exactly the crashed-session signature
        # `recover_orphaned_sessions` was written for; name it so a reader
        # knows the audio is present but was never finalised.
        record["recoverable_work"] = ["audio_encode"]
        record["capture_faults"] = ["v1_session_never_cleanly_stopped"]
    try:
        stat = os.stat(directory)
        stamp = _datetime.datetime.fromtimestamp(
            stat.st_mtime, _datetime.timezone.utc).isoformat()
        record["created_at"] = stamp
        record["updated_at"] = stamp
    except OSError:                            # pragma: no cover - defensive
        pass
    record["migrated_from"] = 1
    record["source_layout"] = "recordings/<timestamp>"
    validate_session_record(record)
    return record


def write_session_record(directory: str, record: dict, *,
                         codec: StorageCodec | None = None) -> None:
    """Write a v3 record, refusing to touch anything a legacy reader owns.

    This is the mechanical half of "never rewritten in place": v3 lives in its
    own file (`session.v3`), and the writer refuses outright if the directory
    already holds a v1/v2 layout. There is no code path in this module that
    can overwrite an existing `session.json`.
    """
    validate_session_record(record)
    existing = detect_session_format(directory)
    if existing in (1, 2):
        raise SessionStorageError(
            f"refusing to write v3 into a v{existing} session directory "
            f"({directory}); legacy sessions are read-only forever")
    os.makedirs(directory, mode=0o700, exist_ok=True)
    try:
        os.chmod(directory, 0o700)
    except OSError:                            # pragma: no cover - platform
        pass
    codec = codec or storage_codec.select_codec()
    record = dict(record)
    record["updated_at"] = _now()
    atomic_write_record(os.path.join(directory, V3_RECORD_NAME),
                        canonical_json_bytes(record), codec)


# --------------------------------------------------------------------------
# D0.007 — the session lifecycle reducer.
# --------------------------------------------------------------------------

LIFECYCLE_TRANSITIONS: dict[str, frozenset[str]] = {
    "starting": frozenset({"recording", "failed"}),
    "recording": frozenset({"paused", "quiescing", "failed"}),
    "paused": frozenset({"recording", "quiescing", "failed"}),
    "quiescing": frozenset({"sealed", "failed"}),
    "sealed": frozenset({"finalizing", "failed"}),
    "finalizing": frozenset({"complete", "complete_degraded", "failed"}),
    "complete": frozenset(),
    "complete_degraded": frozenset(),
    "failed": frozenset(),
}

LIFECYCLE_COMMANDS = ("start", "pause", "resume", "stop", "seal", "finalize",
                      "complete", "degrade", "fail", "reconnect")

# Commands that are a NO-OP once the session has moved past them. This table
# is what makes Start/Stop/reconnect idempotent (D0.007): a duplicated Start
# from a reconnecting client, or a second Stop from an impatient user, must
# not corrupt a session or produce a second acknowledgement path.
_IDEMPOTENT_WHEN = {
    "start": frozenset({"recording"}),
    "pause": frozenset({"paused"}),
    "resume": frozenset({"recording"}),
    "stop": frozenset({"quiescing", "sealed", "finalizing"}) | TERMINAL_STATES,
    "seal": frozenset({"sealed", "finalizing"}) | TERMINAL_STATES,
    "finalize": frozenset({"finalizing"}) | TERMINAL_STATES,
    "complete": frozenset({"complete"}),
    "degrade": frozenset({"complete_degraded"}),
    "fail": frozenset({"failed"}),
}

_COMMAND_TARGET = {
    "start": "recording",
    "pause": "paused",
    "resume": "recording",
    "stop": "quiescing",
    "seal": "sealed",
    "finalize": "finalizing",
    "complete": "complete",
    "degrade": "complete_degraded",
    "fail": "failed",
}


@dataclass(frozen=True)
class LifecycleOutcome:
    """Result of applying one command. `state` is always the state to use
    next, so a caller cannot accidentally act on a rejected transition."""

    state: str
    capture_epoch: int
    applied: bool
    reason: str          # "applied" | "idempotent" | "illegal" | "unknown"
    detail: str = ""

    @property
    def rejected(self) -> bool:
        return not self.applied and self.reason in ("illegal", "unknown")


def apply_lifecycle(state: str, command: str, *, capture_epoch: int = 1
                    ) -> LifecycleOutcome:
    """Pure reducer. No I/O, no clocks, no globals.

    `reconnect` deliberately never changes lifecycle state: a client
    reconnecting to a live session is not an event in the session's life, and
    treating it as one is how a reconnect storm ends a recording.
    """
    if state not in LIFECYCLE_STATES:
        return LifecycleOutcome("failed", capture_epoch, False, "unknown",
                                f"unknown state {state!r}")
    if command not in LIFECYCLE_COMMANDS:
        return LifecycleOutcome(state, capture_epoch, False, "unknown",
                                f"unknown command {command!r}")
    if command == "reconnect":
        return LifecycleOutcome(state, capture_epoch, False, "idempotent",
                                "reconnect does not change lifecycle")
    if state in _IDEMPOTENT_WHEN.get(command, frozenset()):
        return LifecycleOutcome(state, capture_epoch, False, "idempotent",
                                f"{command} already satisfied by {state}")
    target = _COMMAND_TARGET[command]
    if target not in LIFECYCLE_TRANSITIONS[state]:
        return LifecycleOutcome(state, capture_epoch, False, "illegal",
                                f"{state} -> {target} is not a legal transition")
    # A resume opens a NEW capture epoch: samples after a pause are not
    # contiguous with samples before it, and evidence pins must be able to
    # tell the two timelines apart (see notes.py's sample-span pins).
    epoch = capture_epoch + 1 if command == "resume" else capture_epoch
    return LifecycleOutcome(target, epoch, True, "applied")


def reduce_lifecycle(commands: Iterable[str], *, state: str = "starting",
                     capture_epoch: int = 1) -> tuple[str, int, list[LifecycleOutcome]]:
    """Fold a whole command sequence. Used by recovery to rebuild the state a
    crashed session had reached, from its journal alone."""
    outcomes: list[LifecycleOutcome] = []
    for command in commands:
        outcome = apply_lifecycle(state, command, capture_epoch=capture_epoch)
        outcomes.append(outcome)
        state, capture_epoch = outcome.state, outcome.capture_epoch
    return state, capture_epoch, outcomes
