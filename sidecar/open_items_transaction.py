"""Crash-convergent authority for the open-items post-job.

The model and document renderer are intentionally outside this module.  This
module owns the durable transaction around them:

``prepared.json``
    Exact, bounded source snapshots and all model/configuration provenance.
``computed.json``
    An immutable ledger batch plus the exact workbook/metrics bytes that may
    be published.
``committed.json``
    A receipt proving the ledger append, external-manifest ownership and all
    canonical output bytes agree with the computed generation.

Every control file is canonical JSON with an exact schema.  Every admitted
file is opened without following links, must be a singly-linked regular file,
is bounded before it is read, and is identity-checked after it is read.  The
transaction directory and all staged members are private.  Publication never
replaces a differing workbook: that file may have been edited by a person.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import stat
import time
import uuid
import zipfile
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import decision_ledger
import external_artifacts
import session_lifecycle

if os.name == "nt":  # folder handles, owner-only checks; see that module
    import windows_capture_os as os


SCHEMA_VERSION = 1
TRANSACTION_DIR = ".open-items-publication-v1"
WORK_PREFIX = ".open-items-work-"
QUARANTINE_PREFIX = ".open-items-publication-corrupt-"
PREPARED_NAME = "prepared.json"
COMPUTED_NAME = "computed.json"
COMMITTED_NAME = "committed.json"
RECEIPT_NAME = "open_items_receipt.json"
TRACKER_NAME = "open_items.xlsx"
METRICS_NAME = "open_items_metrics.json"

MAX_SESSION_BYTES = 4 * 1024 * 1024
MAX_TRANSCRIPT_BYTES = 256 * 1024 * 1024
MAX_UTTERANCES_BYTES = 256 * 1024 * 1024
MAX_DECISIONS_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_MANIFEST_BYTES = 32 * 1024 * 1024
MAX_CONTROL_BYTES = 8 * 1024 * 1024
MAX_WORKBOOK_BYTES = 64 * 1024 * 1024
MAX_METRICS_BYTES = 4 * 1024 * 1024
MAX_JSONL_LINE_BYTES = 1024 * 1024
MAX_JSONL_ROWS = 1_000_000
MAX_MEETING_SECONDS = 18 * 60 * 60
MAX_WORK_DIRECTORIES = 64
MAX_SESSION_DIRECTORY_ENTRIES = 8192
MAX_TRANSACTION_MEMBERS = 32

_WORK_DIRECTORY_RE = re.compile(r"^\.open-items-work-[0-9a-f]{32}$")
_PREPARED_TEMP_RE = re.compile(r"^\.prepared-[0-9a-f]{32}\.tmp$")

_SOURCE_LIMITS = {
    "session.json": MAX_SESSION_BYTES,
    "utterances.jsonl": MAX_UTTERANCES_BYTES,
    "transcript.txt": MAX_TRANSCRIPT_BYTES,
    "transcript_archive.txt": MAX_TRANSCRIPT_BYTES,
    "archive_manifest.json": MAX_ARCHIVE_MANIFEST_BYTES,
    "decisions.jsonl": MAX_DECISIONS_BYTES,
}
_BASE_SOURCES = (
    "session.json",
    "utterances.jsonl",
    "transcript.txt",
    "decisions.jsonl",
)
_OPTIONAL_SOURCES = frozenset({"decisions.jsonl"})
_CANONICAL_OUTPUTS = (TRACKER_NAME, METRICS_NAME, RECEIPT_NAME)
# Sources finalize may still be appending to while a draft is being built.
_GROWING_SOURCES = frozenset({"session.json", "transcript.txt", "utterances.jsonl"})

_CONFIG_KEYS = {
    "schema",
    "route",
    "feature_flag",
    "model",
    "model_digest",
    "model_digest_verified",
    "translation_model",
    "translation_model_digest",
    "translation_model_digest_verified",
    "extract_prompt_sha256",
    "extract_schema_sha256",
    "reconcile_prompt_sha256",
    "reconcile_schema_sha256",
    "consistency_runs",
    "max_output_tokens",
    "runtime_limit_seconds",
    "document_languages",
    "external_path",
    "generator_build",
}
_IDENTITY_KEYS = {
    "device", "inode", "mode", "links", "uid", "gid", "size",
    "mtime_ns", "ctime_ns",
}
_DIRECTORY_IDENTITY_KEYS = {"device", "inode", "mode", "uid", "gid"}
_SOURCE_ROW_KEYS = {
    "present", "identity", "sha256", "size", "snapshot",
}
_ORIGINAL_ROW_KEYS = {"present", "identity", "sha256", "size"}


class OpenItemsTransactionError(RuntimeError):
    """Base class for durable open-items transaction failures."""


class OpenItemsNotEligible(OpenItemsTransactionError):
    """The feature/job/session identity is not eligible for this operation."""


class OpenItemsSourceChanged(OpenItemsTransactionError):
    """An admitted source changed before the transaction could commit."""


class OpenItemsPublicationCorrupt(OpenItemsTransactionError):
    """A control file, staged member, or publication receipt is malformed."""


class OpenItemsRetryable(OpenItemsTransactionError):
    """A transient authority or durability step did not complete."""


class HumanEditedWorkbookConflict(OpenItemsTransactionError):
    """A differing workbook already owns the requested destination."""


def _canonical_json(value: Any) -> bytes:
    try:
        raw = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise OpenItemsPublicationCorrupt("value is not canonical JSON") from exc
    return raw + b"\n"


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _exact_keys(value: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise OpenItemsPublicationCorrupt(f"{label} has an invalid schema")
    return value


def _regular_identity(info: os.stat_result) -> dict[str, int]:
    return {
        "device": int(info.st_dev),
        "inode": int(info.st_ino),
        "mode": int(stat.S_IMODE(info.st_mode)),
        "links": int(info.st_nlink),
        "uid": int(info.st_uid),
        "gid": int(info.st_gid),
        "size": int(info.st_size),
        "mtime_ns": int(info.st_mtime_ns),
        "ctime_ns": int(info.st_ctime_ns),
    }


def _directory_identity(info: os.stat_result) -> dict[str, int]:
    return {
        "device": int(info.st_dev),
        "inode": int(info.st_ino),
        "mode": int(stat.S_IMODE(info.st_mode)),
        "uid": int(info.st_uid),
        "gid": int(info.st_gid),
    }


def _validate_identity(value: Any, *, directory: bool = False) -> dict[str, int]:
    expected = _DIRECTORY_IDENTITY_KEYS if directory else _IDENTITY_KEYS
    row = _exact_keys(value, expected, "file identity")
    if any(isinstance(item, bool) or not isinstance(item, int) or item < 0
           for item in row.values()):
        raise OpenItemsPublicationCorrupt("file identity is invalid")
    if not directory and row["links"] != 1:
        raise OpenItemsPublicationCorrupt("file identity is not singly linked")
    return row


def _same_directory_identity(actual: os.stat_result, expected: Mapping[str, int]) -> bool:
    return _directory_identity(actual) == dict(expected)


def _safe_leaf(name: str) -> None:
    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or os.path.basename(name) != name
        or "\0" in name
    ):
        raise OpenItemsPublicationCorrupt("unsafe transaction member name")


def _open_directory(path: str, *, private: bool = False) -> int:
    try:
        before = os.lstat(path)
    except OSError as exc:
        raise OpenItemsPublicationCorrupt(f"directory is unavailable: {path}") from exc
    if not stat.S_ISDIR(before.st_mode) or stat.S_ISLNK(before.st_mode):
        raise OpenItemsPublicationCorrupt(f"directory is unsafe: {path}")
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISDIR(opened.st_mode) or (
            opened.st_dev,
            opened.st_ino,
        ) != (before.st_dev, before.st_ino):
            raise OpenItemsPublicationCorrupt(f"directory changed while opening: {path}")
        if hasattr(os, "geteuid") and opened.st_uid != os.geteuid():
            raise OpenItemsPublicationCorrupt(f"directory owner is unsafe: {path}")
        if private and stat.S_IMODE(opened.st_mode) != 0o700:
            raise OpenItemsPublicationCorrupt(f"transaction directory is not private: {path}")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _open_regular_at(
    directory_descriptor: int,
    name: str,
    *,
    limit: int,
    required: bool,
) -> tuple[int, dict[str, int]] | None:
    _safe_leaf(name)
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=directory_descriptor)
    except FileNotFoundError:
        if required:
            raise OpenItemsPublicationCorrupt(f"required source {name} is missing")
        return None
    except OSError as exc:
        raise OpenItemsPublicationCorrupt(f"source {name} could not be opened safely") from exc
    try:
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size < 0
            or info.st_size > limit
            or (hasattr(os, "geteuid") and info.st_uid != os.geteuid())
            or info.st_mode & 0o022
        ):
            raise OpenItemsPublicationCorrupt(f"source {name} is unsafe or oversized")
        return descriptor, _regular_identity(info)
    except BaseException:
        os.close(descriptor)
        raise


def _read_descriptor(
    descriptor: int,
    *,
    expected: Mapping[str, int],
    limit: int,
) -> bytes:
    chunks: list[bytes] = []
    total = 0
    os.lseek(descriptor, 0, os.SEEK_SET)
    while True:
        chunk = os.read(descriptor, min(1024 * 1024, limit + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > limit:
            raise OpenItemsPublicationCorrupt("bounded source grew while being copied")
    if _regular_identity(os.fstat(descriptor)) != dict(expected):
        raise OpenItemsSourceChanged("source identity changed while being copied")
    return b"".join(chunks)


def _write_all(descriptor: int, raw: bytes) -> None:
    view = memoryview(raw)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            raise OSError("short write")
        view = view[written:]


def _fsync_directory_descriptor(descriptor: int) -> None:
    os.fsync(descriptor)


def _install_immutable_at(
    directory_descriptor: int,
    name: str,
    raw: bytes,
    *,
    prefix: str,
) -> None:
    _safe_leaf(name)
    temporary = f"{prefix}{uuid.uuid4().hex}.tmp"
    descriptor: int | None = None
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(temporary, flags, 0o600, dir_fd=directory_descriptor)
        os.fchmod(descriptor, 0o600)
        _write_all(descriptor, raw)
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = None
        try:
            os.link(
                temporary,
                name,
                src_dir_fd=directory_descriptor,
                dst_dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
        except FileExistsError:
            existing = _read_regular_at(
                directory_descriptor, name, limit=max(len(raw), 1), private=True)
            if existing != raw:
                raise OpenItemsPublicationCorrupt(
                    f"transaction member {name} changed or conflicts")
        os.unlink(temporary, dir_fd=directory_descriptor)
        _fsync_directory_descriptor(directory_descriptor)
    except BaseException:
        if descriptor is not None:
            with contextlib.suppress(OSError):
                os.close(descriptor)
        with contextlib.suppress(OSError):
            os.unlink(temporary, dir_fd=directory_descriptor)
        raise


def _read_regular_at(
    directory_descriptor: int,
    name: str,
    *,
    limit: int,
    private: bool,
) -> bytes:
    opened = _open_regular_at(
        directory_descriptor, name, limit=limit, required=True)
    assert opened is not None
    descriptor, identity = opened
    try:
        if private and identity["mode"] != 0o600:
            raise OpenItemsPublicationCorrupt(f"private member {name} has unsafe mode")
        return _read_descriptor(descriptor, expected=identity, limit=limit)
    finally:
        os.close(descriptor)


def _decode_canonical_control(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise OpenItemsPublicationCorrupt(f"{label} is malformed") from exc
    if not isinstance(value, dict) or _canonical_json(value) != raw:
        raise OpenItemsPublicationCorrupt(f"{label} is not canonical")
    return value


def _validate_digest_authority(
    config: Mapping[str, Any],
    digest_key: str,
    verified_key: str,
    *,
    absent: bool = False,
) -> None:
    digest = config[digest_key]
    verified = config[verified_key]
    if absent:
        if digest is not None or verified is not None:
            raise OpenItemsNotEligible(
                f"open-items {digest_key} authority is unexpectedly present")
        return
    if type(verified) is not bool:
        raise OpenItemsNotEligible(
            f"open-items {verified_key} is invalid")
    if verified:
        if not _is_sha256(digest):
            raise OpenItemsNotEligible(
                f"open-items {digest_key} is not a verified SHA-256")
    elif digest is not None:
        raise OpenItemsNotEligible(
            f"open-items unverified {digest_key} must be null")


def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    # `partial` is an optional marker present (as True) only on a draft built
    # while finalize was still replaying; a final configuration is byte-for-
    # byte what it was before the marker existed.
    raw = dict(config)
    partial = raw.pop("partial", None)
    if partial not in (None, True):
        raise OpenItemsNotEligible("open-items partial marker is invalid")
    row = _exact_keys(raw, _CONFIG_KEYS, "open-items configuration")
    if partial:
        row["partial"] = True
    if row["schema"] != SCHEMA_VERSION:
        raise OpenItemsNotEligible("open-items configuration version is unsupported")
    if row["route"] not in {"post_job", "manual"}:
        raise OpenItemsNotEligible("open-items route is invalid")
    if row["feature_flag"] not in {"0", "1"}:
        raise OpenItemsNotEligible("open-items feature flag is invalid")
    for key in ("model", "generator_build"):
        if not isinstance(row[key], str) or not row[key] or len(row[key]) > 512:
            raise OpenItemsNotEligible(f"open-items {key} is invalid")
    _validate_digest_authority(
        row, "model_digest", "model_digest_verified")
    for key in (
        "extract_prompt_sha256",
        "extract_schema_sha256",
        "reconcile_prompt_sha256",
        "reconcile_schema_sha256",
    ):
        if not _is_sha256(row[key]):
            raise OpenItemsNotEligible(f"open-items {key} is invalid")
    if row["translation_model"] is None:
        _validate_digest_authority(
            row,
            "translation_model_digest",
            "translation_model_digest_verified",
            absent=True,
        )
    else:
        if (
            not isinstance(row["translation_model"], str)
            or not row["translation_model"]
            or len(row["translation_model"]) > 512
        ):
            raise OpenItemsNotEligible("translation model is invalid")
        _validate_digest_authority(
            row,
            "translation_model_digest",
            "translation_model_digest_verified",
        )
    for key, low, high in (
        ("consistency_runs", 1, 8),
        ("max_output_tokens", 1, 32768),
        ("runtime_limit_seconds", 1, 1800),
    ):
        value = row[key]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise OpenItemsNotEligible(f"open-items {key} is invalid")
    if row["document_languages"] not in {"en", "ko", "en+ko"}:
        raise OpenItemsNotEligible("open-items document language is invalid")
    if row["document_languages"] != "en" and row["translation_model"] is None:
        raise OpenItemsNotEligible("bilingual output lacks translation provenance")
    path = row["external_path"]
    if (
        not isinstance(path, str)
        or not path
        or "\0" in path
        or not os.path.isabs(path)
        or not path.endswith(".xlsx")
        or os.path.basename(path) in {"", ".", ".."}
    ):
        raise OpenItemsNotEligible("open-items external path is invalid")
    row["external_path"] = os.path.abspath(path)
    return row


def build_config(
    *,
    route: str,
    feature_flag: str,
    model: str,
    model_digest: str | None,
    model_digest_verified: bool,
    translation_model: str | None,
    translation_model_digest: str | None,
    translation_model_digest_verified: bool | None,
    extract_prompt_sha256: str,
    extract_schema_sha256: str,
    reconcile_prompt_sha256: str,
    reconcile_schema_sha256: str,
    consistency_runs: int,
    max_output_tokens: int,
    runtime_limit_seconds: int,
    document_languages: str,
    external_path: str,
    generator_build: str,
    partial: bool = False,
) -> dict[str, Any]:
    """Build and validate the exact configuration/provenance authority."""
    return validate_config({
        **({"partial": True} if partial else {}),
        "schema": SCHEMA_VERSION,
        "route": route,
        "feature_flag": feature_flag,
        "model": model,
        "model_digest": model_digest,
        "model_digest_verified": model_digest_verified,
        "translation_model": translation_model,
        "translation_model_digest": translation_model_digest,
        "translation_model_digest_verified": translation_model_digest_verified,
        "extract_prompt_sha256": extract_prompt_sha256,
        "extract_schema_sha256": extract_schema_sha256,
        "reconcile_prompt_sha256": reconcile_prompt_sha256,
        "reconcile_schema_sha256": reconcile_schema_sha256,
        "consistency_runs": consistency_runs,
        "max_output_tokens": max_output_tokens,
        "runtime_limit_seconds": runtime_limit_seconds,
        "document_languages": document_languages,
        "external_path": external_path,
        "generator_build": generator_build,
    })


def _validate_session_state(raw: bytes, session_id: str, *, route: str, require_summary: bool = True) -> dict[str, Any]:
    try:
        state = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise OpenItemsPublicationCorrupt("session.json is malformed") from exc
    if not isinstance(state, dict) or state.get("session_id") != session_id:
        raise OpenItemsNotEligible("session identity does not match its directory")
    from storage_v3 import post_job_requested, summary_choice_ready
    if require_summary and not summary_choice_ready(state):
        raise OpenItemsNotEligible("meeting summary must resolve before creating action items")
    if route == "post_job":
        if not post_job_requested(state, "open_items"):
            raise OpenItemsNotEligible("open_items requires a saved meeting request")
        jobs = state.get("post_jobs")
        if not isinstance(jobs, dict) or jobs.get("open_items") not in {"deferred", "failed"}:
            raise OpenItemsNotEligible("open_items is not deferred for this session")
    return state


def _require_summary_admission(session_dir: str, session_id: str, *, route: str) -> None:
    """Caller holds the producer lease; inspect only bounded session authority."""
    descriptor = _open_directory(session_dir)
    try:
        raw = _read_regular_at(descriptor, "session.json",
            limit=MAX_SESSION_BYTES, private=False)
        _validate_session_state(raw, session_id, route=route)
    finally:
        os.close(descriptor)


def _parse_jsonl(raw: bytes, *, label: str) -> list[dict[str, Any]]:
    if len(raw) and not raw.endswith(b"\n"):
        raise OpenItemsPublicationCorrupt(f"{label} has a torn final row")
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(raw.splitlines(), 1):
        if line_number > MAX_JSONL_ROWS:
            raise OpenItemsPublicationCorrupt(f"{label} has too many rows")
        if not line or len(line) > MAX_JSONL_LINE_BYTES:
            raise OpenItemsPublicationCorrupt(f"{label} row is empty or oversized")
        try:
            row = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise OpenItemsPublicationCorrupt(f"{label} row is malformed") from exc
        if not isinstance(row, dict):
            raise OpenItemsPublicationCorrupt(f"{label} row is not an object")
        rows.append(row)
    return rows


def _validate_utterances(raw: bytes, session_id: str) -> None:
    seen: set[str] = set()
    for row in _parse_jsonl(raw, label="utterances.jsonl"):
        for key in ("id", "session_id", "channel", "asr_text"):
            if not isinstance(row.get(key), str):
                raise OpenItemsPublicationCorrupt(f"utterance {key} is invalid")
        if row["session_id"] != session_id or row["channel"] not in {"mic", "system"}:
            raise OpenItemsPublicationCorrupt("utterance session/channel is invalid")
        if (
            not row["id"]
            or row["id"] in seen
            or len(row["id"]) > 512
            or len(row["asr_text"]) > MAX_JSONL_LINE_BYTES
        ):
            raise OpenItemsPublicationCorrupt("utterance text or identity is oversized")
        seen.add(row["id"])
        for key, limit in (
            ("speaker", 16 * 1024),
            ("lang", 128),
            ("mt_text", MAX_JSONL_LINE_BYTES),
        ):
            value = row.get(key, "")
            if not isinstance(value, str) or len(value) > limit:
                raise OpenItemsPublicationCorrupt(
                    f"utterance {key} is invalid")
        for key in ("audio_start", "audio_end"):
            value = row.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise OpenItemsPublicationCorrupt(f"utterance {key} is invalid")
            if (
                not math.isfinite(float(value))
                or float(value) < 0
                or float(value) > MAX_MEETING_SECONDS
            ):
                raise OpenItemsPublicationCorrupt(f"utterance {key} is invalid")
        if float(row["audio_end"]) < float(row["audio_start"]):
            raise OpenItemsPublicationCorrupt("utterance audio span is reversed")


def _validate_sources(
    raw_sources: Mapping[str, bytes],
    *,
    session_id: str,
    selected_transcript: str,
    route: str,
) -> None:
    _validate_session_state(raw_sources["session.json"], session_id, route=route)
    _validate_utterances(raw_sources["utterances.jsonl"], session_id)
    for name in ("transcript.txt", selected_transcript):
        try:
            raw_sources[name].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise OpenItemsPublicationCorrupt(f"{name} is not UTF-8") from exc
    decision_rows = _parse_jsonl(raw_sources.get("decisions.jsonl", b""), label="decisions.jsonl")
    try:
        decision_ledger.expand_reconciliation_batches(decision_rows)
    except Exception as exc:
        raise OpenItemsPublicationCorrupt("decisions.jsonl is malformed") from exc
    if selected_transcript == "transcript_archive.txt":
        try:
            archive = json.loads(raw_sources["archive_manifest.json"].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise OpenItemsPublicationCorrupt("archive manifest is malformed") from exc
        if not isinstance(archive, dict) or archive.get("schema_version") != 1:
            raise OpenItemsPublicationCorrupt("archive manifest authority is invalid")


def _source_names(selected_transcript: str) -> tuple[str, ...]:
    if selected_transcript not in {"transcript.txt", "transcript_archive.txt"}:
        raise OpenItemsNotEligible("selected transcript is invalid")
    if selected_transcript == "transcript_archive.txt":
        return _BASE_SOURCES + ("transcript_archive.txt", "archive_manifest.json")
    return _BASE_SOURCES


def _snapshot_name(name: str) -> str:
    return "source-" + name


def _safe_path_authority(path: str, *, limit: int) -> dict[str, Any]:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return {"present": False, "identity": None, "sha256": None, "size": 0}
    except OSError as exc:
        raise OpenItemsPublicationCorrupt(f"output authority is unavailable: {path}") from exc
    if (
        not stat.S_ISREG(info.st_mode)
        or stat.S_ISLNK(info.st_mode)
        or info.st_nlink != 1
        or info.st_size > limit
        or (hasattr(os, "geteuid") and info.st_uid != os.geteuid())
        or info.st_mode & 0o022
    ):
        raise OpenItemsPublicationCorrupt(f"output authority is unsafe: {path}")
    parent = os.path.dirname(path) or "."
    descriptor = _open_directory(parent)
    try:
        opened = _open_regular_at(
            descriptor, os.path.basename(path), limit=limit, required=True)
        assert opened is not None
        file_descriptor, identity = opened
        try:
            raw = _read_descriptor(file_descriptor, expected=identity, limit=limit)
        finally:
            os.close(file_descriptor)
    finally:
        os.close(descriptor)
    return {
        "present": True,
        "identity": identity,
        "sha256": _sha256(raw),
        "size": len(raw),
    }


def _validate_original(row: Any) -> dict[str, Any]:
    value = _exact_keys(row, _ORIGINAL_ROW_KEYS, "original output authority")
    if value["present"] is False:
        if value != {"present": False, "identity": None, "sha256": None, "size": 0}:
            raise OpenItemsPublicationCorrupt("absent output authority is invalid")
        return value
    if value["present"] is not True:
        raise OpenItemsPublicationCorrupt("output presence marker is invalid")
    _validate_identity(value["identity"])
    if not _is_sha256(value["sha256"]) or value["size"] != value["identity"]["size"]:
        raise OpenItemsPublicationCorrupt("output authority digest is invalid")
    return value


def _private_dir_at(parent_descriptor: int, name: str) -> tuple[int, dict[str, int]]:
    _safe_leaf(name)
    path = f"/dev/fd/{parent_descriptor}/{name}"
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=parent_descriptor)
    except OSError as exc:
        raise OpenItemsPublicationCorrupt(f"transaction directory is unavailable: {path}") from exc
    try:
        info = os.fstat(descriptor)
        if (
            not stat.S_ISDIR(info.st_mode)
            or stat.S_IMODE(info.st_mode) != 0o700
            or (hasattr(os, "geteuid") and info.st_uid != os.geteuid())
        ):
            raise OpenItemsPublicationCorrupt("transaction directory is unsafe")
        return descriptor, _directory_identity(info)
    except BaseException:
        os.close(descriptor)
        raise


def _load_control(transaction_descriptor: int, name: str) -> tuple[dict[str, Any], bytes]:
    raw = _read_regular_at(
        transaction_descriptor, name, limit=MAX_CONTROL_BYTES, private=True)
    return _decode_canonical_control(raw, name), raw


def _validate_source_row(name: str, row: Any) -> dict[str, Any]:
    value = _exact_keys(row, _SOURCE_ROW_KEYS, f"source authority {name}")
    if value["present"] is False:
        if name not in _OPTIONAL_SOURCES or value != {
            "present": False,
            "identity": None,
            "sha256": None,
            "size": 0,
            "snapshot": None,
        }:
            raise OpenItemsPublicationCorrupt(f"absent source authority {name} is invalid")
        return value
    if value["present"] is not True:
        raise OpenItemsPublicationCorrupt(f"source presence marker {name} is invalid")
    _validate_identity(value["identity"])
    if (
        not _is_sha256(value["sha256"])
        or value["size"] != value["identity"]["size"]
        or value["snapshot"] != _snapshot_name(name)
    ):
        raise OpenItemsPublicationCorrupt(f"source authority {name} is invalid")
    return value


def _validate_prepared(value: Any, raw: bytes | None = None) -> dict[str, Any]:
    expected = {
        "schema", "phase", "generation_sha256", "session_id",
        "directory_identity", "transaction_identity", "selected_transcript",
        "sources", "originals", "external_directory_identity", "config",
    }
    row = _exact_keys(value, expected, "prepared control")
    if row["schema"] != SCHEMA_VERSION or row["phase"] != "prepared":
        raise OpenItemsPublicationCorrupt("prepared control phase is invalid")
    if not _is_sha256(row["generation_sha256"]):
        raise OpenItemsPublicationCorrupt("prepared generation is invalid")
    if not isinstance(row["session_id"], str) or not row["session_id"]:
        raise OpenItemsPublicationCorrupt("prepared session identity is invalid")
    _validate_identity(row["directory_identity"], directory=True)
    _validate_identity(row["transaction_identity"], directory=True)
    config = validate_config(row["config"])
    if config != row["config"]:
        raise OpenItemsPublicationCorrupt("prepared configuration is not normalized")
    names = _source_names(row["selected_transcript"])
    if not isinstance(row["sources"], dict) or set(row["sources"]) != set(names):
        raise OpenItemsPublicationCorrupt("prepared source inventory is not closed")
    for name in names:
        _validate_source_row(name, row["sources"][name])
    if not isinstance(row["originals"], dict) or set(row["originals"]) != {
        *_CANONICAL_OUTPUTS,
        "external",
    }:
        raise OpenItemsPublicationCorrupt("prepared output inventory is not closed")
    for original in row["originals"].values():
        _validate_original(original)
    _validate_identity(row["external_directory_identity"], directory=True)
    stable = dict(row)
    generation = stable.pop("generation_sha256")
    if _sha256(_canonical_json(stable)) != generation:
        raise OpenItemsPublicationCorrupt("prepared generation digest is invalid")
    if raw is not None and _canonical_json(row) != raw:
        raise OpenItemsPublicationCorrupt("prepared control is not canonical")
    return row


def _load_transaction(session_dir: str) -> tuple[int, dict[str, int]]:
    parent = _open_directory(session_dir)
    try:
        descriptor, identity = _private_dir_at(parent, TRANSACTION_DIR)
    finally:
        os.close(parent)
    return descriptor, identity


def load_generation(session_dir: str) -> dict[str, Any] | None:
    """Load and strictly verify the highest durable transaction phase."""
    try:
        transaction_descriptor, transaction_identity = _load_transaction(session_dir)
    except OpenItemsPublicationCorrupt:
        if not os.path.lexists(os.path.join(session_dir, TRANSACTION_DIR)):
            return None
        raise
    try:
        prepared, prepared_raw = _load_control(transaction_descriptor, PREPARED_NAME)
        _validate_prepared(prepared, prepared_raw)
        if prepared["transaction_identity"] != transaction_identity:
            raise OpenItemsPublicationCorrupt("transaction directory identity changed")
        names = set(os.listdir(transaction_descriptor))
        if COMMITTED_NAME in names:
            committed, committed_raw = _load_control(transaction_descriptor, COMMITTED_NAME)
            _validate_committed(committed, committed_raw, prepared, prepared_raw)
            return committed
        if COMPUTED_NAME in names:
            computed, computed_raw = _load_control(transaction_descriptor, COMPUTED_NAME)
            _validate_computed(computed, computed_raw, prepared, prepared_raw, transaction_descriptor)
            return computed
        return prepared
    finally:
        os.close(transaction_descriptor)


def _work_directories_at(parent_descriptor: int) -> list[str]:
    """Return the closed, bounded set of private preparation directories."""
    work: list[str] = []
    try:
        with os.scandir(parent_descriptor) as entries:
            for examined, entry in enumerate(entries, 1):
                if examined > MAX_SESSION_DIRECTORY_ENTRIES:
                    raise OpenItemsPublicationCorrupt(
                        "session directory exceeds the open-items scan bound")
                if not _WORK_DIRECTORY_RE.fullmatch(entry.name):
                    continue
                work.append(entry.name)
                if len(work) > MAX_WORK_DIRECTORIES:
                    raise OpenItemsPublicationCorrupt(
                        "too many open-items work directories")
    except OSError as exc:
        raise OpenItemsPublicationCorrupt(
            "open-items work inventory is unavailable") from exc
    return work


def generation_prepared(session_dir: str) -> bool:
    """Whether restart must preserve/adopt durable transaction authority.

    Ambiguous or over-bound inventories return ``True``.  The scheduler must
    preserve deferred authority and let the worker fail closed/quarantine; it
    must never turn an unreadable prepared generation into a fresh attempt.
    """
    fixed = os.path.join(os.path.abspath(session_dir), TRANSACTION_DIR)
    if os.path.lexists(fixed):
        return True
    try:
        parent = _open_directory(session_dir)
    except OpenItemsPublicationCorrupt:
        return False
    try:
        try:
            work = _work_directories_at(parent)
        except OpenItemsPublicationCorrupt:
            return True
        for name in work:
            try:
                descriptor, _identity = _private_dir_at(parent, name)
            except OpenItemsPublicationCorrupt:
                return True
            try:
                if PREPARED_NAME in os.listdir(descriptor):
                    return True
            except OSError:
                return True
            finally:
                os.close(descriptor)
        return False
    finally:
        os.close(parent)


def read_prepared_sources(
    session_dir: str, prepared: Mapping[str, Any]
) -> dict[str, bytes]:
    """Return exact immutable source bytes from a validated preparation."""
    prepared = _validate_prepared(dict(prepared))
    transaction_descriptor, transaction_identity = _load_transaction(session_dir)
    try:
        if transaction_identity != prepared["transaction_identity"]:
            raise OpenItemsSourceChanged("transaction directory was replaced")
        on_disk, raw = _load_control(transaction_descriptor, PREPARED_NAME)
        _validate_prepared(on_disk, raw)
        if on_disk != prepared:
            raise OpenItemsSourceChanged("prepared authority changed")
        result: dict[str, bytes] = {}
        for name, authority in prepared["sources"].items():
            if not authority["present"]:
                result[name] = b""
                continue
            source = _read_regular_at(
                transaction_descriptor,
                authority["snapshot"],
                limit=_SOURCE_LIMITS[name],
                private=True,
            )
            if len(source) != authority["size"] or _sha256(source) != authority["sha256"]:
                raise OpenItemsPublicationCorrupt(
                    f"prepared source snapshot {name} changed")
            result[name] = source
        return result
    finally:
        os.close(transaction_descriptor)


@contextlib.contextmanager
def transaction_operation(session_dir: str, *, timeout: float = 30.0) -> Iterator[None]:
    """Serialize prepare/model/publish as one operation for one session."""
    session_id = os.path.basename(os.path.normpath(os.path.abspath(session_dir)))
    if not session_id:
        raise OpenItemsNotEligible("session path has no identity")
    with session_lifecycle.exclusive_operation(
        session_id, "open_items_transaction", timeout=timeout
    ):
        yield


def _remove_unprepared_work_at(
    parent_descriptor: int,
    name: str,
    descriptor: int,
    identity: Mapping[str, int],
) -> None:
    """Remove only a proven, intent-free, private orphan we created."""
    allowed = {_snapshot_name(source) for source in _SOURCE_LIMITS}
    try:
        members = os.listdir(descriptor)
    except OSError as exc:
        raise OpenItemsPublicationCorrupt(
            "unprepared open-items orphan is unreadable") from exc
    if len(members) > MAX_TRANSACTION_MEMBERS:
        raise OpenItemsPublicationCorrupt(
            "unprepared open-items orphan has too many members")
    for member in members:
        if member not in allowed and not _PREPARED_TEMP_RE.fullmatch(member):
            raise OpenItemsPublicationCorrupt(
                "unprepared open-items orphan has an unknown member")
        opened = _open_regular_at(
            descriptor,
            member,
            limit=max(_SOURCE_LIMITS.values()),
            required=True,
        )
        assert opened is not None
        handle, member_identity = opened
        os.close(handle)
        if member_identity["mode"] != 0o600:
            raise OpenItemsPublicationCorrupt(
                "unprepared open-items orphan member is not private")
    for member in members:
        os.unlink(member, dir_fd=descriptor)
    _fsync_directory_descriptor(descriptor)
    current = os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
    if not _same_directory_identity(current, identity):
        raise OpenItemsSourceChanged(
            "unprepared open-items orphan changed during cleanup")
    os.rmdir(name, dir_fd=parent_descriptor)
    _fsync_directory_descriptor(parent_descriptor)


def _adopt_prepared_orphan(session_dir: str) -> bool:
    prepared_work: list[str] = []
    parent = _open_directory(session_dir)
    try:
        work = _work_directories_at(parent)
        for name in work:
            try:
                descriptor, identity = _private_dir_at(parent, name)
            except OpenItemsPublicationCorrupt:
                raise
            try:
                members = set(os.listdir(descriptor))
                if PREPARED_NAME not in members:
                    _remove_unprepared_work_at(
                        parent, name, descriptor, identity)
                    continue
                prepared, raw = _load_control(descriptor, PREPARED_NAME)
                _validate_prepared(prepared, raw)
                prepared_work.append(name)
            finally:
                os.close(descriptor)
        if not prepared_work:
            return False
        if len(prepared_work) != 1:
            raise OpenItemsPublicationCorrupt("multiple prepared generations require quarantine")
        try:
            os.rename(
                prepared_work[0], TRANSACTION_DIR,
                src_dir_fd=parent, dst_dir_fd=parent,
            )
        except FileExistsError:
            return True
        _fsync_directory_descriptor(parent)
        return True
    finally:
        os.close(parent)


def _capture_sources(
    session_descriptor: int,
    work_descriptor: int,
    names: tuple[str, ...],
) -> tuple[dict[str, dict[str, Any]], dict[str, bytes]]:
    opened: dict[str, tuple[int, dict[str, int]]] = {}
    destinations: dict[str, int] = {}
    try:
        for name in names:
            source = _open_regular_at(
                session_descriptor,
                name,
                limit=_SOURCE_LIMITS[name],
                required=name not in _OPTIONAL_SOURCES,
            )
            if source is None:
                continue
            opened[name] = source
            snapshot = _snapshot_name(name)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
            destinations[name] = os.open(
                snapshot, flags, 0o600, dir_fd=work_descriptor)

        authorities: dict[str, dict[str, Any]] = {}
        raw_sources: dict[str, bytes] = {}
        for name in names:
            if name not in opened:
                authorities[name] = {
                    "present": False,
                    "identity": None,
                    "sha256": None,
                    "size": 0,
                    "snapshot": None,
                }
                raw_sources[name] = b""
                continue
            source_descriptor, identity = opened[name]
            raw = _read_descriptor(
                source_descriptor, expected=identity, limit=_SOURCE_LIMITS[name])
            destination = destinations[name]
            os.fchmod(destination, 0o600)
            _write_all(destination, raw)
            os.fsync(destination)
            authorities[name] = {
                "present": True,
                "identity": identity,
                "sha256": _sha256(raw),
                "size": len(raw),
                "snapshot": _snapshot_name(name),
            }
            raw_sources[name] = raw
        _fsync_directory_descriptor(work_descriptor)
        return authorities, raw_sources
    finally:
        for descriptor, _identity in opened.values():
            with contextlib.suppress(OSError):
                os.close(descriptor)
        for descriptor in destinations.values():
            with contextlib.suppress(OSError):
                os.close(descriptor)


def _revalidate_sources(
    session_descriptor: int,
    sources: Mapping[str, Mapping[str, Any]],
    *,
    skip: frozenset[str] = frozenset(),
) -> None:
    for name, authority in sources.items():
        if name in skip:
            continue
        opened = _open_regular_at(
            session_descriptor,
            name,
            limit=_SOURCE_LIMITS[name],
            required=bool(authority["present"]),
        )
        if not authority["present"]:
            if opened is not None:
                os.close(opened[0])
                raise OpenItemsSourceChanged(f"optional source {name} appeared")
            continue
        assert opened is not None
        descriptor, identity = opened
        os.close(descriptor)
        if identity != authority["identity"]:
            raise OpenItemsSourceChanged(f"source {name} changed")


def _external_directory_authority(path: str) -> dict[str, int]:
    parent = os.path.dirname(path)
    descriptor = _open_directory(parent)
    try:
        info = os.fstat(descriptor)
        if info.st_mode & 0o022:
            raise OpenItemsPublicationCorrupt("external output directory is writable by others")
        return _directory_identity(info)
    finally:
        os.close(descriptor)


def _close_prepare_directory_descriptors(work_descriptor, session_descriptor, primary):
    """Close each owned directory once, preserving an active preparation error."""
    cleanup_failure = None
    for descriptor in (work_descriptor, session_descriptor):
        if descriptor is None:
            continue
        try:
            os.close(descriptor)
        except BaseException as error:
            target = primary if primary is not None else cleanup_failure
            if target is None:
                cleanup_failure = error
            else:
                try:
                    target.add_note(
                        f"open-items prepare directory cleanup failed ({type(error).__name__})")
                except BaseException:
                    pass
    if primary is None and cleanup_failure is not None:
        raise cleanup_failure


def prepare_generation(
    session_dir: str,
    config: Mapping[str, Any],
    *,
    selected_transcript: str = "transcript.txt",
    after_snapshot: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Prepare or adopt one immutable input generation.

    Callers should hold :func:`transaction_operation` across this function,
    model inference, staging and publication.  ``after_snapshot`` exists only
    as a deterministic crash/race-test cut point.
    """
    session_dir = os.path.abspath(session_dir)
    session_id = os.path.basename(os.path.normpath(session_dir))
    normalized_config = validate_config(config)
    names = _source_names(selected_transcript)

    with session_lifecycle.artifact_producer(session_id):
        _require_summary_admission(session_dir, session_id, route=normalized_config["route"])
        existing = load_generation(session_dir)
    if existing is not None:
        prepared = existing if existing["phase"] == "prepared" else existing["prepared"]
        if prepared["session_id"] != session_id or prepared["config"] != normalized_config:
            raise OpenItemsSourceChanged("existing generation belongs to different authority")
        return prepared

    session_descriptor = None
    work_descriptor = None
    primary_error = None
    try:
        with session_lifecycle.artifact_producer(session_id):
            _require_summary_admission(session_dir, session_id, route=normalized_config["route"])
            if _adopt_prepared_orphan(session_dir):
                adopted = load_generation(session_dir)
                assert adopted is not None
                prepared = adopted if adopted["phase"] == "prepared" else adopted["prepared"]
                if prepared["config"] != normalized_config:
                    raise OpenItemsSourceChanged("adopted generation configuration changed")
                return prepared

            session_descriptor = _open_directory(session_dir)
            session_identity = _directory_identity(os.fstat(session_descriptor))
            work_name = WORK_PREFIX + uuid.uuid4().hex
            os.mkdir(work_name, 0o700, dir_fd=session_descriptor)
            work_descriptor, work_identity = _private_dir_at(session_descriptor, work_name)
            # Every source and destination descriptor is opened while purge is
            # fenced.  Copying below may then continue without retaining the lease.
            source_handles: dict[str, tuple[int, dict[str, int]]] = {}
            destination_handles: dict[str, int] = {}
            try:
                for name in names:
                    source = _open_regular_at(
                        session_descriptor, name, limit=_SOURCE_LIMITS[name],
                        required=name not in _OPTIONAL_SOURCES)
                    if source is None:
                        continue
                    source_handles[name] = source
                    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
                    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
                    destination_handles[name] = os.open(
                        _snapshot_name(name), flags, 0o600, dir_fd=work_descriptor)
            except BaseException:
                for descriptor, _identity in source_handles.values():
                    with contextlib.suppress(OSError):
                        os.close(descriptor)
                for descriptor in destination_handles.values():
                    with contextlib.suppress(OSError):
                        os.close(descriptor)
                raise

        # Purge may now overtake us.  The open descriptors still refer to the
        # admitted generation, and no pathname is recreated outside a lease.
        try:
            authorities: dict[str, dict[str, Any]] = {}
            raw_sources: dict[str, bytes] = {}
            for name in names:
                if name not in source_handles:
                    authorities[name] = {
                        "present": False, "identity": None, "sha256": None,
                        "size": 0, "snapshot": None,
                    }
                    raw_sources[name] = b""
                    continue
                source_descriptor, identity = source_handles[name]
                raw = _read_descriptor(
                    source_descriptor, expected=identity, limit=_SOURCE_LIMITS[name])
                destination = destination_handles[name]
                os.fchmod(destination, 0o600)
                _write_all(destination, raw)
                os.fsync(destination)
                authorities[name] = {
                    "present": True,
                    "identity": identity,
                    "sha256": _sha256(raw),
                    "size": len(raw),
                    "snapshot": _snapshot_name(name),
                }
                raw_sources[name] = raw
            _fsync_directory_descriptor(work_descriptor)
        finally:
            for descriptor, _identity in source_handles.values():
                with contextlib.suppress(OSError):
                    os.close(descriptor)
            for descriptor in destination_handles.values():
                with contextlib.suppress(OSError):
                    os.close(descriptor)

        _validate_sources(
            raw_sources, session_id=session_id,
            selected_transcript=selected_transcript,
            route=normalized_config["route"])
        external_path = normalized_config["external_path"]
        originals = {
            TRACKER_NAME: _safe_path_authority(
                os.path.join(session_dir, TRACKER_NAME), limit=MAX_WORKBOOK_BYTES),
            METRICS_NAME: _safe_path_authority(
                os.path.join(session_dir, METRICS_NAME), limit=MAX_METRICS_BYTES),
            RECEIPT_NAME: _safe_path_authority(
                os.path.join(session_dir, RECEIPT_NAME), limit=MAX_CONTROL_BYTES),
            "external": _safe_path_authority(external_path, limit=MAX_WORKBOOK_BYTES),
        }
        external_directory_identity = _external_directory_authority(external_path)
        if after_snapshot is not None:
            after_snapshot()

        with session_lifecycle.artifact_producer(session_id):
            current_session = _open_directory(session_dir)
            try:
                if not _same_directory_identity(os.fstat(current_session), session_identity):
                    raise OpenItemsSourceChanged("session directory identity changed")
                _revalidate_sources(
                    current_session, authorities,
                    skip=_GROWING_SOURCES if normalized_config.get("partial") else frozenset())
                state_raw = raw_sources["session.json"]
                _validate_session_state(
                    state_raw, session_id, route=normalized_config["route"])
                if _external_directory_authority(external_path) != external_directory_identity:
                    raise OpenItemsSourceChanged("external directory identity changed")

                stable: dict[str, Any] = {
                    "schema": SCHEMA_VERSION,
                    "phase": "prepared",
                    "session_id": session_id,
                    "directory_identity": session_identity,
                    "transaction_identity": work_identity,
                    "selected_transcript": selected_transcript,
                    "sources": authorities,
                    "originals": originals,
                    "external_directory_identity": external_directory_identity,
                    "config": normalized_config,
                }
                stable["generation_sha256"] = _sha256(_canonical_json(stable))
                prepared = stable
                _install_immutable_at(
                    work_descriptor, PREPARED_NAME, _canonical_json(prepared),
                    prefix=".prepared-")
                try:
                    os.rename(
                        work_name, TRANSACTION_DIR,
                        src_dir_fd=current_session, dst_dir_fd=current_session)
                except FileExistsError as exc:
                    raise OpenItemsPublicationCorrupt(
                        "another open-items generation was installed") from exc
                _fsync_directory_descriptor(current_session)
                return _validate_prepared(prepared)
            finally:
                os.close(current_session)
    except BaseException as error:
        primary_error = error
        raise
    finally:
        _close_prepare_directory_descriptors(
            work_descriptor, session_descriptor, primary_error)


def _validate_xlsx(raw: bytes) -> None:
    if not raw or len(raw) > MAX_WORKBOOK_BYTES:
        raise OpenItemsPublicationCorrupt("open-items workbook is empty or oversized")
    try:
        import io

        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            required = {"[Content_Types].xml", "_rels/.rels", "xl/workbook.xml"}
            if (
                not required <= set(names)
                or len(infos) > 4096
                or len(names) != len(set(names))
            ):
                raise OpenItemsPublicationCorrupt("open-items workbook members are invalid")
            compressed = uncompressed = 0
            for info in infos:
                pieces = info.filename.replace("\\", "/").split("/")
                if (
                    not info.filename
                    or info.filename.startswith(("/", "\\"))
                    or "\\" in info.filename
                    or ".." in pieces
                    or info.flag_bits & 0x1
                    or info.file_size > 32 * 1024 * 1024
                ):
                    raise OpenItemsPublicationCorrupt("open-items workbook member is unsafe")
                compressed += info.compress_size
                uncompressed += info.file_size
            if uncompressed > 128 * 1024 * 1024 or uncompressed > max(compressed, 1) * 200:
                raise OpenItemsPublicationCorrupt("open-items workbook expansion is unsafe")
    except zipfile.BadZipFile as exc:
        raise OpenItemsPublicationCorrupt("open-items workbook is invalid") from exc


def _validate_model_receipt(value: Any) -> dict[str, Any]:
    expected = {
        "model", "model_digest", "model_digest_verified", "extract_attempts",
        "reconcile_attempts", "started_at", "completed_at",
    }
    row = _exact_keys(value, expected, "model receipt")
    if not isinstance(row["model"], str) or not row["model"]:
        raise OpenItemsPublicationCorrupt("model receipt identity is invalid")
    try:
        _validate_digest_authority(
            row, "model_digest", "model_digest_verified")
    except OpenItemsNotEligible as exc:
        raise OpenItemsPublicationCorrupt(
            "model receipt digest authority is invalid") from exc
    for key in ("extract_attempts", "reconcile_attempts"):
        if isinstance(row[key], bool) or not isinstance(row[key], int) or not 0 <= row[key] <= 1000:
            raise OpenItemsPublicationCorrupt("model receipt attempt count is invalid")
    for key in ("started_at", "completed_at"):
        if not isinstance(row[key], str) or not row[key] or len(row[key]) > 128:
            raise OpenItemsPublicationCorrupt("model receipt timestamp is invalid")
    return row


def _validate_batch(batch: Any, session_id: str) -> dict[str, Any] | None:
    if batch is None:
        return None
    if not isinstance(batch, dict):
        raise OpenItemsPublicationCorrupt("ledger batch is invalid")
    try:
        expanded = decision_ledger.expand_reconciliation_batches([batch])
    except Exception as exc:
        raise OpenItemsPublicationCorrupt("ledger batch is invalid") from exc
    if batch.get("kind") != decision_ledger.RECONCILIATION_BATCH_KIND:
        raise OpenItemsPublicationCorrupt("ledger batch envelope is invalid")
    if batch.get("session_id") != session_id or not expanded:
        raise OpenItemsPublicationCorrupt("ledger batch session is invalid")
    if len(_canonical_json(batch)) > decision_ledger.MAX_RECONCILIATION_BATCH_BYTES:
        raise OpenItemsPublicationCorrupt("ledger batch is oversized")
    return batch


def _stage_member(
    transaction_descriptor: int, name: str, raw: bytes, *, limit: int,
) -> dict[str, Any]:
    if len(raw) > limit:
        raise OpenItemsPublicationCorrupt(f"staged {name} is oversized")
    _install_immutable_at(
        transaction_descriptor, name, raw, prefix=f".{name}-")
    return {"stage": name, "sha256": _sha256(raw), "size": len(raw)}


def stage_computed_generation(
    session_dir: str,
    prepared: Mapping[str, Any],
    *,
    ledger_batch: dict[str, Any] | None,
    workbook_bytes: bytes | None,
    metrics: Mapping[str, Any],
    outcome: str,
    model_receipt: Mapping[str, Any],
) -> dict[str, Any]:
    """Seal validated model/document results without publishing them."""
    prepared = _validate_prepared(dict(prepared))
    if outcome not in {"complete", "skipped_no_items", "skipped_disabled"}:
        raise OpenItemsPublicationCorrupt("computed outcome is invalid")
    if outcome == "complete" and workbook_bytes is None:
        raise OpenItemsPublicationCorrupt("complete generation lacks a workbook")
    if outcome in {"skipped_no_items", "skipped_disabled"} and workbook_bytes is not None:
        raise OpenItemsPublicationCorrupt("skipped generation unexpectedly has a workbook")
    if (prepared["config"]["feature_flag"] == "0") != (outcome == "skipped_disabled"):
        raise OpenItemsPublicationCorrupt(
            "computed outcome does not match the artifact choice")
    batch = _validate_batch(ledger_batch, prepared["session_id"])
    receipt = _validate_model_receipt(dict(model_receipt))
    if (
        receipt["model"] != prepared["config"]["model"]
        or receipt["model_digest"] != prepared["config"]["model_digest"]
        or receipt["model_digest_verified"]
        != prepared["config"]["model_digest_verified"]
    ):
        raise OpenItemsPublicationCorrupt("model receipt does not match prepared provenance")
    metrics_raw = _canonical_json(dict(metrics))
    if len(metrics_raw) > MAX_METRICS_BYTES:
        raise OpenItemsPublicationCorrupt("open-items metrics are oversized")
    transaction_descriptor, transaction_identity = _load_transaction(session_dir)
    try:
        if transaction_identity != prepared["transaction_identity"]:
            raise OpenItemsSourceChanged("transaction directory was replaced")
        prepared_on_disk, prepared_raw = _load_control(transaction_descriptor, PREPARED_NAME)
        _validate_prepared(prepared_on_disk, prepared_raw)
        if prepared_on_disk != prepared:
            raise OpenItemsSourceChanged("prepared control changed")
        try:
            existing, existing_raw = _load_control(transaction_descriptor, COMPUTED_NAME)
        except OpenItemsPublicationCorrupt:
            existing = None
            if COMPUTED_NAME in os.listdir(transaction_descriptor):
                raise
        if existing is not None:
            _validate_computed(
                existing, existing_raw, prepared_on_disk, prepared_raw,
                transaction_descriptor)
            return existing

        outputs: dict[str, dict[str, Any]] = {
            "metrics": _stage_member(
                transaction_descriptor, "open_items_metrics.json.stage",
                metrics_raw, limit=MAX_METRICS_BYTES),
        }
        if workbook_bytes is not None:
            if not isinstance(workbook_bytes, bytes):
                raise OpenItemsPublicationCorrupt("workbook bytes are invalid")
            _validate_xlsx(workbook_bytes)
            outputs["workbook"] = _stage_member(
                transaction_descriptor, "open_items.xlsx.stage",
                workbook_bytes, limit=MAX_WORKBOOK_BYTES)
        external_path = prepared["config"]["external_path"]
        publication = {
            "external_path": external_path,
            "external_temp": os.path.join(
                os.path.dirname(external_path),
                f".open-items-{prepared['generation_sha256'][:12]}-"
                f"{uuid.uuid4().hex}.tmp",
            ),
            "ownership_token": uuid.uuid4().hex + uuid.uuid4().hex,
            "session_workbook_temp": (
                f".open-items-session-{uuid.uuid4().hex}.tmp"
                if workbook_bytes is not None else None
            ),
            "session_metrics_temp": f".open-items-metrics-{uuid.uuid4().hex}.tmp",
            "session_receipt_temp": f".open-items-receipt-{uuid.uuid4().hex}.tmp",
        }
        computed_base: dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "phase": "computed",
            "generation_sha256": prepared["generation_sha256"],
            "prepared_sha256": _sha256(prepared_raw),
            "prepared": prepared,
            "outcome": outcome,
            "ledger_batch": batch,
            "ledger_expected": prepared["sources"]["decisions.jsonl"],
            "outputs": outputs,
            "model_receipt": receipt,
            "publication": publication,
        }
        computed_base["computed_sha256"] = _sha256(_canonical_json(computed_base))
        raw = _canonical_json(computed_base)
        _install_immutable_at(
            transaction_descriptor, COMPUTED_NAME, raw, prefix=".computed-")
        return _validate_computed(
            computed_base, raw, prepared_on_disk, prepared_raw,
            transaction_descriptor)
    finally:
        os.close(transaction_descriptor)


def _validate_output_row(value: Any, label: str) -> dict[str, Any]:
    row = _exact_keys(value, {"stage", "sha256", "size"}, label)
    _safe_leaf(row["stage"])
    if not _is_sha256(row["sha256"]):
        raise OpenItemsPublicationCorrupt(f"{label} digest is invalid")
    if isinstance(row["size"], bool) or not isinstance(row["size"], int) or row["size"] < 0:
        raise OpenItemsPublicationCorrupt(f"{label} size is invalid")
    return row


def _validate_publication(value: Any, *, has_workbook: bool) -> dict[str, Any]:
    row = _exact_keys(value, {
        "external_path", "external_temp", "session_workbook_temp",
        "session_metrics_temp", "session_receipt_temp", "ownership_token",
    }, "publication plan")
    for key in ("external_path", "external_temp"):
        path = row[key]
        if not isinstance(path, str) or not os.path.isabs(path) or "\0" in path:
            raise OpenItemsPublicationCorrupt("external publication path is invalid")
    if os.path.dirname(row["external_path"]) != os.path.dirname(row["external_temp"]):
        raise OpenItemsPublicationCorrupt("external temporary is on another directory")
    token = row["ownership_token"]
    if (
        not isinstance(token, str)
        or len(token) != 64
        or any(character not in "0123456789abcdef" for character in token)
    ):
        raise OpenItemsPublicationCorrupt("publication ownership token is invalid")
    for key in ("session_metrics_temp", "session_receipt_temp"):
        _safe_leaf(row[key])
    if has_workbook:
        _safe_leaf(row["session_workbook_temp"])
    elif row["session_workbook_temp"] is not None:
        raise OpenItemsPublicationCorrupt("skipped generation has workbook temporary")
    return row


def _validate_computed(
    value: Any,
    raw: bytes,
    prepared: Mapping[str, Any],
    prepared_raw: bytes,
    transaction_descriptor: int,
) -> dict[str, Any]:
    expected = {
        "schema", "phase", "generation_sha256", "prepared_sha256",
        "prepared", "outcome", "ledger_batch", "ledger_expected", "outputs",
        "model_receipt", "publication", "computed_sha256",
    }
    row = _exact_keys(value, expected, "computed control")
    if row["schema"] != SCHEMA_VERSION or row["phase"] != "computed":
        raise OpenItemsPublicationCorrupt("computed phase is invalid")
    if row["prepared"] != prepared or row["prepared_sha256"] != _sha256(prepared_raw):
        raise OpenItemsPublicationCorrupt("computed control is not bound to prepared control")
    if row["generation_sha256"] != prepared["generation_sha256"]:
        raise OpenItemsPublicationCorrupt("computed generation is invalid")
    if row["outcome"] not in {"complete", "skipped_no_items", "skipped_disabled"}:
        raise OpenItemsPublicationCorrupt("computed outcome is invalid")
    if (prepared["config"]["feature_flag"] == "0") != (
        row["outcome"] == "skipped_disabled"
    ):
        raise OpenItemsPublicationCorrupt(
            "computed outcome does not match the artifact choice")
    _validate_batch(row["ledger_batch"], prepared["session_id"])
    _validate_source_row("decisions.jsonl", row["ledger_expected"])
    if row["ledger_expected"] != prepared["sources"]["decisions.jsonl"]:
        raise OpenItemsPublicationCorrupt("computed ledger expectation changed")
    if not isinstance(row["outputs"], dict):
        raise OpenItemsPublicationCorrupt("computed outputs are invalid")
    expected_outputs = {"metrics", "workbook"} if row["outcome"] == "complete" else {"metrics"}
    if set(row["outputs"]) != expected_outputs:
        raise OpenItemsPublicationCorrupt("computed output inventory is not closed")
    for key, limit in (("metrics", MAX_METRICS_BYTES), ("workbook", MAX_WORKBOOK_BYTES)):
        if key not in row["outputs"]:
            continue
        output = _validate_output_row(row["outputs"][key], f"computed {key}")
        staged = _read_regular_at(
            transaction_descriptor, output["stage"], limit=limit, private=True)
        if len(staged) != output["size"] or _sha256(staged) != output["sha256"]:
            raise OpenItemsPublicationCorrupt(f"computed {key} bytes changed")
        if key == "workbook":
            _validate_xlsx(staged)
        else:
            _decode_canonical_control(staged, "open-items metrics")
    _validate_model_receipt(row["model_receipt"])
    publication = _validate_publication(
        row["publication"], has_workbook="workbook" in row["outputs"])
    if publication["external_path"] != prepared["config"]["external_path"]:
        raise OpenItemsPublicationCorrupt("computed external path changed")
    stable = dict(row)
    computed_digest = stable.pop("computed_sha256")
    if not _is_sha256(computed_digest) or _sha256(_canonical_json(stable)) != computed_digest:
        raise OpenItemsPublicationCorrupt("computed control digest is invalid")
    if _canonical_json(row) != raw:
        raise OpenItemsPublicationCorrupt("computed control is not canonical")
    return row


def _target_exact(path: str, *, digest: str, size: int, limit: int) -> bool:
    try:
        authority = _safe_path_authority(path, limit=limit)
    except OpenItemsPublicationCorrupt:
        return False
    return (
        authority["present"]
        and authority["size"] == size
        and authority["sha256"] == digest
    )


def _write_private_temp(path: str, raw: bytes) -> None:
    parent = os.path.dirname(path)
    descriptor = _open_directory(parent)
    try:
        leaf = os.path.basename(path)
        _safe_leaf(leaf)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            handle = os.open(leaf, flags, 0o600, dir_fd=descriptor)
        except FileExistsError:
            existing = _read_regular_at(
                descriptor, leaf, limit=max(len(raw), 1), private=True)
            if existing != raw:
                raise OpenItemsPublicationCorrupt("publication temporary conflicts")
            return
        try:
            os.fchmod(handle, 0o600)
            _write_all(handle, raw)
            os.fsync(handle)
        finally:
            os.close(handle)
        _fsync_directory_descriptor(descriptor)
    finally:
        os.close(descriptor)


def _publish_no_replace(temp: str, destination: str, raw: bytes) -> None:
    digest = _sha256(raw)
    if _target_exact(
        destination, digest=digest, size=len(raw), limit=max(len(raw), 1)):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp)
        return
    if os.path.lexists(destination):
        raise HumanEditedWorkbookConflict(
            f"a differing workbook already exists at {destination}")
    _write_private_temp(temp, raw)
    parent = os.path.dirname(destination)
    descriptor = _open_directory(parent)
    try:
        try:
            os.link(
                os.path.basename(temp), os.path.basename(destination),
                src_dir_fd=descriptor, dst_dir_fd=descriptor,
                follow_symlinks=False)
        except FileExistsError:
            if not _target_exact(
                destination, digest=digest, size=len(raw), limit=max(len(raw), 1)):
                raise HumanEditedWorkbookConflict(
                    f"a differing workbook won publication at {destination}")
        with contextlib.suppress(FileNotFoundError):
            os.unlink(os.path.basename(temp), dir_fd=descriptor)
        _fsync_directory_descriptor(descriptor)
    finally:
        os.close(descriptor)


def _manifest_has(session_dir: str, path: str, kind: str) -> bool:
    try:
        rows, _bytes, _lines, complete, _identity = external_artifacts._read_bounded(
            session_dir)
    except Exception:
        return False
    absolute = os.path.abspath(path)
    return complete and any(
        isinstance(row, dict)
        and row.get("path") == absolute
        and row.get("kind") == kind
        for row in rows
    )


def _record_external_strict(session_dir: str, path: str) -> None:
    recorder = getattr(external_artifacts, "record_strict", None)
    if callable(recorder):
        recorder(session_dir, path, "open_items")
    elif not external_artifacts.record(session_dir, path, "open_items"):
        raise OpenItemsRetryable("external artifact manifest could not commit")
    if not _manifest_has(session_dir, path, "open_items"):
        raise OpenItemsRetryable("external artifact manifest receipt is missing")


def _owned_manifest_row(
    session_dir: str,
    path: str,
    *,
    digest: str,
    size: int,
) -> dict[str, Any] | None:
    try:
        rows = external_artifacts.read_entries_strict(session_dir)
    except Exception as exc:
        raise OpenItemsRetryable(
            "external artifact manifest is unavailable") from exc
    absolute = os.path.abspath(path)
    matching = [row for row in rows if row.get("path") == absolute]
    if not matching:
        return None
    if len(matching) != 1 or matching[0].get("kind") != "open_items":
        raise HumanEditedWorkbookConflict(
            f"external artifact ownership conflicts at {absolute}")
    ownership = matching[0].get("ownership")
    if (
        not isinstance(ownership, dict)
        or ownership.get("sha256") != digest
        or ownership.get("size") != size
    ):
        raise HumanEditedWorkbookConflict(
            f"external artifact ownership conflicts at {absolute}")
    return ownership


def _remove_exact_reservation(path: str, authority: Mapping[str, Any]) -> None:
    """Best-effort rollback, but only while the producer still owns the inode."""
    try:
        current = os.lstat(path)
        identity = authority["identity"]
        if (
            stat.S_ISREG(current.st_mode)
            and current.st_nlink == 1
            and current.st_dev == identity["device"]
            and current.st_ino == identity["inode"]
            and current.st_size == authority["size"]
        ):
            os.unlink(path)
            parent = _open_directory(os.path.dirname(path))
            try:
                _fsync_directory_descriptor(parent)
            finally:
                os.close(parent)
    except (OSError, KeyError, TypeError):
        return


def _claim_external_reservation(
    session_dir: str,
    publication: Mapping[str, Any],
    raw: bytes,
) -> dict[str, Any]:
    """Create a private inode and bind both private/final names before use."""
    temporary = publication["external_temp"]
    destination = publication["external_path"]
    digest = _sha256(raw)
    size = len(raw)
    existing_owned = _owned_manifest_row(
        session_dir, destination, digest=digest, size=size)
    if os.path.lexists(destination):
        if (
            existing_owned is None
            or not external_artifacts.verify_owned_path(
                destination, existing_owned)
        ):
            raise HumanEditedWorkbookConflict(
                f"a differing or human-owned workbook exists at {destination}")
        return existing_owned

    _write_private_temp(temporary, raw)
    authority = _safe_path_authority(temporary, limit=MAX_WORKBOOK_BYTES)
    if (
        not authority["present"]
        or authority["sha256"] != digest
        or authority["size"] != size
    ):
        raise OpenItemsPublicationCorrupt(
            "external workbook reservation changed")
    identity = authority["identity"]
    ownership_arguments = {
        "sha256": digest,
        "size": size,
        "device": identity["device"],
        "inode": identity["inode"],
        "uid": identity["uid"],
        "token": publication["ownership_token"],
    }
    try:
        external_artifacts.record_owned(
            session_dir, temporary, "open_items", **ownership_arguments)
        external_artifacts.record_owned(
            session_dir, destination, "open_items", **ownership_arguments)
    except external_artifacts.OwnershipConflictError as exc:
        _remove_exact_reservation(temporary, authority)
        raise HumanEditedWorkbookConflict(
            "external workbook ownership conflicts") from exc
    except external_artifacts.ManifestIncompleteError as exc:
        _remove_exact_reservation(temporary, authority)
        raise OpenItemsRetryable(
            "external artifact ownership could not commit") from exc
    return ownership_arguments | {"schema": external_artifacts.OWNERSHIP_SCHEMA}


def _append_ledger_batch(
    session_dir: str,
    batch: dict[str, Any] | None,
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    expected_digest = expected["sha256"] if expected["present"] else _sha256(b"")
    if batch is None:
        return {
            "batch_id": None,
            "before_sha256": expected_digest,
            "after_sha256": expected_digest,
        }
    store = decision_ledger.DecisionLedgerStore(session_dir)
    batch_id = batch["event_id"]
    method = getattr(store, "append_if_authority", None)
    try:
        if callable(method):
            result = method(batch, expected=expected, max_bytes=MAX_DECISIONS_BYTES)
            after_digest = result["after_sha256"]
        else:
            store.append_if_digest(
                batch, expected_sha256=expected_digest,
                max_bytes=MAX_DECISIONS_BYTES)
            after_digest = _safe_path_authority(
                os.path.join(session_dir, "decisions.jsonl"),
                limit=MAX_DECISIONS_BYTES)["sha256"]
    except decision_ledger.LedgerConcurrentWrite as exc:
        raise OpenItemsSourceChanged("decision ledger changed before publication") from exc
    except Exception as exc:
        raise OpenItemsRetryable("decision ledger batch could not commit") from exc
    return {
        "batch_id": batch_id,
        "before_sha256": expected_digest,
        "after_sha256": after_digest,
    }


def _receipt_for(computed: Mapping[str, Any], ledger: Mapping[str, Any]) -> dict[str, Any]:
    outputs = computed["outputs"]
    workbook = outputs.get("workbook")
    prepared = computed["prepared"]
    config = prepared["config"]
    provenance = {
        "selected_transcript": prepared["selected_transcript"],
        "sources": {
            name: {
                "present": authority["present"],
                "sha256": authority["sha256"],
                "size": authority["size"],
            }
            for name, authority in sorted(prepared["sources"].items())
        },
        "model_receipt": computed["model_receipt"],
    }
    return {
        "schema": SCHEMA_VERSION,
        "phase": "committed",
        "session_id": computed["prepared"]["session_id"],
        "generation_sha256": computed["generation_sha256"],
        "computed_sha256": computed["computed_sha256"],
        "config": config,
        "config_sha256": _sha256(_canonical_json(config)),
        "provenance": provenance,
        "provenance_sha256": _sha256(_canonical_json(provenance)),
        "model": config["model"],
        "model_digest": config["model_digest"],
        "model_digest_verified": config["model_digest_verified"],
        "outcome": computed["outcome"],
        "ledger_batch_id": ledger["batch_id"],
        "ledger_after_sha256": ledger["after_sha256"],
        "external_path": (
            computed["publication"]["external_path"] if workbook else None),
        "external_sha256": workbook["sha256"] if workbook else None,
        "external_size": workbook["size"] if workbook else 0,
        "session_workbook_sha256": workbook["sha256"] if workbook else None,
        "session_workbook_size": workbook["size"] if workbook else 0,
        "metrics_sha256": outputs["metrics"]["sha256"],
        "metrics_size": outputs["metrics"]["size"],
    }


def _publish_session_member(
    session_dir: str,
    *,
    destination_name: str,
    temporary_name: str,
    raw: bytes,
) -> None:
    destination = os.path.join(session_dir, destination_name)
    if _target_exact(
        destination, digest=_sha256(raw), size=len(raw), limit=max(len(raw), 1)):
        return
    if os.path.lexists(destination):
        error = (
            HumanEditedWorkbookConflict
            if destination_name == TRACKER_NAME
            else OpenItemsPublicationCorrupt
        )
        raise error(f"canonical output {destination_name} changed or conflicts")
    temp = os.path.join(session_dir, temporary_name)
    _publish_no_replace(temp, destination, raw)


def _revalidate_prepared_authority(
    session_dir: str,
    prepared: Mapping[str, Any],
    *,
    ledger_will_compare_append: bool,
) -> None:
    descriptor = _open_directory(session_dir)
    try:
        if not _same_directory_identity(os.fstat(descriptor), prepared["directory_identity"]):
            raise OpenItemsSourceChanged("session directory identity changed")
        # A computed ledger batch is validated and compare-appended under its
        # own cross-process lock. With no batch, the ledger remains an ordinary
        # immutable source and must still match before any output is published.
        skipped = {"session.json"}
        partial = prepared["config"].get("partial") is True
        if partial:
            # A draft is built from an immutable snapshot while finalize keeps
            # appending to these; the one refresh re-reads them exactly.
            skipped |= _GROWING_SOURCES
        if ledger_will_compare_append:
            skipped.add("decisions.jsonl")
        _revalidate_sources(
            descriptor, prepared["sources"], skip=frozenset(skipped))
        state_source = prepared["sources"]["session.json"]
        state_fd = _open_regular_at(
            descriptor, "session.json", limit=MAX_SESSION_BYTES, required=True)
        assert state_fd is not None
        handle, identity = state_fd
        try:
            raw = _read_descriptor(handle, expected=identity, limit=MAX_SESSION_BYTES)
        finally:
            os.close(handle)
        _validate_session_state(
            raw, prepared["session_id"], route=prepared["config"]["route"])
        if not partial and _sha256(raw) != state_source["sha256"]:
            raise OpenItemsSourceChanged("session state digest changed")
    finally:
        os.close(descriptor)
    if _external_directory_authority(
        prepared["config"]["external_path"]
    ) != prepared["external_directory_identity"]:
        raise OpenItemsSourceChanged("external output directory changed")


def publish_generation(
    session_dir: str,
    computed: Mapping[str, Any],
    *,
    after_step: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """CAS-publish a computed generation and return its verified receipt."""
    session_dir = os.path.abspath(session_dir)
    transaction_descriptor, transaction_identity = _load_transaction(session_dir)
    try:
        prepared, prepared_raw = _load_control(transaction_descriptor, PREPARED_NAME)
        _validate_prepared(prepared, prepared_raw)
        if transaction_identity != prepared["transaction_identity"]:
            raise OpenItemsSourceChanged("transaction directory identity changed")
        on_disk, computed_raw = _load_control(transaction_descriptor, COMPUTED_NAME)
        _validate_computed(
            on_disk, computed_raw, prepared, prepared_raw, transaction_descriptor)
        if dict(computed) != on_disk:
            raise OpenItemsSourceChanged("computed generation changed")
        try:
            committed, committed_raw = _load_control(transaction_descriptor, COMMITTED_NAME)
        except OpenItemsPublicationCorrupt:
            committed = None
            if COMMITTED_NAME in os.listdir(transaction_descriptor):
                raise
        if committed is not None:
            _validate_committed(committed, committed_raw, prepared, prepared_raw)
            return verify_committed_generation(session_dir)

        outputs = on_disk["outputs"]
        staged = {
            key: _read_regular_at(
                transaction_descriptor,
                value["stage"],
                limit=MAX_WORKBOOK_BYTES if key == "workbook" else MAX_METRICS_BYTES,
                private=True,
            )
            for key, value in outputs.items()
        }
    finally:
        os.close(transaction_descriptor)

    session_id = prepared["session_id"]
    with session_lifecycle.artifact_producer(session_id):
        _revalidate_prepared_authority(
            session_dir,
            prepared,
            ledger_will_compare_append=on_disk["ledger_batch"] is not None,
        )
        publication = on_disk["publication"]
        workbook = outputs.get("workbook")
        if workbook is None:
            session_check = _open_directory(session_dir)
            try:
                skipped_tracker = _open_regular_at(
                    session_check,
                    TRACKER_NAME,
                    limit=MAX_WORKBOOK_BYTES,
                    required=False,
                )
                if skipped_tracker is not None:
                    os.close(skipped_tracker[0])
                    raise HumanEditedWorkbookConflict(
                        "a workbook exists for a no-items generation")
            finally:
                os.close(session_check)
        if workbook is not None:
            external_artifacts.authorize(
                session_dir, publication["external_path"], "open_items")
            _claim_external_reservation(
                session_dir, publication, staged["workbook"])
        if after_step is not None:
            after_step("manifest")

        ledger = _append_ledger_batch(
            session_dir, on_disk["ledger_batch"], on_disk["ledger_expected"])
        if after_step is not None:
            after_step("ledger")

        if workbook is not None:
            try:
                external_artifacts.publish_owned_reservation(
                    session_dir,
                    publication["external_temp"],
                    publication["external_path"],
                    "open_items",
                    sha256=workbook["sha256"],
                    size=workbook["size"],
                    token=publication["ownership_token"],
                )
            except external_artifacts.OwnershipConflictError as exc:
                raise HumanEditedWorkbookConflict(
                    "external workbook destination changed before publication"
                ) from exc
            except external_artifacts.ManifestIncompleteError as exc:
                raise OpenItemsRetryable(
                    "external workbook publication could not commit") from exc
            if after_step is not None:
                after_step("external")
            _publish_session_member(
                session_dir,
                destination_name=TRACKER_NAME,
                temporary_name=publication["session_workbook_temp"],
                raw=staged["workbook"],
            )
            if after_step is not None:
                after_step("session_workbook")

        _publish_session_member(
            session_dir,
            destination_name=METRICS_NAME,
            temporary_name=publication["session_metrics_temp"],
            raw=staged["metrics"],
        )
        if after_step is not None:
            after_step("metrics")

        receipt = _receipt_for(on_disk, ledger)
        receipt_raw = _canonical_json(receipt)
        _publish_session_member(
            session_dir,
            destination_name=RECEIPT_NAME,
            temporary_name=publication["session_receipt_temp"],
            raw=receipt_raw,
        )
        if after_step is not None:
            after_step("receipt")

        committed_base = {
            "schema": SCHEMA_VERSION,
            "phase": "committed",
            "generation_sha256": on_disk["generation_sha256"],
            "prepared_sha256": on_disk["prepared_sha256"],
            "computed_sha256": on_disk["computed_sha256"],
            "prepared": prepared,
            "receipt_sha256": _sha256(receipt_raw),
            "ledger": ledger,
            "manifest_paths": (
                [publication["external_temp"], publication["external_path"]]
                if workbook is not None else []
            ),
            "outputs": outputs,
        }
        committed_base["committed_sha256"] = _sha256(_canonical_json(committed_base))
        transaction_descriptor, _identity = _load_transaction(session_dir)
        try:
            _install_immutable_at(
                transaction_descriptor, COMMITTED_NAME,
                _canonical_json(committed_base), prefix=".committed-")
        finally:
            os.close(transaction_descriptor)
        if after_step is not None:
            after_step("committed")
    return verify_committed_generation(session_dir)


def _validate_committed(
    value: Any,
    raw: bytes,
    prepared: Mapping[str, Any],
    prepared_raw: bytes,
) -> dict[str, Any]:
    expected = {
        "schema", "phase", "generation_sha256", "prepared_sha256",
        "computed_sha256", "prepared", "receipt_sha256", "ledger",
        "manifest_paths", "outputs", "committed_sha256",
    }
    row = _exact_keys(value, expected, "committed control")
    if row["schema"] != SCHEMA_VERSION or row["phase"] != "committed":
        raise OpenItemsPublicationCorrupt("committed phase is invalid")
    if row["prepared"] != prepared or row["prepared_sha256"] != _sha256(prepared_raw):
        raise OpenItemsPublicationCorrupt("committed control is not bound to preparation")
    if row["generation_sha256"] != prepared["generation_sha256"]:
        raise OpenItemsPublicationCorrupt("committed generation is invalid")
    if not _is_sha256(row["computed_sha256"]) or not _is_sha256(row["receipt_sha256"]):
        raise OpenItemsPublicationCorrupt("committed digest binding is invalid")
    ledger = _exact_keys(
        row["ledger"], {"batch_id", "before_sha256", "after_sha256"},
        "committed ledger receipt")
    if ledger["batch_id"] is not None and not _is_sha256(ledger["batch_id"]):
        raise OpenItemsPublicationCorrupt("committed batch identity is invalid")
    if not _is_sha256(ledger["before_sha256"]) or not _is_sha256(ledger["after_sha256"]):
        raise OpenItemsPublicationCorrupt("committed ledger digest is invalid")
    if not isinstance(row["manifest_paths"], list) or any(
        not isinstance(path, str) or not os.path.isabs(path)
        for path in row["manifest_paths"]
    ):
        raise OpenItemsPublicationCorrupt("committed manifest receipt is invalid")
    if not isinstance(row["outputs"], dict):
        raise OpenItemsPublicationCorrupt("committed output receipt is invalid")
    stable = dict(row)
    digest = stable.pop("committed_sha256")
    if not _is_sha256(digest) or _sha256(_canonical_json(stable)) != digest:
        raise OpenItemsPublicationCorrupt("committed control digest is invalid")
    if _canonical_json(row) != raw:
        raise OpenItemsPublicationCorrupt("committed control is not canonical")
    return row


def _verify_receipt(value: Any) -> dict[str, Any]:
    expected = {
        "schema", "phase", "session_id", "generation_sha256",
        "computed_sha256", "config", "config_sha256", "model",
        "model_digest", "model_digest_verified", "provenance",
        "provenance_sha256", "outcome", "ledger_batch_id",
        "ledger_after_sha256", "external_path", "external_sha256",
        "external_size", "session_workbook_sha256", "session_workbook_size",
        "metrics_sha256", "metrics_size",
    }
    row = _exact_keys(value, expected, "open-items receipt")
    if row["schema"] != SCHEMA_VERSION or row["phase"] != "committed":
        raise OpenItemsPublicationCorrupt("open-items receipt phase is invalid")
    if (
        not isinstance(row["session_id"], str)
        or not row["session_id"]
        or len(row["session_id"]) > 512
    ):
        raise OpenItemsPublicationCorrupt("open-items receipt session is invalid")
    for key in (
        "generation_sha256", "computed_sha256", "config_sha256",
        "provenance_sha256",
        "ledger_after_sha256", "metrics_sha256",
    ):
        if not _is_sha256(row[key]):
            raise OpenItemsPublicationCorrupt("open-items receipt digest is invalid")
    try:
        config = validate_config(row["config"])
    except OpenItemsNotEligible as exc:
        raise OpenItemsPublicationCorrupt(
            "open-items receipt configuration is invalid") from exc
    if (
        config != row["config"]
        or _sha256(_canonical_json(config)) != row["config_sha256"]
        or row["model"] != config["model"]
        or row["model_digest"] != config["model_digest"]
        or row["model_digest_verified"] != config["model_digest_verified"]
    ):
        raise OpenItemsPublicationCorrupt(
            "open-items receipt provenance binding is invalid")
    if (config["feature_flag"] == "0") != (
        row["outcome"] == "skipped_disabled"
    ):
        raise OpenItemsPublicationCorrupt(
            "open-items receipt outcome does not match the artifact choice")
    if (config["feature_flag"] == "0") != (row["outcome"] == "skipped_disabled"):
        raise OpenItemsPublicationCorrupt(
            "open-items receipt outcome does not match the artifact choice")
    provenance = _exact_keys(
        row["provenance"],
        {"selected_transcript", "sources", "model_receipt"},
        "open-items durable provenance",
    )
    selected_transcript = provenance["selected_transcript"]
    if selected_transcript not in {"transcript.txt", "transcript_archive.txt"}:
        raise OpenItemsPublicationCorrupt(
            "open-items receipt selected transcript is invalid")
    sources = provenance["sources"]
    expected_sources = set(_source_names(selected_transcript))
    if not isinstance(sources, dict) or set(sources) != expected_sources:
        raise OpenItemsPublicationCorrupt(
            "open-items receipt source inventory is invalid")
    for name, raw_authority in sources.items():
        authority = _exact_keys(
            raw_authority, {"present", "sha256", "size"},
            f"open-items durable source {name}")
        if authority["present"] is False:
            if name not in _OPTIONAL_SOURCES or authority != {
                "present": False, "sha256": None, "size": 0,
            }:
                raise OpenItemsPublicationCorrupt(
                    "open-items absent durable source is invalid")
        elif (
            authority["present"] is not True
            or not _is_sha256(authority["sha256"])
            or isinstance(authority["size"], bool)
            or not isinstance(authority["size"], int)
            or authority["size"] < 0
            or authority["size"] > _SOURCE_LIMITS[name]
        ):
            raise OpenItemsPublicationCorrupt(
                "open-items durable source authority is invalid")
    try:
        model_receipt = _validate_model_receipt(provenance["model_receipt"])
    except OpenItemsPublicationCorrupt:
        raise
    if (
        model_receipt["model"] != config["model"]
        or model_receipt["model_digest"] != config["model_digest"]
        or model_receipt["model_digest_verified"]
        != config["model_digest_verified"]
        or _sha256(_canonical_json(provenance)) != row["provenance_sha256"]
    ):
        raise OpenItemsPublicationCorrupt(
            "open-items durable provenance digest is invalid")
    if row["ledger_batch_id"] is not None and not _is_sha256(row["ledger_batch_id"]):
        raise OpenItemsPublicationCorrupt("open-items receipt batch is invalid")
    if row["outcome"] == "complete":
        if (
            not isinstance(row["external_path"], str)
            or not os.path.isabs(row["external_path"])
            or not _is_sha256(row["external_sha256"])
            or row["session_workbook_sha256"] != row["external_sha256"]
            or row["session_workbook_size"] != row["external_size"]
        ):
            raise OpenItemsPublicationCorrupt("open-items workbook receipt is invalid")
    elif row["outcome"] in {"skipped_no_items", "skipped_disabled"}:
        if any(row[key] is not None for key in (
            "external_path", "external_sha256", "session_workbook_sha256")):
            raise OpenItemsPublicationCorrupt("skipped receipt has workbook authority")
        if row["external_size"] != 0 or row["session_workbook_size"] != 0:
            raise OpenItemsPublicationCorrupt("skipped receipt has workbook bytes")
    else:
        raise OpenItemsPublicationCorrupt("open-items receipt outcome is invalid")
    for key in ("external_size", "session_workbook_size", "metrics_size"):
        if isinstance(row[key], bool) or not isinstance(row[key], int) or row[key] < 0:
            raise OpenItemsPublicationCorrupt("open-items receipt size is invalid")
    if (
        row["external_size"] > MAX_WORKBOOK_BYTES
        or row["session_workbook_size"] > MAX_WORKBOOK_BYTES
        or row["metrics_size"] > MAX_METRICS_BYTES
    ):
        raise OpenItemsPublicationCorrupt("open-items receipt size is oversized")
    return row


def verify_persistent_receipt(session_dir: str) -> dict[str, Any]:
    """Verify the durable UI/open authority after private controls are removed.

    The external workbook is intentionally not revalidated here: it is a
    user-facing document and may be edited after publication.  UI truth is
    instead bound to the immutable receipt plus the canonical session copy and
    metrics bytes.  Durable ``post_jobs.open_items == complete`` remains the
    caller's separate state gate.
    """
    session_dir = os.path.abspath(session_dir)
    session_id = os.path.basename(os.path.normpath(session_dir))
    descriptor = _open_directory(session_dir)
    try:
        receipt_raw = _read_regular_at(
            descriptor, RECEIPT_NAME, limit=MAX_CONTROL_BYTES, private=False)
        receipt = _verify_receipt(
            _decode_canonical_control(receipt_raw, RECEIPT_NAME))
        if receipt["session_id"] != session_id:
            raise OpenItemsPublicationCorrupt(
                "open-items receipt belongs to another session")
        metrics_raw = _read_regular_at(
            descriptor, METRICS_NAME, limit=MAX_METRICS_BYTES, private=False)
        if (
            len(metrics_raw) != receipt["metrics_size"]
            or _sha256(metrics_raw) != receipt["metrics_sha256"]
        ):
            raise OpenItemsPublicationCorrupt(
                "canonical open-items metrics do not match their receipt")
        _decode_canonical_control(metrics_raw, METRICS_NAME)
        if receipt["outcome"] == "complete":
            workbook_raw = _read_regular_at(
                descriptor, TRACKER_NAME, limit=MAX_WORKBOOK_BYTES, private=False)
            if (
                len(workbook_raw) != receipt["session_workbook_size"]
                or _sha256(workbook_raw) != receipt["session_workbook_sha256"]
            ):
                raise OpenItemsPublicationCorrupt(
                    "canonical open-items workbook does not match its receipt")
            _validate_xlsx(workbook_raw)
        else:
            unexpected = _open_regular_at(
                descriptor,
                TRACKER_NAME,
                limit=MAX_WORKBOOK_BYTES,
                required=False,
            )
            if unexpected is not None:
                os.close(unexpected[0])
                raise OpenItemsPublicationCorrupt(
                    "skipped open-items receipt conflicts with a workbook")
        return receipt
    finally:
        os.close(descriptor)


def read_verified_persistent_result(
    session_dir: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return receipt and metrics only after their durable binding verifies."""
    receipt = verify_persistent_receipt(session_dir)
    descriptor = _open_directory(os.path.abspath(session_dir))
    try:
        metrics_raw = _read_regular_at(
            descriptor, METRICS_NAME, limit=MAX_METRICS_BYTES, private=False)
    finally:
        os.close(descriptor)
    metrics = _decode_canonical_control(metrics_raw, METRICS_NAME)
    return receipt, metrics


def verify_committed_generation(session_dir: str) -> dict[str, Any]:
    """Verify control chain, ledger, manifest and every canonical output."""
    session_dir = os.path.abspath(session_dir)
    transaction_descriptor, transaction_identity = _load_transaction(session_dir)
    try:
        prepared, prepared_raw = _load_control(transaction_descriptor, PREPARED_NAME)
        _validate_prepared(prepared, prepared_raw)
        if transaction_identity != prepared["transaction_identity"]:
            raise OpenItemsPublicationCorrupt("transaction directory changed")
        computed, computed_raw = _load_control(transaction_descriptor, COMPUTED_NAME)
        _validate_computed(
            computed, computed_raw, prepared, prepared_raw, transaction_descriptor)
        committed, committed_raw = _load_control(transaction_descriptor, COMMITTED_NAME)
        _validate_committed(committed, committed_raw, prepared, prepared_raw)
        if committed["computed_sha256"] != computed["computed_sha256"]:
            raise OpenItemsPublicationCorrupt("committed computation binding is invalid")
        if committed["outputs"] != computed["outputs"]:
            raise OpenItemsPublicationCorrupt("committed output binding is invalid")
    finally:
        os.close(transaction_descriptor)

    session_descriptor = _open_directory(session_dir)
    try:
        receipt_raw = _read_regular_at(
            session_descriptor, RECEIPT_NAME,
            limit=MAX_CONTROL_BYTES, private=False)
    finally:
        os.close(session_descriptor)
    if _sha256(receipt_raw) != committed["receipt_sha256"]:
        raise OpenItemsPublicationCorrupt("canonical open-items receipt is unavailable")
    receipt = _verify_receipt(
        _decode_canonical_control(receipt_raw, RECEIPT_NAME))
    expected_receipt = _receipt_for(computed, committed["ledger"])
    if receipt != expected_receipt:
        raise OpenItemsPublicationCorrupt("canonical open-items receipt is inconsistent")

    metrics = computed["outputs"]["metrics"]
    if not _target_exact(
        os.path.join(session_dir, METRICS_NAME), digest=metrics["sha256"],
        size=metrics["size"], limit=MAX_METRICS_BYTES):
        raise OpenItemsPublicationCorrupt("canonical open-items metrics changed")
    workbook = computed["outputs"].get("workbook")
    if workbook is not None:
        for path in (
            os.path.join(session_dir, TRACKER_NAME),
            computed["publication"]["external_path"],
        ):
            if not _target_exact(
                path, digest=workbook["sha256"], size=workbook["size"],
                limit=MAX_WORKBOOK_BYTES):
                raise OpenItemsPublicationCorrupt("published open-items workbook changed")
        ownership = _owned_manifest_row(
            session_dir,
            computed["publication"]["external_path"],
            digest=workbook["sha256"],
            size=workbook["size"],
        )
        if ownership is None or not external_artifacts.verify_owned_path(
            computed["publication"]["external_path"], ownership
        ):
            raise OpenItemsPublicationCorrupt(
                "external workbook lacks exact purge ownership")

    ledger_path = os.path.join(session_dir, "decisions.jsonl")
    ledger_authority = _safe_path_authority(ledger_path, limit=MAX_DECISIONS_BYTES)
    actual_ledger_digest = (
        ledger_authority["sha256"] if ledger_authority["present"] else _sha256(b""))
    if actual_ledger_digest != committed["ledger"]["after_sha256"]:
        raise OpenItemsPublicationCorrupt("decision ledger changed after publication")
    return receipt


def cleanup_completed_generation(session_dir: str | Path) -> bool:
    """Remove private transaction state only after parent completion is durable."""
    session_dir = os.path.abspath(os.fspath(session_dir))
    session_id = os.path.basename(os.path.normpath(session_dir))
    with transaction_operation(session_dir):
        with session_lifecycle.artifact_producer(session_id):
            receipt = verify_committed_generation(session_dir)
            session_descriptor = _open_directory(session_dir)
            transaction_descriptor: int | None = None
            try:
                state_raw = _read_regular_at(
                    session_descriptor, "session.json",
                    limit=MAX_SESSION_BYTES, private=False)
                state = _validate_session_state(
                    state_raw, session_id, route="manual", require_summary=False)
                if (state.get("post_jobs") or {}).get("open_items") != "complete":
                    raise OpenItemsNotEligible(
                        "open-items transaction cleanup requires durable completion")
                transaction_descriptor, transaction_identity = _private_dir_at(
                    session_descriptor, TRANSACTION_DIR)
                prepared, prepared_raw = _load_control(
                    transaction_descriptor, PREPARED_NAME)
                _validate_prepared(prepared, prepared_raw)
                if prepared["transaction_identity"] != transaction_identity:
                    raise OpenItemsPublicationCorrupt(
                        "open-items cleanup transaction identity changed")
                computed, computed_raw = _load_control(
                    transaction_descriptor, COMPUTED_NAME)
                _validate_computed(
                    computed, computed_raw, prepared, prepared_raw,
                    transaction_descriptor)
                committed, committed_raw = _load_control(
                    transaction_descriptor, COMMITTED_NAME)
                _validate_committed(
                    committed, committed_raw, prepared, prepared_raw)
                expected_members = {
                    PREPARED_NAME,
                    COMPUTED_NAME,
                    COMMITTED_NAME,
                    *(authority["snapshot"] for authority in prepared["sources"].values()
                      if authority["present"]),
                    *(output["stage"] for output in computed["outputs"].values()),
                }
                members = os.listdir(transaction_descriptor)
                if (
                    len(members) > MAX_TRANSACTION_MEMBERS
                    or set(members) != expected_members
                ):
                    raise OpenItemsPublicationCorrupt(
                        "open-items cleanup member inventory is inconsistent")
                # Recheck persistent truth immediately before deleting its
                # restart controls; this never follows receipt/output links.
                if verify_persistent_receipt(session_dir) != receipt:
                    raise OpenItemsPublicationCorrupt(
                        "open-items persistent receipt changed before cleanup")
                for member in members:
                    opened = _open_regular_at(
                        transaction_descriptor,
                        member,
                        limit=max(MAX_CONTROL_BYTES, MAX_WORKBOOK_BYTES),
                        required=True,
                    )
                    assert opened is not None
                    handle, identity = opened
                    os.close(handle)
                    if identity["mode"] != 0o600:
                        raise OpenItemsPublicationCorrupt(
                            "open-items cleanup member is not private")
                for member in members:
                    os.unlink(member, dir_fd=transaction_descriptor)
                _fsync_directory_descriptor(transaction_descriptor)
                current = os.stat(
                    TRANSACTION_DIR,
                    dir_fd=session_descriptor,
                    follow_symlinks=False,
                )
                if not _same_directory_identity(current, transaction_identity):
                    raise OpenItemsSourceChanged(
                        "open-items transaction changed during cleanup")
                os.rmdir(TRANSACTION_DIR, dir_fd=session_descriptor)
                _fsync_directory_descriptor(session_descriptor)
                return True
            finally:
                if transaction_descriptor is not None:
                    os.close(transaction_descriptor)
                os.close(session_descriptor)


def quarantine_generation(session_dir: str) -> str | None:
    """Move one corrupt private transaction aside without following links."""
    session_dir = os.path.abspath(session_dir)
    parent = _open_directory(session_dir)
    try:
        try:
            transaction, _identity = _private_dir_at(parent, TRANSACTION_DIR)
        except OpenItemsPublicationCorrupt:
            if not os.path.lexists(os.path.join(session_dir, TRANSACTION_DIR)):
                return None
            raise
        else:
            os.close(transaction)
        destination = QUARANTINE_PREFIX + uuid.uuid4().hex
        os.rename(
            TRANSACTION_DIR, destination, src_dir_fd=parent, dst_dir_fd=parent)
        _fsync_directory_descriptor(parent)
        return os.path.join(session_dir, destination)
    finally:
        os.close(parent)


def _authority_matches_original(
    path: str,
    original: Mapping[str, Any],
    *,
    limit: int,
) -> bool:
    try:
        current = _safe_path_authority(path, limit=limit)
    except OpenItemsPublicationCorrupt:
        return False
    return current == dict(original)


def _computed_publication_has_side_effects(
    session_dir: str,
    computed: Mapping[str, Any],
) -> bool:
    """Conservatively detect whether a computed generation began commit.

    A config change may safely retire a merely staged computation, but never
    after ledger, manifest, or canonical/external bytes became observable.
    Any unreadable authority is treated as a side effect, not as permission to
    discard the only recovery control.
    """
    prepared = computed["prepared"]
    originals = prepared["originals"]
    for name, limit in (
        (TRACKER_NAME, MAX_WORKBOOK_BYTES),
        (METRICS_NAME, MAX_METRICS_BYTES),
        (RECEIPT_NAME, MAX_CONTROL_BYTES),
    ):
        if not _authority_matches_original(
            os.path.join(session_dir, name), originals[name], limit=limit
        ):
            return True
    if not _authority_matches_original(
        prepared["config"]["external_path"],
        originals["external"],
        limit=MAX_WORKBOOK_BYTES,
    ):
        return True

    publication = computed["publication"]
    if os.path.lexists(publication["external_temp"]):
        return True
    try:
        rows = external_artifacts.read_entries_strict(session_dir)
    except Exception:
        return True
    if any(
        row.get("path") in {
            publication["external_temp"],
            publication["external_path"],
        }
        for row in rows
        if isinstance(row, dict)
    ):
        return True

    expected = prepared["sources"]["decisions.jsonl"]
    expected_original = {
        "present": expected["present"],
        "identity": expected["identity"],
        "sha256": expected["sha256"],
        "size": expected["size"],
    }
    return not _authority_matches_original(
        os.path.join(session_dir, "decisions.jsonl"),
        expected_original,
        limit=MAX_DECISIONS_BYTES,
    )


def execute_transaction(
    session_dir: str,
    config: Mapping[str, Any],
    compute: Callable[[dict[str, Any]], Mapping[str, Any]],
    *,
    selected_transcript: str = "transcript.txt",
) -> dict[str, Any]:
    """Run/adopt the whole transaction under one exclusive operation.

    ``compute`` receives the prepared authority and returns keyword-compatible
    values for :func:`stage_computed_generation`.  A restart after computed
    state never calls it again.
    """
    session_id = os.path.basename(os.path.normpath(os.path.abspath(session_dir)))
    requested_config = validate_config(dict(config))
    with transaction_operation(session_dir):
        try:
            generation = load_generation(session_dir)
            if generation is not None:
                durable_prepared = (
                    generation
                    if generation["phase"] == "prepared"
                    else generation["prepared"]
                )
                authority_changed = (
                    durable_prepared["config"] != requested_config
                    or durable_prepared["selected_transcript"]
                    != selected_transcript
                )
                if not authority_changed and generation["phase"] == "committed":
                    return verify_committed_generation(session_dir)
                with session_lifecycle.artifact_producer(session_id):
                    _require_summary_admission(session_dir, session_id,
                        route=requested_config["route"])
                if authority_changed:
                    safe_to_replan = generation["phase"] == "prepared" or (
                        generation["phase"] == "computed"
                        and not _computed_publication_has_side_effects(
                            session_dir, generation)
                    )
                    if not safe_to_replan:
                        raise OpenItemsNotEligible(
                            "open-items configuration changed after durable "
                            "publication side effects; preserve the old "
                            "receipt and start a new explicit generation")
                    with session_lifecycle.artifact_producer(session_id):
                        quarantine_generation(session_dir)
                    generation = None
            if generation is None:
                prepared = prepare_generation(
                    session_dir,
                    requested_config,
                    selected_transcript=selected_transcript,
                )
            else:
                prepared = (
                    generation
                    if generation["phase"] == "prepared"
                    else generation["prepared"]
                )
            if generation is not None and generation["phase"] == "committed":
                return verify_committed_generation(session_dir)
            if generation is None or generation["phase"] == "prepared":
                # An adopted prepared generation must not bypass current
                # summary admission before computation after a restart.
                with session_lifecycle.artifact_producer(session_id):
                    _require_summary_admission(session_dir, session_id,
                        route=prepared["config"]["route"])
                attempt_deadline = (
                    time.monotonic()
                    + prepared["config"]["runtime_limit_seconds"]
                )
                result = dict(compute(prepared))
                if time.monotonic() >= attempt_deadline:
                    raise OpenItemsRetryable(
                        "open-items computation exceeded its prepared runtime bound")
                computed = stage_computed_generation(
                    session_dir, prepared, **result)
            else:
                computed = generation
            return publish_generation(session_dir, computed)
        except (OSError, OpenItemsPublicationCorrupt):
            if session_lifecycle.is_tombstoned(session_id):
                raise session_lifecycle.SessionPurged(
                    "session artifact production is fenced") from None
            raise
