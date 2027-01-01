"""Crash-safe, digest-bound terminal-result delivery outbox.

Processing completion and UI delivery are intentionally separate concerns.
This module only persists terminal payloads, pages pending work, and records an
ACK bound to the exact result and manifest digests.  No broadcaster is wired
here.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sqlite3
import stat
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from authoritative_result import (
    AuthoritativeResultError,
    MAX_JSON_NODES,
    _AnchoredConnection,
    _SessionAnchor,
    _assert_private_file_identity,
    _canonical_json,
    _connection_anchor,
    _fsync_directory,
    _identity,
    _open_session_anchor,
    _sqlite_read_snapshot,
    _validate_json_tree,
    _validate_session_directory,
    load_result,
    verified_completion_binding,
)


DB_NAME = "terminal_delivery.sqlite3"
SCHEMA_VERSION = 1
MAX_PENDING_PAGE = 128
MAX_PAYLOAD_BYTES = 256 * 1024
MAX_UID_BYTES = 512
MAX_SESSION_ID_BYTES = 512
MAX_ORDINAL_VALUE = (1 << 63) - 1
_SHA256_BYTES = 64
_MAX_JAVASCRIPT_SAFE_INTEGER = (1 << 53) - 1
_TRANSLATION_UTTERANCE_ID = re.compile(r"utt_(0|[1-9][0-9]*)\Z")
_TRANSLATION_PAYLOAD_FIELDS = frozenset(
    {
        "type",
        "session_id",
        "job_id",
        "id",
        "text",
        "translation",
        "language",
        "direction",
        "speaker",
        "channel",
    }
)
_DELIVERY_COLUMNS = (
    "ordinal",
    "session_id",
    "uid",
    "result_bundle_sha256",
    "manifest_sha256",
    "payload_json",
    "payload_sha256",
    "created_ns",
    "acked_ns",
)
_FIELD_STORAGE_LIMITS: dict[str, tuple[int, bool, str]] = {
    "ordinal": (20, False, "integer"),
    "session_id": (MAX_SESSION_ID_BYTES, False, "text"),
    "uid": (MAX_UID_BYTES, False, "text"),
    "result_bundle_sha256": (_SHA256_BYTES, False, "text"),
    "manifest_sha256": (_SHA256_BYTES, False, "text"),
    "payload_json": (MAX_PAYLOAD_BYTES, False, "text"),
    "payload_sha256": (_SHA256_BYTES, False, "text"),
    "created_ns": (20, False, "integer"),
    "acked_ns": (20, True, "integer"),
}
MAX_DELIVERY_ROW_BYTES = sum(
    maximum for maximum, _nullable, _storage_type in _FIELD_STORAGE_LIMITS.values()
)
MAX_PENDING_PAGE_BYTES = MAX_PENDING_PAGE * MAX_DELIVERY_ROW_BYTES
_DELIVERY_SELECT = ",".join(_DELIVERY_COLUMNS)


def _storage_preflight_select() -> str:
    """Measure only correctly typed scalars, without materializing casts."""
    expressions: list[str] = []
    for field, (_maximum, _nullable, expected_type) in _FIELD_STORAGE_LIMITS.items():
        expressions.append(f"typeof({field}) AS {field}_type")
        if expected_type == "text":
            expressions.append(
                f"CASE WHEN typeof({field})='text' THEN "
                f"octet_length({field}) END AS {field}_bytes"
            )
        else:
            expressions.append(
                f"CASE WHEN typeof({field})='integer' THEN "
                f"({field}>=0 AND {field}<={MAX_ORDINAL_VALUE}) END "
                f"AS {field}_in_range"
            )
    return ",".join(expressions)


_PREFLIGHT_SELECT = _storage_preflight_select()


class TerminalDeliveryError(RuntimeError):
    """The exact terminal-delivery authority cannot be proven."""


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _valid_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _validate_key(
    session_id: str,
    uid: str,
    result_bundle_sha256: str,
    manifest_sha256: str,
) -> None:
    if (
        not isinstance(session_id, str)
        or not session_id
        or len(session_id) > MAX_SESSION_ID_BYTES
        or not isinstance(uid, str)
        or not uid
        or len(uid) > MAX_UID_BYTES
    ):
        raise TerminalDeliveryError("terminal delivery identity is invalid")
    try:
        session_id_bytes = len(session_id.encode("utf-8"))
        uid_bytes = len(uid.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise TerminalDeliveryError("terminal delivery identity is invalid") from exc
    if (
        not session_id
        or session_id_bytes > MAX_SESSION_ID_BYTES
        or not uid
        or uid_bytes > MAX_UID_BYTES
        or not _valid_sha256(result_bundle_sha256)
        or not _valid_sha256(manifest_sha256)
    ):
        raise TerminalDeliveryError("terminal delivery identity is invalid")


def _validate_session_id(session_id: object) -> None:
    if (
        not isinstance(session_id, str)
        or not session_id
        or len(session_id) > MAX_SESSION_ID_BYTES
    ):
        raise TerminalDeliveryError("terminal delivery identity is invalid")
    try:
        encoded = session_id.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise TerminalDeliveryError("terminal delivery identity is invalid") from exc
    if len(encoded) > MAX_SESSION_ID_BYTES:
        raise TerminalDeliveryError("terminal delivery identity is invalid")


def validate_translation_payload(
    payload: Mapping[str, Any],
    *,
    expected_session_id: str | None = None,
) -> dict[str, Any]:
    """Return the exact bounded UI replay payload or fail closed.

    A replay is deliberately self-contained: the source row may have vanished
    with a renderer process crash, so a translation-only event cannot prove
    that the recovered English belongs to the recovered Korean.  The payload
    contains both texts and only immutable fields selected by the authoritative
    result transaction.  Volatile trace/timing data is excluded so retrying the
    same result after a crash produces byte-identical outbox authority.
    """
    if not isinstance(payload, Mapping):
        raise TerminalDeliveryError("terminal translation payload is invalid")
    try:
        snapshot = dict(payload)
    except (TypeError, ValueError) as exc:
        raise TerminalDeliveryError("terminal translation payload is invalid") from exc
    if set(snapshot) != _TRANSLATION_PAYLOAD_FIELDS:
        raise TerminalDeliveryError("terminal translation payload fields are invalid")
    session_id = snapshot.get("session_id")
    _validate_session_id(session_id)
    if expected_session_id is not None and session_id != expected_session_id:
        raise TerminalDeliveryError("terminal delivery session identity conflicts")
    utterance_id = snapshot.get("id")
    job_id = snapshot.get("job_id")
    source = snapshot.get("text")
    translation = snapshot.get("translation")
    direction = snapshot.get("direction")
    language = snapshot.get("language")
    speaker = snapshot.get("speaker")
    channel = snapshot.get("channel")
    if (
        snapshot.get("type") != "terminal_translation"
        or isinstance(utterance_id, bool)
        or not isinstance(utterance_id, int)
        or utterance_id < 0
        or utterance_id > _MAX_JAVASCRIPT_SAFE_INTEGER
        or not isinstance(job_id, str)
        or not job_id
        or not isinstance(source, str)
        or not source
        or not isinstance(translation, str)
        or not translation
        or direction not in {"ko-en", "en-ko", "zh-en", "zh-ko"}
        or language != direction.split("-", 1)[0]
        or not isinstance(speaker, str)
        or not speaker
        or channel not in {"mic", "system"}
    ):
        raise TerminalDeliveryError("terminal translation payload is invalid")
    try:
        _validate_json_tree(
            snapshot,
            label="terminal translation payload",
            max_string_bytes=MAX_PAYLOAD_BYTES,
        )
        encoded = _canonical_json(snapshot).encode("utf-8")
    except (AuthoritativeResultError, RecursionError, TypeError, ValueError) as exc:
        raise TerminalDeliveryError("terminal translation payload is invalid") from exc
    if len(encoded) > MAX_PAYLOAD_BYTES:
        raise TerminalDeliveryError("terminal translation payload exceeds its bound")
    return snapshot


def translation_payload_from_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """Project a completed authoritative result into stable UI replay bytes."""
    if not isinstance(result, Mapping):
        raise TerminalDeliveryError("terminal translation result is invalid")
    manifest = result.get("manifest_record")
    utterance_key = result.get("utterance_id")
    if not isinstance(manifest, Mapping) or not isinstance(utterance_key, str):
        raise TerminalDeliveryError("terminal translation result is incomplete")
    match = _TRANSLATION_UTTERANCE_ID.fullmatch(utterance_key)
    if match is None:
        raise TerminalDeliveryError(
            "terminal translation utterance identity is invalid"
        )
    try:
        utterance_id = int(match.group(1))
    except (TypeError, ValueError) as exc:
        raise TerminalDeliveryError(
            "terminal translation utterance identity is invalid"
        ) from exc
    session_id = result.get("session_id")
    source = result.get("source_text")
    translation = result.get("translation")
    direction = result.get("direction")
    bundle_sha256 = result.get("bundle_sha256")
    manifest_sha256 = result.get("manifest_sha256")
    if (
        not _valid_sha256(bundle_sha256)
        or not _valid_sha256(manifest_sha256)
        or manifest.get("id") != utterance_key
        or manifest.get("session_id") != session_id
        or manifest.get("asr_text") != source
        or manifest.get("mt_text") != translation
        or manifest.get("direction") != direction
        or manifest.get("result_bundle_sha256") != bundle_sha256
    ):
        raise TerminalDeliveryError("terminal translation result authority conflicts")
    return validate_translation_payload(
        {
            "type": "terminal_translation",
            "session_id": session_id,
            "job_id": result.get("job_id"),
            "id": utterance_id,
            "text": source,
            "translation": translation,
            "language": manifest.get("lang"),
            "direction": direction,
            "speaker": manifest.get("speaker"),
            "channel": manifest.get("channel"),
        },
        expected_session_id=str(session_id),
    )


def enqueue_translation_result(
    directory: str | os.PathLike[str],
    *,
    result: Mapping[str, Any],
) -> dict[str, Any]:
    """Persist one completed translation for renderer crash/reconnect replay."""
    payload = translation_payload_from_result(result)
    bundle_sha256 = str(result["bundle_sha256"])
    return enqueue(
        directory,
        session_id=str(payload["session_id"]),
        uid=f"translation:{bundle_sha256}",
        result_bundle_sha256=bundle_sha256,
        manifest_sha256=str(result["manifest_sha256"]),
        payload=payload,
    )


def verify_translation_delivery(
    directory: str | os.PathLike[str],
    *,
    row: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind one outbox row back to the exact durable result projections."""
    if not isinstance(row, Mapping):
        raise TerminalDeliveryError("terminal translation delivery is invalid")
    payload = validate_translation_payload(
        row.get("payload"), expected_session_id=row.get("session_id")
    )
    result_sha = row.get("result_bundle_sha256")
    manifest_sha = row.get("manifest_sha256")
    if (
        not _valid_sha256(result_sha)
        or not _valid_sha256(manifest_sha)
        or row.get("uid") != f"translation:{result_sha}"
    ):
        raise TerminalDeliveryError("terminal translation delivery identity conflicts")
    try:
        proof = verified_completion_binding(
            directory,
            session_id=payload["session_id"],
            job_id=payload["job_id"],
            source_text=payload["text"],
            direction=payload["direction"],
            expected_result_bundle_sha256=result_sha,
            expected_manifest_sha256=manifest_sha,
        )
        result = load_result(
            directory,
            session_id=payload["session_id"],
            job_id=payload["job_id"],
            source_text=payload["text"],
            direction=payload["direction"],
        )
    except AuthoritativeResultError as exc:
        raise TerminalDeliveryError(
            "terminal translation result authority is unavailable"
        ) from exc
    if proof is None or result is None:
        raise TerminalDeliveryError(
            "terminal translation result authority is unavailable"
        )
    if translation_payload_from_result(result) != payload:
        raise TerminalDeliveryError("terminal translation payload authority conflicts")
    return payload


def pending_verified_translations(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    limit: int = 1,
) -> list[dict[str, Any]]:
    """Return only outbox rows still proven by the result database/files."""
    rows = pending(directory, session_id=session_id, limit=limit)
    for row in rows:
        row["payload"] = verify_translation_delivery(directory, row=row)
    return rows


def acknowledge_translation(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    uid: str,
    result_bundle_sha256: str,
    manifest_sha256: str,
    payload_sha256: str,
) -> bool:
    """ACK the proven head row only; reordering or stale ACKs fail closed."""
    rows = pending(directory, session_id=session_id, limit=1)
    if not rows:
        return False
    row = rows[0]
    if (
        row.get("uid") != uid
        or row.get("result_bundle_sha256") != result_bundle_sha256
        or row.get("manifest_sha256") != manifest_sha256
        or row.get("payload_sha256") != payload_sha256
    ):
        raise TerminalDeliveryError(
            "terminal delivery acknowledgement identity conflicts"
        )
    verify_translation_delivery(directory, row=row)
    return acknowledge(
        directory,
        session_id=session_id,
        uid=uid,
        result_bundle_sha256=result_bundle_sha256,
        manifest_sha256=manifest_sha256,
        payload_sha256=payload_sha256,
    )


def _load_metadata_value(
    conn: Any,
    key: str,
    *,
    maximum: int,
) -> str | None:
    with _sqlite_read_snapshot(conn, "terminal_delivery_metadata"):
        metadata = conn.execute(
            "SELECT typeof(value) AS value_type,"
            "CASE WHEN typeof(value)='text' THEN octet_length(value) END "
            "AS value_bytes FROM metadata WHERE key=?",
            (key,),
        ).fetchone()
        if metadata is None:
            return None
        if metadata["value_type"] != "text":
            raise TerminalDeliveryError(
                "terminal delivery metadata storage type is invalid"
            )
        length = metadata["value_bytes"]
        if not isinstance(length, int) or length < 0 or length > maximum:
            raise TerminalDeliveryError(
                "terminal delivery metadata exceeds its storage bound"
            )
        row = conn.execute(
            "SELECT value FROM metadata WHERE key=?",
            (key,),
        ).fetchone()
        if row is None or not isinstance(row["value"], str):
            raise TerminalDeliveryError(
                "terminal delivery metadata changed during validation"
            )
        return row["value"]


@contextlib.contextmanager
def _connection(
    directory: str | os.PathLike[str],
    session_id: str,
) -> Iterator[tuple[_AnchoredConnection, _SessionAnchor]]:
    session = Path(directory)
    try:
        expected_identity = _validate_session_directory(session, session_id)
        session_fd, session_identity, guarded = _open_session_anchor(
            session, expected_identity=expected_identity
        )
    except AuthoritativeResultError as exc:
        raise TerminalDeliveryError("terminal delivery session is unsafe") from exc
    anchor = _SessionAnchor(session, session_fd, session_identity, guarded)
    database_fd: int | None = None
    raw_conn: sqlite3.Connection | None = None
    conn: _AnchoredConnection | None = None
    try:
        flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            database_fd = anchor.open(DB_NAME, flags | os.O_CREAT | os.O_EXCL)
        except FileExistsError:
            database_fd = anchor.open(DB_NAME, flags)
        metadata = os.fstat(database_fd)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise TerminalDeliveryError(
                "terminal delivery database is not a private file"
            )
        database_identity = _identity(metadata)
        path = session / DB_NAME
        anchor.validate()
        connection_uri = f"{path.absolute().as_uri()}?mode=rw"
        raw_conn = sqlite3.connect(
            connection_uri, timeout=1.0, isolation_level=None, uri=True
        )
        anchor.validate()
        _assert_private_file_identity(
            path, database_fd, database_identity, "delivery database"
        )
        raw_conn.row_factory = sqlite3.Row
        conn = _AnchoredConnection(
            raw_conn,
            anchor,
            owns_anchor=False,
            database_path=path,
            database_descriptor=database_fd,
            database_identity=database_identity,
            owns_database=False,
        )
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS metadata ("
            "key TEXT PRIMARY KEY,value TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS deliveries ("
            "ordinal INTEGER PRIMARY KEY AUTOINCREMENT,"
            "session_id TEXT NOT NULL,"
            "uid TEXT NOT NULL UNIQUE,"
            "result_bundle_sha256 TEXT NOT NULL,"
            "manifest_sha256 TEXT NOT NULL,"
            "payload_json TEXT NOT NULL,"
            "payload_sha256 TEXT NOT NULL,"
            "created_ns INTEGER NOT NULL,"
            "acked_ns INTEGER,"
            "UNIQUE(session_id,uid,result_bundle_sha256,manifest_sha256))"
        )
        conn.execute(
            "INSERT OR IGNORE INTO metadata(key,value) VALUES('schema_version',?)",
            (str(SCHEMA_VERSION),),
        )
        version = _load_metadata_value(conn, "schema_version", maximum=16)
        if version != str(SCHEMA_VERSION):
            raise TerminalDeliveryError("terminal delivery schema is unsupported")
        conn.execute("BEGIN IMMEDIATE")
        marker = _load_metadata_value(conn, "database_name_durable", maximum=1)
        if marker is None:
            os.fsync(database_fd)
            anchor.validate()
            _fsync_directory(session, anchor=anchor)
            conn.execute(
                "INSERT INTO metadata(key,value) VALUES('database_name_durable','1')"
            )
        elif marker != "1":
            raise TerminalDeliveryError(
                "terminal delivery database durability marker is invalid"
            )
        conn.execute("COMMIT")
        conn.validate()
        yield conn, anchor
        conn.validate()
    except (OSError, sqlite3.Error, AuthoritativeResultError) as exc:
        if isinstance(exc, TerminalDeliveryError):
            raise
        raise TerminalDeliveryError("terminal delivery storage is unavailable") from exc
    finally:
        if raw_conn is not None:
            with contextlib.suppress(Exception):
                raw_conn.close()
        if database_fd is not None:
            os.close(database_fd)
        os.close(session_fd)


def _validated_row(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    payload_json = result.get("payload_json")
    if not isinstance(payload_json, str):
        raise TerminalDeliveryError("terminal delivery payload is invalid")
    encoded = payload_json.encode("utf-8")
    if len(encoded) > MAX_PAYLOAD_BYTES or result.get("payload_sha256") != _sha256(
        encoded
    ):
        raise TerminalDeliveryError("terminal delivery payload authority conflicts")
    try:
        payload = json.loads(payload_json)
    except json.JSONDecodeError as exc:
        raise TerminalDeliveryError("terminal delivery payload is invalid") from exc
    try:
        _validate_json_tree(
            payload,
            label="terminal delivery payload",
            max_string_bytes=MAX_PAYLOAD_BYTES,
        )
    except AuthoritativeResultError as exc:
        raise TerminalDeliveryError(
            "terminal delivery payload exceeds its structural bound"
        ) from exc
    if not isinstance(payload, dict) or _canonical_json(payload) != payload_json:
        raise TerminalDeliveryError("terminal delivery payload is not canonical")
    _validate_key(
        result.get("session_id"),
        result.get("uid"),
        result.get("result_bundle_sha256"),
        result.get("manifest_sha256"),
    )
    if not _valid_sha256(result.get("payload_sha256")):
        raise TerminalDeliveryError("terminal delivery payload digest is invalid")
    if (
        isinstance(result.get("ordinal"), bool)
        or not isinstance(result.get("ordinal"), int)
        or result["ordinal"] < 1
        or isinstance(result.get("created_ns"), bool)
        or not isinstance(result.get("created_ns"), int)
        or result["created_ns"] < 0
        or (
            result.get("acked_ns") is not None
            and (
                isinstance(result["acked_ns"], bool)
                or not isinstance(result["acked_ns"], int)
                or result["acked_ns"] < 0
            )
        )
    ):
        raise TerminalDeliveryError("terminal delivery ordinal is invalid")
    result["payload"] = payload
    return result


def _preflight_row(metadata: sqlite3.Row) -> int:
    total = 0
    for field, limits in _FIELD_STORAGE_LIMITS.items():
        maximum, nullable, expected_type = limits
        storage_type = metadata[f"{field}_type"]
        if nullable and storage_type == "null":
            continue
        if storage_type != expected_type:
            raise TerminalDeliveryError(
                f"terminal delivery {field} storage type is invalid"
            )
        if expected_type == "integer":
            if metadata[f"{field}_in_range"] != 1:
                raise TerminalDeliveryError(
                    f"terminal delivery {field} exceeds its byte bound"
                )
            continue
        length = metadata[f"{field}_bytes"]
        if not isinstance(length, int) or length < 0 or length > maximum:
            label = "payload" if field == "payload_json" else field
            raise TerminalDeliveryError(
                f"terminal delivery {label} exceeds its byte bound"
            )
        total += length
    if total > MAX_DELIVERY_ROW_BYTES:
        raise TerminalDeliveryError("terminal delivery row exceeds its byte bound")
    return total


def _preflight_delivery_key_domain(
    conn: Any,
    *,
    expected_session_id: str | None = None,
) -> None:
    """Reject corrupt indexed identities before a keyed lookup can miss."""
    wrong_ordinal_type = conn.execute(
        "SELECT 1 FROM deliveries WHERE typeof(ordinal)<>'integer' LIMIT 1"
    ).fetchone()
    if wrong_ordinal_type is not None:
        raise TerminalDeliveryError("terminal delivery ordinal storage type is invalid")
    invalid_ordinal = conn.execute(
        "SELECT 1 FROM deliveries WHERE ordinal<1 OR ordinal>? LIMIT 1",
        (MAX_ORDINAL_VALUE,),
    ).fetchone()
    if invalid_ordinal is not None:
        raise TerminalDeliveryError("terminal delivery ordinal is invalid")
    for field, maximum in (
        ("uid", MAX_UID_BYTES),
        ("session_id", MAX_SESSION_ID_BYTES),
    ):
        wrong_type = conn.execute(
            f"SELECT 1 FROM deliveries WHERE typeof({field})<>'text' LIMIT 1"
        ).fetchone()
        if wrong_type is not None:
            raise TerminalDeliveryError(
                f"terminal delivery {field} storage type is invalid"
            )
        invalid_length = conn.execute(
            f"SELECT 1 FROM deliveries WHERE octet_length({field})<1 OR "
            f"octet_length({field})>? LIMIT 1",
            (maximum,),
        ).fetchone()
        if invalid_length is not None:
            raise TerminalDeliveryError(
                f"terminal delivery {field} exceeds its byte bound"
            )
    if expected_session_id is not None:
        foreign = conn.execute(
            "SELECT 1 FROM deliveries WHERE session_id<>? LIMIT 1",
            (expected_session_id,),
        ).fetchone()
        if foreign is not None:
            raise TerminalDeliveryError("terminal delivery session identity conflicts")


def _load_uid(
    conn: Any,
    uid: str,
) -> sqlite3.Row | None:
    with _sqlite_read_snapshot(conn, "terminal_delivery_uid"):
        _preflight_delivery_key_domain(
            conn,
            expected_session_id=_connection_anchor(conn).directory.name,
        )
        metadata = conn.execute(
            f"SELECT rowid AS _locator,{_PREFLIGHT_SELECT} FROM deliveries WHERE uid=?",
            (uid,),
        ).fetchone()
        if metadata is None:
            return None
        _preflight_row(metadata)
        return conn.execute(
            f"SELECT {_DELIVERY_SELECT} FROM deliveries WHERE rowid=?",
            (metadata["_locator"],),
        ).fetchone()


def enqueue(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    uid: str,
    result_bundle_sha256: str,
    manifest_sha256: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Persist one exact terminal payload; retries return the same row."""
    _validate_key(session_id, uid, result_bundle_sha256, manifest_sha256)
    if not isinstance(payload, Mapping):
        raise TerminalDeliveryError("terminal delivery payload must be an object")
    try:
        if len(payload) > MAX_JSON_NODES:
            raise TerminalDeliveryError(
                "terminal delivery payload exceeds its structural bound"
            )
        snapshot = dict(payload)
        _validate_json_tree(
            snapshot,
            label="terminal delivery payload",
            max_string_bytes=MAX_PAYLOAD_BYTES,
        )
        payload_json = _canonical_json(snapshot)
    except (AuthoritativeResultError, RecursionError, TypeError, ValueError) as exc:
        raise TerminalDeliveryError(
            "terminal delivery payload is not canonicalizable"
        ) from exc
    if len(payload_json) > MAX_PAYLOAD_BYTES:
        raise TerminalDeliveryError("terminal delivery payload exceeds its bound")
    payload_bytes = payload_json.encode("utf-8")
    if len(payload_bytes) > MAX_PAYLOAD_BYTES:
        raise TerminalDeliveryError("terminal delivery payload exceeds its bound")
    payload_sha256 = _sha256(payload_bytes)
    with _connection(directory, session_id) as (conn, anchor):
        conn.execute("BEGIN IMMEDIATE")
        anchor.validate()
        existing = _load_uid(conn, uid)
        if existing is None:
            conn.execute(
                "INSERT INTO deliveries("
                "session_id,uid,result_bundle_sha256,manifest_sha256,"
                "payload_json,payload_sha256,created_ns"
                ") VALUES(?,?,?,?,?,?,?)",
                (
                    session_id,
                    uid,
                    result_bundle_sha256,
                    manifest_sha256,
                    payload_json,
                    payload_sha256,
                    time.time_ns(),
                ),
            )
        else:
            observed = _validated_row(existing)
            if (
                observed["session_id"] != session_id
                or observed["result_bundle_sha256"] != result_bundle_sha256
                or observed["manifest_sha256"] != manifest_sha256
                or observed["payload_sha256"] != payload_sha256
            ):
                raise TerminalDeliveryError(
                    "terminal delivery uid conflicts with existing authority"
                )
        anchor.validate()
        conn.execute("COMMIT")
        row = _load_uid(conn, uid)
        return _validated_row(row)


def pending(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    after_ordinal: int = 0,
    limit: int = 64,
) -> list[dict[str, Any]]:
    """Return one bounded pending page ordered by its durable cursor."""
    _validate_session_id(session_id)
    if (
        isinstance(after_ordinal, bool)
        or not isinstance(after_ordinal, int)
        or after_ordinal < 0
        or after_ordinal > MAX_ORDINAL_VALUE
        or isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
        or limit > MAX_PENDING_PAGE
    ):
        raise TerminalDeliveryError("terminal delivery page bound is invalid")
    with _connection(directory, session_id) as (conn, anchor):
        conn.execute("BEGIN")
        anchor.validate()
        with _sqlite_read_snapshot(conn, "terminal_delivery_pending"):
            # This database belongs to exactly one session.  Select every
            # unresolved row so a corrupt-but-well-formed foreign session_id
            # cannot turn a pending liability into an empty page.
            _preflight_delivery_key_domain(conn, expected_session_id=session_id)
            page = conn.execute(
                f"SELECT rowid AS _locator,{_PREFLIGHT_SELECT} "
                "FROM deliveries WHERE ordinal>? AND ("
                "acked_ns IS NULL OR typeof(acked_ns)<>'integer' OR acked_ns<0"
                ") ORDER BY ordinal LIMIT ?",
                (after_ordinal, limit),
            ).fetchall()
            page_bytes = 0
            for item in page:
                page_bytes += _preflight_row(item)
                if page_bytes > MAX_PENDING_PAGE_BYTES:
                    raise TerminalDeliveryError(
                        "terminal delivery page exceeds its byte bound"
                    )
            rows = []
            for item in page:
                row = conn.execute(
                    f"SELECT {_DELIVERY_SELECT} FROM deliveries WHERE rowid=?",
                    (item["_locator"],),
                ).fetchone()
                delivery = _validated_row(row)
                if delivery["session_id"] != session_id:
                    raise TerminalDeliveryError(
                        "terminal delivery session identity conflicts"
                    )
                rows.append(delivery)
        conn.execute("COMMIT")
        anchor.validate()
        conn.validate()
        return rows


def acknowledge(
    directory: str | os.PathLike[str],
    *,
    session_id: str,
    uid: str,
    result_bundle_sha256: str,
    manifest_sha256: str,
    payload_sha256: str | None = None,
) -> bool:
    """ACK only the exact digest-bound identity; mismatches fail closed."""
    _validate_key(session_id, uid, result_bundle_sha256, manifest_sha256)
    if payload_sha256 is not None and not _valid_sha256(payload_sha256):
        raise TerminalDeliveryError("terminal delivery identity is invalid")
    with _connection(directory, session_id) as (conn, anchor):
        conn.execute("BEGIN IMMEDIATE")
        anchor.validate()
        row = _load_uid(conn, uid)
        if row is None:
            conn.execute("ROLLBACK")
            return False
        delivery = _validated_row(row)
        if (
            delivery["session_id"] != session_id
            or delivery["result_bundle_sha256"] != result_bundle_sha256
            or delivery["manifest_sha256"] != manifest_sha256
            or (
                payload_sha256 is not None
                and delivery["payload_sha256"] != payload_sha256
            )
        ):
            raise TerminalDeliveryError(
                "terminal delivery acknowledgement identity conflicts"
            )
        if delivery["acked_ns"] is None:
            conn.execute(
                "UPDATE deliveries SET acked_ns=? WHERE ordinal=? AND acked_ns IS NULL",
                (time.time_ns(), int(delivery["ordinal"])),
            )
        anchor.validate()
        conn.execute("COMMIT")
        return True
