"""Bounded durable high-water-mark authority for capture PCM.

This module is connected to the live capture protocol through
``DurableSessionRecorder`` and ``CaptureDurabilityCoordinator``.  It provides
the synchronous, single-owner authority that orders PCM strong-sync, snapshot
commit, and cumulative helper acknowledgement.  A normal canonical append
receipt is *not* a stable storage acknowledgement.

The authority is one complete dual-lane snapshot, stored as canonical JSON in
one STRICT SQLite row.  SQLite WAL/FULL protects the transaction and an
application SHA-256 protects the meaning of the payload from accidental or
partial corruption.  Recovery accepts only a fully validated old or new
snapshot; it never infers authority from file sizes or a partial row.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import errno
import hashlib
import hmac
import json
import os
import re
import sqlite3
import stat
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

if os.name == "nt":  # held-handle equivalents; POSIX keeps the real module
    import windows_capture_os as os

try:  # Windows deliberately has no stable capture profile in Wave 1A.
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - exercised by Windows import tests
    _fcntl = None


CAPTURE_HWM_FILENAME = "capture_hwm.sqlite3"
CAPTURE_HWM_APPLICATION_ID = 0x4D48574D  # ASCII "MHWM"
CAPTURE_HWM_USER_VERSION = 2
CAPTURE_HWM_SCHEMA_VERSION = 2
CAPTURE_HWM_PAGE_SIZE = 4096
CAPTURE_HWM_DATABASE_SIZE_LIMIT = 1_048_576
CAPTURE_HWM_JOURNAL_SIZE_LIMIT = 1_048_576
CAPTURE_HWM_CHECKPOINT_INTERVAL = 32
CAPTURE_HWM_MAX_CHECKPOINT_INTERVAL = 64

_TABLE = "capture_hwm_snapshot"
_TERMINAL_TABLE = "capture_lane_terminal"
_ALIGNMENT_SLOT_BYTES = 4096
_MAX_SQLITE_INTEGER = (1 << 63) - 1
_MAX_STREAM_EPOCH = (1 << 64) - 1
_MAX_CANONICAL_SAMPLES = _MAX_SQLITE_INTEGER // 2
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_sqlite_connect = sqlite3.connect


class CaptureHWMError(RuntimeError):
    """Base class for capture HWM authority failures."""


class CaptureHWMValidationError(CaptureHWMError):
    """Stored schema or authority data failed closed validation."""


class CaptureHWMStaleOwnerError(CaptureHWMError):
    """A stale recorder incarnation or generation attempted a mutation."""


class CaptureHWMPathAuthorityError(CaptureHWMValidationError):
    """An admitted HWM pathname lost its exact inode/link authority."""


class CaptureHWMIndeterminateError(CaptureHWMError):
    """A commit may have landed; the connection is unusable until reopen."""


class CaptureHWMThreadError(CaptureHWMError):
    """The one-owner SQLite connection was used from another thread."""


class StableStorageUnsupported(CaptureHWMError):
    """The requested platform persistence contract is unavailable."""


class CaptureLifecycle(str, enum.Enum):
    OPEN = "OPEN"
    DRAINING = "DRAINING"
    SEALED = "SEALED"


class CaptureTerminalReason(str, enum.Enum):
    """Verified terminal event that permits replacing one lane epoch."""

    EOS_ACKED = "EOS_ACKED"
    HELPER_RECONCILED = "HELPER_RECONCILED"


class DurabilityProfile(str, enum.Enum):
    """Persistence profile used by the synchronous foundation.

    ``MACOS_FULLFSYNC`` is the only profile that may eventually support an
    external ``stable_storage`` claim.  ``TEST_ONLY_FSYNC`` exists so the
    snapshot/store invariants can be exercised on Linux CI; it is explicitly
    not equivalent to the macOS power-loss contract.  Windows has no stable
    profile in Wave 1A.
    """

    MACOS_FULLFSYNC = "macos_fullfsync"
    TEST_ONLY_FSYNC = "test_only_fsync"
    # FlushFileBuffers plus a directory barrier through a registered
    # ``WindowsDurabilityBackend``; not admitted until one registers itself.
    WINDOWS_WRITE_THROUGH = "windows_write_through"
    # TEMPORARY owner decision C (owner's Windows laptop, development builds
    # only): ordinary flush + os.fsync, no power-loss guarantee.  Remove once
    # WINDOWS_WRITE_THROUGH passes its Windows tests.
    WINDOWS_DEV_ORDINARY_FLUSH = "windows_dev_ordinary_flush"

    @property
    def supports_power_loss_contract(self) -> bool:
        if self is DurabilityProfile.WINDOWS_WRITE_THROUGH:
            return bool(
                sys.platform == "win32" and _windows_backend is not None
            )
        return bool(
            self is DurabilityProfile.MACOS_FULLFSYNC
            and sys.platform == "darwin"
            and _fcntl is not None
            and hasattr(_fcntl, "F_FULLFSYNC")
        )


class CaptureHWMReceiptMode(str, enum.Enum):
    """How SQLite reaches the verified main-file receipt boundary."""

    FULL_COMMIT_MAIN_V1 = "full_commit_main_v1"
    CHECKPOINT_AUTHORITATIVE_MAIN_V1 = "checkpoint_authoritative_main_v1"


def _receipt_mode(value: Any) -> CaptureHWMReceiptMode:
    if type(value) is not CaptureHWMReceiptMode:
        raise CaptureHWMValidationError(
            "receipt_mode must be an exact CaptureHWMReceiptMode"
        )
    return value


def checkpoint_authoritative_sqlite_eligible(
    version: tuple[int, int, int] | None = None,
) -> bool:
    """Return whether SQLite contains the upstream WAL-reset race fix."""
    observed = sqlite3.sqlite_version_info if version is None else version
    if (
        type(observed) is not tuple
        or len(observed) < 3
        or any(type(item) is not int for item in observed[:3])
    ):
        return False
    normalized = observed[:3]
    return bool(
        normalized >= (3, 51, 3)
        or (normalized[:2] == (3, 50) and normalized >= (3, 50, 7))
        or (normalized[:2] == (3, 44) and normalized >= (3, 44, 6))
    )


def require_receipt_mode(
    receipt_mode: CaptureHWMReceiptMode,
    durability_profile: DurabilityProfile,
) -> CaptureHWMReceiptMode:
    receipt_mode = _receipt_mode(receipt_mode)
    if receipt_mode is CaptureHWMReceiptMode.CHECKPOINT_AUTHORITATIVE_MAIN_V1:
        if not durability_profile.supports_power_loss_contract:
            raise StableStorageUnsupported(
                "checkpoint-authoritative receipts require macOS F_FULLFSYNC"
            )
        if not checkpoint_authoritative_sqlite_eligible():
            raise StableStorageUnsupported(
                "checkpoint-authoritative receipts require a fixed SQLite build"
            )
    return receipt_mode


def _plain_int(value: Any, name: str, *, minimum: int = 0,
               maximum: int = _MAX_SQLITE_INTEGER) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise CaptureHWMValidationError(f"{name} must be an integer")
    if value < minimum or value > maximum:
        raise CaptureHWMValidationError(f"{name} is outside its valid range")
    return value


def _canonical_uuid(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise CaptureHWMValidationError(f"{name} must be a UUID string")
    try:
        normalized = str(uuid.UUID(value))
    except (ValueError, AttributeError) as exc:
        raise CaptureHWMValidationError(f"{name} is not a valid UUID") from exc
    if value != normalized:
        raise CaptureHWMValidationError(f"{name} is not a canonical UUID")
    return normalized


@dataclasses.dataclass(frozen=True, slots=True)
class CaptureAlignment:
    """Versioned timeline state captured at a frame's admission boundary."""

    origin_100ns: int
    deadband_samples: int
    max_gap_samples: int
    no_drop: bool
    cursor_after: int
    sample_rate: int
    clock: str
    version: int = 1
    recovered_helper_ledger_sha256: str | None = None

    def __post_init__(self) -> None:
        if (
            type(self.version) is not int
            or self.version != 1
            or type(self.sample_rate) is not int
            or self.sample_rate != 16_000
            or self.clock != "wasapi-qpc-100ns"
            or type(self.no_drop) is not bool
        ):
            raise CaptureHWMValidationError("capture alignment policy is invalid")
        _plain_int(self.origin_100ns, "origin_100ns", maximum=_MAX_STREAM_EPOCH)
        _plain_int(self.deadband_samples, "deadband_samples")
        _plain_int(self.max_gap_samples, "max_gap_samples")
        _plain_int(self.cursor_after, "cursor_after", minimum=1)
        if self.recovered_helper_ledger_sha256 is not None and (
            type(self.recovered_helper_ledger_sha256) is not str
            or not _SHA256_RE.fullmatch(self.recovered_helper_ledger_sha256)
        ):
            raise CaptureHWMValidationError("capture recovery ledger digest is invalid")


@dataclasses.dataclass(frozen=True, slots=True)
class CaptureLaneSnapshot:
    """One lane in a complete cumulative capture authority snapshot."""

    source: str
    present: bool
    stream_epoch: int | None
    lease_incarnation: str | None
    inclusive_sequence: int | None
    helper_wire_sample_end: int
    canonical_sample_end: int
    canonical_byte_end: int
    canonical_prefix_sha256: str | None
    prior_terminal_evidence_sha256: str | None
    alignment: CaptureAlignment | None = None
    _embedded_alignment: bool = dataclasses.field(default=False, repr=False, compare=False)
    alignment_unavailable: bool = dataclasses.field(default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.source not in {"mic", "system"}:
            raise CaptureHWMValidationError("capture lane source is invalid")
        if type(self.present) is not bool:
            raise CaptureHWMValidationError("capture lane present must be boolean")
        helper_end = _plain_int(
            self.helper_wire_sample_end, "helper_wire_sample_end")
        canonical_end = _plain_int(
            self.canonical_sample_end, "canonical_sample_end",
            maximum=_MAX_CANONICAL_SAMPLES)
        canonical_bytes = _plain_int(
            self.canonical_byte_end, "canonical_byte_end")
        if canonical_bytes != canonical_end * 2:
            raise CaptureHWMValidationError(
                "canonical byte end must be exactly two bytes per sample")
        if self.alignment is not None and (
            type(self.alignment) is not CaptureAlignment
            or not self.present
            or self.inclusive_sequence is None
        ):
            raise CaptureHWMValidationError(
                "capture alignment requires an exact committed frame boundary")

        if not self.present:
            if (
                self.stream_epoch is not None
                or self.lease_incarnation is not None
                or self.inclusive_sequence is not None
                or helper_end != 0
                or canonical_end != 0
                or self.canonical_prefix_sha256 is not None
                or self.prior_terminal_evidence_sha256 is not None
            ):
                raise CaptureHWMValidationError(
                    "an absent capture lane must have an empty zero boundary")
            return

        _plain_int(
            self.stream_epoch, "stream_epoch", maximum=_MAX_STREAM_EPOCH)
        _canonical_uuid(self.lease_incarnation, "lease_incarnation")
        if (
            not isinstance(self.canonical_prefix_sha256, str)
            or not _SHA256_RE.fullmatch(self.canonical_prefix_sha256)
        ):
            raise CaptureHWMValidationError(
                "a present lane requires a canonical prefix SHA-256")
        if canonical_end == 0 and self.canonical_prefix_sha256 != _EMPTY_SHA256:
            raise CaptureHWMValidationError(
                "a zero-length canonical prefix must use SHA-256(empty)")
        if (
            self.prior_terminal_evidence_sha256 is not None
            and (
                not isinstance(self.prior_terminal_evidence_sha256, str)
                or not _SHA256_RE.fullmatch(
                    self.prior_terminal_evidence_sha256)
            )
        ):
            raise CaptureHWMValidationError(
                "prior terminal evidence digest is invalid")
        if self.inclusive_sequence is not None:
            _plain_int(self.inclusive_sequence, "inclusive_sequence")
            if helper_end <= 0 or canonical_end <= 0:
                raise CaptureHWMValidationError(
                    "a committed frame requires positive cumulative endpoints")

    @classmethod
    def absent(cls, source: str) -> "CaptureLaneSnapshot":
        return cls(
            source=source,
            present=False,
            stream_epoch=None,
            lease_incarnation=None,
            inclusive_sequence=None,
            helper_wire_sample_end=0,
            canonical_sample_end=0,
            canonical_byte_end=0,
            canonical_prefix_sha256=None,
            prior_terminal_evidence_sha256=None,
        )

    @classmethod
    def admitted(
        cls, source: str, *, stream_epoch: int, lease_incarnation: str,
        helper_wire_sample_end: int = 0, canonical_sample_end: int = 0,
        canonical_prefix_sha256: str | None = None,
        prior_terminal_evidence_sha256: str | None = None,
    ) -> "CaptureLaneSnapshot":
        if canonical_prefix_sha256 is None and canonical_sample_end == 0:
            canonical_prefix_sha256 = _EMPTY_SHA256
        return cls(
            source=source,
            present=True,
            stream_epoch=stream_epoch,
            lease_incarnation=lease_incarnation,
            inclusive_sequence=None,
            helper_wire_sample_end=helper_wire_sample_end,
            canonical_sample_end=canonical_sample_end,
            canonical_byte_end=canonical_sample_end * 2,
            canonical_prefix_sha256=canonical_prefix_sha256,
            prior_terminal_evidence_sha256=(
                prior_terminal_evidence_sha256),
        )

    def to_payload(self) -> dict[str, Any]:
        payload = {
            "canonical_byte_end": self.canonical_byte_end,
            "canonical_prefix_sha256": self.canonical_prefix_sha256,
            "canonical_sample_end": self.canonical_sample_end,
            "helper_wire_sample_end": self.helper_wire_sample_end,
            "inclusive_sequence": self.inclusive_sequence,
            "lease_incarnation": self.lease_incarnation,
            "present": self.present,
            "prior_terminal_evidence_sha256": (
                self.prior_terminal_evidence_sha256),
            "source": self.source,
            "stream_epoch": self.stream_epoch,
        }
        if self._embedded_alignment:
            alignment = dataclasses.asdict(self.alignment)
            alignment.pop("recovered_helper_ledger_sha256")
            payload["alignment"] = alignment
        return payload

    def sha256(self) -> str:
        """Digest only this lane's immutable cumulative predecessor state."""
        return hashlib.sha256(json.dumps(
            self.to_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")).hexdigest()

    @classmethod
    def from_payload(cls, value: Any, *, source: str) -> "CaptureLaneSnapshot":
        expected = {
            "canonical_byte_end", "canonical_prefix_sha256",
            "canonical_sample_end",
            "helper_wire_sample_end", "inclusive_sequence",
            "lease_incarnation", "present",
            "prior_terminal_evidence_sha256",
            "source", "stream_epoch",
        }
        if not isinstance(value, dict) or set(value) not in (
            expected, expected | {"alignment"},
        ):
            raise CaptureHWMValidationError(
                f"{source} capture lane payload has an invalid schema")
        if value["source"] != source:
            raise CaptureHWMValidationError(
                f"{source} capture lane payload changed source identity")
        if "alignment" in value:
            alignment = value["alignment"]
            fields = {field.name for field in dataclasses.fields(CaptureAlignment)} - {
                "recovered_helper_ledger_sha256",
            }
            if not isinstance(alignment, dict) or set(alignment) != fields:
                raise CaptureHWMValidationError("capture alignment schema is invalid")
            return cls(**(value | {
                "alignment": CaptureAlignment(**alignment),
                "_embedded_alignment": True,
            }))
        return cls(**value)


@dataclasses.dataclass(frozen=True, slots=True)
class CaptureHWMSnapshot:
    """Complete immutable dual-lane state at one committed generation."""

    session_id: str
    recorder_incarnation: str
    generation: int
    lifecycle: CaptureLifecycle
    mic: CaptureLaneSnapshot
    system: CaptureLaneSnapshot

    def __post_init__(self) -> None:
        _canonical_uuid(self.session_id, "session_id")
        _canonical_uuid(self.recorder_incarnation, "recorder_incarnation")
        _plain_int(self.generation, "generation")
        if type(self.lifecycle) is not CaptureLifecycle:
            raise CaptureHWMValidationError("capture lifecycle is invalid")
        if type(self.mic) is not CaptureLaneSnapshot or self.mic.source != "mic":
            raise CaptureHWMValidationError("snapshot mic lane is invalid")
        if (
            type(self.system) is not CaptureLaneSnapshot
            or self.system.source != "system"
        ):
            raise CaptureHWMValidationError("snapshot system lane is invalid")

    @classmethod
    def genesis(
        cls, session_id: str, recorder_incarnation: str,
    ) -> "CaptureHWMSnapshot":
        return cls(
            session_id=session_id,
            recorder_incarnation=recorder_incarnation,
            generation=0,
            lifecycle=CaptureLifecycle.OPEN,
            mic=CaptureLaneSnapshot.absent("mic"),
            system=CaptureLaneSnapshot.absent("system"),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "lanes": {
                "mic": self.mic.to_payload(),
                "system": self.system.to_payload(),
            },
            "lifecycle": self.lifecycle.value,
            "recorder_incarnation": self.recorder_incarnation,
            "schema_version": CAPTURE_HWM_SCHEMA_VERSION,
            "session_id": self.session_id,
        }

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            self.to_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    @classmethod
    def from_canonical_bytes(cls, value: bytes) -> "CaptureHWMSnapshot":
        if type(value) is not bytes:
            raise CaptureHWMValidationError("capture HWM payload must be bytes")

        def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, item in pairs:
                if key in result:
                    raise CaptureHWMValidationError(
                        f"capture HWM payload repeats key {key!r}")
                result[key] = item
            return result

        try:
            decoded = json.loads(
                value.decode("ascii"), object_pairs_hook=no_duplicate_keys)
        except CaptureHWMValidationError:
            raise
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CaptureHWMValidationError(
                "capture HWM payload is not canonical JSON") from exc
        expected = {
            "generation", "lanes", "lifecycle", "recorder_incarnation",
            "schema_version", "session_id",
        }
        if not isinstance(decoded, dict) or set(decoded) != expected:
            raise CaptureHWMValidationError(
                "capture HWM snapshot has an invalid schema")
        if decoded["schema_version"] != CAPTURE_HWM_SCHEMA_VERSION:
            raise CaptureHWMValidationError(
                "capture HWM payload schema version is unsupported")
        lanes = decoded["lanes"]
        if not isinstance(lanes, dict) or set(lanes) != {"mic", "system"}:
            raise CaptureHWMValidationError(
                "capture HWM payload must contain complete dual-lane state")
        try:
            lifecycle = CaptureLifecycle(decoded["lifecycle"])
        except (ValueError, TypeError) as exc:
            raise CaptureHWMValidationError(
                "capture HWM payload lifecycle is invalid") from exc
        snapshot = cls(
            session_id=decoded["session_id"],
            recorder_incarnation=decoded["recorder_incarnation"],
            generation=decoded["generation"],
            lifecycle=lifecycle,
            mic=CaptureLaneSnapshot.from_payload(lanes["mic"], source="mic"),
            system=CaptureLaneSnapshot.from_payload(
                lanes["system"], source="system"),
        )
        if snapshot.canonical_bytes() != value:
            raise CaptureHWMValidationError(
                "capture HWM payload serialization is not canonical")
        return snapshot


@dataclasses.dataclass(frozen=True, slots=True)
class _CaptureTerminalEvidence:
    """Store-created, lane-bound evidence for exactly one epoch rollover.

    Instances never cross the public admission API.  They live in the HWM
    database, are validated against the exact predecessor lane on recovery,
    and are deleted in the same transaction that admits the next epoch.
    """

    session_id: str
    recorder_incarnation: str
    observed_generation: int
    source: str
    prior_stream_epoch: int
    prior_lease_incarnation: str
    prior_lane_sha256: str
    final_sequence: int | None
    final_helper_wire_sample_end: int
    final_canonical_sample_end: int
    reason: CaptureTerminalReason

    def __post_init__(self) -> None:
        _canonical_uuid(self.session_id, "session_id")
        _canonical_uuid(
            self.recorder_incarnation, "recorder_incarnation")
        _plain_int(self.observed_generation, "observed_generation")
        if self.source not in {"mic", "system"}:
            raise CaptureHWMValidationError("terminal evidence source is invalid")
        _plain_int(
            self.prior_stream_epoch, "prior_stream_epoch",
            maximum=_MAX_STREAM_EPOCH)
        _canonical_uuid(
            self.prior_lease_incarnation, "prior_lease_incarnation")
        if (
            not isinstance(self.prior_lane_sha256, str)
            or not _SHA256_RE.fullmatch(self.prior_lane_sha256)
        ):
            raise CaptureHWMValidationError(
                "terminal evidence prior lane digest is invalid")
        if self.final_sequence is not None:
            _plain_int(self.final_sequence, "final_sequence")
        _plain_int(
            self.final_helper_wire_sample_end,
            "final_helper_wire_sample_end",
        )
        _plain_int(
            self.final_canonical_sample_end,
            "final_canonical_sample_end",
            maximum=_MAX_CANONICAL_SAMPLES,
        )
        if type(self.reason) is not CaptureTerminalReason:
            raise CaptureHWMValidationError(
                "terminal evidence reason is invalid")

    @classmethod
    def from_snapshot(
        cls, snapshot: CaptureHWMSnapshot, source: str,
        reason: CaptureTerminalReason,
    ) -> "_CaptureTerminalEvidence":
        if type(snapshot) is not CaptureHWMSnapshot:
            raise CaptureHWMValidationError(
                "terminal evidence snapshot is invalid")
        if source not in {"mic", "system"}:
            raise CaptureHWMValidationError(
                "terminal evidence source is invalid")
        if snapshot.lifecycle is not CaptureLifecycle.OPEN:
            raise CaptureHWMValidationError(
                "terminal evidence requires OPEN capture authority")
        lane = snapshot.mic if source == "mic" else snapshot.system
        if lane.source != source or not lane.present:
            raise CaptureHWMValidationError(
                "terminal evidence requires a present exact source lane")
        assert lane.stream_epoch is not None
        assert lane.lease_incarnation is not None
        return cls(
            session_id=snapshot.session_id,
            recorder_incarnation=snapshot.recorder_incarnation,
            observed_generation=snapshot.generation,
            source=source,
            prior_stream_epoch=lane.stream_epoch,
            prior_lease_incarnation=lane.lease_incarnation,
            prior_lane_sha256=lane.sha256(),
            final_sequence=lane.inclusive_sequence,
            final_helper_wire_sample_end=lane.helper_wire_sample_end,
            final_canonical_sample_end=lane.canonical_sample_end,
            reason=reason,
        )

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            {
                "final_canonical_sample_end": self.final_canonical_sample_end,
                "final_helper_wire_sample_end": self.final_helper_wire_sample_end,
                "final_sequence": self.final_sequence,
                "observed_generation": self.observed_generation,
                "prior_lease_incarnation": self.prior_lease_incarnation,
                "prior_lane_sha256": self.prior_lane_sha256,
                "prior_stream_epoch": self.prior_stream_epoch,
                "reason": self.reason.value,
                "recorder_incarnation": self.recorder_incarnation,
                "session_id": self.session_id,
                "source": self.source,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    @classmethod
    def from_canonical_bytes(
        cls, value: bytes,
    ) -> "_CaptureTerminalEvidence":
        if type(value) is not bytes:
            raise CaptureHWMValidationError(
                "terminal evidence payload must be bytes")

        def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, item in pairs:
                if key in result:
                    raise CaptureHWMValidationError(
                        f"terminal evidence repeats key {key!r}")
                result[key] = item
            return result

        try:
            decoded = json.loads(
                value.decode("ascii"), object_pairs_hook=no_duplicate_keys)
        except CaptureHWMValidationError:
            raise
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CaptureHWMValidationError(
                "terminal evidence is not canonical JSON") from exc
        expected = {
            "final_canonical_sample_end", "final_helper_wire_sample_end",
            "final_sequence", "observed_generation",
            "prior_lease_incarnation", "prior_lane_sha256",
            "prior_stream_epoch", "reason", "recorder_incarnation",
            "session_id", "source",
        }
        if not isinstance(decoded, dict) or set(decoded) != expected:
            raise CaptureHWMValidationError(
                "terminal evidence payload has an invalid schema")
        try:
            reason = CaptureTerminalReason(decoded["reason"])
        except (TypeError, ValueError) as exc:
            raise CaptureHWMValidationError(
                "terminal evidence reason is invalid") from exc
        evidence = cls(
            session_id=decoded["session_id"],
            recorder_incarnation=decoded["recorder_incarnation"],
            observed_generation=decoded["observed_generation"],
            source=decoded["source"],
            prior_stream_epoch=decoded["prior_stream_epoch"],
            prior_lease_incarnation=decoded["prior_lease_incarnation"],
            prior_lane_sha256=decoded["prior_lane_sha256"],
            final_sequence=decoded["final_sequence"],
            final_helper_wire_sample_end=(
                decoded["final_helper_wire_sample_end"]),
            final_canonical_sample_end=decoded["final_canonical_sample_end"],
            reason=reason,
        )
        if evidence.canonical_bytes() != value:
            raise CaptureHWMValidationError(
                "terminal evidence serialization is not canonical")
        return evidence

    def matches(self, snapshot: CaptureHWMSnapshot) -> bool:
        lane = snapshot.mic if self.source == "mic" else snapshot.system
        return bool(
            self.session_id == snapshot.session_id
            and self.recorder_incarnation == snapshot.recorder_incarnation
            and self.observed_generation <= snapshot.generation
            and lane.present
            and self.prior_stream_epoch == lane.stream_epoch
            and self.prior_lease_incarnation == lane.lease_incarnation
            and self.final_sequence == lane.inclusive_sequence
            and self.final_helper_wire_sample_end == lane.helper_wire_sample_end
            and self.final_canonical_sample_end == lane.canonical_sample_end
            and hmac.compare_digest(
                self.prior_lane_sha256, lane.sha256())
        )


def _validate_lane_progression(
    prior: CaptureLaneSnapshot, next_lane: CaptureLaneSnapshot,
    *, terminal_evidence: _CaptureTerminalEvidence | None,
) -> None:
    if prior.source != next_lane.source:
        raise CaptureHWMValidationError("capture lane source changed")
    if prior.present and not next_lane.present:
        raise CaptureHWMValidationError("a published capture lane disappeared")
    if not prior.present:
        if (
            next_lane.present
            and (
                next_lane.inclusive_sequence is not None
                or next_lane.helper_wire_sample_end != 0
                or next_lane.canonical_sample_end != 0
                or next_lane.canonical_prefix_sha256 != _EMPTY_SHA256
                or next_lane.prior_terminal_evidence_sha256 is not None
            )
        ):
            raise CaptureHWMValidationError(
                "a newly admitted lane must publish an empty pre-frame state")
        if terminal_evidence is not None:
            raise CaptureHWMValidationError(
                "a new capture lane cannot consume terminal evidence")
        return
    if not next_lane.present:  # pragma: no cover - guarded immediately above
        return
    assert prior.stream_epoch is not None
    assert next_lane.stream_epoch is not None
    if next_lane.stream_epoch < prior.stream_epoch:
        raise CaptureHWMValidationError("capture stream epoch regressed")
    if next_lane.canonical_sample_end < prior.canonical_sample_end:
        raise CaptureHWMValidationError("canonical high-water mark regressed")
    if next_lane.canonical_sample_end == prior.canonical_sample_end:
        if next_lane.canonical_prefix_sha256 != prior.canonical_prefix_sha256:
            raise CaptureHWMValidationError(
                "canonical prefix digest changed without advancing its end")

    if next_lane.stream_epoch == prior.stream_epoch:
        if terminal_evidence is not None:
            raise CaptureHWMValidationError(
                "an unchanged stream epoch cannot consume terminal evidence")
        if next_lane.lease_incarnation != prior.lease_incarnation:
            raise CaptureHWMValidationError(
                "capture lease changed without a new stream epoch")
        if (
            next_lane.prior_terminal_evidence_sha256
            != prior.prior_terminal_evidence_sha256
        ):
            raise CaptureHWMValidationError(
                "prior terminal evidence digest changed within one stream epoch")
        if next_lane.helper_wire_sample_end < prior.helper_wire_sample_end:
            raise CaptureHWMValidationError(
                "helper wire high-water mark regressed within one epoch")
        if prior.inclusive_sequence is None:
            if next_lane.inclusive_sequence is None and (
                next_lane.helper_wire_sample_end != prior.helper_wire_sample_end
                or next_lane.canonical_sample_end != prior.canonical_sample_end
            ):
                raise CaptureHWMValidationError(
                    "capture endpoints advanced without a committed sequence")
            if next_lane.inclusive_sequence is not None and (
                next_lane.helper_wire_sample_end <= prior.helper_wire_sample_end
                or next_lane.canonical_sample_end <= prior.canonical_sample_end
            ):
                raise CaptureHWMValidationError(
                    "first committed sequence did not advance both endpoints")
            return
        if next_lane.inclusive_sequence is None:
            raise CaptureHWMValidationError("capture sequence disappeared")
        if next_lane.inclusive_sequence < prior.inclusive_sequence:
            raise CaptureHWMValidationError("capture sequence regressed")
        if next_lane.inclusive_sequence == prior.inclusive_sequence and (
            next_lane.helper_wire_sample_end != prior.helper_wire_sample_end
            or next_lane.canonical_sample_end != prior.canonical_sample_end
            or next_lane.alignment != prior.alignment
        ):
            raise CaptureHWMValidationError(
                "capture endpoints changed without a new sequence")
        if next_lane.inclusive_sequence > prior.inclusive_sequence and (
            next_lane.helper_wire_sample_end <= prior.helper_wire_sample_end
            or next_lane.canonical_sample_end <= prior.canonical_sample_end
        ):
            raise CaptureHWMValidationError(
                "new committed sequence did not advance both endpoints")
        return

    if next_lane.lease_incarnation == prior.lease_incarnation:
        raise CaptureHWMValidationError(
            "a new stream epoch must use a new lease incarnation")
    if terminal_evidence is None:
        raise CaptureHWMValidationError(
            "a prior epoch cannot be replaced without durable terminal evidence")
    if terminal_evidence.source != prior.source:
        raise CaptureHWMValidationError(
            "terminal evidence source does not match lane")
    if (
        next_lane.inclusive_sequence is not None
        or next_lane.helper_wire_sample_end != 0
    ):
        raise CaptureHWMValidationError(
            "a new epoch must reset its connection-local wire HWM before "
            "its first frame")
    if next_lane.canonical_sample_end != prior.canonical_sample_end:
        raise CaptureHWMValidationError(
            "epoch rollover cannot change the canonical high-water mark")
    if (
        next_lane.prior_terminal_evidence_sha256
        != terminal_evidence.sha256()
    ):
        raise CaptureHWMValidationError(
            "new epoch does not retain its exact prior terminal evidence")


def _validate_snapshot_transition(
    prior: CaptureHWMSnapshot, next_snapshot: CaptureHWMSnapshot,
    *, terminal_evidence: _CaptureTerminalEvidence | None = None,
) -> None:
    """Validate one cumulative generation transition before SQLite mutation."""
    if prior.session_id != next_snapshot.session_id:
        raise CaptureHWMStaleOwnerError("capture HWM session owner changed")
    if prior.recorder_incarnation != next_snapshot.recorder_incarnation:
        raise CaptureHWMStaleOwnerError("capture HWM recorder owner changed")
    if next_snapshot.generation != prior.generation + 1:
        raise CaptureHWMStaleOwnerError("capture HWM generation CAS is stale")
    allowed = {
        CaptureLifecycle.OPEN: {
            CaptureLifecycle.OPEN, CaptureLifecycle.DRAINING,
        },
        CaptureLifecycle.DRAINING: {
            CaptureLifecycle.DRAINING, CaptureLifecycle.SEALED,
        },
        CaptureLifecycle.SEALED: set(),
    }
    if next_snapshot.lifecycle not in allowed[prior.lifecycle]:
        raise CaptureHWMValidationError("capture lifecycle transition is invalid")
    if next_snapshot.lifecycle is not CaptureLifecycle.OPEN and (
        (not prior.mic.present and next_snapshot.mic.present)
        or (not prior.system.present and next_snapshot.system.present)
    ):
        raise CaptureHWMValidationError(
            "a capture lane cannot be admitted after draining begins")
    if terminal_evidence is not None:
        if (
            type(terminal_evidence) is not _CaptureTerminalEvidence
            or not terminal_evidence.matches(prior)
        ):
            raise CaptureHWMValidationError(
                "terminal evidence does not bind the exact prior lane")
    _validate_lane_progression(
        prior.mic, next_snapshot.mic,
        terminal_evidence=(
            terminal_evidence
            if terminal_evidence is not None
            and terminal_evidence.source == "mic"
            else None
        ))
    _validate_lane_progression(
        prior.system, next_snapshot.system,
        terminal_evidence=(
            terminal_evidence
            if terminal_evidence is not None
            and terminal_evidence.source == "system"
            else None
        ))


def validate_snapshot_transition(
    prior: CaptureHWMSnapshot, next_snapshot: CaptureHWMSnapshot,
) -> None:
    """Validate a normal transition; epoch rollover needs store evidence."""
    _validate_snapshot_transition(prior, next_snapshot)


def _retry_eintr(operation: Callable[[], Any]) -> Any:
    while True:
        try:
            return operation()
        except OSError as exc:
            if exc.errno != errno.EINTR:
                raise


class WindowsDurabilityBackend:
    """Interface the Windows laptop implements (sidecar/windows_capture_backend.py).

    ``flush_file`` must not return until FlushFileBuffers succeeded for the
    open file; ``flush_directory`` must persist names already published in
    that directory.  Either raises OSError on failure.
    """

    def flush_file(self, descriptor: int) -> None:
        raise NotImplementedError

    def flush_directory(self, directory: str | os.PathLike[str]) -> None:
        raise NotImplementedError


_windows_backend: WindowsDurabilityBackend | None = None
_dev_flush_logged = False
DEV_ORDINARY_FLUSH_ENV = "MALBIT_DEV_WINDOWS_ORDINARY_FLUSH"
DEV_ORDINARY_FLUSH_NOTICE = (
    "development capture mode: no power-loss guarantee"
)


def register_windows_durability_backend(
    backend: WindowsDurabilityBackend | None,
) -> None:
    """Register (or with ``None`` unregister) the Windows storage backend."""
    global _windows_backend
    if backend is not None and not isinstance(backend, WindowsDurabilityBackend):
        raise StableStorageUnsupported("Windows durability backend is invalid")
    _windows_backend = backend


def _dev_ordinary_flush_enabled() -> bool:
    # Development vs Strict is the launcher's MALBIT_PRODUCTION=1 (set by the
    # supervisor exactly when the runtime profile is Strict).
    return bool(
        sys.platform == "win32"
        and os.environ.get("MALBIT_PRODUCTION") != "1"
        and os.environ.get(DEV_ORDINARY_FLUSH_ENV) == "1"
    )


def platform_durability_profile() -> DurabilityProfile:
    """Return the capture profile this host may select.

    macOS (and every host without a Windows profile) keeps the historical
    ``MACOS_FULLFSYNC`` selection, which ``require_durability_profile``
    refuses off macOS exactly as before.
    """
    if sys.platform == "win32":
        if _windows_backend is not None:
            return DurabilityProfile.WINDOWS_WRITE_THROUGH
        if _dev_ordinary_flush_enabled():
            return DurabilityProfile.WINDOWS_DEV_ORDINARY_FLUSH
    return DurabilityProfile.MACOS_FULLFSYNC


def _profile_unavailable_reason(profile: DurabilityProfile) -> str | None:
    if profile is DurabilityProfile.MACOS_FULLFSYNC:
        if sys.platform != "darwin":
            return "macOS F_FULLFSYNC capture authority is unavailable"
        if _fcntl is None or not hasattr(_fcntl, "F_FULLFSYNC"):
            return "Python runtime does not expose macOS F_FULLFSYNC"
        return None
    if profile is DurabilityProfile.WINDOWS_WRITE_THROUGH:
        if sys.platform != "win32" or _windows_backend is None:
            return "Windows stable capture authority is not implemented"
        return None
    if profile is DurabilityProfile.WINDOWS_DEV_ORDINARY_FLUSH:
        if not _dev_ordinary_flush_enabled():
            return "Windows development capture mode is not enabled"
        return None
    return "Windows stable capture authority is not implemented" if (
        sys.platform == "win32"
    ) else None


def is_admitted_profile(profile: object) -> bool:
    """True when ``profile`` is the one this platform may capture with now."""
    return bool(
        type(profile) is DurabilityProfile
        and profile is platform_durability_profile()
        and _profile_unavailable_reason(profile) is None
    )


def receipt_contract_valid(profile: object, power_loss_contract: object) -> bool:
    """An admitted profile whose receipt claims exactly what it supports."""
    return bool(
        is_admitted_profile(profile)
        and power_loss_contract is profile.supports_power_loss_contract  # type: ignore[union-attr]
    )


def require_durability_profile(profile: DurabilityProfile) -> None:
    global _dev_flush_logged
    if type(profile) is not DurabilityProfile:
        raise StableStorageUnsupported("capture durability profile is invalid")
    reason = _profile_unavailable_reason(profile)
    if reason is not None:
        raise StableStorageUnsupported(reason)
    if (
        profile is DurabilityProfile.WINDOWS_DEV_ORDINARY_FLUSH
        and not _dev_flush_logged
    ):
        _dev_flush_logged = True
        print(f"[capture] {DEV_ORDINARY_FLUSH_NOTICE}", file=sys.stderr)


def strong_sync_file_descriptor(
    descriptor: int, profile: DurabilityProfile,
) -> None:
    """Synchronously request the selected file persistence contract.

    This is intentionally blocking.  Wave 1B must call it only from the one
    storage coordinator thread, never from the asyncio event loop.
    """
    require_durability_profile(profile)
    if profile is DurabilityProfile.MACOS_FULLFSYNC:
        assert _fcntl is not None
        from platform_os import durable_sync
        _retry_eintr(lambda: durable_sync(descriptor))
    elif profile is DurabilityProfile.WINDOWS_WRITE_THROUGH:
        assert _windows_backend is not None
        _windows_backend.flush_file(descriptor)
    else:
        _retry_eintr(lambda: os.fsync(descriptor))


def sync_directory_name_barrier(
    directory: str | os.PathLike[str], profile: DurabilityProfile,
) -> None:
    """Synchronously persist names already published in one directory."""
    require_durability_profile(profile)
    if profile is DurabilityProfile.WINDOWS_WRITE_THROUGH:
        assert _windows_backend is not None
        _windows_backend.flush_directory(directory)
        return
    if profile is DurabilityProfile.WINDOWS_DEV_ORDINARY_FLUSH:
        return  # development mode: no directory barrier, no guarantee
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    descriptor = os.open(os.fspath(directory), flags)
    try:
        strong_sync_file_descriptor(descriptor, profile)
    finally:
        os.close(descriptor)


def validate_canonical_prefix_file(
    path: str | os.PathLike[str], lane: CaptureLaneSnapshot,
) -> None:
    """Rehash exactly one stored canonical prefix without inferring its HWM."""
    if type(lane) is not CaptureLaneSnapshot or not lane.present:
        raise CaptureHWMValidationError(
            "canonical prefix validation requires a present lane")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(os.fspath(path), flags)
    except (OSError, TypeError, ValueError) as exc:
        raise CaptureHWMValidationError(
            "canonical PCM prefix could not be opened") from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise CaptureHWMValidationError(
                "canonical PCM prefix is not a regular file")
        # Only the authenticated committed prefix must be sample-aligned.
        # A crash may leave any number of uncommitted bytes after its HWM;
        # the coordinator recovery path validates this prefix first and then
        # truncates the entire suffix back to the even canonical boundary.
        if metadata.st_size < lane.canonical_byte_end:
            raise CaptureHWMValidationError(
                "canonical PCM is shorter than its HWM")
        remaining = lane.canonical_byte_end
        digest = hashlib.sha256()
        while remaining:
            block = os.read(descriptor, min(remaining, 1 << 20))
            if not block:
                raise CaptureHWMValidationError(
                    "canonical PCM ended before its committed prefix")
            digest.update(block)
            remaining -= len(block)
        assert lane.canonical_prefix_sha256 is not None
        if not hmac.compare_digest(
            digest.hexdigest(), lane.canonical_prefix_sha256,
        ):
            raise CaptureHWMValidationError(
                "canonical PCM prefix SHA-256 does not match its HWM")
    except CaptureHWMValidationError:
        raise
    except (OSError, TypeError, ValueError) as exc:
        raise CaptureHWMValidationError(
            "canonical PCM prefix could not be read safely") from exc
    finally:
        os.close(descriptor)


def validate_snapshot_canonical_prefixes(
    session_directory: str | os.PathLike[str], snapshot: CaptureHWMSnapshot,
) -> None:
    """Validate every present lane against fixed canonical PCM file names."""
    if type(snapshot) is not CaptureHWMSnapshot:
        raise CaptureHWMValidationError("capture HWM snapshot is invalid")
    directory = Path(session_directory)
    for lane in (snapshot.mic, snapshot.system):
        if lane.present:
            validate_canonical_prefix_file(
                directory / f"{lane.source}.pcm", lane)


_SCHEMA_SQL = f"""
CREATE TABLE {_TABLE} (
    singleton INTEGER NOT NULL PRIMARY KEY CHECK (singleton = 1),
    generation INTEGER NOT NULL CHECK (generation >= 0),
    session_id TEXT NOT NULL,
    recorder_incarnation TEXT NOT NULL,
    lifecycle TEXT NOT NULL CHECK (lifecycle IN ('OPEN','DRAINING','SEALED')),
    payload BLOB NOT NULL,
    payload_sha256 TEXT NOT NULL CHECK (
        length(payload_sha256) = 64
        AND payload_sha256 NOT GLOB '*[^0-9a-f]*'
    )
) STRICT
""".strip()

_TERMINAL_SCHEMA_SQL = f"""
CREATE TABLE {_TERMINAL_TABLE} (
    source TEXT NOT NULL PRIMARY KEY CHECK (source IN ('mic','system')),
    payload BLOB NOT NULL,
    payload_sha256 TEXT NOT NULL CHECK (
        length(payload_sha256) = 64
        AND payload_sha256 NOT GLOB '*[^0-9a-f]*'
    )
) STRICT
""".strip()


def _normalized_sql(value: str) -> str:
    return " ".join(value.split())


class CaptureHWMStore:
    """One thread-affine SQLite connection owning one session authority."""

    def __init__(
        self, path: Path, connection: sqlite3.Connection,
        *, owner_session_id: str, owner_recorder_incarnation: str,
        durability_profile: DurabilityProfile,
        receipt_mode: CaptureHWMReceiptMode,
        checkpoint_interval: int,
        claim_descriptor: int,
        path_identity: tuple[int, int],
        cas_fault_injector: Callable[[str, object], None] | None,
        checkpoint_fault_injector: Callable[[str, object], None] | None,
    ) -> None:
        self.path = path
        self._db = connection
        self._owner_thread_id = threading.get_ident()
        self._owner_session_id = owner_session_id
        self._owner_recorder_incarnation = owner_recorder_incarnation
        self._durability_profile = durability_profile
        self._receipt_mode = receipt_mode
        self._checkpoint_interval = checkpoint_interval
        self._cas_fault_injector = cas_fault_injector
        self._checkpoint_fault_injector = checkpoint_fault_injector
        self._writes_since_checkpoint = 0
        self._closed = False
        self._indeterminate = False
        # This descriptor is opened with O_NOFOLLOW before sqlite3.connect().
        # Keeping it alive lets every later authority check compare the
        # canonical name to the exact inode claimed before SQLite opened it.
        self._claim_descriptor = claim_descriptor
        self._path_identity = path_identity
        self._sidecar_identities: dict[str, tuple[int, int]] = {}
        self._sidecars_bound = False
        # Bound only after a receipt-safe checkpoint.  These fingerprints make
        # a same-inode edit of the main DB, WAL, or SHM fail before the next
        # coordinator command; normal SQLite writes replace the baseline only
        # after their committed state has been collapsed into the main DB.
        self._receipt_fingerprints: dict[str, tuple[object, ...]] | None = None
        self._checkpoint_main_fingerprint: tuple[object, ...] | None = None

    @property
    def receipt_mode(self) -> CaptureHWMReceiptMode:
        return self._receipt_mode

    def _cas_fault(self, point: str, payload: object) -> None:
        if self._cas_fault_injector is not None:
            self._cas_fault_injector(point, payload)

    def _checkpoint_fault(self, point: str, payload: object) -> None:
        if self._checkpoint_fault_injector is not None:
            self._checkpoint_fault_injector(point, payload)

    def _read_path_identity(self) -> tuple[int, int]:
        try:
            metadata = self.path.lstat()
        except (OSError, TypeError, ValueError) as exc:
            raise CaptureHWMPathAuthorityError(
                "capture HWM path identity is unavailable") from exc
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
        ):
            raise CaptureHWMPathAuthorityError(
                "capture HWM path must remain one regular filesystem link")
        return metadata.st_dev, metadata.st_ino

    def _read_claim_identity(self) -> tuple[int, int]:
        try:
            metadata = os.fstat(self._claim_descriptor)
        except (OSError, TypeError, ValueError) as exc:
            raise CaptureHWMPathAuthorityError(
                "capture HWM claim descriptor identity is unavailable") from exc
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise CaptureHWMPathAuthorityError(
                "capture HWM claimed inode must remain one regular filesystem link")
        return metadata.st_dev, metadata.st_ino

    @staticmethod
    def _read_sidecar_identity(path: Path) -> tuple[int, int]:
        try:
            metadata = path.lstat()
        except (OSError, TypeError, ValueError) as exc:
            raise CaptureHWMPathAuthorityError(
                "capture HWM SQLite sidecar identity is unavailable") from exc
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise CaptureHWMPathAuthorityError(
                "capture HWM SQLite sidecar must remain one regular filesystem link")
        return metadata.st_dev, metadata.st_ino

    @staticmethod
    def _metadata_token(metadata: os.stat_result) -> tuple[int, ...]:
        return (
            int(metadata.st_dev),
            int(metadata.st_ino),
            int(metadata.st_nlink),
            int(metadata.st_size),
            int(metadata.st_mode),
            int(metadata.st_uid),
            int(metadata.st_gid),
            int(metadata.st_mtime_ns),
            int(metadata.st_ctime_ns),
            int(getattr(metadata, "st_flags", 0)),
            int(getattr(metadata, "st_gen", 0)),
        )

    @classmethod
    def _descriptor_fingerprint(
        cls,
        descriptor: int,
        *,
        size_limit: int,
        context: str,
        allow_empty: bool,
    ) -> tuple[object, ...]:
        """Hash one descriptor exactly under a fixed storage-work ceiling."""
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise OSError(f"{context} is not one regular filesystem link")
            if before.st_size < (0 if allow_empty else 1):
                raise OSError(f"{context} is unexpectedly empty")
            if before.st_size > size_limit:
                raise OSError(f"{context} exceeds its bounded size limit")
            prior_offset = os.lseek(descriptor, 0, os.SEEK_CUR)
            observed = os.lseek(descriptor, 0, os.SEEK_SET)
            if observed != 0:
                raise OSError(f"{context} did not seek to its origin")
            remaining = before.st_size
            digest = hashlib.sha256()
            while remaining:
                try:
                    block = os.read(descriptor, min(remaining, 1 << 20))
                except OSError as exc:
                    if exc.errno == errno.EINTR:
                        continue
                    raise
                if not block or len(block) > remaining:
                    raise OSError(f"{context} could not be read exactly")
                digest.update(block)
                remaining -= len(block)
            if os.lseek(descriptor, prior_offset, os.SEEK_SET) != prior_offset:
                raise OSError(f"{context} descriptor offset was not restored")
            after = os.fstat(descriptor)
        except (OSError, TypeError, ValueError) as exc:
            raise CaptureHWMPathAuthorityError(
                f"{context} fingerprint is unavailable") from exc
        if cls._metadata_token(after) != cls._metadata_token(before):
            raise CaptureHWMPathAuthorityError(
                f"{context} changed while it was being fingerprinted")
        return (*cls._metadata_token(after), digest.hexdigest())

    @classmethod
    def _path_fingerprint(
        cls,
        path: Path,
        *,
        size_limit: int,
        context: str,
        allow_empty: bool = True,
    ) -> tuple[object, ...]:
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(path, flags)
        except (OSError, TypeError, ValueError) as exc:
            raise CaptureHWMPathAuthorityError(
                f"{context} could not be opened exactly") from exc
        try:
            fingerprint = cls._descriptor_fingerprint(
                descriptor,
                size_limit=size_limit,
                context=context,
                allow_empty=allow_empty,
            )
            path_metadata = path.lstat()
            if (
                path_metadata.st_dev != fingerprint[0]
                or path_metadata.st_ino != fingerprint[1]
                or path_metadata.st_nlink != 1
                or not stat.S_ISREG(path_metadata.st_mode)
            ):
                raise CaptureHWMPathAuthorityError(
                    f"{context} path changed while it was fingerprinted")
            final_metadata = os.fstat(descriptor)
            if cls._metadata_token(final_metadata) != fingerprint[:-1]:
                raise CaptureHWMPathAuthorityError(
                    f"{context} changed across its path-identity check")
            return fingerprint
        finally:
            try:
                os.close(descriptor)
            except OSError:
                pass

    def _capture_receipt_fingerprints(self) -> dict[str, tuple[object, ...]]:
        fingerprints = {
            "main": self._descriptor_fingerprint(
                self._claim_descriptor,
                size_limit=CAPTURE_HWM_DATABASE_SIZE_LIMIT,
                context="capture HWM main database",
                allow_empty=False,
            ),
        }
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{self.path}{suffix}")
            if sidecar.exists() or sidecar.is_symlink():
                fingerprints[suffix] = self._path_fingerprint(
                    sidecar,
                    size_limit=CAPTURE_HWM_JOURNAL_SIZE_LIMIT,
                    context=f"capture HWM SQLite {suffix[1:].upper()}",
                )
        return fingerprints

    def _verify_receipt_fingerprints(self) -> None:
        expected = self._receipt_fingerprints
        if expected is None:
            return
        observed = self._capture_receipt_fingerprints()
        if observed != expected:
            self._indeterminate = True
            raise CaptureHWMPathAuthorityError(
                "capture HWM receipt files changed outside their owner")

    def _verify_path_authority_unchecked(self) -> None:
        try:
            if (
                self._read_claim_identity() != self._path_identity
                or self._read_path_identity() != self._path_identity
            ):
                raise CaptureHWMPathAuthorityError(
                    "capture HWM path no longer names its admitted authority")
            current_sidecars: dict[str, tuple[int, int]] = {}
            for suffix in ("-wal", "-shm"):
                sidecar = Path(f"{self.path}{suffix}")
                if sidecar.exists() or sidecar.is_symlink():
                    current_sidecars[suffix] = self._read_sidecar_identity(sidecar)
            if (
                self._sidecars_bound
                and current_sidecars != self._sidecar_identities
            ):
                raise CaptureHWMPathAuthorityError(
                    "capture HWM SQLite sidecar authority changed")
        except CaptureHWMPathAuthorityError:
            self._indeterminate = True
            raise

    def verify_path_authority(self) -> None:
        """Fail if the admitted HWM pathname no longer names its authority."""
        self._assert_owner(verify_path=False)
        self._verify_path_authority_unchecked()
        self._verify_receipt_fingerprints()

    def _bind_sidecar_authority(
        self, preconnect: dict[str, tuple[int, int]],
    ) -> None:
        current: dict[str, tuple[int, int]] = {}
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{self.path}{suffix}")
            if sidecar.exists() or sidecar.is_symlink():
                current[suffix] = self._read_sidecar_identity(sidecar)
        for suffix, identity in preconnect.items():
            if current.get(suffix) != identity:
                self._indeterminate = True
                raise CaptureHWMPathAuthorityError(
                    "capture HWM SQLite sidecar changed while opening")
        self._sidecar_identities = current
        self._sidecars_bound = True
        self._verify_path_authority_unchecked()

    def _validate_connection_binding(self) -> None:
        try:
            rows = self._db.execute("PRAGMA database_list").fetchall()
        except (sqlite3.Error, OSError, TypeError, ValueError) as exc:
            raise CaptureHWMPathAuthorityError(
                "capture HWM SQLite connection filename is unavailable") from exc
        invalid_row = (
            len(rows) != 1
            or len(rows[0]) != 3
            or rows[0][0] != 0
            or rows[0][1] != "main"
            or not isinstance(rows[0][2], str)
        )
        if invalid_row:
            self._indeterminate = True
            raise CaptureHWMPathAuthorityError(
                "SQLite connection is not bound to the claimed HWM pathname")
        # SQLite may report the filesystem's canonical alias rather than the
        # spelling used to open it (macOS commonly returns /private/var for a
        # caller-owned /var path).  Text equality therefore rejects a valid
        # connection.  Bind the connection to the already-claimed inode
        # instead: the descriptor and requested pathname were checked against
        # this same identity before sqlite3.connect(), and later authority
        # checks keep proving that the pathname has not been replaced.
        try:
            connected = os.stat(rows[0][2])
        except (OSError, TypeError, ValueError) as exc:
            self._indeterminate = True
            raise CaptureHWMPathAuthorityError(
                "capture HWM SQLite connection target is unavailable") from exc
        if (
            not stat.S_ISREG(connected.st_mode)
            or connected.st_nlink != 1
            or (connected.st_dev, connected.st_ino) != self._path_identity
        ):
            self._indeterminate = True
            raise CaptureHWMPathAuthorityError(
                "SQLite connection is not bound to the claimed HWM authority")

    @property
    def platform_power_loss_contract_available(self) -> bool:
        return self._durability_profile.supports_power_loss_contract

    @property
    def external_stable_capability_admitted(self) -> bool:
        """Wave 1A is storage-only; protocol admission deliberately stays off."""
        return False

    @staticmethod
    def _validated_target(path: str | os.PathLike[str]) -> tuple[Path, Path]:
        target = Path(path)
        if target.name != CAPTURE_HWM_FILENAME:
            raise CaptureHWMValidationError(
                f"capture HWM path must end in {CAPTURE_HWM_FILENAME}")
        parent = target.parent
        if not parent.is_dir():
            raise CaptureHWMValidationError(
                "capture HWM parent directory does not exist")
        if target.is_symlink():
            raise CaptureHWMValidationError("capture HWM path is a symlink")
        return target, parent

    @classmethod
    def create(
        cls, path: str | os.PathLike[str], genesis: CaptureHWMSnapshot, *,
        durability_profile: DurabilityProfile | None = None,
        receipt_mode: CaptureHWMReceiptMode = (
            CaptureHWMReceiptMode.FULL_COMMIT_MAIN_V1
        ),
        checkpoint_interval: int = CAPTURE_HWM_CHECKPOINT_INTERVAL,
        _cas_fault_injector: Callable[[str, object], None] | None = None,
        _checkpoint_fault_injector: Callable[[str, object], None] | None = None,
    ) -> "CaptureHWMStore":
        """Exclusively create a new authority; never reinterpret an old file."""
        if type(genesis) is not CaptureHWMSnapshot:
            raise CaptureHWMValidationError("capture HWM genesis is invalid")
        if (
            genesis.generation != 0
            or genesis.lifecycle is not CaptureLifecycle.OPEN
            or genesis.mic.present
            or genesis.system.present
        ):
            raise CaptureHWMValidationError(
                "capture HWM genesis must be generation-zero empty OPEN state")
        target, parent = cls._validated_target(path)
        if durability_profile is None:
            durability_profile = platform_durability_profile()
        require_durability_profile(durability_profile)
        receipt_mode = require_receipt_mode(receipt_mode, durability_profile)
        interval = _plain_int(
            checkpoint_interval, "checkpoint_interval", minimum=1,
            maximum=CAPTURE_HWM_MAX_CHECKPOINT_INTERVAL)
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(target, flags, 0o600)
        except FileExistsError as exc:
            raise CaptureHWMValidationError(
                "capture HWM create target already exists") from exc
        except OSError as exc:
            raise CaptureHWMValidationError(
                "capture HWM create target could not be claimed") from exc
        return cls._open_claimed(
            target, parent=parent, owner_session_id=genesis.session_id,
            owner_recorder_incarnation=genesis.recorder_incarnation,
            durability_profile=durability_profile,
            receipt_mode=receipt_mode,
            checkpoint_interval=interval, genesis=genesis,
            claim_descriptor=descriptor,
            cas_fault_injector=_cas_fault_injector,
            checkpoint_fault_injector=_checkpoint_fault_injector)

    @classmethod
    def reopen(
        cls, path: str | os.PathLike[str], *, owner_session_id: str,
        owner_recorder_incarnation: str,
        durability_profile: DurabilityProfile | None = None,
        receipt_mode: CaptureHWMReceiptMode = (
            CaptureHWMReceiptMode.FULL_COMMIT_MAIN_V1
        ),
        checkpoint_interval: int = CAPTURE_HWM_CHECKPOINT_INTERVAL,
        _cas_fault_injector: Callable[[str, object], None] | None = None,
        _checkpoint_fault_injector: Callable[[str, object], None] | None = None,
    ) -> "CaptureHWMStore":
        """Strictly recover an existing nonempty authority; never initialize."""
        target, parent = cls._validated_target(path)
        owner_session_id = _canonical_uuid(owner_session_id, "session_id")
        owner_recorder_incarnation = _canonical_uuid(
            owner_recorder_incarnation, "recorder_incarnation")
        if durability_profile is None:
            durability_profile = platform_durability_profile()
        require_durability_profile(durability_profile)
        receipt_mode = require_receipt_mode(receipt_mode, durability_profile)
        interval = _plain_int(
            checkpoint_interval, "checkpoint_interval", minimum=1,
            maximum=CAPTURE_HWM_MAX_CHECKPOINT_INTERVAL)
        flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(target, flags)
            metadata = os.fstat(descriptor)
        except FileNotFoundError as exc:
            raise CaptureHWMValidationError(
                "capture HWM recovery target is missing") from exc
        except OSError as exc:
            raise CaptureHWMValidationError(
                "capture HWM recovery target could not be claimed") from exc
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_size <= 0
        ):
            os.close(descriptor)
            raise CaptureHWMValidationError(
                "capture HWM recovery target is not one nonempty regular link")
        return cls._open_claimed(
            target, parent=parent, owner_session_id=owner_session_id,
            owner_recorder_incarnation=owner_recorder_incarnation,
            durability_profile=durability_profile,
            receipt_mode=receipt_mode,
            checkpoint_interval=interval, genesis=None,
            claim_descriptor=descriptor,
            cas_fault_injector=_cas_fault_injector,
            checkpoint_fault_injector=_checkpoint_fault_injector)

    @classmethod
    def _open_claimed(
        cls, target: Path, *, parent: Path, owner_session_id: str,
        owner_recorder_incarnation: str,
        durability_profile: DurabilityProfile,
        receipt_mode: CaptureHWMReceiptMode,
        checkpoint_interval: int,
        genesis: CaptureHWMSnapshot | None,
        claim_descriptor: int,
        cas_fault_injector: Callable[[str, object], None] | None,
        checkpoint_fault_injector: Callable[[str, object], None] | None,
    ) -> "CaptureHWMStore":
        new_database = genesis is not None
        try:
            claim_metadata = os.fstat(claim_descriptor)
            path_metadata = target.lstat()
        except (OSError, TypeError, ValueError) as exc:
            os.close(claim_descriptor)
            raise CaptureHWMValidationError(
                "capture HWM claimed path identity is unavailable") from exc
        if (
            not stat.S_ISREG(claim_metadata.st_mode)
            or claim_metadata.st_nlink != 1
            or not stat.S_ISREG(path_metadata.st_mode)
            or path_metadata.st_nlink != 1
            or (claim_metadata.st_dev, claim_metadata.st_ino)
            != (path_metadata.st_dev, path_metadata.st_ino)
        ):
            os.close(claim_descriptor)
            raise CaptureHWMValidationError(
                "capture HWM claim does not own its exact pathname")
        if claim_metadata.st_size > CAPTURE_HWM_DATABASE_SIZE_LIMIT:
            os.close(claim_descriptor)
            raise CaptureHWMValidationError(
                "capture HWM main database exceeds its bounded size limit")
        path_identity = claim_metadata.st_dev, claim_metadata.st_ino
        preconnect_sidecars: dict[str, tuple[int, int]] = {}
        try:
            for suffix in ("-wal", "-shm"):
                sidecar = Path(f"{target}{suffix}")
                if not (sidecar.exists() or sidecar.is_symlink()):
                    continue
                if new_database:
                    raise CaptureHWMValidationError(
                        "new capture HWM has a preexisting SQLite sidecar")
                identity = cls._read_sidecar_identity(sidecar)
                if (
                    suffix == "-wal"
                    and sidecar.stat().st_size > CAPTURE_HWM_JOURNAL_SIZE_LIMIT
                ):
                    raise CaptureHWMValidationError(
                        "capture HWM WAL exceeds its bounded recovery limit")
                preconnect_sidecars[suffix] = identity
        except BaseException:
            os.close(claim_descriptor)
            raise
        try:
            connection = _sqlite_connect(
                str(target), isolation_level=None, check_same_thread=True,
                timeout=0.0)
        except BaseException as exc:
            os.close(claim_descriptor)
            if isinstance(exc, (sqlite3.Error, OSError, TypeError)):
                raise CaptureHWMValidationError(
                    "capture HWM database could not be opened") from exc
            raise
        store = cls(
            target, connection,
            owner_session_id=owner_session_id,
            owner_recorder_incarnation=owner_recorder_incarnation,
            durability_profile=durability_profile,
            receipt_mode=receipt_mode,
            checkpoint_interval=checkpoint_interval,
            claim_descriptor=claim_descriptor,
            path_identity=path_identity,
            cas_fault_injector=cas_fault_injector,
            checkpoint_fault_injector=checkpoint_fault_injector,
        )
        try:
            # The pre-connect claim is authoritative. A rename/copy swap made
            # by or during sqlite3.connect() must fail before any row is
            # initialized, validated, or returned to a caller.
            if (
                store._read_claim_identity() != path_identity
                or store._read_path_identity() != path_identity
            ):
                raise CaptureHWMPathAuthorityError(
                    "capture HWM path changed while SQLite was opening")
            store._validate_connection_binding()
            if not new_database:
                store._validate_header_before_configuration()
            store._configure_connection(new_database=new_database)
            if not new_database:
                store._validate_schema()
                snapshot = store._read_snapshot_unchecked()
                store._validate_owner(snapshot)
            else:
                assert genesis is not None
                store._initialize(genesis)
                # SQLite creates the DB, WAL, and shared-memory names lazily.
                # Persist those names only after a real write transaction has
                # materialized the WAL and the committed row has read back.
                sync_directory_name_barrier(parent, durability_profile)
            snapshot = store._validate_database()
            validate_snapshot_canonical_prefixes(parent, snapshot)
            if not new_database:
                # Recovery first validates an exact old/new row and its PCM
                # prefix, then collapses any accepted WAL before returning the
                # sole owner connection to its coordinator.
                store.checkpoint()
            store._bind_sidecar_authority(preconnect_sidecars)
            return store
        except BaseException as exc:
            try:
                connection.close()
            except BaseException:
                pass
            try:
                os.close(claim_descriptor)
            except BaseException:
                pass
            if isinstance(exc, CaptureHWMError):
                raise
            if isinstance(exc, (sqlite3.Error, OSError, ValueError, TypeError)):
                raise CaptureHWMValidationError(
                    "capture HWM database failed strict recovery validation") from exc
            raise

    def _assert_owner(
        self, *, allow_indeterminate: bool = False, verify_path: bool = True,
    ) -> None:
        if self._closed or self._db is None:
            raise CaptureHWMError("capture HWM store is closed")
        if self._indeterminate and not allow_indeterminate:
            raise CaptureHWMIndeterminateError(
                "capture HWM connection must be reopened after an indeterminate commit")
        if threading.get_ident() != self._owner_thread_id:
            raise CaptureHWMThreadError(
                "capture HWM connection used outside its owner thread")
        if verify_path:
            self._verify_path_authority_unchecked()

    def _validate_header_before_configuration(self) -> None:
        application_id = self._pragma_int("application_id")
        user_version = self._pragma_int("user_version")
        if application_id != CAPTURE_HWM_APPLICATION_ID:
            raise CaptureHWMValidationError(
                "capture HWM application_id is invalid")
        if user_version != CAPTURE_HWM_USER_VERSION:
            raise CaptureHWMValidationError(
                "capture HWM user_version is unsupported")

    def _configure_connection(self, *, new_database: bool) -> None:
        if new_database:
            self._db.execute(f"PRAGMA page_size={CAPTURE_HWM_PAGE_SIZE}")
        # Configure the strongest SQLite sync requests before any header
        # mutation (application id, schema version, or WAL mode) can land.
        # On Darwin SQLite maps fullfsync to F_FULLFSYNC. Other platforms may
        # exercise these mechanics only under TEST_ONLY_FSYNC and can never
        # turn their successful readback into an external stability claim.
        synchronous_name = (
            "NORMAL"
            if self._receipt_mode
            is CaptureHWMReceiptMode.CHECKPOINT_AUTHORITATIVE_MAIN_V1
            else "FULL"
        )
        synchronous_value = 1 if synchronous_name == "NORMAL" else 2
        self._db.execute(f"PRAGMA synchronous={synchronous_name}")
        self._db.execute("PRAGMA fullfsync=ON")
        self._db.execute("PRAGMA checkpoint_fullfsync=ON")
        if new_database:
            self._db.execute(
                f"PRAGMA application_id={CAPTURE_HWM_APPLICATION_ID}")
            self._db.execute(
                f"PRAGMA user_version={CAPTURE_HWM_USER_VERSION}")
        mode_row = self._db.execute("PRAGMA journal_mode=WAL").fetchone()
        if mode_row != ("wal",):
            raise CaptureHWMValidationError(
                "capture HWM SQLite WAL mode is unavailable")
        # Journal-mode changes can reset connection settings on some SQLite
        # builds. Reassert and then read every required value back below.
        self._db.execute(f"PRAGMA synchronous={synchronous_name}")
        self._db.execute("PRAGMA fullfsync=ON")
        self._db.execute("PRAGMA checkpoint_fullfsync=ON")
        self._db.execute("PRAGMA wal_autocheckpoint=0")
        self._db.execute(
            f"PRAGMA journal_size_limit={CAPTURE_HWM_JOURNAL_SIZE_LIMIT}")
        locking = self._db.execute("PRAGMA locking_mode=EXCLUSIVE").fetchone()
        if locking != ("exclusive",):
            raise CaptureHWMValidationError(
                "capture HWM SQLite exclusive ownership is unavailable")
        self._db.execute("PRAGMA trusted_schema=OFF")
        self._db.execute("PRAGMA foreign_keys=ON")
        expected = {
            "application_id": CAPTURE_HWM_APPLICATION_ID,
            "user_version": CAPTURE_HWM_USER_VERSION,
            "page_size": CAPTURE_HWM_PAGE_SIZE,
            "synchronous": synchronous_value,
            "fullfsync": 1,
            "checkpoint_fullfsync": 1,
            "wal_autocheckpoint": 0,
            "journal_size_limit": CAPTURE_HWM_JOURNAL_SIZE_LIMIT,
            "trusted_schema": 0,
            "foreign_keys": 1,
        }
        for name, value in expected.items():
            if self._pragma_int(name) != value:
                raise CaptureHWMValidationError(
                    f"capture HWM SQLite PRAGMA {name} was not enforced")

    def _pragma_int(self, name: str) -> int:
        row = self._db.execute(f"PRAGMA {name}").fetchone()
        if (
            not isinstance(row, tuple)
            or len(row) != 1
            or not isinstance(row[0], int)
            or isinstance(row[0], bool)
        ):
            raise CaptureHWMValidationError(
                f"capture HWM SQLite PRAGMA {name} is unreadable")
        return row[0]

    def _initialize(self, genesis: CaptureHWMSnapshot) -> None:
        payload = genesis.canonical_bytes()
        digest = genesis.sha256()
        began = False
        committing = False
        try:
            self._db.execute("BEGIN IMMEDIATE")
            began = True
            self._db.execute(_SCHEMA_SQL)
            self._db.execute(_TERMINAL_SCHEMA_SQL)
            cursor = self._db.execute(
                f"""INSERT INTO {_TABLE} (
                    singleton, generation, session_id,
                    recorder_incarnation, lifecycle, payload, payload_sha256
                ) VALUES (1, ?, ?, ?, ?, ?, ?)""",
                (
                    genesis.generation, genesis.session_id,
                    genesis.recorder_incarnation, genesis.lifecycle.value,
                    sqlite3.Binary(payload), digest,
                ),
            )
            if cursor.rowcount != 1:
                raise CaptureHWMValidationError(
                    "capture HWM genesis did not mutate exactly one row")
            committing = True
            self._db.execute("COMMIT")
            began = False
        except BaseException as exc:
            rollback_failed = False
            if began:
                try:
                    self._db.execute("ROLLBACK")
                except BaseException:
                    rollback_failed = True
            if committing:
                self._indeterminate = True
                raise CaptureHWMIndeterminateError(
                    "capture HWM genesis COMMIT outcome requires recovery readback"
                ) from exc
            if rollback_failed:
                self._indeterminate = True
                raise CaptureHWMIndeterminateError(
                    "capture HWM genesis rollback requires recovery readback"
                ) from exc
            raise CaptureHWMValidationError(
                "capture HWM genesis transaction failed") from exc
        self._writes_since_checkpoint = 1
        if self._read_snapshot_unchecked() != genesis:
            raise CaptureHWMIndeterminateError(
                "capture HWM genesis did not read back exactly")
        wal_path = Path(f"{self.path}-wal")
        if not wal_path.is_file() or wal_path.stat().st_size <= 32:
            raise CaptureHWMValidationError(
                "capture HWM genesis did not materialize a real WAL transaction")

    def _validate_schema(self) -> None:
        rows = self._db.execute(
            """SELECT type, name, sql FROM sqlite_schema
               WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name"""
        ).fetchall()
        if len(rows) != 2 or {
            (row[0], row[1]) for row in rows
        } != {("table", _TABLE), ("table", _TERMINAL_TABLE)}:
            # Kept as an explicit branch instead of accepting extra indexes,
            # triggers, or tables that could mutate authority behind the one
            # store implementation.
            raise CaptureHWMValidationError(
                "capture HWM SQLite schema has unexpected objects")
        expected_sql = {
            _TABLE: _SCHEMA_SQL,
            _TERMINAL_TABLE: _TERMINAL_SCHEMA_SQL,
        }
        for _, name, stored_sql in rows:
            if not isinstance(stored_sql, str) or (
                _normalized_sql(stored_sql)
                != _normalized_sql(expected_sql[name])
            ):
                raise CaptureHWMValidationError(
                    "capture HWM SQLite table definition is invalid")
        table_list = {
            row[1]: row
            for row in self._db.execute("PRAGMA table_list").fetchall()
            if row[0] == "main" and row[1] in expected_sql
        }
        if (
            set(table_list) != set(expected_sql)
            or any(row[5] != 1 for row in table_list.values())
        ):
            raise CaptureHWMValidationError(
                "capture HWM SQLite tables are not STRICT")
        columns = self._db.execute(
            f"PRAGMA table_xinfo('{_TABLE}')").fetchall()
        expected_columns = [
            (0, "singleton", "INTEGER", 1, None, 1, 0),
            (1, "generation", "INTEGER", 1, None, 0, 0),
            (2, "session_id", "TEXT", 1, None, 0, 0),
            (3, "recorder_incarnation", "TEXT", 1, None, 0, 0),
            (4, "lifecycle", "TEXT", 1, None, 0, 0),
            (5, "payload", "BLOB", 1, None, 0, 0),
            (6, "payload_sha256", "TEXT", 1, None, 0, 0),
        ]
        if columns != expected_columns:
            raise CaptureHWMValidationError(
                "capture HWM SQLite columns are invalid")
        terminal_columns = self._db.execute(
            f"PRAGMA table_xinfo('{_TERMINAL_TABLE}')").fetchall()
        expected_terminal_columns = [
            (0, "source", "TEXT", 1, None, 1, 0),
            (1, "payload", "BLOB", 1, None, 0, 0),
            (2, "payload_sha256", "TEXT", 1, None, 0, 0),
        ]
        if terminal_columns != expected_terminal_columns:
            raise CaptureHWMValidationError(
                "capture terminal evidence SQLite columns are invalid")

    def _validate_database(self) -> CaptureHWMSnapshot:
        self._validate_header_before_configuration()
        self._validate_schema()
        integrity = self._db.execute("PRAGMA integrity_check").fetchall()
        if integrity != [("ok",)]:
            raise CaptureHWMValidationError(
                "capture HWM SQLite integrity check failed")
        snapshot = self._read_snapshot_unchecked()
        self._validate_owner(snapshot)
        evidence = self._read_terminal_evidence_unchecked()
        for item in evidence.values():
            if not item.matches(snapshot):
                raise CaptureHWMValidationError(
                    "durable terminal evidence does not bind its live lane")
        return snapshot

    def _validate_owner(self, snapshot: CaptureHWMSnapshot) -> None:
        if snapshot.session_id != self._owner_session_id:
            raise CaptureHWMStaleOwnerError(
                "capture HWM belongs to another session")
        if snapshot.recorder_incarnation != self._owner_recorder_incarnation:
            raise CaptureHWMStaleOwnerError(
                "capture HWM belongs to another recorder incarnation")

    @contextlib.contextmanager
    def _alignment_directory(self):
        parent = self.path.parent
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            self._verify_alignment_directory(fd)
            yield fd
            self._verify_alignment_directory(fd)
        finally:
            os.close(fd)

    def _verify_alignment_directory(self, fd: int) -> None:
        if (
            not os.path.samestat(os.fstat(fd), self.path.parent.stat(follow_symlinks=False))
            or not os.path.samestat(
                os.stat(self.path.name, dir_fd=fd, follow_symlinks=False),
                os.fstat(self._claim_descriptor),
            )
        ):
            raise CaptureHWMPathAuthorityError("capture alignment directory changed")

    @staticmethod
    def _alignment_name(lane: CaptureLaneSnapshot, slot: int) -> str:
        return f"capture-alignment-{lane.source}-{slot}.bin"

    @staticmethod
    def _alignment_key(snapshot: CaptureHWMSnapshot, lane: CaptureLaneSnapshot) -> list[str]:
        return [snapshot.session_id, snapshot.recorder_incarnation, lane.sha256()]

    @staticmethod
    def _alignment_metadata(fd: int, directory: int, name: str) -> os.stat_result:
        metadata = os.fstat(fd)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_uid != os.geteuid()
            or stat.S_IMODE(metadata.st_mode) != 0o600
            or not os.path.samestat(
                metadata, os.stat(name, dir_fd=directory, follow_symlinks=False),
            )
        ):
            raise OSError("capture alignment file lost exact private custody")
        return metadata

    def _alignment_slots(self, directory: int, lane: CaptureLaneSnapshot):
        slots = []
        exists = False
        for slot in range(2):
            name = self._alignment_name(lane, slot)
            try:
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                             dir_fd=directory)
            except FileNotFoundError:
                continue
            except OSError:
                exists = True
                continue
            exists = True
            try:
                before = self._alignment_metadata(fd, directory, name)
                if before.st_size != _ALIGNMENT_SLOT_BYTES:
                    continue
                raw = os.pread(fd, _ALIGNMENT_SLOT_BYTES, 0)
                after = self._alignment_metadata(fd, directory, name)
                if len(raw) != _ALIGNMENT_SLOT_BYTES or self._metadata_token(
                    before
                ) != self._metadata_token(after):
                    continue
                body = raw[32:].rstrip(b"\0")
                if not hmac.compare_digest(raw[:32], hashlib.sha256(body).digest()):
                    continue
                key, policy = json.loads(body)
                alignment = CaptureAlignment(**policy) if policy is not None else None
                slots.append((slot, key, alignment))
            except (OSError, ValueError, TypeError, RecursionError, CaptureHWMValidationError):
                continue
            finally:
                os.close(fd)
        return exists, slots

    def _attach_alignment(self, snapshot: CaptureHWMSnapshot) -> CaptureHWMSnapshot:
        alignment_required = uuid.UUID(snapshot.recorder_incarnation).version == 8
        for source in ("mic", "system"):
            lane = getattr(snapshot, source)
            if lane.inclusive_sequence is None or lane._embedded_alignment:
                continue
            with self._alignment_directory() as directory:
                exists, slots = self._alignment_slots(directory, lane)
            if exists or alignment_required:
                key = self._alignment_key(snapshot, lane)
                matches = [alignment for _, observed, alignment in slots if observed == key]
                attached = dataclasses.replace(
                    lane,
                    alignment=matches[0] if len(matches) == 1 else None,
                    alignment_unavailable=len(matches) != 1 or matches[0] is None,
                )
                snapshot = dataclasses.replace(snapshot, **{source: attached})
        return snapshot

    def _prepare_alignment(self, prior: CaptureHWMSnapshot, next_snapshot: CaptureHWMSnapshot):
        for source in ("mic", "system"):
            previous, proposed = getattr(prior, source), getattr(next_snapshot, source)
            if previous.inclusive_sequence == proposed.inclusive_sequence or (
                proposed.alignment is None and previous.alignment is None
                and not previous.alignment_unavailable and not proposed.alignment_unavailable
            ):
                continue
            with self._alignment_directory() as directory:
                _, slots = self._alignment_slots(directory, previous)
                prior_key = self._alignment_key(prior, previous)
                matches = [slot for slot, key, _ in slots if key == prior_key]
                if len(matches) > 1:
                    raise CaptureHWMValidationError("capture alignment slots conflict")
                slot = 1 - matches[0] if matches else 0
                name = self._alignment_name(proposed, slot)
                body = json.dumps([
                    self._alignment_key(next_snapshot, proposed),
                    dataclasses.asdict(proposed.alignment) if proposed.alignment is not None else None,
                ], sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
                raw = (hashlib.sha256(body).digest() + body).ljust(_ALIGNMENT_SLOT_BYTES, b"\0")
                if len(raw) != _ALIGNMENT_SLOT_BYTES:
                    raise CaptureHWMValidationError("capture alignment slot exceeded its bound")
                flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
                try:
                    fd = os.open(name, flags | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
                    created = True
                except FileExistsError:
                    fd = os.open(name, flags, dir_fd=directory)
                    created = False
                try:
                    metadata = self._alignment_metadata(fd, directory, name)
                    if not 0 <= metadata.st_size <= _ALIGNMENT_SLOT_BYTES:
                        raise OSError("capture alignment slot exceeded its bound")
                    self._cas_fault("before_alignment_write", next_snapshot)
                    if _retry_eintr(lambda: os.pwrite(fd, raw, 0)) != len(raw):
                        raise OSError("capture alignment slot write was short")
                    strong_sync_file_descriptor(fd, self._durability_profile)
                    if created:
                        strong_sync_file_descriptor(directory, self._durability_profile)
                    before_readback = self._alignment_metadata(fd, directory, name)
                    observed = os.pread(fd, len(raw), 0)
                    after_readback = self._alignment_metadata(fd, directory, name)
                    if observed != raw or self._metadata_token(
                        before_readback
                    ) != self._metadata_token(after_readback):
                        raise OSError("capture alignment slot did not read back")
                    self._cas_fault("after_alignment_prepare", next_snapshot)
                finally:
                    os.close(fd)

    def _read_snapshot_unchecked(self) -> CaptureHWMSnapshot:
        rows = self._db.execute(
            f"""SELECT generation, session_id, recorder_incarnation,
                       lifecycle, payload, payload_sha256
                FROM {_TABLE} WHERE singleton=1"""
        ).fetchall()
        if len(rows) != 1:
            raise CaptureHWMValidationError(
                "capture HWM must contain exactly one authority row")
        generation, session_id, incarnation, lifecycle, payload, digest = rows[0]
        generation = _plain_int(generation, "stored generation")
        if not isinstance(payload, bytes):
            raise CaptureHWMValidationError("capture HWM payload is not a BLOB")
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise CaptureHWMValidationError("capture HWM digest is invalid")
        observed_digest = hashlib.sha256(payload).hexdigest()
        if not hmac.compare_digest(digest, observed_digest):
            raise CaptureHWMValidationError("capture HWM payload digest mismatched")
        snapshot = CaptureHWMSnapshot.from_canonical_bytes(payload)
        if (
            snapshot.generation != generation
            or snapshot.session_id != session_id
            or snapshot.recorder_incarnation != incarnation
            or snapshot.lifecycle.value != lifecycle
        ):
            raise CaptureHWMValidationError(
                "capture HWM row metadata conflicts with its canonical payload")
        return self._attach_alignment(snapshot)

    def _read_terminal_evidence_unchecked(
        self,
    ) -> dict[str, _CaptureTerminalEvidence]:
        rows = self._db.execute(
            f"""SELECT source, payload, payload_sha256
                FROM {_TERMINAL_TABLE} ORDER BY source"""
        ).fetchall()
        if len(rows) > 2:
            raise CaptureHWMValidationError(
                "capture HWM contains too many terminal evidence rows")
        result: dict[str, _CaptureTerminalEvidence] = {}
        for source, payload, digest in rows:
            if source not in {"mic", "system"} or source in result:
                raise CaptureHWMValidationError(
                    "capture terminal evidence source is invalid")
            if not isinstance(payload, bytes):
                raise CaptureHWMValidationError(
                    "capture terminal evidence payload is not a BLOB")
            if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
                raise CaptureHWMValidationError(
                    "capture terminal evidence digest is invalid")
            observed_digest = hashlib.sha256(payload).hexdigest()
            if not hmac.compare_digest(digest, observed_digest):
                raise CaptureHWMValidationError(
                    "capture terminal evidence digest mismatched")
            evidence = _CaptureTerminalEvidence.from_canonical_bytes(payload)
            if evidence.source != source:
                raise CaptureHWMValidationError(
                    "capture terminal evidence row changed source identity")
            if (
                evidence.session_id != self._owner_session_id
                or evidence.recorder_incarnation
                != self._owner_recorder_incarnation
            ):
                raise CaptureHWMStaleOwnerError(
                    "capture terminal evidence belongs to another owner")
            result[source] = evidence
        return result

    def terminal_sources(self) -> frozenset[str]:
        """Return lanes with durable, unconsumed terminal evidence."""
        self._assert_owner()
        try:
            snapshot = self._read_snapshot_unchecked()
            evidence = self._read_terminal_evidence_unchecked()
            for item in evidence.values():
                if not item.matches(snapshot):
                    raise CaptureHWMValidationError(
                        "durable terminal evidence became stale")
            self._verify_path_authority_unchecked()
            return frozenset(evidence)
        except CaptureHWMError:
            raise
        except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
            raise CaptureHWMValidationError(
                "capture terminal evidence could not be read safely") from exc

    def read(self) -> CaptureHWMSnapshot:
        self._assert_owner()
        try:
            snapshot = self._read_snapshot_unchecked()
            self._validate_owner(snapshot)
            for item in self._read_terminal_evidence_unchecked().values():
                if not item.matches(snapshot):
                    raise CaptureHWMValidationError(
                        "durable terminal evidence became stale")
            self._verify_path_authority_unchecked()
            return snapshot
        except CaptureHWMError:
            raise
        except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
            raise CaptureHWMValidationError(
                "capture HWM snapshot could not be read safely") from exc

    def _update_snapshot_row_unchecked(
        self,
        expected_generation: int,
        prior: CaptureHWMSnapshot,
        next_snapshot: CaptureHWMSnapshot,
    ) -> None:
        payload = next_snapshot.canonical_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        cursor = self._db.execute(
            f"""UPDATE {_TABLE}
                SET generation=?, session_id=?, recorder_incarnation=?,
                    lifecycle=?, payload=?, payload_sha256=?
                WHERE singleton=1 AND generation=?
                  AND session_id=? AND recorder_incarnation=?""",
            (
                next_snapshot.generation, next_snapshot.session_id,
                next_snapshot.recorder_incarnation,
                next_snapshot.lifecycle.value, sqlite3.Binary(payload),
                digest, expected_generation, prior.session_id,
                prior.recorder_incarnation,
            ),
        )
        if cursor.rowcount != 1:
            raise CaptureHWMStaleOwnerError(
                "capture HWM CAS did not mutate exactly one row")

    def record_lane_terminal(
        self,
        expected_generation: int,
        *,
        source: str,
        stream_epoch: int,
        lease_incarnation: str,
        final_sequence: int | None,
        final_helper_wire_sample_end: int,
        final_canonical_sample_end: int,
        reason: CaptureTerminalReason,
    ) -> str:
        """Durably bind one verified terminal event to the exact live lane.

        The store constructs the evidence from its authoritative snapshot;
        callers supply only expected observations.  Exact retries are
        idempotent.  Conflicting or stale terminal attempts fail closed.
        """
        self._assert_owner()
        expected = _plain_int(expected_generation, "expected_generation")
        if source not in {"mic", "system"}:
            raise CaptureHWMValidationError(
                "terminal evidence source is invalid")
        stream_epoch = _plain_int(
            stream_epoch, "stream_epoch", maximum=_MAX_STREAM_EPOCH)
        lease_incarnation = _canonical_uuid(
            lease_incarnation, "lease_incarnation")
        if final_sequence is not None:
            final_sequence = _plain_int(final_sequence, "final_sequence")
        final_helper_wire_sample_end = _plain_int(
            final_helper_wire_sample_end,
            "final_helper_wire_sample_end",
        )
        final_canonical_sample_end = _plain_int(
            final_canonical_sample_end,
            "final_canonical_sample_end",
            maximum=_MAX_CANONICAL_SAMPLES,
        )
        if type(reason) is not CaptureTerminalReason:
            raise CaptureHWMValidationError(
                "terminal evidence reason is invalid")
        if self._writes_since_checkpoint >= self._checkpoint_interval:
            self.checkpoint()

        began = False
        committing = False
        wrote = False
        evidence: _CaptureTerminalEvidence | None = None
        try:
            self._db.execute("BEGIN IMMEDIATE")
            began = True
            snapshot = self._read_snapshot_unchecked()
            self._validate_owner(snapshot)
            if snapshot.generation != expected:
                raise CaptureHWMStaleOwnerError(
                    "capture terminal generation did not match")
            if snapshot.lifecycle is not CaptureLifecycle.OPEN:
                raise CaptureHWMValidationError(
                    "terminal evidence requires OPEN capture authority")
            lane = snapshot.mic if source == "mic" else snapshot.system
            if not lane.present:
                raise CaptureHWMValidationError(
                    "terminal evidence requires an admitted lane")
            if (
                lane.stream_epoch != stream_epoch
                or lane.lease_incarnation != lease_incarnation
                or lane.inclusive_sequence != final_sequence
                or lane.helper_wire_sample_end
                != final_helper_wire_sample_end
                or lane.canonical_sample_end != final_canonical_sample_end
            ):
                raise CaptureHWMStaleOwnerError(
                    "terminal evidence observations are stale")
            evidence_by_source = self._read_terminal_evidence_unchecked()
            if any(
                not item.matches(snapshot)
                for item in evidence_by_source.values()
            ):
                raise CaptureHWMValidationError(
                    "existing terminal evidence became stale")
            existing = evidence_by_source.get(source)
            if existing is not None:
                if not existing.matches(snapshot) or existing.reason is not reason:
                    raise CaptureHWMValidationError(
                        "conflicting terminal evidence already exists")
                evidence = existing
            else:
                evidence = _CaptureTerminalEvidence.from_snapshot(
                    snapshot, source, reason)
                payload = evidence.canonical_bytes()
                cursor = self._db.execute(
                    f"""INSERT INTO {_TERMINAL_TABLE} (
                            source, payload, payload_sha256
                        ) VALUES (?, ?, ?)""",
                    (
                        source, sqlite3.Binary(payload), evidence.sha256(),
                    ),
                )
                if cursor.rowcount != 1:
                    raise CaptureHWMValidationError(
                        "terminal evidence did not insert exactly one row")
                wrote = True
            committing = True
            self._db.execute("COMMIT")
            began = False
        except (CaptureHWMStaleOwnerError, CaptureHWMValidationError):
            if began:
                try:
                    self._db.execute("ROLLBACK")
                except BaseException:
                    self._indeterminate = True
            raise
        except BaseException as exc:
            rollback_failed = False
            if began:
                try:
                    self._db.execute("ROLLBACK")
                except BaseException:
                    rollback_failed = True
            if committing:
                self._indeterminate = True
                raise CaptureHWMIndeterminateError(
                    "terminal evidence COMMIT outcome requires recovery readback") from exc
            if rollback_failed:
                self._indeterminate = True
                raise CaptureHWMIndeterminateError(
                    "terminal evidence rollback requires recovery readback") from exc
            raise CaptureHWMError(
                "capture terminal evidence mutation failed") from exc

        assert evidence is not None
        try:
            observed = self._read_terminal_evidence_unchecked().get(source)
            if observed != evidence:
                raise CaptureHWMValidationError(
                    "terminal evidence did not read back exactly")
            if not observed.matches(self._read_snapshot_unchecked()):
                raise CaptureHWMValidationError(
                    "terminal evidence readback does not bind its lane")
            self._verify_path_authority_unchecked()
        except CaptureHWMPathAuthorityError:
            self._indeterminate = True
            raise
        except BaseException as exc:
            self._indeterminate = True
            raise CaptureHWMIndeterminateError(
                "terminal evidence failed exact committed readback") from exc
        if wrote:
            self._writes_since_checkpoint += 1
        return evidence.sha256()

    def admit_next_epoch(
        self,
        expected_generation: int,
        *,
        source: str,
        stream_epoch: int,
        lease_incarnation: str,
    ) -> CaptureHWMSnapshot:
        """Atomically consume durable terminal evidence and admit one epoch."""
        self._assert_owner()
        expected = _plain_int(expected_generation, "expected_generation")
        if source not in {"mic", "system"}:
            raise CaptureHWMValidationError(
                "next epoch source is invalid")
        stream_epoch = _plain_int(
            stream_epoch, "stream_epoch", maximum=_MAX_STREAM_EPOCH)
        lease_incarnation = _canonical_uuid(
            lease_incarnation, "lease_incarnation")
        if self._writes_since_checkpoint >= self._checkpoint_interval:
            self.checkpoint()

        began = False
        committing = False
        next_snapshot: CaptureHWMSnapshot | None = None
        try:
            self._db.execute("BEGIN IMMEDIATE")
            began = True
            prior = self._read_snapshot_unchecked()
            self._validate_owner(prior)
            if prior.generation != expected:
                raise CaptureHWMStaleOwnerError(
                    "capture HWM generation CAS did not match")
            if prior.lifecycle is not CaptureLifecycle.OPEN:
                raise CaptureHWMValidationError(
                    "new capture epoch requires OPEN authority")
            prior_lane = prior.mic if source == "mic" else prior.system
            if not prior_lane.present:
                raise CaptureHWMValidationError(
                    "new capture epoch requires an admitted prior lane")
            assert prior_lane.stream_epoch is not None
            if (
                prior_lane.stream_epoch == _MAX_STREAM_EPOCH
                or stream_epoch != prior_lane.stream_epoch + 1
            ):
                raise CaptureHWMValidationError(
                    "new capture epoch must advance by exactly one")
            if lease_incarnation == prior_lane.lease_incarnation:
                raise CaptureHWMValidationError(
                    "new capture epoch must use a new lease incarnation")
            evidence_by_source = self._read_terminal_evidence_unchecked()
            if any(
                not item.matches(prior)
                for item in evidence_by_source.values()
            ):
                raise CaptureHWMValidationError(
                    "existing terminal evidence became stale")
            evidence = evidence_by_source.get(source)
            if evidence is None or not evidence.matches(prior):
                raise CaptureHWMValidationError(
                    "new capture epoch requires exact durable terminal evidence")
            assert prior_lane.canonical_prefix_sha256 is not None
            next_lane = CaptureLaneSnapshot.admitted(
                source,
                stream_epoch=stream_epoch,
                lease_incarnation=lease_incarnation,
                # A replacement native helper creates a fresh connection-local
                # tracker: sequence/start_sample/final_sample_count restart at
                # zero. Canonical PCM remains cumulative and is chained to the
                # consumed prior terminal evidence below.
                helper_wire_sample_end=0,
                canonical_sample_end=prior_lane.canonical_sample_end,
                canonical_prefix_sha256=prior_lane.canonical_prefix_sha256,
                prior_terminal_evidence_sha256=evidence.sha256(),
            )
            next_snapshot = CaptureHWMSnapshot(
                session_id=prior.session_id,
                recorder_incarnation=prior.recorder_incarnation,
                generation=prior.generation + 1,
                lifecycle=prior.lifecycle,
                mic=next_lane if source == "mic" else prior.mic,
                system=next_lane if source == "system" else prior.system,
            )
            _validate_snapshot_transition(
                prior, next_snapshot, terminal_evidence=evidence)
            self._update_snapshot_row_unchecked(
                expected, prior, next_snapshot)
            cursor = self._db.execute(
                f"DELETE FROM {_TERMINAL_TABLE} WHERE source=?",
                (source,),
            )
            if cursor.rowcount != 1:
                raise CaptureHWMValidationError(
                    "terminal evidence was not consumed exactly once")
            committing = True
            self._db.execute("COMMIT")
            began = False
        except (CaptureHWMStaleOwnerError, CaptureHWMValidationError):
            if began:
                try:
                    self._db.execute("ROLLBACK")
                except BaseException:
                    self._indeterminate = True
            raise
        except BaseException as exc:
            rollback_failed = False
            if began:
                try:
                    self._db.execute("ROLLBACK")
                except BaseException:
                    rollback_failed = True
            if committing:
                self._indeterminate = True
                raise CaptureHWMIndeterminateError(
                    "epoch admission COMMIT outcome requires recovery readback") from exc
            if rollback_failed:
                self._indeterminate = True
                raise CaptureHWMIndeterminateError(
                    "epoch admission rollback requires recovery readback") from exc
            raise CaptureHWMError("capture epoch admission failed") from exc

        assert next_snapshot is not None
        try:
            observed = self._read_snapshot_unchecked()
            remaining = self._read_terminal_evidence_unchecked()
            if observed != next_snapshot or source in remaining:
                raise CaptureHWMValidationError(
                    "epoch admission/evidence consumption did not read back exactly")
            for item in remaining.values():
                if not item.matches(observed):
                    raise CaptureHWMValidationError(
                        "unrelated terminal evidence became stale")
            self._verify_path_authority_unchecked()
        except CaptureHWMPathAuthorityError:
            self._indeterminate = True
            raise
        except BaseException as exc:
            self._indeterminate = True
            raise CaptureHWMIndeterminateError(
                "epoch admission failed exact committed readback") from exc
        self._writes_since_checkpoint += 1
        return observed

    def compare_and_swap(
        self, expected_generation: int, next_snapshot: CaptureHWMSnapshot,
    ) -> CaptureHWMSnapshot:
        """Commit and read back exactly one next cumulative generation."""
        self._assert_owner()
        expected = _plain_int(expected_generation, "expected_generation")
        if type(next_snapshot) is not CaptureHWMSnapshot:
            raise CaptureHWMValidationError("next capture HWM snapshot is invalid")
        if self._writes_since_checkpoint >= self._checkpoint_interval:
            # Checkpoint before, never after, the next authority mutation. A
            # checkpoint error therefore cannot turn a committed generation
            # into an ambiguous failed call.
            self.checkpoint()
        began = False
        committing = False
        try:
            self._cas_fault("before_begin", next_snapshot)
            self._db.execute("BEGIN IMMEDIATE")
            began = True
            self._cas_fault("after_begin", next_snapshot)
            prior = self._read_snapshot_unchecked()
            self._validate_owner(prior)
            if prior.generation != expected:
                raise CaptureHWMStaleOwnerError(
                    "capture HWM generation CAS did not match")
            evidence = self._read_terminal_evidence_unchecked()
            for source, item in evidence.items():
                if not item.matches(prior):
                    raise CaptureHWMValidationError(
                        "existing terminal evidence became stale")
                prior_lane = prior.mic if source == "mic" else prior.system
                next_lane = (
                    next_snapshot.mic
                    if source == "mic"
                    else next_snapshot.system
                )
                if next_lane != prior_lane:
                    raise CaptureHWMValidationError(
                        "a terminal lane cannot advance before its terminal evidence is consumed")
            validate_snapshot_transition(prior, next_snapshot)
            self._prepare_alignment(prior, next_snapshot)
            self._update_snapshot_row_unchecked(expected, prior, next_snapshot)
            self._cas_fault("after_update", next_snapshot)
            self._cas_fault("before_commit", next_snapshot)
            committing = True
            self._db.execute("COMMIT")
            began = False
            self._cas_fault("after_commit_before_readback", next_snapshot)
        except (CaptureHWMStaleOwnerError, CaptureHWMValidationError) as exc:
            if committing:
                self._indeterminate = True
                raise CaptureHWMIndeterminateError(
                    "capture HWM COMMIT outcome requires recovery readback"
                ) from exc
            if began:
                try:
                    self._db.execute("ROLLBACK")
                except BaseException:
                    self._indeterminate = True
            raise
        except BaseException as exc:
            rollback_failed = False
            if began:
                try:
                    self._db.execute("ROLLBACK")
                except BaseException:
                    rollback_failed = True
            if committing:
                self._indeterminate = True
                raise CaptureHWMIndeterminateError(
                    "capture HWM COMMIT outcome requires recovery readback") from exc
            if rollback_failed:
                self._indeterminate = True
                raise CaptureHWMIndeterminateError(
                    "capture HWM rollback outcome requires recovery readback") from exc
            raise CaptureHWMError("capture HWM mutation failed") from exc

        try:
            observed = self._read_snapshot_unchecked()
            if observed != next_snapshot:
                raise CaptureHWMValidationError(
                    "capture HWM committed snapshot did not read back exactly")
            for source in ("mic", "system"):
                if getattr(next_snapshot, source).alignment_unavailable and not (
                    getattr(observed, source).alignment_unavailable
                ):
                    raise CaptureHWMValidationError(
                        "capture alignment disable marker did not read back")
            for item in self._read_terminal_evidence_unchecked().values():
                if not item.matches(observed):
                    raise CaptureHWMValidationError(
                        "capture terminal evidence became stale after commit")
            self._verify_path_authority_unchecked()
            self._cas_fault("after_cas_readback", observed)
        except CaptureHWMPathAuthorityError:
            # COMMIT has already returned. Losing canonical name authority at
            # readback is necessarily indeterminate and must never be
            # classified as a known failed mutation.
            self._indeterminate = True
            raise
        except BaseException as exc:
            self._indeterminate = True
            raise CaptureHWMIndeterminateError(
                "capture HWM committed row failed exact readback") from exc
        self._writes_since_checkpoint += 1
        return observed

    def _checkpoint_into_main(
        self,
        *,
        truncate: bool,
        fault_payload: CaptureHWMSnapshot | None = None,
    ) -> None:
        """Copy bounded WAL into the byte-verified bounded main database."""
        self._assert_owner()
        try:
            if self._checkpoint_fault_injector is not None and fault_payload is None:
                fault_payload = self._read_snapshot_unchecked()
            before_main = os.fstat(self._claim_descriptor)
            if (
                not stat.S_ISREG(before_main.st_mode)
                or before_main.st_nlink != 1
                or before_main.st_size <= 0
                or before_main.st_size > CAPTURE_HWM_DATABASE_SIZE_LIMIT
            ):
                raise CaptureHWMPathAuthorityError(
                    "capture HWM main database exceeds its bounded authority")
            before_sidecars: dict[str, tuple[int, int]] = {}
            for suffix in ("-wal", "-shm"):
                sidecar = Path(f"{self.path}{suffix}")
                try:
                    metadata = sidecar.lstat()
                except FileNotFoundError:
                    continue
                if (
                    not stat.S_ISREG(metadata.st_mode)
                    or metadata.st_nlink != 1
                    or metadata.st_size > CAPTURE_HWM_JOURNAL_SIZE_LIMIT
                ):
                    raise CaptureHWMPathAuthorityError(
                        "capture HWM SQLite sidecar exceeds its bounded authority")
                before_sidecars[suffix] = metadata.st_dev, metadata.st_ino
            checkpoint_mode = "TRUNCATE" if truncate else "FULL"
            self._checkpoint_fault("before_wal_checkpoint", fault_payload)
            rows = self._db.execute(
                f"PRAGMA wal_checkpoint({checkpoint_mode})").fetchall()
            self._checkpoint_fault("after_wal_checkpoint", fault_payload)
            valid_result = (
                rows == [(0, 0, 0)]
                if truncate
                else (
                    len(rows) == 1
                    and len(rows[0]) == 3
                    and rows[0][0] == 0
                    and rows[0][1] == rows[0][2]
                )
            )
            if not valid_result:
                raise CaptureHWMError(
                    "capture HWM checkpoint did not copy the complete WAL: "
                    f"{rows!r}")
            after_sidecars: dict[str, tuple[int, int]] = {}
            for suffix in ("-wal", "-shm"):
                sidecar = Path(f"{self.path}{suffix}")
                try:
                    metadata = sidecar.lstat()
                except FileNotFoundError:
                    continue
                if metadata.st_size > CAPTURE_HWM_JOURNAL_SIZE_LIMIT:
                    raise CaptureHWMPathAuthorityError(
                        "capture HWM SQLite sidecar exceeded its bound "
                        "during checkpoint")
                after_sidecars[suffix] = self._read_sidecar_identity(sidecar)
            if after_sidecars != before_sidecars:
                raise CaptureHWMPathAuthorityError(
                    "capture HWM SQLite sidecar changed across checkpoint")
            wal_path = Path(f"{self.path}-wal")
            if truncate and wal_path.exists() and wal_path.stat().st_size != 0:
                raise CaptureHWMError(
                    "capture HWM checkpoint left a nonempty WAL")
            if truncate:
                # TRUNCATE is used for recovery/close and changes the sidecar's
                # durable namespace state. Receipt checkpoints use FULL: all
                # committed pages reach the strongly-synced main DB without a
                # per-frame directory-name barrier or WAL truncation.
                sync_directory_name_barrier(
                    self.path.parent, self._durability_profile)
            self._verify_path_authority_unchecked()

            # ``serialize`` is SQLite's logical image after the checkpoint.
            # Comparing it with bytes read through the pre-connect claimed
            # descriptor proves that a damaged WAL was not merely ignored while
            # the live connection continued serving a newer cached page.
            self._checkpoint_fault("before_main_fingerprint", fault_payload)
            on_disk = self._descriptor_fingerprint(
                self._claim_descriptor,
                size_limit=CAPTURE_HWM_DATABASE_SIZE_LIMIT,
                context="checkpointed capture HWM main database",
                allow_empty=False,
            )
            self._checkpoint_fault("after_main_fingerprint", fault_payload)
            serialized = self._db.serialize()
            if (
                not isinstance(serialized, bytes)
                or len(serialized) > CAPTURE_HWM_DATABASE_SIZE_LIMIT
                or len(serialized) != on_disk[3]
                or not hmac.compare_digest(
                    hashlib.sha256(serialized).hexdigest(), on_disk[-1])
            ):
                raise CaptureHWMIndeterminateError(
                    "checkpointed HWM main database did not match SQLite state")
            self._checkpoint_main_fingerprint = on_disk
            self._writes_since_checkpoint = 0
        except BaseException as exc:
            self._indeterminate = True
            if isinstance(exc, CaptureHWMError):
                raise
            if isinstance(exc, (sqlite3.Error, OSError, ValueError, TypeError)):
                raise CaptureHWMError(
                    "capture HWM checkpoint failed bounded verification") from exc
            raise

    def checkpoint(self) -> None:
        """Checkpoint and truncate the bounded WAL on the owner thread."""
        self._checkpoint_into_main(truncate=True)

    def collapse_for_stable_receipt(
        self,
        expected_snapshot: CaptureHWMSnapshot,
        *,
        required_terminal_source: str | None = None,
    ) -> CaptureHWMSnapshot:
        """Eliminate WAL dependence before a power-loss receipt is returned."""
        self._assert_owner()
        if type(expected_snapshot) is not CaptureHWMSnapshot:
            raise CaptureHWMValidationError(
                "stable receipt requires an exact expected HWM snapshot")
        if required_terminal_source not in {None, "mic", "system"}:
            raise CaptureHWMValidationError(
                "stable receipt terminal source is invalid")
        try:
            # FULL writes every committed page into the main DB and uses the
            # enforced checkpoint_fullfsync profile, but preserves the already-
            # durable WAL/SHM names. This removes recovery dependence at much
            # lower per-frame latency than a name-changing TRUNCATE checkpoint.
            self._checkpoint_into_main(
                truncate=False, fault_payload=expected_snapshot
            )
            self._checkpoint_fault("before_snapshot_readback", expected_snapshot)
            observed = self.read()
            self._checkpoint_fault("after_snapshot_readback", expected_snapshot)
            if observed != expected_snapshot:
                raise CaptureHWMIndeterminateError(
                    "checkpointed HWM did not retain the receipt snapshot")
            self._checkpoint_fault("before_terminal_readback", expected_snapshot)
            terminal_sources = self.terminal_sources()
            self._checkpoint_fault("after_terminal_readback", expected_snapshot)
            if (
                required_terminal_source is not None
                and required_terminal_source not in terminal_sources
            ):
                raise CaptureHWMIndeterminateError(
                    "checkpointed HWM lost required terminal evidence")
            self._checkpoint_fault("before_receipt_fingerprints", expected_snapshot)
            fingerprints = self._capture_receipt_fingerprints()
            self._checkpoint_fault("after_receipt_fingerprints", expected_snapshot)
            if fingerprints.get("main") != self._checkpoint_main_fingerprint:
                raise CaptureHWMIndeterminateError(
                    "checkpointed HWM main database changed before receipt")
            self._receipt_fingerprints = fingerprints
            self._checkpoint_fault("before_receipt_return", expected_snapshot)
            return observed
        except BaseException as exc:
            self._indeterminate = True
            if isinstance(exc, CaptureHWMIndeterminateError):
                raise
            raise CaptureHWMIndeterminateError(
                "capture HWM could not establish receipt-safe authority") from exc

    def close(self) -> None:
        if self._closed:
            return
        # Cleanup must still release SQLite after pathname authority loss.
        # Record that loss as a surfaced close failure, but do not let it leak
        # the live database connection or owner lock.
        self._assert_owner(allow_indeterminate=True, verify_path=False)
        error: BaseException | None = None
        try:
            self._verify_path_authority_unchecked()
        except BaseException as exc:
            error = exc
        if not self._indeterminate and error is None:
            try:
                self.checkpoint()
            except BaseException as exc:
                error = exc
        try:
            self._db.close()
        except BaseException as exc:
            if error is None:
                error = exc
        finally:
            self._closed = True
            self._db = None  # type: ignore[assignment]
        try:
            if self._read_path_identity() != self._path_identity:
                raise CaptureHWMPathAuthorityError(
                    "capture HWM path changed while SQLite was closing")
            for suffix in ("-wal", "-shm"):
                sidecar = Path(f"{self.path}{suffix}")
                if sidecar.exists() or sidecar.is_symlink():
                    raise CaptureHWMPathAuthorityError(
                        "capture HWM SQLite sidecar remained after close")
            sync_directory_name_barrier(
                self.path.parent, self._durability_profile)
        except BaseException as exc:
            if error is None:
                error = exc
        try:
            os.close(self._claim_descriptor)
        except BaseException as exc:
            if error is None:
                error = exc
        finally:
            self._claim_descriptor = -1
        if error is not None:
            raise CaptureHWMError(
                "capture HWM store did not close with a clean checkpoint") from error

    def __enter__(self) -> "CaptureHWMStore":
        self._assert_owner()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.close()
        return False


__all__ = [
    "CAPTURE_HWM_APPLICATION_ID",
    "CAPTURE_HWM_CHECKPOINT_INTERVAL",
    "CAPTURE_HWM_DATABASE_SIZE_LIMIT",
    "CAPTURE_HWM_FILENAME",
    "CAPTURE_HWM_JOURNAL_SIZE_LIMIT",
    "CAPTURE_HWM_MAX_CHECKPOINT_INTERVAL",
    "CAPTURE_HWM_SCHEMA_VERSION",
    "CAPTURE_HWM_USER_VERSION",
    "CaptureHWMError",
    "CaptureTerminalReason",
    "CaptureHWMIndeterminateError",
    "CaptureHWMPathAuthorityError",
    "CaptureHWMReceiptMode",
    "CaptureHWMSnapshot",
    "CaptureHWMStaleOwnerError",
    "CaptureHWMStore",
    "CaptureHWMThreadError",
    "CaptureHWMValidationError",
    "CaptureLaneSnapshot",
    "CaptureLifecycle",
    "DurabilityProfile",
    "StableStorageUnsupported",
    "WindowsDurabilityBackend",
    "checkpoint_authoritative_sqlite_eligible",
    "is_admitted_profile",
    "platform_durability_profile",
    "receipt_contract_valid",
    "register_windows_durability_backend",
    "require_durability_profile",
    "require_receipt_mode",
    "strong_sync_file_descriptor",
    "sync_directory_name_barrier",
    "validate_canonical_prefix_file",
    "validate_snapshot_canonical_prefixes",
    "validate_snapshot_transition",
]
