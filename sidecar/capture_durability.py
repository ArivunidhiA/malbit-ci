"""Single-owner durable capture coordinator.

This module stays transport-agnostic, but ``DurableSessionRecorder`` now uses it
on the live WebSocket acknowledgement path.  It turns immutable capture intents
into an internal durability receipt by enforcing this order on one dedicated
worker thread::

    validate -> append all PCM bytes -> strong-sync PCM -> HWM CAS/readback

The command queue is bounded and no executor is used.  Command futures cannot
be cancelled: abandoning a wait must never abandon already accepted storage
authority.  ``StableCaptureReceipt`` is an internal storage receipt, not a
capture-protocol acknowledgement or a protocol capability claim.

Known failures before the HWM commit are rolled back to the prior committed
PCM boundary, strong-synced, and rehashed.  An indeterminate HWM outcome, an
unexpected exception after entering the CAS, or any unverified rollback
poisons the coordinator.  Recovery then validates the HWM first and trims only
bytes beyond its authenticated canonical boundary.
"""

from __future__ import annotations

import concurrent.futures
import collections
import dataclasses
import enum
import errno
import hashlib
import hmac
import math
import os
import queue
import stat
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Generic, Mapping, TypeVar

if os.name == "nt":  # held-handle equivalents; POSIX keeps the real module
    import windows_capture_os as os

from capture_hwm import (
    CAPTURE_HWM_FILENAME,
    CaptureAlignment,
    CaptureHWMError,
    CaptureHWMIndeterminateError,
    CaptureHWMPathAuthorityError,
    CaptureHWMReceiptMode,
    CaptureHWMSnapshot,
    CaptureHWMStaleOwnerError,
    CaptureHWMStore,
    CaptureHWMValidationError,
    CaptureLaneSnapshot,
    CaptureLifecycle,
    CaptureTerminalReason,
    DurabilityProfile,
    platform_durability_profile,
    require_durability_profile,
    require_receipt_mode,
    strong_sync_file_descriptor,
    sync_directory_name_barrier,
)


CANONICAL_SAMPLE_WIDTH_BYTES = 2
CAPTURE_DURABILITY_QUEUE_CAPACITY = 64
CAPTURE_DURABILITY_MAX_QUEUE_CAPACITY = 4096
CAPTURE_DURABILITY_MAX_FRAME_BYTES = 4 * 1024 * 1024
CAPTURE_DURABILITY_STARTUP_TIMEOUT_SECONDS = 10.0
CAPTURE_DURABILITY_CLOSE_TIMEOUT_SECONDS = 10.0

_MAX_SIGNED_63 = (1 << 63) - 1
_MAX_UNSIGNED_64 = (1 << 64) - 1
_READ_BLOCK_BYTES = 1 << 20

# Local indirections keep fault injection scoped to this module.  Production
# callers do not receive these hooks; focused storage tests monkeypatch them.
_open_descriptor = os.open
_close_descriptor = os.close
_read_once = os.read
_write_once = os.write
_seek_descriptor = os.lseek
_truncate_descriptor = os.ftruncate
_descriptor_metadata = os.fstat
_unlink_path = os.unlink
_strong_sync = strong_sync_file_descriptor
_sync_directory = sync_directory_name_barrier
_monotonic_ns = time.monotonic_ns

class CaptureAuthorityBackend(enum.Enum):
    """Storage authority proven by a typed capture receipt."""

    SQLITE_HWM_V1 = "sqlite_hwm_v1"


def resolve_capture_authority_backend(
    environ: Mapping[str, str] | None = None,
) -> CaptureAuthorityBackend:
    """Use the HWM backend, including when retired opt-ins remain configured."""
    return CaptureAuthorityBackend.SQLITE_HWM_V1


# Fixed, content-free telemetry for the exact durability stages. Bucket
# boundaries are deliberately coarse and immutable: the live path retains no
# per-frame samples, identities, paths, hashes, or payload-derived data.
_DURABILITY_STAGE_NAMES = (
    "queue_wait",
    "preflight",
    "pcm_append",
    "pcm_fullfsync",
    "pcm_readback",
    "hwm_cas_readback",
    "hwm_stable_checkpoint",
    "receipt_total",
)
_DURABILITY_FAILURE_STAGES = frozenset(_DURABILITY_STAGE_NAMES[:-1])
_DURABILITY_BUCKET_MS = (
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    20.0,
    24.0,
    32.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1_000.0,
    5_000.0,
    10_000.0,
    float("inf"),
)


@dataclasses.dataclass(frozen=True, slots=True)
class CaptureDurabilityStageMetrics:
    count: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float

    def to_wire(self) -> dict[str, int | float]:
        return {
            "count": self.count,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "max_ms": self.max_ms,
        }


@dataclasses.dataclass(frozen=True, slots=True)
class CaptureDurabilityMetricsSnapshot:
    """Immutable, identity-free copy of bounded capture timing evidence."""

    frame_attempts: int
    stable_receipts: int
    failed_frames: int
    mic_canonical_samples: int
    system_canonical_samples: int
    queue_depth_current: int
    queue_depth_max: int
    queue_rejections: int
    over_20ms_count: int
    failure_stage_counts: tuple[tuple[str, int], ...]
    stages: tuple[tuple[str, CaptureDurabilityStageMetrics], ...]
    receipt_mode: CaptureHWMReceiptMode = (
        CaptureHWMReceiptMode.FULL_COMMIT_MAIN_V1
    )

    def to_wire(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": 1,
            "frame_attempts": self.frame_attempts,
            "stable_receipts": self.stable_receipts,
            "failed_frames": self.failed_frames,
            "canonical_samples_by_source": {
                "mic": self.mic_canonical_samples,
                "system": self.system_canonical_samples,
            },
            "queue_depth_current": self.queue_depth_current,
            "queue_depth_max": self.queue_depth_max,
            "queue_rejections": self.queue_rejections,
            "over_20ms_count": self.over_20ms_count,
            "failure_stage_counts": dict(self.failure_stage_counts),
            "stages": {name: value.to_wire() for name, value in self.stages},
        }
        if self.receipt_mode is not CaptureHWMReceiptMode.FULL_COMMIT_MAIN_V1:
            payload["receipt_mode"] = self.receipt_mode.value
        return payload


@dataclasses.dataclass(slots=True)
class _FixedHistogram:
    counts: list[int] = dataclasses.field(
        default_factory=lambda: [0] * len(_DURABILITY_BUCKET_MS)
    )
    count: int = 0
    max_ms: float = 0.0

    def add_ns(self, duration_ns: int) -> None:
        duration_ms = max(0, int(duration_ns)) / 1_000_000.0
        self.count += 1
        self.max_ms = max(self.max_ms, duration_ms)
        for index, upper in enumerate(_DURABILITY_BUCKET_MS):
            if duration_ms <= upper:
                self.counts[index] += 1
                break

    def _percentile(self, fraction: float) -> float:
        if self.count == 0:
            return 0.0
        rank = max(1, math.ceil(self.count * fraction))
        seen = 0
        for upper, count in zip(_DURABILITY_BUCKET_MS, self.counts):
            seen += count
            if seen >= rank:
                return self.max_ms if math.isinf(upper) else upper
        return self.max_ms

    def snapshot(self) -> CaptureDurabilityStageMetrics:
        return CaptureDurabilityStageMetrics(
            count=self.count,
            p50_ms=self._percentile(0.50),
            p95_ms=self._percentile(0.95),
            p99_ms=self._percentile(0.99),
            max_ms=round(self.max_ms, 6),
        )


@dataclasses.dataclass(slots=True)
class _DurabilityMetricsAccumulator:
    receipt_mode: CaptureHWMReceiptMode = CaptureHWMReceiptMode.FULL_COMMIT_MAIN_V1
    frame_attempts: int = 0
    stable_receipts: int = 0
    failed_frames: int = 0
    canonical_samples_by_source: dict[str, int] = dataclasses.field(
        default_factory=lambda: {"mic": 0, "system": 0}
    )
    queue_depth_current: int = 0
    queue_depth_max: int = 0
    queue_rejections: int = 0
    over_20ms_count: int = 0
    failure_stage_counts: dict[str, int] = dataclasses.field(
        default_factory=lambda: {name: 0 for name in _DURABILITY_FAILURE_STAGES}
    )
    stages: dict[str, _FixedHistogram] = dataclasses.field(
        default_factory=lambda: {
            name: _FixedHistogram() for name in _DURABILITY_STAGE_NAMES
        }
    )

    def snapshot(self) -> CaptureDurabilityMetricsSnapshot:
        return CaptureDurabilityMetricsSnapshot(
            frame_attempts=self.frame_attempts,
            stable_receipts=self.stable_receipts,
            failed_frames=self.failed_frames,
            mic_canonical_samples=self.canonical_samples_by_source["mic"],
            system_canonical_samples=self.canonical_samples_by_source["system"],
            queue_depth_current=self.queue_depth_current,
            queue_depth_max=self.queue_depth_max,
            queue_rejections=self.queue_rejections,
            over_20ms_count=self.over_20ms_count,
            failure_stage_counts=tuple(
                (name, self.failure_stage_counts[name])
                for name in sorted(_DURABILITY_FAILURE_STAGES)
            ),
            stages=tuple(
                (name, self.stages[name].snapshot()) for name in _DURABILITY_STAGE_NAMES
            ),
            receipt_mode=self.receipt_mode,
        )


@dataclasses.dataclass(slots=True)
class _FrameMetricContext:
    admitted_ns: int
    worker_started_ns: int
    current_stage: str = "preflight"
    stage_started_ns: int = 0
    durations_ns: dict[str, int] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        self.stage_started_ns = self.worker_started_ns
        self.durations_ns["queue_wait"] = max(
            0, self.worker_started_ns - self.admitted_ns
        )

    def enter(self, stage: str) -> None:
        now = _monotonic_ns()
        self.durations_ns[self.current_stage] = self.durations_ns.get(
            self.current_stage, 0
        ) + max(0, now - self.stage_started_ns)
        self.current_stage = stage
        self.stage_started_ns = now

    def finish(self) -> None:
        now = _monotonic_ns()
        self.durations_ns[self.current_stage] = self.durations_ns.get(
            self.current_stage, 0
        ) + max(0, now - self.stage_started_ns)
        self.durations_ns["receipt_total"] = max(0, now - self.admitted_ns)

    def finish_failure(self) -> None:
        now = _monotonic_ns()
        self.durations_ns[self.current_stage] = self.durations_ns.get(
            self.current_stage, 0
        ) + max(0, now - self.stage_started_ns)


def _metric_enter_no_throw(context: _FrameMetricContext | None, stage: str) -> None:
    """Advance observational timing without entering the authority outcome."""
    if context is None:
        return
    try:
        context.enter(stage)
    except BaseException:
        pass


def _metric_now_no_throw() -> int:
    try:
        return _monotonic_ns()
    except BaseException:
        return -1


class CaptureDurabilityError(RuntimeError):
    """Base class for coordinator failures."""


class CaptureDurabilityValidationError(CaptureDurabilityError):
    """An intent or exact authority binding was invalid."""


class CaptureDurabilityQueueFull(CaptureDurabilityError):
    """The bounded storage queue had no admission slot."""


class CaptureDurabilityClosed(CaptureDurabilityError):
    """The coordinator no longer accepts commands."""


class CaptureDurabilityLifecycleError(CaptureDurabilityError):
    """A command violated the OPEN -> DRAINING -> SEALED lifecycle."""


class CaptureDurabilityCommitError(CaptureDurabilityError):
    """A known precommit failure was rolled back exactly."""


class CaptureDurabilityRecoveryError(CaptureDurabilityError):
    """Canonical PCM could not be recovered from authenticated authority."""


class CaptureDurabilityTimeout(CaptureDurabilityError):
    """A bounded startup, Stop, or close wait expired."""


class CaptureDurabilityPoisoned(CaptureDurabilityError):
    """Storage authority is ambiguous and must be recovered before reuse."""

    def __init__(self, message: str, *, cause: BaseException) -> None:
        super().__init__(message)
        self.cause = cause


def _plain_int(
    value: Any,
    name: str,
    *,
    minimum: int = 0,
    maximum: int = _MAX_SIGNED_63,
) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise CaptureDurabilityValidationError(f"{name} must be an integer")
    if value < minimum or value > maximum:
        raise CaptureDurabilityValidationError(f"{name} is outside its valid range")
    return value


def _canonical_uuid(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise CaptureDurabilityValidationError(f"{name} must be a UUID string")
    try:
        normalized = str(uuid.UUID(value))
    except (AttributeError, ValueError) as exc:
        raise CaptureDurabilityValidationError(f"{name} is not a valid UUID") from exc
    if normalized != value:
        raise CaptureDurabilityValidationError(f"{name} is not a canonical UUID")
    return normalized


def _source(value: Any) -> str:
    if not isinstance(value, str) or value not in {"mic", "system"}:
        raise CaptureDurabilityValidationError(
            "capture source must be exactly 'mic' or 'system'"
        )
    return value


def _positive_timeout(value: Any, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise CaptureDurabilityValidationError(
            f"{name} must be a positive finite number"
        )
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise CaptureDurabilityValidationError(
            f"{name} must be a positive finite number"
        ) from exc
    if not math.isfinite(converted) or converted <= 0:
        raise CaptureDurabilityValidationError(
            f"{name} must be a positive finite number"
        )
    return converted


@dataclasses.dataclass(frozen=True, slots=True)
class CaptureLaneAdmissionIntent:
    """Publish an empty, pre-frame authority for one lane or new epoch."""

    session_id: str
    recorder_incarnation: str
    source: str
    stream_epoch: int
    lease_incarnation: str

    def __post_init__(self) -> None:
        _canonical_uuid(self.session_id, "session_id")
        _canonical_uuid(self.recorder_incarnation, "recorder_incarnation")
        _source(self.source)
        _plain_int(self.stream_epoch, "stream_epoch", maximum=_MAX_UNSIGNED_64)
        _canonical_uuid(self.lease_incarnation, "lease_incarnation")


@dataclasses.dataclass(frozen=True, slots=True)
class CaptureLaneTerminalIntent:
    """Exact verified EOS/reconciliation observation for one live lane."""

    session_id: str
    recorder_incarnation: str
    source: str
    stream_epoch: int
    lease_incarnation: str
    final_sequence: int | None
    final_helper_wire_sample_end: int
    final_canonical_sample_end: int
    reason: CaptureTerminalReason

    def __post_init__(self) -> None:
        _canonical_uuid(self.session_id, "session_id")
        _canonical_uuid(self.recorder_incarnation, "recorder_incarnation")
        _source(self.source)
        _plain_int(self.stream_epoch, "stream_epoch", maximum=_MAX_UNSIGNED_64)
        _canonical_uuid(self.lease_incarnation, "lease_incarnation")
        if self.final_sequence is not None:
            _plain_int(self.final_sequence, "final_sequence")
        _plain_int(
            self.final_helper_wire_sample_end,
            "final_helper_wire_sample_end",
        )
        _plain_int(
            self.final_canonical_sample_end,
            "final_canonical_sample_end",
        )
        if type(self.reason) is not CaptureTerminalReason:
            raise CaptureDurabilityValidationError("capture terminal reason is invalid")


@dataclasses.dataclass(frozen=True, slots=True)
class CaptureFrameIntent:
    """Immutable exact frame boundary plus its canonical signed-16 PCM."""

    session_id: str
    recorder_incarnation: str
    source: str
    stream_epoch: int
    lease_incarnation: str
    sequence: int
    helper_wire_sample_start: int
    helper_wire_sample_end: int
    canonical_sample_start: int
    canonical_sample_end: int
    canonical_pcm: bytes
    alignment: CaptureAlignment | None = None
    alignment_unavailable: bool = False

    def __post_init__(self) -> None:
        _canonical_uuid(self.session_id, "session_id")
        _canonical_uuid(self.recorder_incarnation, "recorder_incarnation")
        _source(self.source)
        _plain_int(self.stream_epoch, "stream_epoch", maximum=_MAX_UNSIGNED_64)
        _canonical_uuid(self.lease_incarnation, "lease_incarnation")
        if self.alignment is not None and type(self.alignment) is not CaptureAlignment:
            raise CaptureDurabilityValidationError("capture alignment is invalid")
        if type(self.alignment_unavailable) is not bool or (
            self.alignment_unavailable and self.alignment is not None
        ):
            raise CaptureDurabilityValidationError("capture alignment availability is invalid")
        _plain_int(self.sequence, "sequence")
        wire_start = _plain_int(
            self.helper_wire_sample_start, "helper_wire_sample_start"
        )
        wire_end = _plain_int(self.helper_wire_sample_end, "helper_wire_sample_end")
        canonical_start = _plain_int(
            self.canonical_sample_start,
            "canonical_sample_start",
            maximum=_MAX_SIGNED_63 // CANONICAL_SAMPLE_WIDTH_BYTES,
        )
        canonical_end = _plain_int(
            self.canonical_sample_end,
            "canonical_sample_end",
            maximum=_MAX_SIGNED_63 // CANONICAL_SAMPLE_WIDTH_BYTES,
        )
        if wire_end <= wire_start:
            raise CaptureDurabilityValidationError(
                "helper wire frame must advance its exact sample bound"
            )
        if canonical_end <= canonical_start:
            raise CaptureDurabilityValidationError(
                "canonical frame must advance its exact sample bound"
            )
        if type(self.canonical_pcm) is not bytes:
            raise CaptureDurabilityValidationError(
                "canonical_pcm must be immutable bytes"
            )
        if len(self.canonical_pcm) > CAPTURE_DURABILITY_MAX_FRAME_BYTES:
            raise CaptureDurabilityValidationError(
                "canonical PCM frame exceeds the bounded byte limit"
            )
        expected_bytes = (
            canonical_end - canonical_start
        ) * CANONICAL_SAMPLE_WIDTH_BYTES
        if len(self.canonical_pcm) != expected_bytes:
            raise CaptureDurabilityValidationError(
                "canonical PCM length does not match its exact sample bounds"
            )


@dataclasses.dataclass(frozen=True, slots=True)
class CaptureLifecycleIntent:
    """Identity-bound DRAINING or SEALED barrier; worker owns generation."""

    session_id: str
    recorder_incarnation: str
    target: CaptureLifecycle

    def __post_init__(self) -> None:
        _canonical_uuid(self.session_id, "session_id")
        _canonical_uuid(self.recorder_incarnation, "recorder_incarnation")
        if type(self.target) is not CaptureLifecycle or self.target not in {
            CaptureLifecycle.DRAINING,
            CaptureLifecycle.SEALED,
        }:
            raise CaptureDurabilityValidationError(
                "lifecycle intent target must be DRAINING or SEALED"
            )


@dataclasses.dataclass(frozen=True, slots=True)
class CaptureLaneAdmissionReceipt:
    session_id: str
    recorder_incarnation: str
    generation: int
    source: str
    stream_epoch: int
    lease_incarnation: str
    canonical_sample_end: int
    canonical_prefix_sha256: str
    snapshot_sha256: str
    snapshot: CaptureHWMSnapshot = dataclasses.field(repr=False)
    durability_profile: DurabilityProfile
    power_loss_contract: bool
    receipt_mode: CaptureHWMReceiptMode = CaptureHWMReceiptMode.FULL_COMMIT_MAIN_V1
    authority_backend: CaptureAuthorityBackend = CaptureAuthorityBackend.SQLITE_HWM_V1


@dataclasses.dataclass(frozen=True, slots=True)
class CaptureLaneTerminalReceipt:
    session_id: str
    recorder_incarnation: str
    generation: int
    source: str
    stream_epoch: int
    lease_incarnation: str
    final_sequence: int | None
    final_helper_wire_sample_end: int
    final_canonical_sample_end: int
    terminal_evidence_sha256: str
    durability_profile: DurabilityProfile
    power_loss_contract: bool
    receipt_mode: CaptureHWMReceiptMode = CaptureHWMReceiptMode.FULL_COMMIT_MAIN_V1
    authority_backend: CaptureAuthorityBackend = CaptureAuthorityBackend.SQLITE_HWM_V1


@dataclasses.dataclass(frozen=True, slots=True)
class StableCaptureReceipt:
    """Internal receipt emitted after its named authority's exact readback."""

    session_id: str
    recorder_incarnation: str
    generation: int
    source: str
    stream_epoch: int
    lease_incarnation: str
    sequence: int
    helper_wire_sample_start: int
    helper_wire_sample_end: int
    canonical_sample_start: int
    canonical_sample_end: int
    canonical_byte_end: int
    canonical_prefix_sha256: str
    snapshot_sha256: str
    durability_profile: DurabilityProfile
    power_loss_contract: bool
    receipt_mode: CaptureHWMReceiptMode = CaptureHWMReceiptMode.FULL_COMMIT_MAIN_V1
    authority_backend: CaptureAuthorityBackend = CaptureAuthorityBackend.SQLITE_HWM_V1


@dataclasses.dataclass(frozen=True, slots=True)
class CaptureLifecycleReceipt:
    session_id: str
    recorder_incarnation: str
    generation: int
    lifecycle: CaptureLifecycle
    snapshot_sha256: str
    durability_profile: DurabilityProfile
    power_loss_contract: bool
    receipt_mode: CaptureHWMReceiptMode = CaptureHWMReceiptMode.FULL_COMMIT_MAIN_V1
    authority_backend: CaptureAuthorityBackend = CaptureAuthorityBackend.SQLITE_HWM_V1


_T = TypeVar("_T")


class NonCancellingFuture(concurrent.futures.Future[_T], Generic[_T]):
    """A Future whose wait may be abandoned but whose command never is."""

    def cancel(self) -> bool:
        return False


@dataclasses.dataclass(frozen=True, slots=True)
class _AdmissionCommand:
    intent: CaptureLaneAdmissionIntent
    future: NonCancellingFuture[CaptureLaneAdmissionReceipt]


@dataclasses.dataclass(frozen=True, slots=True)
class _TerminalCommand:
    intent: CaptureLaneTerminalIntent
    future: NonCancellingFuture[CaptureLaneTerminalReceipt]


@dataclasses.dataclass(frozen=True, slots=True)
class _FrameCommand:
    intent: CaptureFrameIntent
    future: NonCancellingFuture[StableCaptureReceipt]
    admitted_ns: int
    journaled: bool = False
    journal_future: Any = None


@dataclasses.dataclass(frozen=True, slots=True)
class _BatchCommand:
    intents: tuple[CaptureFrameIntent, ...]
    future: NonCancellingFuture[tuple[StableCaptureReceipt, ...]]
    admitted_ns: int


@dataclasses.dataclass(frozen=True, slots=True)
class _LifecycleCommand:
    intent: CaptureLifecycleIntent
    future: NonCancellingFuture[CaptureLifecycleReceipt]


@dataclasses.dataclass(frozen=True, slots=True)
class _StopCommand:
    session_id: str
    recorder_incarnation: str
    future: NonCancellingFuture[CaptureLifecycleReceipt]


@dataclasses.dataclass(frozen=True, slots=True)
class _ReadCommand:
    future: NonCancellingFuture[CaptureHWMSnapshot]


@dataclasses.dataclass(frozen=True, slots=True)
class _CloseCommand:
    future: NonCancellingFuture[None]


_Command = (
    _AdmissionCommand
    | _TerminalCommand
    | _FrameCommand
    | _BatchCommand
    | _LifecycleCommand
    | _StopCommand
    | _ReadCommand
    | _CloseCommand
)


@dataclasses.dataclass(slots=True)
class _LaneOwner:
    descriptor: int
    path: Path
    digest: Any
    # A cumulative digest is exact only while the inode's prior bytes remain
    # unchanged.  Keep the non-atime metadata generation observed at the last
    # verified boundary so an in-place, same-length write cannot hide behind
    # otherwise-stable path/inode/length authority.
    change_token: tuple[int, ...] | None


class _OpenMode(enum.Enum):
    CREATE = enum.auto()
    RECOVER = enum.auto()


class _PoisonSignal(Exception):
    def __init__(self, message: str, cause: BaseException) -> None:
        super().__init__(message)
        self.message = message
        self.cause = cause


def _lane(snapshot: CaptureHWMSnapshot, source: str) -> CaptureLaneSnapshot:
    return snapshot.mic if source == "mic" else snapshot.system


def _replace_lane(
    snapshot: CaptureHWMSnapshot,
    source: str,
    lane: CaptureLaneSnapshot,
) -> CaptureHWMSnapshot:
    if source == "mic":
        return dataclasses.replace(snapshot, mic=lane)
    return dataclasses.replace(snapshot, system=lane)


def _regular_descriptor_metadata(descriptor: int, *, context: str) -> os.stat_result:
    try:
        metadata = _descriptor_metadata(descriptor)
    except (OSError, TypeError, ValueError) as exc:
        raise CaptureDurabilityRecoveryError(
            f"{context} descriptor metadata is unavailable"
        ) from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise CaptureDurabilityRecoveryError(
            f"{context} descriptor is not a regular file"
        )
    if metadata.st_nlink != 1:
        raise CaptureDurabilityRecoveryError(
            f"{context} descriptor must have exactly one filesystem link"
        )
    return metadata


def _descriptor_change_token(metadata: os.stat_result) -> tuple[int, ...]:
    """Return the portable non-atime identity of one verified inode state."""
    return (
        int(metadata.st_dev),
        int(metadata.st_ino),
        int(metadata.st_size),
        int(metadata.st_mode),
        int(metadata.st_uid),
        int(metadata.st_gid),
        int(metadata.st_mtime_ns),
        int(metadata.st_ctime_ns),
        int(getattr(metadata, "st_flags", 0)),
        int(getattr(metadata, "st_gen", 0)),
    )


def _verify_descriptor_unchanged(
    owner: _LaneOwner,
    metadata: os.stat_result,
    *,
    context: str,
) -> None:
    expected = owner.change_token
    if expected is None or _descriptor_change_token(metadata) != expected:
        raise CaptureDurabilityRecoveryError(
            f"{context} changed outside its capture owner"
        )


def _verify_descriptor_path(owner: _LaneOwner, *, context: str) -> os.stat_result:
    metadata = _regular_descriptor_metadata(owner.descriptor, context=context)
    try:
        path_metadata = owner.path.lstat()
    except (OSError, TypeError, ValueError) as exc:
        raise CaptureDurabilityRecoveryError(
            f"{context} path identity is unavailable"
        ) from exc
    if (
        owner.path.is_symlink()
        or not stat.S_ISREG(path_metadata.st_mode)
        or path_metadata.st_nlink != 1
        or path_metadata.st_dev != metadata.st_dev
        or path_metadata.st_ino != metadata.st_ino
    ):
        raise CaptureDurabilityRecoveryError(
            f"{context} path no longer names its owned descriptor"
        )
    return metadata


def _descriptor_directory_path(
    descriptor: int,
    identity: tuple[int, int],
) -> Path:
    """Return a traversable name for an already-open directory inode."""
    if os.name == "nt":  # no /dev/fd; the descriptor pins this exact name
        return os.directory_path(descriptor)
    candidates = (
        Path("/dev/fd") / str(descriptor),
        Path("/proc/self/fd") / str(descriptor),
        Path("/.vol") / str(identity[0]) / str(identity[1]),
    )
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_DIRECTORY", 0)
    for candidate in candidates:
        probe = -1
        try:
            # A bare fdescfs node can stat as a directory but still refuse
            # child traversal on macOS. Opening `candidate/.` proves the exact
            # traversal SQLite and the PCM workers require.
            probe = os.open(candidate / ".", flags)
            metadata = os.fstat(probe)
        except (OSError, TypeError, ValueError):
            continue
        finally:
            if probe >= 0:
                os.close(probe)
        if (
            stat.S_ISDIR(metadata.st_mode)
            and (int(metadata.st_dev), int(metadata.st_ino)) == identity
        ):
            return candidate
    raise CaptureDurabilityValidationError(
        "capture session directory has no descriptor-backed authority path"
    )


def _open_session_directory_anchor(
    directory: Path,
) -> tuple[int, tuple[int, int], Path]:
    """Open and retain the exact session root before any child pathname use."""
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_DIRECTORY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(directory, flags)
    except (OSError, TypeError, ValueError) as exc:
        raise CaptureDurabilityValidationError(
            "capture session directory could not be anchored"
        ) from exc
    try:
        opened = os.fstat(descriptor)
        pathname = directory.lstat()
        identity = (int(opened.st_dev), int(opened.st_ino))
        if (
            not stat.S_ISDIR(opened.st_mode)
            or opened.st_nlink <= 0
            or stat.S_ISLNK(pathname.st_mode)
            or not stat.S_ISDIR(pathname.st_mode)
            or (int(pathname.st_dev), int(pathname.st_ino)) != identity
        ):
            raise CaptureDurabilityValidationError(
                "capture session directory lost authority while opening"
            )
        authority_path = _descriptor_directory_path(descriptor, identity)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor, identity, authority_path


def _hash_descriptor_prefix(descriptor: int, byte_end: int) -> Any:
    """Hash exactly ``[0, byte_end)`` and leave the offset at ``byte_end``."""
    digest = hashlib.sha256()
    try:
        observed = _seek_descriptor(descriptor, 0, os.SEEK_SET)
        if observed != 0:
            raise OSError("canonical descriptor did not seek to zero")
        remaining = byte_end
        while remaining:
            block = _read_once(descriptor, min(remaining, _READ_BLOCK_BYTES))
            if not block:
                raise OSError("canonical descriptor ended inside its HWM")
            if len(block) > remaining:
                raise OSError("canonical descriptor read crossed its HWM")
            digest.update(block)
            remaining -= len(block)
        observed = _seek_descriptor(descriptor, byte_end, os.SEEK_SET)
        if observed != byte_end:
            raise OSError("canonical descriptor did not seek to its HWM")
    except (OSError, TypeError, ValueError) as exc:
        raise CaptureDurabilityRecoveryError(
            "canonical PCM prefix could not be hashed exactly"
        ) from exc
    return digest


def _hash_descriptor_range(descriptor: int, byte_start: int, byte_count: int) -> Any:
    """Hash one already-bounded frame range and leave the cursor at its end."""
    digest = hashlib.sha256()
    try:
        observed = _seek_descriptor(descriptor, byte_start, os.SEEK_SET)
        if observed != byte_start:
            raise OSError("canonical descriptor did not seek to frame start")
        remaining = byte_count
        while remaining:
            block = _read_once(descriptor, min(remaining, _READ_BLOCK_BYTES))
            if not block:
                raise OSError("canonical descriptor ended inside its frame")
            if len(block) > remaining:
                raise OSError("canonical descriptor read crossed its frame")
            digest.update(block)
            remaining -= len(block)
        observed = _seek_descriptor(descriptor, byte_start + byte_count, os.SEEK_SET)
        if observed != byte_start + byte_count:
            raise OSError("canonical descriptor did not seek to frame end")
    except (OSError, TypeError, ValueError) as exc:
        raise CaptureDurabilityRecoveryError(
            "canonical PCM frame could not be read back exactly"
        ) from exc
    return digest


def _write_all(descriptor: int, payload: bytes) -> None:
    view = memoryview(payload)
    offset = 0
    while offset < len(view):
        try:
            written = _write_once(descriptor, view[offset:])
        except OSError as exc:
            if exc.errno == errno.EINTR:
                continue
            raise
        if not isinstance(written, int) or isinstance(written, bool) or written <= 0:
            raise OSError("canonical PCM write made no forward progress")
        if written > len(view) - offset:
            raise OSError("canonical PCM write reported an impossible length")
        offset += written


def _hwm_connection_indeterminate(store: CaptureHWMStore) -> bool:
    """Read the frozen store's fail-closed bit after a typed CAS failure.

    Wave 1A deliberately makes an owner connection unusable if SQLite
    rollback itself fails.  Its public exception remains the validation/stale
    exception that triggered rollback, so Wave 1B1 must also honor this bit
    before classifying that exception as a known precommit failure.
    """
    return bool(getattr(store, "_indeterminate", False))


class CaptureDurabilityCoordinator:
    """Bounded FIFO coordinator whose worker solely owns PCM and SQLite."""

    def __init__(
        self,
        session_directory: str | os.PathLike[str],
        *,
        session_id: str,
        recorder_incarnation: str,
        durability_profile: DurabilityProfile,
        receipt_mode: CaptureHWMReceiptMode,
        queue_capacity: int,
        startup_timeout: float,
        mode: _OpenMode,
        _fault_injector: Callable[[str, object], None] | None,
        _cas_fault_injector: Callable[[str, object], None] | None,
        _checkpoint_fault_injector: Callable[[str, object], None] | None,
    ) -> None:
        session_display_directory = self._validated_directory(session_directory)
        self._session_id = _canonical_uuid(session_id, "session_id")
        self._recorder_incarnation = _canonical_uuid(
            recorder_incarnation, "recorder_incarnation"
        )
        if type(durability_profile) is not DurabilityProfile:
            raise CaptureDurabilityValidationError(
                "durability_profile must be a DurabilityProfile"
            )
        # Fail unsupported hosts before returning an object or starting a
        # thread.  The HWM store repeats the check on its owner thread.
        require_durability_profile(durability_profile)
        self._durability_profile = durability_profile
        self._receipt_mode = require_receipt_mode(receipt_mode, durability_profile)
        self._queue_capacity = _plain_int(
            queue_capacity,
            "queue_capacity",
            minimum=1,
            maximum=CAPTURE_DURABILITY_MAX_QUEUE_CAPACITY,
        )
        startup_timeout = _positive_timeout(startup_timeout, "startup_timeout")
        for name, injector in (
            ("_fault_injector", _fault_injector),
            ("_cas_fault_injector", _cas_fault_injector),
            ("_checkpoint_fault_injector", _checkpoint_fault_injector),
        ):
            if injector is not None and not callable(injector):
                raise CaptureDurabilityValidationError(f"{name} must be callable")
        self._fault_injector = _fault_injector
        self._cas_fault_injector = _cas_fault_injector
        self._checkpoint_fault_injector = _checkpoint_fault_injector
        self._mode = mode
        # Normal work is capped at ``queue_capacity``. Two additional slots
        # are reserved for the one Stop barrier and the one close command so
        # control cannot be starved by a saturated producer queue.
        self._commands: queue.Queue[_Command] = queue.Queue(
            maxsize=self._queue_capacity + 2
        )
        self._state_lock = threading.Lock()
        self._metrics = _DurabilityMetricsAccumulator(receipt_mode=self._receipt_mode)
        self._close_enqueue_lock = threading.Lock()
        self._startup_abandoned = threading.Event()
        self._terminated = threading.Event()
        self._ready: concurrent.futures.Future[CaptureHWMSnapshot] = (
            concurrent.futures.Future()
        )
        self._pcm_journal = None
        self._journal_epoch_active = False
        self._issued_journal_receipts = collections.OrderedDict()
        self._worker_thread_id: int | None = None
        self._last_snapshot: CaptureHWMSnapshot | None = None
        self._poison: CaptureDurabilityPoisoned | None = None
        self._fatal_error: BaseException | None = None
        self._frames_open = True
        self._normal_pending = 0
        self._drain_submitted = False
        self._seal_submitted = False
        self._closing = False
        self._close_command: _CloseCommand | None = None
        self._close_enqueued = False
        self._stop_command: _StopCommand | None = None
        self._recovery_seal_command: _LifecycleCommand | None = None
        (
            self._session_directory_descriptor,
            self._session_directory_identity,
            self._session_directory,
        ) = _open_session_directory_anchor(session_display_directory)
        self._session_display_directory = session_display_directory
        self._thread = threading.Thread(
            target=self._worker_main,
            name=f"capture-durability-{self._session_id[:8]}",
            # Accepted authority must not silently disappear merely because
            # the caller abandoned its waiter.  ``close`` still bounds what
            # its caller waits and reports an explicit timeout.
            daemon=False,
        )
        try:
            self._thread.start()
        except BaseException:
            os.close(self._session_directory_descriptor)
            self._session_directory_descriptor = -1
            raise
        try:
            snapshot = self._ready.result(timeout=startup_timeout)
        except concurrent.futures.TimeoutError as exc:
            self._startup_abandoned.set()
            with self._state_lock:
                self._closing = True
            raise CaptureDurabilityTimeout(
                "capture durability worker startup timed out"
            ) from exc
        except BaseException:
            self._thread.join(timeout=startup_timeout)
            raise
        self._publish_snapshot(snapshot)

    @staticmethod
    def _validated_directory(value: str | os.PathLike[str]) -> Path:
        try:
            directory = Path(value).absolute()
            metadata = directory.lstat()
        except (OSError, TypeError, ValueError) as exc:
            raise CaptureDurabilityValidationError(
                "capture session directory is unavailable"
            ) from exc
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            raise CaptureDurabilityValidationError(
                "capture session directory must be a non-symlink directory"
            )
        return directory

    def _verify_session_directory_authority(self) -> None:
        """Prove both the public name and descriptor-backed path still agree."""
        probe = -1
        try:
            opened = os.fstat(self._session_directory_descriptor)
            pathname = self._session_display_directory.lstat()
            probe_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            probe_flags |= getattr(os, "O_DIRECTORY", 0)
            probe = os.open(self._session_directory / ".", probe_flags)
            traversed = os.fstat(probe)
        except (OSError, TypeError, ValueError) as exc:
            raise CaptureDurabilityRecoveryError(
                "capture session directory authority is unavailable"
            ) from exc
        finally:
            if probe >= 0:
                os.close(probe)
        identity = self._session_directory_identity
        if (
            not stat.S_ISDIR(opened.st_mode)
            or opened.st_nlink <= 0
            or stat.S_ISLNK(pathname.st_mode)
            or not stat.S_ISDIR(pathname.st_mode)
            or (int(opened.st_dev), int(opened.st_ino)) != identity
            or (int(pathname.st_dev), int(pathname.st_ino)) != identity
            or (int(traversed.st_dev), int(traversed.st_ino)) != identity
        ):
            raise CaptureDurabilityRecoveryError(
                "capture session directory lost exact pathname authority"
            )

    @classmethod
    def create(
        cls,
        session_directory: str | os.PathLike[str],
        *,
        session_id: str,
        recorder_incarnation: str,
        durability_profile: DurabilityProfile | None = None,
        receipt_mode: CaptureHWMReceiptMode = (
            CaptureHWMReceiptMode.FULL_COMMIT_MAIN_V1
        ),
        queue_capacity: int = CAPTURE_DURABILITY_QUEUE_CAPACITY,
        startup_timeout: float = CAPTURE_DURABILITY_STARTUP_TIMEOUT_SECONDS,
        _fault_injector: Callable[[str, object], None] | None = None,
        _cas_fault_injector: Callable[[str, object], None] | None = None,
        _checkpoint_fault_injector: Callable[[str, object], None] | None = None,
    ) -> "CaptureDurabilityCoordinator":
        if durability_profile is None:
            durability_profile = platform_durability_profile()
        return cls(
            session_directory,
            session_id=session_id,
            recorder_incarnation=recorder_incarnation,
            durability_profile=durability_profile,
            receipt_mode=receipt_mode,
            queue_capacity=queue_capacity,
            startup_timeout=startup_timeout,
            mode=_OpenMode.CREATE,
            _fault_injector=_fault_injector,
            _cas_fault_injector=_cas_fault_injector,
            _checkpoint_fault_injector=_checkpoint_fault_injector,
        )

    @classmethod
    def recover(
        cls,
        session_directory: str | os.PathLike[str],
        *,
        session_id: str,
        recorder_incarnation: str,
        durability_profile: DurabilityProfile | None = None,
        receipt_mode: CaptureHWMReceiptMode = (
            CaptureHWMReceiptMode.FULL_COMMIT_MAIN_V1
        ),
        queue_capacity: int = CAPTURE_DURABILITY_QUEUE_CAPACITY,
        startup_timeout: float = CAPTURE_DURABILITY_STARTUP_TIMEOUT_SECONDS,
        _fault_injector: Callable[[str, object], None] | None = None,
        _cas_fault_injector: Callable[[str, object], None] | None = None,
        _checkpoint_fault_injector: Callable[[str, object], None] | None = None,
    ) -> "CaptureDurabilityCoordinator":
        if durability_profile is None:
            durability_profile = platform_durability_profile()
        return cls(
            session_directory,
            session_id=session_id,
            recorder_incarnation=recorder_incarnation,
            durability_profile=durability_profile,
            receipt_mode=receipt_mode,
            queue_capacity=queue_capacity,
            startup_timeout=startup_timeout,
            mode=_OpenMode.RECOVER,
            _fault_injector=_fault_injector,
            _cas_fault_injector=_cas_fault_injector,
            _checkpoint_fault_injector=_checkpoint_fault_injector,
        )

    @classmethod
    def reopen(
        cls,
        session_directory: str | os.PathLike[str],
        **kwargs: Any,
    ) -> "CaptureDurabilityCoordinator":
        return cls.recover(session_directory, **kwargs)

    @property
    def worker_thread_id(self) -> int:
        worker_thread_id = self._worker_thread_id
        if worker_thread_id is None:
            raise CaptureDurabilityClosed("capture durability worker did not start")
        return worker_thread_id

    @property
    def queue_capacity(self) -> int:
        return self._queue_capacity

    @property
    def receipt_mode(self) -> CaptureHWMReceiptMode:
        return self._receipt_mode

    @property
    def authority_backend(self) -> CaptureAuthorityBackend:
        return CaptureAuthorityBackend.SQLITE_HWM_V1

    @property
    def durability_profile(self) -> DurabilityProfile:
        return self._durability_profile

    @property
    def pending_command_count(self) -> int:
        return self._commands.qsize()

    @property
    def external_stable_capability_admitted(self) -> bool:
        """Wave 1B1 remains disconnected from protocol capability admission."""
        return False

    @property
    def is_poisoned(self) -> bool:
        with self._state_lock:
            return self._poison is not None

    @property
    def last_snapshot(self) -> CaptureHWMSnapshot:
        with self._state_lock:
            snapshot = self._last_snapshot
        if snapshot is None:
            raise CaptureDurabilityClosed("capture durability snapshot is unavailable")
        return snapshot

    def metrics_snapshot(self) -> CaptureDurabilityMetricsSnapshot:
        """Return a bounded copy without queueing work or touching storage."""
        with self._state_lock:
            return self._metrics.snapshot()

    def _publish_snapshot(self, snapshot: CaptureHWMSnapshot) -> None:
        with self._state_lock:
            self._last_snapshot = snapshot
            if snapshot.lifecycle is not CaptureLifecycle.OPEN:
                self._frames_open = False
                self._drain_submitted = True
            if snapshot.lifecycle is CaptureLifecycle.SEALED:
                self._seal_submitted = True

    def _check_enqueue_locked(self, *, needs_open: bool) -> None:
        if self._poison is not None:
            raise self._poison
        if self._closing or self._terminated.is_set():
            raise CaptureDurabilityClosed("capture durability coordinator is closed")
        if needs_open and not self._frames_open:
            raise CaptureDurabilityLifecycleError(
                "new capture work is closed after the DRAINING barrier"
            )

    def _put_normal_nowait_locked(self, command: _Command) -> None:
        if self._normal_pending >= self._queue_capacity:
            raise CaptureDurabilityQueueFull("capture durability command queue is full")
        try:
            self._commands.put_nowait(command)
        except queue.Full as exc:
            raise CaptureDurabilityQueueFull(
                "capture durability command queue is full"
            ) from exc
        self._normal_pending += 1

    def admit_lane(
        self,
        intent: CaptureLaneAdmissionIntent,
    ) -> NonCancellingFuture[CaptureLaneAdmissionReceipt]:
        if type(intent) is not CaptureLaneAdmissionIntent:
            raise CaptureDurabilityValidationError(
                "lane admission requires CaptureLaneAdmissionIntent"
            )
        future: NonCancellingFuture[CaptureLaneAdmissionReceipt] = NonCancellingFuture()
        command = _AdmissionCommand(intent, future)
        with self._state_lock:
            self._check_enqueue_locked(needs_open=True)
            self._put_normal_nowait_locked(command)
        return future

    def mark_lane_terminal(
        self,
        intent: CaptureLaneTerminalIntent,
    ) -> NonCancellingFuture[CaptureLaneTerminalReceipt]:
        if type(intent) is not CaptureLaneTerminalIntent:
            raise CaptureDurabilityValidationError(
                "terminal publication requires CaptureLaneTerminalIntent"
            )
        future: NonCancellingFuture[CaptureLaneTerminalReceipt] = NonCancellingFuture()
        command = _TerminalCommand(intent, future)
        with self._state_lock:
            self._check_enqueue_locked(needs_open=True)
            self._put_normal_nowait_locked(command)
        return future

    def commit_frame(
        self,
        intent: CaptureFrameIntent,
        *, _journaled: bool = False,
    ) -> NonCancellingFuture[StableCaptureReceipt]:
        if type(intent) is not CaptureFrameIntent:
            raise CaptureDurabilityValidationError(
                "frame commit requires CaptureFrameIntent"
            )
        future: NonCancellingFuture[StableCaptureReceipt] = NonCancellingFuture()
        with self._state_lock:
            self._check_enqueue_locked(needs_open=True)
            journal_future = None
            if _journaled and self._normal_pending >= self._queue_capacity:
                raise CaptureDurabilityQueueFull("capture durability queue is full")
            if _journaled:
                if intent.session_id != self._session_id or intent.recorder_incarnation != self._recorder_incarnation:
                    raise CaptureDurabilityValidationError("PCM journal frame owner mismatch")
                if self._pcm_journal is None:
                    from capture_pcm_journal import PcmJournal
                    self._pcm_journal = PcmJournal(self._session_directory_descriptor,
                        self._session_id, self._recorder_incarnation)
                journal_future = self._pcm_journal.submit(intent)
            command = _FrameCommand(intent, future, _metric_now_no_throw(), _journaled, journal_future)
            try:
                self._put_normal_nowait_locked(command)
            except CaptureDurabilityQueueFull:
                try:
                    self._metrics.queue_rejections += 1
                except BaseException:
                    pass
                raise
            try:
                self._metrics.frame_attempts += 1
                self._metrics.queue_depth_current += 1
                self._metrics.queue_depth_max = max(
                    self._metrics.queue_depth_max,
                    self._metrics.queue_depth_current,
                )
            except BaseException:
                pass
        return future

    def commit_grouped_frame(self, intent):
        """Normal capture admission; completion remains a durable receipt."""
        if self._mode is _OpenMode.RECOVER:
            raise CaptureDurabilityLifecycleError("recovered PCM journal is replay-only")
        return self.commit_frame(intent, _journaled=True)

    @staticmethod
    def _receipt_key(receipt):
        return receipt.source, receipt.stream_epoch, receipt.sequence

    def journal_receipt_committed(self, receipt):
        with self._state_lock:
            return self._issued_journal_receipts.get(self._receipt_key(receipt)) == receipt

    @property
    def requires_journal_receipt(self):
        return self._pcm_journal is not None

    def release_journal_receipt(self, receipt):
        with self._state_lock:
            self._issued_journal_receipts.pop(self._receipt_key(receipt), None)

    @property
    def audio_journal_sync_count(self):
        return 0 if self._pcm_journal is None else self._pcm_journal.sync_count

    def commit_frame_batch(
        self,
        intents: tuple[CaptureFrameIntent, ...],
    ) -> NonCancellingFuture[tuple[StableCaptureReceipt, ...]]:
        """Atomically commit one frame per capture lane under one HWM CAS.

        The deliberately narrow first version accepts at most one mic and one
        system frame.  Same-lane batching would need intermediate per-frame
        authority and is therefore rejected rather than silently weakened.
        """
        if type(intents) is not tuple or not 1 <= len(intents) <= 2:
            raise CaptureDurabilityValidationError(
                "frame batch must be an exact tuple containing one or two frames"
            )
        if any(type(intent) is not CaptureFrameIntent for intent in intents):
            raise CaptureDurabilityValidationError(
                "frame batch requires exact CaptureFrameIntent members"
            )
        if len({intent.source for intent in intents}) != len(intents):
            raise CaptureDurabilityValidationError(
                "frame batch permits at most one frame per capture lane"
            )
        if len({intent.session_id for intent in intents}) != 1 or len(
            {intent.recorder_incarnation for intent in intents}
        ) != 1:
            raise CaptureDurabilityValidationError(
                "frame batch members must share exact session authority"
            )
        future: NonCancellingFuture[tuple[StableCaptureReceipt, ...]] = (
            NonCancellingFuture()
        )
        command = _BatchCommand(intents, future, _metric_now_no_throw())
        with self._state_lock:
            self._check_enqueue_locked(needs_open=True)
            try:
                self._put_normal_nowait_locked(command)
            except CaptureDurabilityQueueFull:
                try:
                    self._metrics.queue_rejections += 1
                except BaseException:
                    pass
                raise
            try:
                self._metrics.frame_attempts += len(intents)
                self._metrics.queue_depth_current += 1
                self._metrics.queue_depth_max = max(
                    self._metrics.queue_depth_max,
                    self._metrics.queue_depth_current,
                )
            except BaseException:
                pass
        return future

    def commit_batch(
        self,
        intents: tuple[CaptureFrameIntent, ...],
    ) -> NonCancellingFuture[tuple[StableCaptureReceipt, ...]]:
        """Compatibility alias for the explicit frame-batch API."""
        return self.commit_frame_batch(intents)

    def read_snapshot(self) -> NonCancellingFuture[CaptureHWMSnapshot]:
        future: NonCancellingFuture[CaptureHWMSnapshot] = NonCancellingFuture()
        command = _ReadCommand(future)
        with self._state_lock:
            self._check_enqueue_locked(needs_open=False)
            self._put_normal_nowait_locked(command)
        return future

    def stop(
        self,
        *,
        session_id: str,
        recorder_incarnation: str,
        timeout: float = CAPTURE_DURABILITY_CLOSE_TIMEOUT_SECONDS,
    ) -> CaptureLifecycleReceipt:
        """Join one FIFO worker-owned OPEN -> DRAINING -> SEALED command.

        The first caller closes normal admission and occupies the reserved
        control slot. A timed-out waiter never creates a second barrier: a
        retry rejoins the original non-cancelling future.
        """
        timeout = _positive_timeout(timeout, "timeout")
        session_id = _canonical_uuid(session_id, "session_id")
        recorder_incarnation = _canonical_uuid(
            recorder_incarnation, "recorder_incarnation"
        )
        with self._state_lock:
            self._check_enqueue_locked(needs_open=False)
            if (
                session_id != self._session_id
                or recorder_incarnation != self._recorder_incarnation
            ):
                raise CaptureDurabilityValidationError(
                    "capture Stop identity does not match exact authority"
                )
            command = self._stop_command
            if command is None:
                if not self._frames_open or self._drain_submitted:
                    raise CaptureDurabilityLifecycleError(
                        "capture Stop requires OPEN authority"
                    )
                command = _StopCommand(
                    session_id=session_id,
                    recorder_incarnation=recorder_incarnation,
                    future=NonCancellingFuture(),
                )
                # This put cannot be starved by normal work: the queue owns a
                # dedicated Stop reserve and only one Stop command may exist.
                try:
                    self._commands.put_nowait(command)
                except queue.Full as exc:  # invariant breach, fail closed
                    raise CaptureDurabilityQueueFull(
                        "capture Stop reserved queue slot is unavailable"
                    ) from exc
                self._stop_command = command
                self._frames_open = False
                self._drain_submitted = True
        try:
            return command.future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            raise CaptureDurabilityTimeout(
                "capture Stop durability barrier timed out"
            ) from exc

    def seal_recovered_draining(
        self,
        *,
        session_id: str,
        recorder_incarnation: str,
        timeout: float = CAPTURE_DURABILITY_CLOSE_TIMEOUT_SECONDS,
    ) -> CaptureLifecycleReceipt:
        """Finish only a crash-recovered durable DRAINING boundary.

        Live callers must use :meth:`stop`, whose single FIFO command owns
        OPEN -> DRAINING -> SEALED.  Startup recovery can instead observe a
        DRAINING row left by a process death after the first lifecycle CAS.
        This narrow method validates that exact recovery-only state and
        publishes only its missing SEALED successor; it never reopens frame
        admission or synthesizes an OPEN transition.
        """
        timeout = _positive_timeout(timeout, "timeout")
        session_id = _canonical_uuid(session_id, "session_id")
        recorder_incarnation = _canonical_uuid(
            recorder_incarnation, "recorder_incarnation"
        )
        with self._state_lock:
            self._check_enqueue_locked(needs_open=False)
            snapshot = self._last_snapshot
            if self._mode is not _OpenMode.RECOVER:
                raise CaptureDurabilityLifecycleError(
                    "DRAINING seal is restricted to startup recovery"
                )
            command = self._recovery_seal_command
            if command is None:
                if (
                    snapshot is None
                    or snapshot.lifecycle is not CaptureLifecycle.DRAINING
                    or snapshot.session_id != session_id
                    or snapshot.recorder_incarnation != recorder_incarnation
                ):
                    raise CaptureDurabilityLifecycleError(
                        "recovered DRAINING seal requires exact owner authority"
                    )
                command = _LifecycleCommand(
                    CaptureLifecycleIntent(
                        session_id=session_id,
                        recorder_incarnation=recorder_incarnation,
                        target=CaptureLifecycle.SEALED,
                    ),
                    NonCancellingFuture(),
                )
                self._put_normal_nowait_locked(command)
                self._recovery_seal_command = command
            elif (
                command.intent.session_id != session_id
                or command.intent.recorder_incarnation != recorder_incarnation
            ):
                raise CaptureDurabilityValidationError(
                    "recovered DRAINING seal identity changed"
                )
        try:
            return command.future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            raise CaptureDurabilityTimeout("recovered DRAINING seal timed out") from exc

    def close(
        self,
        timeout: float = CAPTURE_DURABILITY_CLOSE_TIMEOUT_SECONDS,
    ) -> None:
        """Stop accepting work and bound the wait for FIFO drain and cleanup."""
        timeout = _positive_timeout(timeout, "timeout")
        deadline = time.monotonic() + timeout
        with self._state_lock:
            self._closing = True
            if self._close_command is None:
                self._close_command = _CloseCommand(NonCancellingFuture())
            command = self._close_command
            terminated = self._terminated.is_set()
            should_enqueue = not terminated and not self._close_enqueued

        if should_enqueue:
            # Serialize concurrent close callers without holding the state
            # lock while a full queue drains (the worker publishes state under
            # that lock).  A timed-out caller leaves the same command available
            # for a later bounded retry.
            with self._close_enqueue_lock:
                with self._state_lock:
                    should_enqueue = (
                        not self._terminated.is_set() and not self._close_enqueued
                    )
                if should_enqueue:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise CaptureDurabilityTimeout(
                            "capture durability close queue wait timed out"
                        )
                    try:
                        self._commands.put(command, timeout=remaining)
                    except queue.Full as exc:
                        raise CaptureDurabilityTimeout(
                            "capture durability close queue wait timed out"
                        ) from exc
                    with self._state_lock:
                        self._close_enqueued = True

        close_error: BaseException | None = None
        if not terminated:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CaptureDurabilityTimeout("capture durability close timed out")
            try:
                command.future.result(timeout=remaining)
            except concurrent.futures.TimeoutError as exc:
                raise CaptureDurabilityTimeout(
                    "capture durability close timed out"
                ) from exc
            except BaseException as exc:
                close_error = exc

        remaining = max(0.0, deadline - time.monotonic())
        self._thread.join(timeout=remaining)
        if self._thread.is_alive():
            raise CaptureDurabilityTimeout(
                "capture durability worker did not terminate in time"
            )
        if close_error is not None:
            raise close_error
        with self._state_lock:
            poison = self._poison
            snapshot = self._last_snapshot
            fatal = self._fatal_error
        # The worker, not the caller's pre-wait snapshot, owns the terminal
        # decision.  Stop deliberately publishes DRAINING before SEALED; a
        # close queued during that interval must observe the state reached
        # when its FIFO command executes.  Re-checking here also preserves the
        # same surfaced result for repeated close() calls after termination.
        if poison is not None:
            raise poison
        if snapshot is not None and snapshot.lifecycle is CaptureLifecycle.DRAINING:
            raise CaptureDurabilityLifecycleError(
                "DRAINING capture requires recovery before close"
            )
        if fatal is not None and not isinstance(fatal, CaptureDurabilityPoisoned):
            raise CaptureDurabilityError(
                "capture durability worker terminated unexpectedly"
            ) from fatal

    def __enter__(self) -> "CaptureDurabilityCoordinator":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        self.close()
        return False

    def _fault(self, point: str, payload: object) -> None:
        if self._fault_injector is not None:
            self._fault_injector(point, payload)

    def _publish_poison(
        self,
        message: str,
        cause: BaseException,
    ) -> CaptureDurabilityPoisoned:
        with self._state_lock:
            if self._poison is None:
                self._poison = CaptureDurabilityPoisoned(message, cause=cause)
                self._frames_open = False
            return self._poison

    def _record_frame_metrics(
        self,
        context: _FrameMetricContext | None,
        command: _Command,
        *,
        success: bool,
        _following_frames: tuple[_FrameCommand, ...] = (),
    ) -> None:
        """Publish content-free timing evidence without affecting authority."""
        if context is None or not isinstance(command, (_FrameCommand, _BatchCommand)):
            return
        try:
            intents = (
                (command.intent,)
                if isinstance(command, _FrameCommand)
                else command.intents
            )
            intents += tuple(member.intent for member in _following_frames)
            if success:
                context.finish()
            else:
                context.finish_failure()
            with self._state_lock:
                metrics = self._metrics
                for name, duration_ns in context.durations_ns.items():
                    metrics.stages[name].add_ns(duration_ns)
                if success:
                    metrics.stable_receipts += len(intents)
                    for intent in intents:
                        sample_count = (
                            intent.canonical_sample_end
                            - intent.canonical_sample_start
                        )
                        metrics.canonical_samples_by_source[intent.source] += (
                            sample_count
                        )
                    if context.durations_ns["receipt_total"] > 20_000_000:
                        metrics.over_20ms_count += len(intents)
                else:
                    metrics.failed_frames += len(intents)
                    stage = context.current_stage
                    if stage in _DURABILITY_FAILURE_STAGES:
                        metrics.failure_stage_counts[stage] += 1
        except BaseException:
            # Telemetry is observational. Even a deliberately injected
            # recorder failure cannot alter the command's future or poison
            # canonical capture authority.
            pass

    def _worker_main(self) -> None:
        self._worker_thread_id = threading.get_ident()
        store: CaptureHWMStore | None = None
        lanes: dict[str, _LaneOwner] = {}
        snapshot: CaptureHWMSnapshot | None = None
        poison: CaptureDurabilityPoisoned | None = None
        close_command: _CloseCommand | None = None
        close_recovery_error: BaseException | None = None
        cleanup_error: BaseException | None = None
        try:
            self._fault("worker_started", self._worker_thread_id)
            store, snapshot, lanes = self._open_worker_authority()
            self._publish_snapshot(snapshot)
            if not self._ready.done():
                self._ready.set_result(snapshot)
            if self._startup_abandoned.is_set():
                return

            while True:
                command = self._commands.get()
                self._journal_epoch_active = isinstance(command, _FrameCommand) and command.journaled
                frame_metrics: _FrameMetricContext | None = None
                following_frames: list[_FrameCommand] = []
                try:
                    if isinstance(command, _CloseCommand):
                        close_command = command
                        if poison is not None:
                            close_recovery_error = poison
                        elif snapshot.lifecycle is CaptureLifecycle.DRAINING:
                            close_recovery_error = CaptureDurabilityLifecycleError(
                                "DRAINING capture requires recovery before close"
                            )
                        break
                    if not isinstance(command, _StopCommand):
                        with self._state_lock:
                            self._normal_pending -= 1
                            if isinstance(command, (_FrameCommand, _BatchCommand)):
                                try:
                                    self._metrics.queue_depth_current = max(
                                        0, self._metrics.queue_depth_current - 1
                                    )
                                except BaseException:
                                    pass
                    if isinstance(command, (_FrameCommand, _BatchCommand)):
                        try:
                            worker_started_ns = _monotonic_ns()
                            if command.admitted_ns >= 0:
                                frame_metrics = _FrameMetricContext(
                                    command.admitted_ns, worker_started_ns
                                )
                        except BaseException:
                            frame_metrics = None
                    if poison is not None:
                        self._record_frame_metrics(
                            frame_metrics, command, success=False
                        )
                        command.future.set_exception(poison)
                        continue
                    command.future.set_running_or_notify_cancel()
                    try:
                        if self._journal_epoch_active:
                            command.journal_future.result()
                            # Never wait for another proof or step over a control barrier.
                            with self._commands.mutex:
                                while len(following_frames) + 1 < self._queue_capacity:
                                    candidate = (
                                        self._commands.queue[0] if self._commands.queue else None
                                    )
                                    if not (
                                        isinstance(candidate, _FrameCommand)
                                        and candidate.journaled
                                        and candidate.journal_future.done()
                                        and not candidate.journal_future.cancelled()
                                        and candidate.journal_future.exception() is None
                                    ):
                                        break
                                    following_frames.append(self._commands._get())
                                    self._commands.not_full.notify()
                            for following_frame in following_frames:
                                following_frame.future.set_running_or_notify_cancel()
                                with self._state_lock:
                                    self._normal_pending -= 1
                                    self._metrics.queue_depth_current = max(
                                        0, self._metrics.queue_depth_current - 1
                                    )
                        self._verify_live_authority(store, snapshot, lanes)
                        if isinstance(command, _AdmissionCommand):
                            result, snapshot = self._handle_admission(
                                store, snapshot, lanes, command.intent
                            )
                        elif isinstance(command, _TerminalCommand):
                            result, snapshot = self._handle_terminal(
                                store, snapshot, lanes, command.intent
                            )
                        elif isinstance(command, _FrameCommand):
                            if following_frames:
                                result, snapshot = self._handle_frame_batch(
                                    store,
                                    snapshot,
                                    lanes,
                                    (command.intent,) + tuple(member.intent for member in following_frames),
                                    _metrics=frame_metrics,
                                    _journal_prefix=True,
                                )
                            else:
                                result, snapshot = self._handle_frame(
                                    store,
                                    snapshot,
                                    lanes,
                                    command.intent,
                                    _metrics=frame_metrics,
                                )
                        elif isinstance(command, _BatchCommand):
                            result, snapshot = self._handle_frame_batch(
                                store,
                                snapshot,
                                lanes,
                                command.intents,
                                _metrics=frame_metrics,
                            )
                        elif isinstance(command, _LifecycleCommand):
                            result, snapshot = self._handle_lifecycle(
                                store, snapshot, lanes, command.intent
                            )
                        elif isinstance(command, _StopCommand):
                            result, snapshot = self._handle_stop(
                                store, snapshot, lanes, command
                            )
                        else:
                            result = self._handle_read(store, snapshot)
                        self._publish_snapshot(snapshot)
                        if self._journal_epoch_active:
                            with self._state_lock:
                                receipts = result if following_frames else (result,)
                                for receipt in receipts:
                                    self._issued_journal_receipts[self._receipt_key(receipt)] = receipt
                                while len(self._issued_journal_receipts) > 4096:
                                    self._issued_journal_receipts.popitem(last=False)
                    except _PoisonSignal as signal:
                        self._record_frame_metrics(
                            frame_metrics, command, success=False, _following_frames=tuple(following_frames)
                        )
                        poison = self._publish_poison(signal.message, signal.cause)
                        command.future.set_exception(poison)
                        for following_frame in following_frames:
                            following_frame.future.set_exception(poison)
                    except BaseException as exc:
                        self._record_frame_metrics(
                            frame_metrics, command, success=False, _following_frames=tuple(following_frames)
                        )
                        if isinstance(command, _StopCommand):
                            with self._state_lock:
                                current = self._last_snapshot
                                if (
                                    self._poison is None
                                    and current is not None
                                    and current.lifecycle is CaptureLifecycle.OPEN
                                ):
                                    # A classified failure before the first
                                    # lifecycle mutation may be retried.
                                    self._stop_command = None
                                    self._frames_open = True
                                    self._drain_submitted = False
                        command.future.set_exception(exc)
                        for following_frame in following_frames:
                            following_frame.future.set_exception(exc)
                    else:
                        self._record_frame_metrics(
                            frame_metrics, command, success=True, _following_frames=tuple(following_frames)
                        )
                        if following_frames:
                            command.future.set_result(result[0])
                            for following_frame, receipt in zip(following_frames, result[1:]):
                                following_frame.future.set_result(receipt)
                        else:
                            command.future.set_result(result)
                finally:
                    self._commands.task_done()
                    for following_frame in following_frames:
                        self._commands.task_done()
        except BaseException as exc:
            cleanup_error = exc
            if not self._ready.done():
                self._ready.set_exception(exc)
            else:
                poison = self._publish_poison(
                    "capture durability worker failed unexpectedly", exc
                )
                self._fail_queued_commands(poison)
        finally:
            try:
                self._close_worker_resources(
                    store, lanes, poisoned=(poison is not None)
                )
            except BaseException as exc:
                if cleanup_error is None:
                    cleanup_error = exc
            try:
                if self._pcm_journal is not None:
                    self._pcm_journal.close()
            except BaseException as exc:
                if cleanup_error is None:
                    cleanup_error = exc
            try:
                if self._session_directory_descriptor >= 0:
                    os.close(self._session_directory_descriptor)
                    self._session_directory_descriptor = -1
            except BaseException as exc:
                if cleanup_error is None:
                    cleanup_error = exc
            if close_command is not None:
                if close_recovery_error is not None:
                    close_command.future.set_exception(close_recovery_error)
                elif cleanup_error is None:
                    close_command.future.set_result(None)
                else:
                    close_command.future.set_exception(cleanup_error)
            with self._state_lock:
                self._fatal_error = cleanup_error
                self._closing = True
            self._terminated.set()

    def _open_worker_authority(
        self,
    ) -> tuple[CaptureHWMStore, CaptureHWMSnapshot, dict[str, _LaneOwner]]:
        self._verify_session_directory_authority()
        hwm_path = self._session_directory / CAPTURE_HWM_FILENAME
        if self._mode is _OpenMode.CREATE:
            store = CaptureHWMStore.create(
                hwm_path,
                CaptureHWMSnapshot.genesis(
                    self._session_id, self._recorder_incarnation
                ),
                durability_profile=self._durability_profile,
                receipt_mode=self._receipt_mode,
                _cas_fault_injector=self._cas_fault_injector,
                _checkpoint_fault_injector=self._checkpoint_fault_injector,
            )
        else:
            from capture_pcm_journal import recover_prefixes
            recover_prefixes(self._session_directory_descriptor, hwm_path,
                             self._session_id, self._recorder_incarnation)
            store = CaptureHWMStore.reopen(
                hwm_path,
                owner_session_id=self._session_id,
                owner_recorder_incarnation=self._recorder_incarnation,
                durability_profile=self._durability_profile,
                receipt_mode=self._receipt_mode,
                _cas_fault_injector=self._cas_fault_injector,
                _checkpoint_fault_injector=self._checkpoint_fault_injector,
            )
        lanes: dict[str, _LaneOwner] = {}
        try:
            snapshot = store.read()
            # Creating/opening SQLite is the widest pre-authority pathname
            # window. Child traversal was descriptor-backed, and this check
            # now proves the public session name still identifies that inode.
            self._verify_session_directory_authority()
            self._fault("hwm_validated", snapshot)
            if self._mode is _OpenMode.RECOVER:
                self._remove_absent_lane_orphans(snapshot)
            for lane in (snapshot.mic, snapshot.system):
                if lane.present:
                    lanes[lane.source] = self._recover_lane(lane)
            if self._mode is _OpenMode.RECOVER:
                from capture_pcm_journal import pending_intents
                for intent in pending_intents(self._session_directory_descriptor,
                                              self._session_id, self._recorder_incarnation):
                    lane = _lane(snapshot, intent.source)
                    if intent.canonical_sample_end <= lane.canonical_sample_end:
                        continue
                    # Replay uses the exact existing owner/lease/sequence CAS,
                    # never promotes a journal row into a receipt by itself.
                    _receipt, snapshot = self._handle_frame(store, snapshot, lanes, intent)
            self._verify_session_directory_authority()
            return store, snapshot, lanes
        except BaseException:
            for owner in lanes.values():
                try:
                    _close_descriptor(owner.descriptor)
                except BaseException:
                    pass
            try:
                store.close()
            except BaseException:
                pass
            raise

    def _remove_absent_lane_orphans(self, snapshot: CaptureHWMSnapshot) -> None:
        """Resolve only an empty file left by indeterminate first admission."""
        for lane in (snapshot.mic, snapshot.system):
            if lane.present:
                continue
            path = self._session_directory / f"{lane.source}.pcm"
            try:
                metadata = path.lstat()
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise CaptureDurabilityRecoveryError(
                    "absent-lane PCM could not be inspected"
                ) from exc
            if (
                path.is_symlink()
                or not stat.S_ISREG(metadata.st_mode)
                or metadata.st_nlink != 1
                or metadata.st_size != 0
            ):
                raise CaptureDurabilityRecoveryError(
                    "an absent lane has unauthenticated canonical PCM"
                )
            try:
                _unlink_path(path)
            except (OSError, TypeError, ValueError) as exc:
                raise CaptureDurabilityRecoveryError(
                    "empty absent-lane PCM could not be removed durably"
                ) from exc
        try:
            # Also run when a prior attempt already unlinked an orphan but its
            # directory sync failed.  The retry must make that deletion stable
            # before authority is admitted.
            _sync_directory(self._session_directory, self._durability_profile)
        except (OSError, TypeError, ValueError) as exc:
            raise CaptureDurabilityRecoveryError(
                "absent-lane directory state could not be synchronized"
            ) from exc

    def _recover_lane(self, lane: CaptureLaneSnapshot) -> _LaneOwner:
        path = self._session_directory / f"{lane.source}.pcm"
        flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = _open_descriptor(path, flags)
        except (OSError, TypeError, ValueError) as exc:
            raise CaptureDurabilityRecoveryError(
                "canonical PCM could not be opened for recovery"
            ) from exc
        try:
            metadata = _regular_descriptor_metadata(
                descriptor, context=f"{lane.source} canonical PCM"
            )
            if metadata.st_size < lane.canonical_byte_end:
                raise CaptureDurabilityRecoveryError(
                    "canonical PCM is shorter than its HWM"
                )
            digest = _hash_descriptor_prefix(descriptor, lane.canonical_byte_end)
            assert lane.canonical_prefix_sha256 is not None
            if not hmac.compare_digest(
                digest.hexdigest(),
                lane.canonical_prefix_sha256,
            ):
                raise CaptureDurabilityRecoveryError(
                    "canonical PCM prefix digest does not match its HWM"
                )
            truncated_tail = metadata.st_size > lane.canonical_byte_end
            if truncated_tail:
                self._fault("before_recovery_truncate", lane)
                _truncate_descriptor(descriptor, lane.canonical_byte_end)
            # Sync even an already exact length.  A prior recovery may have
            # truncated successfully and then failed its sync; no durable
            # marker can distinguish that retry from an originally exact file.
            _strong_sync(descriptor, self._durability_profile)
            observed = _regular_descriptor_metadata(
                descriptor, context=f"{lane.source} recovered PCM"
            )
            if observed.st_size != lane.canonical_byte_end:
                raise CaptureDurabilityRecoveryError(
                    "canonical PCM recovery length did not read back exactly"
                )
            verified_metadata = _regular_descriptor_metadata(
                descriptor, context=f"{lane.source} recovered PCM"
            )
            verified_token = _descriptor_change_token(verified_metadata)
            verified = _hash_descriptor_prefix(descriptor, lane.canonical_byte_end)
            if not hmac.compare_digest(
                verified.hexdigest(),
                lane.canonical_prefix_sha256,
            ):
                raise CaptureDurabilityRecoveryError(
                    "canonical PCM changed during recovery"
                )
            digest = verified
            owner = _LaneOwner(descriptor, path, digest, verified_token)
            final_metadata = _verify_descriptor_path(
                owner, context=f"{lane.source} recovered canonical PCM"
            )
            _verify_descriptor_unchanged(
                owner,
                final_metadata,
                context=f"{lane.source} recovered canonical PCM",
            )
            if truncated_tail:
                self._fault("after_recovery_truncate", lane)
            return owner
        except BaseException as exc:
            try:
                _close_descriptor(descriptor)
            except BaseException:
                pass
            if isinstance(exc, CaptureDurabilityRecoveryError):
                raise
            raise CaptureDurabilityRecoveryError(
                "canonical PCM recovery did not complete durably"
            ) from exc

    def _validate_binding(
        self,
        snapshot: CaptureHWMSnapshot,
        *,
        session_id: str,
        recorder_incarnation: str,
    ) -> None:
        if session_id != self._session_id or session_id != snapshot.session_id:
            raise CaptureDurabilityValidationError(
                "capture intent session does not match exact authority"
            )
        if (
            recorder_incarnation != self._recorder_incarnation
            or recorder_incarnation != snapshot.recorder_incarnation
        ):
            raise CaptureDurabilityValidationError(
                "capture intent recorder does not match exact authority"
            )

    def _verify_live_authority(
        self,
        store: CaptureHWMStore,
        snapshot: CaptureHWMSnapshot,
        lanes: dict[str, _LaneOwner],
    ) -> None:
        try:
            self._verify_session_directory_authority()
            store.verify_path_authority()
            self._verify_pcm_authority(
                snapshot, lanes, context="admitted canonical PCM"
            )
        except BaseException as exc:
            raise _PoisonSignal(
                "admitted capture storage authority was lost", exc
            ) from exc

    @staticmethod
    def _verify_pcm_authority(
        snapshot: CaptureHWMSnapshot,
        lanes: dict[str, _LaneOwner],
        *,
        context: str,
    ) -> None:
        for lane in (snapshot.mic, snapshot.system):
            if not lane.present:
                continue
            owner = lanes.get(lane.source)
            if owner is None:
                raise CaptureDurabilityRecoveryError(
                    "admitted lane has no canonical descriptor"
                )
            metadata = _verify_descriptor_path(
                owner, context=f"{lane.source} {context}"
            )
            if metadata.st_size != lane.canonical_byte_end:
                raise CaptureDurabilityRecoveryError(
                    f"{lane.source} {context} length diverged from its HWM"
                )
            _verify_descriptor_unchanged(
                owner, metadata, context=f"{lane.source} {context}"
            )

    def _new_lane_descriptor(self, source: str) -> _LaneOwner:
        path = self._session_directory / f"{source}.pcm"
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
        flags |= getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = _open_descriptor(path, flags, 0o600)
        except FileExistsError as exc:
            raise CaptureDurabilityValidationError(
                "canonical PCM path already exists before lane admission"
            ) from exc
        except (OSError, TypeError, ValueError) as exc:
            raise CaptureDurabilityCommitError(
                "canonical PCM could not be created"
            ) from exc
        try:
            owner = _LaneOwner(descriptor, path, hashlib.sha256(), None)
            metadata = _verify_descriptor_path(owner, context=f"{source} canonical PCM")
            if metadata.st_size != 0:
                raise CaptureDurabilityValidationError("new canonical PCM is not empty")
            _strong_sync(descriptor, self._durability_profile)
            _sync_directory(self._session_directory, self._durability_profile)
            metadata = _verify_descriptor_path(
                owner, context=f"{source} synchronized canonical PCM"
            )
            if metadata.st_size != 0:
                raise CaptureDurabilityValidationError(
                    "new canonical PCM changed while being synchronized"
                )
            owner.change_token = _descriptor_change_token(metadata)
            return owner
        except BaseException as exc:
            try:
                self._remove_unadmitted_lane(descriptor, path)
            except BaseException as rollback_exc:
                raise _PoisonSignal(
                    "new-lane cleanup could not be verified",
                    rollback_exc,
                ) from exc
            if isinstance(exc, CaptureDurabilityError):
                raise
            raise CaptureDurabilityCommitError(
                "new lane persistence failed before HWM admission"
            ) from exc

    def _remove_unadmitted_lane(self, descriptor: int, path: Path) -> None:
        first_error: BaseException | None = None
        try:
            _truncate_descriptor(descriptor, 0)
            _strong_sync(descriptor, self._durability_profile)
            metadata = _regular_descriptor_metadata(
                descriptor, context="unadmitted canonical PCM"
            )
            if metadata.st_size != 0:
                raise CaptureDurabilityRecoveryError(
                    "unadmitted PCM rollback did not reach zero"
                )
        except BaseException as exc:
            first_error = exc
        try:
            _close_descriptor(descriptor)
        except BaseException as exc:
            if first_error is None:
                first_error = exc
        if first_error is None:
            try:
                _unlink_path(path)
                _sync_directory(self._session_directory, self._durability_profile)
            except BaseException as exc:
                first_error = exc
        if first_error is not None:
            raise CaptureDurabilityRecoveryError(
                "unadmitted PCM could not be removed durably"
            ) from first_error

    def _handle_admission(
        self,
        store: CaptureHWMStore,
        snapshot: CaptureHWMSnapshot,
        lanes: dict[str, _LaneOwner],
        intent: CaptureLaneAdmissionIntent,
    ) -> tuple[CaptureLaneAdmissionReceipt, CaptureHWMSnapshot]:
        self._validate_binding(
            snapshot,
            session_id=intent.session_id,
            recorder_incarnation=intent.recorder_incarnation,
        )
        if snapshot.lifecycle is not CaptureLifecycle.OPEN:
            raise CaptureDurabilityLifecycleError(
                "a capture lane cannot be admitted after draining begins"
            )
        prior = _lane(snapshot, intent.source)
        owner: _LaneOwner | None = None
        created = False
        if not prior.present:
            owner = self._new_lane_descriptor(intent.source)
            created = True
            next_lane = CaptureLaneSnapshot.admitted(
                intent.source,
                stream_epoch=intent.stream_epoch,
                lease_incarnation=intent.lease_incarnation,
            )
            next_snapshot = _replace_lane(
                dataclasses.replace(snapshot, generation=snapshot.generation + 1),
                intent.source,
                next_lane,
            )
        else:
            if intent.source not in lanes:
                raise _PoisonSignal(
                    "admitted lane descriptor ownership was lost",
                    CaptureDurabilityRecoveryError(
                        "admitted lane has no canonical descriptor"
                    ),
                )
            if intent.stream_epoch != prior.stream_epoch + 1:
                raise CaptureDurabilityValidationError(
                    "new capture epoch must advance by exactly one"
                )
            if intent.lease_incarnation == prior.lease_incarnation:
                raise CaptureDurabilityValidationError(
                    "new capture epoch must use a new lease incarnation"
                )
            next_snapshot = None
        cas_invoked = False
        try:
            self._fault("before_admission_cas", intent)
            cas_invoked = True
            if created:
                assert next_snapshot is not None
                observed = store.compare_and_swap(snapshot.generation, next_snapshot)
            else:
                observed = store.admit_next_epoch(
                    snapshot.generation,
                    source=intent.source,
                    stream_epoch=intent.stream_epoch,
                    lease_incarnation=intent.lease_incarnation,
                )
                next_snapshot = observed
        except CaptureHWMIndeterminateError as exc:
            if created and owner is not None:
                lanes[intent.source] = owner
            raise _PoisonSignal(
                "lane admission HWM outcome is indeterminate", exc
            ) from exc
        except CaptureHWMPathAuthorityError as exc:
            if created and owner is not None:
                lanes[intent.source] = owner
            raise _PoisonSignal("lane admission lost HWM path authority", exc) from exc
        except (
            CaptureHWMStaleOwnerError,
            CaptureHWMValidationError,
            CaptureHWMError,
        ) as exc:
            if _hwm_connection_indeterminate(store):
                if created and owner is not None:
                    lanes[intent.source] = owner
                raise _PoisonSignal(
                    "lane admission HWM connection became indeterminate",
                    exc,
                ) from exc
            if created and owner is not None:
                try:
                    self._remove_unadmitted_lane(owner.descriptor, owner.path)
                except BaseException as rollback_exc:
                    raise _PoisonSignal(
                        "unadmitted lane rollback could not be verified",
                        rollback_exc,
                    ) from rollback_exc
            if isinstance(
                exc,
                (CaptureHWMStaleOwnerError, CaptureHWMValidationError),
            ):
                raise CaptureDurabilityValidationError(
                    "lane admission was rejected by durable authority"
                ) from exc
            raise
        except BaseException as exc:
            if cas_invoked:
                if created and owner is not None:
                    lanes[intent.source] = owner
                raise _PoisonSignal(
                    "lane admission HWM outcome is unclassified", exc
                ) from exc
            if created and owner is not None:
                try:
                    self._remove_unadmitted_lane(owner.descriptor, owner.path)
                except BaseException as rollback_exc:
                    raise _PoisonSignal(
                        "unadmitted lane rollback could not be verified",
                        rollback_exc,
                    ) from rollback_exc
            raise CaptureDurabilityCommitError(
                "lane admission precommit failed and was rolled back"
            ) from exc
        if next_snapshot is None or observed != next_snapshot:
            if created and owner is not None:
                lanes[intent.source] = owner
            raise _PoisonSignal(
                "lane admission HWM exact readback mismatched",
                CaptureHWMIndeterminateError(
                    "lane admission CAS returned a different snapshot"
                ),
            )
        if created:
            assert owner is not None
            lanes[intent.source] = owner
        try:
            self._verify_pcm_authority(
                observed, lanes, context="post-admission-CAS canonical PCM"
            )
            self._fault("after_admission_cas_readback", intent)
            self._verify_pcm_authority(
                observed, lanes, context="pre-admission-receipt canonical PCM"
            )
            observed = store.collapse_for_stable_receipt(observed)
            self._verify_session_directory_authority()
        except BaseException as exc:
            raise _PoisonSignal(
                "lane admission PCM authority was lost after HWM commit",
                exc,
            ) from exc
        next_lane = _lane(observed, intent.source)
        assert next_lane.canonical_prefix_sha256 is not None
        receipt = CaptureLaneAdmissionReceipt(
            session_id=observed.session_id,
            recorder_incarnation=observed.recorder_incarnation,
            generation=observed.generation,
            source=intent.source,
            stream_epoch=intent.stream_epoch,
            lease_incarnation=intent.lease_incarnation,
            canonical_sample_end=next_lane.canonical_sample_end,
            canonical_prefix_sha256=next_lane.canonical_prefix_sha256,
            snapshot_sha256=observed.sha256(),
            snapshot=observed,
            durability_profile=self._durability_profile,
            power_loss_contract=(self._durability_profile.supports_power_loss_contract),
            receipt_mode=self._receipt_mode,
        )
        return receipt, observed

    def _handle_terminal(
        self,
        store: CaptureHWMStore,
        snapshot: CaptureHWMSnapshot,
        lanes: dict[str, _LaneOwner],
        intent: CaptureLaneTerminalIntent,
    ) -> tuple[CaptureLaneTerminalReceipt, CaptureHWMSnapshot]:
        self._validate_binding(
            snapshot,
            session_id=intent.session_id,
            recorder_incarnation=intent.recorder_incarnation,
        )
        if snapshot.lifecycle is not CaptureLifecycle.OPEN:
            raise CaptureDurabilityLifecycleError(
                "terminal evidence requires OPEN capture authority"
            )
        lane = _lane(snapshot, intent.source)
        if not lane.present or intent.source not in lanes:
            raise CaptureDurabilityValidationError(
                "terminal evidence requires an admitted live lane"
            )
        if (
            lane.stream_epoch != intent.stream_epoch
            or lane.lease_incarnation != intent.lease_incarnation
            or lane.inclusive_sequence != intent.final_sequence
            or lane.helper_wire_sample_end != intent.final_helper_wire_sample_end
            or lane.canonical_sample_end != intent.final_canonical_sample_end
        ):
            raise CaptureDurabilityValidationError(
                "terminal evidence does not match the exact lane HWM"
            )
        try:
            self._verify_pcm_authority(
                snapshot,
                lanes,
                context="pre-terminal-evidence canonical PCM",
            )
            self._fault("before_terminal_evidence", intent)
            evidence_sha256 = store.record_lane_terminal(
                snapshot.generation,
                source=intent.source,
                stream_epoch=intent.stream_epoch,
                lease_incarnation=intent.lease_incarnation,
                final_sequence=intent.final_sequence,
                final_helper_wire_sample_end=(intent.final_helper_wire_sample_end),
                final_canonical_sample_end=intent.final_canonical_sample_end,
                reason=intent.reason,
            )
            self._fault("after_terminal_evidence", intent)
            observed = store.read()
            if observed != snapshot:
                raise CaptureHWMIndeterminateError(
                    "terminal evidence changed the cumulative snapshot"
                )
            self._verify_pcm_authority(
                observed,
                lanes,
                context="post-terminal-evidence canonical PCM",
            )
            observed = store.collapse_for_stable_receipt(
                observed, required_terminal_source=intent.source
            )
            self._verify_session_directory_authority()
        except (CaptureHWMIndeterminateError, CaptureHWMPathAuthorityError) as exc:
            raise _PoisonSignal(
                "terminal evidence outcome is indeterminate", exc
            ) from exc
        except (CaptureHWMStaleOwnerError, CaptureHWMValidationError) as exc:
            if _hwm_connection_indeterminate(store):
                raise _PoisonSignal(
                    "terminal evidence authority became indeterminate",
                    exc,
                ) from exc
            raise CaptureDurabilityValidationError(
                "terminal evidence was rejected"
            ) from exc
        except CaptureHWMError as exc:
            raise _PoisonSignal(
                "terminal evidence storage authority failed", exc
            ) from exc
        except _PoisonSignal:
            raise
        except BaseException as exc:
            raise _PoisonSignal(
                "terminal evidence outcome is unclassified", exc
            ) from exc
        receipt = CaptureLaneTerminalReceipt(
            session_id=observed.session_id,
            recorder_incarnation=observed.recorder_incarnation,
            generation=observed.generation,
            source=intent.source,
            stream_epoch=intent.stream_epoch,
            lease_incarnation=intent.lease_incarnation,
            final_sequence=intent.final_sequence,
            final_helper_wire_sample_end=intent.final_helper_wire_sample_end,
            final_canonical_sample_end=intent.final_canonical_sample_end,
            terminal_evidence_sha256=evidence_sha256,
            durability_profile=self._durability_profile,
            power_loss_contract=(self._durability_profile.supports_power_loss_contract),
            receipt_mode=self._receipt_mode,
        )
        return receipt, observed

    def _validate_frame(
        self,
        snapshot: CaptureHWMSnapshot,
        lanes: dict[str, _LaneOwner],
        intent: CaptureFrameIntent,
    ) -> tuple[CaptureLaneSnapshot, _LaneOwner]:
        self._validate_binding(
            snapshot,
            session_id=intent.session_id,
            recorder_incarnation=intent.recorder_incarnation,
        )
        if snapshot.lifecycle is not CaptureLifecycle.OPEN:
            raise CaptureDurabilityLifecycleError(
                "capture frames are forbidden after draining begins"
            )
        lane = _lane(snapshot, intent.source)
        if not lane.present:
            raise CaptureDurabilityValidationError(
                "capture lane requires explicit pre-frame admission"
            )
        if intent.source not in lanes:
            raise _PoisonSignal(
                "admitted lane descriptor ownership was lost",
                CaptureDurabilityRecoveryError(
                    "admitted lane has no canonical descriptor"
                ),
            )
        if intent.stream_epoch != lane.stream_epoch:
            raise CaptureDurabilityValidationError(
                "capture frame stream epoch is stale"
            )
        if intent.lease_incarnation != lane.lease_incarnation:
            raise CaptureDurabilityValidationError(
                "capture frame lease incarnation is stale"
            )
        expected_sequence = (
            0 if lane.inclusive_sequence is None else lane.inclusive_sequence + 1
        )
        if intent.sequence != expected_sequence:
            raise CaptureDurabilityValidationError(
                "capture frame sequence is not the exact next sequence"
            )
        if intent.helper_wire_sample_start != lane.helper_wire_sample_end:
            raise CaptureDurabilityValidationError(
                "capture frame wire start does not equal its exact HWM"
            )
        if intent.canonical_sample_start != lane.canonical_sample_end:
            raise CaptureDurabilityValidationError(
                "capture frame canonical start does not equal its exact HWM"
            )
        return lane, lanes[intent.source]

    def _rollback_frame(
        self,
        owner: _LaneOwner,
        prior_lane: CaptureLaneSnapshot,
    ) -> None:
        try:
            _truncate_descriptor(owner.descriptor, prior_lane.canonical_byte_end)
            _strong_sync(owner.descriptor, self._durability_profile)
            metadata = _verify_descriptor_path(
                owner, context="rolled-back canonical PCM"
            )
            if metadata.st_size != prior_lane.canonical_byte_end:
                raise CaptureDurabilityRecoveryError(
                    "PCM rollback length did not read back exactly"
                )
            rollback_token = _descriptor_change_token(metadata)
            digest = _hash_descriptor_prefix(
                owner.descriptor, prior_lane.canonical_byte_end
            )
            assert prior_lane.canonical_prefix_sha256 is not None
            if not hmac.compare_digest(
                digest.hexdigest(),
                prior_lane.canonical_prefix_sha256,
            ):
                raise CaptureDurabilityRecoveryError(
                    "PCM rollback prefix did not verify against prior HWM"
                )
            final_metadata = _verify_descriptor_path(
                owner, context="verified rolled-back canonical PCM"
            )
            if _descriptor_change_token(final_metadata) != rollback_token:
                raise CaptureDurabilityRecoveryError(
                    "PCM rollback changed during exact prefix verification"
                )
            owner.digest = digest
            owner.change_token = rollback_token
        except BaseException as exc:
            raise _PoisonSignal(
                "known precommit failure could not be rolled back exactly",
                exc,
            ) from exc

    def _rollback_frame_batch(
        self,
        prepared: tuple[
            tuple[
                CaptureFrameIntent,
                CaptureLaneSnapshot,
                _LaneOwner,
                Any,
                bytes,
                CaptureLaneSnapshot,
            ],
            ...,
        ],
    ) -> None:
        """Attempt every lane rollback before surfacing any verification loss."""
        first_signal: _PoisonSignal | None = None
        rolled_back: set[str] = set()
        for _intent, prior_lane, owner, _digest, _frame_sha, _next_lane in prepared:
            if prior_lane.source in rolled_back:
                continue
            rolled_back.add(prior_lane.source)
            try:
                self._rollback_frame(owner, prior_lane)
            except _PoisonSignal as signal:
                if first_signal is None:
                    first_signal = signal
        if first_signal is not None:
            raise first_signal

    def _handle_frame_batch(
        self,
        store: CaptureHWMStore,
        snapshot: CaptureHWMSnapshot,
        lanes: dict[str, _LaneOwner],
        intents: tuple[CaptureFrameIntent, ...],
        *,
        _metrics: _FrameMetricContext | None = None,
        _journal_prefix: bool = False,
    ) -> tuple[tuple[StableCaptureReceipt, ...], CaptureHWMSnapshot]:
        """Commit exact frames under one checkpoint; FIFO prefixes require journal proof."""
        maximum = self._queue_capacity if _journal_prefix else 2
        if _journal_prefix and not self._journal_epoch_active:
            raise CaptureDurabilityValidationError("frame prefix requires a durable journal")
        if type(intents) is not tuple or not 1 <= len(intents) <= maximum:
            raise CaptureDurabilityValidationError(
                "frame batch must contain one or two exact intents"
            )
        if any(type(intent) is not CaptureFrameIntent for intent in intents):
            raise CaptureDurabilityValidationError(
                "frame batch contains an invalid intent"
            )
        if not _journal_prefix and len({intent.source for intent in intents}) != len(intents):
            raise CaptureDurabilityValidationError(
                "frame batch permits at most one frame per capture lane"
            )
        if len({intent.session_id for intent in intents}) != 1 or len(
            {intent.recorder_incarnation for intent in intents}
        ) != 1:
            raise CaptureDurabilityValidationError(
                "frame batch members do not share exact authority"
            )
        try:
            terminal_sources = store.terminal_sources()
        except BaseException as exc:
            raise _PoisonSignal(
                "terminal evidence authority could not be verified",
                exc,
            ) from exc
        if any(intent.source in terminal_sources for intent in intents):
            raise CaptureDurabilityLifecycleError(
                "capture frames are closed after terminal evidence"
            )

        prepared_list: list[
            tuple[
                CaptureFrameIntent,
                CaptureLaneSnapshot,
                _LaneOwner,
                Any,
                bytes,
                CaptureLaneSnapshot,
            ]
        ] = []
        next_snapshot = dataclasses.replace(
            snapshot, generation=snapshot.generation + 1
        )
        digests: dict[str, Any] = {}
        for intent in intents:
            prior_lane, owner = self._validate_frame(next_snapshot, lanes, intent)
            metadata = _verify_descriptor_path(
                owner, context=f"{intent.source} canonical PCM"
            )
            if metadata.st_size != _lane(snapshot, intent.source).canonical_byte_end:
                raise _PoisonSignal(
                    "live canonical PCM length diverged from its HWM",
                    CaptureDurabilityRecoveryError(
                        "live PCM has an unauthorised tail or missing prefix"
                    ),
                )
            try:
                _verify_descriptor_unchanged(
                    owner, metadata, context=f"{intent.source} canonical PCM"
                )
            except BaseException as exc:
                raise _PoisonSignal(
                    "live canonical PCM changed behind its cumulative digest",
                    exc,
                ) from exc
            next_digest = digests.get(intent.source, owner.digest).copy()
            next_digest.update(intent.canonical_pcm)
            digests[intent.source] = next_digest
            next_lane = CaptureLaneSnapshot(
                source=intent.source,
                present=True,
                stream_epoch=intent.stream_epoch,
                lease_incarnation=intent.lease_incarnation,
                inclusive_sequence=intent.sequence,
                helper_wire_sample_end=intent.helper_wire_sample_end,
                canonical_sample_end=intent.canonical_sample_end,
                canonical_byte_end=(
                    intent.canonical_sample_end * CANONICAL_SAMPLE_WIDTH_BYTES
                ),
                canonical_prefix_sha256=next_digest.hexdigest(),
                prior_terminal_evidence_sha256=(
                    prior_lane.prior_terminal_evidence_sha256
                ),
                alignment=intent.alignment,
                alignment_unavailable=intent.alignment_unavailable,
            )
            next_snapshot = _replace_lane(next_snapshot, intent.source, next_lane)
            prepared_list.append(
                (
                    intent,
                    prior_lane,
                    owner,
                    next_digest,
                    hashlib.sha256(intent.canonical_pcm).digest(),
                    next_lane,
                )
            )
        prepared = tuple(prepared_list)
        snapshot_sha256 = next_snapshot.sha256()
        receipts = tuple(
            StableCaptureReceipt(
                session_id=next_snapshot.session_id,
                recorder_incarnation=next_snapshot.recorder_incarnation,
                generation=next_snapshot.generation,
                source=intent.source,
                stream_epoch=intent.stream_epoch,
                lease_incarnation=intent.lease_incarnation,
                sequence=intent.sequence,
                helper_wire_sample_start=intent.helper_wire_sample_start,
                helper_wire_sample_end=intent.helper_wire_sample_end,
                canonical_sample_start=intent.canonical_sample_start,
                canonical_sample_end=intent.canonical_sample_end,
                canonical_byte_end=next_lane.canonical_byte_end,
                canonical_prefix_sha256=next_lane.canonical_prefix_sha256 or "",
                snapshot_sha256=snapshot_sha256,
                durability_profile=self._durability_profile,
                power_loss_contract=(
                    self._durability_profile.supports_power_loss_contract
                ),
                receipt_mode=self._receipt_mode,
            )
            for intent, _prior, _owner, _digest, _frame_sha, next_lane in prepared
        )
        cas_invoked = False
        try:
            written_tokens: dict[str, tuple[int, ...]] = {}
            for intent, prior_lane, owner, _digest, frame_sha, next_lane in prepared:
                _metric_enter_no_throw(_metrics, "pcm_append")
                self._fault("before_pcm_write", intent)
                prewrite_metadata = _verify_descriptor_path(
                    owner, context=f"{intent.source} pre-write canonical PCM"
                )
                if prewrite_metadata.st_size != prior_lane.canonical_byte_end:
                    raise CaptureDurabilityRecoveryError(
                        "canonical PCM changed before its batch append"
                    )
                _verify_descriptor_unchanged(
                    owner,
                    prewrite_metadata,
                    context=f"{intent.source} pre-write canonical PCM",
                )
                observed_offset = _seek_descriptor(
                    owner.descriptor, prior_lane.canonical_byte_end, os.SEEK_SET
                )
                if observed_offset != prior_lane.canonical_byte_end:
                    raise OSError("canonical PCM did not seek to its append boundary")
                _write_all(owner.descriptor, intent.canonical_pcm)
                written_metadata = _verify_descriptor_path(
                    owner, context=f"{intent.source} written canonical PCM"
                )
                if written_metadata.st_size != next_lane.canonical_byte_end:
                    raise OSError("canonical PCM full write length did not read back")
                written_token = _descriptor_change_token(written_metadata)
                self._fault("after_pcm_write", intent)
                postwrite_metadata = _verify_descriptor_path(
                    owner, context=f"{intent.source} post-write canonical PCM"
                )
                if _descriptor_change_token(postwrite_metadata) != written_token:
                    raise CaptureDurabilityRecoveryError(
                        "canonical PCM changed after its batch append"
                    )
                written_tokens[intent.source] = written_token
                owner.change_token = written_token

            synced_tokens: dict[str, tuple[int, ...]] = {}
            for intent, _prior_lane, owner, _digest, _frame_sha, _next_lane in prepared:
                if intent.source in synced_tokens:
                    continue
                _metric_enter_no_throw(_metrics, "pcm_fullfsync")
                self._fault("before_pcm_sync", intent)
                presync_metadata = _verify_descriptor_path(
                    owner, context=f"{intent.source} pre-sync canonical PCM"
                )
                presync_token = _descriptor_change_token(presync_metadata)
                if presync_token != written_tokens[intent.source]:
                    raise CaptureDurabilityRecoveryError(
                        "canonical PCM changed between batch append and strong sync"
                    )
                if not self._journal_epoch_active:
                    _strong_sync(owner.descriptor, self._durability_profile)
                synced_metadata = _verify_descriptor_path(
                    owner, context=f"{intent.source} synchronized canonical PCM"
                )
                synced_token = _descriptor_change_token(synced_metadata)
                if synced_token != presync_token:
                    raise CaptureDurabilityRecoveryError(
                        "canonical PCM changed during its batch strong sync"
                    )
                self._fault("after_pcm_sync", intent)
                postsync_metadata = _verify_descriptor_path(
                    owner, context=f"{intent.source} post-sync canonical PCM"
                )
                if _descriptor_change_token(postsync_metadata) != synced_token:
                    raise CaptureDurabilityRecoveryError(
                        "canonical PCM changed after its batch strong sync"
                    )
                synced_tokens[intent.source] = synced_token

            for intent, prior_lane, owner, _digest, frame_sha, _next_lane in prepared:
                _metric_enter_no_throw(_metrics, "pcm_readback")
                self._fault("before_pcm_readback", intent)
                synced_token = synced_tokens[intent.source]
                precas_metadata = _verify_descriptor_path(
                    owner, context=f"{intent.source} pre-HWM canonical PCM"
                )
                if _descriptor_change_token(precas_metadata) != synced_token:
                    raise CaptureDurabilityRecoveryError(
                        "canonical PCM changed before its batch HWM commit"
                    )
                actual_frame_digest = _hash_descriptor_range(
                    owner.descriptor,
                    prior_lane.canonical_byte_end,
                    len(intent.canonical_pcm),
                )
                if not hmac.compare_digest(actual_frame_digest.digest(), frame_sha):
                    raise CaptureDurabilityRecoveryError(
                        "canonical PCM batch frame read-back did not match its intent"
                    )
                readback_metadata = _verify_descriptor_path(
                    owner, context=f"{intent.source} read-back canonical PCM"
                )
                if _descriptor_change_token(readback_metadata) != synced_token:
                    raise CaptureDurabilityRecoveryError(
                        "canonical PCM changed during batch frame read-back"
                    )
                self._fault("after_pcm_readback", intent)
                owner.change_token = synced_token

            _metric_enter_no_throw(_metrics, "hwm_cas_readback")
            self._verify_pcm_authority(
                next_snapshot,
                lanes,
                context="pre-frame-batch-CAS canonical PCM",
            )
            self._fault("before_hwm_cas", intents)
            cas_invoked = True
            observed = store.compare_and_swap(snapshot.generation, next_snapshot)
        except CaptureHWMIndeterminateError as exc:
            raise _PoisonSignal(
                "frame batch HWM commit outcome is indeterminate", exc
            ) from exc
        except CaptureHWMPathAuthorityError as exc:
            raise _PoisonSignal(
                "frame batch commit lost HWM path authority", exc
            ) from exc
        except (
            CaptureHWMStaleOwnerError,
            CaptureHWMValidationError,
            CaptureHWMError,
        ) as exc:
            if _hwm_connection_indeterminate(store):
                raise _PoisonSignal(
                    "frame batch HWM connection became indeterminate", exc
                ) from exc
            self._rollback_frame_batch(prepared)
            raise CaptureDurabilityCommitError(
                "frame batch HWM precommit failed and PCM was rolled back"
            ) from exc
        except _PoisonSignal:
            raise
        except BaseException as exc:
            if cas_invoked:
                raise _PoisonSignal(
                    "frame batch HWM commit outcome is unclassified", exc
                ) from exc
            self._rollback_frame_batch(prepared)
            raise CaptureDurabilityCommitError(
                "frame batch precommit failed and PCM was rolled back"
            ) from exc
        if observed != next_snapshot:
            raise _PoisonSignal(
                "frame batch HWM exact readback mismatched",
                CaptureHWMIndeterminateError(
                    "frame batch CAS returned a different snapshot"
                ),
            )
        _metric_enter_no_throw(_metrics, "hwm_stable_checkpoint")
        try:
            self._verify_pcm_authority(
                observed, lanes, context="post-frame-batch-CAS canonical PCM"
            )
            self._fault("after_hwm_cas_readback", intents)
            self._verify_pcm_authority(
                observed, lanes, context="pre-frame-batch-receipt canonical PCM"
            )
            observed = store.collapse_for_stable_receipt(observed)
            self._verify_session_directory_authority()
            for receipt in receipts:
                self._fault("before_stable_receipt_publish", receipt)
        except BaseException as exc:
            raise _PoisonSignal(
                "frame batch PCM authority/publication was lost after exact commit",
                exc,
            ) from exc
        for _intent, _prior, owner, next_digest, _frame_sha, _next_lane in prepared:
            owner.digest = next_digest
        return receipts, observed

    def _handle_frame(
        self,
        store: CaptureHWMStore,
        snapshot: CaptureHWMSnapshot,
        lanes: dict[str, _LaneOwner],
        intent: CaptureFrameIntent,
        *,
        _metrics: _FrameMetricContext | None = None,
    ) -> tuple[StableCaptureReceipt, CaptureHWMSnapshot]:
        try:
            if intent.source in store.terminal_sources():
                raise CaptureDurabilityLifecycleError(
                    "capture frames are closed after terminal evidence"
                )
        except CaptureDurabilityLifecycleError:
            raise
        except BaseException as exc:
            raise _PoisonSignal(
                "terminal evidence authority could not be verified",
                exc,
            ) from exc
        prior_lane, owner = self._validate_frame(snapshot, lanes, intent)
        metadata = _verify_descriptor_path(
            owner, context=f"{intent.source} canonical PCM"
        )
        if metadata.st_size != prior_lane.canonical_byte_end:
            raise _PoisonSignal(
                "live canonical PCM length diverged from its HWM",
                CaptureDurabilityRecoveryError(
                    "live PCM has an unauthorised tail or missing prefix"
                ),
            )
        try:
            _verify_descriptor_unchanged(
                owner, metadata, context=f"{intent.source} canonical PCM"
            )
        except BaseException as exc:
            raise _PoisonSignal(
                "live canonical PCM changed behind its cumulative digest",
                exc,
            ) from exc
        next_digest = owner.digest.copy()
        next_digest.update(intent.canonical_pcm)
        prefix_sha256 = next_digest.hexdigest()
        frame_sha256 = hashlib.sha256(intent.canonical_pcm).digest()
        next_lane = CaptureLaneSnapshot(
            source=intent.source,
            present=True,
            stream_epoch=intent.stream_epoch,
            lease_incarnation=intent.lease_incarnation,
            inclusive_sequence=intent.sequence,
            helper_wire_sample_end=intent.helper_wire_sample_end,
            canonical_sample_end=intent.canonical_sample_end,
            canonical_byte_end=(
                intent.canonical_sample_end * CANONICAL_SAMPLE_WIDTH_BYTES
            ),
            canonical_prefix_sha256=prefix_sha256,
            prior_terminal_evidence_sha256=(prior_lane.prior_terminal_evidence_sha256),
            alignment=intent.alignment,
            alignment_unavailable=intent.alignment_unavailable,
        )
        next_snapshot = _replace_lane(
            dataclasses.replace(snapshot, generation=snapshot.generation + 1),
            intent.source,
            next_lane,
        )
        # Construct every fallible Python object before mutating the file.  On
        # a successful CAS only in-memory pointer publication remains.
        receipt = StableCaptureReceipt(
            session_id=next_snapshot.session_id,
            recorder_incarnation=next_snapshot.recorder_incarnation,
            generation=next_snapshot.generation,
            source=intent.source,
            stream_epoch=intent.stream_epoch,
            lease_incarnation=intent.lease_incarnation,
            sequence=intent.sequence,
            helper_wire_sample_start=intent.helper_wire_sample_start,
            helper_wire_sample_end=intent.helper_wire_sample_end,
            canonical_sample_start=intent.canonical_sample_start,
            canonical_sample_end=intent.canonical_sample_end,
            canonical_byte_end=next_lane.canonical_byte_end,
            canonical_prefix_sha256=prefix_sha256,
            snapshot_sha256=next_snapshot.sha256(),
            durability_profile=self._durability_profile,
            power_loss_contract=(self._durability_profile.supports_power_loss_contract),
            receipt_mode=self._receipt_mode,
        )
        cas_invoked = False
        try:
            _metric_enter_no_throw(_metrics, "pcm_append")
            self._fault("before_pcm_write", intent)
            prewrite_metadata = _verify_descriptor_path(
                owner, context=f"{intent.source} pre-write canonical PCM"
            )
            if prewrite_metadata.st_size != prior_lane.canonical_byte_end:
                raise CaptureDurabilityRecoveryError(
                    "canonical PCM changed before its append"
                )
            _verify_descriptor_unchanged(
                owner,
                prewrite_metadata,
                context=f"{intent.source} pre-write canonical PCM",
            )
            observed_offset = _seek_descriptor(
                owner.descriptor, prior_lane.canonical_byte_end, os.SEEK_SET
            )
            if observed_offset != prior_lane.canonical_byte_end:
                raise OSError("canonical PCM did not seek to its append boundary")
            _write_all(owner.descriptor, intent.canonical_pcm)
            written_metadata = _verify_descriptor_path(
                owner, context=f"{intent.source} written canonical PCM"
            )
            if written_metadata.st_size != next_lane.canonical_byte_end:
                raise OSError("canonical PCM full write length did not read back")
            written_token = _descriptor_change_token(written_metadata)
            self._fault("after_pcm_write", intent)
            postwrite_metadata = _verify_descriptor_path(
                owner, context=f"{intent.source} post-write canonical PCM"
            )
            if _descriptor_change_token(postwrite_metadata) != written_token:
                raise CaptureDurabilityRecoveryError(
                    "canonical PCM changed after its append"
                )
            _metric_enter_no_throw(_metrics, "pcm_fullfsync")
            self._fault("before_pcm_sync", intent)
            presync_metadata = _verify_descriptor_path(
                owner, context=f"{intent.source} pre-sync canonical PCM"
            )
            if _descriptor_change_token(presync_metadata) != written_token:
                raise CaptureDurabilityRecoveryError(
                    "canonical PCM changed before its strong sync"
                )
            if not self._journal_epoch_active:
                _strong_sync(owner.descriptor, self._durability_profile)
            synced_metadata = _verify_descriptor_path(
                owner, context=f"{intent.source} synchronized canonical PCM"
            )
            synced_token = _descriptor_change_token(synced_metadata)
            if synced_token != written_token:
                raise CaptureDurabilityRecoveryError(
                    "canonical PCM changed during its strong sync"
                )
            self._fault("after_pcm_sync", intent)
            postsync_metadata = _verify_descriptor_path(
                owner, context=f"{intent.source} post-sync canonical PCM"
            )
            if _descriptor_change_token(postsync_metadata) != synced_token:
                raise CaptureDurabilityRecoveryError(
                    "canonical PCM changed after its strong sync"
                )
            _metric_enter_no_throw(_metrics, "pcm_readback")
            self._fault("before_hwm_cas", intent)
            precas_metadata = _verify_descriptor_path(
                owner, context=f"{intent.source} pre-HWM canonical PCM"
            )
            if _descriptor_change_token(precas_metadata) != synced_token:
                raise CaptureDurabilityRecoveryError(
                    "canonical PCM changed before its HWM commit"
                )
            actual_frame_digest = _hash_descriptor_range(
                owner.descriptor,
                prior_lane.canonical_byte_end,
                len(intent.canonical_pcm),
            )
            if not hmac.compare_digest(
                actual_frame_digest.digest(),
                frame_sha256,
            ):
                raise CaptureDurabilityRecoveryError(
                    "canonical PCM frame read-back did not match its intent"
                )
            readback_metadata = _verify_descriptor_path(
                owner, context=f"{intent.source} read-back canonical PCM"
            )
            if _descriptor_change_token(readback_metadata) != synced_token:
                raise CaptureDurabilityRecoveryError(
                    "canonical PCM changed during bounded frame read-back"
                )
            # The prior prefix was fully authenticated at recovery/creation;
            # its metadata generation stayed fixed through this operation and
            # the only new, size-bounded frame was read back byte-exactly.
            owner.change_token = synced_token
            _metric_enter_no_throw(_metrics, "hwm_cas_readback")
            cas_invoked = True
            observed = store.compare_and_swap(snapshot.generation, next_snapshot)
        except CaptureHWMIndeterminateError as exc:
            raise _PoisonSignal(
                "frame HWM commit outcome is indeterminate", exc
            ) from exc
        except CaptureHWMPathAuthorityError as exc:
            raise _PoisonSignal("frame commit lost HWM path authority", exc) from exc
        except (
            CaptureHWMStaleOwnerError,
            CaptureHWMValidationError,
            CaptureHWMError,
        ) as exc:
            if _hwm_connection_indeterminate(store):
                raise _PoisonSignal(
                    "frame HWM connection became indeterminate", exc
                ) from exc
            self._rollback_frame(owner, prior_lane)
            raise CaptureDurabilityCommitError(
                "frame HWM precommit failed and PCM was rolled back"
            ) from exc
        except _PoisonSignal:
            raise
        except BaseException as exc:
            if cas_invoked:
                raise _PoisonSignal(
                    "frame HWM commit outcome is unclassified", exc
                ) from exc
            self._rollback_frame(owner, prior_lane)
            raise CaptureDurabilityCommitError(
                "frame precommit failed and PCM was rolled back"
            ) from exc
        if observed != next_snapshot:
            raise _PoisonSignal(
                "frame HWM exact readback mismatched",
                CaptureHWMIndeterminateError("frame CAS returned a different snapshot"),
            )
        _metric_enter_no_throw(_metrics, "hwm_stable_checkpoint")
        try:
            # The HWM is already committed, so any PCM pathname/inode/link
            # loss from here onward is indeterminate. Verify immediately after
            # CAS and once more at the final pre-receipt boundary.
            self._verify_pcm_authority(
                observed, lanes, context="post-frame-CAS canonical PCM"
            )
            self._fault("after_hwm_cas_readback", intent)
            self._verify_pcm_authority(
                observed, lanes, context="pre-frame-receipt canonical PCM"
            )
            observed = store.collapse_for_stable_receipt(observed)
            self._verify_session_directory_authority()
            self._fault("before_stable_receipt_publish", receipt)
        except BaseException as exc:
            # The exact next HWM is authoritative, so rolling PCM back here
            # would corrupt its committed prefix.  A real crash at this point
            # is resolved by recovery; an injected interruption follows the
            # same fail-closed path.
            raise _PoisonSignal(
                "frame PCM authority/publication was lost after exact commit",
                exc,
            ) from exc
        owner.digest = next_digest
        return receipt, observed

    def _handle_lifecycle(
        self,
        store: CaptureHWMStore,
        snapshot: CaptureHWMSnapshot,
        lanes: dict[str, _LaneOwner],
        intent: CaptureLifecycleIntent,
    ) -> tuple[CaptureLifecycleReceipt, CaptureHWMSnapshot]:
        self._validate_binding(
            snapshot,
            session_id=intent.session_id,
            recorder_incarnation=intent.recorder_incarnation,
        )
        expected_prior = {
            CaptureLifecycle.DRAINING: CaptureLifecycle.OPEN,
            CaptureLifecycle.SEALED: CaptureLifecycle.DRAINING,
        }[intent.target]
        if snapshot.lifecycle is not expected_prior:
            raise CaptureDurabilityLifecycleError(
                f"{intent.target.value} requires {expected_prior.value} authority"
            )
        next_snapshot = dataclasses.replace(
            snapshot,
            generation=snapshot.generation + 1,
            lifecycle=intent.target,
        )
        try:
            observed = store.compare_and_swap(snapshot.generation, next_snapshot)
        except CaptureHWMIndeterminateError as exc:
            raise _PoisonSignal("lifecycle HWM outcome is indeterminate", exc) from exc
        except CaptureHWMPathAuthorityError as exc:
            raise _PoisonSignal(
                "lifecycle commit lost HWM path authority", exc
            ) from exc
        except (
            CaptureHWMStaleOwnerError,
            CaptureHWMValidationError,
            CaptureHWMError,
        ) as exc:
            if _hwm_connection_indeterminate(store):
                raise _PoisonSignal(
                    "lifecycle HWM connection became indeterminate", exc
                ) from exc
            raise
        except BaseException as exc:
            raise _PoisonSignal("lifecycle HWM outcome is unclassified", exc) from exc
        if observed != next_snapshot:
            raise _PoisonSignal(
                "lifecycle HWM exact readback mismatched",
                CaptureHWMIndeterminateError(
                    "lifecycle CAS returned a different snapshot"
                ),
            )
        try:
            self._verify_pcm_authority(
                observed, lanes, context="post-lifecycle-CAS canonical PCM"
            )
            self._fault("after_lifecycle_cas_readback", intent)
            self._verify_pcm_authority(
                observed, lanes, context="pre-lifecycle-receipt canonical PCM"
            )
            observed = store.collapse_for_stable_receipt(observed)
            self._verify_session_directory_authority()
        except BaseException as exc:
            raise _PoisonSignal(
                "lifecycle PCM authority was lost after HWM commit",
                exc,
            ) from exc
        receipt = CaptureLifecycleReceipt(
            session_id=observed.session_id,
            recorder_incarnation=observed.recorder_incarnation,
            generation=observed.generation,
            lifecycle=observed.lifecycle,
            snapshot_sha256=observed.sha256(),
            durability_profile=self._durability_profile,
            power_loss_contract=(self._durability_profile.supports_power_loss_contract),
            receipt_mode=self._receipt_mode,
        )
        return receipt, observed

    def _handle_stop(
        self,
        store: CaptureHWMStore,
        snapshot: CaptureHWMSnapshot,
        lanes: dict[str, _LaneOwner],
        command: _StopCommand,
    ) -> tuple[CaptureLifecycleReceipt, CaptureHWMSnapshot]:
        """Commit both lifecycle barriers as one FIFO control operation."""
        self._validate_binding(
            snapshot,
            session_id=command.session_id,
            recorder_incarnation=command.recorder_incarnation,
        )
        if snapshot.lifecycle is not CaptureLifecycle.OPEN:
            raise CaptureDurabilityLifecycleError(
                "capture Stop requires OPEN authority"
            )
        draining_intent = CaptureLifecycleIntent(
            session_id=command.session_id,
            recorder_incarnation=command.recorder_incarnation,
            target=CaptureLifecycle.DRAINING,
        )
        _, drained = self._handle_lifecycle(store, snapshot, lanes, draining_intent)
        # Publish the durable intermediate state immediately. If sealing then
        # fails, neither close nor a retry may pretend that OPEN survived.
        self._publish_snapshot(drained)
        sealing_intent = CaptureLifecycleIntent(
            session_id=command.session_id,
            recorder_incarnation=command.recorder_incarnation,
            target=CaptureLifecycle.SEALED,
        )
        try:
            return self._handle_lifecycle(store, drained, lanes, sealing_intent)
        except _PoisonSignal:
            raise
        except BaseException as exc:
            raise _PoisonSignal(
                "capture Stop failed after DRAINING became durable",
                exc,
            ) from exc

    def _handle_read(
        self,
        store: CaptureHWMStore,
        snapshot: CaptureHWMSnapshot,
    ) -> CaptureHWMSnapshot:
        try:
            observed = store.read()
        except CaptureHWMIndeterminateError as exc:
            raise _PoisonSignal("capture HWM became indeterminate", exc) from exc
        except CaptureHWMPathAuthorityError as exc:
            raise _PoisonSignal("capture HWM path authority was lost", exc) from exc
        if observed != snapshot:
            raise _PoisonSignal(
                "capture HWM changed outside its coordinator",
                CaptureHWMIndeterminateError("in-memory and stored snapshots differ"),
            )
        return observed

    def _fail_queued_commands(self, error: BaseException) -> None:
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            try:
                if not isinstance(command, (_StopCommand, _CloseCommand)):
                    with self._state_lock:
                        self._normal_pending -= 1
                command.future.set_exception(error)
            finally:
                self._commands.task_done()

    def _close_worker_resources(
        self,
        store: CaptureHWMStore | None,
        lanes: dict[str, _LaneOwner],
        *,
        poisoned: bool,
    ) -> None:
        first_error: BaseException | None = None
        for source in sorted(lanes):
            owner = lanes[source]
            if not poisoned:
                try:
                    metadata = _verify_descriptor_path(
                        owner, context=f"{source} canonical PCM at close"
                    )
                    _verify_descriptor_unchanged(
                        owner,
                        metadata,
                        context=f"{source} canonical PCM at close",
                    )
                    _strong_sync(owner.descriptor, self._durability_profile)
                    metadata = _verify_descriptor_path(
                        owner, context=f"{source} synchronized PCM at close"
                    )
                    _verify_descriptor_unchanged(
                        owner,
                        metadata,
                        context=f"{source} synchronized PCM at close",
                    )
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
            try:
                _close_descriptor(owner.descriptor)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        lanes.clear()
        if store is not None:
            try:
                store.close()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise CaptureDurabilityError(
                "capture durability descriptor cleanup failed"
            ) from first_error


__all__ = [
    "CANONICAL_SAMPLE_WIDTH_BYTES",
    "CAPTURE_DURABILITY_CLOSE_TIMEOUT_SECONDS",
    "CAPTURE_DURABILITY_MAX_QUEUE_CAPACITY",
    "CAPTURE_DURABILITY_QUEUE_CAPACITY",
    "CAPTURE_DURABILITY_STARTUP_TIMEOUT_SECONDS",
    "CaptureDurabilityClosed",
    "CaptureDurabilityCommitError",
    "CaptureDurabilityCoordinator",
    "CaptureDurabilityError",
    "CaptureDurabilityLifecycleError",
    "CaptureDurabilityPoisoned",
    "CaptureDurabilityQueueFull",
    "CaptureDurabilityRecoveryError",
    "CaptureDurabilityTimeout",
    "CaptureDurabilityValidationError",
    "CaptureFrameIntent",
    "CaptureLaneAdmissionIntent",
    "CaptureLaneAdmissionReceipt",
    "CaptureLaneTerminalIntent",
    "CaptureLaneTerminalReceipt",
    "CaptureLifecycleIntent",
    "CaptureLifecycleReceipt",
    "NonCancellingFuture",
    "StableCaptureReceipt",
]
