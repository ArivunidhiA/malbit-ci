"""Isolated, receipt-fenced speculative capture processing.

This module owns no canonical state.  It does not import the live Pipeline,
recorders, journals, UI transport, ASR, MT, cues, or open-item machinery.  A
caller may offer immutable protocol-v3 PCM to a replaceable preview engine,
but the opaque result remains quarantined here until the caller supplies the
exact stable-storage receipt *after* delivering the helper ACK.

The feature is strictly default-off.  ``create_capture_preview_manager``
always returns a manager. With its default options the manager admits no
work, starts no threads, and never invokes the supplied engine factory.
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses
import enum
import hashlib
import queue
import threading
import uuid
from collections.abc import Callable
from typing import Any, Protocol

from capture_durability import StableCaptureReceipt
from capture_hwm import receipt_contract_valid


DEFAULT_MAX_PENDING = 2
MAX_PENDING_HARD_LIMIT = 32
_SOURCES = frozenset({"mic", "system"})
_MAX_U64 = (1 << 64) - 1
_MAX_I63 = (1 << 63) - 1
_STOP = object()


class CapturePreviewError(RuntimeError):
    """Base error for invalid preview-only operations."""


class CapturePreviewValidationError(CapturePreviewError, ValueError):
    """An identity, PCM, or receipt violated the exact contract."""


class CapturePreviewConfigurationError(CapturePreviewError):
    """The opt-in preview path was enabled without a usable engine."""


class CapturePreviewAdmission(enum.Enum):
    DISABLED = "disabled"
    ACCEPTED = "accepted"
    ALREADY_ADMITTED = "already_admitted"
    ALREADY_RESOLVED = "already_resolved"
    BYPASSED_FULL = "bypassed_full"
    BYPASSED_WORKER_BUSY = "bypassed_worker_busy"
    REJECTED_GENERATION = "rejected_generation"


class CapturePreviewActivation(enum.Enum):
    DISABLED = "disabled"
    ACTIVATED = "activated"
    ALREADY_ACTIVE = "already_active"
    REPLACED = "replaced"
    CONFLICT = "conflict"
    REJECTED_STALE = "rejected_stale"


class CapturePreviewResolution(enum.Enum):
    SETTLED = "settled"
    ALREADY_SETTLED = "already_settled"
    ABORTED = "aborted"
    ALREADY_ABORTED = "already_aborted"
    NOT_READY = "not_ready"
    OUT_OF_ORDER = "out_of_order"
    RECEIPT_MISMATCH = "receipt_mismatch"
    PREVIEW_FAILED = "preview_failed"
    UNKNOWN_TOKEN = "unknown_token"
    DISABLED = "disabled"


class CapturePreviewAbortReason(enum.Enum):
    STORAGE_FAILED = "storage_failed"
    STORAGE_AMBIGUOUS = "storage_ambiguous"
    RECEIPT_MISMATCH = "receipt_mismatch"
    ACK_FAILED = "ack_failed"
    SESSION_ROTATED = "session_rotated"
    SETTLE_FAILED = "settle_failed"
    PREVIEW_FAILED = "preview_failed"
    GENERATION_REPLACED = "generation_replaced"
    CLOSED = "closed"


def _plain_int(value: Any, name: str, *, maximum: int = _MAX_I63) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise CapturePreviewValidationError(f"{name} must be an integer")
    if value < 0 or value > maximum:
        raise CapturePreviewValidationError(
            f"{name} is outside its valid range"
        )
    return value


def _canonical_uuid(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise CapturePreviewValidationError(f"{name} must be a UUID string")
    try:
        normalized = str(uuid.UUID(value))
    except (AttributeError, ValueError) as exc:
        raise CapturePreviewValidationError(
            f"{name} is not a valid UUID"
        ) from exc
    if value != normalized:
        raise CapturePreviewValidationError(f"{name} must be canonical")
    return value


@dataclasses.dataclass(frozen=True, slots=True)
class CapturePreviewGeneration:
    """Exact ownership boundary for one mic/system helper generation."""

    session_id: str
    source: str
    stream_epoch: int
    recorder_incarnation: str
    lease_incarnation: str

    def __post_init__(self) -> None:
        _canonical_uuid(self.session_id, "session_id")
        if not isinstance(self.source, str) or self.source not in _SOURCES:
            raise CapturePreviewValidationError(
                "source must be exactly 'mic' or 'system'"
            )
        _plain_int(self.stream_epoch, "stream_epoch", maximum=_MAX_U64)
        _canonical_uuid(self.recorder_incarnation, "recorder_incarnation")
        _canonical_uuid(self.lease_incarnation, "lease_incarnation")


@dataclasses.dataclass(frozen=True, slots=True, init=False)
class CapturePreviewToken:
    """Unforgeable-by-construction identity for one immutable PCM frame.

    The constructor accepts the frame bytes, validates their exact canonical
    bounds, and stores only their SHA-256.  ``try_submit`` receives the bytes
    again and verifies the digest before the worker may see them.
    """

    session_id: str
    source: str
    stream_epoch: int
    sequence: int
    recorder_incarnation: str
    lease_incarnation: str
    helper_wire_sample_start: int
    helper_wire_sample_end: int
    canonical_sample_start: int
    canonical_sample_end: int
    pcm_sha256: str

    def __init__(
        self,
        *,
        session_id: str,
        source: str,
        stream_epoch: int,
        sequence: int,
        recorder_incarnation: str,
        lease_incarnation: str,
        helper_wire_sample_start: int,
        helper_wire_sample_end: int,
        canonical_sample_start: int,
        canonical_sample_end: int,
        canonical_pcm: bytes,
    ) -> None:
        session_id = _canonical_uuid(session_id, "session_id")
        recorder_incarnation = _canonical_uuid(
            recorder_incarnation, "recorder_incarnation"
        )
        lease_incarnation = _canonical_uuid(
            lease_incarnation, "lease_incarnation"
        )
        if not isinstance(source, str) or source not in _SOURCES:
            raise CapturePreviewValidationError(
                "source must be exactly 'mic' or 'system'"
            )
        stream_epoch = _plain_int(
            stream_epoch, "stream_epoch", maximum=_MAX_U64
        )
        sequence = _plain_int(sequence, "sequence")
        helper_wire_sample_start = _plain_int(
            helper_wire_sample_start, "helper_wire_sample_start"
        )
        helper_wire_sample_end = _plain_int(
            helper_wire_sample_end, "helper_wire_sample_end"
        )
        if helper_wire_sample_end <= helper_wire_sample_start:
            raise CapturePreviewValidationError(
                "helper wire sample bounds must advance"
            )
        canonical_sample_start = _plain_int(
            canonical_sample_start,
            "canonical_sample_start",
            maximum=_MAX_I63 // 2,
        )
        canonical_sample_end = _plain_int(
            canonical_sample_end,
            "canonical_sample_end",
            maximum=_MAX_I63 // 2,
        )
        if canonical_sample_end <= canonical_sample_start:
            raise CapturePreviewValidationError(
                "canonical sample bounds must advance"
            )
        if type(canonical_pcm) is not bytes:
            raise CapturePreviewValidationError(
                "canonical_pcm must be exact immutable bytes"
            )
        expected_bytes = (canonical_sample_end - canonical_sample_start) * 2
        if len(canonical_pcm) != expected_bytes:
            raise CapturePreviewValidationError(
                "canonical PCM length does not match its exact sample bounds"
            )
        object.__setattr__(self, "session_id", session_id)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "stream_epoch", stream_epoch)
        object.__setattr__(self, "sequence", sequence)
        object.__setattr__(
            self, "recorder_incarnation", recorder_incarnation
        )
        object.__setattr__(self, "lease_incarnation", lease_incarnation)
        object.__setattr__(
            self, "helper_wire_sample_start", helper_wire_sample_start
        )
        object.__setattr__(
            self, "helper_wire_sample_end", helper_wire_sample_end
        )
        object.__setattr__(
            self, "canonical_sample_start", canonical_sample_start
        )
        object.__setattr__(self, "canonical_sample_end", canonical_sample_end)
        object.__setattr__(
            self, "pcm_sha256", hashlib.sha256(canonical_pcm).hexdigest()
        )

    @property
    def generation(self) -> CapturePreviewGeneration:
        return CapturePreviewGeneration(
            session_id=self.session_id,
            source=self.source,
            stream_epoch=self.stream_epoch,
            recorder_incarnation=self.recorder_incarnation,
            lease_incarnation=self.lease_incarnation,
        )


@dataclasses.dataclass(frozen=True, slots=True)
class CapturePreviewSettleResult:
    resolution: CapturePreviewResolution
    output: object | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class CapturePreviewSnapshot:
    enabled: bool
    closed: bool
    active_generations: int
    pending: int
    ready: int
    failed: int
    live_workers: int
    workers_started: int


class CapturePreviewEngine(Protocol):
    """Replaceable engine whose return value stays quarantined in manager."""

    def process(self, token: CapturePreviewToken, canonical_pcm: bytes) -> object:
        ...


CapturePreviewEngineFactory = Callable[
    [CapturePreviewGeneration],
    CapturePreviewEngine | Callable[[CapturePreviewToken, bytes], object],
]


class _EntryState(enum.Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


@dataclasses.dataclass(slots=True)
class _Entry:
    token: CapturePreviewToken
    state: _EntryState = _EntryState.PENDING
    output: object | None = None
    error_type: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class _Work:
    token: CapturePreviewToken
    pcm: bytes


class _LaneState:
    """One disposable engine and bounded FIFO for one exact generation."""

    __slots__ = (
        "generation",
        "factory",
        "queue",
        "entries",
        "order",
        "resolved",
        "retired",
        "worker",
        "engine",
    )

    def __init__(
        self,
        generation: CapturePreviewGeneration,
        factory: CapturePreviewEngineFactory,
        capacity: int,
    ) -> None:
        self.generation = generation
        self.factory = factory
        self.queue: queue.Queue[_Work | object] = queue.Queue(maxsize=capacity)
        self.entries: dict[CapturePreviewToken, _Entry] = {}
        self.order: collections.deque[CapturePreviewToken] = collections.deque()
        self.resolved: collections.OrderedDict[
            CapturePreviewToken, CapturePreviewResolution
        ] = collections.OrderedDict()
        self.retired = False
        self.worker: threading.Thread | None = None
        self.engine = None


class CapturePreviewManager:
    """Bounded non-authoritative preview admission and resolution manager."""

    def __init__(
        self,
        *,
        enabled: bool,
        engine_factory: CapturePreviewEngineFactory | None,
        max_pending: int = DEFAULT_MAX_PENDING,
    ) -> None:
        if not isinstance(enabled, bool):
            raise CapturePreviewConfigurationError("enabled must be boolean")
        max_pending = _plain_int(
            max_pending, "max_pending", maximum=MAX_PENDING_HARD_LIMIT
        )
        if max_pending < 1:
            raise CapturePreviewConfigurationError(
                "max_pending must be at least one"
            )
        if enabled and not callable(engine_factory):
            raise CapturePreviewConfigurationError(
                "enabled capture preview requires an engine factory"
            )
        self.enabled = enabled
        self.max_pending = max_pending
        self._factory = engine_factory
        self._lock = threading.RLock()
        # Exactly one explicitly activated generation per physical lane.
        # try_submit never rotates this authority; activate_generation uses an
        # exact compare-and-swap plus retired-generation tombstones.
        self._lanes: dict[str, _LaneState] = {}
        self._resolved: collections.OrderedDict[
            CapturePreviewToken, CapturePreviewResolution
        ] = collections.OrderedDict()
        self._retired_generations: collections.OrderedDict[
            CapturePreviewGeneration, None
        ] = collections.OrderedDict()
        self._closed = False
        self._live_workers: dict[str, threading.Thread] = {}
        self._workers_started = 0

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def snapshot(self) -> CapturePreviewSnapshot:
        with self._lock:
            entries = [
                entry
                for state in self._lanes.values()
                for entry in state.entries.values()
            ]
            return CapturePreviewSnapshot(
                enabled=self.enabled,
                closed=self._closed,
                active_generations=sum(
                    not state.retired for state in self._lanes.values()
                ),
                pending=sum(
                    entry.state in {_EntryState.PENDING, _EntryState.PROCESSING}
                    for entry in entries
                ),
                ready=sum(entry.state is _EntryState.READY for entry in entries),
                failed=sum(entry.state is _EntryState.FAILED for entry in entries),
                live_workers=sum(
                    worker.is_alive()
                    for worker in self._live_workers.values()
                ),
                workers_started=self._workers_started,
            )

    def try_submit(
        self, token: CapturePreviewToken, canonical_pcm: bytes
    ) -> CapturePreviewAdmission:
        """Try to enqueue exact PCM without waiting or replacing older work."""
        with self._lock:
            if not self.enabled or self._closed:
                return CapturePreviewAdmission.DISABLED
        self._validate_submission(token, canonical_pcm)
        with self._lock:
            if not self.enabled or self._closed:
                return CapturePreviewAdmission.DISABLED
            state = self._lanes.get(token.source)
            resolved = self._resolved.get(token)
            if resolved is not None:
                return CapturePreviewAdmission.ALREADY_RESOLVED
            if (
                state is None
                or state.retired
                or state.generation != token.generation
            ):
                return CapturePreviewAdmission.REJECTED_GENERATION
            if token in state.entries:
                return CapturePreviewAdmission.ALREADY_ADMITTED
            if len(state.entries) >= self.max_pending:
                return CapturePreviewAdmission.BYPASSED_FULL
            live_worker = self._live_workers.get(token.source)
            if live_worker is not None and not live_worker.is_alive():
                self._live_workers.pop(token.source, None)
                live_worker = None
            if state.worker is None and live_worker is not None:
                # A retired generation's untrusted engine is still blocked.
                # Never accumulate workers across rotations; speculative work
                # for this newer generation is simply bypassed.
                return CapturePreviewAdmission.BYPASSED_WORKER_BUSY
            entry = _Entry(token=token)
            state.entries[token] = entry
            state.order.append(token)
            try:
                state.queue.put_nowait(_Work(token, canonical_pcm))
            except queue.Full as exc:  # defensive: entries and queue share cap
                state.order.pop()
                state.entries.pop(token, None)
                raise CapturePreviewError(
                    "preview queue contradicted its bounded admission ledger"
                ) from exc
            if state.worker is None:
                worker = threading.Thread(
                    target=self._worker,
                    args=(state,),
                    name=f"malbit-capture-preview-{token.source}",
                    daemon=True,
                )
                state.worker = worker
                self._live_workers[token.source] = worker
                self._workers_started += 1
                try:
                    worker.start()
                except BaseException:
                    self._live_workers.pop(token.source, None)
                    state.worker = None
                    state.order.pop()
                    state.entries.pop(token, None)
                    with contextlib.suppress(queue.Empty):
                        state.queue.get_nowait()
                    raise
            return CapturePreviewAdmission.ACCEPTED

    def settle(
        self,
        token: CapturePreviewToken,
        receipt: StableCaptureReceipt,
    ) -> CapturePreviewSettleResult:
        """Release one ready result after an exact typed stable receipt.

        The caller is responsible for invoking this only after the canonical
        helper ACK succeeds. A result is returned at most once; repeat calls
        are idempotent and carry no output.
        """
        with self._lock:
            if not self.enabled or self._closed:
                return CapturePreviewSettleResult(
                    CapturePreviewResolution.DISABLED
                )
        if type(token) is not CapturePreviewToken:
            raise CapturePreviewValidationError(
                "settle requires an exact CapturePreviewToken"
            )
        with self._lock:
            if not self.enabled or self._closed:
                return CapturePreviewSettleResult(
                    CapturePreviewResolution.DISABLED
                )
            resolved = self._resolved.get(token)
            if resolved is CapturePreviewResolution.SETTLED:
                return CapturePreviewSettleResult(
                    CapturePreviewResolution.ALREADY_SETTLED
                )
            if resolved is CapturePreviewResolution.ABORTED:
                return CapturePreviewSettleResult(
                    CapturePreviewResolution.ALREADY_ABORTED
                )
            state = self._matching_state_locked(token)
            if state is None:
                return CapturePreviewSettleResult(
                    CapturePreviewResolution.UNKNOWN_TOKEN
                )
            if not self._receipt_matches(token, receipt):
                self._retire_state_locked(
                    state, CapturePreviewAbortReason.RECEIPT_MISMATCH
                )
                return CapturePreviewSettleResult(
                    CapturePreviewResolution.RECEIPT_MISMATCH
                )
            if not state.order or state.order[0] != token:
                return CapturePreviewSettleResult(
                    CapturePreviewResolution.OUT_OF_ORDER
                )
            entry = state.entries.get(token)
            if entry is None:
                return CapturePreviewSettleResult(
                    CapturePreviewResolution.UNKNOWN_TOKEN
                )
            if entry.state is _EntryState.FAILED:
                self._retire_state_locked(
                    state, CapturePreviewAbortReason.PREVIEW_FAILED
                )
                return CapturePreviewSettleResult(
                    CapturePreviewResolution.PREVIEW_FAILED
                )
            if entry.state is not _EntryState.READY:
                return CapturePreviewSettleResult(
                    CapturePreviewResolution.NOT_READY
                )
            output = entry.output
            entry.output = None
            state.order.popleft()
            state.entries.pop(token, None)
            self._record_resolution_locked(
                state, token, CapturePreviewResolution.SETTLED
            )
            return CapturePreviewSettleResult(
                CapturePreviewResolution.SETTLED, output
            )

    def abort(
        self,
        token: CapturePreviewToken,
        reason: CapturePreviewAbortReason,
    ) -> CapturePreviewResolution:
        """Idempotently discard a token and its generation's speculative state."""
        with self._lock:
            if not self.enabled or self._closed:
                return CapturePreviewResolution.DISABLED
        if type(token) is not CapturePreviewToken:
            raise CapturePreviewValidationError(
                "abort requires an exact CapturePreviewToken"
            )
        if type(reason) is not CapturePreviewAbortReason:
            raise CapturePreviewValidationError(
                "abort reason must be a CapturePreviewAbortReason"
            )
        with self._lock:
            if not self.enabled or self._closed:
                return CapturePreviewResolution.DISABLED
            resolved = self._resolved.get(token)
            if resolved is CapturePreviewResolution.SETTLED:
                return CapturePreviewResolution.ALREADY_SETTLED
            if resolved is CapturePreviewResolution.ABORTED:
                return CapturePreviewResolution.ALREADY_ABORTED
            state = self._matching_state_locked(token)
            if state is None:
                return CapturePreviewResolution.UNKNOWN_TOKEN
            if token not in state.entries:
                return CapturePreviewResolution.UNKNOWN_TOKEN
            self._retire_state_locked(state, reason)
            return CapturePreviewResolution.ABORTED

    def activate_generation(
        self,
        generation: CapturePreviewGeneration,
        *,
        expected_current: CapturePreviewGeneration | None = None,
    ) -> CapturePreviewActivation:
        """CAS-publish the only generation allowed to submit on its lane.

        A rotation must name the exact generation it replaces. Retired exact
        generations are tombstoned, so a delayed A activation cannot evict B.
        """
        with self._lock:
            if not self.enabled or self._closed:
                return CapturePreviewActivation.DISABLED
        if type(generation) is not CapturePreviewGeneration:
            raise CapturePreviewValidationError(
                "activation requires an exact CapturePreviewGeneration"
            )
        if (
            expected_current is not None
            and type(expected_current) is not CapturePreviewGeneration
        ):
            raise CapturePreviewValidationError(
                "expected_current must be an exact CapturePreviewGeneration"
            )
        with self._lock:
            if not self.enabled or self._closed:
                return CapturePreviewActivation.DISABLED
            if generation in self._retired_generations:
                return CapturePreviewActivation.REJECTED_STALE
            current = self._lanes.get(generation.source)
            if current is not None and current.retired:
                current = None
            if current is not None and current.generation == generation:
                return CapturePreviewActivation.ALREADY_ACTIVE
            if current is None:
                if expected_current is not None:
                    return CapturePreviewActivation.CONFLICT
                outcome = CapturePreviewActivation.ACTIVATED
            else:
                if expected_current != current.generation:
                    return CapturePreviewActivation.CONFLICT
                self._retire_state_locked(
                    current, CapturePreviewAbortReason.GENERATION_REPLACED
                )
                self._remember_retired_generation_locked(current.generation)
                outcome = CapturePreviewActivation.REPLACED
            assert self._factory is not None
            self._lanes[generation.source] = _LaneState(
                generation,
                self._factory,
                self.max_pending,
            )
            return outcome

    def retire_generation(
        self,
        generation: CapturePreviewGeneration,
        reason: CapturePreviewAbortReason,
    ) -> CapturePreviewResolution:
        """Retire only the exact active generation; stale callers are inert."""
        with self._lock:
            if not self.enabled or self._closed:
                return CapturePreviewResolution.DISABLED
        if type(generation) is not CapturePreviewGeneration:
            raise CapturePreviewValidationError(
                "retirement requires an exact CapturePreviewGeneration"
            )
        if type(reason) is not CapturePreviewAbortReason:
            raise CapturePreviewValidationError(
                "retirement reason must be a CapturePreviewAbortReason"
            )
        with self._lock:
            if not self.enabled or self._closed:
                return CapturePreviewResolution.DISABLED
            current = self._lanes.get(generation.source)
            if current is None or current.generation != generation:
                return CapturePreviewResolution.UNKNOWN_TOKEN
            self._retire_state_locked(current, reason)
            self._lanes.pop(generation.source, None)
            self._remember_retired_generation_locked(generation)
            return CapturePreviewResolution.ABORTED

    def close(self) -> None:
        """Retire every disposable engine. Safe to call repeatedly."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for state in tuple(self._lanes.values()):
                self._retire_state_locked(
                    state, CapturePreviewAbortReason.CLOSED
                )
                self._remember_retired_generation_locked(state.generation)
            self._lanes.clear()

    def _validate_submission(
        self, token: CapturePreviewToken, canonical_pcm: bytes
    ) -> None:
        if type(token) is not CapturePreviewToken:
            raise CapturePreviewValidationError(
                "submission requires an exact CapturePreviewToken"
            )
        if type(canonical_pcm) is not bytes:
            raise CapturePreviewValidationError(
                "canonical_pcm must be exact immutable bytes"
            )
        expected_bytes = (
            token.canonical_sample_end - token.canonical_sample_start
        ) * 2
        if len(canonical_pcm) != expected_bytes:
            raise CapturePreviewValidationError(
                "submission PCM length does not match token bounds"
            )
        if hashlib.sha256(canonical_pcm).hexdigest() != token.pcm_sha256:
            raise CapturePreviewValidationError(
                "submission PCM does not match the token digest"
            )

    def _matching_state_locked(
        self, token: CapturePreviewToken
    ) -> _LaneState | None:
        state = self._lanes.get(token.source)
        if state is None or state.generation != token.generation:
            return None
        return state

    def _record_resolution_locked(
        self,
        state: _LaneState,
        token: CapturePreviewToken,
        resolution: CapturePreviewResolution,
    ) -> None:
        state.resolved[token] = resolution
        state.resolved.move_to_end(token)
        while len(state.resolved) > self.max_pending * 2:
            state.resolved.popitem(last=False)
        self._resolved[token] = resolution
        self._resolved.move_to_end(token)
        while len(self._resolved) > self.max_pending * 4 * len(_SOURCES):
            self._resolved.popitem(last=False)

    def _remember_retired_generation_locked(
        self, generation: CapturePreviewGeneration
    ) -> None:
        self._retired_generations[generation] = None
        self._retired_generations.move_to_end(generation)
        while len(self._retired_generations) > 1024 * len(_SOURCES):
            self._retired_generations.popitem(last=False)

    def _retire_state_locked(
        self,
        state: _LaneState,
        _reason: CapturePreviewAbortReason,
    ) -> None:
        if state.retired:
            return
        state.retired = True
        for token, entry in tuple(state.entries.items()):
            entry.output = None
            self._record_resolution_locked(
                state, token, CapturePreviewResolution.ABORTED
            )
        state.entries.clear()
        state.order.clear()
        while True:
            try:
                state.queue.get_nowait()
            except queue.Empty:
                break
        with contextlib.suppress(queue.Full):
            state.queue.put_nowait(_STOP)

    def _worker(self, state: _LaneState) -> None:
        engine = None
        try:
            engine = state.factory(state.generation)
            if not callable(engine) and not callable(
                getattr(engine, "process", None)
            ):
                raise CapturePreviewConfigurationError(
                    "engine factory returned no callable processor"
                )
            state.engine = engine
            while True:
                work = state.queue.get()
                if work is _STOP:
                    return
                assert isinstance(work, _Work)
                with self._lock:
                    entry = state.entries.get(work.token)
                    if state.retired or entry is None:
                        continue
                    entry.state = _EntryState.PROCESSING
                try:
                    process = getattr(engine, "process", None)
                    output = (
                        process(work.token, work.pcm)
                        if callable(process)
                        else engine(work.token, work.pcm)
                    )
                except BaseException as exc:
                    with self._lock:
                        entry = state.entries.get(work.token)
                        if not state.retired and entry is not None:
                            entry.state = _EntryState.FAILED
                            entry.error_type = type(exc).__name__
                    continue
                with self._lock:
                    entry = state.entries.get(work.token)
                    if state.retired or entry is None:
                        # Retired-generation output is deliberately dropped.
                        continue
                    entry.output = output
                    entry.state = _EntryState.READY
        except BaseException as exc:
            with self._lock:
                if not state.retired:
                    for entry in state.entries.values():
                        entry.state = _EntryState.FAILED
                        entry.error_type = type(exc).__name__
        finally:
            close = getattr(engine, "close", None)
            if callable(close):
                try:
                    close()
                except BaseException:
                    pass
            with self._lock:
                current = threading.current_thread()
                if self._live_workers.get(state.generation.source) is current:
                    self._live_workers.pop(state.generation.source, None)
                if state.worker is current:
                    state.worker = None

    @staticmethod
    def _receipt_matches(
        token: CapturePreviewToken, receipt: StableCaptureReceipt
    ) -> bool:
        return (
            type(receipt) is StableCaptureReceipt
            and receipt_contract_valid(
                receipt.durability_profile, receipt.power_loss_contract
            )
            and receipt.session_id == token.session_id
            and receipt.recorder_incarnation == token.recorder_incarnation
            and receipt.source == token.source
            and receipt.stream_epoch == token.stream_epoch
            and receipt.lease_incarnation == token.lease_incarnation
            and receipt.sequence == token.sequence
            and receipt.helper_wire_sample_start
            == token.helper_wire_sample_start
            and receipt.helper_wire_sample_end == token.helper_wire_sample_end
            and receipt.canonical_sample_start == token.canonical_sample_start
            and receipt.canonical_sample_end == token.canonical_sample_end
            and receipt.canonical_byte_end == token.canonical_sample_end * 2
        )


def create_capture_preview_manager(
    *,
    engine_factory: CapturePreviewEngineFactory | None = None,
    enabled: bool = False,
    max_pending: int = DEFAULT_MAX_PENDING,
) -> CapturePreviewManager:
    """Create an explicitly enabled, otherwise inert preview manager."""
    return CapturePreviewManager(
        enabled=enabled,
        engine_factory=engine_factory,
        max_pending=max_pending,
    )


__all__ = [
    "CapturePreviewActivation",
    "CapturePreviewAbortReason",
    "CapturePreviewAdmission",
    "CapturePreviewConfigurationError",
    "CapturePreviewEngine",
    "CapturePreviewEngineFactory",
    "CapturePreviewError",
    "CapturePreviewGeneration",
    "CapturePreviewManager",
    "CapturePreviewResolution",
    "CapturePreviewSettleResult",
    "CapturePreviewSnapshot",
    "CapturePreviewToken",
    "CapturePreviewValidationError",
    "create_capture_preview_manager",
]
