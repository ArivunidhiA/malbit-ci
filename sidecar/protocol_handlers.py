"""
Malbit sidecar - protocol / handshake / message-dispatch layer.

MOD.001 (Wave 5 module decomposition): pure extraction from main.py's
SidecarServer. This module holds the WebSocket-facing wire protocol —
auth handshake, capture-protocol-v3 hello/authorization/EOS handling,
per-connection audio-frame routing, and the "start"/"stop"/... message
dispatch (`handle_command`) — as a mixin that `SidecarServer` inherits
from. `SidecarServer` (main.py) remains the composition root: it still
owns all the state these methods read/mutate (`self.pipeline`,
`self.active_recorder`, the `_capture_*` bookkeeping, etc.) and still
owned the session/journal/recovery layer (`_wait_for_capture_helpers`,
`_detach_sealed_session`, `_finish_stop_teardown`, ...) until MOD.002
extracted it into session_recovery.SessionRecoveryMixin (SidecarServer now
inherits from both mixins). Every method below is a
byte-for-byte relocation of what used to live directly on SidecarServer;
no control flow, ordering, or return value was changed.

Import-cycle note: main.py imports this module (see the `import
protocol_handlers` line placed immediately above `class SidecarServer`,
deliberately AFTER DurableSessionRecorder/Pipeline/SessionRecorder and
every module-level constant referenced below are already defined), and
this module needs a way back to main.py's namespace. It deliberately does
NOT do that via a plain `import main`: main.py is normally launched
directly (`python3 sidecar/main.py` / `python -u main.py`, per
USER_GUIDE.md and the packaged app), in which case Python runs it as
`__main__` and never registers it in `sys.modules["main"]` at all -- a
bare `import main` from here would then import sidecar/main.py a SECOND
time under the separate name "main", re-running its whole module body
(including this very `import protocol_handlers`) and crashing on a
partially-initialized module. Instead, main.py hands this module a
reference to *itself*, however it happens to be registered
(`sys.modules[__name__]`, which is always correct whether that name is
"__main__" or "main"), via `bind_main_module()` called immediately after
`import protocol_handlers`. Under pytest -- which always imports main.py
normally, never as `__main__` -- `sys.modules["main"]` is that same
object, so a test doing `import main` and this module's bound `_main`
are identical, and monkeypatching `main.X` is still visible here.

Every main.py-defined name used below -- classes (DurableSessionRecorder,
Pipeline, SessionRecorder), functions (_dbg, _env_float, _recordings_base,
_sessions_base), module constants (LEVEL_MSG_INTERVAL,
MEETING_DUAL_LATE_JOIN_GRACE_SEC, OLLAMA_ERROR, SPEECH_LOAD_ERROR,
_POLICY_RECORDING_ENABLED, _POLICY_REQUIRES_ENCRYPTION), and the
session-recorder singleton (_RECORDER) -- is accessed as `_main.<name>`
(attribute lookup on that live module object, at call time) rather than
via `from main import <name>` (which would bind an independent, frozen
snapshot in THIS module's namespace at import time). Two reasons that
matters, not just one:
  1. `_RECORDER` is reassigned at runtime (SidecarServer._detach_sealed_
     session rotates it on every sealed session) -- a `from`-import
     snapshot would never observe a later rotation.
  2. Several existing tests reach in and monkeypatch e.g. `main.Pipeline`
     or `main.MEETING_DUAL_LATE_JOIN_GRACE_SEC` to stub out heavy
     construction -- a `from`-import snapshot here would leave those
     patches invisible to this module, silently reintroducing real
     Pipeline/STT construction into what's meant to be a stubbed test.
`_main.<name>` qualification is the only textual change made to the
moved method bodies; everything else is an unmodified copy.
"""

import asyncio
import sys
import collections
import contextlib
import datetime as _datetime
import hashlib
import hmac
import inspect
import json
import math
import os
from startup_context import get_startup_context
import sqlite3
import stat
import struct
import tempfile
import threading
import time
import unicodedata
import uuid

from malbit_config import get_config, selected_llm_model

import numpy as np

try:
    # websockets 16 exports this at the package root and may not expose the
    # legacy ``websockets.exceptions`` attribute until that module is imported.
    from websockets import ConnectionClosed as _WebSocketConnectionClosed
except ImportError:  # pragma: no cover - compatibility with older releases
    from websockets.exceptions import ConnectionClosed as _WebSocketConnectionClosed

from audio_protocol import (
    AudioProtocolError,
    CaptureProtocolV3StateMachine,
    EOS_GAP_FIELDS,
    HEADER,
    MAGIC,
    VERSION,
    parse_frame,
    validate_sequence,
)
import ollama_client
import config
from corrections import append_correction, CorrectionError
from dual_signal import SystemSignalMonitor
from error_registry import error_message
import export_policy

# Module level, not function level: a `import session_purge` inside
# handle_command would bind the name locally for that whole function, so the
# storage branch's `except session_purge.PurgeRefused` would raise
# UnboundLocalError while handling an unrelated error in a sibling branch.
# That is not hypothetical -- it is exactly what a function-local
# `import export_policy` did to the open_items branch during this change.
import session_purge
import session_context
import session_lifecycle
from session_recovery import InsufficientCaptureStorage
import storage_compaction
from capture_visibility import (
    CaptureVisibility,
    evaluate as evaluate_capture_visibility,
)
from notes import (
    NoteStore,
    NoteStoreError,
    NoteValidationError,
    new_event,
)
import notes_export
from pcm import CanonicalPCM16
import term_variants
import asr_hotword_bias
import capture_durability
import capture_hwm
import capture_live_batch
import capture_preview
import generated_protocol
import terminal_delivery
from layer_a import preserves_name_facts
from terminology import (
    LiveTermError,
    add_local_dictionary_correction,
    add_local_protected_term,
    delete_local_dictionary_correction,
    list_local_dictionary_corrections,
    local_approved_translation_memory_path,
    set_local_dictionary_correction_enabled,
    validate_live_correction,
)
from translation_memory import TranslationMemory
from translate import build_translator

# 2026-08-06 audit (E-10): the read side of the correction loop. Pure, opens
# nothing at import time, and reads only the two JSONL files of one session.
import verify_sampler


# P2-P6 feature backends. All four are pure-Python / stdlib-only and none of
# them opens a socket or loads a model at import time, so pulling them in here
# costs the sidecar nothing at startup. cited_chat's one model dependency is
# INJECTED (see _chat_model below), never imported by it.
import change_review
import citations
import cited_chat
import decision_ledger
import meeting_memory
from resource_arbiter import (
    CancelToken,
    JobCancelled,
    JobDeferred,
    Priority,
    ResourceJob,
)
import search_index
from platform_paths import search_index_path as _search_index_path
from change_review import (
    ChangeCandidate,
    ChangeReviewError,
    ConfirmationError,
    ItemFacts,
    ReviewScope,
)
from citations import CitationError, Claim, EvidenceSpan
from cited_chat import ChatDeferred, ChatError, RetrievalScope
from decision_ledger import DecisionLedgerStore, LedgerValidationError
from knowledge_base import (
    KnowledgeBase,
    KnowledgeBaseError,
    KnowledgeWorkCancelled,
)
from search_index import (
    SearchIndex,
    SearchIndexError,
    SearchScopeError,
    SourceDocument,
)


# A sealed meeting's tracked teardown normally completes in the next event-loop
# turn, but it can contain injected or platform I/O that never returns.  Start
# must preserve the A -> B ownership fence without inheriting an unbounded wait.
# Keep this deliberately short and non-configurable: it is a control-plane
# responsiveness invariant, not a deployment tuning knob.
START_TEARDOWN_WAIT_SEC = 0.75
# A Stop owns the session lifecycle lock until its durable capture boundary.
# Platform/fsync faults inside that boundary must not make a later Start's
# WebSocket request wait forever; fail closed before minting B and let A retain
# the lock. This is intentionally separate from post-seal teardown above.
START_LIFECYCLE_LOCK_WAIT_SEC = 0.75
RECEIPT_MUTATION_TEARDOWN_WAIT_SEC = 3.0

WS_SEND_TIMEOUT_SECONDS = 1.0

# Bound by main.py itself, right after `import protocol_handlers` -- see the
# module docstring above for why this isn't a plain `import main`.
_main = None


def bind_main_module(module):
    global _main
    _main = module


def _stop_flush_budget(pipelines) -> float:
    """Seconds Stop gives the live workers before it cancels them."""
    budget = max(
        1.0,
        float(_main.STOP_FLUSH_TIMEOUT_SEC)
        + float(_main.STOP_MT_DRAIN_TIMEOUT_SEC)
        + 5.0,
    )
    # Windows: stop_and_flush first captions any parked audio. Without this time the barrier
    # cancels that catch-up and stop() then drops what was still parked.
    if sys.platform == "win32" and any(getattr(p, "_backlog", None) for p in pipelines):
        budget += float(_main.STOP_BACKLOG_DRAIN_SEC)
    return budget


class _CapturePreviewBinding:
    """Protocol-local ownership for one disposable preview generation."""

    __slots__ = (
        "generation",
        "target",
        "capture_meta",
        "tokens",
        "abort_notified",
        "failed",
        "retired",
    )

    def __init__(self, generation, target) -> None:
        self.generation = generation
        self.target = target
        self.capture_meta = {}
        self.tokens = set()
        self.abort_notified = set()
        self.failed = False
        self.retired = False


class _CapturePreviewEngine:
    """Worker-side adapter to the exact disposable Pipeline callback seam."""

    __slots__ = ("bridge", "binding")

    def __init__(self, bridge, binding) -> None:
        self.bridge = bridge
        self.binding = binding

    @staticmethod
    def _reject_awaitable(result) -> None:
        if inspect.isawaitable(result):
            close = getattr(result, "close", None)
            if callable(close):
                close()
            raise TypeError("capture preview callbacks must be synchronous")

    def process(self, token, canonical_pcm):
        with self.bridge.lock:
            binding = self.binding
            if binding.retired or token not in binding.tokens:
                raise RuntimeError("capture preview generation was retired")
            capture_meta = dict(binding.capture_meta.get(token) or {})
            callback = getattr(binding.target, "process_provisional_capture", None)
        try:
            if not callable(callback):
                raise RuntimeError("capture preview processor is unavailable")
            result = callback(
                token,
                CanonicalPCM16(canonical_pcm),
                capture_meta=capture_meta,
                enabled=True,
            )
            self._reject_awaitable(result)
            if type(result) is not bool or result is not True:
                raise RuntimeError("capture preview offer was not exactly admitted")
        except BaseException:
            with self.bridge.lock:
                binding.failed = True
                # The lane worker is serial. No later queued token has called
                # into the disposable pipeline, so only started work needs a
                # retraction. Block later calls before the receipt can settle.
                for pending in tuple(binding.tokens):
                    if pending.sequence > token.sequence:
                        binding.tokens.discard(pending)
                        binding.capture_meta.pop(pending, None)
            raise
        return True


class _CapturePreviewBridge:
    """Bounded bridge; every authoritative operation remains outside it."""

    __slots__ = ("lock", "manager", "bindings", "active")

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.bindings = {}
        self.active = {}
        self.manager = capture_preview.create_capture_preview_manager(
            engine_factory=self._engine_factory
        )

    def _engine_factory(self, generation):
        with self.lock:
            binding = self.bindings.get(generation)
            if binding is None or binding.retired:
                raise RuntimeError("capture preview binding is unavailable")
            return _CapturePreviewEngine(self, binding)

    @staticmethod
    def _has_exact_callbacks(target) -> bool:
        return all(
            callable(getattr(target, name, None))
            for name in (
                "process_provisional_capture",
                "settle_provisional_capture",
                "abort_provisional_capture",
            )
        )

    def activate(self, generation, target) -> bool:
        if not self.manager.enabled or not self._has_exact_callbacks(target):
            return False
        with self.lock:
            prior_generation = self.active.get(generation.source)
        outcome = self.manager.activate_generation(
            generation,
            expected_current=(
                prior_generation if prior_generation != generation else None
            ),
        )
        if outcome not in {
            capture_preview.CapturePreviewActivation.ACTIVATED,
            capture_preview.CapturePreviewActivation.ALREADY_ACTIVE,
            capture_preview.CapturePreviewActivation.REPLACED,
        }:
            return False
        old_binding = None
        with self.lock:
            if prior_generation is not None and prior_generation != generation:
                old_binding = self.bindings.pop(prior_generation, None)
                if old_binding is not None:
                    old_binding.retired = True
            binding = self.bindings.get(generation)
            if binding is None:
                binding = _CapturePreviewBinding(generation, target)
                self.bindings[generation] = binding
            self.active[generation.source] = generation
        if old_binding is not None:
            self._notify_abort_all(
                old_binding,
                capture_preview.CapturePreviewAbortReason.GENERATION_REPLACED,
            )
        return True

    def offer(self, token, canonical_pcm: bytes, capture_meta: dict, target):
        if not self.manager.enabled:
            return None
        with self.lock:
            binding = self.bindings.get(token.generation)
            if (
                binding is None
                or binding.retired
                or binding.failed
                or binding.target is not target
                or self.active.get(token.source) != token.generation
            ):
                return None
            binding.capture_meta[token] = dict(capture_meta)
            binding.tokens.add(token)
        try:
            admission = self.manager.try_submit(token, canonical_pcm)
        except BaseException:
            admission = None
        if admission is capture_preview.CapturePreviewAdmission.ACCEPTED:
            return token
        with self.lock:
            binding.capture_meta.pop(token, None)
            binding.tokens.discard(token)
        return None

    def settle(self, token, receipt) -> bool:
        if token is None:
            return False
        try:
            result = self.manager.settle(token, receipt)
        except BaseException:
            result = None
        with self.lock:
            binding = self.bindings.get(token.generation)
        if (
            result is None
            or result.resolution is not capture_preview.CapturePreviewResolution.SETTLED
            or binding is None
            or binding.retired
        ):
            self._abort_generation_for_token(
                token,
                capture_preview.CapturePreviewAbortReason.PREVIEW_FAILED,
            )
            return False
        callback = getattr(binding.target, "settle_provisional_capture", None)
        try:
            applied = callback(token, receipt=receipt)
            _CapturePreviewEngine._reject_awaitable(applied)
            if type(applied) is not bool or applied is not True:
                raise RuntimeError("capture preview settlement was not exact true")
        except BaseException:
            self._notify_abort(
                binding,
                token,
                capture_preview.CapturePreviewAbortReason.SETTLE_FAILED,
            )
            self.retire_generation(
                token.generation,
                capture_preview.CapturePreviewAbortReason.SETTLE_FAILED,
            )
            return False
        with self.lock:
            binding.capture_meta.pop(token, None)
            binding.tokens.discard(token)
        return True

    def abort(self, token, reason) -> None:
        if token is None:
            return
        try:
            self.manager.abort(token, reason)
        except BaseException:
            pass
        with self.lock:
            binding = self.bindings.get(token.generation)
        if binding is not None:
            self._notify_abort_all(binding, reason)

    def _abort_generation_for_token(self, token, reason) -> None:
        self.abort(token, reason)
        self.retire_generation(token.generation, reason)

    def retire_generation(self, generation, reason) -> None:
        if generation is None:
            return
        try:
            self.manager.retire_generation(generation, reason)
        except BaseException:
            pass
        with self.lock:
            binding = self.bindings.pop(generation, None)
            if self.active.get(generation.source) == generation:
                self.active.pop(generation.source, None)
            if binding is not None:
                binding.retired = True
        if binding is not None:
            self._notify_abort_all(binding, reason)

    def retire_session(self, session_id: str, reason) -> None:
        with self.lock:
            generations = tuple(
                generation
                for generation in self.bindings
                if generation.session_id == str(session_id)
            )
        for generation in generations:
            self.retire_generation(generation, reason)

    def retire_other_sessions(self, session_id: str) -> None:
        with self.lock:
            generations = tuple(
                generation
                for generation in self.bindings
                if generation.session_id != str(session_id)
            )
        for generation in generations:
            self.retire_generation(
                generation,
                capture_preview.CapturePreviewAbortReason.SESSION_ROTATED,
            )

    def _notify_abort(self, binding, token, reason) -> None:
        with self.lock:
            if token in binding.abort_notified:
                return
            binding.abort_notified.add(token)
            binding.capture_meta.pop(token, None)
            binding.tokens.discard(token)
            callback = getattr(binding.target, "abort_provisional_capture", None)
        if not callable(callback):
            return
        try:
            result = callback(token, reason=reason)
            _CapturePreviewEngine._reject_awaitable(result)
        except BaseException:
            pass

    def _notify_abort_all(self, binding, reason) -> None:
        with self.lock:
            tokens = tuple(binding.tokens)
        for token in tokens:
            self._notify_abort(binding, token, reason)


# How many not-yet-processed inbound WebSocket messages stay in memory before
# the ordered receive queue spills to an anonymous temporary file (see the
# long comment at `_drain_socket`). At the helpers' 40 ms handoff cadence this
# is ~10 s of audio and ~1 MB. The bound is a RAM bound, never a data-loss
# threshold: canonical audio must reach validation + the durable recorder.
WS_RECV_QUEUE_HARD_MAX = 1024
WS_RECV_QUEUE_MAX = max(
    1,
    min(
        WS_RECV_QUEUE_HARD_MAX,
        256,
    ),
)
# Spilling is overload elasticity, not a second unbounded recording.  A hard
# aggregate ceiling prevents one stalled consumer from exhausting the volume
# that must remain available to canonical PCM/HWM commits.  At the native
# helper's normal cadence the default still absorbs many minutes of backlog.
WS_RECV_SPOOL_DEFAULT_BYTES = 64 * 1024 * 1024
WS_RECV_SPOOL_HARD_MAX_BYTES = 256 * 1024 * 1024
WS_RECV_SPOOL_MAX_BYTES = max(
    1,
    min(
        WS_RECV_SPOOL_HARD_MAX_BYTES,
        int(
            str(WS_RECV_SPOOL_DEFAULT_BYTES)
        ),
    ),
)

# Sentinel put on a connection's receive queue when its socket-drain task
# finishes, so the consumer loop below terminates exactly where an
# `async for message in websocket` used to.
_RECV_EOF = object()
_CHAT_REGISTRY_INIT_LOCK = threading.Lock()
# Record must never wait indefinitely for an optional local document parser.
# Cooperative imports normally yield in milliseconds; this is only the
# fail-safe for a parser or filesystem call that does not return promptly.
KNOWLEDGE_CAPTURE_PREEMPT_SECONDS = 0.75
SESSION_PURGE_DRAIN_SECONDS = 2.0
OPTIONAL_COMMAND_GLOBAL_MAX = 16
OPTIONAL_COMMAND_PER_REQUESTER_MAX = 4
_OPTIONAL_STORAGE_COMMANDS = frozenset(
    {
        "storage_status",
        "storage_compaction_preview",
        "storage_compaction_apply",
        "retention_policy_preview",
        "set_retention_policy",
        "purge_expired_preview",
        "purge_expired",
        "purge_session_preview",
        "purge_session",
    }
)
# Each capture durability command is accepted by a bounded non-cancelling FIFO.
# The caller may stop waiting, but it may never cancel storage authority after
# admission.  These are local event-loop wait budgets, not worker deadlines.
# The command timeout is the hard ambiguity boundary: accepted disk authority
# remains non-cancelling after this wait expires, and the caller fences rather
# than guessing whether a late commit landed. Keep this separate from any
# earlier UI/progress deadline so a transient fsync stall is not converted into
# an avoidable capture failure.
CAPTURE_DURABILITY_READY_WAIT_SECONDS = 12.0
CAPTURE_DURABILITY_COMMAND_WAIT_SECONDS = 5.0
# A frame commit that fails cleanly (nothing committed) is replayed for up to
# this long before the lane is fenced for helper reconciliation.  The 5 s wait
# above is only ever used for progress reporting on frame commits.
CAPTURE_COMMIT_RETRY_BUDGET_SECONDS = 120.0
CAPTURE_DURABILITY_STOP_WAIT_SECONDS = 25.0
# Surface an in-progress durability stall before the three-second component
# responsiveness objective without changing the hard commit-ambiguity
# boundary above.  The notice is observability only: accepted storage authority
# remains shielded and gets the rest of its original wait budget.
CAPTURE_DURABILITY_PROGRESS_WAIT_SECONDS = 2.5
CAPTURE_DURABILITY_PROGRESS_SEND_SECONDS = 0.25
# A frame ACK that merely times out (a busy first-launch event loop) is retried
# on the same socket before the reverse path is given up on.
CAPTURE_FRAME_ACK_ATTEMPTS = 3
# Shown when a capture lane is genuinely fenced and cannot be restarted.
CAPTURE_RECOVERY_NOTICE_TEXT = (
    "One audio source stopped saving and could not be restarted, so part of this "
    "meeting may be missing; stop and start a new recording if the rest matters."
)
CAPTURE_ECHO_REFERENCE_WAIT_NS = 25_000_000


class _CommitRetry:
    """A stable-commit failure that provably committed nothing; resubmit it."""

    __slots__ = ("exc",)

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


def _settle_retryable_commit(wrapped, retryable):
    """Turn a retryable commit failure into a value so progress stays 'resolved'.

    A failure that is going to be retried is not a recovery incident: only a
    terminal failure may publish ``recovery_required`` to the user.
    """
    loop = asyncio.get_running_loop()
    settled = loop.create_future()

    def done(source) -> None:
        if settled.done():
            return
        if source.cancelled():
            settled.cancel()
            return
        exc = source.exception()
        if exc is None:
            settled.set_result(source.result())
        elif retryable(exc):
            settled.set_result(_CommitRetry(exc))
        else:
            settled.set_exception(exc)

    wrapped.add_done_callback(done)
    settled.add_done_callback(lambda f: f.cancelled() or f.exception())
    return settled


def _bounded_exception_summary(exc: BaseException) -> dict:
    """Content-free exception identity: type, short message, cause chain."""
    chain = []
    seen = {id(exc)}
    nxt = exc.__cause__ or exc.__context__
    while nxt is not None and id(nxt) not in seen and len(chain) < 3:
        seen.add(id(nxt))
        chain.append(
            f"{type(nxt).__name__}: {' '.join(str(nxt).split())[:120]}"
        )
        nxt = nxt.__cause__ or nxt.__context__
    return {
        "exc_type": type(exc).__name__,
        "exc_message": " ".join(str(exc).split())[:200],
        "cause_chain": chain,
    }


def _consume_capture_storage_task(done) -> None:
    """Retrieve a detached storage task failure without changing authority."""
    with contextlib.suppress(BaseException):
        done.exception()


class _LegacyDurabilityTestBypass(Exception):
    """Private pre-HWM fault-matrix escape; unreachable in production."""


class CaptureAuthorityState:
    """Interned states for prepublished capture authority objects.

    These are deliberately plain class constants rather than per-transition
    result objects.  Once a lane or generation has been published, a fault can
    move it to ``RECOVERY_REQUIRED`` with one slot assignment and no allocation
    or best-effort registry update at the failure boundary.
    """

    OPEN = "open"
    EOS_RECEIVED = "eos_received"
    ACKED = "acked"
    RECOVERY_REQUIRED = "recovery_required"


class ConnectionRole:
    """Immutable per-WebSocket command authority.

    A socket begins UNKNOWN and is classified exactly once.  Audio/screen
    roles are deliberately non-observers even when their hello is rejected:
    a stale helper must never become a UI command socket by sending a second
    hello or a lifecycle command.
    """

    UNKNOWN = "unknown"
    UI = "ui"
    AUDIO_PENDING = "audio_pending"
    AUDIO_V3 = "audio_v3"
    AUDIO_LEGACY = "audio_legacy"
    SCREEN = "screen"

    HELPERS = frozenset(
        {
            AUDIO_PENDING,
            AUDIO_V3,
            AUDIO_LEGACY,
            SCREEN,
        }
    )
    AUDIO = frozenset({AUDIO_V3, AUDIO_LEGACY})


class CaptureLaneGuard:
    """Mutable authority for one canonical ``(session, source)`` lane."""

    __slots__ = ("session_id", "source", "recorder", "state")

    def __init__(self, session_id: str, source: str, recorder) -> None:
        self.session_id = str(session_id)
        self.source = str(source)
        self.recorder = recorder
        self.state = CaptureAuthorityState.OPEN


class CaptureGenerationTerminal:
    """Mutable terminal authority for one exact helper stream generation."""

    __slots__ = (
        "session_id",
        "source",
        "stream_epoch",
        "backend",
        "owner",
        "recorder",
        "admitted",
        "state",
        "final_sample_count",
        "sequence",
        "dropped_chunks",
        "ready",
        "ack_delivered",
        "eos_timing_ns",
        "settled",
        "lease_incarnation",
        "durability_coordinator",
        "durability_admitted",
    )

    def __init__(
        self,
        session_id: str,
        source: str,
        stream_epoch: int,
        *,
        backend: str,
        owner,
        recorder,
    ) -> None:
        self.session_id = str(session_id)
        self.source = str(source)
        self.stream_epoch = int(stream_epoch)
        self.backend = str(backend)
        self.owner = owner
        self.recorder = recorder
        # Never trust a helper-supplied lease.  This UUID is minted internally
        # for this exact websocket/source/epoch object before shared admission.
        self.lease_incarnation = str(uuid.uuid4())
        self.durability_coordinator = None
        self.durability_admitted = False
        self.admitted = False
        self.state = CaptureAuthorityState.OPEN
        self.final_sample_count = None
        self.sequence = None
        self.dropped_chunks = None
        self.ready = False
        # Reverse transport delivery is deliberately separate from terminal
        # authority.  A helper whose EOS is ACKED in the state machine but whose
        # socket closes before observing the acknowledgement may still need the
        # bounded native-ledger readiness grace at Stop.
        self.ack_delivered = False
        self.eos_timing_ns: tuple[int, int] | None = None
        # This event is only a wakeup hint.  ``state`` is the authority and every
        # waiter re-reads it after waking or timing out.
        self.settled = asyncio.Event()


class CaptureAuthorityRegistry:
    """One replaceable authority epoch for a recorder/session generation."""

    __slots__ = ("lane_guards", "terminals")

    def __init__(self) -> None:
        self.lane_guards: dict[tuple[str, str], CaptureLaneGuard] = {}
        self.terminals: dict[tuple[str, str, int], CaptureGenerationTerminal] = {}


class CaptureReceiveSpoolFull(RuntimeError):
    """The finite pre-canonical receive spill exhausted its authority."""


class _ReceivedText(str):
    """A text message with a receiver-owned monotonic arrival timestamp."""

    __slots__ = ("received_ns",)

    def __new__(cls, message: str, received_ns: int):
        value = super().__new__(cls, message)
        value.received_ns = received_ns
        return value


class SpoolingRecvQueue:
    """Ordered WebSocket receive queue with bounded RAM and finite spill.

    The socket-drain task must keep iterating promptly so WebSocket control
    frames continue to flow, but dropping a full-queue binary frame happens
    *before* the canonical recorder and irreversibly deletes meeting audio.
    Once the in-memory deque reaches ``max_in_memory``, this queue writes that
    message and every later one to an anonymous temporary file until the
    consumer catches up.  The consumer always drains memory first and then the
    length-prefixed spool, so text commands, PCM frames, and EOF retain exact
    wire order.

    The file is process-local and removed automatically when closed. Its
    bounded storage is reused as records are consumed, even while other
    records remain queued. The spool flushes to the kernel before publishing
    each record to the consumer. Authoritative session PCM handles durability.

    Exhausting the hard spill ceiling terminates ingress without admitting the
    overflowing record. Protocol-v3 helpers retain that unacknowledged suffix
    in their durable native spool; the handler fences the generation and makes
    the loss/recovery requirement explicit instead of consuming the disk.
    """

    _HEADER = struct.Struct(">cQ")
    _TEXT_TIMESTAMP = struct.Struct(">Q")

    def __init__(
        self,
        max_in_memory: int = WS_RECV_QUEUE_MAX,
        max_spool_bytes: int = WS_RECV_SPOOL_MAX_BYTES,
    ):
        self.max_in_memory = max(1, min(WS_RECV_QUEUE_HARD_MAX, int(max_in_memory)))
        self.max_spool_bytes = max(
            1, min(WS_RECV_SPOOL_HARD_MAX_BYTES, int(max_spool_bytes))
        )
        self._memory = collections.deque()
        self._spool = None
        self._spool_read_offset = 0
        self._spool_write_offset = 0
        self._spooled_pending = 0
        self._pending_records_max = 0
        self._spooled_pending_max = 0
        self._not_empty = asyncio.Event()
        self._all_processed = asyncio.Event()
        self._all_processed.set()
        self._unfinished = 0
        self._active_leases = 0
        self._producer_finished = False
        self._terminal_error: BaseException | None = None
        self._cleanup_error: BaseException | None = None
        self._aborted = False
        self._closed = False
        self._generation_key: tuple[str, str] | None = None
        self._metrics_folded_key: tuple[str, str] | None = None
        self.spilled_records_total = 0
        self.spilled_bytes_total = 0

    def qsize(self) -> int:
        return len(self._memory) + self._spooled_pending

    def metrics_snapshot(self) -> dict[str, int | bool]:
        """Return content-free queue accounting without I/O or mutation."""
        return {
            "pending_records": self.qsize(),
            "pending_records_max": self._pending_records_max,
            "spooled_pending": self._spooled_pending,
            "spooled_pending_max": self._spooled_pending_max,
            "spilled_records_total": self.spilled_records_total,
            "spilled_bytes_total": self.spilled_bytes_total,
            "unfinished_tasks": self._unfinished,
            "active_leases": self._active_leases,
            "producer_finished": self._producer_finished,
            "terminal_error": self._terminal_error is not None,
        }

    def empty(self) -> bool:
        return self.qsize() == 0

    def bind_generation(self, session_id: str, recorder_incarnation: str) -> None:
        """Bind diagnostics once; never expose this identity in snapshots."""
        key = (str(session_id), str(recorder_incarnation))
        if not all(key):
            raise ValueError("receive queue generation identity is incomplete")
        if self._generation_key is None:
            self._generation_key = key
        elif self._generation_key != key:
            raise RuntimeError("receive queue generation identity changed")

    def claim_metrics_fold(
        self, session_id: str, recorder_incarnation: str
    ) -> dict[str, int | bool] | None:
        """Claim the one final fold for this exact recorder generation."""
        key = (str(session_id), str(recorder_incarnation))
        if self._generation_key != key:
            return None
        if self._metrics_folded_key is None:
            self._metrics_folded_key = key
            return self.metrics_snapshot()
        if self._metrics_folded_key != key:
            raise RuntimeError("receive queue metrics fold identity changed")
        return None

    @staticmethod
    def _encode(message) -> tuple[bytes, bytes]:
        if message is _RECV_EOF:
            return b"e", b""
        if isinstance(message, bytes):
            return b"b", message
        if isinstance(message, _ReceivedText):
            return b"T", SpoolingRecvQueue._TEXT_TIMESTAMP.pack(
                message.received_ns
            ) + message.encode("utf-8")
        if isinstance(message, str):
            return b"t", message.encode("utf-8")
        raise TypeError(f"unsupported WebSocket queue message: {type(message)!r}")

    @staticmethod
    def _decode(kind: bytes, payload: bytes):
        if kind == b"e":
            return _RECV_EOF
        if kind == b"b":
            return payload
        if kind == b"t":
            return payload.decode("utf-8")
        if kind == b"T":
            timestamp = SpoolingRecvQueue._TEXT_TIMESTAMP
            received_ns, = timestamp.unpack_from(payload)
            return _ReceivedText(payload[timestamp.size:].decode("utf-8"), received_ns)
        raise RuntimeError("receive spool contains an invalid record type")

    def _ensure_spool(self):
        if self._spool is None:
            self._spool = tempfile.TemporaryFile(mode="w+b", prefix="malbit-ws-recv-")

    def _write_spool_part(self, offset: int, data: bytes) -> None:
        self._spool.seek(offset)
        written = self._spool.write(data)
        if written != len(data):
            raise OSError(
                f"receive spool write was short: {written!r} of {len(data)} bytes"
            )

    def _read_spool_bytes(self, offset: int, size: int) -> bytes:
        start = offset % self.max_spool_bytes
        head_size = min(size, self.max_spool_bytes - start)
        self._spool.seek(start)
        data = self._spool.read(head_size)
        if len(data) == head_size and head_size < size:
            self._spool.seek(0)
            data += self._spool.read(size - head_size)
        return data

    def _spill(self, message) -> None:
        kind, payload = self._encode(message)
        record = self._HEADER.pack(kind, len(payload)) + payload
        try:
            unread_bytes = self._spool_write_offset - self._spool_read_offset
            if len(record) > self.max_spool_bytes - unread_bytes:
                raise CaptureReceiveSpoolFull(
                    "capture receive spool reached its finite byte limit"
                )
            self._ensure_spool()
            start = self._spool_write_offset % self.max_spool_bytes
            head_size = min(len(record), self.max_spool_bytes - start)
            self._write_spool_part(start, record[:head_size])
            if head_size < len(record):
                self._write_spool_part(0, record[head_size:])
            self._spool.flush()
        except BaseException as exc:
            # Terminal publication itself is out-of-band and cannot recurse
            # through the failed tempfile/write/flush path.
            self.finish(exc)
            raise
        self._spool_write_offset += len(record)
        self._spooled_pending += 1
        self.spilled_records_total += 1
        self.spilled_bytes_total += len(payload)

    def put_nowait(self, message) -> None:
        if self._closed:
            raise RuntimeError("receive queue is closed")
        if self._producer_finished:
            raise RuntimeError("receive queue producer already finished")
        if message is _RECV_EOF:
            # Production EOF is an out-of-band terminal bit. It owns no queue
            # accounting and can be published even when tempfile I/O failed.
            self.finish()
            return
        # Once spilling starts, keep every newer message behind the existing
        # spool tail. Returning to RAM early would reorder it ahead of older
        # disk-backed records.
        if self._spooled_pending or len(self._memory) >= self.max_in_memory:
            self._spill(message)
        else:
            self._memory.append(message)
        self._unfinished += 1
        self._pending_records_max = max(self._pending_records_max, self.qsize())
        self._spooled_pending_max = max(
            self._spooled_pending_max, self._spooled_pending
        )
        self._all_processed.clear()
        self._not_empty.set()

    async def put(self, message) -> None:
        self.put_nowait(message)

    @property
    def producer_finished(self) -> bool:
        return self._producer_finished

    @property
    def terminal_error(self) -> BaseException | None:
        return self._terminal_error

    @property
    def unfinished_tasks(self) -> int:
        return self._unfinished

    def finish(self, error: BaseException | None = None) -> None:
        """Idempotently publish producer termination without queue storage."""
        if error is not None and self._terminal_error is None:
            self._terminal_error = error
        self._producer_finished = True
        self._not_empty.set()

    def _read_spooled(self):
        # Read/decode from a local cursor.  Until the complete record is
        # available and decoded, the durable queue offsets and pending count
        # remain untouched so abort() can account for the whole unread tail.
        spool = self._spool
        read_offset = self._spool_read_offset
        header = self._read_spool_bytes(read_offset, self._HEADER.size)
        if len(header) != self._HEADER.size:
            raise RuntimeError("receive spool ended before its record header")
        kind, length = self._HEADER.unpack(header)
        payload_offset = read_offset + self._HEADER.size
        if length > self._spool_write_offset - payload_offset:
            raise RuntimeError("receive spool ended before its record payload")
        payload = self._read_spool_bytes(payload_offset, length)
        if len(payload) != length:
            raise RuntimeError("receive spool ended before its record payload")
        message = self._decode(kind, payload)
        next_offset = payload_offset + length
        next_pending = self._spooled_pending - 1
        self._spool_read_offset = next_offset
        self._spooled_pending = next_pending
        if next_pending == 0:
            self._spool = None
            self._spool_read_offset = 0
            self._spool_write_offset = 0
            try:
                spool.close()
            except BaseException as exc:
                # The final record is already fully decoded and must survive.
                # Detach the broken handle and retain cleanup evidence only;
                # no accepted/unread record was lost, so this must not turn a
                # healthy decoded EOS into recovery_required.
                if self._cleanup_error is None:
                    self._cleanup_error = exc
        return message

    def abort(self, error: BaseException | None = None) -> int:
        """Abandon only unread records and settle their queue accounting.

        A currently yielded record has already been removed from qsize() and
        remains owned by ``_iter_queue``; its ``task_done`` is therefore never
        included here.  The consumer must aclose that iterator first.
        """
        if error is not None and self._terminal_error is None:
            self._terminal_error = error
        if self._aborted:
            return 0
        self._aborted = True
        self._producer_finished = True
        unread = len(self._memory) + self._spooled_pending
        self._memory.clear()
        self._spooled_pending = 0
        self._spool_read_offset = 0
        self._spool_write_offset = 0
        spool = self._spool
        self._spool = None
        queued_authority = self._unfinished - self._active_leases
        if unread != queued_authority:
            if self._terminal_error is None:
                self._terminal_error = RuntimeError(
                    "receive queue unread accounting did not match queued work"
                )
            unread = max(0, queued_authority)
        self._unfinished -= unread
        try:
            if spool is not None:
                spool.close()
        except BaseException as exc:
            if self._terminal_error is None:
                self._terminal_error = exc
        if self._unfinished == 0:
            self._all_processed.set()
        self._not_empty.set()
        return unread

    async def get(self):
        while True:
            try:
                return self.get_nowait()
            except asyncio.QueueEmpty:
                # No task can enqueue between this check and clear(): there is
                # no await in between, so the event cannot suffer a lost wakeup.
                self._not_empty.clear()
                await self._not_empty.wait()

    def task_done(self) -> None:
        if self._unfinished <= 0 or self._active_leases <= 0:
            raise ValueError("task_done() called too many times")
        self._active_leases -= 1
        self._unfinished -= 1
        if self._unfinished == 0:
            self._all_processed.set()

    async def join(self) -> None:
        await self._all_processed.wait()

    def get_nowait(self):
        if self._memory:
            message = self._memory.popleft()
        elif self._spooled_pending:
            message = self._read_spooled()
        elif self._producer_finished:
            return _RECV_EOF
        else:
            raise asyncio.QueueEmpty
        self._active_leases += 1
        if self.empty() and not self._producer_finished:
            self._not_empty.clear()
        return message

    def close(self) -> None:
        if self._unfinished != 0 or self._active_leases != 0 or not self.empty():
            raise RuntimeError("cannot close receive queue with unfinished records")
        if not self._producer_finished:
            raise RuntimeError("cannot close receive queue before producer termination")
        if self._spool is not None:
            spool = self._spool
            self._spool = None
            try:
                spool.close()
            except BaseException as exc:
                if self._cleanup_error is None:
                    self._cleanup_error = exc
        self._memory.clear()
        self._spooled_pending = 0
        self._spool_read_offset = 0
        self._spool_write_offset = 0
        self._closed = True
        self._all_processed.set()


# How long the sidecar waits for a capture helper to come back after every
# capture connection for the active session has dropped, before it seals the
# session so a new recording can start (see _schedule_orphan_watchdog). Long
# enough to cover a helper restart's reconnect, short enough that a user who
# just lost capture isn't locked out for a meaningful part of a meeting.
ORPHAN_CAPTURE_GRACE_SEC = float(
    '10'
)

# 2026-08-06 audit (R-2). The same reasoning, for the OTHER side of the
# connection. Capture helpers got a grace window because "a helper
# legitimately reconnects across a restart"; the HUD, which reconnects on a
# fixed 3 s timer, got none -- so a single transient WebSocket drop (a
# renderer hiccup, a laptop lid, a WebView reload) instantly stopped AND
# SEALED a live meeting, and the only recovery was starting a second session
# that split the meeting's transcript, diarization and summary in two.
#
# This grace applies to `no_observer` ALONE. `ui_desynchronized` -- clients
# connected but being told we are not recording -- keeps stopping instantly:
# there the HUD is actively displaying a lie, which is the case P1.010 exists
# for, and no reconnect will fix it. Long enough for two frontend reconnect
# attempts, short enough that genuinely unobserved capture stops promptly.
OBSERVER_RECONNECT_GRACE_SEC = float(
    '8'
)


class _ReceiveQueueLease:
    """Keep one dequeued record outstanding until its current owner finishes."""

    def __init__(self, message, task_done):
        self.message = message
        self._task_done = task_done
        self._transferred = False

    def transfer(self):
        """Hand off completion to the next owner, exactly once."""
        if self._transferred or self._task_done is None:
            raise RuntimeError("receive queue lease cannot be transferred")
        self._transferred = True
        return self._complete

    def _complete(self):
        if self._task_done is None:
            raise RuntimeError("receive queue lease already completed")
        task_done, self._task_done = self._task_done, None
        task_done()

    def finish_iteration(self):
        if not self._transferred:
            self._complete()


async def _iter_queue(queue: asyncio.Queue, *, transferable: bool = False):
    """Yield queued messages until the drain task signals end-of-stream."""
    while True:
        message = await queue.get()
        if message is _RECV_EOF:
            task_done = getattr(queue, "task_done", None)
            if callable(task_done) and not isinstance(queue, SpoolingRecvQueue):
                task_done()
            return
        if transferable:
            lease = _ReceiveQueueLease(message, queue.task_done)
            try:
                yield lease
            finally:
                lease.finish_iteration()
        else:
            try:
                yield message
            finally:
                task_done = getattr(queue, "task_done", None)
                if callable(task_done):
                    task_done()


# ==========================================================================
# P2-P6 command surface — helpers.
#
# The five backends (citations, decision_ledger, search_index, cited_chat,
# change_review) are deliberately I/O-free: they take data and return data.
# Everything between them and the wire lives here, and it does exactly three
# jobs: confine every client-supplied path, translate JSON into the backends'
# own types WITHOUT letting the sender smuggle in a verdict, and turn every
# refusal into a registered error code. Nothing below relaxes a backend rule;
# where this layer differs from a backend it is always the narrower of the two
# (see _confirm_requires_a_match in the P6 branch).
# ==========================================================================

# The session folder's own append-only transcript manifest. It stays the
# authority: every P2/P4/P5 read below goes to it, and nothing here writes it.
UTTERANCE_MANIFEST = "utterances.jsonl"
SPEAKER_LABEL_MAX_CHARS = 80
# Keep the chat projection under the same bound as the native review reader.
# A correction log is tiny in normal use; crossing this ceiling means the
# source is corrupt or hostile, and search must fail closed instead of quoting
# a transcript that may already have been corrected by the owner.
CORRECTIONS_MAX_BYTES = 16 * 1024 * 1024
SESSION_METADATA_MAX_BYTES = 1024 * 1024

# Domain separation for the P4 catalog key. The storage master key is never
# used directly, so a catalog compromise cannot be replayed against session
# storage (and vice versa).
SEARCH_INDEX_KEY_INFO = b"malbit-search-index-key-v1"


class SessionDirError(ValueError):
    """A client-supplied directory that is missing, malformed, or out of bounds.

    Deliberately a ValueError: every P1-P6 branch already catches ValueError
    and answers with its own registered code, so a containment refusal can
    never escape as an exception into the recording path.
    """


class ChangeAmendmentStore(NoteStore):
    """P6.004 — the append-only amendment log, one per session.

    Subclasses NoteStore for the same reason DecisionLedgerStore does: the
    fsync-before-return, torn-tail and corrupt-line semantics are identical,
    and a second copy of them would be a second thing that can quietly stop
    being right. Only the filename differs; `state()` is never called on it
    because change_review.project_items is this log's reducer.
    """

    FILENAME = "change_amendments.jsonl"


def _session_id_of(session_dir: str) -> str:
    """A session's id is its folder name — the same identity `search_index`
    and `cited_chat` scope on, so a scope the user picked in one is the same
    string in the other."""
    return os.path.basename(os.path.normpath(session_dir))


def _speaker_label(value, field: str) -> str:
    """Normalize one human speaker label at the untrusted wire boundary."""
    if not isinstance(value, str):
        raise SessionDirError(f"{field} speaker label must be text")
    label = unicodedata.normalize("NFC", value).strip()
    if not label:
        raise SessionDirError(f"{field} speaker label is required")
    if len(label) > SPEAKER_LABEL_MAX_CHARS:
        raise SessionDirError(
            f"{field} speaker label must be {SPEAKER_LABEL_MAX_CHARS} characters or fewer"
        )
    if not all(character.isprintable() for character in label):
        raise SessionDirError(
            f"{field} speaker label contains non-printable characters"
        )
    return label


def _session_metadata(session_dir: str) -> dict:
    """Read bounded canonical session metadata without following a final link."""
    path = os.path.join(session_dir, "session.json")
    descriptor = None
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_size > SESSION_METADATA_MAX_BYTES:
            return {}
        with os.fdopen(descriptor, encoding="utf-8") as handle:
            descriptor = None
            state = json.load(handle)
    except (OSError, ValueError, UnicodeError):
        return {}
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return state if isinstance(state, dict) else {}


def _session_sort_ts(session_dir: str) -> float | None:
    """Canonical meeting start for temporal retrieval, never a UUID guess."""
    raw = _session_metadata(session_dir).get("created_at")
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            value = _datetime.datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
            if value.tzinfo is None:
                value = value.replace(tzinfo=_datetime.timezone.utc)
            return value.timestamp()
        except (OverflowError, ValueError):
            return None
    return None


def _session_project_id(session_dir: str) -> str:
    """The project this session belongs to, if its own session.json says so.

    Read from the session folder rather than taken from the request, because
    the project id is half of a P4/P5 authorization scope: letting the caller
    assert it would let the caller decide what its own query is allowed to
    reach. Absent (today's sessions do not carry one) means "no project", and
    a project-scoped query then matches nothing rather than everything.
    """
    state = _session_metadata(session_dir)
    return str(state.get("project_id") or "")


def _read_utterances(session_dir: str) -> list[dict]:
    """A session's utterance rows, normalized for the P2/P4/P5 backends.

    Two normalizations, both because the manifest predates these features:
    the source transcription is stored under `asr_text` while citations.py and
    cited_chat.py read `text`, and rows carry no `session_id` (the folder name
    is the session). A malformed line is skipped rather than raised on — the
    manifest is appended to live during a meeting, so its final line can be
    torn, and one bad line must never make a whole meeting unreadable.
    """
    path = os.path.join(session_dir, UTTERANCE_MANIFEST)
    if not os.path.isfile(path):
        return _derived_utterances(session_dir)
    corrections = _read_current_corrections(session_dir)
    if corrections is None:
        return []
    session_id = _session_id_of(session_dir)
    session_sort_ts = _session_sort_ts(session_dir)
    rows: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            row = dict(row)
            if not row.get("session_id"):
                row["session_id"] = session_id
            if not row.get("text"):
                row["text"] = row.get("asr_text") or ""
            if session_sort_ts is not None:
                # Session start, not utterance-relative time, decides
                # deterministic latest/first meeting questions.
                row["sort_ts"] = session_sort_ts
            correction = corrections.get(str(row.get("id") or ""))
            if correction:
                side = correction["error_side"]
                corrected_asr = correction.get("corrected_asr")
                corrected_mt = correction.get("corrected_mt")
                if side in ("asr", "both", "none") and corrected_asr:
                    original = str(row.get("asr_text") or row.get("text") or "")
                    row["raw_asr_text"] = original
                    row["asr_text"] = corrected_asr
                    row["text"] = corrected_asr
                    if corrected_asr != original:
                        # The quote does not exist in transcript.txt.  Carry
                        # this provenance to the HUD so its citation opens the
                        # reviewed utterance instead of pretending a raw-text
                        # highlight succeeded.
                        row["correction_applied"] = True
                        if side == "asr":
                            # The old target was generated from different source words.
                            row["raw_mt_text"] = str(row.get("mt_text") or row.get("translation") or "")
                            row["mt_text"] = ""
                            row["translation"] = ""
                            row["mt_untranslated"] = True
                if side in ("mt", "both", "none") and corrected_mt:
                    row["raw_mt_text"] = str(
                        row.get("mt_text") or row.get("translation") or ""
                    )
                    row["mt_text"] = corrected_mt
                    row["translation"] = corrected_mt
            rows.append(row)
    return rows


def _read_current_corrections(session_dir: str) -> dict[str, dict] | None:
    """Project the append-only correction log to one current row per utterance.

    This mirrors the native review reader: the greatest non-negative revision
    wins, with file order breaking ties (legacy sidecar rows have revision 0).
    Missing means no corrections.  An unreadable, symlinked, non-regular, or
    oversized log returns ``None`` so AI retrieval cannot silently fall back to
    text the owner may have explicitly fixed.
    """
    path = os.path.join(session_dir, "corrections.jsonl")
    try:
        stat = os.lstat(path)
    except FileNotFoundError:
        return {}
    except OSError:
        return None
    if (
        not os.path.isfile(path)
        or os.path.islink(path)
        or stat.st_size > CORRECTIONS_MAX_BYTES
    ):
        return None

    winners: dict[str, tuple[int, int, dict]] = {}
    try:
        with open(path, encoding="utf-8") as handle:
            for line_number, line in enumerate(handle):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (TypeError, ValueError):
                    return None
                if not isinstance(row, dict):
                    return None
                utt_id = str(row.get("utt_id") or "").strip()
                side = row.get("error_side")
                if not utt_id or side not in ("asr", "mt", "both", "none"):
                    return None
                corrected_asr = row.get("corrected_asr")
                corrected_mt = row.get("corrected_mt")
                corrected_asr = (
                    corrected_asr.strip() if isinstance(corrected_asr, str) else ""
                )
                corrected_mt = (
                    corrected_mt.strip() if isinstance(corrected_mt, str) else ""
                )
                if side in ("asr", "both", "none") and not corrected_asr:
                    return None
                if side in ("mt", "both", "none") and not corrected_mt:
                    return None
                raw_revision = row.get("revision", 0)
                revision = (
                    raw_revision
                    if isinstance(raw_revision, int)
                    and not isinstance(raw_revision, bool)
                    and raw_revision >= 0
                    else 0
                )
                projected = dict(row)
                projected["corrected_asr"] = corrected_asr or None
                projected["corrected_mt"] = corrected_mt or None
                previous = winners.get(utt_id)
                if (
                    previous is None
                    or revision > previous[0]
                    or (revision == previous[0] and line_number >= previous[1])
                ):
                    winners[utt_id] = (revision, line_number, projected)
    except (OSError, UnicodeError):
        return None
    return {utt_id: winner[2] for utt_id, winner in winners.items()}


def _derived_utterances(session_dir: str) -> list[dict]:
    """F1.C — pre-P5 sessions: derive chat/search rows from transcript.txt.

    ~29 sessions recorded before utterances.jsonl existed have only
    transcript.txt and were invisible to P4/P5. Derivation is IN MEMORY and
    read-only: nothing is written into the session folder (the
    audio/transcript-separation rule), so a corrected transcript.txt is
    always reflected on the next question and there is no derived file to go
    stale. Timestamps are wall-clock deltas, i.e. APPROXIMATE audio offsets;
    rows are marked channel="transcript" so the UI can say so.
    """
    path = os.path.join(session_dir, "transcript.txt")
    if not os.path.isfile(path):
        return []
    from summarize import parse_transcript

    try:
        entries = parse_transcript(path)
    except (OSError, ValueError):
        return []
    session_id = _session_id_of(session_dir)
    session_sort_ts = _session_sort_ts(session_dir)
    starts: list[float] = []
    prev = None
    base = None
    for entry in entries:
        h, m, s = (int(x) for x in entry["ts"].split(":"))
        seconds = float(h * 3600 + m * 60 + s)
        if base is None:
            base = seconds
        offset = seconds - base
        if prev is not None and offset < prev:
            offset += 86400.0  # crossed midnight
        starts.append(offset)
        prev = offset
    rows: list[dict] = []
    for index, entry in enumerate(entries):
        start = starts[index]
        if index + 1 < len(starts):
            end = max(starts[index + 1], start + 1.0)
        else:
            end = start + 5.0
        row = {
            "id": f"bf_{index}",
            "session_id": session_id,
            "channel": "transcript",
            "speaker": entry["speaker"],
            "lang": entry["lang"],
            "text": entry["original"],
            "asr_text": entry["original"],
            "mt_text": entry["translation"],
            "wall_ts": entry["ts"],
            "audio_start": start,
            "audio_end": end,
            "derived": {"source": "transcript.txt", "time_basis": "wall_clock"},
        }
        if session_sort_ts is not None:
            row["sort_ts"] = session_sort_ts
        rows.append(row)
    return rows


# -- P2: claims on the wire -------------------------------------------------


def _span_from_dict(raw) -> EvidenceSpan:
    if not isinstance(raw, dict):
        raise CitationError("an evidence span must be an object")
    try:
        start = float(raw.get("audio_start"))
        end = float(raw.get("audio_end"))
    except (TypeError, ValueError) as exc:
        raise CitationError(
            f"an evidence span needs numeric audio bounds: {exc}"
        ) from exc
    return EvidenceSpan(
        channel=str(raw.get("channel") or "mic"),
        audio_start=start,
        audio_end=end,
        utterance_id=(str(raw["utterance_id"]) if raw.get("utterance_id") else None),
        text=str(raw.get("text") or ""),
    )


def _claim_from_dict(raw) -> Claim:
    """Rebuild a Claim from client JSON — WITHOUT its verdict.

    `verified` and `failures` are deliberately not read back. They are the
    output of verify_all, and accepting them from the wire would make P2.008's
    export gate bypassable by anything that can open a localhost socket: send
    `{"verified": true}` and an uncited claim would walk straight into
    `exportable()`. Every claim that arrives here is re-verified from its
    evidence.
    """
    if not isinstance(raw, dict):
        raise CitationError("a claim must be an object")
    claim_id = str(raw.get("claim_id") or "").strip()
    if not claim_id:
        raise CitationError("every claim needs a claim_id")
    evidence = raw.get("evidence") or []
    depends_on = raw.get("depends_on") or []
    if not isinstance(evidence, list):
        raise CitationError("claim evidence must be a list of spans")
    if not isinstance(depends_on, list):
        raise CitationError("claim depends_on must be a list of claim ids")
    return Claim(
        claim_id=claim_id,
        text=str(raw.get("text") or ""),
        evidence=[_span_from_dict(span) for span in evidence],
        depends_on=[str(parent) for parent in depends_on],
    )


def _claims_payload(claims: list[Claim]) -> list[dict]:
    """Review-queue order, each claim carrying the priority that put it there.

    P2.005 is only useful if the reviewer sees the ordering AND the number
    behind it; shipping the order alone would be an uninspectable ranking.
    """
    return [
        {**claim.to_dict(), "priority": citations.review_priority(claim)}
        for claim in citations.review_queue(claims)
    ]


# -- P4: scope and key ------------------------------------------------------


def _string_list(raw, field: str) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        raise ValueError(f"{field} must be a list of strings")
    return [str(item) for item in raw if str(item).strip()]


def _chat_request_id(data: dict) -> str:
    """Bounded opaque correlation id; legacy callers receive a generated one."""
    raw = data.get("request_id")
    if raw is None:
        return str(uuid.uuid4())
    request_id = str(raw).strip()
    if (
        not request_id
        or len(request_id) > 128
        or any(ord(char) < 33 or ord(char) > 126 for char in request_id)
    ):
        raise ValueError("chat request_id is malformed")
    return request_id


def _mutation_request_id(data: dict, command: str) -> str:
    """Exact bounded renderer correlation for a user-authored mutation.

    A generated id keeps one-release compatibility for older clients, while a
    current client will only accept a reply echoing the exact id it supplied.
    """
    raw = data.get("request_id")
    if raw is None:
        return str(uuid.uuid4())
    if not isinstance(raw, str):
        raise ValueError(f"{command} request_id must be text")
    if (
        not raw
        or len(raw) > 128
        or any(ord(char) < 33 or ord(char) > 126 for char in raw)
    ):
        raise ValueError(f"{command} request_id is malformed")
    return raw


_STORAGE_REQUEST_ID_MAX = 128
_STORAGE_REVISION_MAX = (1 << 53) - 1
_STORAGE_PREVIEW_ID_LENGTHS = frozenset({24, 64})
_STORAGE_PREVIEW_OWNER_MAX = 128


def _storage_request_id(data: dict, *, required: bool) -> str:
    """Return one exact, bounded storage-command correlation identity.

    Legacy callers receive a server-generated identity when the field is
    absent. A correlation-aware consumer has no matching pending request and
    therefore cannot mistake that compatibility response for its own success;
    current pre-correlation consumers retain their single-operation behavior.
    """
    raw = data.get("request_id")
    if raw is None:
        if required:
            raise ValueError("storage request_id is required")
        return str(uuid.uuid4())
    if not isinstance(raw, str):
        raise ValueError("storage request_id must be text")
    if (
        not raw
        or len(raw) > _STORAGE_REQUEST_ID_MAX
        or any(ord(char) < 33 or ord(char) > 126 for char in raw)
    ):
        raise ValueError("storage request_id is malformed")
    # No strip/case-fold: the response echoes the exact opaque wire identity.
    return raw


def _storage_preview_id(data: dict, *, required: bool) -> str | None:
    """Validate a server-minted preview lease without normalizing it."""
    raw = data.get("preview_id")
    if raw is None:
        if required:
            raise ValueError("storage preview_id is required")
        return None
    if (
        not isinstance(raw, str)
        or len(raw) not in _STORAGE_PREVIEW_ID_LENGTHS
        or any(char not in "0123456789abcdef" for char in raw)
    ):
        raise ValueError("storage preview_id is malformed")
    return raw


def _purge_report_summary(reports) -> dict[str, object]:
    """Project local purge evidence into one bounded, content-free wire row."""
    return session_purge.purge_report_summary(reports)


def _public_storage_status(status: dict) -> dict:
    """Validate and redact one local storage scan for the websocket wire."""
    if not isinstance(status, dict):
        raise TypeError("storage status is invalid")
    usage = status.get("usage")
    retention = status.get("retention")
    unreadable = usage.get("unreadable") if isinstance(usage, dict) else None
    expired = status.get("expired_session_ids")
    if not isinstance(usage, dict) or not isinstance(retention, dict):
        raise TypeError("storage status is incomplete")
    if not isinstance(unreadable, (list, tuple)) or not isinstance(
        expired, (list, tuple)
    ):
        raise TypeError("storage status counts are invalid")

    def uint(value, *, positive=False):
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < int(positive)
            or value > _STORAGE_REVISION_MAX
        ):
            raise ValueError("storage status number is invalid")
        return value

    total_gb = usage.get("total_gb")
    if (
        not isinstance(total_gb, (int, float))
        or isinstance(total_gb, bool)
        or not math.isfinite(total_gb)
        or total_gb < 0
    ):
        raise ValueError("storage status size is invalid")
    level = status.get("level")
    message = status.get("message")
    description = retention.get("description")
    retain_days = retention.get("retain_days")
    if level not in {"ok", "warning", "critical"}:
        raise ValueError("storage status level is invalid")
    if not isinstance(message, str) or not message or len(message) > 2_048:
        raise ValueError("storage status message is invalid")
    if not isinstance(description, str) or not description or len(description) > 512:
        raise ValueError("storage retention description is invalid")
    if retain_days is not None:
        retain_days = uint(retain_days, positive=True)
    return {
        "level": level,
        "message": message,
        "usage": {
            "total_bytes": uint(usage.get("total_bytes")),
            "total_gb": float(total_gb),
            "session_count": uint(usage.get("session_count")),
            "largest_bytes": uint(usage.get("largest_bytes")),
            "unreadable_count": uint(len(unreadable)),
            "expired_session_count": uint(len(expired)),
        },
        "threshold_bytes": uint(status.get("threshold_bytes"), positive=True),
        "critical_bytes": uint(status.get("critical_bytes"), positive=True),
        "retention": {
            "retain_days": retain_days,
            "description": description,
        },
    }


def _search_scope_from(data: dict) -> search_index.Scope:
    """Exactly the sessions/projects that arrived on the wire (P4.003).

    There is no branch here that adds one, and no default: an absent scope
    produces an empty Scope, which `SearchIndex.search` refuses outright
    rather than resolving into "everything".
    """
    return search_index.Scope(
        session_ids=frozenset(_string_list(data.get("session_ids"), "session_ids")),
        project_ids=frozenset(_string_list(data.get("project_ids"), "project_ids")),
    )


def _search_index_key() -> bytes:
    """The catalog key, from the app's ONE key-custody path.

    P4.001 wants a platform-wrapped key and `storage_codec` already owns that
    decision for this app: an operator-supplied key if there is one, otherwise
    the Keychain provider, which is `MX.003a` and fails closed. This module
    deliberately does not invent a second key store — a self-issued key
    written next to the catalog would make it LOOK protected while being
    readable by anything that can read the directory, which is worse than an
    honest refusal. So with no key custody available the P4 commands answer
    `search_rejected` and the catalog is simply never created.
    """
    from storage_codec import _default_key_provider, require_durable_key

    master = require_durable_key(_default_key_provider())
    return hmac.new(master, SEARCH_INDEX_KEY_INFO, hashlib.sha256).digest()


def _knowledge_base_path() -> str:
    """Managed, per-OS-user knowledge storage; never a shared-user folder."""
    return os.path.join(_main._application_support_base(), "knowledge-base")


def _source_documents(session_dirs, request_project_id: str):
    """One indexable document per utterance.

    Per-utterance rather than per-session because a `SearchHit` is a POINTER
    the caller resolves against the session folder (P4.001); a session-sized
    pointer would send the reader back to a 90-minute transcript.
    """
    for session_dir in session_dirs:
        session_id = _session_id_of(session_dir)
        project_id = _session_project_id(session_dir) or request_project_id
        for row in _read_utterances(session_dir):
            text = str(row.get("text") or "")
            utterance_id = str(row.get("id") or "")
            if not text.strip() or not utterance_id:
                continue
            yield SourceDocument(
                doc_id=f"{session_id}/{utterance_id}",
                session_id=session_id,
                project_id=project_id,
                text=text,
            )


def _fenced_source_documents(session_dirs, request_project_id: str):
    """Hold each session's producer lease through its index commits.

    ``SearchIndex`` consumes this iterator synchronously.  Keeping the context
    open across each yield closes the source-read/index-write race.  A full
    rebuild deliberately skips an identity that already has a durable purge
    tombstone.
    """
    for session_dir in session_dirs:
        session_id = _session_id_of(session_dir)
        try:
            with session_lifecycle.artifact_producer(session_id):
                yield from _source_documents((session_dir,), request_project_id)
        except session_lifecycle.SessionPurged:
            continue


# -- P5: the injected model -------------------------------------------------


def _ollama_chat_model(cancel_token=None):
    """The production model callable for cited chat.

    Built lazily and only when nothing was injected, so importing this module
    never reaches for a model and no test can accidentally call Ollama. The
    host comes from summarize.OLLAMA_HOST, which refuses anything that is not
    loopback at import time — the zero-egress invariant, unchanged.
    """

    def call(prompt: str) -> str:
        from summarize import OLLAMA_HOST

        model = selected_llm_model()
        kwargs = {"model": model, "prompt": prompt, "stream": True}
        if "qwen3" in model:
            kwargs["think"] = False
        if sys.platform == "win32":
            # Same context as live translation, or the model reloads under it.
            num_ctx, reply = cited_chat.context_budget()
            kwargs["options"] = {"num_ctx": num_ctx, "num_predict": reply, "temperature": 0.1}
            if prompt.startswith(cited_chat._INSTRUCTIONS):  # not the plain-text recap
                kwargs["format"] = "json"
        client = ollama_client.client(OLLAMA_HOST)

        def close_client():
            try:
                client.close()
            except Exception:
                pass

        if cancel_token is not None:
            cancel_token.on_cancel(close_client)
        try:
            if cancel_token is not None and cancel_token.is_cancelled():
                raise ChatDeferred("cancelled")
            response = client.generate(**kwargs)
            pieces: list[str] = []
            for part in response:
                if cancel_token is not None and cancel_token.is_cancelled():
                    raise ChatDeferred("cancelled")
                pieces.append(str(part.get("response") or ""))
            if cancel_token is not None and cancel_token.is_cancelled():
                raise ChatDeferred("cancelled")
            return "".join(pieces)
        except ChatDeferred:
            raise
        except Exception as exc:
            if cancel_token is not None and cancel_token.is_cancelled():
                raise ChatDeferred("cancelled") from exc
            raise
        finally:
            close_client()

    return call


# -- P6: items on the wire --------------------------------------------------


def _item_facts_from_dict(raw) -> ItemFacts:
    if not isinstance(raw, dict):
        raise ChangeReviewError("a change-review item must be an object")
    item_id = str(raw.get("item_id") or "").strip()
    if not item_id:
        raise ChangeReviewError("every change-review item needs an item_id")
    try:
        effective_time = float(raw.get("effective_time") or 0.0)
    except (TypeError, ValueError) as exc:
        raise ChangeReviewError("effective_time must be a number of seconds") from exc
    claim = raw.get("claim")
    return ItemFacts(
        item_id=item_id,
        session_id=str(raw.get("session_id") or ""),
        entity=str(raw.get("entity") or ""),
        attribute=str(raw.get("attribute") or ""),
        value=str(raw.get("value") or ""),
        state=str(raw.get("state") or "open"),
        effective_time=effective_time,
        claim=_claim_from_dict(claim) if claim else None,
    )


def _projection_payload(projection: dict) -> dict:
    return {
        item_id: {
            "status": entry["status"],
            "superseded_by": entry["superseded_by"],
            "confirmed_by": entry["confirmed_by"],
            "item": entry["item"].to_dict(),
        }
        for item_id, entry in projection.items()
    }


class ProtocolHandlerMixin:
    """WebSocket handshake + message-dispatch methods for SidecarServer.

    Pure move from _main.py (MOD.001) — see module docstring above.
    """

    def _capture_preview_bridge(self):
        """Return this server's isolated, default-off preview coordinator."""
        bridge = getattr(self, "_capture_preview_bridge_state", None)
        if type(bridge) is not _CapturePreviewBridge:
            bridge = _CapturePreviewBridge()
            self._capture_preview_bridge_state = bridge
        return bridge

    def _capture_live_batch_arbiter(self, recorder=None, coordinator=None):
        """Return the arbiter selected before this recorder mutated storage.

        A live generation must never re-read the mutable process environment:
        doing so could select append-ledger batching for an incumbent HWM
        coordinator (or disable pairing halfway through a ledger meeting).
        The no-argument branch remains only for pre-Start diagnostics/tests.
        """
        if recorder is None:
            recorder = getattr(self, "active_recorder", None)
        selection = getattr(recorder, "_capture_authority_selection", None)
        admitted = getattr(recorder, "_capture_admitted", None)
        if selection is None:
            if admitted is True or coordinator is not None:
                raise capture_durability.CaptureDurabilityValidationError(
                    "live capture has no frozen authority selection"
                )
            enabled = config.capture_batching_enabled()
        else:
            if (
                type(selection) is not tuple
                or len(selection) != 2
                or type(selection[0])
                is not capture_durability.CaptureAuthorityBackend
                or type(selection[1]) is not bool
            ):
                raise capture_durability.CaptureDurabilityValidationError(
                    "live capture authority selection is invalid"
                )
            backend, enabled = selection
            if (
                coordinator is not None
                and (
                    coordinator is not getattr(recorder, "_capture_durability", None)
                    or coordinator.authority_backend is not backend
                )
            ):
                raise capture_durability.CaptureDurabilityValidationError(
                    "live batch coordinator disagrees with frozen authority"
                )
        if not enabled:
            return None
        arbiter = getattr(self, "_capture_live_batch_arbiter_state", None)
        if type(arbiter) is not capture_live_batch.LiveCaptureBatchArbiter:
            arbiter = capture_live_batch.LiveCaptureBatchArbiter()
            self._capture_live_batch_arbiter_state = arbiter
        return arbiter

    def _capture_live_batch_metrics_snapshot(self) -> dict[str, object]:
        """Return explicit inactive state or bounded live-batch evidence."""
        arbiter = getattr(self, "_capture_live_batch_arbiter_state", None)
        if type(arbiter) is not capture_live_batch.LiveCaptureBatchArbiter:
            return {"schema_version": 1, "enabled": False}
        return arbiter.metrics_snapshot()

    @staticmethod
    def _fold_capture_ingress_queue_metrics(queue_, recorder) -> bool:
        """Idempotently retain a retired/drained queue on its exact owner."""
        try:
            session_id = str(recorder.session_id)
            recorder_incarnation = str(recorder.recorder_incarnation)
            snapshot = queue_.claim_metrics_fold(session_id, recorder_incarnation)
            if snapshot is None:
                return False
            return bool(
                recorder.note_capture_ingress_metrics(
                    snapshot,
                    session_id=session_id,
                    recorder_incarnation=recorder_incarnation,
                )
            )
        except BaseException:
            return False

    def _capture_ingress_metrics_snapshot(self) -> dict[str, int]:
        """Aggregate active receive queues without exposing lane identity."""
        recorder = getattr(self, "active_recorder", None)
        session_id = getattr(recorder, "session_id", None)
        recorder_incarnation = getattr(recorder, "recorder_incarnation", None)
        generation_key = (
            (str(session_id), str(recorder_incarnation))
            if session_id is not None and recorder_incarnation is not None
            else None
        )
        retained_reader = getattr(recorder, "capture_ingress_metrics_snapshot", None)
        retained = (
            retained_reader()
            if callable(retained_reader)
            else {
                "schema_version": 1,
                "completed_queues": 0,
                "pending_records_sum_queue_max": 0,
                "pending_records_single_queue_max": 0,
                "spooled_pending_sum_queue_max": 0,
                "spooled_pending_single_queue_max": 0,
                "spilled_records_total": 0,
                "spilled_bytes_total": 0,
                "terminal_error_count": 0,
            }
        )
        queues = tuple(
            queue_
            for queue_ in getattr(self, "_capture_recv_queues", {}).values()
            if getattr(queue_, "_generation_key", None) == generation_key
            and getattr(queue_, "_metrics_folded_key", None) is None
        )
        snapshots = []
        for queue_ in queues:
            try:
                snapshot = queue_.metrics_snapshot()
            except BaseException:
                continue
            if isinstance(snapshot, dict):
                snapshots.append(snapshot)
        return {
            "schema_version": 1,
            "active_queues": len(snapshots),
            "completed_queues": int(retained["completed_queues"]),
            "pending_records": sum(int(row["pending_records"]) for row in snapshots),
            "pending_records_sum_queue_max": int(
                retained["pending_records_sum_queue_max"]
            )
            + sum(int(row["pending_records_max"]) for row in snapshots),
            "pending_records_single_queue_max": max(
                [
                    int(retained["pending_records_single_queue_max"]),
                    *(int(row["pending_records_max"]) for row in snapshots),
                ]
            ),
            "spooled_pending": sum(int(row["spooled_pending"]) for row in snapshots),
            "spooled_pending_sum_queue_max": int(
                retained["spooled_pending_sum_queue_max"]
            )
            + sum(int(row["spooled_pending_max"]) for row in snapshots),
            "spooled_pending_single_queue_max": max(
                [
                    int(retained["spooled_pending_single_queue_max"]),
                    *(int(row["spooled_pending_max"]) for row in snapshots),
                ]
            ),
            "spilled_records_total": int(retained["spilled_records_total"])
            + sum(int(row["spilled_records_total"]) for row in snapshots),
            "spilled_bytes_total": int(retained["spilled_bytes_total"])
            + sum(int(row["spilled_bytes_total"]) for row in snapshots),
            "unfinished_tasks": sum(int(row["unfinished_tasks"]) for row in snapshots),
            "active_leases": sum(int(row["active_leases"]) for row in snapshots),
            "producer_finished_count": sum(
                bool(row["producer_finished"]) for row in snapshots
            ),
            "terminal_error_count": sum(
                bool(row["terminal_error"]) for row in snapshots
            )
            + int(retained["terminal_error_count"]),
        }

    async def _authenticate(self, ws) -> bool:
        if not self.auth_token:
            return False
        try:
            first = await asyncio.wait_for(ws.recv(), timeout=5.0)
            data = generated_protocol.decode_auth_message(first)
            token = data.get("token")
            if not isinstance(token, str):
                return False
            return hmac.compare_digest(
                token.encode("utf-8"), self.auth_token.encode("utf-8")
            )
        except Exception:
            return False

    def _publish_connection_role(self, websocket, role: str) -> bool:
        """Latch one role before any helper admission mutation.

        The registry and non-observer membership are authoritative for routing
        and visibility.  Read-back is required because tests and fault
        injection may provide containers whose mutators return after doing
        nothing.  A failed publication leaves the socket unusable.
        """
        if role not in {
            ConnectionRole.UI,
            ConnectionRole.AUDIO_PENDING,
            ConnectionRole.AUDIO_V3,
            ConnectionRole.AUDIO_LEGACY,
            ConnectionRole.SCREEN,
        }:
            return False
        try:
            roles = getattr(self, "_connection_roles", None)
            non_observers = getattr(self, "_non_observer_connections", None)
            if type(roles) is not dict or type(non_observers) is not set:
                return False
            if websocket in roles:
                return False
            if role in ConnectionRole.HELPERS:
                non_observers.add(websocket)
                if websocket not in non_observers:
                    return False
            elif websocket in non_observers:
                # Observer and helper membership are mutually exclusive
                # authority, not two best-effort projections. A partial helper
                # publication can never be repaired by relabelling it as UI.
                return False
            roles[websocket] = role
            return roles.get(websocket) == role and (
                (role in ConnectionRole.HELPERS and websocket in non_observers)
                or (role == ConnectionRole.UI and websocket not in non_observers)
            )
        except BaseException:
            return False

    @staticmethod
    def _hello_connection_role(data: dict) -> str:
        """Classify a first hello without mutating protocol/session state."""
        source = data.get("source")
        raw_proto = data.get("proto", 1)
        if source == "screen":
            return ConnectionRole.SCREEN
        if source not in (None, "mic", "system"):
            return ConnectionRole.AUDIO_PENDING
        if isinstance(raw_proto, bool):
            return ConnectionRole.AUDIO_PENDING
        try:
            protocol = int(raw_proto)
        except (TypeError, ValueError, OverflowError):
            return ConnectionRole.AUDIO_PENDING
        if protocol == 3:
            return ConnectionRole.AUDIO_V3
        if protocol in (1, 2):
            return ConnectionRole.AUDIO_LEGACY
        return ConnectionRole.AUDIO_PENDING

    def _declared_capture_sources(self, *, dual_pending: bool = False) -> set[str]:
        """Return the audio channels this session must actually prove started.

        This is intentionally derived from the declared mode, not from the
        helpers that happened to finish their WebSocket hello before Start.
        Native helpers are spawned asynchronously on macOS, so intersecting
        with ``_conn_sources`` made an empty set look fully accepted and let a
        session announce ``recording`` before any capture engine existed.

        A Meeting that still has a possible dual helper waits for both during
        the bounded late-join window.  If that window resolves to the supported
        single-loopback fallback, ``_resolve_dual_pending_timeout`` removes
        only ``system``; the always-required mic/loopback channel remains.
        """
        if self.mode == "online":
            return {"system"}
        if self.mode == "meeting" and (self._dual_active or dual_pending):
            return {"mic", "system"}
        return {"mic"}

    def _accept_connected_legacy_sources(self) -> None:
        """Treat a connected pre-v3 helper's hello as its ready handshake.

        Protocol-v3 helpers must still send ``capture_started``.  Legacy
        helpers have no later acknowledgement, and the browser development
        path proves readiness with its first PCM frame instead (handled in the
        binary-message branch).
        """
        legacy = self._conn_sources - self._capture_v3_sources
        self._capture_accepted.update(self._capture_expected & legacy)

    def _capture_requested_stop_end_ns(
        self, session_id: str, end_offsets: dict, stopped_monotonic_ns: int
    ) -> int:
        """Where coverage ends: the Stop command, or earlier on Windows when
        the app had already stopped both helpers (a failed Stop pressed again).

        The helper sends end-of-audio only when told to stop, and the app tells
        both at once. The LATER one ends the window, so a lane that stopped
        while the other kept delivering still shows what it missed. One lane
        alone proves nothing and keeps the whole window."""
        seen = getattr(self, "_capture_eos_received", {})
        if len(end_offsets) < 2:
            return stopped_monotonic_ns
        received = []
        for channel, row in end_offsets.items():
            eos = seen.get(channel)
            final = row.get("helper_final_sample_count")
            if (eos is None or eos[:2] != (session_id, row.get("stream_epoch"))
                    or final is None or row["durable_end_sample"] < final):
                return stopped_monotonic_ns
            received.append(eos[2])
        return min(stopped_monotonic_ns, max(received))

    def _capture_evidence(
        self,
        channel: str,
        *,
        stopped_monotonic_ns: int,
        eos_timing_ns: tuple[int, int] | None = None,
    ) -> dict:
        """Return coordinate-labelled transport coverage for one channel.

        ``helper_final_sample_count`` is epoch-relative and includes declared
        local gaps; ``durable_end_sample`` is post-alignment session PCM.
        Neither can be compared directly.  This evidence instead counts the
        actual PCM payload samples the sidecar admitted before alignment and
        compares that count with elapsed capture time, excluding server-side
        EOS acknowledgement work that overlapped the recording wall interval.
        """
        raw = int(self._capture_raw_accepted_samples.get(channel, 0))
        started_ns = self._capture_channel_started_ns.get(channel)
        eos_wait_ns = 0
        if started_ns is None:
            expected = None
            ratio = None
            wall_ms = None
        else:
            elapsed_ns = max(0, int(stopped_monotonic_ns) - int(started_ns))
            if eos_timing_ns is not None:
                received_ns, acknowledged_ns = eos_timing_ns
                eos_wait_ns = max(
                    0,
                    min(stopped_monotonic_ns, acknowledged_ns)
                    - max(started_ns, received_ns),
                )
            expected = round((elapsed_ns - eos_wait_ns) * _main.SAMPLE_RATE / 1_000_000_000)
            ratio = round(raw / expected, 6) if expected > 0 else None
            wall_ms = round(elapsed_ns / 1_000_000, 3)
        gap_stats = self._capture_gap_stats.get(channel, {})
        return {
            "raw_accepted_sample_count": raw,
            "coverage_expected_sample_count": expected,
            "coverage_ratio": ratio,
            "wall_ms": wall_ms,
            **({"eos_ack_wait_ms": round(eos_wait_ns / 1_000_000, 3)} if eos_wait_ns else {}),
            "covered_ms": round(raw * 1000 / _main.SAMPLE_RATE, 3),
            "gap_events": int(gap_stats.get("events", 0)),
            "padded_gap_samples": int(gap_stats.get("padded_samples", 0)),
            "largest_gap_ms": round(
                int(gap_stats.get("largest_samples", 0)) * 1000 / _main.SAMPLE_RATE,
                3,
            ),
        }

    def _capture_token_is_draining(
        self,
        websocket,
        source: str | None,
        stream_epoch: int | None,
        session_id: str | None,
    ) -> bool:
        """Whether one pre-authorized v3 stream still owns draining A.

        Stop freezes this exact connection/source/epoch set before its first
        await.  New helpers and epochs are rejected immediately, while bytes
        already queued on an authorized stream may still reach immutable A
        through its validated EOS.  Once ownership is frozen the exception is
        gone, so a late EOS/frame cannot mutate the sealed endpoint.
        """
        return (
            getattr(self, "_capture_owner_state", None) == "draining"
            and session_id is not None
            and session_id == getattr(self, "_stopping_session", None)
            and (websocket, source, stream_epoch)
            in getattr(self, "_draining_capture_tokens", set())
        )

    def _prepare_capture_generation_authority(
        self,
        *,
        session_id: str,
        source: str,
        stream_epoch: int,
        backend: str,
        owner,
    ) -> tuple[CaptureLaneGuard, CaptureGenerationTerminal]:
        """Publish lane + exact-token authority before shared admission.

        The returned objects, not any compatibility set/map, are the only
        authority consulted after admission.  A registry failure therefore
        rejects the hello before ``CaptureProtocolV3Admission.admit`` can
        consume an epoch or expose an owner.
        """
        registry = getattr(self, "_capture_authority_registry", None)
        if type(registry) is not CaptureAuthorityRegistry:
            raise RuntimeError("capture authority registry is unavailable")
        lane_key = (str(session_id), str(source))
        token_key = (*lane_key, int(stream_epoch))
        guard = registry.lane_guards.get(lane_key)
        if guard is None:
            guard = CaptureLaneGuard(
                lane_key[0], lane_key[1], getattr(self, "active_recorder", None)
            )
            registry.lane_guards[lane_key] = guard
            if registry.lane_guards.get(lane_key) is not guard:
                raise RuntimeError("capture lane guard publication failed")
        elif guard.session_id != lane_key[0] or guard.source != lane_key[1]:
            raise RuntimeError("capture lane guard identity mismatch")
        elif guard.state is CaptureAuthorityState.RECOVERY_REQUIRED:
            raise AudioProtocolError("capture lane is fenced pending exact recovery")

        prior_terminal = registry.terminals.get(token_key)
        if prior_terminal is not None:
            # An exact epoch is single-use.  Preserve its already-published
            # object rather than replacing authority before admission rejects
            # the replay.
            raise AudioProtocolError("reused capture stream epoch rejected")
        terminal = CaptureGenerationTerminal(
            lane_key[0],
            lane_key[1],
            token_key[2],
            backend=backend,
            owner=owner,
            recorder=getattr(self, "active_recorder", None),
        )
        registry.terminals[token_key] = terminal
        if registry.terminals.get(token_key) is not terminal:
            raise RuntimeError("capture generation terminal publication failed")
        return guard, terminal

    def _admit_capture_generation_authority(
        self,
        guard: CaptureLaneGuard,
        terminal: CaptureGenerationTerminal,
    ) -> None:
        """Arm the prepublished token immediately before shared mutation."""
        registry = self._capture_authority_registry
        lane_key = (guard.session_id, guard.source)
        token_key = (terminal.session_id, terminal.source, terminal.stream_epoch)
        if (
            registry.lane_guards.get(lane_key) is not guard
            or registry.terminals.get(token_key) is not terminal
            or guard.state is CaptureAuthorityState.RECOVERY_REQUIRED
        ):
            raise RuntimeError("capture authority changed during admission")
        terminal.admitted = True

    def _rotate_capture_authority_registry(
        self,
        session_id: str,
        recorder,
    ) -> None:
        """Install one recorder-bound authority epoch before capture starts.

        Helpers may hello before Start, so matching prepublished objects are
        retained by identity and rebound to the recorder that Start just
        admitted.  Every older session disappears through one registry-pointer
        replacement; its still-running handler retains only its local objects
        and cannot affect the new session.
        """
        old = getattr(self, "_capture_authority_registry", None)
        if type(old) is not CaptureAuthorityRegistry:
            raise RuntimeError("capture authority registry is unavailable")
        session_id = str(session_id)
        replacement = CaptureAuthorityRegistry()
        for key, guard in tuple(old.lane_guards.items()):
            if key[0] != session_id:
                continue
            guard.recorder = recorder
            replacement.lane_guards[key] = guard
        for key, terminal in tuple(old.terminals.items()):
            if key[0] != session_id:
                continue
            terminal.recorder = recorder
            replacement.terminals[key] = terminal
        self._capture_authority_registry = replacement
        if self._capture_authority_registry is not replacement:
            raise RuntimeError("capture authority registry rotation failed")
        preview_bridge = getattr(self, "_capture_preview_bridge_state", None)
        if type(preview_bridge) is _CapturePreviewBridge:
            with contextlib.suppress(BaseException):
                preview_bridge.retire_other_sessions(session_id)

    @staticmethod
    def _require_capture_recovery_authority(
        guard: CaptureLaneGuard | None,
        terminal: CaptureGenerationTerminal | None,
    ) -> bool:
        """Flip already-published authority without allocating or registering."""
        if type(guard) is not CaptureLaneGuard:
            return False
        guard.state = CaptureAuthorityState.RECOVERY_REQUIRED
        if type(terminal) is CaptureGenerationTerminal:
            terminal.state = CaptureAuthorityState.RECOVERY_REQUIRED
            try:
                terminal.settled.set()
            except BaseException:
                pass
        return True



    def _latest_capture_generation_terminal(
        self,
        session_id: str,
        source: str,
        *,
        stream_epoch: int | None = None,
    ) -> CaptureGenerationTerminal | None:
        registry = getattr(self, "_capture_authority_registry", None)
        if type(registry) is not CaptureAuthorityRegistry:
            return None
        if stream_epoch is not None:
            terminal = registry.terminals.get(
                (str(session_id), str(source), int(stream_epoch))
            )
            return (
                terminal
                if type(terminal) is CaptureGenerationTerminal
                and terminal.admitted is True
                else None
            )
        candidates = (
            terminal
            for key, terminal in registry.terminals.items()
            if key[0] == str(session_id)
            and key[1] == str(source)
            and type(terminal) is CaptureGenerationTerminal
            and terminal.admitted is True
        )
        return max(candidates, key=lambda row: row.stream_epoch, default=None)

    def _capture_lane_guard(
        self,
        session_id: str,
        source: str,
    ) -> CaptureLaneGuard | None:
        registry = getattr(self, "_capture_authority_registry", None)
        if type(registry) is not CaptureAuthorityRegistry:
            return None
        return registry.lane_guards.get((str(session_id), str(source)))

    def _release_capture_session_owners(self, session_id: str | None):
        """Revoke every live helper owner for one frozen generation.

        CaptureProtocolV3Admission intentionally retains its session identity
        and epoch tombstones. Only the live owner slots are removed, allowing
        the next session to admit a new socket even when A's EOS ACK was lost
        and its TCP connection remains open.
        """
        if session_id is None:
            return []
        registry = self._capture_admission
        released = []
        for source, active in tuple(registry._active_by_source.items()):
            owner, key = active
            if key[0] != session_id:
                continue
            del registry._active_by_source[source]
            released.append((owner, source))
        for owner, source in released:
            self._retired_capture_owners.add(owner)
            self._capture_recv_cutoff.add(owner)
            with contextlib.suppress(BaseException):
                self._connection_audio_sources.pop(owner, None)
            try:
                source_still_owned = source in self._live_capture_connection_sources()
            except BaseException:
                # A registry read failure cannot justify deleting shared lane
                # topology that may still belong to a live legacy owner.
                source_still_owned = True
            if not source_still_owned:
                self._conn_sources.discard(source)
                self._capture_accepted.discard(source)
            if source not in registry._active_by_source:
                self._capture_v3_sources.discard(source)
        return released

    async def _wait_for_draining_capture_queues(
        self,
        *,
        timeout_seconds: float | None = None,
        stopping_tokens: tuple[tuple[object, str, int], ...] | None = None,
    ) -> set[tuple[object, str, int]]:
        """Boundedly drain frozen local FIFOs before ownership freezes.

        The protocol EOS wait is bounded because a helper can disappear.  Its
        timeout cannot, however, authorize deletion of bytes already received
        into this process's spill queue. `join()` includes the message currently
        being handled, not only queued records. Recheck all queues together so
        a still-live token cannot enqueue behind an earlier per-queue join.
        """
        if timeout_seconds is None:
            timeout_seconds = 6.0
        timeout_seconds = max(0.0, min(float(timeout_seconds), 10.0))
        deadline = time.monotonic() + timeout_seconds
        frozen_tokens = tuple(stopping_tokens) if stopping_tokens is not None else None
        while True:
            queue_tokens: dict[object, set[tuple[object, str, int]]] = {}
            queue_by_socket = getattr(self, "_capture_recv_queues", {})
            tokens = (
                frozen_tokens
                if frozen_tokens is not None
                else tuple(getattr(self, "_draining_capture_tokens", set()))
            )
            for websocket, source, epoch in tokens:
                queue = queue_by_socket.get(websocket)
                if queue is not None:
                    queue_tokens.setdefault(queue, set()).add(
                        (websocket, source, epoch)
                    )
            if not queue_tokens:
                return set()
            # Producer/spool failure is already a terminal capture fault even
            # if the stored prefix happened to drain to unfinished==0 before
            # the handler's final authority-fence turn.  Surface it directly
            # to Stop so that race cannot owner-freeze/seal A in between.
            terminal_error_tokens = {
                token
                for queue, tokens in queue_tokens.items()
                if getattr(queue, "terminal_error", None) is not None
                for token in tokens
            }
            if terminal_error_tokens:
                return terminal_error_tokens
            queues = tuple(queue_tokens)
            remaining = max(0.0, deadline - time.monotonic())
            try:
                await asyncio.wait_for(
                    asyncio.gather(*(queue.join() for queue in queues)),
                    timeout=remaining,
                )
            except asyncio.TimeoutError:
                pass
            if all(
                int(
                    getattr(
                        queue, "_unfinished", getattr(queue, "_unfinished_tasks", 0)
                    )
                )
                == 0
                for queue in queues
            ):
                recorder = getattr(self, "active_recorder", None)
                for queue in queues:
                    self._fold_capture_ingress_queue_metrics(queue, recorder)
                return set()
            if time.monotonic() >= deadline:
                return {
                    token
                    for queue, tokens in queue_tokens.items()
                    if int(
                        getattr(
                            queue, "_unfinished", getattr(queue, "_unfinished_tasks", 0)
                        )
                    )
                    != 0
                    for token in tokens
                }

    def _fence_capture_drain_timeout(
        self,
        session_id: str,
        outstanding: set[tuple[object, str, int]],
    ) -> None:
        """Fence timed-out lanes and abandon only their unread FIFO tails.

        An active lease remains owned by its sole consumer; ``abort`` accounts
        only queued records.  Stop returns without owner-freeze/seal and a retry
        cannot proceed until the real lease releases or verified native recovery
        resolves the lane.
        """
        error = RuntimeError(
            "capture Stop barrier expired with active receive authority"
        )
        queues = getattr(self, "_capture_recv_queues", {})
        producers = getattr(self, "_capture_recv_producers", {})
        consumers = getattr(self, "_capture_recv_consumers", {})
        cancel_requested = getattr(self, "_capture_recv_cancel_requested", None)
        if not isinstance(cancel_requested, set):
            cancel_requested = set()
            self._capture_recv_cancel_requested = cancel_requested
        for owner, source, epoch in tuple(outstanding):
            try:
                guard = self._capture_lane_guard(session_id, source)
                terminal = self._latest_capture_generation_terminal(
                    session_id, source, stream_epoch=epoch
                )
                self._require_capture_recovery_authority(guard, terminal)
                recorder = getattr(guard, "recorder", None) or getattr(
                    terminal, "recorder", None
                )
            except BaseException:
                recorder = None
            with contextlib.suppress(BaseException):
                self._capture_recv_cutoff.add(owner)
            queue = queues.get(owner)
            if queue is not None:
                with contextlib.suppress(BaseException):
                    queue.abort(error)
            if owner not in cancel_requested:
                cancel_requested.add(owner)
                for task in (producers.get(owner), consumers.get(owner)):
                    if task is not None and not task.done():
                        with contextlib.suppress(BaseException):
                            task.cancel()
            try:
                marker = getattr(recorder, "mark_capture_fault", None)
                if callable(marker):
                    marker(
                        f"{source} capture receive barrier timed out; exact "
                        "generation remains recovery-required",
                        declared=False,
                    )
            except BaseException:
                pass

    def _note_capture_reconciliation(self, channel: str, reconciliation) -> None:
        """Accumulate declared transport gaps in the session sample clock."""
        missing = int(getattr(reconciliation, "missing_samples", 0) or 0)
        if missing <= 0:
            return
        stats = self._capture_gap_stats.setdefault(
            channel, {"events": 0, "largest_samples": 0}
        )
        stats["events"] += 1
        stats["padded_samples"] = stats.get("padded_samples", 0) + missing
        stats["largest_samples"] = max(stats["largest_samples"], missing)

    @staticmethod
    def _capture_dropped_chunks_fault(channel: str, row: dict) -> str | None:
        """Undeclared-fault text for helper-reported dropped chunks, if any.

        Chunks the helper dropped are not a new loss when every sample it
        produced is already either accepted or zero-padded in a declared gap
        (helper final == raw accepted + padded): that is the same gap, already
        declared, and counting it again at Stop would turn a saved-with-gaps
        meeting into an undeclared fault.
        """
        dropped = row.get("dropped_chunks", 0)
        if not isinstance(dropped, int) or dropped <= 0:
            return None
        final = row.get("helper_final_sample_count")
        raw = row.get("raw_accepted_sample_count")
        padded = row.get("padded_gap_samples")
        if (
            type(final) is int
            and type(raw) is int
            and type(padded) is int
            and padded > 0
            and raw + padded == final
        ):
            return None
        return f"{channel} capture dropped {dropped} authoritative chunks"

    @staticmethod
    def _capture_coverage_fault(channel: str, row: dict) -> str | None:
        expected = row.get("coverage_expected_sample_count")
        ratio = row.get("coverage_ratio")
        min_seconds = 5.0
        min_ratio = 0.90
        if (
            not isinstance(expected, int)
            or expected < round(min_seconds * _main.SAMPLE_RATE)
            or not isinstance(ratio, (int, float))
            or ratio >= min_ratio
        ):
            return None
        return (
            f"{channel} capture sample coverage was {ratio * 100:.2f}% "
            f"({row['raw_accepted_sample_count']} raw accepted of {expected} "
            "expected samples)"
        )

    def _signal_capture_evidence(self, channel: str) -> dict:
        """WP-C2 (item #2, 2026-08-19 wave): additive signal-aware coverage
        evidence for one channel, read from the shared AudioTimeline's
        always-on zero-run/near-silent counters (`audio_protocol.py`'s
        `AudioTimeline.signal_coverage`). Returns ``{}`` if the timeline has
        not observed this channel yet this session (mirrors
        `_capture_evidence`'s own None-safe shape for "no data").

        New method, not a change to `_capture_evidence` above -- keeps this
        pass inside its file-ownership boundary (only new functions/
        branches in this file this wave, no edits to a function body owned
        by a concurrent stream). Not yet called from the `stop` handler's
        per-channel evidence loop (`row.update(self._capture_evidence(...))`,
        this file) for the same reason; wiring it in is exactly:

            row.update(self._signal_capture_evidence(channel))

        added as a new line immediately after that existing call, plus
        passing `signal_coverage=self._audio_timeline.signal_coverage_
        snapshot()` into the `record_capture_end_offsets(...)` call this
        file already makes at Stop so it survives into persisted
        `session.json` (that parameter is additive/optional and defaults to
        `None` -- see `session_recovery.py`'s docstring there).
        """
        return self._audio_timeline.signal_coverage(channel) or {}

    def _capture_health_evidence(self, channel: str) -> dict:
        """WP-C3 (item #3, 2026-08-19 wave): current live capture-health
        verdict for one channel (`AudioTimeline.capture_health`), inert
        unless explicit local diagnostics are enabled. Returns ``{}`` when the
        check is off or the rolling window has not filled yet.

        New method, same file-ownership reasoning as
        `_signal_capture_evidence` above. The live, always-on half of item
        #3 (a stderr log line the first time a channel crosses the
        configured zero-ratio threshold, and again on recovery) already
        runs with zero wiring needed here -- it fires directly from
        `AudioTimeline.align()`, which this file already calls on every
        frame. This method exists for a future POLLED surface (e.g.
        merging into the periodic `"metrics"` WS message's `channels`
        sub-object, built by `job_scheduler.py::_runtime_metrics_loop` /
        `main.py`'s per-commit path via `metrics.channel_summaries()` --
        both outside this pass's file ownership) that wants the current
        verdict on demand rather than watching the log.
        """
        return self._audio_timeline.capture_health(channel) or {}

    async def _announce_recording_if_capture_accepted(
        self, session_id: str | None
    ) -> None:
        if (
            session_id is None
            or session_id != self.session_id
            or session_id == getattr(self, "_stopping_session", None)
            or getattr(self, "_shutting_down", False)
            or self._recording_announced_session == session_id
            # ``set().issubset(...)`` is True.  A capture-required mode may
            # never turn that mathematical vacuity into a user-facing success.
            or not self._capture_expected
            or not self._capture_expected.issubset(self._capture_accepted)
        ):
            return
        self._recording_announced_session = session_id
        await self.broadcast(
            {
                "type": "status",
                "status": "recording",
                "recording": True,
                "session_id": session_id,
            }
        )
        # The status fan-out can yield; Stop/shutdown may supersede the
        # second capture claim while preserving earned draining authority.
        if (
            session_id != self.session_id
            or session_id == getattr(self, "_stopping_session", None)
            or getattr(self, "_shutting_down", False)
        ):
            return
        recording_state = {
            "type": "session_state",
            "session_id": session_id,
            "state": "recording",
            "phase": "capture",
            "completed": 0,
            "total": 0,
            "detail": None,
            "recoverable": True,
        }
        coordinator = getattr(
            getattr(self, "active_recorder", None), "_capture_durability", None
        )
        profile = getattr(coordinator, "durability_profile", None)
        if profile is capture_hwm.DurabilityProfile.WINDOWS_DEV_ORDINARY_FLUSH:
            recording_state["power_loss_contract"] = False
        await self.broadcast(recording_state)

    def _start_dual_pending_grace(self, pending: bool) -> None:
        """Wave 2 (RE_AUDIT_2026-07-27 macOS session-barrier finding): arm (or
        clear) the late-join grace window for the session `self.session_id`
        already minted by the caller ("start"). While armed, a "system" hello
        landing within MEETING_DUAL_LATE_JOIN_GRACE_SEC still upgrades this
        session to dual (see _activate_late_dual_system_channel); after it
        elapses, _resolve_dual_pending_timeout finalizes mic-only so the
        "recording" announcement (and thus the frontend) isn't blocked behind
        a system helper that never arrives at all (denied permission, crashed,
        or the legitimate single-mic fallback that never even tried).
        """
        if not pending:
            self._dual_pending_deadline = 0.0
            return
        session_id = self.session_id
        self._dual_pending_deadline = (
            time.monotonic() + _main.MEETING_DUAL_LATE_JOIN_GRACE_SEC
        )
        deadline = self._dual_pending_deadline
        asyncio.create_task(
            self._resolve_dual_pending_timeout(session_id, deadline),
            name=f"dual-pending-grace:{session_id}",
        )

    async def _resolve_dual_pending_timeout(
        self,
        session_id: str,
        deadline: float,
    ) -> None:
        """Wave 2: finalize a meeting session as mic-only once its late-join
        grace window (see _start_dual_pending_grace) elapses without a
        "system" hello ever landing. A no-op if the session already moved on
        (Stop/new Start) or already resolved (dual activated, or this exact
        timeout already ran once)."""
        remaining = deadline - time.monotonic()
        if remaining > 0:
            await asyncio.sleep(remaining)
        if (
            self.session_id != session_id
            or getattr(self, "_stopping_session", None) == session_id
            or getattr(self, "_shutting_down", False)
            or self._dual_pending_deadline != deadline
            or self._dual_active
            or "system" not in self._capture_expected
        ):
            return
        print(
            f"[sidecar] meeting dual-capture late-join window elapsed — "
            f"finalizing session {session_id} as mic-only",
            flush=True,
        )
        self._capture_expected = self._capture_expected - {"system"}
        await self._announce_recording_if_capture_accepted(session_id)

    async def _activate_late_dual_system_channel(self, session_id: str) -> None:
        """Wave 2 (RE_AUDIT_2026-07-27 macOS session-barrier finding): a
        "system" hello landing after "start" already ran for a mic-only
        meeting session -- but still inside MEETING_DUAL_LATE_JOIN_GRACE_SEC
        (see _start_dual_pending_grace) -- upgrades the CURRENT session to
        dual instead of letting _route_frame permanently drop every
        subsequent system-audio frame for it (see that method's docstring).
        Mirrors handle_command("start")'s own "needs_system_activation" path
        for the analogous already-dual-at-Start case; this is the same
        activation, just triggered by the late hello instead of by "start"
        itself, so a slow-but-real ScreenCaptureKit startup is still folded
        into the session rather than silently discarded for its whole life.
        """
        recorder = getattr(self, "active_recorder", None)
        if (
            self.session_id != session_id
            or self._dual_active
            or session_id == getattr(self, "_stopping_session", None)
            or not self._recorder_owns_unsealed_session(recorder, session_id)
        ):
            return
        expected_context = getattr(self, "_meeting_hotword_context", None)
        expected_primary = getattr(self, "pipeline", None)
        # Durable successor liability is the admission point. Do not expose a
        # runtime system channel that has no OPEN proof, and re-use the exact
        # admitted recorder captured above rather than a later live pointer.
        self._open_capture_only_interval(
            "system", session_id=session_id, recorder=recorder
        )
        if (
            self.session_id != session_id
            or session_id == getattr(self, "_stopping_session", None)
            or self.active_recorder is not recorder
            or not self._recorder_owns_unsealed_session(recorder, session_id)
        ):
            return
        self._dual_active = True
        self._reset_system_signal_monitor()
        self._dual_pending_deadline = 0.0
        self._dropped_system_frame_logged = False
        self._capture_expected = self._capture_expected | {"system"}
        # Canonical capture begins immediately. Heavy model activation is an
        # optional, generation-checked follower and may never create an audio
        # hole while it waits.
        self._capture_only_channels.add("system")
        if self._capture_only_active:
            # Heavyweight pipelines aren't built yet -- _load_model()'s own
            # dual-activation branch (guarded on self._dual_active and
            # "system" in self._capture_only_channels) picks this up once the
            # model finishes loading.
            self._capture_only_channels.add("system")
            await self._announce_recording_if_capture_accepted(session_id)
            return
        if expected_primary is None or not getattr(
            expected_primary, "recording", False
        ):
            return  # primary itself isn't live -- nothing to attach a secondary to
        self._schedule_system_pipeline_activation(
            session_id, expected_context, expected_primary
        )
        await self._announce_recording_if_capture_accepted(session_id)

    async def _reload_glossary(self, *, announce: bool = True):
        """Republish the terminology snapshot and say whether it took.

        2026-08-06 audit (F-4): extracted from the `reload_glossary` branch so
        the live term intake activates through exactly the same path rather
        than a second copy of it.

        The reload is wrapped because `TerminologyEngine.reload()` calls
        `verify_production_base_glossary()`, which raises in production when
        the installed base bundle fails its integrity check. Nothing sent
        `reload_glossary` from the UI before F-4, so that raise had no live
        caller; now it does, and letting it unwind would drop the WebSocket
        connection mid-meeting. Failing here is safe in the way that matters:
        `_publish_snapshot` verifies BEFORE it assigns, so a refused reload
        leaves the previously-verified glossary in force -- the engine keeps
        working, and the user is told the reload did not take instead of
        being shown a success it did not get.
        """
        try:
            self.term_engine.reload()
        except (RuntimeError, OSError) as e:
            print(f"[sidecar] glossary reload refused: {e}", flush=True)
            if announce:
                await self.broadcast(
                    error_message("glossary_reload_failed", str(e), cmd="reload_glossary")
                )
            return False, str(e)
        if self.stt is not None:
            self.stt.whisper_prompt = self.term_engine.get_whisper_prompt()
        print("[sidecar] Glossary reloaded")
        if announce:
            await self.broadcast({"type": "ack", "cmd": "reload_glossary"})
        return True, None

    @staticmethod
    def _context_for_terms(session_id: str, terms: tuple[str, ...], current):
        """Return the idempotent/current or next frozen runtime revision."""
        if (
            isinstance(current, asr_hotword_bias.MeetingHotwordContext)
            and current.session_id == session_id
        ):
            if current.terms == terms:
                return current
            revision = current.revision + 1
        else:
            revision = 0
        return asr_hotword_bias.MeetingHotwordContext(
            session_id=session_id, terms=terms, revision=revision
        )

    def _publish_meeting_hotword_context(self, context) -> None:
        """Atomically swap server + live channel pointers (objects stay frozen)."""
        pipelines = [
            pipeline
            for pipeline in (
                getattr(self, "pipeline", None),
                getattr(self, "pipeline_system", None),
            )
            if pipeline is not None
        ]
        for pipeline in pipelines:
            bound = getattr(pipeline, "_session_id_snapshot", None)
            if (
                context is not None
                and bound is not None
                and bound != context.session_id
            ):
                raise ValueError("pipeline meeting ASR context session mismatch")
        # All validation is complete and these are plain pointer assignments;
        # no user/test-double callback can throw halfway through publication.
        for pipeline in pipelines:
            pipeline._meeting_hotword_context = context
        self._meeting_hotword_context = context

    def _meeting_generation_is_current(
        self,
        session_id,
        context,
        primary,
        *,
        require_primary_recording: bool,
        require_primary_bound: bool = True,
    ) -> bool:
        """Revalidate an immutable session generation after an await."""
        if (
            session_id is None
            or getattr(self, "_stopping_session", None) == session_id
            or self.session_id != session_id
            or getattr(self, "_meeting_hotword_context", None) is not context
            or getattr(self, "pipeline", None) is not primary
            or primary is None
        ):
            return False
        if context is not None and context.session_id != session_id:
            return False
        if require_primary_bound and (
            getattr(primary, "_session_id_snapshot", None) != session_id
            or getattr(primary, "_meeting_hotword_context", None) is not context
        ):
            return False
        if require_primary_recording and (
            not getattr(primary, "recording", False)
            or not getattr(primary, "_accepting_audio", True)
        ):
            return False
        recorder = getattr(self, "active_recorder", None)
        recorder_session = getattr(recorder, "session_id", session_id)
        if recorder_session not in (None, session_id) or bool(
            getattr(recorder, "_sealed", False)
        ):
            return False
        return True

    async def _activate_system_pipeline_generation(
        self,
        session_id,
        context,
        primary,
    ) -> bool:
        """Build/attach exactly one secondary for one admitted generation."""
        if getattr(self, "_shutting_down", False):
            return False
        lock = getattr(self, "_system_activation_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._system_activation_lock = lock
        async with lock:
            if (
                not self._meeting_generation_is_current(
                    session_id,
                    context,
                    primary,
                    require_primary_recording=True,
                )
                or not self._dual_active
            ):
                return False
            existing = getattr(self, "pipeline_system", None)
            system_stt = self._system_stt_prewarmed if existing is None else None
            if existing is None and system_stt is None:
                system_stt = await asyncio.to_thread(
                    self._build_live_channel_stt,
                    "system",
                    session_id=session_id,
                    meeting_hotword_context=context,
                )

            # A same-session context revision may have advanced while the model
            # container was being built. The container itself stores no meeting
            # terms; create the Pipeline only after switching to the latest exact
            # frozen object. A different session/primary never inherits it.
            live_context = getattr(self, "_meeting_hotword_context", None)
            if (
                self.session_id == session_id
                and self.pipeline is primary
                and isinstance(live_context, asr_hotword_bias.MeetingHotwordContext)
                and live_context.session_id == session_id
                and live_context is not context
            ):
                context = live_context
            if (
                not self._meeting_generation_is_current(
                    session_id,
                    context,
                    primary,
                    require_primary_recording=True,
                )
                or not self._dual_active
            ):
                return False

            recorder = getattr(self, "active_recorder", None)
            interval = getattr(self, "_capture_only_intervals", {}).get("system")
            if not (
                interval is not None
                and interval.get("session_id") == session_id
                and interval.get("recorder") is recorder
            ):
                detail = (
                    "Canonical system-channel audio remains durable, but its "
                    "automatic transcription recovery journal is incomplete; "
                    "system processing stays capture-only."
                )
                marker = getattr(recorder, "mark_processing_fault", None)
                if callable(marker):
                    marker(detail)
                self._capture_pipeline_detail = detail
                # Raising prevents the completion callback from immediately
                # rescheduling a tight failing loop. Stop retries the same
                # deterministic ranges before seal.
                raise RuntimeError("system capture recovery ownership is incomplete")

            if existing is not None:
                if not getattr(existing, "recording", False):
                    try:
                        self._start_pipeline_for_session(existing, session_id, context)
                    except Exception:
                        self._abort_pipeline_processing_only(existing)
                        raise
                self._capture_only_channels.discard("system")
                return True

            if self.pipeline_system is not None:
                # A non-cooperating embedder assigned one despite the lock.
                return False

            candidate = None
            try:
                candidate = _main.Pipeline(
                    self,
                    self.term_engine,
                    engine=self.engine,
                    source="system",
                    primary=primary,
                    stt_override=system_stt,
                )
                self._start_pipeline_for_session(candidate, session_id, context)
            except asyncio.CancelledError:
                self._abort_pipeline_processing_only(candidate)
                raise
            except Exception:
                self._abort_pipeline_processing_only(candidate)
                raise
            self.pipeline_system = candidate
            if self._system_stt_prewarmed is system_stt:
                self._system_stt_prewarmed = None
            self._capture_only_channels.discard("system")
            return True

    def _schedule_system_pipeline_activation(
        self,
        session_id,
        context,
        primary,
    ) -> asyncio.Task | None:
        """Single-flight optional activation; capture remains authoritative."""
        if getattr(self, "_shutting_down", False):
            return None
        active = getattr(self, "_system_activation_task", None)
        if active is not None and not active.done():
            return active
        task = asyncio.create_task(
            self._activate_system_pipeline_generation(session_id, context, primary),
            name=f"system-pipeline-activation:{session_id}",
        )
        self._system_activation_task = task

        def _done(done):
            if self._system_activation_task is done:
                self._system_activation_task = None
            try:
                attached = bool(done.result())
            except asyncio.CancelledError:
                return
            except Exception as exc:
                print(f"[sidecar] system-channel activation skipped: {exc}", flush=True)
                return
            # Stop A / Start B can overtake A's raw build. Once A safely loses
            # its CAS, schedule the exact current generation rather than leaving
            # B permanently capture-only.
            if (
                not getattr(self, "_shutting_down", False)
                and not attached
                and self.pipeline_system is None
                and self.session_id is not None
                and self._dual_active
                and "system" in self._capture_only_channels
                and getattr(self.pipeline, "recording", False)
            ):
                self._schedule_system_pipeline_activation(
                    self.session_id, self._meeting_hotword_context, self.pipeline
                )

        task.add_done_callback(_done)
        return task

    def _start_pipeline_for_session(
        self,
        pipeline,
        session_id,
        context,
        **kwargs,
    ):
        """Call the modern API once, or a known legacy signature once.

        Never retry after TypeError: a real start may have admitted a recorder
        before an internal TypeError, and invoking it twice would corrupt the
        lifecycle transaction.
        """
        start = pipeline.start
        parameters = inspect.signature(start).parameters
        modern = "meeting_hotword_context" in parameters or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        )
        if modern:
            capture_channel = getattr(pipeline, "_capture_channel_snapshot", None) or (
                getattr(self, "_primary_capture_channel", None)
                if pipeline is getattr(self, "pipeline", None)
                else getattr(pipeline, "source", None)
            )
            call_kwargs = {
                "session_id": session_id,
                "meeting_hotword_context": context,
                **kwargs,
            }
            if "capture_channel" in parameters or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
            ):
                call_kwargs["capture_channel"] = capture_channel
            return start(**call_kwargs)
        pipeline._session_id_snapshot = session_id
        pipeline._meeting_hotword_context = context
        pipeline._capture_channel_snapshot = (
            getattr(self, "_primary_capture_channel", None)
            if pipeline is getattr(self, "pipeline", None)
            else getattr(pipeline, "source", "mic")
        )
        return start(**kwargs)

    @staticmethod
    def _stop_pipeline_for_session(pipeline, *, finalize_recorder: bool, secondary_flush=None):
        """Call a modern or known legacy stop signature exactly once.

        Production ``Pipeline.stop_and_flush`` accepts ``finalize_recorder``;
        one-release embedders and protocol fixtures expose the original no-arg
        coroutine. Signature binding happens before invocation so compatibility
        never retries a stop that may already have mutated processing state.
        """
        stop = pipeline.stop_and_flush
        parameters = inspect.signature(stop).parameters
        modern = "finalize_recorder" in parameters or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        )
        if secondary_flush is not None and "secondary_flush" in parameters:
            return stop(finalize_recorder=finalize_recorder, secondary_flush=secondary_flush)
        if modern:
            return stop(finalize_recorder=finalize_recorder)
        return stop()

    @staticmethod
    def _abort_pipeline_processing_only(pipeline) -> None:
        """Best-effort retirement that never finalizes the shared recorder."""
        if pipeline is None:
            return
        stop = getattr(pipeline, "stop", None)
        if callable(stop):
            try:
                parameters = inspect.signature(stop).parameters
                if "finalize_recorder" in parameters or any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
                ):
                    stop(finalize_recorder=False)
                else:
                    stop()
            except Exception:
                pass
        for task_name in ("_stt_task", "_mt_task", "_speaker_task"):
            task = getattr(pipeline, task_name, None)
            if task is not None and not task.done():
                task.cancel()
        stop_drafts = getattr(pipeline, "_stop_draft_helpers", None)
        if callable(stop_drafts):
            try:
                stop_drafts()
            except Exception:
                pass
        pipeline.recording = False
        pipeline._accepting_audio = False

    @staticmethod
    def _recorder_owns_unsealed_session(recorder, session_id) -> bool:
        if (
            recorder is None
            or getattr(recorder, "session_id", None) != session_id
            or bool(getattr(recorder, "_sealed", False))
        ):
            return False
        admitted = getattr(recorder, "_capture_admitted", None)
        if admitted is not None:
            return admitted is True
        state = getattr(recorder, "_state", None)
        if isinstance(state, dict):
            return state.get("lifecycle_state") == "recording"
        # Lightweight/legacy embedders can expose an explicit admission bit.
        return bool(getattr(recorder, "capture_admitted", False))

    @staticmethod
    def _recorder_has_admitted_unsealed_session(recorder) -> bool:
        """Return whether *any* durable generation still owns capture.

        This is intentionally separate from the exact-session predicate above:
        a stale admitted A encountered while attempting B must never be rotated
        away as if it were a partial B start.
        """
        if recorder is None or bool(getattr(recorder, "_sealed", False)):
            return False
        admitted = getattr(recorder, "_capture_admitted", None)
        if admitted is not None:
            return admitted is True
        state = getattr(recorder, "_state", None)
        if isinstance(state, dict):
            return state.get("lifecycle_state") == "recording"
        return bool(getattr(recorder, "capture_admitted", False))

    async def _refuse_start_lifecycle_authority(self) -> None:
        """Expose a repairable Start-integrity refusal without an identity.

        ``SessionWorkBusy`` means the lifecycle lock/tombstone authority could
        not be trusted or reached.  It is explicitly not evidence that the
        requested identity was purged, and no candidate identity may escape
        on the wire as though a meeting had been admitted.
        """
        await self.broadcast(
            error_message(
                "purge_refused",
                "Recording did not start because session integrity storage "
                "is temporarily unavailable. Repair storage permissions and "
                "try Start again.",
                session_id=None,
                reason="session_lifecycle_authority_unavailable",
            )
        )

    def _discard_failed_recorder_admission(self, recorder) -> None:
        """Rotate away from a partial durable recorder without deleting it."""
        if recorder is None or recorder is not getattr(self, "active_recorder", None):
            return
        if self._recorder_has_admitted_unsealed_session(recorder):
            # This is a live generation (possibly a stale A encountered while
            # attempting B), never a failed staging object.
            return
        # A partially-created session directory is recovery evidence, not an
        # active recorder.  Best-effort terminal marking prevents it from being
        # mistaken for a live ``starting`` session on the next boot; failures of
        # this diagnostic transition cannot block rotation to a clean recorder.
        mark_failed = getattr(recorder, "mark_failed_admission", None)
        if callable(mark_failed):
            try:
                mark_failed()
            except Exception:
                pass
        close_pcm = getattr(recorder, "_close_pcm_files", None)
        if callable(close_pcm):
            try:
                close_pcm()
            except Exception:
                pass
        new_recorder = _main._new_session_recorder()
        v3 = getattr(self, "_v3", None)
        if v3 is not None:
            v3.attach(new_recorder)
        self.active_recorder = new_recorder
        _main._RECORDER = new_recorder
        for pipeline in (
            getattr(self, "pipeline", None),
            getattr(self, "pipeline_system", None),
        ):
            if pipeline is not None and getattr(pipeline, "recorder", None) is recorder:
                pipeline.recorder = new_recorder

    def _next_storage_revision(self) -> int:
        """Reserve a process-monotonic, JavaScript-safe storage revision.

        All callers run on the server event loop and reserve before their
        first await or filesystem operation. Thus a slow older scan retains a
        lower revision even if its broadcast arrives after a newer request.
        Reconnect resets consumer ordering state, so process-local scope is
        sufficient and avoids treating an un-fsynced counter as authority.
        """
        current = getattr(self, "_storage_revision", 0)
        if isinstance(current, bool) or not isinstance(current, int) or current < 0:
            raise generated_protocol.ProtocolSurfaceError(
                "storage revision state is invalid"
            )
        if current >= _STORAGE_REVISION_MAX:
            raise generated_protocol.ProtocolSurfaceError(
                "storage revision space is exhausted"
            )
        revision = current + 1
        self._storage_revision = revision
        return revision

    @staticmethod
    def _storage_preview_attr(kind: str) -> str:
        try:
            return {
                "compaction": "_storage_compaction_preview",
                "retention": "_retention_preview",
                "purge_expired": "_purge_expired_preview",
                "purge_session": "_purge_session_lease",
            }[kind]
        except KeyError as exc:
            raise ValueError("unknown storage preview kind") from exc

    def _commit_storage_preview(
        self, kind: str, revision: int, lease: dict, requester
    ) -> bool:
        """Publish only this requester's newest preview for one bounded kind."""
        attr = self._storage_preview_attr(kind)
        clients = getattr(self, "clients", None)
        if (
            requester is not None
            and isinstance(clients, set)
            and requester not in clients
        ):
            raise ValueError("storage requester is no longer active")
        owner_key = 0 if requester is None else id(requester)
        leases = getattr(self, "_storage_preview_leases", None)
        if leases is None:
            leases = self._storage_preview_leases = {}
        kind_leases = leases.setdefault(kind, {})
        highwaters = getattr(self, "_storage_preview_highwater", None)
        if highwaters is None:
            highwaters = self._storage_preview_highwater = {}
        kind_highwaters = highwaters.setdefault(kind, {})
        fences = getattr(self, "_storage_preview_fences", {})
        if revision <= int(fences.get(kind, 0)):
            return False
        prior_row = kind_highwaters.get(owner_key)
        if prior_row is not None and prior_row.get("owner") is not requester:
            raise ValueError("storage requester identity was reused")
        prior = prior_row.get("revision", 0) if prior_row is not None else 0
        if revision <= prior:
            return False
        if owner_key not in kind_highwaters and (
            len(kind_highwaters) >= _STORAGE_PREVIEW_OWNER_MAX
        ):
            raise ValueError("too many storage preview requesters")
        row = {**lease, "owner": requester, "revision": revision}
        kind_highwaters[owner_key] = {
            "owner": requester,
            "revision": revision,
        }
        kind_leases[owner_key] = row
        if requester is None:
            # Historical one-slot seam for single-client embedders/tests.
            setattr(self, attr, row)
        return True

    def _consume_storage_preview(self, kind: str, requester) -> dict | None:
        """Consume exactly one requester-owned lease before mutation begins."""
        attr = self._storage_preview_attr(kind)
        owner_key = 0 if requester is None else id(requester)
        leases = getattr(self, "_storage_preview_leases", {})
        kind_leases = leases.get(kind, {})
        lease = kind_leases.get(owner_key)
        if lease is None and requester is None:
            lease = getattr(self, attr, None)
        if not isinstance(lease, dict) or lease.get("owner") is not requester:
            return None
        kind_leases.pop(owner_key, None)
        if requester is None:
            setattr(self, attr, None)
        return lease

    def _reject_storage_preview_revision(
        self, kind: str, revision: int, requester
    ) -> None:
        """Advance one owner's high-water mark without issuing a lease."""
        committed = self._commit_storage_preview(
            kind,
            revision,
            {"id": None, "invalid": True},
            requester,
        )
        if committed:
            self._consume_storage_preview(kind, requester)

    def _invalidate_storage_previews(self, requester=None) -> None:
        """Drop three fixed-size leases, optionally only for one connection."""
        kinds = ("compaction", "retention", "purge_expired", "purge_session")
        if requester is None:
            fence_revision = self._next_storage_revision()
            for kind in kinds:
                self._fence_storage_preview_kind(kind, fence_revision)
            return
        leases = getattr(self, "_storage_preview_leases", {})
        highwaters = getattr(self, "_storage_preview_highwater", {})
        owner_key = 0 if requester is None else id(requester)
        for kind in kinds:
            kind_leases = leases.get(kind, {})
            lease = kind_leases.get(owner_key)
            if isinstance(lease, dict) and lease.get("owner") is requester:
                kind_leases.pop(owner_key, None)
            kind_highwaters = highwaters.get(kind, {})
            row = kind_highwaters.get(owner_key)
            if isinstance(row, dict) and row.get("owner") is requester:
                kind_highwaters.pop(owner_key, None)

    def _fence_storage_preview_kind(self, kind: str, revision: int) -> None:
        """Globally retire completed and still-running older consent scans."""
        attr = self._storage_preview_attr(kind)
        leases = getattr(self, "_storage_preview_leases", {})
        highwaters = getattr(self, "_storage_preview_highwater", {})
        leases.pop(kind, None)
        highwaters.pop(kind, None)
        setattr(self, attr, None)
        fences = getattr(self, "_storage_preview_fences", None)
        if fences is None:
            fences = self._storage_preview_fences = {}
        fences[kind] = max(int(fences.get(kind, 0)), int(revision))

    def _begin_purge_session_preview(self) -> int:
        """Mark overlapping legacy previews ambiguous using two integers."""
        epoch = int(getattr(self, "_purge_session_overlap_epoch", 0))
        inflight = int(getattr(self, "_purge_session_preview_inflight", 0))
        captured_epoch = epoch
        if inflight > 0:
            epoch += 1
            self._purge_session_overlap_epoch = epoch
        self._purge_session_preview_inflight = inflight + 1
        return captured_epoch

    def _finish_purge_session_preview(self) -> None:
        inflight = int(getattr(self, "_purge_session_preview_inflight", 0))
        self._purge_session_preview_inflight = max(0, inflight - 1)

    async def _send_storage_reply(self, requester, message: dict) -> None:
        """Keep correlated storage state private to its requesting socket."""
        if requester is None:
            # Compatibility for single-client embedders and unit harnesses
            # that call handle_command directly without a connection object.
            await self.broadcast(message)
            return
        timeout = WS_SEND_TIMEOUT_SECONDS
        await asyncio.wait_for(
            requester.send(generated_protocol.encode_ui_event(message)),
            timeout=timeout,
        )

    async def _fail_forward_capture_only(
        self,
        session_id,
        context,
        *,
        dual_pending: bool,
        announce_capture_start: bool = True,
        preserve_capture_expected: bool = False,
    ) -> None:
        """Keep an already-admitted recorder owned after processing failed."""
        # Fail-forward still authorizes native capture. Bind the prepublished
        # helper authority to this exact admitted recorder before publishing
        # any runtime flag/context or capture_start.
        self._rotate_capture_authority_registry(
            session_id, getattr(self, "active_recorder", None)
        )
        primary = getattr(self, "pipeline", None)
        if primary is not None:
            self._abort_pipeline_processing_only(primary)
            primary._session_id_snapshot = session_id
            primary._meeting_hotword_context = context
        self._publish_meeting_hotword_context(context)
        self._capture_only_active = True
        if self._dual_active:
            self._capture_only_channels.add("system")
        if not preserve_capture_expected:
            self._capture_expected = self._declared_capture_sources(
                dual_pending=dual_pending
            )
            self._accept_connected_legacy_sources()
        for channel in set(getattr(self, "_capture_expected", set())) or {"mic"}:
            self._open_capture_only_interval(
                channel,
                session_id=session_id,
                recorder=getattr(self, "active_recorder", None),
            )
        # AU-27/AU-29: this is a successful capture-only admission, including the
        # cold-start path that later calls this helper again if model attach
        # fails. Session identity makes both boundaries idempotent.
        self._begin_live_artifact_session(session_id)
        self.resource_arbiter.start_new_meeting(session_id)
        self._recording_announced_session = None
        detail = (
            "Authoritative model processing failed after canonical capture "
            "was admitted; audio remains durable for recovery."
        )
        self._capture_pipeline_detail = detail
        marker = getattr(self.active_recorder, "mark_processing_fault", None)
        if callable(marker):
            marker(detail)
        await self.broadcast(
            error_message(
                "session_audio_seal_failed",
                "live processing could not start after canonical capture admission",
                session_id=session_id,
            )
        )
        if announce_capture_start:
            await self.broadcast(
                {
                    "type": "capture_start",
                    "session_id": session_id,
                }
            )
        await self.broadcast(
            {
                "type": "session_state",
                "session_id": session_id,
                "state": "recording",
                "phase": "final_asr",
                "completed": 0,
                "total": 1,
                "detail": detail,
                "recoverable": True,
            }
        )

    async def handle_command(self, data: dict, requester=None):
        """Dispatch one command while exposing capture intent immediately.

        A Start can wait briefly for an already-admitted local mutation.  The
        intent counter closes that wait window so a second connection cannot
        admit a new archive mutation before the session id is minted.
        """
        try:
            command_type = generated_protocol.control_message_type(data)
        except generated_protocol.ProtocolSurfaceError:
            return
        is_start = command_type == "start"
        if is_start:
            # A destructive consent token is scoped to one idle archive
            # snapshot. Record intent invalidates it even if capture later
            # fails to start; the user must review the post-attempt state.
            self._invalidate_storage_previews()
            self._capture_start_pending = (
                int(getattr(self, "_capture_start_pending", 0)) + 1
            )

        async def dispatch():
            # Preserve the historical one-argument override seam used by
            # embedders that have no websocket identity to scope.
            if requester is None:
                await self._handle_command_impl(data)
            else:
                await self._handle_command_impl(data, requester=requester)

        if command_type == "set_capture_batching":
            teardown = getattr(self, "_stop_teardown_task", None)
            if self._capture_blocks_optional_mutation() or (teardown is not None and not teardown.done()):
                # Refuse a stale renderer immediately; do not queue its write
                # behind Stop and unexpectedly apply it after capture ends.
                await dispatch()
                return
        try:
            if command_type in {"start", "stop", "set_capture_batching"}:
                lock = getattr(self, "_session_lifecycle_lock", None)
                if lock is None:
                    # Lightweight test/embedder servers do not run the full
                    # SidecarServer constructor. Creation is atomic before the
                    # first await on one event-loop thread.
                    lock = asyncio.Lock()
                    self._session_lifecycle_lock = lock
                if is_start:
                    try:
                        await asyncio.wait_for(
                            lock.acquire(), timeout=START_LIFECYCLE_LOCK_WAIT_SEC
                        )
                    except asyncio.TimeoutError:
                        await self.broadcast(
                            error_message(
                                "purge_refused",
                                "Recording did not start because another meeting "
                                "operation is still finishing. Wait a moment and "
                                "try Start again.",
                                session_id=None,
                                reason="session_lifecycle_in_progress",
                            )
                        )
                    else:
                        try:
                            await dispatch()
                        finally:
                            lock.release()
                else:
                    async with lock:
                        await dispatch()
            else:
                await dispatch()
        finally:
            if is_start:
                self._capture_start_pending = max(
                    0, int(getattr(self, "_capture_start_pending", 1)) - 1
                )

    async def _handle_command_impl(self, data: dict, requester=None):
        try:
            cmd = generated_protocol.control_message_type(data)
        except generated_protocol.ProtocolSurfaceError:
            return
        if cmd in {"get_capture_batching", "set_capture_batching"}:
            await self._capture_batching_preference(data, requester)
            return
        if cmd == "save_recovery_transcript":
            await self._save_recovery_transcript(data, requester)
            return
        # RE_AUDIT_2026-07-27 P1 finding 1: Stop returns as soon as the
        # session is durably sealed; retiring the old pipeline(s) and
        # building the fresh one the next session needs continues
        # independently in _finish_stop_teardown (see the "stop" branch
        # below). Any OTHER command that reads/mutates session_id/pipeline/
        # active_recorder must not observe the moment in between, so it
        # waits here first. Start has a short fail-closed bound because the
        # detached work includes platform/filesystem integrations that can
        # stall; visible receipted writes have their own bounded refusal, and
        # background-only commands retain the original terminal wait.
        pending_teardown = self._stop_teardown_task
        if pending_teardown is not None and not pending_teardown.done():
            receipt_mutations = {
                "correction",
                "confirm_candidate_term",
                "rename_speaker",
                "post_job_retry",
                "glossary_term",
                "dictionary_term",
            }
            try:
                if cmd == "start":
                    # Never cancel A's teardown when B's bounded admission wait
                    # expires (or if this requesting connection disappears).
                    # A still owns every old-session mutation and must run to
                    # terminality; B is refused before parsing/minting any new
                    # session state and can be retried once A has finished.
                    await asyncio.wait_for(
                        asyncio.shield(pending_teardown),
                        timeout=START_TEARDOWN_WAIT_SEC,
                    )
                elif cmd in receipt_mutations:
                    # These UI writes all have bounded receipt timers. Refuse
                    # before dispatch if the old session cannot yield in time;
                    # otherwise the client can time out, retry with a new id,
                    # and then watch both mutations commit late.
                    await asyncio.wait_for(
                        asyncio.shield(pending_teardown),
                        timeout=RECEIPT_MUTATION_TEARDOWN_WAIT_SEC,
                    )
                else:
                    await pending_teardown
            except asyncio.TimeoutError:
                if pending_teardown.done():
                    # Distinguish our admission deadline from a TimeoutError
                    # raised *by* the teardown itself. The latter preserves
                    # the historical "already reported, then continue"
                    # behavior instead of pretending a completed task is busy.
                    try:
                        pending_teardown.result()
                    except Exception as exc:
                        print(
                            "[sidecar] prior stop teardown raised "
                            f"(already reported): {exc}",
                            flush=True,
                        )
                elif cmd == "start":
                    await self.broadcast(
                        error_message(
                            "purge_refused",
                            "Recording did not start because the previous meeting "
                            "is still finishing. Wait a moment and try Start again.",
                            session_id=None,
                            reason="prior_stop_teardown_in_progress",
                        )
                    )
                    return
                else:
                    request_id = data.get("request_id")
                    if cmd == "correction":
                        rejection = error_message(
                            "correction_rejected",
                            "The previous meeting is still finishing; retry this action shortly.",
                            cmd=cmd,
                            request_id=request_id,
                            session_id=data.get("session_id"),
                            utt_id=data.get("utt_id"),
                        )
                    elif cmd == "confirm_candidate_term":
                        rejection = error_message(
                            "confirm_candidate_term_rejected",
                            "The previous meeting is still finishing; retry this action shortly.",
                            cmd=cmd,
                            request_id=request_id,
                            candidate_id=data.get("candidate_id"),
                            action=data.get("action"),
                        )
                    elif cmd == "rename_speaker":
                        rejection = error_message(
                            "speaker_rename_rejected",
                            "The previous meeting is still finishing; retry this action shortly.",
                            cmd=cmd,
                            request_id=request_id,
                            session_id=data.get("session_id"),
                        )
                    elif cmd == "post_job_retry":
                        rejection = error_message(
                            "post_job_retry_rejected",
                            "The previous meeting is still finishing; retry this action shortly.",
                            cmd=cmd,
                            request_id=request_id,
                            session_id=data.get("session_id"),
                            kind=data.get("kind"),
                        )
                    elif cmd == "glossary_term":
                        rejection = error_message(
                            "glossary_term_rejected",
                            "The previous meeting is still finishing; retry this action shortly.",
                            cmd=cmd,
                            request_id=request_id,
                        )
                    else:
                        rejection = error_message(
                            "dictionary_term_rejected",
                            "The previous meeting is still finishing; retry this action shortly.",
                            cmd=cmd,
                            request_id=request_id,
                        )
                    await self.broadcast(rejection)
                    return
            except Exception as exc:
                # Already logged/broadcast by _finish_stop_teardown itself;
                # swallow only so ONE bad teardown can't also fail whatever
                # unrelated command happened to arrive next.
                print(
                    f"[sidecar] prior stop teardown raised (already reported): {exc}",
                    flush=True,
                )
        if cmd in {"terminal_delivery_ack", "terminal_delivery_pending"}:
            # These commands are connection-scoped: handler() routes them with
            # the authenticated requesting websocket so replay can never be
            # broadcast to a different UI.  Keep an explicit fail-closed branch
            # on the ordinary command surface as well.  Besides documenting the
            # complete generated control vocabulary, this makes a future router
            # regression visible instead of silently dropping an ACK/request.
            raise generated_protocol.ProtocolSurfaceError(
                "terminal delivery control requires its requesting connection"
            )
        if cmd == "shutdown":
            deadline_ms = data.get("deadline_ms")
            await self.broadcast(
                {
                    "type": "shutdown_ack",
                    "accepted": True,
                    "deadline_ms": deadline_ms,
                    "session_id": self.session_id,
                }
            )
            await self._handle_shutdown_signal("authenticated-control")
            return
        if cmd == "start":
            if sys.platform == "win32":
                self._restore_translation_model()  # a no-op unless released
            from storage_v3 import MEETING_TYPES
            _meeting_type = data.get("meeting_type", "other")
            if not isinstance(_meeting_type, str) or _meeting_type not in MEETING_TYPES:
                await self.broadcast(error_message(
                    "invalid_meeting_type", "unsupported meeting type",
                    session_id=self.session_id,
                ))
                return
            # Parse identity before touching mode/context/capture state.  JSON
            # key omission is intentionally distinct from an explicit null.
            _session_key_present = "session_id" in data
            _context_key_present = "asr_context_terms" in data
            _requested_session = None
            if _session_key_present:
                raw_requested_session = data.get("session_id")
                if raw_requested_session is None:
                    await self.broadcast(
                        error_message(
                            "invalid_session_id",
                            "invalid requested session_id",
                            session_id=None,
                        )
                    )
                    return
                try:
                    _requested_session = str(uuid.UUID(str(raw_requested_session)))
                except (ValueError, AttributeError, TypeError):
                    await self.broadcast(
                        error_message(
                            "invalid_session_id",
                            "invalid requested session_id",
                            session_id=None,
                        )
                    )
                    return
            _parsed_context_terms = asr_hotword_bias.MEETING_CONTEXT_OMITTED
            _context_parse_error = None
            if _context_key_present:
                try:
                    _parsed_context_terms = (
                        asr_hotword_bias.parse_meeting_hotword_terms(
                            data.get("asr_context_terms")
                        )
                    )
                except (ValueError, TypeError) as exc:
                    # Generic rule-only text; the parser never echoes a term.
                    _context_parse_error = str(exc)

            # The listener intentionally binds before interrupted-session
            # recovery.  Capture is the only operation fenced during that
            # short, observable window: admitting a new recorder while the
            # crash cursor may still own the same requested session would
            # create two writers.  Lightweight test/embedder servers predate
            # the coordinator, so a missing attribute preserves their prior
            # ready behavior.
            if not getattr(self, "_startup_recovery_ready", True):
                recovery_error = getattr(self, "_startup_recovery_error", None)
                await self.broadcast(
                    {
                        "type": "status",
                        "status": "error" if recovery_error else "recovering",
                        "recording": False,
                        "session_id": None,
                        "capture_ready": False,
                        "detail": (
                            "Interrupted meeting recovery could not be verified; "
                            "recording remains blocked."
                            if recovery_error
                            else "Recovering interrupted meeting state."
                        ),
                    }
                )
                return

            _active_start_session = (
                self.session_id
                if self.session_id is not None
                and (
                    bool(getattr(self, "_capture_only_active", False))
                    or bool(
                        getattr(getattr(self, "pipeline", None), "recording", False)
                    )
                )
                else None
            )
            requested_mode = data.get("mode")
            if (
                _active_start_session is not None
                and requested_mode in {"presentation", "meeting", "online"}
                and requested_mode != self.mode
            ):
                await self.broadcast(
                    error_message(
                        "invalid_session_id",
                        "active session mode cannot be changed",
                        session_id=_active_start_session,
                    )
                )
                return
            if (
                _active_start_session is not None
                and _context_key_present
                and not _session_key_present
            ):
                await self.broadcast(
                    error_message(
                        "invalid_asr_context",
                        "active meeting ASR context requires its session_id",
                        session_id=self.session_id,
                    )
                )
                return
            if (
                _active_start_session is not None
                and _session_key_present
                and _requested_session != _active_start_session
            ):
                await self.broadcast(
                    error_message(
                        "invalid_session_id",
                        "requested session_id is not active",
                        session_id=None,
                    )
                )
                return
            # Capture wins over optional AI immediately, including the quiet
            # interval before the first authoritative ASR job reaches the
            # resource arbiter. Production Ollama chat registers a socket-close
            # callback on this token, so a cold model cannot hold the shared
            # accelerator after Record is pressed. A document import/delete
            # may be inside its worker thread. Every
            # mutation is cancelled before this bounded drain; a parser that
            # ignores cancellation can finish staging later but its final
            # publish checkpoint sees the cancelled token and cannot expose a
            # partial source.  Capture admission therefore has a hard bound.
            storage_ready = await self._preempt_optional_work_for_capture()
            if storage_ready is False:
                # An admitted destructive mutation owns a non-cancellable
                # filesystem transaction.  Never overlap it with a recorder,
                # but also never leave Record spinning forever if that worker
                # or the filesystem stalls.  No session identity has been
                # minted yet, so the mutation can finish against the exact idle
                # snapshot it admitted and a later Start must retry explicitly.
                await self.broadcast(
                    error_message(
                        "purge_refused",
                        "Recording did not start because approved storage work "
                        "is still finishing. Wait a moment and try Start again.",
                        session_id=None,
                        reason="storage_mutation_in_progress",
                    )
                )
                return
            # M-46: `require_content_encryption` must never be satisfiable by
            # a knob alone. Ask the storage layer whether application-managed
            # encryption is REALLY available end to end (content routed
            # through the codec, encrypted profile selected, durable key
            # obtainable); on a normal build the answer is no, because key
            # custody is the MX.003a stub. Refuse with the specific missing
            # pieces named rather than a bare "unavailable in this build", so
            # an administrator can see what would have to change instead of
            # guessing. If the owner ever ships option (b), this same call
            # starts returning None and recording proceeds — no edit here.
            encryption_gap = None
            if _main._POLICY_REQUIRES_ENCRYPTION:
                import storage_codec

                encryption_gap = storage_codec.content_encryption_unavailable_reason()
            if not _main._POLICY_RECORDING_ENABLED or encryption_gap:
                detail = (
                    "Recording is disabled by your organization's policy."
                    if not _main._POLICY_RECORDING_ENABLED
                    else "Your organization's Malbit policy requires encrypted "
                    "content at rest. Recording is blocked because "
                    f"{encryption_gap}."
                )
                await self.broadcast(
                    error_message(
                        "managed_policy_recording_blocked",
                        detail,
                        message=detail,
                        session_id=self.session_id,
                    )
                )
                return
            _prior_mode = self.mode
            _prior_primary_capture_channel = getattr(
                self, "_primary_capture_channel", None
            )
            if _active_start_session is None and requested_mode in (
                "presentation",
                "meeting",
                "online",
            ):
                self.mode = requested_mode
            if _active_start_session is None:
                self._primary_capture_channel = (
                    "system" if self.mode == "online" else "mic"
                )
            _prior_meeting_context = getattr(self, "_meeting_hotword_context", None)

            async def _apply_active_context_update() -> None:
                if _context_parse_error is not None:
                    await self.broadcast(
                        error_message(
                            "invalid_asr_context",
                            _context_parse_error,
                            session_id=_active_start_session,
                        )
                    )
                    return
                if _parsed_context_terms is asr_hotword_bias.MEETING_CONTEXT_OMITTED:
                    return
                updated = self._context_for_terms(
                    _active_start_session, _parsed_context_terms, _prior_meeting_context
                )
                self._publish_meeting_hotword_context(updated)

            # Capture-only is a first-class admitted active session whether it
            # arose during cold model load or after a warm processing failure.
            # Never fall through and try to mint/re-admit its recorder.
            if self._capture_only_active and self.session_id is not None:
                await _apply_active_context_update()
                await self.broadcast(
                    {
                        "type": "status",
                        "status": "recording",
                        "recording": True,
                        "session_id": self.session_id,
                    }
                )
                return
            # Capture-first startup: heavyweight model loading/admission must
            # never delay authorization of authoritative audio. Create the v2
            # durable session now, then let _load_model attach processing later
            # without replacing the recorder or session identity.
            if not self.model_ready or self.pipeline is None:
                if not isinstance(self.active_recorder, _main.DurableSessionRecorder):
                    detail = (
                        "Capture-before-model startup requires durable session "
                        "format v2."
                    )
                    await self.broadcast(
                        error_message(
                            "session_audio_seal_failed",
                            detail,
                            session_id=self.session_id,
                        )
                    )
                    return
                requested_session = _requested_session
                try:
                    requested_tombstoned = bool(
                        requested_session
                        and session_lifecycle.is_tombstoned(requested_session)
                    )
                except session_lifecycle.SessionWorkBusy:
                    self.mode = _prior_mode
                    self._primary_capture_channel = _prior_primary_capture_channel
                    await self._refuse_start_lifecycle_authority()
                    return
                if requested_tombstoned:
                    await self.broadcast(
                        error_message(
                            "session_audio_seal_failed",
                            "purged session identity cannot be reused",
                            session_id=requested_session,
                        )
                    )
                    return
                resumed_after_seal = False
                if requested_session and self._is_sealed_session(requested_session):
                    resumed_after_seal = True
                    requested_session = None
                candidate_session = requested_session or str(uuid.uuid4())
                try:
                    candidate_tombstoned = session_lifecycle.is_tombstoned(
                        candidate_session
                    )
                except session_lifecycle.SessionWorkBusy:
                    self.mode = _prior_mode
                    self._primary_capture_channel = _prior_primary_capture_channel
                    await self._refuse_start_lifecycle_authority()
                    return
                if candidate_tombstoned:
                    await self.broadcast(
                        error_message(
                            "session_audio_seal_failed",
                            "purged session identity cannot be reused",
                            session_id=candidate_session,
                        )
                    )
                    return
                self.session_id = candidate_session
                _fresh_terms = (
                    ()
                    if _context_parse_error is not None
                    or _parsed_context_terms is asr_hotword_bias.MEETING_CONTEXT_OMITTED
                    else _parsed_context_terms
                )
                _fresh_meeting_context = self._context_for_terms(
                    self.session_id, _fresh_terms, None
                )
                self._dropped_system_frame_logged = False
                self._capture_eos.clear()
                self._capture_eos_by_token.clear()
                self._capture_helper_backends.clear()
                self._capture_eos_ack_delivered.clear()
                self._capture_lane_fences.clear()
                for event in self._capture_eos_events.values():
                    event.clear()
                self._capture_accepted.clear()
                self._capture_faults.clear()
                self._capture_fault_all_declared = True
                self._capture_stream_epochs.clear()
                self._capture_stop_observations.clear()
                self._capture_raw_accepted_samples.clear()
                self._capture_channel_started_ns.clear()
                self._capture_gap_stats.clear()
                self._capture_v3_session_channels.clear()
                self._capture_only_intervals.clear()
                self._audio_timeline.reset()
                self._audio_timeline.rearm_trace(
                    os.path.join(
                        _main._sessions_base(),
                        self.session_id,
                        "capture_align_trace.jsonl",
                    )
                    if _main.CAPTURE_ALIGN_TRACE
                    else None
                )
                dual_wanted = (
                    get_startup_context().dual_capture
                    and self.mode == "meeting"
                )
                self._dual_active = (
                    dual_wanted
                    and "mic" in self._conn_sources
                    and "system" in self._conn_sources
                )
                # Wave 2 (RE_AUDIT_2026-07-27 macOS session-barrier finding): a
                # meeting session that wants dual but whose system hello just
                # hasn't landed yet (ScreenCaptureKit setup is async and can be
                # slow) is genuinely ambiguous -- not yet distinguishable from a
                # declared single-mic fallback that never spawns a system
                # helper at all. Arm the late-join grace window instead of
                # immediately latching mic-only forever (see
                # _start_dual_pending_grace / _activate_late_dual_system_channel).
                dual_pending = dual_wanted and not self._dual_active
                self._reset_system_signal_monitor()
                self._capture_expected = self._declared_capture_sources(
                    dual_pending=dual_pending
                )
                self._accept_connected_legacy_sources()
                self._start_dual_pending_grace(dual_pending)
                try:
                    self.active_recorder.start(
                        session_id=self.session_id,
                        mode=self.mode,
                        language_policy=self.primary_lang,
                        **({"meeting_type": _meeting_type} if _meeting_type != "other" else {}),
                    )
                    if not self._recorder_owns_unsealed_session(
                        self.active_recorder, self.session_id
                    ):
                        raise _main.SessionPersistenceError(
                            "canonical recorder did not admit the requested session"
                        )
                except Exception as exc:
                    failed_session = self.session_id
                    if self._recorder_owns_unsealed_session(
                        self.active_recorder, failed_session
                    ):
                        await self._fail_forward_capture_only(
                            failed_session,
                            _fresh_meeting_context,
                            dual_pending=dual_pending,
                        )
                        if resumed_after_seal:
                            await self.broadcast(
                                {
                                    "type": "session_resumed_as_new",
                                    "session_id": failed_session,
                                }
                            )
                        if _context_parse_error is not None:
                            await self.broadcast(
                                error_message(
                                    "invalid_asr_context",
                                    _context_parse_error,
                                    session_id=failed_session,
                                )
                            )
                        return
                    self._discard_failed_recorder_admission(self.active_recorder)
                    self.session_id = None
                    self.mode = _prior_mode
                    self._primary_capture_channel = _prior_primary_capture_channel
                    self._dual_active = False
                    self._dual_pending_deadline = 0.0
                    self._capture_expected = set()
                    self._capture_only_active = False
                    self._capture_only_channels.clear()
                    self._reset_system_signal_monitor()
                    if isinstance(exc, session_lifecycle.SessionWorkBusy):
                        await self._refuse_start_lifecycle_authority()
                        return
                    await self.broadcast(
                        {
                            "type": "session_state",
                            "session_id": failed_session,
                            "state": "failed",
                            "phase": "capture",
                            "completed": 0,
                            "total": 1,
                            "detail": str(exc),
                            "recoverable": False,
                        }
                    )
                    await self.broadcast(
                        error_message(
                            "session_audio_seal_failed",
                            str(exc) if isinstance(exc, InsufficientCaptureStorage)
                            else "canonical audio session could not be created",
                            session_id=failed_session,
                        )
                    )
                    return
                await self.broadcast(
                    {
                        "type": "session_state",
                        "session_id": self.session_id,
                        "state": "starting",
                        "phase": "capture",
                        "completed": 0,
                        "total": 0,
                        "detail": None,
                        "recoverable": True,
                    }
                )
                try:
                    self._rotate_capture_authority_registry(
                        self.session_id, self.active_recorder
                    )
                except Exception as exc:
                    detail = (
                        "capture authority could not be bound before "
                        f"authorization ({type(exc).__name__})"
                    )
                    self.active_recorder.mark_capture_fault(detail, declared=False)
                    self._capture_pipeline_detail = detail
                    await self.broadcast(
                        {
                            "type": "session_state",
                            "session_id": self.session_id,
                            "state": "failed",
                            "phase": "capture",
                            "completed": 0,
                            "total": 1,
                            "detail": detail,
                            "recoverable": True,
                        }
                    )
                    await self.broadcast(
                        error_message(
                            "session_audio_seal_failed",
                            detail,
                            session_id=self.session_id,
                        )
                    )
                    return
                # Capture authorization requires durable replay ownership for
                # every declared channel. OPEN is committed before publishing
                # runtime context/flags or emitting capture_start.
                try:
                    for channel in sorted(self._capture_expected):
                        self._open_capture_only_interval(
                            channel,
                            session_id=self.session_id,
                            recorder=self.active_recorder,
                            start_sample=0,
                        )
                except Exception:
                    detail = "capture recovery ownership could not be established"
                    marker = getattr(
                        self.active_recorder, "mark_processing_fault", None
                    )
                    if callable(marker):
                        marker(detail)
                    self._capture_pipeline_detail = detail
                    await self.broadcast(
                        {
                            "type": "session_state",
                            "session_id": self.session_id,
                            "state": "failed",
                            "phase": "capture",
                            "completed": 0,
                            "total": 1,
                            "detail": detail,
                            "recoverable": True,
                        }
                    )
                    await self.broadcast(
                        error_message(
                            "session_audio_seal_failed",
                            detail,
                            session_id=self.session_id,
                        )
                    )
                    return
                # Recorder admission plus durable OPENs is the cold-path
                # publication point. Start the session-owned budget clock
                # here, not when the candidate id was minted: every failure
                # above must leave the prior budget untouched.
                self.session_seq += 1
                self._begin_live_artifact_session(self.session_id)
                self.resource_arbiter.start_new_meeting(self.session_id)
                self._publish_meeting_hotword_context(_fresh_meeting_context)
                if resumed_after_seal:
                    await self.broadcast(
                        {
                            "type": "session_resumed_as_new",
                            "session_id": self.session_id,
                        }
                    )
                if _context_parse_error is not None:
                    await self.broadcast(
                        error_message(
                            "invalid_asr_context",
                            _context_parse_error,
                            session_id=self.session_id,
                        )
                    )
                self._capture_only_active = True
                self._recording_announced_session = None
                if self.model_error:
                    self._capture_pipeline_detail = (
                        "Authoritative model pipeline is unavailable; canonical "
                        "audio is recording immediately for disk-backed recovery "
                        f"({self.model_error})."
                    )
                    self.active_recorder.mark_processing_fault(
                        self._capture_pipeline_detail
                    )
                else:
                    self._capture_pipeline_detail = (
                        "Authoritative model pipeline is delayed; canonical audio "
                        "is recording immediately and remains recoverable."
                    )
                await self.broadcast(
                    {
                        "type": "capture_start",
                        "session_id": self.session_id,
                    }
                )
                await self._announce_recording_if_capture_accepted(self.session_id)
                await self.broadcast(
                    {
                        "type": "session_state",
                        "session_id": self.session_id,
                        "state": "recording",
                        "phase": "final_asr",
                        "completed": 0,
                        "total": 1,
                        "detail": self._capture_pipeline_detail,
                        "recoverable": True,
                    }
                )
                print(
                    f"[sidecar] Capture authorized before model pipeline "
                    f"[{self.session_id}]",
                    flush=True,
                )
                return
            # P0-8 (Jul 21 audit): "start" must be idempotent. The frontend
            # can send it on BOTH a fresh WebSocket's onopen AND the
            # following status:ready transition (belt-and-braces for the
            # just-respawned-sidecar case) — and a reconnect after the
            # browser's socket merely dropped (the sidecar process itself
            # kept running/recording) hits onopen's "start" again too. Every
            # one of those re-invocations used to fall straight into
            # Pipeline.start(), which unconditionally resets the VAD/STT
            # buffer and the active ThoughtAccumulator — silently discarding
            # whatever was mid-utterance. Treat an already-recording session
            # as "resume": just resync status, never touch pipeline state.
            # (getattr, not `.recording` directly: defensive against any
            # lightweight Pipeline stub in tests that doesn't set it.)
            # P0-8 (Jul 21 FOLLOW-UP audit): idempotency must key on the PRIMARY
            # pipeline alone. The prior guard required BOTH channels recording to
            # treat a re-"start" as resume, so a dual session whose SYSTEM channel
            # wasn't recording (crashed/late/not-yet-built) fell through and called
            # self.pipeline.start() again — resetting the ACTIVE primary's VAD/STT
            # buffer + ThoughtAccumulator mid-utterance (reproduced by the audit).
            # An already-recording primary is NEVER reset; if this is a dual
            # session missing only its secondary, bring ONLY that channel up.
            if getattr(self.pipeline, "recording", False):
                await _apply_active_context_update()
                if (
                    self._dual_active
                    and self.pipeline_system is not None
                    and not getattr(self.pipeline_system, "recording", False)
                ):
                    self._start_pipeline_for_session(
                        self.pipeline_system,
                        self.session_id,
                        self._meeting_hotword_context,
                    )
                    print(
                        "[sidecar] start (resume) — brought secondary channel up; "
                        "primary left untouched"
                    )
                else:
                    print(
                        "[sidecar] start ignored — already recording (reconnect resume)"
                    )
                if self._recording_announced_session == self.session_id:
                    await self.broadcast(
                        {
                            "type": "status",
                            "status": "recording",
                            "recording": True,
                            "session_id": self.session_id,
                        }
                    )
                return
            # Mint a fresh server-owned session identity BEFORE the pipelines go
            # live, so every subsequent broadcast/reconnect carries it.
            requested_session = _requested_session
            try:
                requested_tombstoned = bool(
                    requested_session
                    and session_lifecycle.is_tombstoned(requested_session)
                )
            except session_lifecycle.SessionWorkBusy:
                self.mode = _prior_mode
                self._primary_capture_channel = _prior_primary_capture_channel
                await self._refuse_start_lifecycle_authority()
                return
            if requested_tombstoned:
                await self.broadcast(
                    error_message(
                        "session_audio_seal_failed",
                        "purged session identity cannot be reused",
                        session_id=requested_session,
                    )
                )
                return
            # 2026-08-06 audit (R-3). A reconnecting client re-issues "start"
            # with the session id it was recording, which is right after a
            # transient WS drop and WRONG after a sidecar crash: startup
            # recovery has already SEALED that session, and resuming into a
            # sealed directory would append to a meeting the recovery pass has
            # declared finished. Refuse the id, keep the meeting: a fresh
            # session continues the recording, and the client is told so it can
            # say "the recording continues in a new session" rather than
            # silently splitting the meeting without explanation.
            resumed_after_seal = False
            if requested_session and self._is_sealed_session(requested_session):
                resumed_after_seal = True
                requested_session = None
            candidate_session = requested_session or str(uuid.uuid4())
            try:
                candidate_tombstoned = session_lifecycle.is_tombstoned(
                    candidate_session
                )
            except session_lifecycle.SessionWorkBusy:
                self.mode = _prior_mode
                self._primary_capture_channel = _prior_primary_capture_channel
                await self._refuse_start_lifecycle_authority()
                return
            if candidate_tombstoned:
                await self.broadcast(
                    error_message(
                        "session_audio_seal_failed",
                        "purged session identity cannot be reused",
                        session_id=candidate_session,
                    )
                )
                return
            # Clear any stale translation-unavailable banner: Ollama may have
            # recovered since it last failed. If it is still down, the next
            # translation re-lights it via note_translation_failed (H1 fix —
            # the flag was previously sticky-forever with no recovery path).
            self.translation_unavailable = False
            self._dropped_system_frame_logged = False
            self._capture_eos.clear()
            self._capture_eos_by_token.clear()
            self._capture_helper_backends.clear()
            self._capture_eos_ack_delivered.clear()
            self._capture_lane_fences.clear()
            for event in self._capture_eos_events.values():
                event.clear()
            self._capture_accepted.clear()
            self._capture_faults.clear()
            self._capture_fault_all_declared = True
            self._capture_stream_epochs.clear()
            self._capture_stop_observations.clear()
            self._capture_raw_accepted_samples.clear()
            self._capture_channel_started_ns.clear()
            self._capture_gap_stats.clear()
            self._capture_v3_session_channels.clear()
            self._capture_only_intervals.clear()
            self._audio_timeline.reset()
            self._audio_timeline.rearm_trace(
                os.path.join(
                    _main._sessions_base(), candidate_session, "capture_align_trace.jsonl"
                )
                if _main.CAPTURE_ALIGN_TRACE
                else None
            )
            # U3 (meeting-upgrade-plan): dual mic+system capture. B1 fixup
            # (2026-07-08 evening): MALBIT_MEETING_DUAL now defaults ON — it is
            # an OPT-OUT, not opt-in. The frontend has started BOTH capture
            # binaries in meeting mode since U1 landed, so a default-off flag
            # here meant meeting mode silently interleaved two unrelated
            # audio streams into one pipeline (see _route_frame's docstring
            # and SONNET_FIXUP_PLAN_2026-07-08.md B1). Set
            # MALBIT_MEETING_DUAL=0 to force the old single-device/BlackHole
            # behavior. Still only activates when we're in meeting mode AND
            # BOTH a "mic" and "system" WS connection are currently live (set
            # by "hello" messages in handler()) — presentation and online
            # mode are completely unaffected either way.
            dual_wanted = (
                get_startup_context().dual_capture
                and self.mode == "meeting"
            )
            self._dual_active = (
                dual_wanted
                and "mic" in self._conn_sources
                and "system" in self._conn_sources
            )
            # Wave 2 (RE_AUDIT_2026-07-27 macOS session-barrier finding): see
            # the matching comment in the capture-before-model branch above --
            # a meeting session that wants dual but whose system hello hasn't
            # landed yet is genuinely ambiguous, not yet a confirmed mic-only
            # fallback. Arm the late-join grace window (below, once
            # self.session_id is minted) instead of latching mic-only forever.
            dual_pending = dual_wanted and not self._dual_active
            self._reset_system_signal_monitor()
            needs_system_activation = self._dual_active and self.pipeline_system is None
            self._echo_gate.reset()  # U11: never correlate against a previous session's tail
            if getattr(self, "_audio_dsp", None) is not None:
                self._audio_dsp.reset()
            if getattr(self, "_cross_channel_dedup", None) is not None:
                self._cross_channel_dedup.reset()
            self.session_id = candidate_session
            _fresh_terms = (
                ()
                if _context_parse_error is not None
                or _parsed_context_terms is asr_hotword_bias.MEETING_CONTEXT_OMITTED
                else _parsed_context_terms
            )
            _fresh_meeting_context = self._context_for_terms(
                self.session_id, _fresh_terms, None
            )
            self._start_dual_pending_grace(dual_pending)
            _primary_state = (
                getattr(self.pipeline, "recording", False),
                getattr(self.pipeline, "_accepting_audio", False),
                getattr(self.pipeline, "_session_id_snapshot", None),
                getattr(self.pipeline, "_meeting_hotword_context", None),
                getattr(self.pipeline, "speaker_tracker", None),
                getattr(self, "speaker_tracker", None),
            )
            try:
                self._start_pipeline_for_session(
                    self.pipeline, self.session_id, _fresh_meeting_context,
                    **({"meeting_type": _meeting_type} if _meeting_type != "other" else {}),
                )
            except Exception as exc:
                failed_session = self.session_id
                if self._recorder_owns_unsealed_session(
                    self.active_recorder, failed_session
                ):
                    await self._fail_forward_capture_only(
                        failed_session,
                        _fresh_meeting_context,
                        dual_pending=dual_pending,
                    )
                    if resumed_after_seal:
                        await self.broadcast(
                            {
                                "type": "session_resumed_as_new",
                                "session_id": failed_session,
                            }
                        )
                    if _context_parse_error is not None:
                        await self.broadcast(
                            error_message(
                                "invalid_asr_context",
                                _context_parse_error,
                                session_id=failed_session,
                            )
                        )
                    return
                self._discard_failed_recorder_admission(self.active_recorder)
                (
                    self.pipeline.recording,
                    self.pipeline._accepting_audio,
                    self.pipeline._session_id_snapshot,
                    self.pipeline._meeting_hotword_context,
                    self.pipeline.speaker_tracker,
                    self.speaker_tracker,
                ) = _primary_state
                self.session_id = None
                self.mode = _prior_mode
                self._primary_capture_channel = _prior_primary_capture_channel
                self._meeting_hotword_context = _prior_meeting_context
                self._dual_active = False
                self._dual_pending_deadline = 0.0
                self._capture_expected = set()
                self._capture_only_active = False
                self._capture_only_channels.clear()
                self._reset_system_signal_monitor()
                if isinstance(exc, session_lifecycle.SessionWorkBusy):
                    await self._refuse_start_lifecycle_authority()
                    return
                storage_failure = str(exc) if isinstance(exc, InsufficientCaptureStorage) else None
                await self.broadcast(
                    {
                        "type": "session_state",
                        "session_id": failed_session,
                        "state": "failed",
                        "phase": "capture",
                        "completed": 0,
                        "total": 1,
                        "detail": storage_failure or "pipeline session admission failed",
                        "recoverable": True,
                    }
                )
                await self.broadcast(
                    error_message(
                        "session_audio_seal_failed",
                        storage_failure or "canonical audio session could not be created",
                        session_id=failed_session,
                    )
                )
                return
            await self.broadcast(
                {
                    "type": "session_state",
                    "session_id": self.session_id,
                    "state": "starting",
                    "phase": "capture",
                    "completed": 0,
                    "total": 0,
                    "detail": None,
                    "recoverable": True,
                }
            )
            try:
                self._rotate_capture_authority_registry(
                    self.session_id, self.active_recorder
                )
                self._capture_expected = self._declared_capture_sources(
                    dual_pending=dual_pending
                )
                for channel in sorted(self._capture_expected):
                    self._open_capture_only_interval(
                        channel,
                        session_id=self.session_id,
                        recorder=self.active_recorder,
                        start_sample=0,
                    )
            except Exception:
                failed_session = self.session_id
                self._abort_pipeline_processing_only(self.pipeline)
                detail = "capture recovery ownership could not be established"
                marker = getattr(self.active_recorder, "mark_processing_fault", None)
                if callable(marker):
                    marker(detail)
                await self.broadcast(
                    {
                        "type": "session_state",
                        "session_id": failed_session,
                        "state": "failed",
                        "phase": "capture",
                        "completed": 0,
                        "total": 1,
                        "detail": detail,
                        "recoverable": True,
                    }
                )
                await self.broadcast(
                    error_message(
                        "session_audio_seal_failed",
                        detail,
                        session_id=failed_session,
                    )
                )
                return
            # Primary recorder ownership, capture authority, and every
            # recovery OPEN are durable now. This is the warm path's first
            # successful new-session boundary; attempted Starts above do not
            # receive or erase budget.
            self.session_seq += 1
            self._begin_live_artifact_session(self.session_id)
            self.resource_arbiter.start_new_meeting(self.session_id)
            self._publish_meeting_hotword_context(_fresh_meeting_context)
            _secondary_start_failed = False
            if self._dual_active and self.pipeline_system is not None:
                try:
                    self._start_pipeline_for_session(
                        self.pipeline_system, self.session_id, _fresh_meeting_context
                    )
                except Exception:
                    # Primary capture is already admitted. A secondary model
                    # failure degrades that channel to canonical capture instead
                    # of pretending the entire meeting was rolled back.
                    _secondary_start_failed = True
                    self._abort_pipeline_processing_only(self.pipeline_system)
                    marker = getattr(
                        self.active_recorder, "mark_processing_fault", None
                    )
                    if callable(marker):
                        marker("system-channel model pipeline failed to start")
            if resumed_after_seal:
                await self.broadcast(
                    {
                        "type": "session_resumed_as_new",
                        "session_id": self.session_id,
                    }
                )
            if _context_parse_error is not None:
                await self.broadcast(
                    error_message(
                        "invalid_asr_context",
                        _context_parse_error,
                        session_id=self.session_id,
                    )
                )
            self._capture_only_channels = (
                {"system"}
                if needs_system_activation or _secondary_start_failed
                else set()
            )
            self._accept_connected_legacy_sources()
            self._recording_announced_session = None
            print(
                f"[sidecar] Recording started{' (dual mic+system)' if self._dual_active else ''} "
                f"[{self.session_id}]"
            )
            # Protocol-v3 Windows helpers connect and identify themselves before
            # Start, but do not begin WASAPI capture until this session-scoped
            # authorization arrives.  This ensures both dual channels are known
            # before routing is selected and prevents loss of the first frames
            # while the durable recorder/pipelines are still starting.
            await self.broadcast(
                {
                    "type": "capture_start",
                    "session_id": self.session_id,
                }
            )
            await self._announce_recording_if_capture_accepted(self.session_id)
            if needs_system_activation:
                # Authorize/persist BOTH native channels before waiting for a
                # second heavyweight model pipeline. The system helper can
                # now write canonical PCM concurrently while resource/model
                # activation runs off the event loop and OUTSIDE the lifecycle
                # lock, so Stop can seal immediately while a slow build loses
                # its later compare-and-set instead of blocking capture teardown.
                self._schedule_system_pipeline_activation(
                    self.session_id, self._meeting_hotword_context, self.pipeline
                )
        elif cmd == "stop":
            requested_session = data.get("session_id")
            if self.session_id is None and requested_session in self._sealed_sessions:
                # Retry after a lost acknowledgement: return the same durable
                # boundary and never create a second finalizer.
                await self.broadcast(
                    {
                        "type": "ack",
                        "cmd": "stop",
                        "session_id": requested_session,
                        "state": "sealed",
                    }
                )
                return
            if requested_session is not None and requested_session != self.session_id:
                await self.broadcast(
                    error_message(
                        "stale_stop_rejected",
                        "stale stop rejected",
                        session_id=requested_session,
                    )
                )
                return
            stopping_session = self.session_id
            prior_draining_tokens = (
                set(getattr(self, "_draining_capture_tokens", set()))
                if getattr(self, "_stopping_session", None) == stopping_session
                else set()
            )
            self._stopping_session = stopping_session
            preview_bridge = getattr(self, "_capture_preview_bridge_state", None)
            if type(preview_bridge) is _CapturePreviewBridge:
                with contextlib.suppress(BaseException):
                    preview_bridge.retire_session(
                        stopping_session,
                        capture_preview.CapturePreviewAbortReason.SESSION_ROTATED,
                    )
            # ACTIVE -> DRAINING is the end of earned meeting time. Freeze
            # before any fallible/awaited Stop work so retry latency and idle
            # time cannot bank additional allowance. Repeated Stop is
            # idempotent for the same session.
            self.resource_arbiter.finish_meeting(stopping_session)
            self._capture_owner_state = "draining"
            self._draining_capture_tokens = prior_draining_tokens | {
                (websocket, machine.source, machine.stream_epoch)
                for websocket, machine in tuple(self._capture_protocol_states.items())
                if machine.session_id == stopping_session
                and getattr(machine.state, "value", "")
                in {
                    "wait_ready",
                    "ready",
                    "streaming",
                }
            }
            stopping_capture_tokens = tuple(self._draining_capture_tokens)
            # Freeze the finite, already-received FIFO prefix before the first
            # fallible/non-authoritative Stop broadcast. The socket reader will
            # publish EOF after that prefix; a helper that never sends EOS can
            # no longer extend the lifecycle transaction forever.
            for owner, _source, _epoch in self._draining_capture_tokens:
                self._capture_recv_cutoff.add(owner)
            # Channel-level EOS storage predates reconnect epochs. A completed
            # E1 must not satisfy the frozen E2 owner: clear any observation
            # whose epoch is not the token Stop just froze.
            for _ws, source, epoch in self._draining_capture_tokens:
                prior_eos = self._capture_eos.get(source)
                if prior_eos is not None and prior_eos.get("stream_epoch") != epoch:
                    self._capture_eos.pop(source, None)
                    event = self._capture_eos_events.get(source)
                    if event is not None:
                        event.clear()
            stopping_monotonic_ns = time.monotonic_ns()
            # In-memory origins cannot be reused after a sidecar restart.
            origins = getattr(self, "_summary_stop_origins", {})
            origins.setdefault(stopping_session, (os.getpid(), stopping_monotonic_ns))
            if len(origins) > 64:
                origins.pop(next(iter(origins)), None)
            self._summary_stop_origins = origins
            # A real Stop supersedes any pending watchdog for it — the orphan
            # one, and (R-2) the observer-reconnect one.
            self._cancel_orphan_watchdog(stopping_session)
            self._cancel_observer_watchdog(stopping_session)
            capture_only_stop = self._capture_only_active or bool(
                self._capture_only_channels
            )
            # ACTIVE -> DRAINING. New helpers/epochs/activation are revoked by
            # `_stopping_session`, while the exact pre-authorized tokens above
            # retain immutable A ownership until their FIFO EOS (or timeout).
            # Quiescing here used to discard frames already sitting in the
            # receive spool on Windows, which has no native helper spool.
            liability_flush_tasks: list[asyncio.Task] = []
            liability_barrier_complete = True
            await self.broadcast(
                {
                    "type": "session_state",
                    "session_id": stopping_session,
                    "state": "quiescing",
                    "phase": "capture",
                    "completed": 0,
                    "total": 0,
                    "detail": None,
                    "recoverable": True,
                }
            )
            try:
                authority_channels = set()
                for terminal in self._capture_authority_registry.terminals.values():
                    if (
                        terminal.session_id != stopping_session
                        or terminal.admitted is not True
                    ):
                        continue
                    guard = self._capture_lane_guard(stopping_session, terminal.source)
                    if (
                        terminal.ready is True
                        or terminal.state is CaptureAuthorityState.RECOVERY_REQUIRED
                        or (
                            type(guard) is CaptureLaneGuard
                            and guard.state is CaptureAuthorityState.RECOVERY_REQUIRED
                        )
                    ):
                        authority_channels.add(terminal.source)
            except BaseException:
                authority_channels = set()
            # A frozen legacy observation retains its original EOS verdict
            # even after its helper has left the current authority registry.
            require_eos = (
                os.name == "nt" or bool(authority_channels)
                or bool(getattr(self, "_capture_stop_observations", {}).get(stopping_session))
            )
            expected_eos = set(self._capture_expected) or (
                {"mic", "system"}
                if self._dual_active
                else ({"system"} if self.mode == "online" else {"mic"})
            )
            # Exact admitted/READY generation authority is the source of
            # truth.  Mutable topology projections can lag a late helper
            # admission and must not make Stop omit that lane.
            expected_eos.update(authority_channels)
            if require_eos:
                end_offsets = await self._wait_for_capture_helpers(
                    stopping_session, expected_eos
                )
            else:
                end_offsets = {
                    channel: {
                        "status": "not_required",
                        "durable_end_sample": self._durable_capture_end_sample(
                            stopping_session, channel
                        ),
                        "helper_final_sample_count": None,
                        "stream_epoch": None,
                        "sequence": None,
                        "dropped_chunks": None,
                        "timeout_ms": None,
                    }
                    for channel in sorted(expected_eos)
                }
            # A missing EOS must not let an infinite producer extend Stop
            # forever. Freeze ingress first, then drain exactly the finite local
            # FIFO prefix (including an EOS that was already queued).
            for websocket, source, epoch in tuple(self._draining_capture_tokens):
                eos = self._capture_eos.get(source)
                if eos is None or eos.get("stream_epoch") != epoch:
                    self._capture_recv_cutoff.add(websocket)
            drain_outstanding = await self._wait_for_draining_capture_queues(
                stopping_tokens=stopping_capture_tokens
            )
            if drain_outstanding:
                self._fence_capture_drain_timeout(stopping_session, drain_outstanding)
                # Remain ACTIVE->DRAINING.  No helper ownership, canonical PCM,
                # or recorder is released/sealed here; a later Stop retry can
                # finish only after the real active lease has discharged or its
                # exact native recovery evidence becomes available.
                await self.broadcast(
                    {
                        "type": "session_state",
                        "session_id": stopping_session,
                        "state": "quiescing",
                        "phase": "capture",
                        "completed": 0,
                        "total": len(drain_outstanding),
                        "detail": (
                            "capture receive barrier timed out; exact generation "
                            "remains recovery-required"
                        ),
                        "recoverable": True,
                    }
                )
                await self.broadcast(
                    error_message(
                        "session_audio_seal_failed",
                        "capture receive barrier timed out; Stop must be retried",
                        session_id=stopping_session,
                    )
                )
                return
            # The bounded wait may have timed out while an older queued frame
            # and EOS were still being processed. Freeze the authoritative
            # observation only now, after the finite FIFO is empty, so the
            # durable endpoint/epoch cannot remain the earlier short snapshot.
            if require_eos:
                self._capture_stop_observations.pop(stopping_session, None)
                end_offsets = await self._wait_for_capture_helpers(
                    stopping_session, expected_eos, timeout_seconds=0.0
                )
            else:
                for channel, row in end_offsets.items():
                    row["durable_end_sample"] = self._durable_capture_end_sample(
                        stopping_session, channel
                    )
            stable_hwm_active = bool(
                isinstance(self.active_recorder, _main.DurableSessionRecorder)
                and getattr(self.active_recorder, "_capture_durability", None)
                is not None
            )
            # A macOS helper seals its unclean spool only after its own EOS-ACK
            # timeout. If our reverse ACK was not observed, grant the exact
            # frozen generation a short readiness grace before the one spool
            # reconciliation below. Windows/wasapi has no durable helper spool
            # and is deliberately excluded from this recovery path.
            helper_ledger_tokens = self._capture_helper_ledger_wait_tokens(
                stopping_session, stopping_capture_tokens
            )
            if (
                stable_hwm_active
                and self.active_recorder._capture_durability.authority_backend
                is not capture_durability.CaptureAuthorityBackend.SQLITE_HWM_V1
            ):
                helper_ledger_tokens = set()
            helper_ledger_readiness = {}
            if helper_ledger_tokens:
                if isinstance(self.active_recorder, _main.DurableSessionRecorder):
                    helper_ledger_readiness = (
                        await self._wait_for_native_helper_ledger_readiness(
                            self.active_recorder,
                            stopping_session,
                            helper_ledger_tokens,
                        )
                    )
                else:
                    helper_ledger_readiness = {
                        token: False for token in helper_ledger_tokens
                    }

            # A missing reverse ACK after an exact ACKED macOS EOS is degraded
            # evidence only: the helper synchronized its PCM/index before EOS.
            # An OPEN/EOS_RECEIVED/RECOVERY_REQUIRED generation is different—it
            # cannot be owner-frozen until the helper's writer quiescence is
            # proven by its exact native ledger. Non-mac backends have no durable
            # helper spool and therefore fail explicitly instead of pretending a
            # later reconciliation owns their tail.
            mac_quiescence_blockers = set()
            non_spooled_blockers = set()
            missing_acked_ledgers = set()
            recovery_required_sources = set()
            try:
                admitted_terminals = tuple(
                    terminal
                    for terminal in self._capture_authority_registry.terminals.values()
                    if terminal.session_id == stopping_session
                    and terminal.admitted is True
                )
                latest_admitted_by_source = {}
                for terminal in admitted_terminals:
                    prior = latest_admitted_by_source.get(terminal.source)
                    if prior is None or int(terminal.stream_epoch) > int(
                        prior.stream_epoch
                    ):
                        latest_admitted_by_source[terminal.source] = terminal
                session_terminals = tuple(
                    terminal
                    for terminal in admitted_terminals
                    if (
                        terminal.ready is True
                        or terminal.state is CaptureAuthorityState.RECOVERY_REQUIRED
                        or (
                            latest_admitted_by_source.get(terminal.source) is terminal
                            and type(
                                self._capture_lane_guard(
                                    stopping_session, terminal.source
                                )
                            )
                            is CaptureLaneGuard
                            and self._capture_lane_guard(
                                stopping_session, terminal.source
                            ).state
                            is CaptureAuthorityState.RECOVERY_REQUIRED
                        )
                    )
                )
            except BaseException:
                session_terminals = ()
                latest_admitted_by_source = {}
                non_spooled_blockers.add(("unknown", -1))
            for terminal in session_terminals:
                try:
                    token = (terminal.source, int(terminal.stream_epoch))
                    mac_backend = str(terminal.backend).startswith("macos-")
                    guard = self._capture_lane_guard(stopping_session, terminal.source)
                    # The lane guard belongs to the latest admitted generation
                    # on this shared PCM lane.  A reconnect ambiguity must not
                    # retroactively make an older, exactly ACKED generation
                    # unhealthy (nor demand an unpolled historical ledger).
                    is_latest = (
                        latest_admitted_by_source.get(terminal.source) is terminal
                    )
                    healthy = terminal.state is CaptureAuthorityState.ACKED and (
                        not is_latest
                        or (
                            type(guard) is CaptureLaneGuard
                            and guard.state is CaptureAuthorityState.OPEN
                        )
                    )
                    if stable_hwm_active and not healthy:
                        # The power-loss HWM remains a sealable stable prefix
                        # even if this generation never published exact EOS.
                        # Retain a recoverable fault; never replace that prefix
                        # from the helper spool inside the live Stop path.
                        recovery_required_sources.add(str(terminal.source))
                    elif mac_backend and not healthy:
                        recovery_required_sources.add(str(terminal.source))
                        if helper_ledger_readiness.get(token) is not True:
                            mac_quiescence_blockers.add(token)
                    elif not mac_backend and not healthy:
                        non_spooled_blockers.add(token)
                    elif (
                        mac_backend
                        and healthy
                        and terminal.ack_delivered is not True
                        and not stable_hwm_active
                        and helper_ledger_readiness.get(token) is not True
                    ):
                        missing_acked_ledgers.add(token)
                except BaseException:
                    non_spooled_blockers.add(("unknown", -1))

            if mac_quiescence_blockers or non_spooled_blockers:
                details = []
                if mac_quiescence_blockers:
                    details.append(
                        "macOS helper writer quiescence is unproved for "
                        + ",".join(
                            f"{source}:E{epoch}"
                            for source, epoch in sorted(mac_quiescence_blockers)
                        )
                    )
                if non_spooled_blockers:
                    details.append(
                        "capture loss has no durable helper spool for "
                        + ",".join(
                            f"{source}:E{epoch}"
                            for source, epoch in sorted(non_spooled_blockers)
                        )
                    )
                detail = "; ".join(details)
                with contextlib.suppress(BaseException):
                    self.active_recorder.mark_capture_fault(detail, declared=False)
                await self.broadcast(
                    {
                        "type": "session_state",
                        "session_id": stopping_session,
                        "state": "failed",
                        "phase": "capture",
                        "completed": 0,
                        "total": len(mac_quiescence_blockers)
                        + len(non_spooled_blockers),
                        "detail": detail,
                        "recoverable": bool(mac_quiescence_blockers),
                    }
                )
                await self.broadcast(
                    error_message(
                        "authoritative_audio_incomplete",
                        detail,
                        message=detail,
                        session_id=stopping_session,
                    )
                )
                # Deliberately retain DRAINING ownership and recorder identity.
                # A later retry can proceed only after macOS ledger readiness;
                # non-spooled ambiguity remains an explicit failed session.
                return

            if missing_acked_ledgers:
                detail = (
                    "macOS EOS was ACKED but reverse delivery/unclean ledger "
                    "evidence was unavailable for "
                    + ",".join(
                        f"{source}:E{epoch}"
                        for source, epoch in sorted(missing_acked_ledgers)
                    )
                )
                if detail not in self._capture_faults:
                    self._capture_faults.append(detail)
                    with contextlib.suppress(BaseException):
                        self.active_recorder.mark_capture_fault(detail, declared=True)
            if stable_hwm_active and recovery_required_sources:
                detail = (
                    "stable HWM sealed a verified prefix without durable EOS "
                    "terminal evidence for "
                    + ",".join(sorted(recovery_required_sources))
                )
                if detail not in self._capture_faults:
                    self._capture_faults.append(detail)
                    with contextlib.suppress(BaseException):
                        self.active_recorder.mark_capture_fault(
                            detail, recoverable_prefix=True
                        )
            # DRAINING -> OWNER_FROZEN. Every admitted token reached EOS or its
            # bounded wait expired; from this point no future frame can gain
            # ownership. Now quiesce processing and start its exact writer
            # barrier before complement materialization.
            self._capture_owner_state = "owner_frozen"
            self._draining_capture_tokens.clear()
            self._release_capture_session_owners(stopping_session)
            if self._dual_active and self.pipeline_system is not None:
                quiesce = getattr(self.pipeline_system, "quiesce_capture", None)
                if callable(quiesce):
                    quiesce()
            if self.pipeline is not None:
                quiesce = getattr(self.pipeline, "quiesce_capture", None)
                if callable(quiesce):
                    quiesce()
            if isinstance(self.active_recorder, _main.DurableSessionRecorder):
                for pipeline in (self.pipeline_system, self.pipeline):
                    if pipeline is None or not getattr(pipeline, "recording", False):
                        continue
                    liability_flush_tasks.append(
                        asyncio.create_task(
                            self._stop_pipeline_for_session(
                                pipeline, finalize_recorder=False,
                                secondary_flush=liability_flush_tasks[0] if liability_flush_tasks else None,
                            ),
                            name=(
                                f"stop-liability-flush:{stopping_session}:"
                                f"{getattr(pipeline, 'source', 'unknown')}"
                            ),
                        )
                    )
            # Freeze every live pending-final writer before helper-spool
            # reconciliation can replace canonical PCM. A decode may have read
            # the old file already; it must either finish and publish its exact
            # proof before replacement, or lose the native admission fence and
            # publish nothing afterward.
            if liability_flush_tasks:
                try:
                    flush_budget = _stop_flush_budget(
                        (self.pipeline_system, self.pipeline)
                    )
                    flush_results = await asyncio.wait_for(
                        asyncio.gather(*liability_flush_tasks, return_exceptions=True),
                        timeout=flush_budget,
                    )
                    for result in flush_results:
                        if isinstance(result, BaseException):
                            liability_barrier_complete = False
                            interval_fail_detail = (
                                "live pending-final writer did not quiesce "
                                f"({type(result).__name__})"
                            )
                            if interval_fail_detail not in self._capture_faults:
                                self._capture_faults.append(interval_fail_detail)
                            self._capture_fault_all_declared = False
                except asyncio.TimeoutError:
                    liability_barrier_complete = False
                    for task in liability_flush_tasks:
                        task.cancel()
                    await asyncio.gather(*liability_flush_tasks, return_exceptions=True)
                    interval_fail_detail = (
                        "live pending-final writer exceeded the Stop barrier"
                    )
                    if interval_fail_detail not in self._capture_faults:
                        self._capture_faults.append(interval_fail_detail)
                    self._capture_fault_all_declared = False
            # Cancellation of asyncio.to_thread cannot stop its native worker.
            # This bounded off-loop fence covers the append+fsync critical
            # section; failure leaves every OPEN liability intact below.
            for pipeline in (self.pipeline_system, self.pipeline):
                if pipeline is None:
                    continue
                if getattr(pipeline, "_processing_policy_revoked", False):
                    owned_tasks = (pipeline._stt_task, pipeline._mt_task, pipeline._speaker_task)
                    if any(task is not None and not task.done() for task in owned_tasks):
                        liability_barrier_complete = False
                        interval_fail_detail = "revoked processing still owns a nonterminal task"
                        if interval_fail_detail not in self._capture_faults:
                            self._capture_faults.append(interval_fail_detail)
                        self._capture_fault_all_declared = False
                fence = getattr(pipeline, "close_pending_final_admission", None)
                if callable(fence):
                    try:
                        fenced = await asyncio.wait_for(
                            asyncio.to_thread(fence, stopping_session),
                            timeout=1.0,
                        )
                    except Exception:
                        fenced = False
                    if not fenced:
                        liability_barrier_complete = False
            stable_hwm_receipt = None
            if stable_hwm_active:
                try:
                    owner = (stopping_session, self.active_recorder)
                    pending = getattr(self, "_pending_hwm_stop", None)
                    if pending is None or pending[:2] != owner:
                        tail_tokens = frozenset(
                            token for token, ready in helper_ledger_readiness.items()
                            if ready is True and token[0] in recovery_required_sources
                        )
                        tail_options = (
                            {"helper_tail_tokens": tail_tokens}
                            if liability_barrier_complete and tail_tokens else {}
                        )
                        hwm_stop_task = asyncio.create_task(
                            asyncio.to_thread(owner[1].seal_capture_durability, **tail_options)
                        )
                        hwm_stop_task.add_done_callback(_consume_capture_storage_task)
                        self._pending_hwm_stop = (*owner, hwm_stop_task)
                    else:
                        hwm_stop_task = pending[2]
                    stable_hwm_receipt = await asyncio.wait_for(
                        asyncio.shield(hwm_stop_task),
                        timeout=CAPTURE_DURABILITY_STOP_WAIT_SECONDS,
                    )
                    self._pending_hwm_stop = None
                    if (
                        type(stable_hwm_receipt)
                        is not capture_durability.CaptureLifecycleReceipt
                        or stable_hwm_receipt.lifecycle
                        is not capture_hwm.CaptureLifecycle.SEALED
                        or stable_hwm_receipt.session_id != stopping_session
                        or stable_hwm_receipt.recorder_incarnation
                        != str(self.active_recorder.recorder_incarnation)
                        or not capture_hwm.receipt_contract_valid(
                            stable_hwm_receipt.durability_profile,
                            stable_hwm_receipt.power_loss_contract,
                        )
                        or stable_hwm_receipt.authority_backend
                        is not self.active_recorder._capture_durability.authority_backend
                        or stable_hwm_receipt.receipt_mode
                        is not self.active_recorder._capture_durability.receipt_mode
                        or stable_hwm_receipt.generation
                        != self.active_recorder._capture_durability.last_snapshot.generation
                        or stable_hwm_receipt.snapshot_sha256
                        != self.active_recorder._capture_durability.last_snapshot.sha256()
                    ):
                        raise capture_durability.CaptureDurabilityValidationError(
                            "Stop did not receive the exact sealed HWM receipt"
                        )
                except asyncio.TimeoutError:
                    # Keep the same storage worker and finish the exact Stop
                    # when it settles, even if the renderer never retries.
                    pending_owner = self._pending_hwm_stop
                    resume = getattr(self, "_hwm_stop_resume", None)
                    if resume is None or resume.done():
                        async def resume_stop_after_save():
                            await asyncio.wait({hwm_stop_task})
                            if (
                                not getattr(self, "_shutting_down", False)
                                and self._pending_hwm_stop is pending_owner
                                and self.session_id == stopping_session
                                and self.active_recorder is owner[1]
                            ):
                                await self.handle_command({
                                    "type": "stop", "session_id": stopping_session,
                                })

                        resume = asyncio.create_task(resume_stop_after_save())
                        resume.add_done_callback(_consume_capture_storage_task)
                        self._hwm_stop_resume = resume
                    await self.broadcast(
                        {
                            "type": "session_state",
                            "session_id": stopping_session,
                            "state": "quiescing",
                            "phase": "capture",
                            "completed": 0,
                            "total": 1,
                            "detail": "Saving recovered audio",
                            "recoverable": True,
                        }
                    )
                    return
                except asyncio.CancelledError:
                    # Do not cancel the worker when this command is retired.
                    raise
                except BaseException as exc:
                    self._pending_hwm_stop = None
                    # Keep capture failures diagnosable without logging file
                    # paths or contents from storage exception messages.
                    storage_cause = exc
                    storage_chain = []
                    for _ in range(6):
                        storage_chain.append(type(storage_cause).__name__)
                        if storage_cause.__cause__ is None:
                            break
                        storage_cause = storage_cause.__cause__
                    print(
                        "[capture] stable Stop error chain: " + " <- ".join(storage_chain),
                        flush=True,
                    )
                    detail = (
                        "stable capture HWM could not be sealed exactly "
                        f"({type(exc).__name__})"
                    )
                    with contextlib.suppress(BaseException):
                        self.active_recorder.mark_capture_fault(detail, declared=False)
                    await self.broadcast(
                        {
                            "type": "session_state",
                            "session_id": stopping_session,
                            "state": "failed",
                            "phase": "capture",
                            "completed": 0,
                            "total": 1,
                            "detail": detail,
                            "recoverable": True,
                        }
                    )
                    await self.broadcast(
                        error_message(
                            "session_audio_seal_failed",
                            detail,
                            session_id=stopping_session,
                        )
                    )
                    return
            for channel, row in end_offsets.items():
                if stable_hwm_receipt is not None:
                    row["durable_end_sample"] = int(
                        self.active_recorder._sample_counts.get(channel, 0)
                    )
                    row["capture_hwm_generation"] = int(stable_hwm_receipt.generation)
                    row["capture_hwm_snapshot_sha256"] = (
                        stable_hwm_receipt.snapshot_sha256
                    )
            # Read after every durable_end_sample above is final.
            coverage_end_ns = self._capture_requested_stop_end_ns(
                stopping_session, end_offsets, stopping_monotonic_ns
            )
            for channel, row in end_offsets.items():
                row.update(
                    self._capture_evidence(
                        channel,
                        stopped_monotonic_ns=coverage_end_ns,
                        eos_timing_ns=row.pop("_eos_timing_ns", None),
                    )
                )
            spool_outcomes = {}
            spool_reconciliation_failed = False
            if (
                isinstance(self.active_recorder, _main.DurableSessionRecorder)
                and not stable_hwm_active
            ):
                try:
                    spool_outcomes = await asyncio.to_thread(
                        self.active_recorder.reconcile_native_helper_spools,
                        expected_eos,
                    )
                except Exception as exc:
                    spool_reconciliation_failed = True
                    detail = f"native helper spool reconciliation failed: {exc}"
                    self._capture_faults.append(detail)
                    self._capture_fault_all_declared = False
                    self.active_recorder.mark_capture_fault(detail, declared=False)
            recovered_channels = {
                channel
                for channel, outcome in spool_outcomes.items()
                if outcome.get("verified")
            }
            unreconciled_recovery_sources = (
                set()
                if stable_hwm_active
                else recovery_required_sources - recovered_channels
            )
            if unreconciled_recovery_sources:
                detail = "capture generation recovery was not verified for " + ",".join(
                    sorted(unreconciled_recovery_sources)
                )
                with contextlib.suppress(BaseException):
                    self.active_recorder.mark_capture_fault(detail, declared=False)
                await self.broadcast(
                    {
                        "type": "session_state",
                        "session_id": stopping_session,
                        "state": "failed",
                        "phase": "capture",
                        "completed": 0,
                        "total": len(unreconciled_recovery_sources),
                        "detail": detail,
                        "recoverable": True,
                    }
                )
                await self.broadcast(
                    error_message(
                        "authoritative_audio_incomplete",
                        detail,
                        message=detail,
                        session_id=stopping_session,
                    )
                )
                return
            if recovered_channels:
                prefixes = tuple(
                    f"{channel} authoritative audio discontinuity:"
                    for channel in recovered_channels
                )
                self._capture_faults = [
                    detail
                    for detail in self._capture_faults
                    if not detail.startswith(prefixes)
                ]
                self.active_recorder.clear_recovered_transport_faults(
                    recovered_channels
                )
                if not self._capture_faults:
                    self._capture_fault_all_declared = True
            for channel, outcome in spool_outcomes.items():
                if channel in end_offsets:
                    end_offsets[channel]["helper_spool"] = outcome
                    if outcome.get("verified"):
                        end_offsets[channel]["durable_end_sample"] = int(
                            outcome["sample_count"]
                        )
                if outcome.get("verified") and outcome.get("degraded_reasons"):
                    detail = (
                        f"{channel} helper spool recovered exact PCM with "
                        "unclean epoch evidence: "
                        + ",".join(outcome["degraded_reasons"])
                    )
                    if detail not in self._capture_faults:
                        self._capture_faults.append(detail)
                        self.active_recorder.mark_capture_fault(detail, declared=True)
                elif outcome.get("publication_blockers"):
                    detail = (
                        f"{channel} helper spool reconciliation blocked: "
                        + ",".join(outcome["publication_blockers"])
                    )
                    if detail not in self._capture_faults:
                        self._capture_faults.append(detail)
                        self.active_recorder.mark_capture_fault(detail, declared=False)
                    self._capture_fault_all_declared = False
            for channel, row in end_offsets.items():
                if (
                    stable_hwm_receipt is not None
                    and channel in recovery_required_sources
                ):
                    # The sealed HWM endpoint is exact, while EOS absence says
                    # only that a suffix may be missing. It was classified as
                    # a recoverable stable-prefix liability above; do not feed
                    # the same condition through the legacy timeout/coverage
                    # branch and relabel durable canonical storage as failed.
                    continue
                # None of these three are a client-declared discontinuity --
                # each means the boundary itself is unaccounted for (a
                # missing/late EOS, a mismatched final offset, or chunks the
                # helper reports losing), so each unconditionally clears the
                # "all declared" flag rather than asking _fault_is_declared_
                # discontinuity to guess from a free-form message string.
                if row["status"] == "timeout":
                    self._capture_faults.append(
                        f"{channel} capture EOS timed out after "
                        f"{row['timeout_ms']}ms at durable end offset "
                        f"{row['durable_end_sample']}; helper end offset unknown"
                    )
                    self._capture_fault_all_declared = False
                    continue
                spool_verified = bool((row.get("helper_spool") or {}).get("verified"))
                dropped_fault = (
                    None
                    if spool_verified
                    else self._capture_dropped_chunks_fault(channel, row)
                )
                if dropped_fault is not None:
                    self._capture_faults.append(dropped_fault)
                    self._capture_fault_all_declared = False
                coverage_fault = (
                    None
                    if spool_verified
                    else self._capture_coverage_fault(channel, row)
                )
                if coverage_fault is not None:
                    self._capture_faults.append(coverage_fault)
                    self._capture_fault_all_declared = False
            if isinstance(self.active_recorder, _main.DurableSessionRecorder):
                self.active_recorder.record_capture_end_offsets(end_offsets)
            if self._capture_faults:
                details = "; ".join(dict.fromkeys(self._capture_faults))
                if isinstance(self.active_recorder, _main.DurableSessionRecorder):
                    if (
                        stable_hwm_receipt is not None
                        and recovery_required_sources
                        and self._capture_fault_all_declared
                    ):
                        self.active_recorder.mark_capture_fault(
                            details, recoverable_prefix=True
                        )
                    else:
                        self.active_recorder.mark_capture_fault(
                            details, declared=self._capture_fault_all_declared
                        )
                await self.broadcast(
                    error_message(
                        "authoritative_audio_incomplete",
                        details,
                        message=details,
                        session_id=stopping_session,
                    )
                )
            # Freeze capture-processing liability against the reconciled
            # canonical endpoint before sealing. Durable OPENs, rather than
            # runtime capture-only flags, are authoritative and survive both a
            # live handoff and a process loss.
            interval_failures: list[str] = []
            if isinstance(self.active_recorder, _main.DurableSessionRecorder):
                recorder = self.active_recorder
                try:
                    durable_opens = (
                        _main.session_recovery._read_open_capture_processing_intervals(
                            recorder.dir
                        )
                    )
                except Exception as exc:
                    durable_opens = {}
                    interval_failures.append(
                        f"capture ownership ledger invalid ({type(exc).__name__})"
                    )
                blocked_channels = {
                    channel
                    for channel, outcome in spool_outcomes.items()
                    if channel in _main.DurableSessionRecorder.CHANNELS
                    and outcome.get("present")
                    and not outcome.get("verified")
                }
                if spool_reconciliation_failed:
                    blocked_channels = set(_main.DurableSessionRecorder.CHANNELS)
                if not liability_barrier_complete:
                    blocked_channels = set(_main.DurableSessionRecorder.CHANNELS)
                    interval_failures.append(
                        "pending-final writer barrier is incomplete"
                    )
                for row in durable_opens.values():
                    if row["session_id"] != stopping_session:
                        interval_failures.append(
                            "capture ownership session identity mismatch"
                        )
                    elif row["channel"] in blocked_channels:
                        interval_failures.append(
                            f"{row['channel']} helper endpoint is not verified"
                        )
                # Use the same strict successor-coverage complement fold as
                # startup recovery.  The older runtime helper emitted the
                # whole OPEN range and would duplicate spans already owned by
                # live pending/terminal records.
                eligible_channels = {
                    row["channel"]
                    for row in durable_opens.values()
                    if row["session_id"] == stopping_session
                    and row["channel"] not in blocked_channels
                }
                audio_proofs = {}
                for channel in sorted(eligible_channels):
                    try:
                        await asyncio.to_thread(
                            _main.session_recovery.recover_open_capture_processing_intervals,
                            str(recorder.dir),
                            stopping_session,
                            eligible_channels={channel},
                            audio_proofs=audio_proofs,
                        )
                    except Exception as exc:
                        interval_failures.append(
                            f"{channel} capture ownership fold failed "
                            f"({type(exc).__name__})"
                        )
                try:
                    remaining_opens = (
                        _main.session_recovery._read_open_capture_processing_intervals(
                            recorder.dir
                        )
                    )
                except Exception as exc:
                    remaining_opens = durable_opens
                    interval_failures.append(
                        "capture ownership CLOSE verification failed "
                        f"({type(exc).__name__})"
                    )
                for interval_id, row in remaining_opens.items():
                    channel = row["channel"]
                    if channel in eligible_channels:
                        interval_failures.append(
                            f"{channel} capture ownership remains open"
                        )
                    runtime = self._capture_only_intervals.get(channel)
                    if runtime is not None and (
                        runtime.get("session_id") == stopping_session
                        and runtime.get("interval_id") != interval_id
                    ):
                        interval_failures.append(
                            f"{channel} runtime ownership identity conflicts"
                        )
                closed_channels = eligible_channels - {
                    row["channel"] for row in remaining_opens.values()
                }
                for channel in closed_channels:
                    runtime = self._capture_only_intervals.get(channel)
                    if (
                        runtime is not None
                        and runtime.get("session_id") == stopping_session
                        and runtime.get("recorder") is recorder
                    ):
                        self._capture_only_intervals.pop(channel, None)
                if interval_failures:
                    detail = "Capture processing ownership remains open: " + "; ".join(
                        dict.fromkeys(interval_failures)
                    )
                    recorder.mark_processing_fault(detail)
                    self._capture_pipeline_detail = detail
                    await self.broadcast(
                        error_message(
                            "session_audio_seal_failed",
                            detail,
                            session_id=stopping_session,
                        )
                    )
            # Stop accepting frames first, then fsync canonical PCM and publish
            # the Stop acknowledgement at the durable `sealed` boundary. Final
            # Whisper/Qwen and audio encoding deliberately happen afterwards.
            if self._dual_active and self.pipeline_system is not None:
                quiesce = getattr(self.pipeline_system, "quiesce_capture", None)
                if callable(quiesce):
                    quiesce()
            if self.pipeline is not None:
                quiesce = getattr(self.pipeline, "quiesce_capture", None)
                if callable(quiesce):
                    quiesce()
            self._capture_only_active = False
            self._capture_only_channels.clear()
            # session_v3_mirror=true only (`self._v3` is None otherwise, so
            # this is one attribute load on the default path). Seal the v3
            # mirror HERE -- after the capture helpers' end-of-stream verdict
            # is frozen in `end_offsets`, before v2's own seal -- so the mirror
            # can never claim audio past the boundary of the authoritative
            # recording it shadows. StopController runs off the event loop and
            # contains its own failures; a v3 fault must not be able to stop
            # v2 from sealing a real meeting.
            _v3 = getattr(self, "_v3", None)
            if _v3 is not None:
                # Revoke on the LOOP first: the seal below runs in a worker
                # thread, so without this the loop could still deliver a frame
                # into the mirror while its PCM writers are being flushed.
                _v3.revoke(stopping_session, self.active_recorder)
                v3_outcome = await asyncio.to_thread(
                    _v3.seal, stopping_session, self.active_recorder, end_offsets
                )
                if v3_outcome is not None:
                    await self.broadcast(
                        {
                            "type": "session_state_v3",
                            "session_id": stopping_session,
                            **v3_outcome.to_dict(),
                        }
                    )
            if isinstance(self.active_recorder, _main.DurableSessionRecorder):
                try:
                    await asyncio.to_thread(self.active_recorder.seal)
                except Exception as exc:
                    await self.broadcast(
                        {
                            "type": "session_state",
                            "session_id": stopping_session,
                            "state": "failed",
                            "phase": "capture",
                            "completed": 0,
                            "total": 1,
                            "detail": str(exc),
                            "recoverable": False,
                        }
                    )
                    await self.broadcast(
                        error_message(
                            "session_audio_seal_failed",
                            "session audio could not be sealed",
                            session_id=stopping_session,
                        )
                    )
                    return
                outstanding = await asyncio.to_thread(
                    self.active_recorder.outstanding_after_seal
                )
                record_complete = outstanding["total"] == 0
                completing_detail = (
                    None
                    if record_complete
                    else f"Record still completing: {outstanding['pending_final_count']} "
                    f"speech and {outstanding['pending_mt_count']} translation "
                    "job(s) remain durably queued"
                )
                await self.broadcast(
                    {
                        "type": "session_state",
                        "session_id": stopping_session,
                        "state": "sealed",
                        "phase": "capture",
                        "completed": 1,
                        "total": 1,
                        "detail": completing_detail,
                        "recoverable": True,
                        "record_complete": record_complete,
                        "pending_final_jobs": outstanding["pending_final_count"],
                        "pending_mt_jobs": outstanding["pending_mt_count"],
                    }
                )
                await self.broadcast(
                    {
                        "type": "ack",
                        "cmd": "stop",
                        "session_id": stopping_session,
                        "state": "sealed",
                    }
                )
                await self.broadcast(
                    {
                        "type": "session_state",
                        "session_id": stopping_session,
                        "state": "finalizing",
                        "phase": "final_asr",
                        "completed": 0,
                        "total": 1,
                        "detail": completing_detail,
                        "recoverable": True,
                        "record_complete": record_complete,
                        "pending_final_jobs": outstanding["pending_final_count"],
                        "pending_mt_jobs": outstanding["pending_mt_count"],
                    }
                )
            # The acknowledgement above is the Stop boundary.  Everything
            # below is bounded bookkeeping: live workers are retired, the
            # sealed recorder is detached, and fixed-block derivation is
            # scheduled without awaiting it.
            old_recorder = self.active_recorder
            old_primary = self.pipeline
            old_secondary = self.pipeline_system if self._dual_active else None
            if not (
                isinstance(old_recorder, _main.DurableSessionRecorder)
                and old_recorder.session_id == stopping_session
                and old_recorder._sealed
            ):
                # Compatibility path for one-release legacy format and
                # lightweight embedders. Production v2 always takes the
                # detached path below.
                if old_secondary is not None:
                    await old_secondary.stop_and_flush()
                if old_primary is not None:
                    await old_primary.stop_and_flush()
                cue_dir = getattr(old_recorder, "dir", None)
                if cue_dir:
                    try:
                        await asyncio.to_thread(
                            _main.cues.flush_session,
                            stopping_session,
                            str(cue_dir),
                        )
                    except Exception as exc:
                        print(
                            f"[cues] final flush skipped: {exc}",
                            flush=True,
                        )
                self._dual_active = False
                self._reset_system_signal_monitor()
                self.session_id = None
                self._meeting_hotword_context = None
                for old_pipeline in (old_primary, old_secondary):
                    if old_pipeline is not None:
                        old_pipeline._meeting_hotword_context = None
                        old_pipeline._session_id_snapshot = None
                        old_pipeline._capture_channel_snapshot = None
                await self.broadcast(
                    {
                        "type": "status",
                        "status": "stopped",
                        "session_id": stopping_session,
                    }
                )
                return
            pending_live_work = capture_only_stop
            for pipeline in (old_primary, old_secondary):
                if pipeline is None:
                    continue
                final_queue = getattr(pipeline, "mt_final_q", None)
                pending_live_work = pending_live_work or bool(
                    getattr(
                        getattr(pipeline, "stt", None), "utterance", np.array([])
                    ).size
                    or getattr(pipeline, "_finalize_in_progress", False)
                    or (final_queue is not None and not final_queue.empty())
                    or getattr(pipeline, "_mt_preview", None) is not None
                )
            # RE_AUDIT_2026-07-27 P1 finding 1: the durable seal above (and
            # the "sealed"/"finalizing" broadcasts already sent) is the real
            # Stop boundary. Retiring the now-orphaned pipeline(s), detaching
            # the recorder, and building the fresh Pipeline the next session
            # needs are all bookkeeping for a session that is ALREADY safely
            # sealed — none of it needs to block this WebSocket connection
            # from accepting its next command (in particular, an immediate
            # Start on the same connection). handle_command awaits this
            # task, if still running, before any command touches session_id/
            # pipeline/active_recorder (see its top), so correctness is
            # preserved without the whole connection blocking here.
            self._stop_teardown_task = asyncio.create_task(
                self._finish_stop_teardown(
                    stopping_session,
                    old_recorder,
                    old_primary,
                    old_secondary,
                    pending_live_work,
                ),
                name=f"stop-teardown:{stopping_session}",
            )
            return
        elif cmd == "reload_glossary":
            if data.get("request_id") is None:
                await self._reload_glossary()
                return
            try:
                request_id = _mutation_request_id(data, cmd)
            except ValueError as e:
                await self.broadcast(error_message("glossary_reload_failed", str(e), cmd=cmd, session_id=None))
                return
            activated, reload_error = await self._reload_glossary(announce=False)
            if activated:
                await self.broadcast({"type": "ack", "cmd": cmd, "request_id": request_id})
            else:
                await self.broadcast(error_message(
                    "glossary_reload_failed", reload_error,
                    cmd=cmd, request_id=request_id, session_id=None,
                ))
        elif cmd == "glossary_term":
            # 2026-08-06 audit (F-4): the live tap-to-correct intake. Writes
            # ONE user-confirmed term to the machine-local protected-terms
            # override (terminology.add_local_protected_term owns validation
            # and the atomic write), then ACTIVATES it through the same
            # reload path `reload_glossary` uses, so the ack the HUD already
            # renders as "Glossary reloaded" means the term is genuinely in
            # force from the next utterance.
            #
            # The write and the reload are one command on purpose. An earlier
            # shape had the client send `glossary_term` then `reload_glossary`
            # as two frames; because frames are delivered in order and the
            # reload knows nothing about the write, a REFUSED term still drew
            # the "Glossary reloaded" success toast right after its own error.
            # Reporting a save that did not happen is the P1 this codebase
            # refuses to ship, so the gate lives here, where the outcome of
            # the write is actually known.
            #
            # OSError is caught alongside LiveTermError for the same reason
            # the `correction` branch below catches it: an unwritable override
            # directory would otherwise unwind this handler, drop the
            # connection, and (via _enforce_capture_visibility's fail-toward-
            # stopping rule) end the recording. One tap must never cost a
            # meeting.
            request_id = None
            try:
                request_id = _mutation_request_id(data, cmd)
                outcome = add_local_protected_term(data.get("term"))
            except (LiveTermError, OSError, ValueError) as e:
                await self.broadcast(
                    error_message(
                        "glossary_term_rejected", str(e), cmd="glossary_term",
                        request_id=request_id,
                    )
                )
            else:
                print(f"[sidecar] live glossary term: {outcome['reason']}")
                activated, reload_error = await self._reload_glossary(announce=False)
                if not activated:
                    await self.broadcast(
                        error_message(
                            "glossary_term_rejected",
                            f"term was written but could not be activated: {reload_error}",
                            cmd="glossary_term",
                            request_id=request_id,
                        )
                    )
                else:
                    await self.broadcast(
                        {
                            "type": "ack",
                            "cmd": "glossary_term",
                            "request_id": request_id,
                            "term": outcome["term"],
                            "added": outcome["added"],
                            "reason": outcome["reason"],
                        }
                    )
        elif cmd == "dictionary_term":
            # The write half of "you corrected it once, stop mishearing it".
            #
            # Distinct from `glossary_term` above, and the distinction is the
            # whole point: protecting "DemoSupplier" stops it being TRANSLATED, but
            # does nothing about Whisper hearing "INCEE" in the first place --
            # and the mishearing is what the user actually saw on screen. This
            # writes an ASR rewrite rule (heard -> correct) to the machine-local
            # user dictionary instead.
            #
            # Same write-then-reload-in-one-command gate as `glossary_term`,
            # for the same measured reason: a two-frame shape let a REFUSED
            # rule draw a success toast, and reporting a save that did not
            # happen is the failure class this codebase refuses to ship.
            #
            # OSError alongside LiveTermError for the same reason as well: an
            # unwritable override directory must not unwind this handler, drop
            # the connection, and cost the meeting via the fail-toward-stopping
            # capture rule. One tap must never cost a meeting.
            request_id = None
            try:
                request_id = _mutation_request_id(data, cmd)
                proper_noun = data.get("proper_noun", False)
                if not isinstance(proper_noun, bool):
                    raise LiveTermError("proper_noun must be true or false")
                if proper_noun:
                    rule = validate_live_correction(data.get("heard"), data.get("correct"), data.get("lang"))
                    if not preserves_name_facts(rule["from"], rule["to"]):
                        raise LiveTermError("a saved name cannot change numbers, measurements or negation")
                outcome = add_local_dictionary_correction(
                    data.get("heard"), data.get("correct"), data.get("lang"),
                    **({"proper_noun": True} if proper_noun else {}),
                )
            except (LiveTermError, OSError, ValueError) as e:
                await self.broadcast(
                    error_message(
                        "dictionary_term_rejected", str(e), cmd="dictionary_term",
                        request_id=request_id,
                    )
                )
            else:
                print(f"[sidecar] live dictionary rule: {outcome['reason']}")
                activated, reload_error = await self._reload_glossary(announce=False)
                if not activated:
                    await self.broadcast(
                        error_message(
                            "dictionary_term_rejected",
                            f"correction was written but could not be activated: {reload_error}",
                            cmd="dictionary_term",
                            request_id=request_id,
                        )
                    )
                else:
                    await self.broadcast(
                        {
                            "type": "ack",
                            "cmd": "dictionary_term",
                            "request_id": request_id,
                            **({"proper_noun": True} if proper_noun else {}),
                            "heard": outcome["heard"],
                            "correct": outcome["correct"],
                            "added": outcome["added"],
                            "reason": outcome["reason"],
                        }
                    )
        elif cmd == "confirm_candidate_term":
            # Plan 14 (2026-08-19/20, self-learning glossary, WP-G5): the
            # confirm/reject half of the `term_candidate` push
            # session_recovery.py's seal-time detector (MALBIT_TERM_LEARN)
            # emits. Same write-then-reload-in-one-command discipline as
            # `glossary_term`/`dictionary_term` above, for the identical
            # reason: `reload_glossary` must never fire for a rejected or
            # refused write, only once the outcome is actually known.
            #
            # Routing (protected_terms / user_dictionary / domain_glossary /
            # reject) all lives in term_variants.confirm_candidate -- this
            # branch is a thin dispatcher, matching WP-G5's own risk framing
            # ("thin routing layer over WP-G4 and two already-tested
            # functions").
            candidate_id = data.get("candidate_id")
            action = data.get("action")
            request_id = None
            try:
                request_id = _mutation_request_id(data, cmd)
                outcome = term_variants.confirm_candidate(
                    candidate_id,
                    action,
                    translation=data.get("translation"),
                    correct_spelling=data.get("correct_spelling"),
                    request_id=request_id,
                )
            except (LiveTermError, term_variants.CandidateError, OSError, ValueError) as e:
                await self.broadcast(
                    error_message(
                        "confirm_candidate_term_rejected",
                        str(e),
                        cmd="confirm_candidate_term",
                        candidate_id=candidate_id,
                        request_id=request_id,
                        action=action,
                    )
                )
            else:
                print(
                    f"[sidecar] term candidate {candidate_id!r} "
                    f"{action}: {outcome['reason']}"
                )
                # A reject never touches a glossary file (term_variants only
                # marks the candidate's own status), so there is nothing for
                # a reload to pick up -- matching promote_candidate's
                # existing reject semantics (§3) of touching no glossary
                # file at all.
                activated, reload_error = (True, None)
                if action != "reject":
                    activated, reload_error = await self._reload_glossary(announce=False)
                if not activated:
                    await self.broadcast(
                        error_message(
                            "confirm_candidate_term_rejected",
                            f"term was written but could not be activated: {reload_error}",
                            cmd="confirm_candidate_term",
                            candidate_id=candidate_id,
                            request_id=request_id,
                            action=action,
                        )
                    )
                else:
                    await self.broadcast(
                        {
                            "type": "ack",
                            "cmd": "confirm_candidate_term",
                            "candidate_id": candidate_id,
                            "request_id": request_id,
                            "action": action,
                            "added": outcome["added"],
                            "reason": outcome["reason"],
                        }
                    )
        elif cmd == "list_term_candidates":
            # Reconnect recovery for the proposal inbox.  The sidecar owns
            # qualification, order and the fixed cap; the renderer receives
            # one exact-request snapshot rather than reconstructing durable
            # state from best-effort historical broadcasts.
            request_id = None
            try:
                request_id = _mutation_request_id(data, cmd)
                snapshot = await asyncio.to_thread(term_variants.pending_candidate_snapshot)
            except (term_variants.CandidateStoreError, OSError, ValueError) as e:
                await self.broadcast(
                    error_message(
                        "term_candidates_unavailable",
                        str(e),
                        cmd=cmd,
                        request_id=request_id,
                    )
                )
            else:
                snapshot["request_id"] = request_id
                await self.broadcast(snapshot)
        elif cmd == "list_dictionary_terms":
            # D-8 review surface. No meeting content is returned: only the
            # exact machine-local rules this user confirmed.
            request = {}
            if data.get("request_id") is not None:
                try:
                    request["request_id"] = _mutation_request_id(data, cmd)
                except ValueError as e:
                    await self.broadcast(error_message("dictionary_term_rejected", str(e), cmd=cmd, session_id=None))
                    return
            await self.broadcast(
                {
                    "type": "dictionary_terms",
                    **request,
                    "rules": await asyncio.to_thread(
                        list_local_dictionary_corrections, include_disabled=True
                    ),
                }
            )
        elif cmd in ("delete_dictionary_term", "set_dictionary_term_enabled"):
            request = {}
            try:
                if data.get("request_id") is not None:
                    request["request_id"] = _mutation_request_id(data, cmd)
                if cmd == "delete_dictionary_term":
                    change = (delete_local_dictionary_correction, data.get("id"))
                else:
                    change = (set_local_dictionary_correction_enabled, data.get("id"), data.get("enabled"))
                outcome = await self._run_storage_mutation(
                    lambda: asyncio.to_thread(*change), during_capture=True,
                )
            except (ChatDeferred, LiveTermError, OSError, ValueError) as e:
                await self.broadcast(
                    error_message("dictionary_term_rejected", str(e), cmd=cmd, session_id=None, **request)
                )
            else:
                activated, _ = await self._reload_glossary(announce=False)
                if not activated:
                    await self.broadcast(error_message(
                        "dictionary_term_rejected", "Change saved but not activated.",
                        cmd=cmd, persisted=True, session_id=None, **request,
                    ))
                    return
                await self.broadcast({"type": "ack", "cmd": cmd, **outcome, **request})
                await self.broadcast(
                    {
                        "type": "dictionary_terms",
                        "rules": await asyncio.to_thread(
                            list_local_dictionary_corrections, include_disabled=True
                        ),
                    }
                )
        elif cmd == "reset_speakers":
            self.speaker_tracker.reset()
            print("[sidecar] Speaker profiles reset")
            await self.broadcast({"type": "ack", "cmd": "reset_speakers"})
        elif cmd == "rename_speaker":
            # Manual labels are saved only against an exact server-resolved
            # session id.  A path supplied by a localhost client is never an
            # authority to rewrite a folder.  This mutation joins the same
            # admission queue as local knowledge writes: Start waits for a
            # rename already in progress, while the capture-intent counter
            # rejects any rename arriving after Record was pressed.
            request_id = (
                data.get("request_id")
                if isinstance(data.get("request_id"), str)
                else None
            )
            session_id = (
                data.get("session_id")
                if isinstance(data.get("session_id"), str)
                else None
            )
            try:
                if "session_dir" in data:
                    raise SessionDirError(
                        "rename_speaker accepts session_id, not a path"
                    )
                old_label = _speaker_label(data.get("old"), "old")
                new_name = _speaker_label(data.get("new"), "new")
                def rename(_store, _data, cancelled):
                    if cancelled():
                        raise KnowledgeWorkCancelled("knowledge work was cancelled")
                    dirs = self._session_dirs_for_id(session_id or "")
                    if len(dirs) != 1:
                        raise SessionDirError(
                            f"expected exactly one session folder for {session_id!r}"
                        )
                    if self._is_recording_session(session_id):
                        # The live recorder still owns this session's files.
                        raise ChatDeferred("live_capture_active")
                    if cancelled():
                        raise KnowledgeWorkCancelled("knowledge work was cancelled")
                    return _main.SessionRecorder.rename_in_session(
                        dirs[0], old_label, new_name
                    )

                n = await self._run_knowledge_mutation(rename, None, None)
            except (ChatDeferred, SessionDirError, ValueError, OSError) as exc:
                await self.broadcast(
                    error_message(
                        "speaker_rename_rejected",
                        str(exc),
                        cmd=cmd,
                        request_id=request_id,
                        session_id=session_id,
                    )
                )
            else:
                print(f"[sidecar] renamed {old_label!r} -> {new_name!r} ({n} rows)")
                await self.broadcast(
                    {
                        "type": "ack",
                        "cmd": "rename_speaker",
                        "request_id": request_id,
                        "session_id": session_id,
                        "old": old_label,
                        "new": new_name,
                        "changed": n,
                    }
                )
        elif cmd == "set_primary_lang":
            lang = data.get("lang", "auto")
            if lang not in ("auto", "ko", "en"):
                lang = "auto"
            self.primary_lang = lang
            if self.stt is not None:
                self.stt.primary_lang = lang
            print(f"[sidecar] Primary language prior set to {lang}")
            await self.broadcast({"type": "primary_lang", "lang": lang})
            await self.broadcast({"type": "ack", "cmd": "set_primary_lang"})
        elif cmd == "set_doc_langs":
            langs = config.set_document_langs(data.get("langs", "en"))
            print(f"[sidecar] Document language set to {langs}")
            await self.broadcast({"type": "doc_langs", "langs": langs})
            await self.broadcast({"type": "ack", "cmd": "set_doc_langs"})
        elif cmd in ("purge_session_preview", "purge_session"):
            # MX.003b's door. The engine has existed since 2026-08-02 with 74
            # tests and ZERO production call sites, while the consent screen
            # promised this meeting's audio and transcript are kept "until you
            # delete them" -- the one claim in the consent flow the code could
            # not keep. This is that claim becoming true.
            #
            # Two commands, one enumeration: the preview is `dry_run=True` on
            # the SAME function, so the list a user approves is exactly the
            # list that goes. A confirmation dialog built from a different
            # code path than the deletion is a dialog that can lie.
            storage_revision = self._next_storage_revision()
            request_id = None
            supplied_preview_id = None
            session_id = data.get("session_id")
            legacy_apply = (
                cmd == "purge_session"
                and "request_id" not in data
                and "preview_id" not in data
            )
            try:
                request_id = _storage_request_id(data, required=False)
                supplied_preview_id = _storage_preview_id(
                    data,
                    required=(cmd == "purge_session" and not legacy_apply),
                )
                if not session_purge.valid_session_id(session_id):
                    raise ValueError("purge session_id is malformed")
                allowed_fields = (
                    {"type", "request_id", "session_id"}
                    if cmd == "purge_session_preview"
                    else {"type", "request_id", "session_id", "preview_id"}
                )
                if set(data) - allowed_fields:
                    raise ValueError("purge command contains unsupported fields")
            except ValueError as error:
                safe_identity = {"storage_revision": storage_revision}
                if request_id is not None:
                    safe_identity["request_id"] = request_id
                if session_purge.valid_session_id(session_id):
                    safe_identity["session_id"] = session_id
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "purge_refused", str(error), cmd=cmd, **safe_identity
                    ),
                )
                return
            correlation = {
                "request_id": request_id,
                "storage_revision": storage_revision,
                "session_id": session_id,
            }
            if supplied_preview_id is not None:
                correlation["preview_id"] = supplied_preview_id
            if self._capture_blocks_optional_mutation():
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "purge_refused",
                        "storage cleanup is unavailable while capture is active",
                        cmd=cmd,
                        **correlation,
                    ),
                )
                return
            try:
                roots = session_purge.PurgeRoots.from_env(
                    active_session_id=self.session_id
                )
                if cmd == "purge_session_preview":
                    overlap_epoch = self._begin_purge_session_preview()
                    try:
                        report = await self._run_purge_session_preview(
                            session_id, roots
                        )
                    finally:
                        self._finish_purge_session_preview()
                    preview_id = session_purge.purge_report_plan_digest(report)
                    if not report.ok:
                        self._reject_storage_preview_revision(
                            "purge_session", storage_revision, requester
                        )
                        raise session_purge.PurgeRefused(
                            "cleanup preview is incomplete and cannot be approved"
                        )
                    legacy_eligible = overlap_epoch == int(
                        getattr(self, "_purge_session_overlap_epoch", 0)
                    )
                    self._commit_storage_preview(
                        "purge_session",
                        storage_revision,
                        {
                            "id": preview_id,
                            "plan_digest": preview_id,
                            "session_id": session_id,
                            "legacy_eligible": legacy_eligible,
                        },
                        requester,
                    )
                    summary = _purge_report_summary([report])
                    await self._send_storage_reply(
                        requester,
                        {
                            "type": "purge_preview",
                            **correlation,
                            "preview_id": preview_id,
                            "report_summary": summary,
                            "ok": report.ok,
                        },
                    )
                else:

                    async def apply_session_plan():
                        expected = self._consume_storage_preview(
                            "purge_session", requester
                        )
                        if (
                            not isinstance(expected, dict)
                            or expected.get("session_id") != session_id
                            or (
                                supplied_preview_id is not None
                                and supplied_preview_id != expected.get("id")
                            )
                            or (
                                supplied_preview_id is None
                                and expected.get("legacy_eligible") is not True
                            )
                        ):
                            raise session_purge.PurgeRefused(
                                "cleanup preview changed; review it again before deleting"
                            )

                        def apply_exact_plan():
                            with self._session_purge_leases(
                                (session_id,)
                            ) as purge_leases:
                                current = session_purge.purge_session(
                                    session_id, roots, dry_run=True
                                )
                                if session_purge.purge_report_plan_digest(
                                    current
                                ) != expected.get("plan_digest"):
                                    raise session_purge.PurgeRefused(
                                        "cleanup preview changed; review it again before deleting"
                                    )
                                self._commit_session_purge_leases(purge_leases)
                                report = session_purge.purge_session(
                                    session_id,
                                    roots,
                                    dry_run=False,
                                    approved_plan=current,
                                    purge_lease=purge_leases[0],
                                )
                                return report, expected

                        return await asyncio.to_thread(apply_exact_plan)

                    report, expected = await self._run_storage_mutation(
                        apply_session_plan
                    )
                    summary = _purge_report_summary([report])
                    await self._send_storage_reply(
                        requester,
                        {
                            "type": "purge_done",
                            **correlation,
                            "preview_id": expected["id"],
                            "report_summary": summary,
                            "ok": report.ok,
                        },
                    )
            except ChatDeferred:
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "purge_refused",
                        "storage cleanup yielded because recording started",
                        cmd=cmd,
                        **correlation,
                    ),
                )
            except session_purge.PurgeRefused as refusal:
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "purge_refused", str(refusal), cmd=cmd, **correlation
                    ),
                )
            except (OSError, ValueError, TypeError):
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "purge_failed",
                        "storage cleanup could not be completed",
                        cmd=cmd,
                        **correlation,
                    ),
                )
        elif cmd in ("storage_compaction_preview", "storage_compaction_apply"):
            # M-36: user-initiated, lossless removal of helper PCM that is
            # already proven byte-for-byte present in the sealed WAV.  The
            # renderer never supplies a path or a digest: Preview inventories
            # only server-owned roots, and Apply can reference only the exact
            # in-memory binding the server returned.  Both the archive set and
            # every individual session are re-inspected before any unlink.
            storage_revision = self._next_storage_revision()
            request_id = None
            supplied_preview_id = None
            try:
                request_id = _storage_request_id(data, required=False)
                supplied_preview_id = _storage_preview_id(
                    data, required=cmd == "storage_compaction_apply"
                )
            except ValueError as error:
                safe_identity = {"storage_revision": storage_revision}
                if request_id is not None:
                    safe_identity["request_id"] = request_id
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "storage_compaction_refused",
                        str(error),
                        cmd=cmd,
                        **safe_identity,
                    ),
                )
                return
            correlation = {
                "request_id": request_id,
                "storage_revision": storage_revision,
            }
            if supplied_preview_id is not None:
                correlation["preview_id"] = supplied_preview_id
            if self._capture_blocks_optional_mutation():
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "storage_compaction_refused",
                        "space reclamation is unavailable while capture is active",
                        cmd=cmd,
                        **correlation,
                    ),
                )
                return
            allowed_fields = (
                {"type", "request_id"}
                if cmd == "storage_compaction_preview"
                else {
                    "type",
                    "request_id",
                    "preview_id",
                    "confirm_session_count",
                }
            )
            if set(data) - allowed_fields:
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "storage_compaction_refused",
                        "space reclamation accepts no client-supplied paths or plans",
                        cmd=cmd,
                        **correlation,
                    ),
                )
                return
            try:
                roots = session_purge.PurgeRoots.from_env(
                    active_session_id=self.session_id
                )
                if cmd == "storage_compaction_preview":
                    report = await self._run_storage_compaction_preview(roots)
                    if report.blockers:
                        raise storage_compaction.CompactionRefused(
                            "storage inventory is unsafe or incomplete"
                        )
                    preview_id = report.plan_digest or ""
                    lease = {
                        "id": preview_id,
                        "plan_digest": report.plan_digest,
                        "session_count": report.session_count,
                    }
                    self._commit_storage_preview(
                        "compaction", storage_revision, lease, requester
                    )
                    await self._send_storage_reply(
                        requester,
                        {
                            "type": "storage_compaction_preview",
                            **correlation,
                            "preview_id": preview_id,
                            **report.to_public_dict(),
                        },
                    )
                else:
                    expected = self._consume_storage_preview("compaction", requester)
                    confirmed_count = data.get("confirm_session_count")
                    if (
                        not isinstance(expected, dict)
                        or supplied_preview_id != expected.get("id")
                        or not isinstance(confirmed_count, int)
                        or isinstance(confirmed_count, bool)
                        or confirmed_count != expected.get("session_count")
                        or confirmed_count <= 0
                    ):
                        raise storage_compaction.CompactionRefused(
                            "cleanup preview or confirmed session count changed; "
                            "review reclaimable space again"
                        )
                    result = await self._run_storage_compaction_apply(
                        roots,
                        expected_plan_digest=str(expected.get("plan_digest") or ""),
                        expected_session_count=confirmed_count,
                    )
                    await self._send_storage_reply(
                        requester,
                        {
                            "type": "storage_compaction_done",
                            **correlation,
                            **result,
                        },
                    )
            except (storage_compaction.CompactionCancelled, ChatDeferred):
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "storage_compaction_refused",
                        "space reclamation yielded because recording started; "
                        "review it again after the meeting",
                        cmd=cmd,
                        **correlation,
                    ),
                )
            except storage_compaction.CompactionRefused:
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "storage_compaction_refused",
                        "space reclamation was refused because the archive changed",
                        cmd=cmd,
                        **correlation,
                    ),
                )
            except (OSError, ValueError, TypeError):
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "storage_compaction_failed",
                        "storage compaction could not be completed",
                        cmd=cmd,
                        **correlation,
                    ),
                )
        elif cmd in (
            "storage_status",
            "purge_expired_preview",
            "purge_expired",
            "retention_policy_preview",
            "set_retention_policy",
        ):
            # B-2 (2026-08-06 audit). Session storage was unbounded AND
            # un-owned: 5.3 GB across 246 meetings on the audit machine, with
            # nothing measuring it, capping it, or telling the user. These
            # three commands are the ownership, and the split between them is
            # the decision the item turns on.
            #
            # `storage_status` is what ships on by default: a number and, past
            # a threshold, a sentence. It deletes nothing.
            #
            # `purge_expired` runs the retention sweep -- and under the
            # default policy it finds nothing, on purpose. Auto-deleting a
            # customer meeting because a timer expired would contradict the
            # sentence the consent screen shows ("kept until you delete
            # them"), and would destroy the owner's only fallback when a
            # transcript is wrong, which is re-listening to the audio. A
            # user can enable a window through Settings,
            # and the moment it does, the sweep and the displayed sentence
            # change together because both read the one policy object.
            #
            # Preview and sweep are the same enumeration under `dry_run`, for
            # the same reason `purge_session_preview` is: a confirmation built
            # from a different code path than the deletion is one that can lie.
            storage_revision = self._next_storage_revision()
            request_id = None
            supplied_preview_id = None
            try:
                request_id = _storage_request_id(
                    data,
                    required=False,
                )
                supplied_preview_id = _storage_preview_id(
                    data, required=cmd == "purge_expired"
                )
                if (
                    cmd == "set_retention_policy"
                    and data.get("retain_days") is None
                    and supplied_preview_id is not None
                ):
                    raise ValueError(
                        "keep-forever retention requires a null preview_id"
                    )
                allowed_fields = {
                    "storage_status": {"type", "request_id"},
                    "purge_expired_preview": {"type", "request_id"},
                    "purge_expired": {"type", "request_id", "preview_id"},
                    "retention_policy_preview": {
                        "type",
                        "request_id",
                        "retain_days",
                    },
                    "set_retention_policy": {
                        "type",
                        "request_id",
                        "retain_days",
                        "preview_id",
                    },
                }[cmd]
                if set(data) - allowed_fields:
                    raise ValueError("storage command contains unsupported fields")
            except ValueError as error:
                safe_identity = {"storage_revision": storage_revision}
                if request_id is not None:
                    safe_identity["request_id"] = request_id
                if (
                    cmd == "set_retention_policy"
                    and data.get("retain_days") is None
                    and data.get("preview_id") is None
                ):
                    safe_identity["preview_id"] = None
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "purge_refused",
                        str(error),
                        cmd=cmd,
                        **safe_identity,
                    ),
                )
                return
            correlation = {
                "request_id": request_id,
                "storage_revision": storage_revision,
            }
            # Keep-forever is the sole apply operation whose valid lease is
            # explicitly null. Preserve that distinction on both success and
            # error frames so an exact-correlating client can settle it.
            if supplied_preview_id is not None or cmd == "set_retention_policy":
                correlation["preview_id"] = supplied_preview_id
            if cmd != "storage_status" and self._capture_blocks_optional_mutation():
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "purge_refused",
                        "storage cleanup is unavailable while capture is active",
                        cmd=cmd,
                        **correlation,
                    ),
                )
                return
            try:
                roots = session_purge.PurgeRoots.from_env(
                    active_session_id=self.session_id
                )
                if cmd == "storage_status":
                    try:
                        status = await self._run_storage_status(roots)
                    except ChatDeferred:
                        # Record was pressed while this passive settings scan
                        # was running. Capture wins; the UI refreshes after Stop.
                        return
                    public_status = _public_storage_status(status)
                    await self._send_storage_reply(
                        requester,
                        {
                            "type": "storage_status",
                            **correlation,
                            **public_status,
                        },
                    )
                elif cmd == "retention_policy_preview":
                    (
                        policy,
                        proposed_status,
                        reports,
                    ) = await self._run_retention_policy_preview(
                        roots, data.get("retain_days")
                    )
                    binding = {
                        "retain_days": policy.retain_days,
                        "plan_digest": session_purge.purge_reports_plan_digest(reports),
                        "inventory_fingerprint": proposed_status.get(
                            "_inventory_fingerprint"
                        ),
                    }
                    preview_id = hashlib.sha256(
                        json.dumps(
                            binding, sort_keys=True, separators=(",", ":")
                        ).encode("utf-8")
                    ).hexdigest()[:24]
                    summary = _purge_report_summary(reports)
                    public_status = _public_storage_status(proposed_status)
                    if (
                        summary["failed_session_count"]
                        or public_status["usage"]["unreadable_count"]
                    ):
                        self._reject_storage_preview_revision(
                            "retention", storage_revision, requester
                        )
                        raise session_purge.PurgeRefused(
                            "cleanup preview is incomplete and cannot be approved"
                        )
                    self._commit_storage_preview(
                        "retention",
                        storage_revision,
                        {**binding, "id": preview_id},
                        requester,
                    )
                    await self._send_storage_reply(
                        requester,
                        {
                            "type": "retention_policy_preview",
                            **correlation,
                            "preview_id": preview_id,
                            "retention": public_status["retention"],
                            "usage": public_status["usage"],
                            "report_summary": summary,
                            "ok": summary["failed_session_count"] == 0,
                        },
                    )
                elif cmd == "set_retention_policy":
                    policy = session_context.retention_policy_for_days(
                        data.get("retain_days")
                    )

                    async def apply_retention_policy():
                        reports = []
                        if policy.retain_days is not None:
                            expected = self._consume_storage_preview(
                                "retention", requester
                            )

                            def apply_retained_policy():
                                inventory = session_purge.storage_root_inventory(roots)
                                dry_reports = session_purge.purge_expired(
                                    roots,
                                    policy,
                                    dry_run=True,
                                    session_names_by_root=(
                                        inventory.session_names_by_root
                                    ),
                                )
                                if any(not report.ok for report in dry_reports):
                                    raise session_purge.PurgeRefused(
                                        "cleanup preview is incomplete and cannot be approved"
                                    )
                                binding = {
                                    "retain_days": policy.retain_days,
                                    "plan_digest": (
                                        session_purge.purge_reports_plan_digest(
                                            dry_reports
                                        )
                                    ),
                                    "inventory_fingerprint": (inventory.fingerprint),
                                }
                                # This is a one-shot consent lease. An Apply
                                # attempt consumes it even if archive drift
                                # makes the request fail.
                                if (
                                    not isinstance(expected, dict)
                                    or supplied_preview_id != expected.get("id")
                                    or binding["retain_days"]
                                    != expected.get("retain_days")
                                    or binding["plan_digest"]
                                    != expected.get("plan_digest")
                                    or binding["inventory_fingerprint"]
                                    != expected.get("inventory_fingerprint")
                                ):
                                    raise session_purge.PurgeRefused(
                                        "cleanup preview changed; review it again before enabling"
                                    )
                                with self._session_purge_leases(
                                    report.session_id for report in dry_reports
                                ) as purge_leases:
                                    fenced_reports = session_purge.purge_expired(
                                        roots,
                                        policy,
                                        dry_run=True,
                                        session_names_by_root=(
                                            inventory.session_names_by_root
                                        ),
                                    )
                                    if (
                                        session_purge.purge_reports_plan_digest(
                                            fenced_reports
                                        )
                                        != binding["plan_digest"]
                                        or session_purge.storage_root_inventory(
                                            roots
                                        ).fingerprint
                                        != inventory.fingerprint
                                    ):
                                        raise session_purge.PurgeRefused(
                                            "storage inventory changed; review it again before enabling"
                                        )
                                    # Persist opt-in before acting so a partial
                                    # failure remains truthfully retryable.
                                    saved = session_context.set_configured_retention(
                                        policy.retain_days
                                    )
                                    self._commit_session_purge_leases(purge_leases)
                                    try:
                                        reports = session_purge.purge_expired(
                                            roots,
                                            policy,
                                            dry_run=False,
                                            session_names_by_root=(
                                                inventory.session_names_by_root
                                            ),
                                            approved_reports=fenced_reports,
                                            purge_leases_by_session={
                                                lease.session_id: lease
                                                for lease in purge_leases
                                            },
                                        )
                                        final_inventory = (
                                            session_purge.storage_root_inventory(roots)
                                        )
                                        status = session_purge.storage_status(
                                            roots,
                                            saved,
                                            session_names_by_root=(
                                                final_inventory.session_names_by_root
                                            ),
                                        )
                                    except (
                                        session_purge.PurgeRefused,
                                        OSError,
                                        ValueError,
                                        TypeError,
                                    ):
                                        return saved, [], None, False
                                    return saved, reports, status, True

                            return await asyncio.to_thread(apply_retained_policy)

                        self._consume_storage_preview("retention", requester)
                        saved = await asyncio.to_thread(
                            session_context.set_configured_retention, None
                        )
                        # Fence while the shared mutation lock is still held;
                        # a queued old apply cannot carry a consumed lease
                        # across this global keep-forever decision.
                        self._fence_storage_preview_kind("retention", storage_revision)
                        try:
                            inventory = await asyncio.to_thread(
                                session_purge.storage_root_inventory, roots
                            )
                            status = await asyncio.to_thread(
                                session_purge.storage_status,
                                roots,
                                saved,
                                session_names_by_root=(inventory.session_names_by_root),
                            )
                        except (
                            session_purge.PurgeRefused,
                            OSError,
                            ValueError,
                            TypeError,
                        ):
                            return saved, reports, None, False
                        return saved, reports, status, True

                    (
                        saved,
                        reports,
                        saved_status,
                        usage_complete,
                    ) = await self._run_storage_mutation(apply_retention_policy)
                    public_status = (
                        _public_storage_status(saved_status)
                        if saved_status is not None
                        else None
                    )
                    summary = (
                        _purge_report_summary(reports)
                        if usage_complete
                        else {
                            "session_count": 1,
                            "successful_session_count": 0,
                            "failed_session_count": 1,
                            "total_bytes": 0,
                            "artifact_path_count": 0,
                            "artifact_class_counts": {},
                        }
                    )
                    await self._send_storage_reply(
                        requester,
                        {
                            "type": "retention_policy_saved",
                            **correlation,
                            "preview_id": supplied_preview_id,
                            "retention": {
                                "retain_days": saved.retain_days,
                                "description": session_context.describe_policy(saved),
                            },
                            "usage": (
                                public_status["usage"]
                                if public_status is not None
                                else None
                            ),
                            "usage_complete": usage_complete,
                            "report_summary": summary,
                            "ok": (
                                usage_complete and summary["failed_session_count"] == 0
                            ),
                        },
                    )
                elif cmd == "purge_expired_preview":
                    status, reports = await self._run_purge_expired_preview(roots)
                    public_status = _public_storage_status(status)
                    binding = {
                        "operation": "purge_expired",
                        "retain_days": public_status["retention"]["retain_days"],
                        "plan_digest": session_purge.purge_reports_plan_digest(reports),
                        "inventory_fingerprint": status.get("_inventory_fingerprint"),
                    }
                    preview_id = hashlib.sha256(
                        json.dumps(
                            binding, sort_keys=True, separators=(",", ":")
                        ).encode("utf-8")
                    ).hexdigest()[:24]
                    summary = _purge_report_summary(reports)
                    if (
                        summary["failed_session_count"]
                        or public_status["usage"]["unreadable_count"]
                    ):
                        self._reject_storage_preview_revision(
                            "purge_expired", storage_revision, requester
                        )
                        raise session_purge.PurgeRefused(
                            "cleanup preview is incomplete and cannot be approved"
                        )
                    self._commit_storage_preview(
                        "purge_expired",
                        storage_revision,
                        {**binding, "id": preview_id},
                        requester,
                    )
                    await self._send_storage_reply(
                        requester,
                        {
                            "type": "purge_expired_preview",
                            **correlation,
                            "preview_id": preview_id,
                            "retention": public_status["retention"],
                            "report_summary": summary,
                            "ok": summary["failed_session_count"] == 0,
                        },
                    )
                else:

                    async def apply_expired_plan():
                        expected = self._consume_storage_preview(
                            "purge_expired", requester
                        )

                        def apply_exact_expired_plan():
                            inventory = session_purge.storage_root_inventory(roots)
                            status = session_purge.storage_status(
                                roots,
                                session_names_by_root=(inventory.session_names_by_root),
                            )
                            public_status = _public_storage_status(status)
                            dry_reports = session_purge.purge_expired(
                                roots,
                                dry_run=True,
                                session_names_by_root=(inventory.session_names_by_root),
                            )
                            if any(not report.ok for report in dry_reports):
                                raise session_purge.PurgeRefused(
                                    "cleanup preview is incomplete and cannot be approved"
                                )
                            binding = {
                                "operation": "purge_expired",
                                "retain_days": public_status["retention"][
                                    "retain_days"
                                ],
                                "plan_digest": (
                                    session_purge.purge_reports_plan_digest(dry_reports)
                                ),
                                "inventory_fingerprint": inventory.fingerprint,
                            }
                            if (
                                not isinstance(expected, dict)
                                or supplied_preview_id != expected.get("id")
                                or binding
                                != {
                                    key: expected.get(key)
                                    for key in (
                                        "operation",
                                        "retain_days",
                                        "plan_digest",
                                        "inventory_fingerprint",
                                    )
                                }
                            ):
                                raise session_purge.PurgeRefused(
                                    "cleanup preview changed; review it again before deleting"
                                )
                            if not dry_reports:
                                if (
                                    session_purge.storage_root_inventory(
                                        roots
                                    ).fingerprint
                                    != inventory.fingerprint
                                ):
                                    raise session_purge.PurgeRefused(
                                        "storage inventory changed; review it again before deleting"
                                    )
                                return public_status, session_purge.purge_expired(
                                    roots,
                                    dry_run=False,
                                    session_names_by_root=(
                                        inventory.session_names_by_root
                                    ),
                                    approved_reports=[],
                                    purge_leases_by_session={},
                                )
                            with self._session_purge_leases(
                                report.session_id for report in dry_reports
                            ) as purge_leases:
                                fenced_reports = session_purge.purge_expired(
                                    roots,
                                    dry_run=True,
                                    session_names_by_root=(
                                        inventory.session_names_by_root
                                    ),
                                )
                                if (
                                    session_purge.purge_reports_plan_digest(
                                        fenced_reports
                                    )
                                    != binding["plan_digest"]
                                    or session_purge.storage_root_inventory(
                                        roots
                                    ).fingerprint
                                    != inventory.fingerprint
                                ):
                                    raise session_purge.PurgeRefused(
                                        "storage inventory changed; review it again before deleting"
                                    )
                                self._commit_session_purge_leases(purge_leases)
                                reports = session_purge.purge_expired(
                                    roots,
                                    dry_run=False,
                                    session_names_by_root=(
                                        inventory.session_names_by_root
                                    ),
                                    approved_reports=fenced_reports,
                                    purge_leases_by_session={
                                        lease.session_id: lease
                                        for lease in purge_leases
                                    },
                                )
                                return public_status, reports

                        return await asyncio.to_thread(apply_exact_expired_plan)

                    public_status, reports = await self._run_storage_mutation(
                        apply_expired_plan
                    )
                    summary = _purge_report_summary(reports)
                    await self._send_storage_reply(
                        requester,
                        {
                            "type": "purge_expired_done",
                            **correlation,
                            "retention": public_status["retention"],
                            "report_summary": summary,
                            "ok": summary["failed_session_count"] == 0,
                        },
                    )
            except ChatDeferred:
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "purge_refused",
                        "storage cleanup yielded because recording started",
                        cmd=cmd,
                        **correlation,
                    ),
                )
            except session_purge.PurgeRefused as refusal:
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "purge_refused",
                        str(refusal),
                        cmd=cmd,
                        **correlation,
                    ),
                )
            except (OSError, ValueError, TypeError):
                await self._send_storage_reply(
                    requester,
                    error_message(
                        "purge_failed",
                        "storage operation could not be completed",
                        cmd=cmd,
                        **correlation,
                    ),
                )
        elif cmd == "set_artifacts":
            # Apply the live choice first so a failed persistence attempt
            # does not discard the selection in this process.
            applied = config.apply_artifact_choice(data.get("artifacts") or {})
            config.save_artifact_choice(applied)
            print(
                "[sidecar] Artifacts: "
                + ", ".join(
                    f"{k}={'on' if v else 'off'}" for k, v in sorted(applied.items())
                )
            )
            await self.broadcast({"type": "artifacts", "artifacts": applied})
            await self.broadcast({"type": "ack", "cmd": "set_artifacts"})
        elif cmd == "set_engine":
            engine = data.get("engine", "quality")
            self.engine = engine
            if self.pipeline is not None:
                self.pipeline.translator = build_translator(self.term_engine, engine)
                bind_transport = getattr(
                    self.pipeline.translator, "set_transport_activity", None
                )
                if callable(bind_transport):
                    bind_transport(self.resource_arbiter.transport_activity)
                self.pipeline.engine = engine
            print(f"[sidecar] Translation engine set to {engine}")
            await self.update_health(
                detail="translation engine changed — waiting for model readiness",
                mt="degraded",
            )
        elif cmd == "correction":
            # U29: append a user correction to a session's corrections.jsonl (the
            # programmatic writer the "fix this line" UI calls). session_dir
            # defaults to the current/most-recent recorder session. Validated by
            # corrections.append_correction; acks success or a human-readable error.
            #
            # 2026-08-06 audit (E-10): also accepts `session_id`, a bare
            # folder name, resolved against the sidecar's OWN bases. The
            # wrap-up's verification step runs after Stop, when `_RECORDER`
            # has already been rotated onto the next session, so "the most
            # recent session" is not a safe default for it; and the HUD knows
            # the session by id, not by absolute path. Naming the session
            # rather than its path is also strictly the safer of the two
            # inputs -- there is no path in the message to confine.
            request_id = None
            requested_session_id = (
                data.get("session_id")
                if isinstance(data.get("session_id"), str)
                else None
            )
            try:
                request_id = _mutation_request_id(data, cmd)
                saved_row_id = data.get("saved_row_id")
                if "saved_row_id" in data and (
                    not requested_session_id or set(data) != {
                        "type", "request_id", "session_id", "saved_row_id"
                    }
                    or not isinstance(saved_row_id, str)
                    or str(uuid.UUID(saved_row_id)) != saved_row_id
                ):
                    raise CorrectionError("saved archive correction identity is malformed")
                try:
                    session_dir = self._requested_session_dir(data)
                except SessionDirError as exc:
                    raise CorrectionError(str(exc)) from exc
                session_dir = (
                    session_dir or _main._RECORDER.dir or _main._RECORDER.last_dir
                )
                if not session_dir:
                    raise CorrectionError("no session_dir given and no recent session")
                # 2026-07-26 (audit SEC-02): session_dir can be entirely
                # client-supplied (data.get("session_dir")) and append_correction
                # only checked isdir() — a hostile localhost WS client could
                # append a "correction" row into any directory on disk. Confine
                # it exactly like rename_in_session (_main.py:1123-1136) does,
                # against BOTH valid session roots (legacy recordings/ and the
                # default durable Application Support sessions dir).
                _target = os.path.realpath(session_dir)
                _bases = [
                    os.path.realpath(_main._recordings_base()),
                    os.path.realpath(_main._sessions_base()),
                ]
                if not any(
                    _target == b or _target.startswith(b + os.sep) for b in _bases
                ):
                    raise CorrectionError("session_dir is outside the recordings area")
                session_id = os.path.basename(os.path.normpath(session_dir))
                with session_lifecycle.artifact_producer(session_id):
                    if saved_row_id is not None:
                        from correction_learning import retain_saved_archive_correction
                        row = retain_saved_archive_correction(
                            session_dir, saved_row_id,
                            max_bytes=session_purge.SHARED_ROW_PLAN_MAX_BYTES,
                            max_rows=session_purge.SHARED_ROW_PLAN_MAX_ROWS,
                            max_value_bytes=session_purge.SHARED_ROW_PLAN_MAX_VALUE_BYTES,
                        )
                    else:
                        row = append_correction(
                            session_dir,
                            utt_id=data.get("utt_id", ""),
                            error_side=data.get("error_side", ""),
                            corrected_asr=data.get("corrected_asr"),
                            corrected_mt=data.get("corrected_mt"),
                            note=data.get("note", ""),
                            request_id=request_id,
                        )
                # A generic transcript edit is now also the learning event.
                # Refresh privately, without a second user command/toast.  The
                # learning writer itself is fail-soft; refresh is too, because
                # the already-durable correction remains the primary result.
                try:
                    self.term_engine.reload()
                    for pipeline in (
                        getattr(self, "pipeline", None),
                        getattr(self, "pipeline_system", None),
                    ):
                        if pipeline is None:
                            continue
                        stt = getattr(pipeline, "stt", None)
                        if stt is not None:
                            stt.whisper_prompt = self.term_engine.get_whisper_prompt()
                        translator = getattr(pipeline, "translator", None)
                        if translator is not None and hasattr(
                            translator, "approved_memory"
                        ):
                            translator.approved_memory = TranslationMemory.from_jsonl(
                                local_approved_translation_memory_path(),
                                allow_machine=False,
                            )
                except Exception as learning_error:
                    print(
                        f"[corrections] live learning refresh skipped: "
                        f"{learning_error}",
                        flush=True,
                    )
                print(
                    f"[sidecar] correction saved: {row['utt_id']} ({row['error_side']})"
                )
                await self.broadcast(
                    {
                        "type": "ack",
                        "cmd": "correction",
                        "request_id": request_id,
                        "session_id": session_id,
                        "utt_id": row["utt_id"],
                    }
                )
            except (
                CorrectionError,
                ValueError,
                FileNotFoundError,
                OSError,
                session_lifecycle.SessionPurged,
                session_lifecycle.SessionWorkBusy,
            ) as e:
                # E-10: name the line that failed. The wrap-up's verification
                # flow saves optimistically and moves on; without the id it
                # would have to guess which of the lines in flight to roll
                # back, and a wrong guess shows a save that did not happen.
                await self.broadcast(
                    error_message(
                        "correction_rejected",
                        str(e),
                        cmd="correction",
                        request_id=request_id,
                        session_id=requested_session_id,
                        utt_id=data.get("utt_id"),
                    )
                )

        elif cmd == "verify_sample":
            # 2026-08-06 audit (E-10, "the living eval set"): the read side of
            # the correction loop, and the reason the `correction` command
            # above finally has a caller. Answers "which ten lines of this
            # meeting are worth a human's attention" from the session's own
            # manifest -- see verify_sampler.py for the tiering.
            #
            # Strictly read-only: it opens utterances.jsonl and
            # corrections.jsonl, and nothing else. It never touches the audio.
            # The wrap-up's job is to produce the minutes/tracker/transcript,
            # so a failure here answers with an error the overlay can hide the
            # verification section behind, and leaves every artifact alone.
            try:
                session_dir = self._contained_session_dir(
                    self._requested_session_dir(data)
                )
                limit = data.get("limit", verify_sampler.DEFAULT_LIMIT)
                if isinstance(limit, bool) or not isinstance(limit, int):
                    limit = verify_sampler.DEFAULT_LIMIT
                # Bounded on the wire: a client asking for ten thousand
                # segments would turn a wrap-up into a full manifest dump.
                limit = max(0, min(limit, 50))

                # Off the event loop, like every other file-walking handler in
                # this module. `corpus_total` opens one file per session folder
                # on the machine, and `verify_sample` can arrive while a
                # recording is running -- audio frames must not queue behind a
                # directory walk for a review step nobody is waiting on.
                def _read() -> dict:
                    return {
                        **verify_sampler.build_batch(session_dir, limit),
                        # The number that makes the step worth doing: how big
                        # the owner's own labeled corpus has become across
                        # every meeting on this machine.
                        "corpus_total": verify_sampler.corpus_total(
                            self._all_session_dirs()
                        ),
                    }

                payload = await asyncio.to_thread(_read)
                await self.broadcast(
                    {
                        "type": "verify_batch",
                        "session_id": os.path.basename(session_dir.rstrip(os.sep)),
                        **payload,
                    }
                )
            except (SessionDirError, OSError, ValueError, TypeError) as e:
                await self.broadcast(
                    error_message("verify_sample_rejected", str(e), cmd="verify_sample")
                )

        elif cmd in ("note_event", "notes_read"):
            # P1: notes are an append-only event log per session (sidecar/
            # notes.py). Deliberately handled here rather than in the capture
            # path -- a notes failure must never disturb a recording, so this
            # branch catches everything and answers with an error message the
            # editor can act on, keeping the user's text in the editor rather
            # than reporting a save that did not happen (P1.006).
            note_reply_identity = {"cmd": cmd}
            try:
                requested_session = data.get("session_id")
                if isinstance(requested_session, str) and session_purge.valid_session_id(requested_session):
                    note_reply_identity["session_id"] = requested_session
                if cmd == "note_event":
                    note_reply_identity["request_id"] = _mutation_request_id(data, cmd)
                    note_reply_identity["kind"] = data.get("kind")
                    payload = data.get("payload") or {}
                    if not isinstance(payload, dict):
                        raise NoteValidationError("note payload must be an object")
                    note_reply_identity.update(
                        note_id=payload.get("note_id"),
                    )
                if requested_session is not None:
                    if not isinstance(requested_session, str):
                        raise NoteValidationError("session_id must be text")
                    directories = self._session_dirs_for_id(requested_session)
                    if len(directories) != 1:
                        raise NoteValidationError("note session must resolve to one existing directory")
                    session_dir = directories[0]
                    if data.get("session_dir") and self._resolve_notes_dir(data["session_dir"]) != session_dir:
                        raise NoteValidationError("note session_id and session_dir disagree")
                else:
                    session_dir = self._resolve_notes_dir(data.get("session_dir"))
                session_id = os.path.basename(os.path.normpath(session_dir))
                note_reply_identity["session_id"] = session_id
                store = NoteStore(session_dir)
                if cmd == "notes_read":
                    await self._broadcast_notes_state(store, session_dir, session_id)
                else:
                    event = new_event(
                        str(data.get("kind") or ""),
                        **payload,
                    )

                    def append_note():
                        with session_lifecycle.artifact_producer(session_id):
                            return store.append(
                                event,
                                expected_live_note_id=(
                                    event["note_id"] if event["kind"] == "note_edited" else None
                                ),
                                idempotency_key=note_reply_identity["request_id"],
                            )

                    event = await asyncio.to_thread(append_note)
                    await self.broadcast(
                        {
                            "type": "ack",
                            "cmd": "note_event",
                            "event_id": event["event_id"],
                            "note_id": event.get("note_id"),
                            "kind": event["kind"],  # BUG-1: lets the UI
                            "request_id": note_reply_identity["request_id"],
                            "session_id": session_id,
                        }
                    )  # tell a save-ack from
                    # BUG-2: the log changed, so every client's reduced view
                    # is stale -- rebroadcast it (same payload as notes_read).
                    await self._broadcast_notes_state(store, session_dir, session_id)
                    # F5: a note edited AFTER the meeting ended must refresh
                    # the dated projection (stop already ran for that session).
                    if self.session_id is None:
                        notes_export.project_session_notes(session_dir)
            except (
                NoteStoreError,
                NoteValidationError,
                OSError,
                ValueError,
                session_lifecycle.SessionPurged,
                session_lifecycle.SessionWorkBusy,
                SessionDirError,
            ) as e:
                await self.broadcast(error_message("note_rejected", str(e), **note_reply_identity))

        elif cmd in ("claims_extract", "claims_read", "claims_verify"):
            # P2: cited claims (sidecar/citations.py). Extraction is
            # deterministic and model-free, so there is nothing to persist --
            # `claims_read` re-derives the same set from the session's own
            # utterance manifest, which stays the authority. `claims_verify`
            # is the door the LLM-authored path comes in by: it takes a
            # candidate set and answers whether its citations hold up.
            try:
                raw_claims = data.get("claims")
                duration = data.get("recording_duration")
                duration = None if duration is None else float(duration)
                cap = int(data.get("max_candidates", citations.MAX_CANDIDATES))

                if cmd == "claims_verify" and isinstance(raw_claims, list):
                    # Checking a supplied set touches no file, so no directory
                    # is resolved -- and none is invented either.
                    session_dir = None
                    claims = [_claim_from_dict(item) for item in raw_claims]
                else:
                    session_dir = self._contained_session_dir(data.get("session_dir"))
                    claims = citations.extract_candidates(
                        _read_utterances(session_dir), max_candidates=cap
                    )

                if cmd == "claims_extract":
                    await self.broadcast(
                        {
                            "type": "claims_candidates",
                            "session_dir": session_dir,
                            "schema": citations.EVIDENCE_SCHEMA_VERSION,
                            "claims": [claim.to_dict() for claim in claims],
                            "max_candidates": cap,
                            # P2.003: say when the bound actually bit, so a caller
                            # knows the queue is a prefix rather than the whole
                            # meeting.
                            "at_candidate_cap": len(claims) >= cap,
                        }
                    )
                else:
                    verified = citations.verify_all(claims, recording_duration=duration)
                    await self.broadcast(
                        {
                            "type": (
                                "claims_state"
                                if cmd == "claims_read"
                                else "claims_verified"
                            ),
                            "cmd": cmd,
                            "session_dir": session_dir,
                            "schema": citations.EVIDENCE_SCHEMA_VERSION,
                            "claims": _claims_payload(verified),
                            # P2.008: the export gate is computed HERE, from the
                            # verdicts just produced, so no caller can export a
                            # claim by asserting it is verified.
                            "exportable": [
                                claim.claim_id
                                for claim in citations.exportable(verified)
                            ],
                            "summary": citations.render_summary(verified),
                        }
                    )
            except (
                CitationError,
                SessionDirError,
                OSError,
                ValueError,
                TypeError,
            ) as e:
                await self.broadcast(error_message("claims_rejected", str(e), cmd=cmd))

        elif cmd in ("ledger_event", "ledger_read"):
            # P3: the decision ledger (sidecar/decision_ledger.py). Same shape
            # as note_event/notes_read -- an append-only JSONL beside
            # notes.jsonl, state reduced from the log -- because it is the same
            # store, subclassed. Every validation (legal transitions, approval
            # identity, provenance, explicit nulls) happens inside
            # decision_ledger.new_event; this branch adds none and relaxes none.
            try:
                session_dir = self._contained_session_dir(data.get("session_dir"))
                store = DecisionLedgerStore(session_dir)
                if cmd == "ledger_read":
                    lock = getattr(self, "_ledger_state_lock", None)
                    if lock is None:
                        lock = self._ledger_state_lock = asyncio.Lock()
                    async with lock:
                        decisions = list((await asyncio.to_thread(store.state)).values())
                        await self.broadcast(
                            {
                                "type": "ledger_state",
                                "session_dir": session_dir,
                                "schema": decision_ledger.LEDGER_SCHEMA_VERSION,
                                "decisions": [d.to_dict() for d in decisions],
                                # P3.006: confirmed-only views, computed by the module
                                # rather than by whatever screen renders them.
                                "open_actions": [
                                    d.decision_id
                                    for d in decision_ledger.open_actions(decisions)
                                ],
                                "carry_forward": [
                                    d.decision_id
                                    for d in decision_ledger.carry_forward(
                                        decisions,
                                        current_session_id=data.get("current_session_id"),
                                    )
                                ],
                                "metrics": decision_ledger.metrics(decisions),
                                "markdown": decision_ledger.render_ledger_markdown(
                                    decisions
                                ),
                            }
                        )
                else:
                    payload = data.get("payload") or {}
                    if not isinstance(payload, dict):
                        raise LedgerValidationError(
                            "a ledger event payload must be an object"
                        )
                    event = decision_ledger.new_event(
                        str(data.get("kind") or ""),
                        **{str(k): v for k, v in payload.items()},
                    )
                    session_id = os.path.basename(os.path.normpath(session_dir))

                    def append_decision():
                        with session_lifecycle.artifact_producer(session_id):
                            store.append(event)

                    await asyncio.to_thread(append_decision)
                    await self.broadcast(
                        {
                            "type": "ack",
                            "cmd": "ledger_event",
                            "event_id": event["event_id"],
                            "decision_id": event.get("decision_id"),
                        }
                    )
            except (
                LedgerValidationError,
                NoteStoreError,
                SessionDirError,
                OSError,
                ValueError,
                TypeError,
                session_lifecycle.SessionPurged,
                session_lifecycle.SessionWorkBusy,
            ) as e:
                await self.broadcast(error_message("ledger_rejected", str(e), cmd=cmd))

        elif cmd == "open_items_export":
            # F3(d): Excel deliverable.
            #
            # 2026-08-06 (owner): the live review panel left the HUD, so
            # nothing in the product confirms items any more and the original
            # gate ("candidates NEVER export") would have made this deliverable
            # unreachable. The honesty it protected has not been dropped -- it
            # MOVED, from a UI gate into the document. Unreviewed rows still
            # export, and each one says so in its own Notes cell.
            #
            # That is a better fit for how the work actually happens: the PM
            # edits the tracker in Excel, which is their tool, rather than
            # confirming rows one at a time in a HUD panel while people are
            # talking. What must never happen is a machine guess PRESENTED as
            # something the room agreed -- and a row that labels itself a draft
            # is not doing that.
            #
            # 2026-08-06 (second correction): this branch used to BE the
            # producer -- it selected the rows, resolved the folder, named the
            # file and recorded the manifest entry, all inline. That made the
            # deliverable's existence conditional on a screen, and when the
            # screen went the deliverable went with it, silently. The
            # Production and explicit export now share the same prepared ->
            # computed -> committed transaction.  The complete operation runs
            # off the event loop: XLSX/Korean rendering can take seconds or
            # minutes, but it holds no purge lease and cannot stall WebSocket
            # receive/heartbeat processing.
            try:
                import post_job_runner

                session_dir = self._contained_session_dir(data.get("session_dir"))
                result = await asyncio.to_thread(
                    post_job_runner.run_open_items_manual_export,
                    session_dir,
                    title=str(data.get("title") or ""),
                )
                if result["status"] != "complete":
                    raise ValueError("no open items were found in this meeting")

                await self.broadcast(
                    {
                        "type": "open_items_exported",
                        "session_dir": session_dir,
                        "path": result["path"],
                        "rows": result["rows"],
                    }
                )
            except export_policy.ExportRefused as refusal:
                # Its own reply code, not `open_items_rejected`: this one is
                # about WHERE, and the user can fix it. Carries the same
                # fields the `export_authorize` branch reports, so one
                # frontend handler covers both.
                decision = refusal.decision
                await self.broadcast(
                    error_message(
                        "export_refused",
                        decision.warning if decision else str(refusal),
                        cmd=cmd,
                        outcome=(decision.outcome if decision else None),
                        destination_class=(
                            decision.destination.destination_class if decision else None
                        ),
                    )
                )
            except (
                NoteStoreError,
                SessionDirError,
                OSError,
                ValueError,
                TypeError,
                post_job_runner.OpenItemsSourceChanged,
                post_job_runner.OpenItemsNotEligible,
                post_job_runner.OpenItemsRetryable,
                post_job_runner.OpenItemsPublicationCorrupt,
                session_lifecycle.SessionPurged,
                session_lifecycle.SessionWorkBusy,
            ) as e:
                await self.broadcast(
                    error_message("open_items_rejected", str(e), cmd=cmd)
                )

        elif cmd == "export_authorize":
            # MX.003c -- classify + audit an export destination BEFORE the
            # Tauri (Rust) side writes a single byte. `export_policy.py`'s own
            # docstring named exactly this call as the missing wiring step.
            #
            # This gates the DESTINATION axis (unknown/cloud/network/
            # removable): unknown is refused outright, the other risky
            # classes are refused for now too (no confirm-anyway UI exists
            # yet -- `outcome` is still reported on refusal so a future UI
            # can offer one without a wire change).
            #
            # 2026-08-06 audit (S-1b): `capability_granted` used to be
            # hardcoded True, with a comment explaining that the `export`
            # session-consent capability had zero production call sites and
            # gating on it would refuse every export. That is no longer true.
            # The consent axis now comes from the session's own record
            # (session_context.load/grant), and this command -- the owner
            # picking a destination and pressing Export -- is what supplies
            # the answer when nobody has answered yet. The difference from a
            # hardcoded True is not cosmetic: the grant is durable, dated and
            # attributed, and a session whose record says NO can now actually
            # refuse an export, which was impossible while this was a literal.
            try:
                # `export_policy` is imported at MODULE level, deliberately: a
                # function-local `import export_policy` here would make the
                # name local to the whole of handle_command and leave the
                # open_items branch's `except export_policy.ExportRefused`
                # raising UnboundLocalError while handling an unrelated error.
                path = str(data.get("path") or "")
                artifact = str(data.get("artifact") or "").strip()
                if not artifact:
                    raise ValueError("export_authorize requires 'artifact'")
                session_id = str(data.get("session_id") or export_policy.SESSION_NONE)
                actor = str(data.get("actor") or "owner")
                session_dir = session_purge.session_dir_for(session_id)
                if session_dir is not None:
                    context = session_context.grant_if_undecided(
                        session_dir, "export",
                        source=f"the owner ran an export of {artifact!r} from the app",
                    )
                elif session_id == export_policy.SESSION_NONE:
                    # A diagnostics bundle: genuinely belongs to no meeting, so
                    # there is no record to consult and nowhere to write one.
                    # The command itself is the whole of the consent, stated
                    # here rather than implied by a literal.
                    context = session_context.new_context()
                    context["consent"]["export"] = True
                    context["consent_sources"]["export"] = (
                        f"the owner ran an export of {artifact!r} that belongs "
                        f"to no meeting"
                    )
                else:
                    # A session id was NAMED and did not resolve. Fabricating a
                    # grant here made an unresolvable id the way to sidestep the
                    # consent axis: name a meeting that has been purged, or
                    # simply misspell one, and a record could no longer refuse
                    # anything. So the consent is simply absent — an
                    # all-denied context — which `evaluate_export` refuses.
                    #
                    # Deliberately a refusal rather than a raise: this way the
                    # attempt is CLASSIFIED and lands in the audit like every
                    # other refusal, and "did anything try?" stays answerable.
                    context = session_context.new_context()
                audit = export_policy.ExportAudit(
                    export_policy.default_audit_directory()
                )
                entry = export_policy.authorize_export(
                    path,
                    audit=audit,
                    actor=actor,
                    session_id=session_id,
                    artifact=artifact,
                    at=time.time(),
                    context=context,
                    destination_acknowledged=bool(data.get("destination_acknowledged")),
                )
                await self.broadcast(
                    {
                        "type": "export_authorized",
                        "path": path,
                        "destination_class": entry.destination_class,
                    }
                )
            except export_policy.ExportRefused as e:
                decision = e.decision
                await self.broadcast(
                    error_message(
                        "export_refused",
                        decision.warning if decision else str(e),
                        cmd=cmd,
                        outcome=(decision.outcome if decision else None),
                        destination_class=(
                            decision.destination.destination_class if decision else None
                        ),
                    )
                )
            except (export_policy.AuditRejected, ValueError, TypeError) as e:
                await self.broadcast(error_message("export_refused", str(e), cmd=cmd))

        elif cmd in (
            "knowledge_import",
            "knowledge_list",
            "knowledge_delete",
            "knowledge_project_update",
            "knowledge_health",
            "knowledge_resolve",
        ):
            # Local knowledge-base commands.  Import/extraction is the only
            # potentially expensive branch and runs off the event loop. It
            # refuses while capture is active rather than competing with live
            # ASR. Health is read-only but hashes every managed source, so that
            # scan is also deferred for the complete capture lifecycle.
            correlation: dict[str, str] = {}
            try:
                if cmd == "knowledge_resolve":
                    correlation = {
                        "request_id": _mutation_request_id(data, cmd),
                        "client_session_id": _mutation_request_id(
                            {"request_id": data.get("client_session_id")},
                            "knowledge_resolve client_session",
                        ),
                    }
                    data = {**data, **correlation}
                store = self._open_knowledge_base()
                if cmd == "knowledge_import":
                    payload = await self._run_knowledge_mutation(
                        self._knowledge_import, store, data
                    )
                elif cmd == "knowledge_list":
                    payload = await self._run_knowledge_list(store, data)
                elif cmd == "knowledge_delete":
                    payload = await self._run_knowledge_mutation(
                        self._knowledge_delete, store, data
                    )
                elif cmd == "knowledge_project_update":
                    payload = await self._run_knowledge_mutation(
                        self._knowledge_project_update, store, data
                    )
                elif cmd == "knowledge_resolve":
                    payload = await self._run_knowledge_resolve(store, data)
                else:
                    payload = await self._run_knowledge_health(store)
                await self.broadcast(payload)
            except ChatDeferred as e:
                if cmd in ("knowledge_list", "knowledge_health"):
                    # Passive Settings/AI refreshes are intentionally retired
                    # when Record wins. The panels refresh after Stop; showing
                    # a red error for an expected preemption would be false.
                    return
                await self.broadcast(
                    error_message(
                        "knowledge_rejected",
                        f"deferred: {e}",
                        cmd=cmd,
                        deferred=True,
                        **correlation,
                    )
                )
            except (KnowledgeBaseError, OSError, ValueError, TypeError) as e:
                await self.broadcast(
                    error_message(
                        "knowledge_rejected", str(e), cmd=cmd, **correlation
                    )
                )

        elif cmd in (
            "search_query",
            "search_reindex",
            "search_delete",
            "search_destroy",
        ):
            # P4: the token-digest catalog (sidecar/search_index.py). The
            # catalog holds no meeting text, so a hit is a pointer the caller
            # resolves against the session folder; that is why this branch
            # returns doc ids and never a snippet.
            try:
                with self._open_search_index() as index:
                    if cmd == "search_reindex":
                        payload = self._reindex(index, data)
                    elif cmd == "search_delete":
                        payload = self._search_delete(index, data)
                    elif cmd == "search_destroy":
                        payload = self._search_destroy(index)
                    else:
                        payload = self._search(index, data)
                await self.broadcast(payload)
            except (
                SearchIndexError,
                SearchScopeError,
                SessionDirError,
                sqlite3.Error,
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
            ) as e:
                await self.broadcast(error_message("search_rejected", str(e), cmd=cmd))

        elif cmd == "chat_cancel":
            try:
                request_id = _chat_request_id(data)
                cancelled = self._cancel_chat_request(request_id)
                await self.broadcast(
                    {
                        "type": "ack",
                        "cmd": "chat_cancel",
                        "request_id": request_id,
                        "cancelled": cancelled,
                    }
                )
            except (ValueError, TypeError) as e:
                await self.broadcast(
                    error_message(
                        "chat_rejected",
                        str(e),
                        cmd=cmd,
                        request_id=str(data.get("request_id") or ""),
                    )
                )

        elif cmd == "chat_ask":
            # P5: cited chat (sidecar/cited_chat.py). Read-only by
            # construction: `answer_question` is handed a question, a scope, a
            # ReadOnlyView and a model callable, and nothing writable -- no
            # store, no ledger, no session directory, no tool registry. This
            # branch does not widen the scope it was given, does not retry
            # wider when the answer is an abstention, and does not unwrap the
            # abstention into a bare answer.
            request_id = str(data.get("request_id") or "")
            try:
                request_id = _chat_request_id(data)
                # Stages name completed/entered local work, not decorative
                # timers. The worker thread publishes later stages through the
                # captured event loop so progress never blocks recording/control
                # traffic on this WebSocket.
                loop = asyncio.get_running_loop()

                def progress(stage: str) -> None:
                    payload = {
                        "type": "chat_progress",
                        "request_id": request_id,
                        "stage": stage,
                    }

                    def schedule() -> None:
                        asyncio.create_task(self.broadcast(payload))

                    try:
                        loop.call_soon_threadsafe(schedule)
                    except RuntimeError:
                        pass

                await self.broadcast(
                    {
                        "type": "chat_progress",
                        "request_id": request_id,
                        "stage": "searching",
                    }
                )
                scope, answer, recap = await asyncio.to_thread(
                    self._chat_ask_work, data, request_id, progress
                )
                terminal_payload = {
                        "type": "chat_answer",
                        "request_id": request_id,
                        "scope": {
                            **({"all_meetings": True} if scope.all_meetings else {}),
                            "session_ids": list(scope.session_ids),
                            "project_id": scope.project_id,
                            "label": scope.label,
                            **(
                                {
                                    "knowledge_project_ids": list(
                                        scope.knowledge_project_ids
                                    )
                                }
                                if scope.knowledge_project_ids
                                else {}
                            ),
                            **(
                                {"source_ids": list(scope.source_ids)}
                                if scope.source_ids
                                else {}
                            ),
                        },
                        "answer": answer.to_dict(),
                        "markdown": cited_chat.render_answer(answer),
                        "recap": recap,
                    }
                # `broadcast()` must stay non-raising for capture-critical
                # producers, so it rejects malformed messages internally.
                # Chat is request/terminal, however: a silently rejected
                # answer leaves the HUD pending until its 240-second timeout.
                # Preflight the exact payload here so protocol/size/numeric
                # failures enter the caught chat_rejected path instead.
                generated_protocol.encode_broadcast_message(terminal_payload)
                await self.broadcast(terminal_payload)
            except ChatDeferred as e:
                # P5.006: a deferral is not a failure of the question, so it
                # carries its own flag -- the UI retries after the live turn
                # instead of telling the user their question was rejected.
                # Log only the bounded reason/request id (never the question
                # or evidence) so an idle false-defer can be diagnosed without
                # exposing meeting content.
                print(f"[chat] deferred request={request_id} reason={e}")
                await self.broadcast(
                    error_message(
                        "chat_rejected",
                        f"deferred: {e}",
                        cmd=cmd,
                        deferred=True,
                        request_id=request_id,
                    )
                )
            except (
                ChatError,
                CitationError,
                KnowledgeBaseError,
                SessionDirError,
                OSError,
                ValueError,
                TypeError,
                # AU-24/red-team 2026-08-24: _chat_corpus's
                # meeting_memory.query() call can raise this on a
                # schema-version mismatch; its own docstring only
                # promised "caught by post_job_runner's best-effort
                # except Exception", which this call site is not --
                # without this, the exception propagates out of the
                # fire-and-forget chat_ask task (_dispatch_optional_
                # command) and is only printed server-side, leaving the
                # client with no chat_answer/chat_rejected at all until
                # its own 240s timeout. Currently unreachable on real
                # data (see CONTRACTS.md's AU-04 entry: scope.project_id
                # is never set today), but must fail the same clean way
                # as every other chat error the moment that changes.
                meeting_memory.MeetingMemoryError,
            ) as e:
                await self.broadcast(
                    error_message(
                        "chat_rejected",
                        str(e),
                        cmd=cmd,
                        request_id=request_id,
                    )
                )

        elif cmd in ("change_review_scan", "change_review_confirm"):
            # P6: change review (sidecar/change_review.py). Scanning proposes;
            # only a named human confirming produces an amendment, and even
            # then the prior record is untouched -- the amendment is an
            # append-only event and project_items is its reducer.
            try:
                session_dir = self._contained_session_dir(data.get("session_dir"))
                store = ChangeAmendmentStore(session_dir)
                if cmd == "change_review_scan":
                    await self.broadcast(self._change_scan(store, data))
                else:
                    session_id = os.path.basename(os.path.normpath(session_dir))
                    with session_lifecycle.artifact_producer(session_id):
                        payload = self._change_confirm(store, data)
                    await self.broadcast(payload)
            except (
                ChangeReviewError,
                CitationError,
                NoteStoreError,
                SessionDirError,
                OSError,
                ValueError,
                TypeError,
                session_lifecycle.SessionPurged,
                session_lifecycle.SessionWorkBusy,
            ) as e:
                await self.broadcast(
                    error_message("change_review_rejected", str(e), cmd=cmd)
                )

        elif cmd == "minutes_request_status":
            session_id = data.get("session_id")
            request_id = data.get("request_id")
            valid_request = (
                isinstance(request_id, str) and 0 < len(request_id) <= 128
                and all(33 <= ord(char) <= 126 for char in request_id)
            )
            try:
                if not valid_request or not isinstance(session_id, str) or not session_id:
                    raise ValueError("bounded status correlation required")

                def read_status():
                    if session_lifecycle.is_tombstoned(session_id):
                        raise ValueError("session unavailable")
                    directory = self._contained_session_dir(
                        os.path.join(_main._sessions_base(), session_id)
                    )
                    with session_lifecycle.exclusive_operation(session_id, "post-job-session-state"):
                        with open(os.path.join(directory, "session.json"), encoding="utf-8") as handle:
                            state = json.load(handle)
                        if state.get("session_id") != session_id:
                            raise ValueError("session identity changed")
                    return dict(
                        schema="malbit.minutes-request-status.v1", session_id=session_id,
                        phase="not_renewable", owner_request_id=None,
                        prior_request_id=None, pending_sha256=None,
                    )

                status = await asyncio.to_thread(read_status)
                await self._send_storage_reply(requester, dict(
                    type=cmd, session_id=session_id, request_id=request_id, status=status,
                ))
            except (SessionDirError, OSError, ValueError, TypeError, session_lifecycle.SessionWorkBusy):
                await self._send_storage_reply(requester, error_message(
                    "minutes_request_status_rejected", "Minutes request status is unavailable.",
                    cmd=cmd, request_id=request_id if valid_request else None,
                    session_id=session_id if isinstance(session_id, str) else None,
                ))

        elif cmd == "post_job_retry":
            # END_OF_MEETING_UX §8.1: the wrap-up's [Retry] button on a
            # failed job card. Only a job actually sitting in "failed" may
            # be re-armed -- a mismatched session/kind, or a kind that is
            # deferred/complete/running, is rejected rather than silently
            # no-op'd, so a stale or double-clicked Retry never masquerades
            # as having done something. Re-arming just flips post_jobs[kind]
            # back to "deferred"; the existing 5-15s poll loop picks it up.
            session_id = data.get("session_id")
            kind = data.get("kind")
            try:
                request_id = _mutation_request_id(data, cmd)
                if not isinstance(session_id, str) or not session_id:
                    raise _main.SessionPersistenceError(
                        "post-job retry session is invalid"
                    )
                if await asyncio.to_thread(session_lifecycle.is_tombstoned, session_id):
                    raise _main.SessionPersistenceError(
                        "post-job retry session was purged"
                    )
                with session_lifecycle.artifact_producer(session_id):
                    directory = self._contained_session_dir(
                        os.path.join(_main._sessions_base(), session_id)
                    )
                    from summary_recovery import recovery_supported
                    recovery = data.get("intent") == "recover_summary"
                    def require_summary_recovery_idle():
                        if not recovery_supported():
                            raise _main.SessionPersistenceError("summary recovery is unavailable on this platform")
                        teardown = getattr(self, "_stop_teardown_task", None)
                        if (kind != "summary" or self._capture_blocks_optional_mutation()
                                or (teardown is not None and not teardown.done())):
                            raise _main.SessionPersistenceError("summary recovery requires idle sealed recording")
                    if recovery:
                        require_summary_recovery_idle()
                        self._write_post_job_state(directory, "summary", "deferred", None,
                            summary_recovery_request_id=request_id, expected_session_id=session_id)
                    create = data.get("intent") == "create"
                    if recovery:
                        pass
                    elif create and kind=="minutes":
                        self._write_explicit_minutes_request(directory,expected_session_id=session_id,
                                                             owner_request_id=request_id)
                    elif create:
                        self._write_post_job_state(directory, kind, "deferred", None,
                            user_request_id=request_id, expected_session_id=session_id)
                    else:
                        recovery_retry = False
                        if kind == "summary" and recovery_supported():
                            from summary_recovery import read_member
                            recovery_retry = "summary_recovery" in json.loads(read_member(directory, "session.json", 1024**2))
                        if recovery_retry:
                            require_summary_recovery_idle()
                        self._write_post_job_state(directory, kind, "deferred", None,
                            require_failed=True, expected_session_id=session_id,
                            summary_recovery_request_id=request_id if recovery_retry else None)
                    self._broadcast_post_job_update(session_id, kind, "queued")
                await self.broadcast(
                    {
                        "type": "ack",
                        "cmd": "post_job_retry",
                        "request_id": request_id,
                        "session_id": session_id,
                        "kind": kind,
                    }
                )
            except (
                SessionDirError,
                _main.SessionPersistenceError,
                session_lifecycle.SessionPurged,
                session_lifecycle.SessionWorkBusy,
                OSError,
                ValueError,
                TypeError,
                json.JSONDecodeError,
            ) as e:
                await self.broadcast(
                    error_message(
                        "post_job_retry_rejected",
                        str(e),
                        cmd=cmd,
                        request_id=(
                            data.get("request_id")
                            if isinstance(data.get("request_id"), str)
                            else None
                        ),
                        session_id=session_id,
                        kind=kind,
                    )
                )

    # ----------------------------------------------------------------------
    # P1-P6 shared path containment.
    # ----------------------------------------------------------------------

    async def _save_recovery_transcript(self, data: dict, requester) -> None:
        # The authenticated transport latches this role before UI dispatch.
        # In-process, helper and unclassified calls may never write or broadcast.
        if (
            sys.platform != "win32" or requester is None
            or getattr(self, "_connection_roles", {}).get(requester) != ConnectionRole.UI
        ):
            return

        import session_recovery

        request_id = None
        try:
            if data.get("request_id") is None:
                raise ValueError("request ID required")
            request_id = _mutation_request_id(data, "save_recovery_transcript")
            fields = ("rangeKey", "audioSha256", "text")
            if "review" in data:
                fields += ("review",)
            if set(data) != {"type", "request_id", "session_id", *fields}:
                raise ValueError("unexpected recovery transcript fields")
            session_id = data["session_id"]
            if (
                not isinstance(session_id, str)
                or len(session_id) != 36
                or str(uuid.UUID(session_id)) != session_id
                or self._is_recording_session(session_id)
            ):
                raise ValueError("unavailable recovery session")
            draft = {field: data[field] for field in fields}
            expected = session_recovery._recovery_annotation_draft(draft)
            text = draft["text"]
            if len(text) > 4096 or len(text.encode("utf-8")) > 4096:
                raise ValueError("invalid recovery transcript")
            directory = self._terminal_delivery_session_dir(session_id)
            saved = await asyncio.to_thread(
                session_recovery.save_recovery_transcript, directory, session_id, draft
            )
            if type(saved) is not dict or saved != expected:
                raise ValueError("recovery transcript receipt identity changed")
            reply = {
                "type": "ack", "cmd": "save_recovery_transcript",
                "request_id": request_id, "session_id": session_id,
                **{field: saved[field] for field in fields},
            }
        except (
            OSError, ValueError, TypeError, KeyError,
            session_recovery.SessionPersistenceError,
            session_lifecycle.SessionPurged, session_lifecycle.SessionWorkBusy,
        ):
            reply = error_message(
                "correction_rejected", "Recovery transcript could not be saved.",
                cmd="save_recovery_transcript", request_id=request_id,
            )
        await self._send_storage_reply(requester, reply)

    def _contained_session_dir(self, requested: str | None) -> str:
        """Confine a client-supplied session directory to the recordings area.

        Same containment as `correction` above and for the same reason: this
        path can be entirely client-supplied over a localhost WebSocket, and
        an unconfined one would let any local process read or write any
        directory on disk. Realpath first, so `..` and a symlink pointing out
        of the area are both resolved BEFORE the prefix test rather than
        after.

        Every command that accepts a directory goes through this one function.
        A second copy of the rule is a second place for it to drift.
        """
        session_dir = requested or _main._RECORDER.dir or _main._RECORDER.last_dir
        if not session_dir:
            raise SessionDirError("no session_dir given and no recent session")
        target = os.path.realpath(session_dir)
        bases = [
            os.path.realpath(_main._recordings_base()),
            os.path.realpath(_main._sessions_base()),
        ]
        if not any(target == b or target.startswith(b + os.sep) for b in bases):
            raise SessionDirError("session_dir is outside the recordings area")
        return target

    async def _broadcast_notes_state(self, store, session_dir, session_id):
        # Independent client commands may overlap their worker reads. Hold the
        # publication lane through broadcast so an old snapshot cannot replace
        # a newer one on every connected editor. This lock never blocks capture.
        lock = getattr(self, "_notes_state_lock", None)
        if lock is None:
            lock = self._notes_state_lock = asyncio.Lock()
        async with lock:
            state = await asyncio.to_thread(store.state)
            await self.broadcast({
                "type": "notes_state",
                "session_dir": session_dir,
                "session_id": session_id,
                "notes": [note.to_dict() for note in state.values()],
            })

    def _resolve_notes_dir(self, requested: str | None) -> str:
        """P1's view of the shared containment, raising the notes error type.

        Kept as its own name so the notes branch keeps answering
        `note_rejected` with a NoteStoreError message; the rule itself lives
        in `_contained_session_dir` and is shared with P2-P6.
        """
        try:
            return self._contained_session_dir(requested)
        except SessionDirError as exc:
            raise NoteStoreError(str(exc)) from exc

    def _contained_session_dirs(self, requested) -> list[str]:
        """Confine a LIST of client-supplied directories, order preserved."""
        if requested is None:
            return []
        if not isinstance(requested, list):
            raise SessionDirError("session_dirs must be a list of directories")
        seen: set[str] = set()
        out: list[str] = []
        for entry in requested:
            resolved = self._contained_session_dir(str(entry))
            if resolved not in seen:
                seen.add(resolved)
                out.append(resolved)
        return out

    def _session_dirs_for_id(self, session_id: str) -> list[str]:
        """Resolve a session ID to its folder(s) under the recordings bases.

        The id must be a bare folder name: accepting a path here would make
        "scope" and "which directory do I read" two different questions, and
        the answer to the second one would come from the wire. It still goes
        through the containment check afterwards, because the bases can move.
        """
        name = str(session_id or "").strip()
        if not name or name in (".", "..") or os.path.basename(name) != name:
            raise SessionDirError(f"{session_id!r} is not a session id")
        out: list[str] = []
        for base in (_main._recordings_base(), _main._sessions_base()):
            candidate = os.path.join(base, name)
            # A session id names a real server-owned folder, never an alias.
            # Following a directory symlink would let an apparently unique id
            # rewrite another session (or depend on a target outside the root).
            if os.path.isdir(candidate) and not os.path.islink(candidate):
                resolved = self._contained_session_dir(candidate)
                if resolved not in out:
                    out.append(resolved)
        return out

    def _terminal_delivery_session_dir(self, session_id: object) -> str:
        """Resolve terminal replay only inside the authoritative v2/v3 root."""
        if not isinstance(session_id, str):
            raise SessionDirError("terminal delivery session id must be text")
        # Enforce the outbox's field-local identity bound before strip(), path
        # construction, or any filesystem probe. The websocket frame budget is
        # intentionally much larger than this single public identifier.
        if len(session_id) > terminal_delivery.MAX_SESSION_ID_BYTES:
            raise SessionDirError("terminal delivery session id is too long")
        try:
            session_id_bytes = len(session_id.encode("utf-8"))
        except UnicodeEncodeError as exc:
            raise SessionDirError("terminal delivery session id is invalid") from exc
        if session_id_bytes > terminal_delivery.MAX_SESSION_ID_BYTES:
            raise SessionDirError("terminal delivery session id is too long")
        name = session_id.strip()
        if (
            name != session_id
            or not name
            or name in (".", "..")
            or os.path.basename(name) != name
        ):
            raise SessionDirError(f"{session_id!r} is not a session id")
        candidate = os.path.join(_main._sessions_base(), name)
        if not os.path.isdir(candidate) or os.path.islink(candidate):
            raise SessionDirError("terminal delivery session does not exist")
        resolved = self._contained_session_dir(candidate)
        if os.path.basename(os.path.normpath(resolved)) != name:
            raise SessionDirError("terminal delivery session identity conflicts")
        return resolved

    async def _send_next_terminal_delivery(self, websocket, session_id: str) -> None:
        """Send exactly one pending row to its requesting UI connection."""
        try:
            directory = self._terminal_delivery_session_dir(session_id)
            database = os.path.join(directory, terminal_delivery.DB_NAME)
            if os.path.lexists(database):
                if os.path.islink(database) or not os.path.isfile(database):
                    raise terminal_delivery.TerminalDeliveryError(
                        "terminal delivery database is unsafe"
                    )
                rows = await asyncio.to_thread(
                    terminal_delivery.pending_verified_translations,
                    directory,
                    session_id=session_id,
                    limit=1,
                )
            else:
                rows = []
            if rows:
                row = rows[0]
                payload = terminal_delivery.validate_translation_payload(
                    row["payload"], expected_session_id=session_id
                )
                message = {
                    **payload,
                    "delivery_uid": row["uid"],
                    "result_bundle_sha256": row["result_bundle_sha256"],
                    "manifest_sha256": row["manifest_sha256"],
                    "payload_sha256": row["payload_sha256"],
                }
            else:
                message = {
                    "type": "terminal_delivery_idle",
                    "session_id": session_id,
                }
        except (
            OSError,
            SessionDirError,
            terminal_delivery.TerminalDeliveryError,
        ):
            message = error_message(
                "final_result_persistence_failed",
                "committed translation replay is unavailable",
                session_id=session_id,
            )
        timeout = WS_SEND_TIMEOUT_SECONDS
        await asyncio.wait_for(
            websocket.send(generated_protocol.encode_ui_event(message)),
            timeout=timeout,
        )

    async def _handle_terminal_delivery_command(self, websocket, data: dict) -> None:
        """Page or ACK renderer delivery without broadcasting client state."""
        session_id = data.get("session_id")
        try:
            directory = self._terminal_delivery_session_dir(session_id)
            command = generated_protocol.control_message_type(data)
            if command == "terminal_delivery_pending":
                await self._send_next_terminal_delivery(websocket, session_id)
                return
            if command != "terminal_delivery_ack":
                return
            acknowledged = await asyncio.to_thread(
                terminal_delivery.acknowledge_translation,
                directory,
                session_id=session_id,
                uid=data.get("delivery_uid"),
                result_bundle_sha256=data.get("result_bundle_sha256"),
                manifest_sha256=data.get("manifest_sha256"),
                payload_sha256=data.get("payload_sha256"),
            )
            if not acknowledged:
                raise terminal_delivery.TerminalDeliveryError(
                    "terminal delivery acknowledgement is unknown"
                )
            # One ACK advances exactly one row. Sending the next row directly
            # makes the chain finite and avoids a client-side cursor whose
            # 64-bit SQLite ordinal JavaScript could round.
            await self._send_next_terminal_delivery(websocket, session_id)
        except (
            OSError,
            SessionDirError,
            generated_protocol.ProtocolSurfaceError,
            terminal_delivery.TerminalDeliveryError,
        ):
            message = error_message(
                "final_result_persistence_failed",
                "committed translation delivery could not be acknowledged",
                session_id=(session_id if isinstance(session_id, str) else None),
            )
            timeout = WS_SEND_TIMEOUT_SECONDS
            await asyncio.wait_for(
                websocket.send(generated_protocol.encode_ui_event(message)),
                timeout=timeout,
            )

    def _requested_session_dir(self, data: dict) -> str | None:
        """2026-08-06 audit (E-10): which session a command was aimed at.

        Two ways to say it, one place that decides. `session_dir` is a path
        (still confined downstream, by `_contained_session_dir`); `session_id`
        is a bare folder name resolved against the sidecar's own bases, which
        is what the HUD actually knows after Stop and is the safer of the two
        because there is no path on the wire to escape with.

        Returns None when neither was given, leaving the caller's own
        "most-recent session" fallback in charge. But a session that was NAMED
        and does not resolve raises: quietly falling back would file the
        result against a different meeting than the one the user was looking
        at, which is worse than failing.
        """
        requested = data.get("session_dir")
        if requested:
            return str(requested)
        session_id = data.get("session_id")
        if not session_id:
            return None
        dirs = self._session_dirs_for_id(session_id)
        if not dirs:
            raise SessionDirError(f"no session folder for {session_id!r}")
        return dirs[0]

    def _all_session_dirs(self) -> list[str]:
        """Every session folder that has a transcript manifest.

        Enumerated from the SAME bases the containment check uses, so a
        rebuild can never reach a directory a per-session command could not.
        """
        out: list[str] = []
        for base in (_main._recordings_base(), _main._sessions_base()):
            real = os.path.realpath(base)
            if not os.path.isdir(real):
                continue
            for name in sorted(os.listdir(real)):
                path = os.path.join(real, name)
                if path in out or not os.path.isdir(path):
                    continue
                if os.path.isfile(os.path.join(path, UTTERANCE_MANIFEST)) or os.path.isfile(
                    os.path.join(path, "transcript.txt")
                ):
                    out.append(path)
        return out

    # ----------------------------------------------------------------------
    # Local document knowledge base.
    # ----------------------------------------------------------------------

    def _open_knowledge_base(self) -> KnowledgeBase:
        return KnowledgeBase(_knowledge_base_path())

    def _knowledge_capture_active(self) -> bool:
        """True from Start intent through Stop teardown, including silence.

        Scheduler/speech activity is a resource signal, not capture state: a
        quiet live meeting can have both values idle.  `session_id` closes the
        await-bound window after Start has minted the session but before a
        pipeline/helper reports recording.
        """
        try:
            if int(getattr(self, "_capture_start_pending", 0)) > 0:
                return True
            if getattr(self, "session_id", None) is not None:
                return True
            if bool(getattr(self, "_capture_only_active", False)):
                return True
            if bool(getattr(self, "_capture_only_channels", set())):
                return True
            for name in ("pipeline", "pipeline_system"):
                pipeline = getattr(self, name, None)
                if pipeline is None:
                    continue
                recording = getattr(pipeline, "recording", None)
                if recording is None:
                    return True
                if bool(recording):
                    return True
        except Exception as exc:
            raise ChatDeferred("live_state_unknown") from exc
        return False

    async def _capture_batching_preference(self, data: dict, requester=None) -> None:
        """Read back or durably acknowledge the next recorder's idle choice."""
        cmd = data["type"]
        request_id = None
        try:
            if data.get("request_id") is None:
                raise ValueError("capture batching request_id is required")
            request_id = _mutation_request_id(data, cmd)
            backend = capture_durability.resolve_capture_authority_backend()
            can_disable = backend is capture_durability.CaptureAuthorityBackend.SQLITE_HWM_V1
            enabled = config.capture_batching_enabled()
            if cmd == "set_capture_batching":
                if type(data.get("enabled")) is not bool:
                    raise ValueError("capture batching enabled must be a boolean")
                teardown = getattr(self, "_stop_teardown_task", None)
                if self._capture_blocks_optional_mutation() or (teardown is not None and not teardown.done()):
                    raise ValueError("Capture batching can be changed after the meeting finishes.")
                requested = data["enabled"]
                if not can_disable and not requested:
                    raise ValueError("This capture backend requires durability batching.")
                if can_disable:
                    # A disconnected requester cannot leave the persisted choice
                    # different from this process after a non-cancellable write.
                    write = asyncio.create_task(asyncio.to_thread(config.save_capture_batching, requested))
                    try:
                        await asyncio.shield(write)
                    except asyncio.CancelledError:
                        while not write.done():
                            try:
                                await asyncio.shield(write)
                            except asyncio.CancelledError:
                                pass
                        write.result()
                        raise
                    enabled = requested
            reply = {"type": "capture_batching", "request_id": request_id,
                     "enabled": enabled, "backend": backend.value,
                     "can_disable": can_disable, "applied": True}
        except (OSError, ValueError, TypeError, capture_durability.CaptureDurabilityValidationError) as exc:
            reply = error_message("capture_protocol_invalid_transition", str(exc),
                                  cmd=cmd, request_id=request_id)
        await self._send_storage_reply(requester, reply)

    def _capture_blocks_optional_mutation(self) -> bool:
        """Fail closed when live-capture state is active or unreadable.

        Settings controls are only one caller of these localhost commands, so
        disabling a button cannot be the safety boundary.  This helper keeps
        disk cleanup and engine-rewrite reloads out of the complete Start-to-
        Stop lifecycle even when a stale renderer sends a command directly.
        """
        try:
            return self._knowledge_capture_active()
        except ChatDeferred:
            return True

    def _require_idle_knowledge_mutation(self) -> None:
        """Destructive storage work (purge, compaction, retention) still waits
        for Stop. Knowledge-base writes, remembered corrections, speaker
        renames of other meetings, read-only knowledge work and chat run
        during a meeting."""
        if self._knowledge_capture_active():
            raise ChatDeferred("live_capture_active")

    def _is_recording_session(self, session_id) -> bool:
        """True for the session the live recorder owns (recording or sealing).

        Its files are off limits to edits; every other meeting stays editable
        during a recording."""
        return session_id is not None and session_id in {
            sid
            for sid in (
                getattr(self, "session_id", None),
                getattr(self, "_stopping_session", None),
            )
            if sid
        }

    def _chat_token_registry(self):
        lock = getattr(self, "_chat_token_lock", None)
        tokens = getattr(self, "_chat_cancel_tokens", None)
        if lock is None or tokens is None:
            with _CHAT_REGISTRY_INIT_LOCK:
                lock = getattr(self, "_chat_token_lock", None)
                tokens = getattr(self, "_chat_cancel_tokens", None)
                if lock is None or tokens is None:
                    lock = threading.Lock()
                    tokens = {}
                    self._chat_token_lock = lock
                    self._chat_cancel_tokens = tokens
        return lock, tokens

    def _cancel_chat_for_capture(self) -> None:
        """Cancel optional knowledge/storage mutations before capture proceeds."""
        lock, tokens = self._chat_token_registry()
        with lock:
            pending = tuple(tokens.values())
        for token in pending:
            # Chat and read-only knowledge work keep running through a
            # meeting; the arbiter already puts captions first.
            if not getattr(token, "survives_capture", False):
                token.cancel()

    async def _preempt_optional_work_for_capture(self) -> bool:
        """Give Record priority without trusting optional work to return.

        Called only after ``handle_command`` has exposed Start intent.  The
        token cancellation prevents any later KB publication, while the
        bounded drain lets already-committed atomic writes finish cleanly.
        """
        self._cancel_chat_for_capture()
        return await self._await_knowledge_mutations()

    def _register_optional_token(
        self, request_id: str, token: CancelToken, *, survives_capture: bool = False
    ) -> None:
        if survives_capture:
            token.survives_capture = True
        lock, tokens = self._chat_token_registry()
        with lock:
            previous = tokens.get(request_id)
            tokens[request_id] = token
        if previous is not None and previous is not token:
            previous.cancel()

    def _unregister_optional_token(self, request_id: str, token: CancelToken) -> None:
        lock, tokens = self._chat_token_registry()
        with lock:
            if tokens.get(request_id) is token:
                tokens.pop(request_id, None)

    def _cancel_chat_request(self, request_id: str) -> bool:
        lock, tokens = self._chat_token_registry()
        with lock:
            token = tokens.get(request_id)
        if token is None:
            return False
        token.cancel()
        return True

    async def _dispatch_optional_command(self, data: dict, requester=None) -> bool:
        """Keep one UI socket responsive to Start while optional work runs."""
        tasks = getattr(self, "_optional_command_tasks", None)
        if tasks is None:
            tasks = set()
            self._optional_command_tasks = tasks
        owner_key = 0 if requester is None else id(requester)
        by_owner = getattr(self, "_optional_command_tasks_by_owner", None)
        if by_owner is None:
            by_owner = self._optional_command_tasks_by_owner = {}
        owner_row = by_owner.get(owner_key)
        if owner_row is not None and owner_row["owner"] is not requester:
            raise ValueError("optional requester identity was reused")
        owner_tasks = owner_row["tasks"] if owner_row is not None else set()
        if (
            len(tasks) >= OPTIONAL_COMMAND_GLOBAL_MAX
            or len(owner_tasks) >= OPTIONAL_COMMAND_PER_REQUESTER_MAX
        ):
            command = data.get("type")
            identity = {"cmd": command}
            if command in _OPTIONAL_STORAGE_COMMANDS:
                identity["storage_revision"] = self._next_storage_revision()
                try:
                    identity["request_id"] = _storage_request_id(data, required=False)
                except ValueError:
                    pass
                if command in {
                    "storage_compaction_apply",
                    "set_retention_policy",
                    "purge_expired",
                    "purge_session",
                }:
                    try:
                        preview_id = _storage_preview_id(data, required=False)
                    except ValueError:
                        pass
                    else:
                        # Keep-forever has an explicitly-null lease identity;
                        # other apply refusals echo null only when it is the
                        # validated value supplied by the requester.
                        if preview_id is not None or command == "set_retention_policy":
                            identity["preview_id"] = preview_id
                if command in {"purge_session_preview", "purge_session"}:
                    session_id = data.get("session_id")
                    if session_purge.valid_session_id(session_id):
                        identity["session_id"] = session_id
            if command in {
                "storage_compaction_preview",
                "storage_compaction_apply",
            }:
                refusal = error_message(
                    "storage_compaction_refused",
                    "too many optional operations are already running",
                    **identity,
                )
            elif command in _OPTIONAL_STORAGE_COMMANDS:
                refusal = error_message(
                    "purge_refused",
                    "too many optional operations are already running",
                    **identity,
                )
            else:
                refusal = error_message(
                    "chat_rejected",
                    "too many optional operations are already running",
                    **identity,
                )
            await self._send_storage_reply(requester, refusal)
            return False
        if owner_row is None:
            owner_row = {"owner": requester, "tasks": owner_tasks}
            by_owner[owner_key] = owner_row
        command = (
            self.handle_command(dict(data))
            if requester is None
            else self.handle_command(dict(data), requester=requester)
        )
        task = asyncio.create_task(
            command,
            name=f"optional-command:{data.get('type', 'unknown')}",
        )
        tasks.add(task)
        owner_tasks.add(task)

        def finished(done):
            tasks.discard(done)
            owner_tasks.discard(done)
            if not owner_tasks:
                current = by_owner.get(owner_key)
                if current is owner_row:
                    by_owner.pop(owner_key, None)
            if done.cancelled():
                return
            try:
                error = done.exception()
            except asyncio.CancelledError:
                return
            if error is not None:
                print(f"[sidecar] optional command failed: {error!r}", flush=True)

        task.add_done_callback(finished)
        return True

    def _knowledge_mutation_state(self):
        """Lazy asyncio coordination for bare test servers and production.

        Mutations run in worker threads.  Without this event-loop-owned queue,
        a Start from a second authenticated connection could enter after an
        import's one-time idle check and overlap the extraction/publish phase.
        """
        lock = getattr(self, "_knowledge_mutation_lock", None)
        event = getattr(self, "_knowledge_mutation_idle", None)
        if lock is None or event is None:
            lock = asyncio.Lock()
            event = asyncio.Event()
            event.set()
            self._knowledge_mutation_lock = lock
            self._knowledge_mutation_idle = event
            self._knowledge_mutation_pending = 0
            storage_idle = asyncio.Event()
            storage_idle.set()
            self._storage_mutation_idle = storage_idle
            self._storage_mutation_pending = 0
        elif not hasattr(self, "_storage_mutation_idle"):
            storage_idle = asyncio.Event()
            storage_idle.set()
            self._storage_mutation_idle = storage_idle
            self._storage_mutation_pending = 0
        return lock, event

    @contextlib.contextmanager
    def _session_purge_leases(self, session_ids):
        """Fence every target producer before the first destructive syscall."""
        leases = []

        def cancel(session_id):
            arbiter = getattr(self, "resource_arbiter", None)
            cancel_session = getattr(arbiter, "cancel_session", None)
            if callable(cancel_session):
                cancel_session(session_id)

        try:
            leases.extend(
                session_lifecycle.admit_purges(
                    sorted(set(session_ids)),
                    cancel=cancel,
                    timeout=SESSION_PURGE_DRAIN_SECONDS,
                )
            )
            yield tuple(leases)
        except session_lifecycle.SessionWorkBusy as error:
            raise session_purge.PurgeRefused(
                "session artifact work is still active; retry deletion"
            ) from error
        finally:
            for lease in reversed(leases):
                lease.close()

    def _commit_session_purge_leases(self, leases) -> None:
        retire = getattr(self, "retire_session_artifact_work", None)
        session_lifecycle.commit_purges(leases)
        for lease in leases:
            if callable(retire):
                retire(lease.session_id)

    async def _run_storage_mutation(self, operation, *, during_capture: bool = False):
        """Serialize one exact destructive plan and make Start wait for it.

        Unlike a cancellable knowledge parser, an admitted filesystem delete
        cannot safely be abandoned at the capture-preemption deadline.  It
        shares the process mutation lock, rechecks live state after waiting,
        and owns a separate idle fence that Start awaits to terminality.
        """
        lock, idle = self._knowledge_mutation_state()
        storage_idle = self._storage_mutation_idle
        self._knowledge_mutation_pending += 1
        idle.clear()
        admitted = False
        try:
            async with lock:
                if not during_capture:
                    self._require_idle_knowledge_mutation()
                # Only work that passed the under-lock live-state check owns
                # the non-cancellable destructive fence. A delete merely
                # queued behind a stuck knowledge writer remains preemptible
                # and cannot make Start wait without bound.
                self._storage_mutation_pending += 1
                storage_idle.clear()
                admitted = True
                mutation = asyncio.create_task(operation())
                try:
                    return await asyncio.shield(mutation)
                except asyncio.CancelledError:
                    # A disconnected requester may stop awaiting its reply,
                    # but cannot revoke an already-admitted destructive
                    # operation. Keep lock/idle ownership until the worker is
                    # terminal, then preserve cancellation for the caller.
                    # Repeated Task.cancel() calls must not pierce the shield
                    # on the child wrapper and release ownership while its
                    # to_thread worker is still deleting.
                    while not mutation.done():
                        try:
                            await asyncio.shield(mutation)
                        except asyncio.CancelledError:
                            continue
                    try:
                        mutation.result()
                    except BaseException as error:  # requester is already gone
                        print(
                            "[sidecar] admitted storage mutation ended after "
                            f"request cancellation: {error!r}",
                            flush=True,
                        )
                    raise
        finally:
            self._knowledge_mutation_pending = max(
                0, self._knowledge_mutation_pending - 1
            )
            if admitted:
                self._storage_mutation_pending = max(
                    0, self._storage_mutation_pending - 1
                )
            if self._knowledge_mutation_pending == 0:
                idle.set()
            if admitted and self._storage_mutation_pending == 0:
                storage_idle.set()

    async def _run_knowledge_mutation(self, operation, store, data):
        lock, idle = self._knowledge_mutation_state()
        request_id = f"knowledge-mutation:{uuid.uuid4()}"
        token = CancelToken()
        self._register_optional_token(request_id, token)
        self._knowledge_mutation_pending += 1
        idle.clear()
        try:
            async with lock:
                # Recheck after waiting: another connection may have started
                # capture while this mutation sat behind an earlier one.
                try:
                    return await asyncio.to_thread(
                        operation, store, data, token.is_cancelled
                    )
                except KnowledgeWorkCancelled as exc:
                    raise ChatDeferred("live_capture_active") from exc
        finally:
            self._knowledge_mutation_pending = max(
                0, self._knowledge_mutation_pending - 1
            )
            if self._knowledge_mutation_pending == 0:
                idle.set()
            self._unregister_optional_token(request_id, token)

    async def _await_knowledge_mutations(self) -> bool:
        _, idle = self._knowledge_mutation_state()
        # Destructive storage work is non-cancellable after admission.  Start
        # must not overlap a partially-applied approved plan, even when a slow
        # filesystem exceeds the parser preemption budget.
        if self._storage_mutation_pending > 0:
            try:
                await asyncio.wait_for(
                    self._storage_mutation_idle.wait(),
                    timeout=KNOWLEDGE_CAPTURE_PREEMPT_SECONDS,
                )
            except asyncio.TimeoutError:
                # The admitted delete/retention operation keeps its lock,
                # pending count, and completion task.  Returning False refuses
                # this Start before it can mint a session or recorder; it does
                # not cancel the destructive worker or let it cross into a
                # later meeting generation.
                return False
        if self._knowledge_mutation_pending <= 0:
            return True
        try:
            await asyncio.wait_for(
                idle.wait(), timeout=KNOWLEDGE_CAPTURE_PREEMPT_SECONDS
            )
        except asyncio.TimeoutError:
            # Capture still proceeds.  Mutation workers own cancelled tokens,
            # and the KnowledgeBase checks them before any canonical rename or
            # metadata replacement, so a stuck parser can only leave staging
            # bytes that its own finally block later removes.
            print(
                "[sidecar] knowledge work did not yield before capture "
                "deadline; admitting capture with publication cancelled",
                flush=True,
            )
        return True

    async def _run_knowledge_health(self, store: KnowledgeBase) -> dict:
        """Cancellable full-library hashing; capture intent always wins."""
        request_id = f"knowledge-health:{uuid.uuid4()}"
        token = CancelToken()
        self._register_optional_token(request_id, token, survives_capture=True)
        try:
            try:
                health = await asyncio.to_thread(
                    store.health, cancelled=token.is_cancelled
                )
            except KnowledgeWorkCancelled as exc:
                raise ChatDeferred("cancelled") from exc
            if token.is_cancelled():
                raise ChatDeferred("cancelled")
            return {"type": "knowledge_health", "health": health}
        finally:
            self._unregister_optional_token(request_id, token)

    async def _run_knowledge_list(self, store: KnowledgeBase, data: dict) -> dict:
        """Enumerate a large local library without delaying a later Start."""
        request_id = f"knowledge-list:{uuid.uuid4()}"
        token = CancelToken()
        self._register_optional_token(request_id, token, survives_capture=True)
        try:
            try:
                payload = await asyncio.to_thread(
                    self._knowledge_list, store, data, token.is_cancelled
                )
            except KnowledgeWorkCancelled as exc:
                raise ChatDeferred("cancelled") from exc
            if token.is_cancelled():
                raise ChatDeferred("cancelled")
            return payload
        finally:
            self._unregister_optional_token(request_id, token)

    async def _run_knowledge_resolve(self, store: KnowledgeBase, data: dict) -> dict:
        """Resolve/open-source metadata off-loop, preempted by Record."""
        request_id = f"knowledge-resolve:{uuid.uuid4()}"
        token = CancelToken()
        self._register_optional_token(request_id, token, survives_capture=True)
        try:
            try:
                payload = await asyncio.to_thread(
                    self._knowledge_resolve, store, data, token.is_cancelled
                )
            except KnowledgeWorkCancelled as exc:
                raise ChatDeferred("cancelled") from exc
            if token.is_cancelled():
                raise ChatDeferred("cancelled")
            return payload
        finally:
            self._unregister_optional_token(request_id, token)

    async def _run_storage_status(self, roots) -> dict:
        """Measure the archive off-loop and yield immediately to Record."""
        request_id = f"storage-status:{uuid.uuid4()}"
        token = CancelToken()
        self._register_optional_token(request_id, token, survives_capture=True)
        try:
            try:
                status = await asyncio.to_thread(
                    session_purge.storage_status, roots, cancelled=token.is_cancelled
                )
            except session_purge.StorageScanCancelled as exc:
                raise ChatDeferred("cancelled") from exc
            if token.is_cancelled():
                raise ChatDeferred("cancelled")
            return status
        finally:
            self._unregister_optional_token(request_id, token)

    async def _run_post_seal_retention_sweep(self):
        """Admit automatic retention through the destructive-work fence.

        Keep-forever is the default and returns before root construction,
        task allocation, or mutation-lock bookkeeping.  With an explicit
        retention window, a Start intent published at the stopped boundary
        wins the under-lock admission check.  A sweep already admitted owns
        the same non-cancellable fence as an interactive delete, so Start and
        every other storage apply wait for its terminal result.
        """
        policy = session_purge.configured_retention()
        if policy.retain_days is None:
            return []

        async def apply():
            def exact_sweep():
                roots = session_purge.PurgeRoots.from_env()
                inventory = session_purge.storage_root_inventory(roots)
                approved = session_purge.purge_expired(
                    roots,
                    policy,
                    dry_run=True,
                    session_names_by_root=inventory.session_names_by_root,
                )
                if any(not report.ok for report in approved):
                    raise session_purge.PurgeRefused(
                        "automatic retention inventory is incomplete"
                    )
                if not approved:
                    if (
                        session_purge.storage_root_inventory(roots).fingerprint
                        != inventory.fingerprint
                    ):
                        raise session_purge.PurgeRefused(
                            "automatic retention inventory changed"
                        )
                    return []
                with self._session_purge_leases(
                    report.session_id for report in approved
                ) as purge_leases:
                    fenced = session_purge.purge_expired(
                        roots,
                        policy,
                        dry_run=True,
                        session_names_by_root=inventory.session_names_by_root,
                    )
                    if (
                        session_purge.purge_reports_plan_digest(fenced)
                        != session_purge.purge_reports_plan_digest(approved)
                        or session_purge.storage_root_inventory(roots).fingerprint
                        != inventory.fingerprint
                    ):
                        raise session_purge.PurgeRefused(
                            "automatic retention inventory changed"
                        )
                    self._commit_session_purge_leases(purge_leases)
                    return session_purge.purge_expired(
                        roots,
                        policy,
                        dry_run=False,
                        session_names_by_root=inventory.session_names_by_root,
                        approved_reports=fenced,
                        purge_leases_by_session={
                            lease.session_id: lease for lease in purge_leases
                        },
                    )

            return await asyncio.to_thread(exact_sweep)

        try:
            return await self._run_storage_mutation(apply)
        except ChatDeferred:
            # Capture intent and live capture outrank an unrequested sweep.
            # The next successful seal will try again under the same policy.
            return []

    async def _run_retention_policy_preview(self, roots, retain_days):
        """Enumerate one retention proposal off-loop so revisions can race."""

        def scan():
            policy = session_context.retention_policy_for_days(retain_days)
            inventory = session_purge.storage_root_inventory(roots)
            proposed_status = session_purge.storage_status(
                roots,
                policy,
                session_names_by_root=inventory.session_names_by_root,
            )
            proposed_status["_inventory_fingerprint"] = inventory.fingerprint
            reports = session_purge.purge_expired(
                roots,
                policy,
                dry_run=True,
                session_names_by_root=inventory.session_names_by_root,
            )
            return policy, proposed_status, reports

        return await asyncio.to_thread(scan)

    async def _run_purge_session_preview(self, session_id, roots):
        """Enumerate one meeting off-loop without publishing local paths."""
        return await asyncio.to_thread(
            session_purge.purge_session, session_id, roots, dry_run=True
        )

    async def _run_purge_expired_preview(self, roots):
        """Enumerate the active retention policy off-loop and return a snapshot."""

        def scan():
            inventory = session_purge.storage_root_inventory(roots)
            status = session_purge.storage_status(
                roots,
                session_names_by_root=inventory.session_names_by_root,
            )
            status["_inventory_fingerprint"] = inventory.fingerprint
            reports = session_purge.purge_expired(
                roots,
                dry_run=True,
                session_names_by_root=inventory.session_names_by_root,
            )
            return status, reports

        return await asyncio.to_thread(scan)

    async def _run_storage_compaction_preview(
        self, roots
    ) -> storage_compaction.ArchiveCompactionReport:
        """Prove lossless PCM redundancy off-loop; Record cancels the scan."""
        request_id = f"storage-compaction-preview:{uuid.uuid4()}"
        token = CancelToken()
        self._register_optional_token(request_id, token, survives_capture=True)
        try:
            report = await asyncio.to_thread(
                storage_compaction.inspect_archive,
                roots.session_roots(),
                active_session_id=roots.active_session_id,
                cancelled=token.is_cancelled,
            )
            if token.is_cancelled():
                raise ChatDeferred("cancelled")
            return report
        finally:
            self._unregister_optional_token(request_id, token)

    async def _run_storage_compaction_apply(
        self, roots, *, expected_plan_digest: str, expected_session_count: int
    ) -> dict:
        """Apply an exact user-approved plan off-loop; capture always wins."""
        request_id = f"storage-compaction-apply:{uuid.uuid4()}"
        token = CancelToken()
        self._register_optional_token(request_id, token)

        async def apply():
            return await asyncio.to_thread(
                storage_compaction.apply_verified_archive_cleanup,
                roots.session_roots(),
                expected_plan_digest=expected_plan_digest,
                expected_session_count=expected_session_count,
                active_session_id=roots.active_session_id,
                cancelled=token.is_cancelled,
            )

        try:
            return await self._run_storage_mutation(apply)
        finally:
            self._unregister_optional_token(request_id, token)

    def _knowledge_import(self, store: KnowledgeBase, data: dict, cancelled) -> dict:
        manifest = store.import_file(
            str(data.get("path") or ""),
            project_id=str(data.get("project_id") or ""),
            title=(str(data["title"]) if data.get("title") else None),
            cancelled=cancelled,
        )
        return {"type": "knowledge_imported", "source": manifest}

    def _knowledge_list(self, store: KnowledgeBase, data: dict, cancelled=None) -> dict:
        project_ids = _string_list(data.get("project_ids"), "project_ids")
        source_ids = _string_list(data.get("source_ids"), "source_ids")
        all_projects = data.get("all_projects") is True
        sources = store.list_sources(
            project_ids=project_ids,
            source_ids=source_ids,
            all_projects=all_projects,
            cancelled=cancelled,
        )
        if project_ids or all_projects:
            projects = store.list_projects(
                project_ids=project_ids, all_projects=all_projects, cancelled=cancelled
            )
        else:
            projects = []
            for project_id in sorted(
                {
                    str(source.get("project_id") or "")
                    for source in sources
                    if source.get("project_id")
                }
            ):
                if callable(cancelled) and cancelled():
                    raise KnowledgeWorkCancelled("knowledge work was cancelled")
                project = store.project(project_id)
                if project is not None:
                    projects.append(project)
        return {"type": "knowledge_sources", "projects": projects, "sources": sources}

    def _knowledge_delete(self, store: KnowledgeBase, data: dict, cancelled) -> dict:
        result = store.delete_source(
            project_id=str(data.get("project_id") or ""),
            source_id=str(data.get("source_id") or ""),
            cancelled=cancelled,
        )
        return {"type": "knowledge_deleted", **result}

    def _knowledge_project_update(
        self, store: KnowledgeBase, data: dict, cancelled
    ) -> dict:
        project = store.set_project_instructions(
            str(data.get("project_id") or ""),
            str(data.get("instructions") or ""),
            cancelled=cancelled,
        )
        return {"type": "knowledge_project", "project": project}

    def _knowledge_resolve(self, store: KnowledgeBase, data: dict, cancelled) -> dict:
        project_id = str(data.get("project_id") or "")
        source_id = str(data.get("source_id") or "")
        segment_id = str(data.get("segment_id") or "")
        if segment_id:
            return {
                "type": "knowledge_source_resolved",
                **store.resolve_segment(
                    project_id=project_id,
                    source_id=source_id,
                    segment_id=segment_id,
                    cancelled=cancelled,
                ),
                "request_id": str(data.get("request_id") or ""),
                "client_session_id": str(data.get("client_session_id") or ""),
            }
        return {
            "type": "knowledge_source_resolved",
            "request_id": str(data.get("request_id") or ""),
            "client_session_id": str(data.get("client_session_id") or ""),
            "project_id": project_id,
            "source_id": source_id,
            "path": store.source_path(
                project_id=project_id, source_id=source_id, cancelled=cancelled
            ),
            "locator": {},
            "segment_id": "",
        }

    # ----------------------------------------------------------------------
    # P4 — search.
    # ----------------------------------------------------------------------

    def _open_search_index(self) -> SearchIndex:
        return SearchIndex(_search_index_path(), key=_search_index_key())

    def _search_delete(self, index: SearchIndex, data: dict) -> dict:
        """P4.005 -- remove one session from the catalog, bytes included.

        The backend already implemented a real purge (DELETE under
        `secure_delete`, checkpoint, VACUUM, checkpoint) and proved it by
        byte-scanning the db/wal/shm before and after. Nothing exposed it, so
        a user who deleted a meeting still had its tokens in the index -- a
        retention promise the product could not actually keep. This is that
        door.

        The session id goes through `_session_dirs_for_id`, the same
        bare-name check every other command uses: accepting a path here would
        let the wire choose which catalog rows to destroy.
        """
        session_id = str(data.get("session_id") or "").strip()
        if not session_id:
            raise SearchScopeError("search_delete needs a session_id")
        # Validates the shape and refuses traversal. A session whose folder is
        # already gone is still deletable FROM THE CATALOG -- that is exactly
        # the cleanup case -- so a missing directory is not an error here.
        self._session_dirs_for_id(session_id)
        removed = index.delete_session(session_id)
        residual = index.residual_files()
        return {
            "type": "search_deleted",
            "session_id": session_id,
            **removed,
            # Reported, never assumed: the caller can assert the purge held.
            "residual_files": residual,
        }

    def _search_destroy(self, index: SearchIndex) -> dict:
        """Remove the entire catalog and both SQLite siblings.

        Safe by construction: the catalog is a rebuildable cache of token
        digests, never the source of truth, so destroying it loses nothing a
        reindex cannot restore.
        """
        remaining = index.destroy()
        return {
            "type": "search_destroyed",
            "remaining_files": remaining,
        }

    def _reindex(self, index: SearchIndex, data: dict) -> dict:
        """Rebuild the catalog, or refresh just the sessions named.

        A named subset must NOT go through `rebuild()`: that wipes the whole
        catalog first, so refreshing one meeting would silently unindex every
        other one. `index_document` is the per-document upsert (it clears that
        document's stale postings itself).
        """
        requested = data.get("session_dirs")
        project_id = str(data.get("project_id") or "")
        if requested:
            session_dirs = self._contained_session_dirs(requested)
            documents = postings = 0
            for document in _fenced_source_documents(session_dirs, project_id):
                postings += index.index_document(document)
                documents += 1
            index.checkpoint()
            stats = {
                "documents": documents,
                "postings": postings,
                "mode": "incremental",
            }
        else:
            session_dirs = self._all_session_dirs()
            stats = {
                **index.rebuild(_fenced_source_documents(session_dirs, project_id)),
                "mode": "rebuild",
            }
        return {"type": "search_reindexed", "sessions": len(session_dirs), **stats}

    def _search(self, index: SearchIndex, data: dict) -> dict:
        scope = _search_scope_from(data)
        # P4.004: an expanded query is one the user did not type, so the
        # glossary is opt-OUT and every hit carries the expansion that found
        # it. `expand: false` turns it off entirely.
        glossary = (
            search_index.load_glossary_pairs() if data.get("expand", True) else None
        )
        hits = index.search(
            str(data.get("query") or ""),
            scope,
            glossary=glossary,
            disabled_expansions=_string_list(
                data.get("disabled_expansions"), "disabled_expansions"
            ),
            limit=int(data.get("limit", 50)),
        )
        return {
            "type": "search_results",
            "query": str(data.get("query") or ""),
            "scope": {
                "session_ids": sorted(scope.session_ids),
                "project_ids": sorted(scope.project_ids),
            },
            "hits": [hit.to_dict() for hit in hits],
        }

    # ----------------------------------------------------------------------
    # P5 — cited chat.
    # ----------------------------------------------------------------------

    def _chat_scope(self, data: dict) -> RetrievalScope:
        """The explicit meeting/document scope the client asked for."""
        all_meetings = data.get("all_meetings", False)
        if type(all_meetings) is not bool:
            raise cited_chat.ScopeError("all_meetings must be a boolean")
        if all_meetings and (data.get("session_ids") or data.get("project_id")):
            raise cited_chat.ScopeError("all_meetings cannot be combined with meeting filters")
        raw_session_ids = data.get("session_ids")
        if raw_session_ids is None or raw_session_ids == [] or raw_session_ids == ():
            session_ids = []
        else:
            # The frontend always sends [] when this source family is not
            # selected. Any non-empty selector must retain the query API's
            # exact list/tuple contract; in particular, never coerce a string
            # into a singleton scope.
            session_ids = list(
                meeting_memory.validate_query_session_ids(raw_session_ids))
        knowledge_project_ids = _string_list(
            data.get("knowledge_project_ids"), "knowledge_project_ids"
        )
        source_ids = _string_list(data.get("source_ids"), "source_ids")
        raw_project_id = data.get("project_id")
        project_id = str(raw_project_id) if raw_project_id else None
        if (not all_meetings and not session_ids and not project_id
                and not knowledge_project_ids and not source_ids):
            raise cited_chat.ScopeError(
                "cited chat requires explicitly selected meetings, knowledge "
                "projects, project scope, or sources; there is no 'ask "
                "everything' mode and "
                "no implicit archive scope"
            )
        return RetrievalScope(
            all_meetings=all_meetings,
            session_ids=tuple(session_ids),
            project_id=project_id,
            knowledge_project_ids=tuple(knowledge_project_ids),
            source_ids=tuple(source_ids),
            label=str(data.get("label") or ""),
        )

    def _chat_checkpoint(self, cancel_token: CancelToken) -> None:
        if cancel_token.is_cancelled():
            raise ChatDeferred("cancelled")

    def _chat_corpus(
        self, scope: RetrievalScope, requested_dirs, cancel_token: CancelToken
    ) -> list[dict]:
        """Records for exactly the sessions in the scope.

        Assembled FROM the scope, not the other way round. A directory named
        on the wire whose session id is not in the scope contributes nothing,
        so a caller cannot smuggle a meeting in by naming its folder, and
        `RetrievalScope.allows` drops anything that still slipped through.
        """
        if scope.all_meetings:
            session_dirs = self._contained_session_dirs(self._all_session_dirs())
        elif requested_dirs:
            session_dirs = self._contained_session_dirs(requested_dirs)
        else:
            session_dirs = []
            for session_id in scope.session_ids:
                self._chat_checkpoint(cancel_token)
                session_dirs.extend(self._session_dirs_for_id(session_id))

        records: list[dict] = []
        session_dirs_by_id: dict[str, list[str]] = {}
        for session_dir in session_dirs:
            self._chat_checkpoint(cancel_token)
            session_id = _session_id_of(session_dir)
            if not scope.all_meetings and session_id not in scope.session_ids:
                continue
            if scope.all_meetings:
                # Bulk archive retrieval must not follow a manifest or legacy
                # transcript linked to content outside that meeting.
                artifacts = []
                for name in (UTTERANCE_MANIFEST, "transcript.txt"):
                    try:
                        artifacts.append(os.lstat(os.path.join(session_dir, name)))
                    except FileNotFoundError:
                        continue
                if not artifacts or any(
                    not stat.S_ISREG(item.st_mode) or item.st_nlink != 1
                    for item in artifacts
                ):
                    continue
            session_dirs_by_id.setdefault(session_id, []).append(session_dir)
            project_id = _session_project_id(session_dir)
            rows = _read_utterances(session_dir)
            if scope.all_meetings:
                # Audio lookup refuses duplicate IDs; do not offer ambiguous citations.
                identified = [
                    (row.get("id") or row.get("utterance_id"), row) for row in rows
                ]
                counts = collections.Counter(
                    key for key, _ in identified if isinstance(key, str) and key
                )
                rows = [
                    row for key, row in identified
                    if isinstance(key, str) and key and counts[key] == 1
                ]
            for row in rows:
                self._chat_checkpoint(cancel_token)
                row["session_id"] = session_id
                if project_id:
                    row["project_id"] = project_id
                records.append(row)
        if scope.knowledge_project_ids or scope.source_ids:
            self._chat_checkpoint(cancel_token)
            try:
                records.extend(
                    self._open_knowledge_base().records(
                        project_ids=scope.knowledge_project_ids,
                        source_ids=scope.source_ids,
                        cancelled=cancel_token.is_cancelled,
                    )
                )
            except KnowledgeWorkCancelled as exc:
                raise ChatDeferred("cancelled") from exc
            self._chat_checkpoint(cancel_token)
        if ((scope.session_ids or scope.project_id)
                and getattr(self, "_meeting_memory_chat", False)):
            # The chat option independently controls whether EX-2
            # discussion_items rows are ever offered to chat retrieval,
            # separate from MALBIT_MEETING_MEMORY (config.py), which controls
            # whether they are ever populated. Offered only once a program is
            # already selected -- RetrievalScope.allows() then applies the
            # exact same program match every other in-scope record gets, so
            # this can never widen "no search everything" (P5.001).
            self._chat_checkpoint(cancel_token)
            for row in meeting_memory.query(
                program=scope.project_id,
                session_ids=(scope.session_ids or None),
                require_committed=True,
            ):
                row_session_id = str(row.get("session_id") or "")
                candidate_dirs = session_dirs_by_id.get(row_session_id)
                if candidate_dirs is None:
                    candidate_dirs = self._session_dirs_for_id(row_session_id)
                    session_dirs_by_id[row_session_id] = candidate_dirs
                citation_text = None
                for candidate_dir in candidate_dirs:
                    self._chat_checkpoint(cancel_token)
                    try:
                        citation_text = meeting_memory.resolve_transcript_citation(
                            candidate_dir, row)
                    except meeting_memory.MeetingMemoryError:
                        continue
                    break
                if not citation_text:
                    # Derived prose is useful as a compact search index, but
                    # is not itself evidence. Minutes/open-item generations
                    # and stale/tampered transcript generations remain
                    # unavailable until their exact source can be rebound.
                    continue
                records.append(
                    {
                        "text": citation_text,
                        "aliases": [row.get("text")],
                        "source_type": "meeting_memory",
                        "program": row.get("program"),
                        "session_id": row.get("session_id"),
                        "meeting_date": row.get("meeting_date"),
                        "source_line_ids": row.get("source_line_ids"),
                    }
                )
            self._chat_checkpoint(cancel_token)
        return records

    def _chat_project_guidance(
        self,
        scope: RetrievalScope,
        cancel_token: CancelToken,
    ) -> tuple[tuple[str, str], ...]:
        """User-authored preferences for only the selected KB projects.

        Source-only scope is resolved through those exact source ids.  No
        unselected project's instructions can enter the prompt, and the hard
        cited-chat policy still labels these preferences as non-evidence.
        """
        if not scope.knowledge_project_ids and not scope.source_ids:
            return ()
        self._chat_checkpoint(cancel_token)
        store = self._open_knowledge_base()
        project_ids = set(scope.knowledge_project_ids)
        try:
            if scope.source_ids:
                manifests = store.list_sources(
                    source_ids=scope.source_ids, cancelled=cancel_token.is_cancelled
                )
                project_ids.update(
                    str(manifest.get("project_id"))
                    for manifest in manifests
                    if manifest.get("project_id")
                )
            guidance: list[tuple[str, str]] = []
            for project_id in sorted(project_ids):
                self._chat_checkpoint(cancel_token)
                project = store.project(project_id, cancelled=cancel_token.is_cancelled)
                instructions = str((project or {}).get("instructions") or "").strip()
                if instructions:
                    guidance.append((project_id, instructions))
            return tuple(guidance)
        except KnowledgeWorkCancelled as exc:
            raise ChatDeferred("cancelled") from exc

    def _chat_ask_work(self, data: dict, request_id: str, progress=None):
        """Everything chat_ask does that may block: disk reads and one or two
        qwen3:8b calls. Runs in a worker thread via asyncio.to_thread so a
        5-30 s answer never freezes health/metrics broadcasts, and inside an
        OPTIONAL ResourceJob so it can never overlap a post-job or live work
        on the single Ollama slot (AUDIT §3.6 shared constraint)."""

        def _work(cancel_token):
            self._chat_checkpoint(cancel_token)
            scope = self._chat_scope(data)
            if progress is not None:
                progress("reading")
            corpus = cited_chat.as_read_only(
                self._chat_corpus(scope, data.get("session_dirs"), cancel_token)
            )
            self._chat_checkpoint(cancel_token)
            if progress is not None:
                progress("checking")
            question = str(data.get("question") or "")
            try:
                glossary = search_index.load_glossary_pairs()
            except (OSError, ValueError, RuntimeError):
                # Retrieval remains useful without terminology configuration;
                # saved translations and literal bilingual terms still rank.
                glossary = None
            policy = cited_chat.ChatPolicy(
                glossary_pairs=tuple(sorted((glossary or {}).items())),
                project_guidance=self._chat_project_guidance(scope, cancel_token),
            )
            self._chat_checkpoint(cancel_token)
            if progress is not None:
                progress("preparing")
            model = self._chat_model(cancel_token)
            answer = cited_chat.answer_question(
                question,
                scope=scope,
                corpus=corpus,
                model=model,
                live_active=None,
                policy=policy,
            )
            recap = None
            if data.get("recap") is True and answer.passages:
                self._chat_checkpoint(cancel_token)
                recap = cited_chat.recap_answer(question, answer.passages, model)
            self._chat_checkpoint(cancel_token)
            return scope, answer, recap

        return self._chat_arbitrated(_work, request_id)

    def _chat_arbitrated(self, fn, request_id: str):
        """Queue user-interactive chat for up to 90 seconds, yielding to capture."""
        job = ResourceJob(
            session_id="chat",
            channel="chat",
            kind="chat",
            # A visible, user-initiated request must not be cancelled by an
            # unrelated historical MT recovery row. Capture remains the hard
            # pre-emption boundary through _cancel_chat_for_capture(), which
            # cancels this exact token and closes the local Ollama stream.
            priority=Priority.USER_INTERACTIVE,
            deadline=time.monotonic() + 90.0,
            model_digest=get_startup_context().models.llm_digest,
            payload_reference="chat_ask",
        )
        result: dict = {}

        def operation():
            result["value"] = fn(job.cancel_token)
            if job.cancel_token.is_cancelled():
                raise JobCancelled(job.job_id)

        self._register_optional_token(request_id, job.cancel_token, survives_capture=True)
        try:
            arbiter = getattr(self, "resource_arbiter", None)
            if arbiter is None:
                operation()
            else:
                arbiter.run(job, operation)
        except ChatDeferred as exc:
            # The arbiter can cancel an admitted request when its queue
            # deadline expires, or the user can press Stop (retired by request
            # id in the renderer, so that late reason is ignored). A meeting
            # in progress is never a reason.
            if job.cancel_token.is_cancelled():
                raise ChatDeferred(f"model_busy: {exc}") from exc
            raise
        except (JobCancelled, JobDeferred) as exc:
            raise ChatDeferred(f"model_busy: {exc}") from exc
        finally:
            self._unregister_optional_token(request_id, job.cancel_token)
        return result["value"]

    def _chat_model(self, cancel_token=None):
        """The model callable P5 answers with — injected, never reached for.

        `answer_question` takes the model as a dependency precisely so the
        cited-chat path is exercisable without Ollama; a test (or a caller
        wanting a smaller local model) sets `chat_model` on the server. Only
        when nothing was injected is the local Ollama client built, and it is
        built lazily inside the call.
        """
        injected = getattr(self, "chat_model", None)
        if callable(injected):

            def checked(prompt: str):
                if cancel_token is not None and cancel_token.is_cancelled():
                    raise ChatDeferred("cancelled")
                response = injected(prompt)
                if cancel_token is not None and cancel_token.is_cancelled():
                    raise ChatDeferred("cancelled")
                return response

            return checked
        return _ollama_chat_model(cancel_token)

    # ----------------------------------------------------------------------
    # P6 — change review.
    # ----------------------------------------------------------------------

    def _change_scan(self, store: ChangeAmendmentStore, data: dict) -> dict:
        scope = ReviewScope(
            session_ids=tuple(_string_list(data.get("session_ids"), "session_ids")),
            prior_item_ids=tuple(
                _string_list(data.get("prior_item_ids"), "prior_item_ids")
            ),
            label=str(data.get("label") or ""),
        )
        prior_items = [
            _item_facts_from_dict(item) for item in (data.get("prior_items") or [])
        ]
        new_facts = [
            _item_facts_from_dict(item) for item in (data.get("new_facts") or [])
        ]
        candidates = change_review.find_candidates(
            scope=scope, prior_items=prior_items, new_facts=new_facts
        )
        return {
            "type": "change_candidates",
            "session_dir": store.directory,
            "schema": change_review.CHANGE_SCHEMA_VERSION,
            "candidates": [c.to_dict() for c in candidates],
            # P6.003: the side-by-side is rendered here from the verbatim
            # evidence, so a UI cannot show a comparison this layer could not
            # justify.
            "comparisons": {
                c.candidate_id: change_review.render_comparison(c) for c in candidates
            },
            # P6.004: what the confirmed amendments actually did to the prior
            # record. Nothing is superseded unless an amendment says so.
            "projection": _projection_payload(
                change_review.project_items(
                    prior_items + new_facts, store.read_events()
                )
            ),
        }

    def _change_confirm(self, store: ChangeAmendmentStore, data: dict) -> dict:
        """Record a human's verdict on one old/new relation.

        The match is RECOMPUTED here from the two items and never taken from
        the wire: a client-supplied `match` would let anything that can open
        the socket assert a relation the deterministic matcher never proposed,
        which is exactly the automatic supersession P6.004 exists to prevent.
        Confirming therefore requires the matcher to agree; rejecting does
        not, because a rejection is the safe direction and P6.005's precision
        study needs the negatives.
        """
        old = _item_facts_from_dict(data.get("old"))
        new = _item_facts_from_dict(data.get("new"))
        candidate = ChangeCandidate(
            candidate_id=f"{old.item_id}->{new.item_id}",
            old=old,
            new=new,
            match=change_review.match_facts(old, new),
        )
        if data.get("reject"):
            event = change_review.reject_candidate(
                candidate,
                rejected_by=str(
                    data.get("rejected_by") or data.get("confirmed_by") or ""
                ),
                reason=str(data.get("reason") or ""),
            )
        else:
            if not candidate.match.matched:
                raise ConfirmationError(
                    "the matcher does not propose these two as the same item "
                    f"changing ({', '.join(candidate.match.reasons)}); it "
                    f"cannot be confirmed"
                )
            event = change_review.confirm_candidate(
                candidate, confirmed_by=str(data.get("confirmed_by") or "")
            )
        store.append(event)
        return {
            "type": "ack",
            "cmd": "change_review_confirm",
            "event_id": event["event_id"],
            "kind": event["kind"],
            "candidate_id": candidate.candidate_id,
            "candidate": candidate.to_dict(),
        }

    def _reset_system_signal_monitor(self, *, window_sec: float = 8.0):
        """(Re)arm the system-channel real-signal monitor for a fresh dual
        session (RE_AUDIT_2026-07-27 "automatic mode detection is not signal
        detection"). Called every time `_dual_active` is (re)computed —
        i.e. at every "start" and at session teardown — so a new session
        never inherits a previous one's silence/signal verdict.

        Start speech detection on the first nonzero frame. Feeding it several
        seconds of startup zeros can suppress the next quiet speech onset.
        Record every frame and keep trailing silence for endpoint detection.
        """
        self._system_signal_monitor = (
            SystemSignalMonitor(window_sec=window_sec) if self._dual_active else None
        )
        self._system_signal_active = True
        self._system_signal_started = False
        self._system_signal_downgrade_logged = False

    def _should_ingest_system_audio(self, float_audio: np.ndarray) -> bool:
        """Real signal-detection gate for the system channel of an ACTIVE
        dual (mic+system) session. After a full window of digital silence,
        skip silent frames while preserving the canonical recording. A
        nonzero frame goes to the ordinary live speech gate immediately.

        Only ever called for "system" frames while `self._dual_active` is
        True (see call site in handler()) — mic frames and non-dual sessions
        never reach this method at all. `self._system_signal_monitor` is
        None whenever the session is not dual,
        in which case this always returns True: byte-identical to behavior
        before this check existed.
        """
        monitor = self._system_signal_monitor
        if monitor is None:
            return True
        verdict = monitor.feed(float_audio)
        nonzero = bool(float_audio.any())
        if nonzero:
            self._system_signal_started = True
        if not self._system_signal_active and nonzero:
            print(
                "[sidecar] system audio resumed after digital silence",
                flush=True,
            )
            self._system_signal_active = True
            self._system_signal_downgrade_logged = False
        elif (
            self._system_signal_active
            and verdict == "silence"
            and monitor.last_window_is_digital_silence
            and not nonzero
        ):
            self._system_signal_active = False
            if not self._system_signal_downgrade_logged:
                window_sec = monitor.window_samples / monitor.sample_rate
                print(
                    f"[sidecar] skipping system processing after {window_sec:.0f}s "
                    "of digital silence",
                    flush=True,
                )
                self._system_signal_downgrade_logged = True
        return self._system_signal_started and self._system_signal_active

    def _route_frame(self, conn_source: str):
        """B1 fix (SONNET_FIXUP_PLAN_2026-07-08.md): decide which Pipeline
        (if any) should receive a binary audio frame arriving from a
        connection tagged `conn_source` ("mic" or "system"). Returns None to
        mean "drop this frame".

        This exists because a system-audio connection can be alive (the
        frontend starts it in BOTH meeting mode and online mode) without a
        genuine dual-capture SESSION being active (MALBIT_MEETING_DUAL off, or
        only one side connected yet). Routing those frames into the mic-only
        primary pipeline's `else` branch — the pre-fix behavior — silently
        interleaves two unrelated audio sources into one VAD/STT stream,
        corrupting it. Pure function of (conn_source, self.mode,
        self._dual_active, self.pipeline_system) — no side effects other
        than a one-time drop-notice log — so the full routing matrix is
        unit-testable without a live WS connection (see test_frame_routing.py).
        """
        if conn_source != "system":
            return self.pipeline
        if self._dual_active and self.pipeline_system is not None:
            return self.pipeline_system
        if self.mode == "online":
            # Online mode: the system connection IS the sole source (no mic
            # ever connects in this mode) — unchanged pre-dual-capture
            # behavior, must keep routing to the primary pipeline.
            return self.pipeline
        # Meeting mode with dual inactive (flag off, or only one side
        # connected so far), or presentation mode (defensive — a system
        # connection is never expected there): a system-audio connection
        # exists but isn't part of an active dual session. Drop rather than
        # corrupt the mic-only primary pipeline.
        if not self._dropped_system_frame_logged:
            print(
                f"[sidecar] ignoring system-audio frames — dual capture inactive (mode={self.mode})",
                flush=True,
            )
            self._dropped_system_frame_logged = True
        return None

    def _capture_frame_faults(self, conn_source: str, frame, previous) -> list[str]:
        """Return and remember fail-closed authoritative continuity faults.

        `previous` covers gaps inside one WebSocket connection. The persistent
        per-channel epoch map also catches a helper crash/restart, whose new
        connection would otherwise reset the local sequence checker.
        """
        reasons = list(validate_sequence(previous, frame))
        if frame.protocol == 3:
            prior_epoch = self._capture_stream_epochs.get(conn_source)
            if prior_epoch is not None and prior_epoch != frame.stream_epoch:
                reasons.append("capture_helper_restarted")
            self._capture_stream_epochs[conn_source] = frame.stream_epoch
            if frame.discontinuity:
                reasons.append("capture_flagged_discontinuity")
        return list(dict.fromkeys(reasons))

    @staticmethod
    def _fault_is_declared_discontinuity(reasons: list[str]) -> bool:
        """Is this fault fully explained by a client-declared, protocol-
        compliant discontinuity (audio safe, zero-padded gap) rather than an
        unreported/uncertain loss of audio?

        ``validate_sequence`` appends ``unflagged_discontinuity`` exactly when
        a sequence/sample/clock anomaly was found and the frame did *not*
        carry ``FLAG_DISCONTINUITY`` (see audio_protocol.validate_sequence and
        test_sequence_validation_requires_discontinuities_to_be_explicit) --
        that is this codebase's own, already-tested signal for "unreported
        gap". Conversely ``capture_flagged_discontinuity`` /
        ``declared_discontinuity`` only ever appear when the client did set
        the flag (reconcile_frame_identity raises AudioProtocolError before
        this point for any undeclared same-epoch gap or epoch transition, so
        an undeclared frame never even reaches this check). Require positive
        evidence of a declaration, not just the absence of the negative
        signal, so an unanticipated future reason string stays conservative.
        """
        return (
            bool(reasons)
            and "unflagged_discontinuity" not in reasons
            and (
                "capture_flagged_discontinuity" in reasons
                or "declared_discontinuity" in reasons
            )
        )

    def _observer_count(self) -> int:
        """Clients that can actually RENDER recording state.

        Capture helpers connect over the same WebSocket, so counting raw
        clients would let two helpers masquerade as observers and defeat the
        whole check.
        """
        roles = getattr(self, "_connection_roles", {})
        if type(roles) is not dict:
            return 0
        return sum(
            1 for client in self.clients if roles.get(client) == ConnectionRole.UI
        )

    def _enforce_capture_visibility(self, *, defer_ok_only: bool = False) -> bool:
        """P1.010 — stop capture that nobody can observe.

        Returns True if capture was stopped. Fails toward stopping: losing the
        tail of a recording is recoverable, recording people who believe they
        are not being recorded is not.

        `defer_ok_only=True` disables the R-2 reconnect grace and enforces
        immediately; the observer watchdog passes it when its own window has
        already expired, so the grace can never be granted twice.
        """
        if self.session_id is None:
            return False
        capturing = self._capture_only_active or any(
            p is not None and getattr(p, "recording", False)
            for p in (self.pipeline, self.pipeline_system)
        )
        verdict = evaluate_capture_visibility(
            CaptureVisibility(
                capturing=capturing,
                observer_count=self._observer_count(),
                announced_recording=(
                    self._recording_announced_session == self.session_id
                ),
            )
        )
        if not verdict.must_stop_capture:
            return False
        # R-2: a lone `no_observer` is the one failure a reconnect can cure --
        # the HUD drops its socket and comes back on a 3 s timer. Give it a
        # bounded window instead of sealing the meeting instantly. Any OTHER
        # failure in the set (`ui_desynchronized`, `indicator_absent`) still
        # stops now: those describe a HUD that is lying or a missing platform
        # indicator, and no reconnect changes either.
        if tuple(verdict.failures) == ("no_observer",) and not defer_ok_only:
            self._schedule_observer_watchdog(self.session_id)
            return False
        print(f"[sidecar] {verdict.reason}; stopping capture", flush=True)
        marker = getattr(self.active_recorder, "mark_processing_fault", None)
        if callable(marker):
            marker(f"Capture stopped: {verdict.reason}.")
        session_id = self.session_id
        # Reuse the ordinary Stop path so the session seals durably.
        asyncio.create_task(
            self.handle_command({"type": "stop", "session_id": session_id})
        )
        return True

    def _schedule_observer_watchdog(self, session_id: str | None) -> None:
        """Re-check observability after a bounded reconnect window (R-2).

        Deliberately re-evaluates through `_enforce_capture_visibility` rather
        than re-testing `observer_count` itself, so the recovery condition and
        the stop condition can never drift apart: whatever P1.010 considers
        observable at the end of the window is what keeps the meeting alive.
        """
        if session_id is None or session_id in self._observer_watchdogs:
            return  # one window per session; a second drop does not extend it

        async def _watch():
            try:
                await asyncio.sleep(OBSERVER_RECONNECT_GRACE_SEC)
                if session_id != self.session_id:
                    return  # already stopped or moved on
                self._observer_watchdogs.pop(session_id, None)
                if self._enforce_capture_visibility(defer_ok_only=True):
                    print(
                        f"[sidecar] no observer returned within "
                        f"{OBSERVER_RECONNECT_GRACE_SEC:.0f}s; capture "
                        f"stopped",
                        flush=True,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[sidecar] observer watchdog failed: {exc!r}", flush=True)
            finally:
                self._observer_watchdogs.pop(session_id, None)

        self._observer_watchdogs[session_id] = asyncio.create_task(_watch())

    def _is_sealed_session(self, session_id: str) -> bool:
        """True when this id names a session a recovery pass already sealed.

        Read from disk rather than from memory on purpose: the case this
        exists for is a FRESH sidecar process, which has no memory of the
        session at all -- that is exactly why it sealed it at startup.
        """
        import json as _json

        from session_purge import valid_session_id

        if not valid_session_id(session_id):
            return False
        for base in (_main._sessions_base(), _main._recordings_base()):
            path = os.path.join(base, session_id, "session.json")
            try:
                with open(path, encoding="utf-8") as handle:
                    state = _json.load(handle)
            except (OSError, ValueError):
                continue
            lifecycle = str(state.get("lifecycle_state") or "")
            # Anything that is not still recording is finished as far as a
            # resume is concerned -- sealed, failed or degraded alike.
            if lifecycle and lifecycle != "recording":
                return True
        return False

    def _cancel_observer_watchdog(self, session_id: str | None) -> None:
        task = self._observer_watchdogs.pop(session_id, None)
        if task is not None:
            task.cancel()

    def _cancel_orphan_watchdog(self, session_id: str | None) -> None:
        task = self._orphan_watchdogs.pop(session_id, None)
        if task is not None:
            task.cancel()

    def _live_capture_connection_sources(self) -> set[str]:
        """Exact live audio owners across v3 admission and legacy roles."""
        sources = set(self._capture_admission.active_sources())
        try:
            roles = self._connection_roles
            memberships = self._connection_audio_sources
            clients = self.clients
            if type(roles) is not dict or type(memberships) is not dict:
                return sources
            sources.update(
                source
                for owner, source in memberships.items()
                if owner in clients
                and roles.get(owner) in ConnectionRole.AUDIO
                and source in {"mic", "system"}
            )
        except BaseException:
            # Fail toward retaining ownership; a registry read failure must not
            # schedule a destructive "all helpers disappeared" Stop.
            sources.update({"mic", "system"})
        return sources

    def _schedule_orphan_watchdog(self, session_id: str | None) -> None:
        """Seal a session whose capture helpers all disappeared without a Stop.

        2026-07-31 (second half of the ~50s-disconnect P0): losing every
        capture connection mid-session used to leave the sidecar wedged
        forever -- `recording` stayed true, the health broadcast kept
        reporting the dead session, and `CaptureProtocolV3Admission.admit`
        rejected every subsequent helper as a "stale capture helper session"
        because a new session id can never match the stuck active one. The
        only way out was restarting the whole app.

        A helper legitimately reconnects across a restart (M1.010 reserves a
        new epoch for exactly that), so this waits a bounded grace period
        first and re-checks. If nothing has come back, it drives the ordinary,
        fully-tested Stop path: the session seals durably (canonical PCM is
        already on disk, so it seals degraded rather than lost) and the next
        recording is admitted normally.
        """
        if session_id is None or session_id != self.session_id:
            return
        if session_id in self._orphan_watchdogs:
            return
        if self._live_capture_connection_sources():
            return  # another capture channel is still live

        async def _watch():
            try:
                await asyncio.sleep(ORPHAN_CAPTURE_GRACE_SEC)
                if (
                    session_id != self.session_id
                    or self._live_capture_connection_sources()
                ):
                    return  # recovered or already moved on
                detail = (
                    "Every capture helper disconnected without a Stop; "
                    f"sealing session {session_id} so recording can start "
                    "again. Canonical audio was still recorded."
                )
                print(f"[sidecar] {detail}", flush=True)
                marker = getattr(self.active_recorder, "mark_processing_fault", None)
                if callable(marker):
                    marker(detail)
                # Deregister BEFORE stopping: the Stop path cancels the
                # watchdog registered for this session, which would otherwise
                # be this very task cancelling itself mid-seal.
                self._orphan_watchdogs.pop(session_id, None)
                await self.handle_command({"type": "stop", "session_id": session_id})
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[sidecar] orphan watchdog failed: {exc!r}", flush=True)
            finally:
                self._orphan_watchdogs.pop(session_id, None)

        self._orphan_watchdogs[session_id] = asyncio.create_task(_watch())

    async def _drain_socket(
        self,
        websocket,
        queue: asyncio.Queue,
        *,
        capture_generation=None,
    ):
        """Read this connection's socket as fast as it delivers.

        Deliberately does no per-message work beyond the enqueue, so the
        websockets receive assembler never fills and never pauses transport
        reading -- that pause is what used to starve the keepalive pong and
        kill long sessions (see the call site).

        When the consumer falls behind the in-memory bound, ``queue`` spills
        the exact wire messages to an ordered anonymous temporary file.  This
        is intentionally different from the downstream ASR queue: audio there
        has already reached canonical PCM, while dropping here happens before
        the recorder. Receive overload therefore trades finite temporary disk
        I/O for data integrity. If that finite budget is exhausted, ingress is
        fenced and the helper's unacknowledged native spool remains recovery
        authority instead of letting this process exhaust canonical storage.
        """
        terminal_error = None
        try:
            async for message in websocket:
                if websocket in getattr(self, "_capture_recv_cutoff", set()):
                    # Stop timed out waiting for EOS. The finite prefix already
                    # queued remains authoritative; later transport bytes do
                    # not gain A ownership and receive no canonical ACK.
                    break
                try:
                    if isinstance(queue, SpoolingRecvQueue) and isinstance(message, str):
                        message = _ReceivedText(message, time.monotonic_ns())
                    queue.put_nowait(message)
                except asyncio.QueueFull:
                    # Compatibility for embedders/tests that still pass a
                    # plain asyncio.Queue. Backpressure is safer than deleting
                    # an already-received authoritative frame. Production uses
                    # SpoolingRecvQueue and never blocks here.
                    await queue.put(message)
        except _WebSocketConnectionClosed:
            pass
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            terminal_error = exc
            with contextlib.suppress(BaseException):
                print(
                    f"[sidecar] receive drain ended: {type(exc).__name__}",
                    flush=True,
                )
            recorder = None
            session_id = None
            with contextlib.suppress(BaseException):
                if callable(capture_generation):
                    recorder, session_id = capture_generation()
                else:
                    recorder, session_id = (self.active_recorder, self.session_id)
            marker = getattr(recorder, "mark_capture_fault", None)
            if callable(marker) and session_id is not None:
                with contextlib.suppress(BaseException):
                    marker(
                        "capture receive spool failed before canonical PCM: "
                        f"{type(exc).__name__}",
                        declared=False,
                    )
        finally:
            if isinstance(queue, SpoolingRecvQueue):
                queue.finish(terminal_error)
            else:
                try:
                    queue.put_nowait(_RECV_EOF)
                except asyncio.QueueFull:
                    # Legacy queue compatibility only. Production termination
                    # is out-of-band and cannot block or spill.
                    await queue.put(_RECV_EOF)

    async def handler(self, websocket):
        try:
            await self._handler_connection(websocket)
        finally:
            # Registration precedes the initial sends and the later receive
            # loop finally. Always retire membership on either early failure.
            self.clients.discard(websocket)

    async def _handler_connection(self, websocket):
        # Log the observed Origin once per connect (best-effort; the request
        # object lives on the connection in websockets 16.x).
        try:
            origin = websocket.request.headers.get("Origin")
            print(f"[sidecar] client origin: {origin}")
        except Exception:
            pass

        if not await self._authenticate(websocket):
            await websocket.close(code=4001, reason="unauthorized")
            print("[sidecar] Rejected unauthorized client")
            return

        # Prepare immutable role authority before this socket can publish a
        # helper hello or mutate capture admission. Bare test/legacy server
        # fixtures may predate these fields, so construction is allowed here;
        # failure closes before any shared protocol state is touched.
        try:
            if type(getattr(self, "_connection_roles", None)) is not dict:
                self._connection_roles = {}
            if type(getattr(self, "_non_observer_connections", None)) is not set:
                self._non_observer_connections = set()
            if type(getattr(self, "_connection_audio_sources", None)) is not dict:
                self._connection_audio_sources = {}
        except BaseException:
            with contextlib.suppress(BaseException):
                await websocket.close(code=1011, reason="connection role unavailable")
            return

        self.clients.add(websocket)
        print(f"[sidecar] Client connected ({len(self.clients)} total)")
        # Report our real current state (loading/ready/error), not an
        # unconditional "ready" — a client connecting mid-load must wait, and a
        # reconnecting client must re-learn that the model is ready.
        # P0-8 (Jul 21 FOLLOW-UP audit): also report whether a recording session
        # is ACTIVE (+ its server-owned session_id). self.status stays "ready"
        # while recording, so a reconnecting client that only saw "ready" would
        # re-issue "start". With an explicit recording/session_id, it resumes and
        # observes instead of recreating the session.
        await self._send_capture_connection_status(websocket)
        # Health protocol: send current component health on connect (ADDITIVE
        # to `status` above) so a client that connects mid-outage sees the
        # real stt/mt/ollama state immediately instead of waiting for the
        # next state-change broadcast, which may never come if nothing
        # changes after it joins.
        await self._send_health_snapshot(websocket)
        if self.model_error:
            await websocket.send(
                generated_protocol.encode_ui_event(
                    error_message(
                        "speech_model_load_failed",
                        _main.speech_load_error_message(self.model_error),
                    )
                )
            )
        elif self.translation_unavailable:
            await websocket.send(
                generated_protocol.encode_ui_event(
                    error_message(
                        "translation_backend_unavailable",
                        getattr(self, "translation_unavailable_error", None)
                        or _main.OLLAMA_ERROR,
                    )
                )
            )

        # U2 (meeting-upgrade-plan): per-connection source tag + wire proto.
        # Defaults match every pre-plan client exactly (mono mic stream, no
        # header) so an old capture binary or the browser getUserMedia path
        # (dev mode, no Tauri) is completely unaffected. A capture binary that
        # sends a "hello" (audiocap/*.swift, proto:2) upgrades this connection
        # to carry an 8-byte little-endian host-time header on every binary
        # frame (U7) — stripped here, not yet consumed by Pipeline (that lands
        # in U3/U7's dual-queue work; this step is pure protocol plumbing).
        conn_source = "mic"
        conn_proto = 1
        conn_is_capture_helper = False
        conn_role = ConnectionRole.UNKNOWN
        conn_clock = "monotonic-ns"
        conn_stream_epoch = None
        conn_helper_backend = None
        conn_last_frame = None
        conn_registered_source = None
        conn_session_snapshot = None
        conn_recorder_snapshot = None
        conn_lane_guard = None
        conn_generation_terminal = None
        conn_preview_generation = None
        preview_bridge = self._capture_preview_bridge()
        conn_legacy_durability_test_bypass = bool(
            os.environ.get("MALBIT_EVAL_MOCK") == "1"
            and getattr(self, "_test_protocol_v3_legacy_durability", False) is True
        )
        frame_session_snapshot = None
        frame_recorder_snapshot = None
        conn_v3_state = CaptureProtocolV3StateMachine()
        last_level_t = 0.0  # MALBIT_LEVEL_MSG throttle (per connection)
        level_task = None
        capture_outbound_open = True
        legacy_receipt_ambiguous = False
        canonical_generation_ambiguous = False
        recovery_notice_task = None
        connection_role_failed = False
        deferred_capture_cancellation = None
        drain_task = None
        drain_cancel_requested = False

        def defer_capture_cancellation(exc: asyncio.CancelledError) -> None:
            """First-wins cancellation latch for the accepted FIFO prefix."""
            nonlocal capture_outbound_open, deferred_capture_cancellation
            nonlocal drain_cancel_requested
            capture_outbound_open = False
            if level_task is not None and not level_task.done():
                level_task.cancel()
            if deferred_capture_cancellation is None:
                deferred_capture_cancellation = exc
            try:
                if websocket not in self._capture_recv_cutoff:
                    self._capture_recv_cutoff.add(websocket)
            except BaseException:
                pass
            task = drain_task
            if task is not None and not task.done() and not drain_cancel_requested:
                drain_cancel_requested = True
                with contextlib.suppress(BaseException):
                    task.cancel()

        def fail_connection_role() -> None:
            """Permanently terminate a socket whose role/owner cannot publish."""
            nonlocal capture_outbound_open, connection_role_failed
            nonlocal drain_cancel_requested
            connection_role_failed = True
            capture_outbound_open = False
            with contextlib.suppress(BaseException):
                self._capture_recv_cutoff.add(websocket)
            task = drain_task
            if task is not None and not task.done() and not drain_cancel_requested:
                drain_cancel_requested = True
                with contextlib.suppress(BaseException):
                    task.cancel()

        async def close_failed_role_connection() -> None:
            """Close a failed role without losing an external cancellation."""
            try:
                await websocket.close(code=1011, reason="connection role unavailable")
            except asyncio.CancelledError as exc:
                defer_capture_cancellation(exc)
            except BaseException:
                pass

        async def await_capture_operation(operation) -> bool:
            """Run one post-publication await behind the cancellation latch."""
            if not capture_outbound_open:
                return False
            try:
                await operation()
                return True
            except asyncio.CancelledError as exc:
                defer_capture_cancellation(exc)
                return False

        async def send_capture_message(
            payload: dict, *, latch_timeout: bool = True
        ) -> bool:
            """Best-effort reverse path that never abandons inbound authority."""
            nonlocal capture_outbound_open
            if not capture_outbound_open:
                return False
            try:
                await asyncio.wait_for(
                    websocket.send(generated_protocol.encode_capture_reply(payload)),
                    timeout=1.0,
                )
                return True
            except asyncio.CancelledError as exc:
                # The current queue item may already own canonical PCM.  Do not
                # let cancellation of its reverse ACK delete later frames/EOS
                # that the socket-drain task already accepted. Atomically stop
                # ingress, make that accepted prefix finite (the drain task's
                # finally appends EOF), consume it below with outbound disabled,
                # then surface cancellation only after queue/session cleanup.
                defer_capture_cancellation(exc)
                return False
            except TimeoutError:
                # Slow, not broken: the caller may retry the idempotent ACK.
                if latch_timeout:
                    capture_outbound_open = False
                return False
            except BaseException:
                capture_outbound_open = False
                return False

        def note_capture_failure(prefix: str, exc: BaseException) -> None:
            """Content-free diagnostics that are never part of admission."""
            try:
                print(f"{prefix}{type(exc).__name__}", flush=True)
            except BaseException:
                pass

        def record_capture_fault_cause(exc, recorder, *, stage: str) -> None:
            """Persist why a lane was fenced: type + bounded message, no audio.

            The packaged app's stderr is /dev/null, so the cause must reach the
            session's events.jsonl and metrics.log.  Never part of admission.
            """
            try:
                row = {
                    "source": str(conn_source),
                    "stage": stage,
                    **_bounded_exception_summary(exc),
                }
                recorder._append_event("capture_fault_cause", row)
                recorder.log_metric(
                    "[capture-fault-cause] " + json.dumps(row, sort_keys=True)
                )
                print(
                    f"[capture] fault cause source={row['source']} stage={stage} "
                    f"{row['exc_type']}: {row['exc_message']}",
                    flush=True,
                )
            except BaseException:
                pass

        def note_capture_commit_retry(exc, recorder, attempt: int) -> None:
            """Content-free note that a commit was replayed instead of fenced."""
            if attempt != 1 and attempt % 20:
                return
            try:
                row = {
                    "source": str(conn_source),
                    "attempt": attempt,
                    **_bounded_exception_summary(exc),
                }
                recorder.log_metric(
                    "[capture-commit-retry] " + json.dumps(row, sort_keys=True)
                )
                print(
                    f"[capture] commit retried source={row['source']} "
                    f"attempt={attempt} {row['exc_type']}",
                    flush=True,
                )
            except BaseException:
                pass

        def observe_capture_performance(event: str, frame, at_ns: int) -> None:
            """Expose exact handler boundaries to an explicitly installed probe.

            Production never installs this observer.  The seam is deliberately
            content-free and best-effort so benchmarking cannot become capture
            authority, backpressure, or a new failure path.  Keeping it inside
            the real handler lets the development harness measure the default
            and literal-1 batching paths at identical boundaries instead of
            timing a copied arbiter decision function.
            """
            observer = getattr(self, "_capture_performance_observer", None)
            if not callable(observer):
                return
            try:
                observer(
                    event=event,
                    at_ns=int(at_ns),
                    session_id=str(getattr(frame, "session_id", "") or ""),
                    source=str(getattr(frame, "source", "") or ""),
                    stream_epoch=int(getattr(frame, "stream_epoch", 0)),
                    sequence=int(getattr(frame, "sequence", -1)),
                )
            except BaseException:
                # Diagnostics may observe capture, never control it.
                pass

        def _consume_abandoned_storage_wait(done) -> None:
            """Retrieve a late result/exception without changing its outcome."""
            with contextlib.suppress(BaseException):
                done.exception()

        async def broadcast_storage_progress(
            *,
            session_id: str,
            episode_id: str,
            status: str,
            operation: str,
            detail: str | None,
        ) -> None:
            """Bounded observational update; never meeting lifecycle authority."""
            session_id = str(session_id or "")
            if not session_id:
                return
            try:
                await asyncio.wait_for(
                    self.broadcast(
                        {
                            "type": "capture_durability_progress",
                            "session_id": session_id,
                            "episode_id": episode_id,
                            "status": status,
                            "operation": operation,
                            "detail": detail,
                        }
                    ),
                    timeout=CAPTURE_DURABILITY_PROGRESS_SEND_SECONDS,
                )
            except asyncio.CancelledError:
                # Cancellation belongs to the task running this observer. It
                # must never be converted into an apparently successful send.
                raise
            except Exception:
                # Observability cannot control canonical storage authority.
                return

        async def begin_storage_progress(
            *, token: object, session_id: str, operation: str
        ) -> None:
            """Register one delayed command and publish a coalesced wait state."""
            lock = getattr(self, "_capture_storage_progress_lock", None)
            if lock is None:
                lock = asyncio.Lock()
                self._capture_storage_progress_lock = lock
            async with lock:
                registry = getattr(self, "_capture_storage_progress", None)
                if registry is None:
                    registry = {}
                    self._capture_storage_progress = registry
                episode = registry.get(session_id)
                if episode is None:
                    episode = {
                        "tokens": set(),
                        "operation": operation,
                        "outcome": "resolved",
                        "episode_id": uuid.uuid4().hex,
                    }
                    registry[session_id] = episode
                episode["tokens"].add(token)
                publish = len(episode["tokens"]) == 1
                episode_id = episode["episode_id"]
            if publish:
                await broadcast_storage_progress(
                    session_id=session_id,
                    episode_id=episode_id,
                    status="waiting",
                    operation=operation,
                    detail=(
                        "Audio is still being saved; waiting for durable "
                        "storage confirmation."
                    ),
                )

        async def finish_storage_progress(
            *, token: object, session_id: str, outcome: str
        ) -> None:
            """Remove one observer token on every terminal waiter outcome."""
            lock = getattr(self, "_capture_storage_progress_lock", None)
            registry = getattr(self, "_capture_storage_progress", None)
            if lock is None or type(registry) is not dict:
                return
            async with lock:
                episode = registry.get(session_id)
                if type(episode) is not dict:
                    return
                if outcome != "resolved":
                    episode["outcome"] = "recovery_required"
                episode["tokens"].discard(token)
                if episode["tokens"]:
                    return
                registry.pop(session_id, None)
                operation = episode["operation"]
                outcome = episode["outcome"]
                episode_id = episode["episode_id"]
            # Completion visibility is detached after the registry mutation.
            # It must not extend the exact durability authority wait or delay
            # the caller's recovery fence/ACK after that decision is known.
            task = asyncio.create_task(
                broadcast_storage_progress(
                    session_id=session_id,
                    episode_id=episode_id,
                    status=outcome,
                    operation=operation,
                    detail=None,
                )
            )
            task.add_done_callback(_consume_capture_storage_task)

        async def await_with_storage_progress(
            wrapped,
            *,
            timeout: float,
            session_id: str,
            operation: str,
            keep_waiting=None,
        ):
            """Run progress beside, never inside, the exact hard authority wait.

            ``keep_waiting`` (frame commits) turns the hard wait into a report
            point: while it returns True the same shielded receipt keeps being
            awaited, so a slow fsync delays the watermark but never fences the
            lane.  It returns False once the connection/generation is gone, so
            teardown stays bounded.
            """
            timeout = float(timeout)
            progress_token = object()
            loop = asyncio.get_running_loop()

            async def report_if_slow() -> None:
                await asyncio.sleep(
                    min(timeout, float(CAPTURE_DURABILITY_PROGRESS_WAIT_SECONDS))
                )
                if not wrapped.done():
                    await begin_storage_progress(
                        token=progress_token,
                        session_id=session_id,
                        operation=operation,
                    )

            started = loop.time()
            progress_task = asyncio.create_task(report_if_slow())
            outcome = "recovery_required"

            async def retire_observer() -> None:
                """Join the reporter, then retire its token exactly once."""
                cancelled_locally = False
                if not progress_task.done():
                    cancelled_locally = progress_task.cancel()
                observer_cancelled = False
                try:
                    await progress_task
                except asyncio.CancelledError:
                    observer_cancelled = not cancelled_locally
                except Exception:
                    # A non-cancellation observer failure cannot own storage.
                    pass
                finally:
                    await finish_storage_progress(
                        token=progress_token,
                        session_id=session_id,
                        outcome=outcome,
                    )
                if observer_cancelled:
                    raise asyncio.CancelledError

            async def retire_despite_repeated_cancellation() -> None:
                """Shield token retirement, then restore every extra cancel."""
                cleanup = asyncio.create_task(retire_observer())
                current = asyncio.current_task()
                repeated = 0
                try:
                    while True:
                        try:
                            await asyncio.shield(cleanup)
                            return cleanup.result()
                        except asyncio.CancelledError:
                            if cleanup.done():
                                return cleanup.result()
                            repeated += 1
                            if current is not None:
                                current.uncancel()
                finally:
                    if current is not None:
                        for _ in range(repeated):
                            current.cancel()

            try:
                remaining = timeout - (loop.time() - started)
                if remaining <= 0:
                    raise asyncio.TimeoutError
                while True:
                    try:
                        result = await asyncio.wait_for(
                            asyncio.shield(wrapped), timeout=remaining
                        )
                        break
                    except asyncio.TimeoutError:
                        if keep_waiting is None:
                            raise
                        # A completed receipt may itself have raised TimeoutError.
                        # Read it once, including a success racing the wait timer.
                        if wrapped.done():
                            result = wrapped.result()
                            break
                        if not keep_waiting():
                            raise
                        remaining = timeout
                outcome = "resolved"
                return result
            finally:
                # The shielded receipt remains untouched. Token retirement is
                # separately shielded so repeated handler cancellation cannot
                # strand a false in-progress episode behind the progress lock.
                await retire_despite_repeated_cancellation()

        async def await_storage_future(
            future,
            *,
            session_id: str,
            operation: str,
            timeout: float | None = None,
            keep_waiting=None,
            settle=None,
        ):
            """Bound the loop wait without cancelling accepted disk authority."""
            if timeout is None:
                timeout = CAPTURE_DURABILITY_COMMAND_WAIT_SECONDS
            wrapped = asyncio.wrap_future(future)
            wrapped.add_done_callback(_consume_abandoned_storage_wait)
            if settle is not None:
                wrapped = settle(wrapped)
            return await await_with_storage_progress(
                wrapped,
                timeout=timeout,
                session_id=session_id,
                operation=operation,
                keep_waiting=keep_waiting,
            )

        async def ensure_stable_coordinator(recorder, *, session_id: str):
            """Construct one recorder-owned coordinator off the event loop."""
            task = asyncio.create_task(
                asyncio.to_thread(recorder.ensure_capture_durability)
            )
            task.add_done_callback(_consume_abandoned_storage_wait)
            return await await_with_storage_progress(
                task,
                timeout=CAPTURE_DURABILITY_READY_WAIT_SECONDS,
                session_id=session_id,
                operation="coordinator_startup",
            )

        async def publish_capture_recovery_notice(guard, terminal) -> None:
            # Observational only: the exact generation was already fenced before
            # this task was allocated. A delayed old owner cannot warn a new one.
            registry = self._capture_authority_registry
            if (
                self.session_id != terminal.session_id
                or self.active_recorder is not terminal.recorder
                or registry.lane_guards.get((terminal.session_id, terminal.source)) is not guard
                or registry.terminals.get((terminal.session_id, terminal.source, terminal.stream_epoch)) is not terminal
                or guard.state is not CaptureAuthorityState.RECOVERY_REQUIRED
                or terminal.state is not CaptureAuthorityState.RECOVERY_REQUIRED
            ):
                return
            try:
                await asyncio.wait_for(self.broadcast(error_message(
                    "capture_recovery_required",
                    CAPTURE_RECOVERY_NOTICE_TEXT,
                    session_id=terminal.session_id,
                    source=terminal.source,
                    stream_epoch=terminal.stream_epoch,
                )), timeout=CAPTURE_DURABILITY_PROGRESS_SEND_SECONDS)
            except Exception:
                pass

        def freeze_canonical_generation_ambiguity(
            exc: BaseException | None = None,
            *,
            detail: str = (
                "canonical append disposition ambiguous; helper reconciliation required"
            ),
        ) -> None:
            """Fence an append whose exact disposition was not typed.

            The admitted v3 cursor is intentionally retained: rolling it back
            could append the same logical frame twice.  Every later accepted
            FIFO record is discarded without validation or ingest while the
            helper's unacknowledged spool remains recovery authority.
            """
            nonlocal capture_outbound_open, canonical_generation_ambiguous
            nonlocal recovery_notice_task
            nonlocal legacy_receipt_ambiguous, drain_cancel_requested
            nonlocal deferred_capture_cancellation
            nonlocal conn_lane_guard, conn_generation_terminal
            nonlocal conn_legacy_durability_test_bypass
            nonlocal conn_preview_generation
            # This is the only authoritative transition in the fault path.
            # Both objects were registered before shared admission, so these
            # slot writes allocate nothing and cannot be defeated by a broken
            # compatibility set/map/evidence writer.
            authority_frozen = self._require_capture_recovery_authority(
                conn_lane_guard, conn_generation_terminal
            )
            canonical_generation_ambiguous = True
            legacy_receipt_ambiguous = True
            capture_outbound_open = False
            if level_task is not None and not level_task.done():
                level_task.cancel()
            with contextlib.suppress(BaseException):
                preview_bridge.retire_generation(
                    conn_preview_generation,
                    capture_preview.CapturePreviewAbortReason.STORAGE_AMBIGUOUS,
                )
            conn_preview_generation = None
            if (
                isinstance(exc, asyncio.CancelledError)
                and deferred_capture_cancellation is None
            ):
                deferred_capture_cancellation = exc
            try:
                self._capture_recv_cutoff.add(websocket)
            except BaseException:
                pass
            try:
                fenced_session = (
                    frame_session_snapshot or conn_session_snapshot or self.session_id
                )
                if fenced_session and conn_source in ("mic", "system"):
                    lane_fences = getattr(self, "_capture_lane_fences", None)
                    if lane_fences is None:
                        lane_fences = set()
                        self._capture_lane_fences = lane_fences
                    lane_fences.add((str(fenced_session), str(conn_source)))
            except BaseException:
                pass
            # Wake Stop with an exact negative terminal rather than making it
            # wait for a healthy EOS that this fenced lane must not accept.
            try:
                terminal = conn_generation_terminal
                if terminal is not None:
                    key = (
                        terminal.session_id,
                        terminal.source,
                        terminal.stream_epoch,
                    )
                    terminal_row = {
                        "status": "recovery_required",
                        "session_id": terminal.session_id,
                        "source": terminal.source,
                        "stream_epoch": terminal.stream_epoch,
                        "final_sample_count": None,
                        "sequence": None,
                        "dropped_chunks": None,
                    }
                    token_rows = getattr(self, "_capture_eos_by_token", None)
                    if token_rows is None:
                        token_rows = {}
                        self._capture_eos_by_token = token_rows
                    token_rows[key] = terminal_row
                    self._capture_eos[terminal.source] = terminal_row
                    self._capture_eos_events[terminal.source].set()
            except BaseException:
                pass
            task = drain_task
            try:
                if task is not None and not task.done() and not drain_cancel_requested:
                    drain_cancel_requested = True
                    task.cancel()
            except BaseException:
                pass
            try:
                marker = getattr(
                    frame_recorder_snapshot or conn_recorder_snapshot,
                    "mark_capture_fault",
                    None,
                )
                if callable(marker):
                    fault_detail = detail
                    if (
                        conn_helper_backend == "wasapi"
                        and "reconciliation required" in detail
                    ):
                        fault_detail = (
                            "canonical capture failed ambiguously on a helper "
                            "without a durable spool; audio loss is unrecoverable"
                        )
                    marker(fault_detail, declared=False)
            except BaseException:
                pass
            if not authority_frozen:
                # Missing prepublication after any shared mutation is itself an
                # unrecoverable authority failure.  Do not attempt to repair it
                # by allocating a late guard; Stop treats a missing v3 guard as
                # nonterminal below.
                with contextlib.suppress(BaseException):
                    marker = getattr(
                        frame_recorder_snapshot or conn_recorder_snapshot,
                        "mark_capture_fault",
                        None,
                    )
                    if callable(marker):
                        marker(
                            "capture authority was unavailable at an ambiguous "
                            "canonical boundary",
                            declared=False,
                        )
            if authority_frozen and recovery_notice_task is None and conn_generation_terminal is not None:
                with contextlib.suppress(BaseException):
                    recovery_notice_task = asyncio.create_task(
                        publish_capture_recovery_notice(conn_lane_guard, conn_generation_terminal)
                    )
                    recovery_notice_task.add_done_callback(_consume_capture_storage_task)
            if isinstance(exc, asyncio.CancelledError):
                try:
                    current = asyncio.current_task()
                    if current is not None and current.cancelling():
                        current.uncancel()
                except BaseException:
                    pass

        async def commit_stable_v3_frame(
            frame, audio, recorder, *, entered_ns: int, alignment_state,
            alignment_unavailable, staged_intent=None, previous_writer=None, grouped=False,
        ):
            """Commit exact PCM/HWM authority and project it once, or fence.

            No exception after ``commit_frame`` submission rolls protocol state
            back.  A timed-out/cancelled waiter cannot know whether its
            non-cancelling command committed, and a projection exception occurs
            strictly after a typed stable receipt; both cases retain the helper
            spool and close this lane to all later frames without an ACK.
            """
            terminal = conn_generation_terminal
            guard = conn_lane_guard

            def assert_lane_authority() -> None:
                if (
                    type(terminal) is not CaptureGenerationTerminal
                    or type(guard) is not CaptureLaneGuard
                    or terminal.admitted is not True
                    or terminal.durability_admitted is not True
                    or terminal.recorder is not recorder
                    or guard.recorder is not recorder
                    or terminal.session_id != str(frame.session_id)
                    or terminal.source != str(frame.source)
                    or terminal.stream_epoch != int(frame.stream_epoch)
                    or terminal.owner is not websocket
                    or guard.state is not CaptureAuthorityState.OPEN
                    or terminal.state is not CaptureAuthorityState.OPEN
                ):
                    raise capture_durability.CaptureDurabilityValidationError(
                        "capture frame lost exact durable lease authority"
                    )

            try:
                assert_lane_authority()
                coordinator = terminal.durability_coordinator
                if coordinator is None or coordinator is not getattr(
                    recorder, "_capture_durability", None
                ):
                    raise capture_durability.CaptureDurabilityValidationError(
                        "capture frame lost its recorder-owned coordinator"
                    )
                snapshot = coordinator.last_snapshot
                lane = snapshot.mic if frame.source == "mic" else snapshot.system
                canonical_start = int(lane.canonical_sample_end)
                # The HWM wire range is cumulative coverage, not merely the
                # payload's header range. A declared helper gap advances from
                # the prior durable endpoint through the new frame end while
                # timeline alignment places the corresponding zero prefix in
                # canonical PCM. Partial overlap analogously advances only to
                # the new end. The separately validated protocol frame retains
                # its exact header start in capture_meta/evidence.
                wire_start = int(lane.helper_wire_sample_end)
                wire_end = int(frame.start_sample) + int(frame.frame_count)
                payload = audio.bytes
                intent = capture_durability.CaptureFrameIntent(
                    session_id=str(frame.session_id),
                    recorder_incarnation=str(recorder.recorder_incarnation),
                    source=str(frame.source),
                    stream_epoch=int(frame.stream_epoch),
                    lease_incarnation=terminal.lease_incarnation,
                    sequence=int(frame.sequence),
                    helper_wire_sample_start=wire_start,
                    helper_wire_sample_end=wire_end,
                    canonical_sample_start=canonical_start,
                    canonical_sample_end=canonical_start + len(audio),
                    canonical_pcm=payload,
                    alignment=alignment_state,
                    alignment_unavailable=alignment_unavailable,
                )
                if grouped:
                    intent = staged_intent
                    canonical_start = intent.canonical_sample_start
                    wire_start = intent.helper_wire_sample_start
                elif staged_intent is not None and intent != staged_intent:
                    raise capture_durability.CaptureDurabilityValidationError(
                        "staged capture intent differs from current durable authority"
                    )
                live_batch_arbiter = None if grouped else self._capture_live_batch_arbiter(
                    recorder, coordinator
                )
                # A bookkeeping commit must never stop the stream.  A slow
                # receipt is only reported (never abandoned), and a failure
                # that provably committed nothing (queue full, or PCM rolled
                # back by the worker) is resubmitted unchanged once storage
                # is ready again.  Anything else is a real authority loss.
                attempt = 0
                validation_retries = 0
                retry_deadline = None

                def commit_wait_continues() -> bool:
                    # Keep waiting only while this exact connection and
                    # generation can still use the receipt.
                    return (
                        deferred_capture_cancellation is None
                        and not canonical_generation_ambiguous
                        and self.session_id == frame.session_id
                        and self.active_recorder is recorder
                    )

                def retryable(exc: BaseException) -> bool:
                    nonlocal validation_retries
                    if isinstance(
                        exc,
                        (
                            capture_durability.CaptureDurabilityCommitError,
                            capture_durability.CaptureDurabilityQueueFull,
                            capture_live_batch.LiveCaptureBatchQueueFull,
                        ),
                    ):
                        return True
                    # Pipelined grouped frames fail exact-start validation
                    # (nothing committed) when an earlier frame was rolled
                    # back, or when that frame's replay lands in the worker
                    # queue behind them.  Replay after the predecessor settles;
                    # a persistent mismatch is still a real authority loss.
                    if (
                        grouped
                        and isinstance(
                            exc, capture_durability.CaptureDurabilityValidationError
                        )
                        and validation_retries < 3
                    ):
                        validation_retries += 1
                        return True
                    return False

                while True:
                    if live_batch_arbiter is None:
                        try:
                            future = (coordinator.commit_grouped_frame(intent) if grouped
                                      else coordinator.commit_frame(intent))
                        except Exception as submit_exc:
                            # Rejected at admission (e.g. queue full): nothing
                            # was submitted, so replaying is exact.
                            if not retryable(submit_exc):
                                raise
                            receipt = _CommitRetry(submit_exc)
                        else:
                            receipt = await await_storage_future(
                                future,
                                session_id=frame.session_id,
                                operation="frame_commit",
                                keep_waiting=commit_wait_continues,
                                settle=lambda wrapped: _settle_retryable_commit(
                                    wrapped, retryable
                                ),
                            )
                    else:
                        # Only an exact native 40 ms dual-lane frame may enter
                        # the pairing window. Every other frame takes the same
                        # singleton durability path through the arbiter so its
                        # receipt latency is still measured honestly.
                        eligible = bool(
                            {"mic", "system"}.issubset(self._capture_expected)
                            and int(frame.frame_count) == _main.CAPTURE_FRAME_SAMPLES
                            and int(frame.frame_count) == 640
                            and len(audio) == 640
                        )
                        live_future = live_batch_arbiter.offer(
                            coordinator,
                            intent,
                            eligible=eligible,
                            entered_ns=entered_ns,
                        )
                        live_future.add_done_callback(_consume_abandoned_storage_wait)
                        receipt = await await_with_storage_progress(
                            _settle_retryable_commit(live_future, retryable),
                            timeout=CAPTURE_DURABILITY_COMMAND_WAIT_SECONDS,
                            session_id=frame.session_id,
                            operation="frame_commit_batch",
                            keep_waiting=commit_wait_continues,
                        )
                    if type(receipt) is not _CommitRetry:
                        break
                    attempt += 1
                    now = asyncio.get_running_loop().time()
                    if retry_deadline is None:
                        retry_deadline = now + CAPTURE_COMMIT_RETRY_BUDGET_SECONDS
                    elif now > retry_deadline:
                        raise receipt.exc
                    note_capture_commit_retry(receipt.exc, recorder, attempt)
                    await asyncio.sleep(min(0.05 * (2 ** min(attempt, 5)), 1.0))
                    if previous_writer is not None:
                        # Keep exact order: replay only behind the frame that
                        # precedes this one on the same lane.
                        with contextlib.suppress(Exception):
                            await asyncio.shield(previous_writer)
                    if canonical_generation_ambiguous:
                        return None
                    assert_lane_authority()
            except asyncio.CancelledError as exc:
                defer_capture_cancellation(exc)
                freeze_canonical_generation_ambiguity(
                    exc,
                    detail=(
                        "stable capture commit wait was cancelled; exact HWM "
                        "read-back is required"
                    ),
                )
                return None
            except BaseException as exc:
                record_capture_fault_cause(exc, recorder, stage="hwm_commit")
                freeze_canonical_generation_ambiguity(
                    exc,
                    detail=(
                        "stable capture commit was not publishable; helper "
                        "reconciliation required"
                    ),
                )
                note_capture_failure("[capture] stable HWM commit failed: ", exc)
                return None

            try:
                if (
                    type(receipt) is not capture_durability.StableCaptureReceipt
                    or not capture_hwm.receipt_contract_valid(
                        receipt.durability_profile, receipt.power_loss_contract
                    )
                    or receipt.authority_backend is not coordinator.authority_backend
                    or receipt.receipt_mode is not coordinator.receipt_mode
                    or receipt.session_id != str(frame.session_id)
                    or receipt.recorder_incarnation
                    != str(recorder.recorder_incarnation)
                    or receipt.source != str(frame.source)
                    or receipt.stream_epoch != int(frame.stream_epoch)
                    or receipt.lease_incarnation != terminal.lease_incarnation
                    or receipt.sequence != int(frame.sequence)
                    or receipt.helper_wire_sample_start != wire_start
                    or receipt.helper_wire_sample_end != wire_end
                    or receipt.canonical_sample_start != canonical_start
                    or receipt.canonical_sample_end != canonical_start + len(audio)
                    or receipt.canonical_byte_end != receipt.canonical_sample_end * 2
                ):
                    raise capture_durability.CaptureDurabilityValidationError(
                        "stable capture receipt failed exact read-back"
                    )
                verified_ns = time.monotonic_ns()
                observe_capture_performance(
                    "stable_receipt_verified",
                    frame,
                    verified_ns,
                )
                if previous_writer is not None:
                    await asyncio.shield(previous_writer)
                if canonical_generation_ambiguous:
                    return None
                recorder.project_stable_capture_receipt(receipt, audio)
                observe_capture_performance(
                    "stable_projection_published",
                    frame,
                    time.monotonic_ns(),
                )
            except asyncio.CancelledError as exc:
                defer_capture_cancellation(exc)
                freeze_canonical_generation_ambiguity(
                    exc,
                    detail=(
                        "stable capture projection was cancelled after HWM; "
                        "exact recovery required"
                    ),
                )
                return None
            except BaseException as exc:
                record_capture_fault_cause(exc, recorder, stage="projection")
                freeze_canonical_generation_ambiguity(
                    exc,
                    detail=(
                        "stable capture projection failed after HWM; exact "
                        "recovery required"
                    ),
                )
                note_capture_failure("[capture] post-HWM projection failed: ", exc)
                return None
            return receipt, verified_ns

        async def acknowledge_capture_frame(
            frame, *, disposition: str = "canonical"
        ) -> bool:
            """Acknowledge one exact protocol-v3 range after it is handled.

            This is connection-local (not a broadcast) and additive: legacy
            clients never receive it.  The native helper records the highest
            observed sequence/sample end plus the disposition in its immutable
            epoch ledger. ``canonical`` is sent only after canonical PCM has
            been handled. Legitimate stale-session/epoch drops are transport
            acks with an explicit non-canonical disposition, so the helper can
            survive them while its ledger remains unclean and recoverable.
            """
            if frame.protocol != 3:
                return True
            if disposition not in {
                "canonical",
                "stale_session_drop",
                "stale_epoch_drop",
            }:
                raise ValueError("invalid capture acknowledgement disposition")
            return await send_capture_message(
                {
                    "type": "audio_frame_ack",
                    "session_id": frame.session_id,
                    "source": conn_source,
                    "stream_epoch": frame.stream_epoch,
                    "sequence": frame.sequence,
                    "sample_end": frame.start_sample + frame.frame_count,
                    "disposition": disposition,
                },
                latch_timeout=False,
            )

        async def broadcast_capture_level(payload, session_id, recorder) -> None:
            if (
                capture_outbound_open
                and self.session_id == session_id
                and self.active_recorder is recorder
            ):
                with contextlib.suppress(Exception):
                    async with asyncio.timeout(0.25):
                        await self.broadcast(payload)

        async def acknowledge_canonical_frame(frame, level_payload=None) -> bool:
            """ACK one exact stable append, then emit optional telemetry."""
            nonlocal level_task, capture_outbound_open
            session_id = frame.session_id if frame.protocol == 3 else self.session_id
            recorder = self.active_recorder
            delivered = await acknowledge_capture_frame(frame)
            for _ in range(CAPTURE_FRAME_ACK_ATTEMPTS - 1):
                if (
                    delivered is True
                    or not capture_outbound_open
                    or deferred_capture_cancellation is not None
                ):
                    break
                delivered = await acknowledge_capture_frame(frame)
            if delivered is not True and capture_outbound_open:
                capture_outbound_open = False  # reverse path exhausted
            if (
                frame.protocol == 3
                and delivered is not True
                and not conn_legacy_durability_test_bypass
                and deferred_capture_cancellation is None
                and not connection_role_failed
                and not canonical_generation_ambiguous
            ):
                # The frame is already durable (verified stable receipt); only
                # the reverse ACK was lost. The helper records that as a skipped
                # ACK in its own ledger and keeps capturing, so this must never
                # fence the lane or refuse the helper's next epoch. Keep
                # processing the frame so captions continue.
                print("[capture] frame ACK not delivered; capture continues", flush=True)
                return True
            if (
                frame.protocol == 3
                and delivered is not True
                and not conn_legacy_durability_test_bypass
            ):
                with contextlib.suppress(BaseException):
                    preview_bridge.retire_generation(
                        conn_preview_generation,
                        capture_preview.CapturePreviewAbortReason.ACK_FAILED,
                    )
                freeze_canonical_generation_ambiguity(
                    detail=(
                        "stable capture receipt was committed but its helper "
                        "ACK was not delivered; exact recovery required"
                    ),
                )
                return False
            if (
                delivered is True
                and level_payload is not None
                and capture_outbound_open
                and (level_task is None or level_task.done())
            ):
                # A stalled UI must not delay capture or queue more meter sends.
                level_task = asyncio.create_task(broadcast_capture_level(
                    {**level_payload, "session_id": session_id}, session_id, recorder
                ))
            return delivered

        def _note_canonical_receipt_best_effort(frame, reconciliation, recorder) -> None:
            """Implementation behind the unconditional receipt boundary."""
            nonlocal conn_last_frame
            previous = conn_last_frame
            conn_last_frame = frame
            try:
                self._capture_raw_accepted_samples[conn_source] = (
                    self._capture_raw_accepted_samples.get(conn_source, 0)
                    + frame.frame_count
                )
                if reconciliation is not None:
                    self._note_capture_reconciliation(conn_source, reconciliation)
            except Exception as exc:
                print(f"[capture] receipt counters skipped: {exc}", flush=True)
            try:
                fault_reasons = self._capture_frame_faults(conn_source, frame, previous)
                if reconciliation is not None:
                    fault_reasons.extend(reconciliation.reasons)
                    fault_reasons = list(dict.fromkeys(fault_reasons))
                if not fault_reasons:
                    return
                print(
                    f"[capture] {conn_source} continuity: {','.join(fault_reasons)}",
                    flush=True,
                )
                detail = (
                    f"{conn_source} authoritative audio discontinuity: "
                    f"{','.join(fault_reasons)}"
                )
                fault_declared = self._fault_is_declared_discontinuity(fault_reasons)
                if not fault_declared:
                    self._capture_fault_all_declared = False
                if detail not in self._capture_faults:
                    self._capture_faults.append(detail)
                if isinstance(recorder, _main.DurableSessionRecorder):
                    try:
                        recorder._append_event(
                            "capture_discontinuity",
                            {
                                "channel": conn_source,
                                "sequence": frame.sequence,
                                "start_sample": frame.start_sample,
                                "reasons": fault_reasons,
                                "flags": frame.flags,
                                "reconciliation": (
                                    reconciliation.as_dict()
                                    if reconciliation is not None
                                    else None
                                ),
                            },
                        )
                        if recorder.dir is not None:
                            recorder.mark_capture_fault(detail, declared=fault_declared)
                    except Exception as exc:
                        print(
                            f"[capture] discontinuity evidence skipped: {exc}",
                            flush=True,
                        )
            except Exception as exc:
                print(f"[capture] continuity diagnostics skipped: {exc}", flush=True)

        def note_canonical_receipt(frame, reconciliation, recorder=None) -> None:
            """Run every receipt diagnostic behind a no-throw boundary.

            PCM and its exact sample count already committed before this is
            called. Even recovery logging, formatting, stdout flush, custom
            diagnostic mappings, or a process-control-shaped BaseException
            must not make protocol treat that frame as unadmitted.
            """
            try:
                _note_canonical_receipt_best_effort(
                    frame, reconciliation, recorder if recorder is not None else frame_recorder_snapshot
                )
            except BaseException:
                pass

        def note_committed_count_mismatch(
            recorder,
            channel: str,
            before: int | None,
            frame_samples: int,
        ) -> None:
            """Advisory read-back that cannot revoke a returned receipt."""
            if before is None:
                return
            try:
                after = int(recorder._sample_counts.get(channel, 0))
                if after == before + frame_samples:
                    return
                marker = getattr(recorder, "mark_capture_fault", None)
                if callable(marker):
                    marker(
                        f"{channel} committed receipt count read-back "
                        "was inconsistent; canonical append retained",
                        declared=False,
                    )
            except BaseException:
                pass

        def note_alignment_fallback(recorder, channel: str) -> None:
            """Best-effort post-receipt alignment evidence."""
            try:
                marker = getattr(recorder, "mark_capture_fault", None)
                if callable(marker):
                    marker(
                        f"{channel} alignment fallback retained native canonical PCM",
                        declared=False,
                    )
            except BaseException:
                pass

        post_receipt_skips = 0

        def skip_frame_processing_after_receipt(exc, recorder=None) -> None:
            """A post-receipt processing failure costs that one frame, never the lane.

            Canonical PCM is already durable and ACKed. Owner rule: recording
            and ASR never stop for a processing exception, so the pipeline and
            the channel stay live and only this frame skips live ASR (the
            timeline gap is detected downstream from absolute positions). Only
            the exception TYPE is logged; never audio or text.
            """
            nonlocal post_receipt_skips
            post_receipt_skips += 1
            if post_receipt_skips != 1 and post_receipt_skips % 50:
                return
            try:
                target_recorder = (
                    recorder if recorder is not None else frame_recorder_snapshot
                )
                row = {
                    "source": str(conn_source),
                    "stage": "post_receipt_processing",
                    "exc_type": type(exc).__name__,
                    "skipped_frames": post_receipt_skips,
                }
                target_recorder._append_event("post_receipt_processing_skipped", row)
                target_recorder.log_metric(
                    "[post-receipt-processing-skipped] "
                    + json.dumps(row, sort_keys=True)
                )
                print(
                    f"[sidecar] {conn_source} frame processing skipped after "
                    f"canonical receipt: {row['exc_type']}",
                    flush=True,
                )
            except BaseException:
                pass

        def degrade_processing_after_receipt(target, detail: str, recorder=None) -> None:
            """Keep canonical capture alive after fallible post-write work."""
            with contextlib.suppress(BaseException):
                self._capture_only_channels.add(conn_source)
            with contextlib.suppress(BaseException):
                marker = getattr(
                    recorder if recorder is not None else frame_recorder_snapshot,
                    "mark_processing_fault", None,
                )
                if callable(marker):
                    marker(
                        f"{conn_source} live processing failed after canonical "
                        "capture; exact PCM remains queued for recovery"
                    )
            with contextlib.suppress(BaseException):
                self._abort_pipeline_processing_only(target)
            with contextlib.suppress(BaseException):
                print(
                    f"[sidecar] {conn_source} processing degraded after "
                    f"canonical receipt: {detail}",
                    flush=True,
                )

        def snapshot_audio_timeline():
            """Capture the mutable alignment cursor before receipt admission."""
            timeline = self._audio_timeline
            mapping_names = (
                "cursors",
                "pad_events",
                "drop_events",
                "pad_samples_total",
                "drop_samples_total",
                "raw_samples_total",
                "zero_samples_total",
                "zero_run_events",
                "zero_run_largest_samples",
                "near_silent_chunks_total",
                "total_chunks",
                "_health_degraded",
            )
            return {
                "origin_100ns": getattr(timeline, "origin_100ns", None),
                "mappings": {
                    name: dict(getattr(timeline, name, {})) for name in mapping_names
                },
                "health_windows": {
                    key: collections.deque(value)
                    for key, value in getattr(timeline, "_health_windows", {}).items()
                },
                "trace_lines_written": getattr(timeline, "_trace_lines_written", 0),
                "trace_disabled": getattr(timeline, "_trace_disabled", False),
            }

        def rollback_audio_timeline(snapshot) -> None:
            if snapshot is None:
                return
            timeline = self._audio_timeline
            timeline.origin_100ns = snapshot["origin_100ns"]
            for name, value in snapshot["mappings"].items():
                target = getattr(timeline, name, None)
                if isinstance(target, dict):
                    target.clear()
                    target.update(value)
            windows = getattr(timeline, "_health_windows", None)
            if isinstance(windows, dict):
                windows.clear()
                windows.update(
                    {
                        key: collections.deque(value)
                        for key, value in snapshot["health_windows"].items()
                    }
                )
            timeline._trace_lines_written = snapshot["trace_lines_written"]
            timeline._trace_disabled = snapshot["trace_disabled"]

        def rollback_v3_frame(snapshot) -> bool:
            """Undo protocol cursor admission when canonical PCM did not land."""
            if snapshot is None:
                return True
            try:
                (
                    registry,
                    key,
                    prior_present,
                    prior_frame,
                    pending,
                    pending_was_required,
                    machine,
                    machine_values,
                    timeline_snapshot,
                ) = snapshot
                if prior_present:
                    registry._last_frame_by_stream[key] = prior_frame
                else:
                    registry._last_frame_by_stream.pop(key, None)
                if pending_was_required:
                    registry._requires_discontinuity.add(pending)
                else:
                    registry._requires_discontinuity.discard(pending)
                (
                    machine.state,
                    machine.last_sequence,
                    machine.last_sample_end,
                    machine._last_frame,
                ) = machine_values
                rollback_audio_timeline(timeline_snapshot)
                registry_exact = (
                    key in registry._last_frame_by_stream
                ) is prior_present and (
                    not prior_present
                    or registry._last_frame_by_stream.get(key) is prior_frame
                )
                pending_exact = (
                    pending in registry._requires_discontinuity
                ) is pending_was_required
                machine_exact = (
                    machine.state,
                    machine.last_sequence,
                    machine.last_sample_end,
                    machine._last_frame,
                ) == machine_values
                timeline_exact = snapshot_audio_timeline() == timeline_snapshot
                if not (
                    registry_exact
                    and pending_exact
                    and machine_exact
                    and timeline_exact
                ):
                    raise RuntimeError(
                        "capture protocol rollback did not restore exact state"
                    )
                return True
            except BaseException as exc:
                freeze_canonical_generation_ambiguity(
                    exc,
                    detail=(
                        "capture protocol rollback was ambiguous; helper "
                        "reconciliation required"
                    ),
                )
                return False

        # 2026-07-31 (P0, root cause of the ~50s mid-meeting disconnect):
        # this loop used to iterate `websocket` directly and do all of its
        # per-frame work (protocol validation, routing, canonical PCM writes,
        # pipeline handoff) inline between iterations. Under sustained real
        # audio the producer outruns that body, so websockets' receive
        # assembler hits `max_queue` and applies backpressure by PAUSING
        # transport reading -- which stops delivery of *every* incoming
        # frame, control frames included. The server's own keepalive pong
        # therefore never arrives, and `ping_interval=30` + `ping_timeout=10`
        # kills the connection at ~40s with a completely idle event loop
        # (which is exactly why sampling the loop only ever showed it parked
        # in select(), and why the bug reproduced with the replay harness's
        # trace output sent to /dev/null).
        #
        # Fix: drain the socket promptly into a RAM-bounded, finite spooling
        # queue, so pongs keep flowing through ordinary overload. The spool
        # preserves text/binary/EOF wire order and disappears as soon as the
        # consumer catches up. Its hard byte ceiling fails the generation
        # closed while the helper retains every unacknowledged suffix frame.
        recv_queue = SpoolingRecvQueue(
            max_in_memory=WS_RECV_QUEUE_MAX,
            max_spool_bytes=WS_RECV_SPOOL_MAX_BYTES,
        )
        self._capture_recv_queues[websocket] = recv_queue
        drain_task = asyncio.create_task(
            self._drain_socket(
                websocket,
                recv_queue,
                capture_generation=lambda: (
                    conn_recorder_snapshot or self.active_recorder,
                    conn_session_snapshot or self.session_id,
                ),
            )
        )
        self._capture_recv_producers[websocket] = drain_task
        queue_iter = _iter_queue(recv_queue, transferable=True)

        frame_writer = None
        writer_end = None
        outstanding_frame_writers = set()

        async def drain_frame_writer() -> None:
            nonlocal frame_writer, writer_end
            task = frame_writer
            if task is None:
                return
            cancelled = None
            try:
                while True:
                    try:
                        await asyncio.shield(task)
                        break
                    except asyncio.CancelledError as exc:
                        if cancelled is None:
                            cancelled = exc
                            freeze_canonical_generation_ambiguity(exc)
                        if task.done():
                            break
                if cancelled is not None:
                    raise cancelled
            finally:
                frame_writer = None
                writer_end = None

        async def run_frame_writer(operation, finish_lease, previous_writer) -> None:
            try:
                await operation
            except BaseException as exc:
                freeze_canonical_generation_ambiguity(exc)
                raise
            finally:
                # A fenced writer can return before projection. Keep the
                # drain and its receive lease behind every earlier writer.
                try:
                    if previous_writer is not None:
                        await asyncio.shield(previous_writer)
                finally:
                    finish_lease()

        def projection_options(audio, capture_meta, alignment_fault):
            if not self._dual_active:
                return {"include_asr": True}
            if get_config().aec_enabled:
                samples = audio.float32
                start = capture_meta["timeline_start_sample"] if alignment_fault is None else None
                native_dsp = getattr(self, "_audio_dsp", None)
                native_cleaned = None
                if native_dsp is not None:
                    if alignment_fault is not None:
                        native_dsp.reset()
                    else:
                        native_cleaned = native_dsp.process(conn_source, samples, capture_meta)
                if conn_source == "system":
                    self._echo_gate.note_system_audio(samples, start_sample=start)
                elif conn_source == "mic":
                    cleaned = self._echo_gate.clean_microphone_audio(samples, start_sample=start)
                    if native_cleaned is not None:
                        cleaned = native_cleaned
                    if cleaned is not None:
                        return {"include_asr": True, "echo_filtered_audio": cleaned}
                    if self._echo_gate.is_echo(samples, start_sample=start):
                        # Keep the VAD clock continuous across suppressed echo.
                        return {
                            "include_draft": False,
                            "echo_filtered_audio": np.zeros_like(samples),
                        }
            return {
                "include_asr": conn_source != "system"
                or self._should_ingest_system_audio(audio.float32)
            }

        async def complete_stable_frame(
            frame, audio, recorder, session_id, target, capture_only,
            capture_meta, frame_reconciliation, alignment_fault, level_payload,
            token, entered_ns, alignment_state, alignment_unavailable, staged_intent,
            previous_writer=None, grouped=False,
        ) -> None:
            if self.session_id != session_id or self.active_recorder is not recorder:
                freeze_canonical_generation_ambiguity(
                    detail="capture generation changed before ordered write"
                )
                return
            commit = await commit_stable_v3_frame(
                frame,
                audio,
                recorder,
                entered_ns=entered_ns,
                alignment_state=alignment_state,
                alignment_unavailable=alignment_unavailable,
                staged_intent=staged_intent, previous_writer=previous_writer, grouped=grouped,
            )
            if commit is None:
                preview_bridge.abort(
                    token,
                    capture_preview.CapturePreviewAbortReason.STORAGE_AMBIGUOUS,
                )
                return
            stable_receipt, verified_ns = commit
            note_canonical_receipt(frame, frame_reconciliation, recorder)
            if alignment_fault is not None:
                note_alignment_fallback(
                    recorder, conn_source
                )
            if not await acknowledge_canonical_frame(
                frame, level_payload
            ):
                preview_bridge.abort(
                    token,
                    capture_preview.CapturePreviewAbortReason.ACK_FAILED,
                )
                return
            try:
                if (
                    conn_source == "mic"
                    and alignment_fault is None
                    and not capture_only
                    and self._dual_active
                    and "system" in self._capture_accepted
                    and get_config().aec_enabled
                ):
                    # The microphone is already ACKed. Time spent behind an
                    # earlier writer consumes this frame's reference budget.
                    await self._echo_gate.wait_for_system_through(
                        capture_meta["timeline_start_sample"] + len(audio),
                        deadline_ns=verified_ns + CAPTURE_ECHO_REFERENCE_WAIT_NS,
                    )
            except asyncio.CancelledError as exc:
                defer_capture_cancellation(exc)
            except Exception as exc:
                # Echo-reference wait is advisory; process the frame without it.
                preview_bridge.abort(token, capture_preview.CapturePreviewAbortReason.PREVIEW_FAILED)
                skip_frame_processing_after_receipt(exc, recorder)
            # ACK success is necessary but insufficient: a
            # session/pipeline rotation during that await must
            # revoke A rather than transferring its preview or
            # canonical processing into B.
            try:
                generation_still_exact = (
                    self.session_id == session_id
                    and self.active_recorder is recorder
                    and self._route_frame(conn_source) is target
                    and conn_preview_generation
                    == (
                        token.generation
                        if token is not None
                        else conn_preview_generation
                    )
                )
            except BaseException:
                generation_still_exact = False
            if generation_still_exact is not True:
                preview_bridge.abort(
                    token,
                    capture_preview.CapturePreviewAbortReason.SESSION_ROTATED,
                )
                return
            # Settlement can expose only Pipeline-owned,
            # token-keyed disposable state. It never delays or
            # blocks the canonical post-receipt path.
            preview_bridge.settle(token, stable_receipt)
            if capture_only:
                return
            if deferred_capture_cancellation is not None:
                degrade_processing_after_receipt(
                    target, "capture cancellation drain", recorder
                )
                return
            process_persisted = getattr(
                target, "process_persisted", None
            )
            if not callable(process_persisted):
                degrade_processing_after_receipt(
                    target,
                    "pipeline lacks projection-only processing", recorder,
                )
                return
            try:
                processed = process_persisted(
                    audio,
                    capture_meta=capture_meta,
                    **projection_options(audio, capture_meta, alignment_fault),
                )
                if processed is not True:
                    raise RuntimeError(
                        "post-receipt processing did not admit frame"
                    )
            except BaseException as exc:
                skip_frame_processing_after_receipt(exc, recorder)

        async def _consume_capture_fifo_body():
            nonlocal conn_source, conn_proto, conn_clock, conn_stream_epoch
            nonlocal conn_helper_backend
            nonlocal conn_is_capture_helper
            nonlocal conn_role
            nonlocal conn_session_snapshot, conn_recorder_snapshot
            nonlocal conn_lane_guard, conn_generation_terminal
            nonlocal conn_preview_generation
            nonlocal conn_legacy_durability_test_bypass
            nonlocal conn_registered_source, last_level_t
            nonlocal legacy_receipt_ambiguous
            nonlocal canonical_generation_ambiguous
            nonlocal connection_role_failed
            nonlocal capture_outbound_open
            nonlocal frame_session_snapshot, frame_recorder_snapshot
            nonlocal frame_writer, writer_end
            async for receive_lease in queue_iter:
                message = receive_lease.message
                received_text_ns = None
                if isinstance(message, _ReceivedText):
                    received_text_ns = message.received_ns
                    message = str(message)
                if frame_writer is not None and (
                    not isinstance(message, bytes)
                    or self.session_id != conn_session_snapshot
                    or self.active_recorder is not conn_recorder_snapshot
                ):
                    await drain_frame_writer()
                if connection_role_failed:
                    # Role/source publication is one-shot. Discharge the
                    # already-queued prefix without validation, mutation, or
                    # dispatch; the producer has been cut off above.
                    continue
                if (
                    isinstance(message, bytes)
                    and conn_role in ConnectionRole.AUDIO
                    and conn_registered_source != conn_source
                ):
                    # A typed helper is not an admitted lane until its exact
                    # source membership has been published and read back.
                    fail_connection_role()
                    continue
                if (
                    isinstance(message, bytes)
                    and conn_role not in ConnectionRole.AUDIO
                    and conn_role != ConnectionRole.UI
                ):
                    # A binary-first socket is helper-shaped, never a UI
                    # observer. It has no trustworthy hello/protocol identity,
                    # so latch AUDIO_PENDING and reject every later transition.
                    if conn_role == ConnectionRole.UNKNOWN:
                        if self._publish_connection_role(
                            websocket, ConnectionRole.AUDIO_PENDING
                        ):
                            conn_role = ConnectionRole.AUDIO_PENDING
                            conn_is_capture_helper = True
                        else:
                            fail_connection_role()
                    await drain_frame_writer()
                    await send_capture_message(
                        error_message(
                            "capture_protocol_invalid_transition",
                            "binary capture requires one accepted helper hello",
                            session_id=conn_session_snapshot or self.session_id,
                        )
                    )
                    continue
                if (
                    type(conn_lane_guard) is CaptureLaneGuard
                    and conn_lane_guard.state is CaptureAuthorityState.RECOVERY_REQUIRED
                ):
                    canonical_generation_ambiguous = True
                if canonical_generation_ambiguous:
                    # Do not even validate later frames/EOS: validation advances
                    # registry and state-machine cursors.  The already-accepted
                    # finite queue prefix is discharged without ACK while the
                    # helper spool remains authoritative.
                    continue
                if isinstance(message, bytes):
                    frame_receipt_started_ns = time.monotonic_ns()
                    try:
                        frame_append_ticket = _main.CanonicalAppendTicket(conn_source)
                    except BaseException as exc:
                        # No protocol/timeline/PCM mutation happened yet.
                        if isinstance(exc, asyncio.CancelledError):
                            defer_capture_cancellation(exc)
                        note_capture_failure(
                            "[capture] append ticket preparation failed: ", exc
                        )
                        continue
                    validated_v3_frame = None
                    frame_reconciliation = None
                    v3_frame_snapshot = None
                    looks_like_v3 = (
                        len(message) >= HEADER.size
                        and message[:4] == MAGIC
                        and message[4] == VERSION
                        and int.from_bytes(message[6:8], "little") == HEADER.size
                    )
                    if conn_proto != 3 and looks_like_v3:
                        await drain_frame_writer()
                        await send_capture_message(
                            error_message(
                                "capture_protocol_invalid_transition",
                                "invalid capture protocol-v3 transition: "
                                "expect_hello -> audio",
                                session_id=None,
                            )
                        )
                        continue
                    if conn_proto == 3:
                        try:
                            validated_v3_frame = parse_frame(
                                message,
                                protocol=conn_proto,
                                source=conn_source,
                                proto2_clock=conn_clock,
                            )
                            draining_frame = self._capture_token_is_draining(
                                websocket,
                                conn_source,
                                validated_v3_frame.stream_epoch,
                                validated_v3_frame.session_id,
                            )
                            if (
                                validated_v3_frame.session_id is not None
                                and validated_v3_frame.session_id
                                == getattr(self, "_stopping_session", None)
                                and not draining_frame
                            ):
                                await drain_frame_writer()
                                await send_capture_message(
                                    error_message(
                                        "capture_protocol_invalid_transition",
                                        "capture generation is stopping",
                                        session_id=validated_v3_frame.session_id,
                                    )
                                )
                                continue
                            registry = self._capture_admission
                            key = (
                                str(validated_v3_frame.session_id),
                                validated_v3_frame.source,
                            )
                            pending = (
                                key[0],
                                key[1],
                                validated_v3_frame.stream_epoch,
                            )
                            v3_frame_snapshot = (
                                registry,
                                key,
                                key in registry._last_frame_by_stream,
                                registry._last_frame_by_stream.get(key),
                                pending,
                                pending in registry._requires_discontinuity,
                                conn_v3_state,
                                (
                                    conn_v3_state.state,
                                    conn_v3_state.last_sequence,
                                    conn_v3_state.last_sample_end,
                                    conn_v3_state._last_frame,
                                ),
                                snapshot_audio_timeline(),
                            )
                            frame_reconciliation = (
                                self._capture_admission.validate_audio(
                                    websocket, validated_v3_frame
                                )
                            )
                            conn_v3_state.audio(validated_v3_frame)
                        except BaseException as exc:
                            rollback_v3_frame(v3_frame_snapshot)
                            if isinstance(exc, asyncio.CancelledError):
                                defer_capture_cancellation(exc)
                                continue
                            await drain_frame_writer()
                            await send_capture_message(
                                error_message(
                                    "capture_protocol_invalid_transition",
                                    str(exc),
                                    session_id=conn_v3_state.session_id,
                                )
                            )
                            continue
                    elif conn_source in self._capture_expected:
                        # Browser/dev PCM has no hello/capture_started
                        # handshake.  Its first actual audio buffer is stronger
                        # evidence than process presence, so only then may it
                        # satisfy the declared capture requirement.
                        self._capture_accepted.add(conn_source)
                        await drain_frame_writer()
                        await await_capture_operation(
                            lambda: self._announce_recording_if_capture_accepted(
                                self.session_id
                            )
                        )
                    # B1 fix: route (or drop) this connection's audio via
                    # the unit-tested _route_frame matrix — see its
                    # docstring for why a plain "system connected ->
                    # pipeline_system else pipeline" fallback corrupted the
                    # primary pipeline whenever dual capture wasn't active.
                    try:
                        target = self._route_frame(conn_source)
                        frame_session_snapshot = self.session_id
                        frame_recorder_snapshot = self.active_recorder
                        capture_only = (
                            (
                                self._capture_only_active
                                or conn_source in self._capture_only_channels
                            )
                            and self.session_id is not None
                            and self._has_durable_capture_session(self.session_id)
                            and conn_source in ("mic", "system")
                        )
                        draining_frame = (
                            validated_v3_frame is not None
                            and self._capture_token_is_draining(
                                websocket,
                                conn_source,
                                validated_v3_frame.stream_epoch,
                                validated_v3_frame.session_id,
                            )
                        )
                        generation_open = draining_frame or (
                            self.session_id is not None
                            and self.session_id
                            != getattr(self, "_stopping_session", None)
                        )
                    except BaseException as exc:
                        rollback_v3_frame(v3_frame_snapshot)
                        if isinstance(exc, asyncio.CancelledError):
                            defer_capture_cancellation(exc)
                        note_capture_failure("[capture] frame routing skipped: ", exc)
                        continue
                    if generation_open and (
                        (target is not None and target.recording) or capture_only
                    ):
                        try:
                            frame = validated_v3_frame or parse_frame(
                                message,
                                protocol=conn_proto,
                                source=conn_source,
                                proto2_clock=conn_clock,
                            )
                            observe_capture_performance(
                                "handler_frame_entry",
                                frame,
                                frame_receipt_started_ns,
                            )
                            if (
                                frame.session_id is not None
                                and frame.session_id != self.session_id
                            ):
                                rollback_v3_frame(v3_frame_snapshot)
                                with contextlib.suppress(BaseException):
                                    print(
                                        "[sidecar] dropped stale proto3 frame for "
                                        f"session {frame.session_id}",
                                        flush=True,
                                    )
                                if (
                                    conn_proto == 3
                                    and not conn_legacy_durability_test_bypass
                                ):
                                    freeze_canonical_generation_ambiguity(
                                        detail=(
                                            "active session rotated before stable "
                                            "capture commit"
                                        ),
                                    )
                                else:
                                    await drain_frame_writer()
                                    await acknowledge_capture_frame(
                                        frame,
                                        disposition="stale_session_drop",
                                    )
                                continue
                            if (
                                conn_proto == 3
                                and frame.stream_epoch != conn_stream_epoch
                            ):
                                rollback_v3_frame(v3_frame_snapshot)
                                with contextlib.suppress(BaseException):
                                    print(
                                        "[sidecar] dropped proto3 frame with unexpected "
                                        f"stream epoch {frame.stream_epoch}",
                                        flush=True,
                                    )
                                if not conn_legacy_durability_test_bypass:
                                    freeze_canonical_generation_ambiguity(
                                        detail=(
                                            "capture epoch changed before stable "
                                            "capture commit"
                                        ),
                                    )
                                else:
                                    await drain_frame_writer()
                                    await acknowledge_capture_frame(
                                        frame,
                                        disposition="stale_epoch_drop",
                                    )
                                continue
                            alignment_fault = None
                            try:
                                alignment = self._audio_timeline.align(frame)
                            except Exception as exc:
                                # Alignment diagnostics/bookkeeping are not
                                # allowed to delete an admitted payload. Keep
                                # the exact native samples and surface the
                                # fallback only after their canonical receipt.
                                alignment_fault = exc
                                alignment = {
                                    "drop_samples": 0,
                                    "prepend_samples": 0,
                                    "timeline_start_sample": int(
                                        frame.start_sample or 0
                                    ),
                                    "discontinuity": True,
                                }
                            drop_samples = int(alignment["drop_samples"])
                            prepend_samples = int(alignment["prepend_samples"])
                            audio = CanonicalPCM16(frame.pcm).aligned(
                                drop_samples=drop_samples,
                                prepend_samples=prepend_samples,
                            )
                            if not len(audio):
                                alignment_fault = RuntimeError(
                                    "alignment removed the complete admitted frame"
                                )
                                alignment = {
                                    "drop_samples": 0,
                                    "prepend_samples": 0,
                                    "timeline_start_sample": int(
                                        frame.start_sample or 0
                                    ),
                                    "discontinuity": True,
                                }
                                drop_samples = prepend_samples = 0
                                audio = CanonicalPCM16(frame.pcm)
                            # MALBIT_LEVEL_MSG (default off, additive protocol): emit
                            # the RAW input level (pre-AGC, pre-echo-gate, pre-VAD)
                            # ~4x/sec so the HUD shows a real mic meter and a truthful
                            # "no audio flowing" warning. In the packaged (Tauri) app
                            # nothing else feeds audioLevel — the dev-only AudioWorklet
                            # is the sole other producer — so without this a near-silent
                            # session (the 2026-07-09 incident) records with zero
                            # on-screen warning. Reuses the existing frontend
                            # `audio_level` handler: `level` is pre-scaled 0..1 with the
                            # SAME 5x factor as the worklet (recorder-worklet.js) so the
                            # MeetingAudioBanner silence floor behaves identically.
                            # This is also the renderer's capture-liveness
                            # heartbeat, so it is a core safety signal rather
                            # than an optional meter feature. A dead native
                            # engine emits no frames; a quiet but healthy one
                            # continues emitting level=0. Keep it always on and
                            # rate-limited to ~4 tiny local messages/second.
                            _now = time.monotonic()
                            level_payload = None
                            if _now - last_level_t >= _main.LEVEL_MSG_INTERVAL:  # V13
                                last_level_t = _now
                                try:
                                    float_audio = audio.float32
                                    _rms = float(
                                        np.sqrt(
                                            np.mean(float_audio * float_audio) + 1e-12
                                        )
                                    )
                                    level_payload = {
                                        "type": "audio_level",
                                        "channel": conn_source,
                                        "level": round(min(1.0, _rms * 5.0), 4),
                                    }
                                except BaseException as exc:
                                    if isinstance(exc, asyncio.CancelledError):
                                        defer_capture_cancellation(exc)
                                    note_capture_failure(
                                        "[capture] audio level skipped: ", exc
                                    )
                        except BaseException as e:
                            # Odd-length / garbage frame: skip it rather than
                            # dropping the whole connection.
                            rollback_v3_frame(v3_frame_snapshot)
                            if isinstance(e, asyncio.CancelledError):
                                defer_capture_cancellation(e)
                            note_capture_failure(
                                "[sidecar] skipped bad audio frame: ", e
                            )
                            continue
                        try:
                            capture_meta = {
                                "protocol": frame.protocol,
                                "capture_time": frame.capture_time,
                                "clock": frame.clock,
                                "device_position": frame.device_position,
                                "start_sample": frame.start_sample,
                                "sequence": frame.sequence,
                                "stream_epoch": frame.stream_epoch,
                                "flags": frame.flags,
                                "timeline_start_sample": alignment[
                                    "timeline_start_sample"
                                ],
                                "alignment_prepend_samples": prepend_samples,
                                "alignment_drop_samples": drop_samples,
                                "frame_reconciliation": (
                                    frame_reconciliation.as_dict()
                                    if frame_reconciliation is not None
                                    else None
                                ),
                            }
                        except BaseException as exc:
                            rollback_v3_frame(v3_frame_snapshot)
                            if isinstance(exc, asyncio.CancelledError):
                                defer_capture_cancellation(exc)
                            note_capture_failure(
                                "[sidecar] skipped audio frame metadata: ", exc
                            )
                            continue
                        if conn_proto == 3 and not conn_legacy_durability_test_bypass:
                            # Protocol-v3 canonical ownership is exclusively the
                            # power-loss coordinator.  The v2 recorder remains a
                            # counter/ring projection and Pipeline receives only
                            # ``process_persisted``; neither path may write PCM a
                            # second time.
                            if (
                                not isinstance(
                                    frame_recorder_snapshot,
                                    _main.DurableSessionRecorder,
                                )
                                or self.session_id != frame_session_snapshot
                                or self.active_recorder is not frame_recorder_snapshot
                                or not self._recorder_owns_unsealed_session(
                                    frame_recorder_snapshot,
                                    frame_session_snapshot,
                                )
                            ):
                                freeze_canonical_generation_ambiguity(
                                    detail=(
                                        "capture generation changed before stable "
                                        "HWM admission"
                                    ),
                                )
                                continue
                            frame_preview_token = None
                            staged_intent = None
                            alignment_state = None
                            coordinator = getattr(
                                frame_recorder_snapshot, "_capture_durability", None
                            )
                            sqlite_alignment = getattr(coordinator, "authority_backend", None) is (
                                capture_durability.CaptureAuthorityBackend.SQLITE_HWM_V1
                            )
                            if sqlite_alignment and alignment_fault is None:
                                # Freeze this frame's alignment before yielding to the
                                # ordered writer, which may overlap the next preview.
                                timeline = self._audio_timeline
                                with contextlib.suppress(capture_hwm.CaptureHWMValidationError):
                                    alignment_state = capture_hwm.CaptureAlignment(
                                        origin_100ns=timeline.origin_100ns,
                                        deadband_samples=timeline.deadband_samples,
                                        max_gap_samples=timeline.max_gap_samples,
                                        no_drop=timeline.no_drop,
                                        cursor_after=timeline.cursors[frame.source],
                                        sample_rate=timeline.sample_rate,
                                        clock=frame.clock,
                                    )
                            alignment_unavailable = sqlite_alignment and alignment_state is None
                            preview_active = (
                                preview_bridge.manager.enabled
                                and type(conn_preview_generation)
                                is capture_preview.CapturePreviewGeneration
                                and conn_preview_generation.session_id == str(frame.session_id)
                                and conn_preview_generation.source == str(frame.source)
                                and conn_preview_generation.stream_epoch == int(frame.stream_epoch)
                                and conn_preview_generation.recorder_incarnation
                                == str(frame_recorder_snapshot.recorder_incarnation)
                                and conn_preview_generation.lease_incarnation
                                == str(conn_generation_terminal.lease_incarnation)
                            )
                            grouped = (
                                sqlite_alignment
                                and conn_generation_terminal is not None
                                and not preview_bridge.manager.enabled
                            )
                            if grouped or preview_active:
                                try:
                                    preview_coordinator = (
                                        conn_generation_terminal.durability_coordinator
                                    )
                                    preview_snapshot = preview_coordinator.last_snapshot
                                    preview_lane = (
                                        preview_snapshot.mic
                                        if frame.source == "mic"
                                        else preview_snapshot.system
                                    )
                                    expected_start = writer_end or (
                                        int(preview_lane.helper_wire_sample_end),
                                        int(preview_lane.canonical_sample_end),
                                    )
                                    fields = dict(
                                        session_id=str(frame.session_id),
                                        source=str(frame.source),
                                        stream_epoch=int(frame.stream_epoch),
                                        sequence=int(frame.sequence),
                                        recorder_incarnation=str(
                                            frame_recorder_snapshot.recorder_incarnation
                                        ),
                                        lease_incarnation=str(
                                            conn_generation_terminal.lease_incarnation
                                        ),
                                        helper_wire_sample_start=expected_start[0],
                                        helper_wire_sample_end=(
                                            int(frame.start_sample)
                                            + int(frame.frame_count)
                                        ),
                                        canonical_sample_start=expected_start[1],
                                        canonical_sample_end=expected_start[1] + len(audio),
                                        canonical_pcm=audio.bytes,
                                    )
                                    staged_intent = capture_durability.CaptureFrameIntent(
                                        **fields, alignment=alignment_state,
                                        alignment_unavailable=alignment_unavailable,
                                    )
                                    if preview_active:
                                        frame_preview_token = preview_bridge.offer(
                                            capture_preview.CapturePreviewToken(**fields),
                                            staged_intent.canonical_pcm,
                                            capture_meta,
                                            target,
                                        )
                                except BaseException:
                                    frame_preview_token = None
                            # Keep bounded receive leases while a journal epoch
                            # fills. Preview retains its single ordered writer.
                            grouped = grouped and staged_intent is not None
                            if not grouped or len(outstanding_frame_writers) >= 16:
                                await drain_frame_writer()
                            if canonical_generation_ambiguous:
                                continue
                            previous_writer = frame_writer
                            operation = complete_stable_frame(
                                frame, audio, frame_recorder_snapshot,
                                frame_session_snapshot, target, capture_only,
                                capture_meta, frame_reconciliation,
                                alignment_fault, level_payload,
                                frame_preview_token, frame_receipt_started_ns,
                                alignment_state, alignment_unavailable, staged_intent,
                                previous_writer=previous_writer, grouped=grouped,
                            )
                            if staged_intent is None:
                                await operation
                            else:
                                writer_end = (
                                    staged_intent.helper_wire_sample_end,
                                    staged_intent.canonical_sample_end,
                                )
                                finish_lease = receive_lease.transfer()
                                writer_operation = run_frame_writer(operation, finish_lease, previous_writer)
                                try:
                                    frame_writer = asyncio.create_task(writer_operation)
                                    outstanding_frame_writers.add(frame_writer)
                                    frame_writer.add_done_callback(outstanding_frame_writers.discard)
                                except BaseException as exc:
                                    writer_operation.close()
                                    operation.close()
                                    freeze_canonical_generation_ambiguity(exc)
                                    finish_lease()
                                    raise
                            continue
                        if capture_only:
                            # The model/resource slot is not admitted yet, but
                            # capture has already been authorized. Canonical
                            # PCM is the authority and must not wait for or
                            # share backpressure with Whisper/Qwen.
                            if (
                                self.session_id != frame_session_snapshot
                                or self.active_recorder is not frame_recorder_snapshot
                                or not self._recorder_owns_unsealed_session(
                                    frame_recorder_snapshot,
                                    frame_session_snapshot,
                                )
                            ):
                                # Admission mutated the protocol cursor. Undo
                                # it before any awaited error send: task
                                # cancellation or a wedged peer must never
                                # strand a pre-receipt sequence/sample advance.
                                rollback_v3_frame(v3_frame_snapshot)
                                await send_capture_message(
                                    error_message(
                                        "capture_protocol_invalid_transition",
                                        "capture generation changed before canonical admission",
                                        session_id=frame.session_id,
                                    )
                                )
                                continue
                            # This read is advisory only. Protocol-v3 admission
                            # already advanced the cursor, so an exotic mapping
                            # failure here must neither strand it nor prevent the
                            # recorder from attempting the actual transaction.
                            frame_sample_count = len(audio)
                            try:
                                frame_recorder_snapshot.append_audio_ticket(
                                    frame_append_ticket,
                                    audio,
                                    channel=conn_source,
                                )
                            except BaseException as exc:
                                invoke_exc = exc
                            else:
                                invoke_exc = None
                            # The preallocated ticket state is the sole append
                            # authority. Inspect it before logging, allocating a
                            # set, or consulting the delegated return value.
                            if (
                                frame_append_ticket.state
                                is _main.CanonicalAppendTicketState.COMMITTED
                            ):
                                pass
                            elif (
                                frame_append_ticket.state
                                is _main.CanonicalAppendTicketState.ROLLED_BACK
                            ):
                                pass
                            elif (
                                frame_append_ticket.state
                                is _main.CanonicalAppendTicketState.NEW
                            ):
                                # This exact preallocated carrier is the trusted
                                # production API: NEW proves its recorder never
                                # crossed MUTATING, so exact protocol rollback
                                # may safely release and retry the reservation.
                                pass
                            else:
                                freeze_canonical_generation_ambiguity(invoke_exc)
                                continue
                            if invoke_exc is not None:
                                if (
                                    isinstance(invoke_exc, asyncio.CancelledError)
                                    and frame_append_ticket.error is None
                                ):
                                    frame_append_ticket.error = invoke_exc
                                note_capture_failure(
                                    "[capture] canonical admission failed: ", invoke_exc
                                )
                            if frame_append_ticket.state is (
                                _main.CanonicalAppendTicketState.COMMITTED
                            ):
                                if frame_append_ticket.cancelled is not None:
                                    defer_capture_cancellation(
                                        frame_append_ticket.cancelled
                                    )
                            elif frame_append_ticket.state is (
                                _main.CanonicalAppendTicketState.ROLLED_BACK
                            ) or frame_append_ticket.state is (
                                _main.CanonicalAppendTicketState.NEW
                            ):
                                rollback_v3_frame(v3_frame_snapshot)
                                if frame_append_ticket.cancelled is not None:
                                    defer_capture_cancellation(
                                        frame_append_ticket.cancelled
                                    )
                                await send_capture_message(
                                    error_message(
                                        "capture_protocol_invalid_transition",
                                        "canonical audio was not admitted",
                                        session_id=frame.session_id,
                                    )
                                )
                                continue
                            else:
                                freeze_canonical_generation_ambiguity(
                                    frame_append_ticket.error
                                )
                                continue
                            note_committed_count_mismatch(
                                frame_recorder_snapshot,
                                conn_source,
                                frame_append_ticket.prior_count,
                                frame_sample_count,
                            )
                            note_canonical_receipt(frame, frame_reconciliation)
                            if alignment_fault is not None:
                                note_alignment_fallback(
                                    frame_recorder_snapshot, conn_source
                                )
                            await acknowledge_canonical_frame(frame, level_payload)
                            continue
                        persist_canonical_ticket = getattr(
                            target, "persist_canonical_ticket", None
                        )
                        process_persisted = getattr(target, "process_persisted", None)
                        split_receipt = callable(persist_canonical_ticket) and callable(
                            process_persisted
                        )
                        if split_receipt:
                            # Real Pipeline path: exact immutable recorder
                            # receipt first; every processing optimization is
                            # isolated below and cannot cause a second write.
                            if (
                                self.session_id != frame_session_snapshot
                                or self.active_recorder is not frame_recorder_snapshot
                                or getattr(target, "recorder", None)
                                is not frame_recorder_snapshot
                                or getattr(target, "_session_id_snapshot", None)
                                != frame_session_snapshot
                            ):
                                rollback_v3_frame(v3_frame_snapshot)
                                continue
                            try:
                                persist_canonical_ticket(frame_append_ticket, audio)
                            except BaseException as exc:
                                invoke_exc = exc
                            else:
                                invoke_exc = None
                            if (
                                frame_append_ticket.state
                                is _main.CanonicalAppendTicketState.COMMITTED
                            ):
                                pass
                            elif (
                                frame_append_ticket.state
                                is _main.CanonicalAppendTicketState.ROLLED_BACK
                            ):
                                pass
                            elif (
                                frame_append_ticket.state
                                is _main.CanonicalAppendTicketState.NEW
                            ):
                                pass
                            else:
                                freeze_canonical_generation_ambiguity(invoke_exc)
                                continue
                            if invoke_exc is not None:
                                if (
                                    isinstance(invoke_exc, asyncio.CancelledError)
                                    and frame_append_ticket.error is None
                                ):
                                    frame_append_ticket.error = invoke_exc
                                note_capture_failure(
                                    "[capture] canonical admission failed: ", invoke_exc
                                )
                            if frame_append_ticket.state is (
                                _main.CanonicalAppendTicketState.COMMITTED
                            ):
                                if frame_append_ticket.cancelled is not None:
                                    defer_capture_cancellation(
                                        frame_append_ticket.cancelled
                                    )
                            elif frame_append_ticket.state is (
                                _main.CanonicalAppendTicketState.ROLLED_BACK
                            ) or frame_append_ticket.state is (
                                _main.CanonicalAppendTicketState.NEW
                            ):
                                rollback_v3_frame(v3_frame_snapshot)
                                if frame_append_ticket.cancelled is not None:
                                    defer_capture_cancellation(
                                        frame_append_ticket.cancelled
                                    )
                                await send_capture_message(
                                    error_message(
                                        "capture_protocol_invalid_transition",
                                        "canonical audio was not admitted",
                                        session_id=frame.session_id,
                                    )
                                )
                                continue
                            else:
                                freeze_canonical_generation_ambiguity(
                                    frame_append_ticket.error
                                )
                                continue
                            note_canonical_receipt(frame, frame_reconciliation)
                            if alignment_fault is not None:
                                note_alignment_fallback(
                                    frame_recorder_snapshot, conn_source
                                )
                            # Downstream DSP/model success cannot revoke the
                            # exact append. Stable helper retirement remains
                            # gated by the transport durability follow-up.
                            await acknowledge_canonical_frame(frame, level_payload)
                            if deferred_capture_cancellation is not None:
                                # Cancellation has frozen the accepted FIFO and
                                # every outbound path. Keep draining canonical
                                # PCM only; no DSP/ASR task may emit helper/UI
                                # traffic while cleanup is intentionally deferred.
                                degrade_processing_after_receipt(
                                    target, "capture cancellation drain"
                                )
                                continue
                            try:
                                processed = process_persisted(
                                    audio,
                                    capture_meta=capture_meta,
                                    **projection_options(audio, capture_meta, alignment_fault),
                                )
                                if processed is not True:
                                    raise RuntimeError(
                                        "post-receipt processing did not admit frame"
                                    )
                            except BaseException as exc:
                                skip_frame_processing_after_receipt(
                                    exc, frame_recorder_snapshot
                                )
                            continue
                        # Compatibility path for lightweight/legacy Pipeline
                        # embedders. Unlike the split-receipt production API,
                        # their ingest call still owns persistence and
                        # processing together. A normal non-False return is an
                        # explicit receipt; False is explicit no-receipt; a
                        # generic exception is ambiguous and fails closed.
                        try:
                            if legacy_receipt_ambiguous:
                                # A prior combined ingest raised without an
                                # explicit receipt. Never invoke it again: the
                                # helper's unacknowledged spool remains the
                                # sole recovery authority for this connection.
                                continue
                            use_record_only = False
                            if (
                                self._dual_active
                                and get_config().aec_enabled
                            ):
                                float_audio = audio.float32
                                if conn_source == "system":
                                    self._echo_gate.note_system_audio(float_audio)
                                elif conn_source == "mic" and self._echo_gate.is_echo(
                                    float_audio
                                ):
                                    use_record_only = True
                                    _main._dbg(
                                        "[echo] excluded mic chunk from ASR "
                                        "(raw audio retained)"
                                    )
                            if (
                                not use_record_only
                                and conn_source == "system"
                                and self._dual_active
                                and not self._should_ingest_system_audio(audio.float32)
                            ):
                                use_record_only = True
                            accepted = (
                                target.record_only(audio, capture_meta=capture_meta)
                                if use_record_only
                                else target.ingest(audio, capture_meta=capture_meta)
                            )
                        except BaseException as exc:
                            # A combined legacy ingest may have persisted
                            # before it raised. A generic exception carries no
                            # receipt bit, so rolling the protocol cursor back
                            # and invoking it again can duplicate canonical
                            # PCM. Preserve the admitted cursor, send no ACK,
                            # and fail closed for all later frames. Native
                            # helper spool reconciliation owns the range.
                            freeze_canonical_generation_ambiguity(exc)
                            with contextlib.suppress(BaseException):
                                print(
                                    "[capture] legacy frame receipt ambiguous; "
                                    "connection failed closed",
                                    flush=True,
                                )
                            continue
                        if accepted is not False:
                            note_canonical_receipt(frame, frame_reconciliation)
                            await acknowledge_canonical_frame(frame, level_payload)
                        else:
                            rollback_v3_frame(v3_frame_snapshot)
                    else:
                        rollback_v3_frame(v3_frame_snapshot)
                else:
                    try:
                        data = generated_protocol.decode_inbound_message(message)
                    except BaseException as exc:
                        if isinstance(exc, asyncio.CancelledError):
                            defer_capture_cancellation(exc)
                        with contextlib.suppress(BaseException):
                            print("[sidecar] Invalid JSON command")
                        continue
                    if not isinstance(data, dict):
                        await send_capture_message(
                            error_message(
                                "capture_protocol_invalid_transition",
                                "WebSocket text message must be a JSON object",
                                session_id=conn_session_snapshot or self.session_id,
                            )
                        )
                        continue
                    message_type = generated_protocol.inbound_message_type(data)
                    if message_type == "hello":
                        if conn_role != ConnectionRole.UNKNOWN:
                            await send_capture_message(
                                error_message(
                                    "capture_protocol_invalid_transition",
                                    "connection role is already latched",
                                    session_id=(
                                        conn_session_snapshot or self.session_id
                                    ),
                                )
                            )
                            continue
                        proposed_role = self._hello_connection_role(data)
                        if not self._publish_connection_role(websocket, proposed_role):
                            fail_connection_role()
                            await close_failed_role_connection()
                            continue
                        conn_role = proposed_role
                        conn_is_capture_helper = proposed_role in ConnectionRole.HELPERS
                        if proposed_role == ConnectionRole.AUDIO_PENDING:
                            await send_capture_message(
                                error_message(
                                    "capture_protocol_invalid_transition",
                                    "helper hello identity is invalid",
                                    session_id=data.get("session_id"),
                                )
                            )
                            continue
                    elif conn_role == ConnectionRole.UNKNOWN:
                        if not self._publish_connection_role(
                            websocket, ConnectionRole.UI
                        ):
                            fail_connection_role()
                            await close_failed_role_connection()
                            continue
                        conn_role = ConnectionRole.UI
                        with contextlib.suppress(BaseException):
                            self._cancel_observer_watchdog(self.session_id)
                        if message_type in {
                            "capture_started",
                            "audio_eos",
                            "screen_names",
                            "screen_names_unavailable",
                        }:
                            await send_capture_message(
                                error_message(
                                    "capture_protocol_invalid_transition",
                                    "UI connection cannot issue helper protocol messages",
                                    session_id=self.session_id,
                                )
                            )
                            continue
                    elif conn_role == ConnectionRole.AUDIO_V3:
                        if message_type not in {"capture_started", "audio_eos"}:
                            await send_capture_message(
                                error_message(
                                    "capture_protocol_invalid_transition",
                                    "protocol-v3 helper command is not allowed",
                                    session_id=(
                                        conn_session_snapshot or self.session_id
                                    ),
                                )
                            )
                            continue
                    elif conn_role in {
                        ConnectionRole.AUDIO_PENDING,
                        ConnectionRole.AUDIO_LEGACY,
                    }:
                        await send_capture_message(
                            error_message(
                                "capture_protocol_invalid_transition",
                                "audio helper text command is not allowed",
                                session_id=(conn_session_snapshot or self.session_id),
                            )
                        )
                        continue
                    elif conn_role == ConnectionRole.SCREEN:
                        if message_type not in {
                            "screen_names",
                            "screen_names_unavailable",
                        }:
                            await send_capture_message(
                                error_message(
                                    "capture_protocol_invalid_transition",
                                    "screen helper command is not allowed",
                                    session_id=None,
                                )
                            )
                            continue
                    elif conn_role == ConnectionRole.UI and message_type in {
                        "capture_started",
                        "audio_eos",
                        "screen_names",
                        "screen_names_unavailable",
                    }:
                        await send_capture_message(
                            error_message(
                                "capture_protocol_invalid_transition",
                                "UI connection cannot issue helper protocol messages",
                                session_id=self.session_id,
                            )
                        )
                        continue
                    # A helper-issued Stop would run while this exact queue item
                    # holds an active FIFO lease, then wait for its own task_done
                    # in the global Stop barrier. Reject it connection-locally;
                    # lifecycle commands belong to observer/UI sockets.
                    if message_type == "stop" and (
                        conn_is_capture_helper or conn_proto == 3
                    ):
                        await send_capture_message(
                            error_message(
                                "capture_protocol_invalid_transition",
                                "capture helpers cannot issue lifecycle Stop",
                                session_id=conn_session_snapshot or self.session_id,
                            )
                        )
                        continue
                    if message_type == "hello":
                        conn_source = data.get("source") or "mic"
                        if conn_source not in ("mic", "system", "screen"):
                            conn_source = "mic"
                        conn_proto = int(data.get("proto") or 1)
                        conn_clock = str(data.get("clock") or "monotonic-ns")
                        hello_session = data.get("session_id")
                        if conn_proto == 3:
                            shared_admission_attempted = False
                            try:
                                hello = conn_v3_state.hello(data)
                                conn_source = hello["source"]
                                conn_clock = hello["clock"]
                                hello_session = hello["session_id"]
                                conn_stream_epoch = hello["stream_epoch"]
                                conn_helper_backend = hello["capabilities"]["backend"]
                                if hello_session == getattr(
                                    self, "_stopping_session", None
                                ):
                                    raise AudioProtocolError(
                                        "capture generation is stopping"
                                    )
                                recording = self._capture_only_active or (
                                    self.pipeline is not None
                                    and getattr(self.pipeline, "recording", False)
                                )
                                admission_plan = self._capture_admission.preflight(
                                    hello,
                                    websocket,
                                    active_session_id=self.session_id,
                                    recording=recording,
                                )
                                (conn_lane_guard, conn_generation_terminal) = (
                                    self._prepare_capture_generation_authority(
                                        session_id=hello_session,
                                        source=conn_source,
                                        stream_epoch=conn_stream_epoch,
                                        backend=conn_helper_backend,
                                        owner=websocket,
                                    )
                                )
                                self._admit_capture_generation_authority(
                                    conn_lane_guard, conn_generation_terminal
                                )
                                shared_admission_attempted = True
                                self._capture_admission.commit_admission(
                                    admission_plan, websocket
                                )
                                conn_is_capture_helper = True
                                with contextlib.suppress(BaseException):
                                    self._capture_helper_backends[
                                        (
                                            str(hello_session),
                                            str(conn_source),
                                            int(conn_stream_epoch),
                                        )
                                    ] = str(conn_helper_backend)
                                conn_registered_source = conn_source
                                # Reconnect epoch ownership supersedes the old
                                # channel EOS. Stop must wait for this exact
                                # authorized stream, not a prior ACKED helper.
                                prior_eos = self._capture_eos.get(conn_source)
                                if (
                                    prior_eos is not None
                                    and prior_eos.get("stream_epoch")
                                    != conn_stream_epoch
                                ):
                                    self._capture_eos.pop(conn_source, None)
                                    self._capture_eos_events[conn_source].clear()
                                # A helper came back within the grace window:
                                # stand the orphan watchdog down.
                                self._cancel_orphan_watchdog(self.session_id)
                            except AudioProtocolError as exc:
                                if shared_admission_attempted:
                                    self._require_capture_recovery_authority(
                                        conn_lane_guard,
                                        conn_generation_terminal,
                                    )
                                if "transition:" in str(exc):
                                    rejected = error_message(
                                        "capture_protocol_invalid_transition",
                                        str(exc),
                                        session_id=hello_session,
                                    )
                                else:
                                    rejected = error_message(
                                        "capture_hello_invalid_session_id",
                                        str(exc),
                                        session_id=hello_session,
                                    )
                                await send_capture_message(rejected)
                                continue
                            except BaseException as exc:
                                if shared_admission_attempted:
                                    self._require_capture_recovery_authority(
                                        conn_lane_guard,
                                        conn_generation_terminal,
                                    )
                                if isinstance(exc, asyncio.CancelledError):
                                    defer_capture_cancellation(exc)
                                note_capture_failure(
                                    "[capture] authority preparation failed: ",
                                    exc,
                                )
                                await send_capture_message(
                                    error_message(
                                        "capture_hello_invalid_session_id",
                                        "capture authority could not be prepared",
                                        session_id=hello_session,
                                    )
                                )
                                continue
                        # "screen" (V30 screen-names helper) sends TEXT
                        # observations only — keep it out of _conn_sources so
                        # the dual-capture audio detection never sees it.
                        if conn_source in ("mic", "system"):
                            try:
                                self._connection_audio_sources[websocket] = conn_source
                                source_membership_published = (
                                    self._connection_audio_sources.get(websocket)
                                    == conn_source
                                )
                            except BaseException:
                                source_membership_published = False
                            if not source_membership_published:
                                if conn_proto == 3:
                                    self._require_capture_recovery_authority(
                                        conn_lane_guard,
                                        conn_generation_terminal,
                                    )
                                    with contextlib.suppress(BaseException):
                                        self._capture_admission.release(websocket)
                                await send_capture_message(
                                    error_message(
                                        "capture_protocol_invalid_transition",
                                        "capture source membership unavailable",
                                        session_id=hello_session,
                                    )
                                )
                                fail_connection_role()
                                continue
                            conn_registered_source = conn_source
                            self._conn_sources.add(conn_source)
                            if conn_proto == 3:
                                self._capture_v3_sources.add(conn_source)
                                self._capture_protocol_states[websocket] = conn_v3_state
                            else:
                                # Wave 2 (RE_AUDIT_2026-07-27 macOS session-barrier
                                # finding): a still-in-the-field pre-protocol-v3
                                # helper (proto < 3; the current macOS/Windows
                                # helpers all speak v3) has no further ready/
                                # capture_started handshake -- its "hello" IS the
                                # acceptance signal for _capture_expected. v3
                                # channels are instead handled by the late-join
                                # check below plus the existing "capture_started"
                                # gate further down, since a mere hello doesn't
                                # yet prove a v3 helper is authorized or recording.
                                self._capture_accepted.add(conn_source)
                        with contextlib.suppress(BaseException):
                            print(
                                f"[sidecar] hello: source={conn_source} "
                                f"proto={conn_proto}"
                            )
                        if conn_proto == 3:
                            # This ack is the cross-connection ordering barrier:
                            # Tauri does not issue the frontend Start until every
                            # requested helper knows the server registered it.
                            await send_capture_message(
                                {
                                    "type": "capture_hello_ack",
                                    "session_id": hello_session,
                                    "source": conn_source,
                                }
                            )
                        # Wave 2 (RE_AUDIT_2026-07-27 macOS session-barrier
                        # finding): a "system" hello landing after "start"
                        # already ran for a mic-only meeting session, but still
                        # inside the late-join grace window (see
                        # _start_dual_pending_grace), upgrades THIS session to
                        # dual right away -- instead of letting _route_frame (or,
                        # for a v3 helper, the "capture_started" gate further
                        # down) permanently reject every subsequent system frame
                        # for it. Safe for v3: CaptureProtocolV3Admission.admit
                        # above already rejected this hello (raising, so we'd
                        # never reach here) if we're recording and its
                        # session_id didn't match self.session_id.
                        if (
                            self.mode == "meeting"
                            and not self._dual_active
                            and self.session_id is not None
                            and {"mic", "system"}.issubset(self._conn_sources)
                            and time.monotonic() < self._dual_pending_deadline
                        ):
                            await await_capture_operation(
                                lambda: self._activate_late_dual_system_channel(
                                    self.session_id
                                )
                            )
                        if conn_proto != 3 and conn_source in self._capture_expected:
                            self._capture_accepted.add(conn_source)
                            await await_capture_operation(
                                lambda: self._announce_recording_if_capture_accepted(
                                    self.session_id
                                )
                            )
                        # A supervised protocol-v3 helper may reconnect during
                        # an active session. Authorize it only when its immutable
                        # session identity matches the currently recording one.
                        if conn_proto == 3 and hello_session is not None:
                            recording = self._capture_only_active or (
                                self.pipeline is not None
                                and getattr(self.pipeline, "recording", False)
                            )
                            if (
                                recording
                                and hello_session == self.session_id
                                and hello_session
                                != getattr(self, "_stopping_session", None)
                            ):
                                # Native macOS helpers are spawned for the new
                                # session and can finish their hello only after
                                # handle_command("start") computed the initial
                                # channel set.  Admit a matching late helper if
                                # its source participates in this mode; without
                                # this, presentation starts with an empty set
                                # and rejects a real mic's capture_started even
                                # though it just authorized that same helper.
                                late_source_participates = (
                                    conn_source == "mic" and self.mode != "online"
                                ) or (
                                    conn_source == "system"
                                    and (self.mode == "online" or self._dual_active)
                                )
                                if late_source_participates:
                                    self._capture_expected.add(conn_source)
                                authorization = {
                                    "type": "capture_start",
                                    "session_id": self.session_id,
                                }
                                conn_v3_state.authorize(authorization)
                                await send_capture_message(authorization)
                        continue
                    if message_type == "capture_started":
                        # Windows: the coverage window starts when the helper's
                        # message arrived. Stamping after lane setup shortened
                        # the window and hid a gap at the start.
                        arrived_ns = received_text_ns if os.name == "nt" else None
                        accepted_session = data.get("session_id")
                        accepted_source = data.get("source")
                        accepted_epoch = data.get("stream_epoch")
                        draining_ready = self._capture_token_is_draining(
                            websocket,
                            accepted_source,
                            accepted_epoch,
                            accepted_session,
                        )
                        if (
                            conn_proto != 3
                            or accepted_session != self.session_id
                            or (
                                accepted_session
                                == getattr(self, "_stopping_session", None)
                                and not draining_ready
                            )
                            or accepted_source != conn_source
                            or accepted_epoch != conn_stream_epoch
                            or accepted_source not in self._capture_expected
                            or not (
                                self._capture_only_active
                                or (
                                    self.pipeline is not None
                                    and getattr(self.pipeline, "recording", False)
                                )
                            )
                        ):
                            await send_capture_message(
                                error_message(
                                    "capture_hello_invalid_session_id",
                                    "capture acceptance does not match the active session",
                                    session_id=accepted_session,
                                )
                            )
                            continue
                        try:
                            conn_v3_state.ready(data)
                        except AudioProtocolError as exc:
                            await send_capture_message(
                                error_message(
                                    "capture_protocol_invalid_transition",
                                    str(exc),
                                    session_id=accepted_session,
                                )
                            )
                            continue
                        if (
                            type(conn_generation_terminal)
                            is not CaptureGenerationTerminal
                            or conn_generation_terminal.session_id
                            != str(accepted_session)
                            or conn_generation_terminal.source != str(accepted_source)
                            or conn_generation_terminal.stream_epoch
                            != int(accepted_epoch)
                            or conn_generation_terminal.admitted is not True
                            or type(conn_lane_guard) is not CaptureLaneGuard
                            or conn_lane_guard.state
                            is CaptureAuthorityState.RECOVERY_REQUIRED
                        ):
                            self._require_capture_recovery_authority(
                                conn_lane_guard, conn_generation_terminal
                            )
                            await send_capture_message(
                                error_message(
                                    "capture_protocol_invalid_transition",
                                    "capture generation authority changed before READY",
                                    session_id=accepted_session,
                                )
                            )
                            continue
                        ready_recorder = self.active_recorder
                        if (
                            os.environ.get("MALBIT_EVAL_MOCK") == "1"
                            and getattr(
                                self,
                                "_test_protocol_v3_legacy_durability",
                                False,
                            )
                            is True
                        ):
                            # Compatibility only for the pre-HWM protocol
                            # fault matrix. Production has no constructor path
                            # that sets this private attribute, and the env gate
                            # is already test-only. New integration tests leave
                            # it false and exercise the real coordinator.
                            conn_legacy_durability_test_bypass = True
                            conn_generation_terminal.ready = True
                            if self._recorder_owns_unsealed_session(
                                ready_recorder, accepted_session
                            ):
                                conn_session_snapshot = accepted_session
                                conn_recorder_snapshot = ready_recorder
                                with contextlib.suppress(BaseException):
                                    recv_queue.bind_generation(
                                        str(accepted_session),
                                        str(ready_recorder.recorder_incarnation),
                                    )
                            self._capture_accepted.add(accepted_source)
                            self._capture_v3_session_channels.add(accepted_source)
                            self._capture_channel_started_ns.setdefault(
                                accepted_source, arrived_ns or time.monotonic_ns()
                            )
                            await send_capture_message(
                                {
                                    "type": "capture_started_ack",
                                    "session_id": accepted_session,
                                    "source": accepted_source,
                                    "stream_epoch": accepted_epoch,
                                }
                            )
                            await await_capture_operation(
                                lambda: self._announce_recording_if_capture_accepted(
                                    accepted_session
                                )
                            )
                            continue
                        try:
                            if (
                                not isinstance(
                                    ready_recorder,
                                    _main.DurableSessionRecorder,
                                )
                                or not self._recorder_owns_unsealed_session(
                                    ready_recorder, accepted_session
                                )
                                or conn_generation_terminal.recorder
                                is not ready_recorder
                                or conn_lane_guard.recorder is not ready_recorder
                            ):
                                raise capture_durability.CaptureDurabilityValidationError(
                                    "READY recorder generation is stale"
                                )
                            coordinator = await ensure_stable_coordinator(
                                ready_recorder,
                                session_id=accepted_session,
                            )
                            # Creation/admission awaits are cancellation points.
                            # Re-read every mutable owner before allowing the
                            # non-cancelling storage command to publish.
                            if (
                                self.session_id != accepted_session
                                or self.active_recorder is not ready_recorder
                                or conn_generation_terminal.recorder
                                is not ready_recorder
                                or conn_lane_guard.recorder is not ready_recorder
                                or conn_generation_terminal.owner is not websocket
                            ):
                                raise capture_durability.CaptureDurabilityValidationError(
                                    "READY recorder rotated during durability admission"
                                )
                            conn_generation_terminal.durability_coordinator = (
                                coordinator
                            )
                            # A replacement helper epoch is admitted only over durable
                            # terminal evidence for the one before it. When that
                            # helper died without a durable EOS, seal its epoch at
                            # exactly what this sidecar holds so the meeting goes
                            # on in the new epoch; the dead helper's unsent tail
                            # stays unreplayed and the session seals degraded.
                            prior_lane = (
                                coordinator.last_snapshot.mic
                                if accepted_source == "mic"
                                else coordinator.last_snapshot.system
                            )
                            prior_epoch_terminal = (
                                self._capture_authority_registry.terminals.get(
                                    (
                                        str(accepted_session),
                                        str(accepted_source),
                                        int(accepted_epoch) - 1,
                                    )
                                )
                            )
                            if (
                                prior_lane.present
                                and prior_lane.stream_epoch == int(accepted_epoch) - 1
                                and prior_epoch_terminal is not None
                                and prior_epoch_terminal.state
                                is not CaptureAuthorityState.ACKED
                            ):
                                await await_storage_future(
                                    coordinator.mark_lane_terminal(
                                        capture_durability.CaptureLaneTerminalIntent(
                                            session_id=str(accepted_session),
                                            recorder_incarnation=str(
                                                ready_recorder.recorder_incarnation
                                            ),
                                            source=str(accepted_source),
                                            stream_epoch=prior_lane.stream_epoch,
                                            lease_incarnation=prior_lane.lease_incarnation,
                                            final_sequence=prior_lane.inclusive_sequence,
                                            final_helper_wire_sample_end=(
                                                prior_lane.helper_wire_sample_end
                                            ),
                                            final_canonical_sample_end=(
                                                prior_lane.canonical_sample_end
                                            ),
                                            reason=(
                                                capture_hwm.CaptureTerminalReason
                                                .HELPER_RECONCILED
                                            ),
                                        )
                                    ),
                                    session_id=accepted_session,
                                    operation="lane_terminal",
                                )
                            admission = capture_durability.CaptureLaneAdmissionIntent(
                                session_id=str(accepted_session),
                                recorder_incarnation=str(
                                    ready_recorder.recorder_incarnation
                                ),
                                source=str(accepted_source),
                                stream_epoch=int(accepted_epoch),
                                lease_incarnation=(
                                    conn_generation_terminal.lease_incarnation
                                ),
                            )
                            admission_receipt = await await_storage_future(
                                coordinator.admit_lane(admission),
                                session_id=accepted_session,
                                operation="lane_admission",
                            )
                            if (
                                type(admission_receipt)
                                is not capture_durability.CaptureLaneAdmissionReceipt
                            ):
                                raise capture_durability.CaptureDurabilityValidationError(
                                    "durable lane admission did not return a receipt"
                                )
                            # The other lane can commit before this coroutine
                            # receives its receipt. Verify the exact read-back
                            # carried by this receipt and the lane's live state.
                            admission_snapshot = admission_receipt.snapshot
                            lane = (
                                admission_snapshot.mic
                                if accepted_source == "mic"
                                else admission_snapshot.system
                            )
                            live_snapshot = coordinator.last_snapshot
                            live_lane = (
                                live_snapshot.mic
                                if accepted_source == "mic"
                                else live_snapshot.system
                            )
                            if (
                                not capture_hwm.receipt_contract_valid(
                                    admission_receipt.durability_profile,
                                    admission_receipt.power_loss_contract,
                                )
                                or admission_receipt.authority_backend
                                is not coordinator.authority_backend
                                or admission_receipt.receipt_mode
                                is not coordinator.receipt_mode
                                or admission_receipt.session_id != str(accepted_session)
                                or admission_receipt.recorder_incarnation
                                != str(ready_recorder.recorder_incarnation)
                                or admission_receipt.source != str(accepted_source)
                                or admission_receipt.stream_epoch != int(accepted_epoch)
                                or admission_receipt.lease_incarnation
                                != conn_generation_terminal.lease_incarnation
                                or admission_receipt.generation
                                != admission_snapshot.generation
                                or admission_receipt.snapshot_sha256
                                != admission_snapshot.sha256()
                                or admission_receipt.canonical_sample_end
                                != int(
                                    ready_recorder._sample_counts.get(
                                        accepted_source, 0
                                    )
                                )
                                or admission_receipt.canonical_sample_end
                                != lane.canonical_sample_end
                                or admission_receipt.canonical_prefix_sha256
                                != lane.canonical_prefix_sha256
                                or admission_snapshot.session_id
                                != str(accepted_session)
                                or admission_snapshot.recorder_incarnation
                                != str(ready_recorder.recorder_incarnation)
                                or admission_snapshot.lifecycle
                                is not capture_hwm.CaptureLifecycle.OPEN
                                or not lane.present
                                or lane.lease_incarnation
                                != conn_generation_terminal.lease_incarnation
                                or lane.stream_epoch != int(accepted_epoch)
                                or live_snapshot.lifecycle
                                is not capture_hwm.CaptureLifecycle.OPEN
                                or live_lane != lane
                                or self.session_id != accepted_session
                                or self.active_recorder is not ready_recorder
                                or not self._recorder_owns_unsealed_session(
                                    ready_recorder, accepted_session
                                )
                            ):
                                raise capture_durability.CaptureDurabilityValidationError(
                                    "durable lane admission failed exact read-back"
                                )
                        except asyncio.CancelledError as exc:
                            defer_capture_cancellation(exc)
                            freeze_canonical_generation_ambiguity(
                                exc,
                                detail=(
                                    "stable capture READY admission was cancelled; "
                                    "exact recovery required"
                                ),
                            )
                            continue
                        except BaseException as exc:
                            freeze_canonical_generation_ambiguity(
                                exc,
                                detail=(
                                    "stable capture is unavailable for this "
                                    "platform/generation"
                                ),
                            )
                            note_capture_failure(
                                "[capture] durable READY admission failed: ", exc
                            )
                            continue
                        conn_generation_terminal.durability_admitted = True
                        conn_generation_terminal.ready = True
                        # Freeze the exact durable generation this connection
                        # reached READY for. EOS evidence must never follow the
                        # mutable module singleton after Stop rotates it.
                        if self._recorder_owns_unsealed_session(
                            ready_recorder, accepted_session
                        ):
                            conn_session_snapshot = accepted_session
                            conn_recorder_snapshot = ready_recorder
                            with contextlib.suppress(BaseException):
                                recv_queue.bind_generation(
                                    str(accepted_session),
                                    str(ready_recorder.recorder_incarnation),
                                )
                        self._capture_accepted.add(accepted_source)
                        self._capture_v3_session_channels.add(accepted_source)
                        self._capture_channel_started_ns.setdefault(
                            accepted_source, arrived_ns or time.monotonic_ns()
                        )
                        started_ack = {
                            "type": "capture_started_ack",
                            "session_id": accepted_session,
                            "source": accepted_source,
                            "stream_epoch": accepted_epoch,
                        }
                        if (
                            str(conn_generation_terminal.backend).startswith("macos-")
                            and admission_receipt.authority_backend is
                            capture_durability.CaptureAuthorityBackend.SQLITE_HWM_V1
                        ):
                            started_ack["sqlite_hwm_owner"] = {
                                "recorder_incarnation": admission_receipt.recorder_incarnation,
                                "lease_incarnation": admission_receipt.lease_incarnation,
                            }
                        if (
                            admission_receipt.durability_profile
                            is capture_hwm.DurabilityProfile.WINDOWS_DEV_ORDINARY_FLUSH
                        ):
                            # Development-only Windows capture: say so on the
                            # wire; absent on every power-loss-safe profile.
                            started_ack["power_loss_contract"] = False
                        started_ack_delivered = await send_capture_message(started_ack)
                        if (
                            started_ack_delivered is not True
                            and not conn_legacy_durability_test_bypass
                        ):
                            freeze_canonical_generation_ambiguity(
                                detail=(
                                    "durable lane admission committed but its "
                                    "READY ACK was not delivered; exact recovery "
                                    "required"
                                ),
                            )
                            continue
                        # The preview lane exists only after this exact durable
                        # generation reached READY and the helper observed its
                        # authorization ACK.  Activation is best-effort and
                        # owns no recorder, protocol, or canonical state.
                        try:
                            preview_generation = (
                                capture_preview.CapturePreviewGeneration(
                                    session_id=str(accepted_session),
                                    source=str(accepted_source),
                                    stream_epoch=int(accepted_epoch),
                                    recorder_incarnation=str(
                                        ready_recorder.recorder_incarnation
                                    ),
                                    lease_incarnation=str(
                                        conn_generation_terminal.lease_incarnation
                                    ),
                                )
                            )
                            preview_target = self._route_frame(str(accepted_source))
                            if preview_bridge.activate(
                                preview_generation, preview_target
                            ):
                                conn_preview_generation = preview_generation
                        except BaseException:
                            conn_preview_generation = None
                        await await_capture_operation(
                            lambda: self._announce_recording_if_capture_accepted(
                                accepted_session
                            )
                        )
                        continue
                    if message_type == "audio_eos":
                        eos_session = data.get("session_id")
                        eos_epoch = data.get("stream_epoch")
                        draining_eos = self._capture_token_is_draining(
                            websocket, conn_source, eos_epoch, eos_session
                        )
                        if (
                            eos_session != self.session_id
                            or conn_source not in ("mic", "system")
                            or (
                                eos_session == getattr(self, "_stopping_session", None)
                                and not draining_eos
                            )
                        ):
                            await send_capture_message(
                                error_message(
                                    "protocol_audio_eos_rejected",
                                    "stale or invalid audio_eos rejected",
                                    session_id=eos_session,
                                )
                            )
                            continue
                        final_count = data.get("final_sample_count")
                        if not isinstance(final_count, int) or final_count < 0:
                            await send_capture_message(
                                error_message(
                                    "protocol_audio_eos_invalid_final_sample_count",
                                    "invalid audio_eos final_sample_count",
                                    session_id=eos_session,
                                )
                            )
                            continue
                        dropped_chunks = data.get("dropped_chunks", 0)
                        if not isinstance(dropped_chunks, int) or dropped_chunks < 0:
                            await send_capture_message(
                                error_message(
                                    "protocol_audio_eos_invalid_dropped_chunks",
                                    "invalid audio_eos dropped_chunks",
                                    session_id=eos_session,
                                )
                            )
                            continue
                        # The exact mutable terminal was allocated and published
                        # before shared hello admission.  Confirm that this FIFO
                        # still owns that same object before the local state
                        # machine crosses EOS_RECEIVED.  Compatibility maps below
                        # are projections only and can never substitute for it.
                        terminal_authority_valid = False
                        try:
                            authority_registry = self._capture_authority_registry
                            terminal_authority_valid = (
                                type(conn_lane_guard) is CaptureLaneGuard
                                and type(conn_generation_terminal)
                                is CaptureGenerationTerminal
                                and conn_generation_terminal.admitted is True
                                and (
                                    conn_generation_terminal.durability_admitted is True
                                    or conn_legacy_durability_test_bypass
                                )
                                and conn_lane_guard.session_id == str(eos_session)
                                and conn_lane_guard.source == str(conn_source)
                                and conn_generation_terminal.session_id
                                == str(eos_session)
                                and conn_generation_terminal.source == str(conn_source)
                                and conn_generation_terminal.stream_epoch
                                == int(eos_epoch)
                                and conn_generation_terminal.owner is websocket
                                and authority_registry.lane_guards.get(
                                    (
                                        str(eos_session),
                                        str(conn_source),
                                    )
                                )
                                is conn_lane_guard
                                and authority_registry.terminals.get(
                                    (
                                        str(eos_session),
                                        str(conn_source),
                                        int(eos_epoch),
                                    )
                                )
                                is conn_generation_terminal
                                and conn_lane_guard.state is CaptureAuthorityState.OPEN
                                and conn_generation_terminal.state
                                is CaptureAuthorityState.OPEN
                            )
                        except BaseException as exc:
                            note_capture_failure(
                                "[capture] EOS authority lookup failed: ", exc
                            )
                        if not terminal_authority_valid:
                            self._require_capture_recovery_authority(
                                conn_lane_guard, conn_generation_terminal
                            )
                            await send_capture_message(
                                error_message(
                                    "capture_protocol_invalid_transition",
                                    "capture generation terminal is unavailable",
                                    session_id=eos_session,
                                )
                            )
                            continue

                        # Allocate every projection carrier before the state
                        # machine crosses EOS_RECEIVED. No MemoryError after that
                        # point may prevent the prepublished terminal from being
                        # classified synchronously.
                        try:
                            eos_sequence = data.get("sequence")
                            eos_token_key = (
                                str(eos_session),
                                str(conn_source),
                                int(eos_epoch),
                            )
                            eos_row = {
                                "status": "eos_received",
                                "final_sample_count": final_count,
                                "sequence": eos_sequence,
                                "stream_epoch": eos_epoch,
                                "dropped_chunks": dropped_chunks,
                            }
                            eos_token_row = {
                                "session_id": eos_session,
                                "source": conn_source,
                                **eos_row,
                            }
                            if os.name == "nt":  # for _capture_requested_stop_end_ns
                                self.__dict__.setdefault("_capture_eos_received", {})[conn_source] = (
                                    str(eos_session), eos_epoch,
                                    received_text_ns or time.monotonic_ns(),
                                )
                            eos_ack = {
                                "type": "audio_eos_ack",
                                "session_id": eos_session,
                                "source": conn_source,
                                "final_sample_count": final_count,
                            }
                            if "eos_nonce" in data:
                                eos_ack["eos_nonce"] = data["eos_nonce"]
                            eos_evidence = {
                                "session_id": eos_session,
                                "channel": conn_source,
                                "stream_epoch": eos_epoch,
                                "raw_accepted_sample_count": int(
                                    self._capture_raw_accepted_samples.get(
                                        conn_source, 0
                                    )
                                ),
                                **eos_row,
                                # Stored only once the state machine accepts them.
                                **{key: data[key] for key in EOS_GAP_FIELDS if key in data},
                            }
                            eos_recorder = conn_generation_terminal.recorder
                        except BaseException as exc:
                            if isinstance(exc, asyncio.CancelledError):
                                defer_capture_cancellation(exc)
                            note_capture_failure(
                                "[capture] EOS preparation failed: ", exc
                            )
                            continue
                        eos_state_exc = None
                        try:
                            conn_v3_state.eos(data)
                        except BaseException as exc:
                            eos_state_exc = exc
                        # A custom method may return without mutation or mutate
                        # then raise. Exact read-back, never control flow, decides
                        # whether the state transition committed.
                        try:
                            eos_state_published = (
                                getattr(conn_v3_state.state, "value", "")
                                == "eos_received"
                                and conn_v3_state.final_sample_count == final_count
                                and conn_v3_state.eos_nonce == data.get("eos_nonce")
                            )
                        except BaseException:
                            eos_state_published = False
                        if not eos_state_published:
                            if isinstance(eos_state_exc, AudioProtocolError):
                                await send_capture_message(
                                    error_message(
                                        "capture_protocol_invalid_transition",
                                        str(eos_state_exc),
                                        session_id=eos_session,
                                    )
                                )
                            else:
                                freeze_canonical_generation_ambiguity(
                                    eos_state_exc,
                                    detail=(
                                        "EOS state publication was ambiguous; "
                                        "helper reconciliation required"
                                    ),
                                )
                            continue
                        # EOS_RECEIVED is now synchronously visible through the
                        # prepublished object even if every later projection
                        # setter, evidence append, or diagnostic fails.
                        conn_generation_terminal.final_sample_count = final_count
                        conn_generation_terminal.sequence = eos_sequence
                        conn_generation_terminal.dropped_chunks = dropped_chunks
                        conn_generation_terminal.state = (
                            CaptureAuthorityState.EOS_RECEIVED
                        )

                        # The transport EOS acknowledgement is a durable
                        # claim.  Bind the exact protocol endpoint to the HWM
                        # while its OPEN lease still owns admission; only the
                        # typed power-loss receipt below permits the local ACK
                        # transition or a reverse socket send.
                        try:
                            if conn_legacy_durability_test_bypass:
                                raise _LegacyDurabilityTestBypass
                            coordinator = (
                                conn_generation_terminal.durability_coordinator
                            )
                            if (
                                coordinator is None
                                or coordinator
                                is not getattr(
                                    eos_recorder, "_capture_durability", None
                                )
                                or not isinstance(
                                    eos_recorder,
                                    _main.DurableSessionRecorder,
                                )
                                or eos_recorder.session_id != str(eos_session)
                                or eos_recorder.recorder_incarnation is None
                            ):
                                raise capture_durability.CaptureDurabilityValidationError(
                                    "EOS lost its recorder-owned HWM authority"
                                )
                            hwm_snapshot = coordinator.last_snapshot
                            hwm_lane = (
                                hwm_snapshot.mic
                                if conn_source == "mic"
                                else hwm_snapshot.system
                            )
                            expected_eos_sequence = (
                                0
                                if hwm_lane.inclusive_sequence is None
                                else hwm_lane.inclusive_sequence + 1
                            )
                            if (
                                hwm_snapshot.session_id != str(eos_session)
                                or hwm_snapshot.recorder_incarnation
                                != str(eos_recorder.recorder_incarnation)
                                or hwm_snapshot.lifecycle
                                is not capture_hwm.CaptureLifecycle.OPEN
                                or not hwm_lane.present
                                or hwm_lane.stream_epoch != int(eos_epoch)
                                or hwm_lane.lease_incarnation
                                != conn_generation_terminal.lease_incarnation
                                or eos_sequence != expected_eos_sequence
                                or final_count != hwm_lane.helper_wire_sample_end
                            ):
                                raise capture_durability.CaptureDurabilityValidationError(
                                    "EOS endpoint does not match the exact HWM"
                                )
                            terminal_intent = (
                                capture_durability.CaptureLaneTerminalIntent(
                                    session_id=str(eos_session),
                                    recorder_incarnation=str(
                                        eos_recorder.recorder_incarnation
                                    ),
                                    source=str(conn_source),
                                    stream_epoch=int(eos_epoch),
                                    lease_incarnation=(
                                        conn_generation_terminal.lease_incarnation
                                    ),
                                    final_sequence=hwm_lane.inclusive_sequence,
                                    final_helper_wire_sample_end=final_count,
                                    final_canonical_sample_end=(
                                        hwm_lane.canonical_sample_end
                                    ),
                                    reason=(
                                        capture_hwm.CaptureTerminalReason.EOS_ACKED
                                    ),
                                )
                            )
                            terminal_receipt = await await_storage_future(
                                coordinator.mark_lane_terminal(terminal_intent),
                                session_id=eos_session,
                                operation="lane_terminal",
                                keep_waiting=lambda: (
                                    deferred_capture_cancellation is None
                                    and self.session_id == eos_session
                                    and self.active_recorder is eos_recorder
                                ),
                            )
                            terminal_snapshot = coordinator.last_snapshot
                            terminal_lane = (
                                terminal_snapshot.mic
                                if conn_source == "mic"
                                else terminal_snapshot.system
                            )
                            if (
                                type(terminal_receipt)
                                is not capture_durability.CaptureLaneTerminalReceipt
                                or not capture_hwm.receipt_contract_valid(
                                    terminal_receipt.durability_profile,
                                    terminal_receipt.power_loss_contract,
                                )
                                or terminal_receipt.authority_backend
                                is not coordinator.authority_backend
                                or terminal_receipt.receipt_mode
                                is not coordinator.receipt_mode
                                or terminal_receipt.session_id != str(eos_session)
                                or terminal_receipt.recorder_incarnation
                                != str(eos_recorder.recorder_incarnation)
                                or terminal_receipt.source != str(conn_source)
                                or terminal_receipt.stream_epoch != int(eos_epoch)
                                or terminal_receipt.lease_incarnation
                                != conn_generation_terminal.lease_incarnation
                                or terminal_receipt.generation
                                != terminal_snapshot.generation
                                or terminal_receipt.final_sequence
                                != hwm_lane.inclusive_sequence
                                or terminal_receipt.final_helper_wire_sample_end
                                != final_count
                                or terminal_receipt.final_canonical_sample_end
                                != hwm_lane.canonical_sample_end
                                or not isinstance(
                                    terminal_receipt.terminal_evidence_sha256,
                                    str,
                                )
                                or len(terminal_receipt.terminal_evidence_sha256) != 64
                                or terminal_snapshot.session_id
                                != str(eos_session)
                                or terminal_snapshot.recorder_incarnation
                                != str(eos_recorder.recorder_incarnation)
                                or terminal_snapshot.lifecycle
                                is not capture_hwm.CaptureLifecycle.OPEN
                                or not terminal_lane.present
                                or terminal_lane.stream_epoch != int(eos_epoch)
                                or terminal_lane.lease_incarnation
                                != conn_generation_terminal.lease_incarnation
                                or terminal_lane.inclusive_sequence
                                != hwm_lane.inclusive_sequence
                                or terminal_lane.helper_wire_sample_end
                                != final_count
                                or terminal_lane.canonical_sample_end
                                != hwm_lane.canonical_sample_end
                            ):
                                raise capture_durability.CaptureDurabilityValidationError(
                                    "durable EOS evidence failed exact read-back"
                                )
                            eos_evidence["capture_hwm_generation"] = (
                                terminal_receipt.generation
                            )
                            eos_evidence["capture_hwm_terminal_sha256"] = (
                                terminal_receipt.terminal_evidence_sha256
                            )
                            eos_evidence["canonical_final_sample_count"] = (
                                terminal_receipt.final_canonical_sample_end
                            )
                        except _LegacyDurabilityTestBypass:
                            pass
                        except asyncio.CancelledError as exc:
                            defer_capture_cancellation(exc)
                            freeze_canonical_generation_ambiguity(
                                exc,
                                detail=(
                                    "durable EOS publication was cancelled; "
                                    "exact HWM recovery required"
                                ),
                            )
                            continue
                        except BaseException as exc:
                            freeze_canonical_generation_ambiguity(
                                exc,
                                detail=(
                                    "durable EOS evidence is missing or "
                                    "indeterminate; exact recovery required"
                                ),
                            )
                            note_capture_failure(
                                "[capture] durable EOS publication failed: ",
                                exc,
                            )
                            continue

                        try:
                            conn_v3_state.ack(eos_ack)
                        except BaseException as exc:
                            note_capture_failure(
                                "[capture] EOS state ACK failed: ", exc
                            )
                        try:
                            eos_state_acked = (
                                getattr(conn_v3_state.state, "value", "") == "acked"
                                and conn_v3_state.final_sample_count == final_count
                                and conn_v3_state.eos_nonce == eos_ack.get("eos_nonce")
                            )
                        except BaseException:
                            eos_state_acked = False
                        if not eos_state_acked:
                            self._require_capture_recovery_authority(
                                conn_lane_guard, conn_generation_terminal
                            )
                            # Compatibility projections are only a wakeup hint;
                            # exact authority above already prevents stale healthy
                            # rows from winning at Stop.
                            with contextlib.suppress(BaseException):
                                self._capture_eos_by_token[eos_token_key] = {
                                    **eos_token_row,
                                    "status": "recovery_required",
                                }
                            with contextlib.suppress(BaseException):
                                self._capture_eos[conn_source] = {
                                    **eos_row,
                                    "status": "recovery_required",
                                }
                            with contextlib.suppress(BaseException):
                                self._capture_eos_events[conn_source].set()
                            continue

                        # ACKED is the sole healthy terminal authority. Publish it
                        # before any compatibility row, evidence append, wakeup,
                        # or reverse socket await.
                        conn_generation_terminal.state = CaptureAuthorityState.ACKED
                        with contextlib.suppress(BaseException):
                            conn_generation_terminal.settled.set()

                        # Compatibility generation/channel rows and their event
                        # are best-effort projections. Their failure never changes
                        # the exact ACKED state above.
                        with contextlib.suppress(BaseException):
                            self._capture_eos_by_token[eos_token_key] = eos_token_row
                        with contextlib.suppress(BaseException):
                            self._capture_eos[conn_source] = eos_row
                        with contextlib.suppress(BaseException):
                            self._capture_eos_events[conn_source].set()

                        # Durable evidence follows the immutable recorder captured
                        # by this exact generation, never the mutable module
                        # singleton after A->B rotation.
                        try:
                            if (
                                isinstance(
                                    eos_recorder,
                                    _main.DurableSessionRecorder,
                                )
                                and getattr(eos_recorder, "session_id", None)
                                == eos_session
                            ):
                                eos_recorder._append_event("audio_eos", eos_evidence)
                        except BaseException as exc:
                            try:
                                marker = getattr(
                                    eos_recorder, "mark_capture_fault", None
                                )
                                if callable(marker):
                                    marker(
                                        "EOS evidence projection failed; "
                                        "canonical PCM retained",
                                        declared=False,
                                    )
                            except BaseException:
                                pass
                            note_capture_failure(
                                "[capture] EOS evidence skipped: ", exc
                            )

                        eos_ack_delivered = await send_capture_message(eos_ack)
                        if eos_ack_delivered:
                            if received_text_ns is not None:
                                conn_generation_terminal.eos_timing_ns = (
                                    received_text_ns,
                                    time.monotonic_ns(),
                                )
                            conn_generation_terminal.ack_delivered = True
                            try:
                                self._capture_eos_ack_delivered.add(eos_token_key)
                            except BaseException:
                                # Missing delivery evidence is conservative: Stop
                                # grants macOS its bounded unclean-ledger grace.
                                pass
                        if draining_eos:
                            with contextlib.suppress(BaseException):
                                self._draining_capture_tokens.discard(
                                    (websocket, conn_source, eos_epoch)
                                )
                        continue
                    if message_type == "screen_names":
                        # V30: observation from the screen-OCR helper. Flag-gated
                        # (default off = dropped); appended to the ACTIVE session
                        # only — no session, no write.
                        if getattr(self, "_screen_names", False):
                            _main._RECORDER.add_name_observation(data)
                        continue
                    if message_type == "screen_names_unavailable":
                        # Explicit screen-helper no-observation signal. It is
                        # intentionally not dispatched onto the UI command
                        # surface and carries no session mutation.
                        with contextlib.suppress(BaseException):
                            print("[sidecar] screen names unavailable")
                        continue
                    if message_type in {
                        "terminal_delivery_ack",
                        "terminal_delivery_pending",
                    }:
                        await await_capture_operation(
                            lambda: self._handle_terminal_delivery_command(
                                websocket, data
                            )
                        )
                        continue
                    if message_type in (
                        {
                            "chat_ask",
                            "knowledge_health",
                            "knowledge_list",
                            "knowledge_import",
                            "knowledge_delete",
                            "knowledge_project_update",
                            "knowledge_resolve",
                        }
                        | _OPTIONAL_STORAGE_COMMANDS
                    ):
                        # These optional operations can take seconds. Running
                        # them inline would serialize a later Start from this
                        # same authenticated UI socket behind disk/model work.
                        # The tracked task keeps control responsive; Start
                        # cancels their tokens before authorizing capture.
                        await self._dispatch_optional_command(data, requester=websocket)
                    else:
                        await await_capture_operation(
                            lambda: self.handle_command(data, requester=websocket)
                        )

        async def consume_capture_fifo():
            try:
                await _consume_capture_fifo_body()
                await drain_frame_writer()
            except asyncio.CancelledError as exc:
                # Preserve the consumer's original cancellation provenance
                # before asyncio.shield translates a cancelled child into a
                # fresh, detail-free CancelledError for the supervisor.
                defer_capture_cancellation(exc)
                if frame_writer is not None:
                    freeze_canonical_generation_ambiguity(exc)
                    await drain_frame_writer()
                raise
            except BaseException as exc:
                if frame_writer is not None:
                    freeze_canonical_generation_ambiguity(exc)
                    await drain_frame_writer()
                raise
            finally:
                # If body processing or queue.get fails, explicitly finalize the
                # async generator so its currently yielded record executes the
                # task_done() finally before unread-tail abort accounting.
                try:
                    await queue_iter.aclose()
                except BaseException:
                    pass

        consumer_task = asyncio.create_task(consume_capture_fifo())
        self._capture_recv_consumers[websocket] = consumer_task

        async def await_supervised_task(task, *, cancelled_is_done=False):
            """Shield one lifecycle task through repeated parent cancels."""
            while True:
                try:
                    return await asyncio.shield(task)
                except asyncio.CancelledError as exc:
                    # A producer cancelled by our own cutoff is expected
                    # terminal state, not evidence that the handler itself was
                    # externally cancelled. Check that provenance before the
                    # first-wins external cancellation latch.
                    current = asyncio.current_task()
                    externally_cancelled = bool(
                        current is not None and current.cancelling()
                    )
                    if (
                        cancelled_is_done
                        and task.done()
                        and task.cancelled()
                        and not externally_cancelled
                    ):
                        return None
                    defer_capture_cancellation(exc)
                    if task.done():
                        return task.result()

        consumer_failure = None
        try:
            try:
                await await_supervised_task(consumer_task)
            except _WebSocketConnectionClosed:
                pass
            except BaseException as exc:
                consumer_failure = exc
        finally:
            with contextlib.suppress(BaseException):
                preview_bridge.retire_generation(
                    conn_preview_generation,
                    capture_preview.CapturePreviewAbortReason.SESSION_ROTATED,
                )
            conn_preview_generation = None
            if drain_task is not None and not drain_task.done():
                with contextlib.suppress(BaseException):
                    if websocket not in self._capture_recv_cutoff:
                        self._capture_recv_cutoff.add(websocket)
                with contextlib.suppress(BaseException):
                    drain_task.cancel()
            if drain_task is not None:
                try:
                    await await_supervised_task(drain_task, cancelled_is_done=True)
                except BaseException as exc:
                    # Producer errors are already attached to the queue and
                    # exact recorder generation by _drain_socket.
                    recv_queue.finish(exc)
            if not consumer_task.done():
                try:
                    await await_supervised_task(consumer_task)
                except BaseException as exc:
                    if consumer_failure is None:
                        consumer_failure = exc
            if level_task is not None:
                if not level_task.done():
                    level_task.cancel()
                await await_supervised_task(
                    asyncio.gather(level_task, return_exceptions=True)
                )
            terminal_failure = consumer_failure or recv_queue.terminal_error
            if terminal_failure is not None:
                freeze_canonical_generation_ambiguity(
                    terminal_failure,
                    detail=(
                        "capture receive FIFO failed before complete canonical "
                        "admission; helper reconciliation required"
                    ),
                )
                # The iterator wrapper has already discharged its current
                # yielded record. Abort accounts only for unread memory/spool.
                with contextlib.suppress(BaseException):
                    recv_queue.abort(terminal_failure)
            join_task = asyncio.create_task(recv_queue.join())
            await await_supervised_task(join_task)
            if recv_queue.unfinished_tasks != 0:
                raise RuntimeError(
                    "capture receive FIFO cleanup left unfinished records"
                )
            try:
                recv_queue.close()
            except BaseException as exc:
                # Cleanup I/O must be bounded and cannot reintroduce unfinished
                # work after the exact accounting assertion above.
                if consumer_failure is None:
                    consumer_failure = exc
            with contextlib.suppress(BaseException):
                ingress_recorder = conn_recorder_snapshot
                if conn_session_snapshot is not None and str(
                    conn_session_snapshot
                ) == str(getattr(ingress_recorder, "session_id", None)):
                    self._fold_capture_ingress_queue_metrics(
                        recv_queue, ingress_recorder
                    )
            if recovery_notice_task is not None:
                with contextlib.suppress(BaseException):
                    await await_supervised_task(recovery_notice_task)
            self._capture_recv_queues.pop(websocket, None)
            self._capture_recv_consumers.pop(websocket, None)
            self._capture_recv_producers.pop(websocket, None)
            self._capture_recv_cancel_requested.discard(websocket)
            self._capture_recv_cutoff.discard(websocket)
            self._invalidate_storage_previews(requester=websocket)
            self.clients.discard(websocket)
            try:
                final_role = self._connection_roles.get(websocket, conn_role)
            except BaseException:
                final_role = conn_role
            try:
                registered_audio_source = self._connection_audio_sources.pop(
                    websocket, None
                )
            except BaseException:
                registered_audio_source = conn_registered_source
            retired_owner = websocket in self._retired_capture_owners
            if retired_owner:
                self._retired_capture_owners.discard(websocket)
                released_source = None
            elif final_role == ConnectionRole.AUDIO_V3:
                released_source = self._capture_admission.release(websocket)
            else:
                released_source = None
            if (
                not retired_owner
                and final_role in ConnectionRole.AUDIO
                and (released_source or registered_audio_source)
            ):
                registered_source = released_source or registered_audio_source
                try:
                    other_registered = any(
                        source == registered_source
                        for owner, source in self._connection_audio_sources.items()
                        if owner is not websocket
                    )
                    v3_still_active = (
                        registered_source in self._capture_admission.active_sources()
                    )
                except BaseException:
                    # Fail toward retaining shared topology; removing a newer
                    # owner's source is the destructive ambiguity here.
                    other_registered = True
                    v3_still_active = True
                if not other_registered and not v3_still_active:
                    self._conn_sources.discard(registered_source)
                    self._capture_accepted.discard(registered_source)
                if not v3_still_active:
                    self._capture_v3_sources.discard(registered_source)
            self._capture_protocol_states.pop(websocket, None)
            with contextlib.suppress(BaseException):
                self._non_observer_connections.discard(websocket)
            with contextlib.suppress(BaseException):
                self._connection_roles.pop(websocket, None)
            if retired_owner:
                pass
            elif released_source is not None or (
                final_role
                in {
                    ConnectionRole.AUDIO_V3,
                    ConnectionRole.AUDIO_LEGACY,
                }
                and registered_audio_source is not None
            ):
                # A real capture helper just went away. If it was the last one,
                # don't leave the session wedged as permanently "recording".
                self._schedule_orphan_watchdog(self.session_id)
            elif final_role == ConnectionRole.UI:
                # A UI client went away. P1.010: capture must never continue
                # where nobody can see it.
                self._enforce_capture_visibility()
            with contextlib.suppress(BaseException):
                print(f"[sidecar] Client disconnected ({len(self.clients)} total)")
            if deferred_capture_cancellation is not None:
                raise deferred_capture_cancellation
            if consumer_failure is not None:
                raise consumer_failure
