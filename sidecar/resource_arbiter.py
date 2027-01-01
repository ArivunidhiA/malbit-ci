"""Cross-platform admission control for all expensive Malbit model work."""
from __future__ import annotations

import collections
import contextlib
import contextvars
import enum
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import session_lifecycle


# Post-meeting deliverable jobs (job_scheduler.py's post-job kinds). They are
# never refused or cancelled by power source, thermal state or memory pressure
# (2026-12-16 owner decision); they only keep off the meeting still recording.
POST_MEETING_DELIVERABLE_KINDS = frozenset({
    "finalize", "summary", "minutes", "open_items", "diarization",
    "archive", "vad_recovery", "meeting_memory", "full_retranscribe",
})

# Used by _wrap_up_outlasts: the small wrap-up jobs for the meeting just
# stopped keep their place while a stopped meeting's MT backlog drains.
POST_MEETING_SMALL_KINDS = frozenset({
    "finalize", "summary", "minutes", "open_items", "diarization",
    "full_retranscribe",
})

# 2026-12-16: the one kind allowed to run DURING a recording besides the live
# work itself. It diarizes already-journaled audio windows so Stop only has the
# tail left. CPU lane only (<= 2 ONNX threads), and it needs no speech gap or
# idle model; live work cancels it like any OPTIONAL job.
LIVE_DIARIZATION_KIND = "diarization_live"

# 2026-12-16 owner decision ("we cant have any rules"): every deliverable kind
# -- rolling in-meeting work, live diarization, post-meeting documents -- runs
# on battery, under any thermal state and under any memory pressure. Only
# priority applies to them (captions first; OPTIONAL jobs yield to a final).
DELIVERABLE_KINDS = (
    POST_MEETING_DELIVERABLE_KINDS | {"deliverable_extract", LIVE_DIARIZATION_KIND}
)

# In-meeting rolling work. Accepted Stop cancels what of it is in flight (its
# saved partial state stays) so the meeting's post-Stop jobs get the slot at
# once; only the Stop tail (`ResourceJob.stop_tail`) may still use it.
ROLLING_KINDS = frozenset({"deliverable_extract", LIVE_DIARIZATION_KIND})

# 2026-12-17: in-meeting rolling extraction (`deliverable_extract`) has its own
# one-job lane beside the main slot, because the managed Ollama serves two
# requests at once (OLLAMA_NUM_PARALLEL=2): captions and live MT keep the main
# slot, one rolling call uses the other. A caption therefore never waits for
# a rolling call and never cancels one (a measured 20-minute replay: every
# caption job cancelled the rolling minutes call, 373 times, and 14 of 228
# lines were ever processed). A rolling call ends only by finishing, by its own
# deadline, or at Stop / a new meeting.

# 2026-12-18: captions first at the CALL boundary. The lane above stopped
# captions cancelling rolling work, but a rolling call running beside a caption
# on the same GPU nearly doubled caption tail latency (replay: p95 7.4 s ->
# 13.3 s). A rolling model call therefore STARTS only when no caption / ASR /
# live-MT job is running or queued and speech has been quiet for a moment; once
# started it is never cancelled by a caption (the caption runs on the other
# Ollama slot). Every model call of a rolling job asks first
# (rolling_call_boundary), so a multi-call chunk also waits for a gap between
# its calls. A talk-heavy meeting still progresses: with no gap for
# ROLLING_FORCE_AFTER_SEC one call may start in a caption-idle instant (then
# one per ROLLING_FORCED_INTERVAL_SEC), and after a further
# ROLLING_FORCE_HARD_SEC it starts even beside a caption.
ROLLING_QUIET_SEC = 0.5          # speech and caption work idle this long = a gap
ROLLING_FORCE_AFTER_SEC = 60.0   # no gap for this long: one call at a caption-idle instant
ROLLING_FORCED_INTERVAL_SEC = 20.0   # while still no gap: at most one forced call per this
ROLLING_FORCE_HARD_SEC = 60.0    # forced and captions never idle for this much longer: start anyway
# Three live workers share one FIFO. Keep their places through the first
# hard fallback and three start intervals. Stop cancels queued work separately.
ROLLING_ADMISSION_SECONDS = (ROLLING_FORCE_AFTER_SEC + ROLLING_FORCE_HARD_SEC
                             + 3 * ROLLING_FORCED_INTERVAL_SEC)
ROLLING_BOUNDARY_MAX_WAIT_SEC = 90.0  # a call gives up waiting here (the chunk resumes later)
ROLLING_POLL_SEC = 0.05          # a waiting rolling call re-checks the gate this often

_ROLLING_CALL: contextvars.ContextVar = contextvars.ContextVar("rolling_call", default=None)


def rolling_call_boundary() -> float:
    """Block until the calling rolling job may start its next model call.

    Every model call of an in-meeting rolling job (minutes, open items,
    summary) calls this first, on the thread running the job's operation. It
    returns the seconds waited; outside a rolling job it returns at once. It
    raises JobCancelled when the job is cancelled (Stop, a new meeting) or the
    wait exceeds ROLLING_BOUNDARY_MAX_WAIT_SEC."""
    context = _ROLLING_CALL.get()
    if context is None:
        return 0.0
    arbiter, job = context
    return arbiter._rolling_boundary(job)


# Resource classes that never touch the GPU/accelerator (offline diarization:
# ONNX on CPU). They get their own one-job lane beside the main slot, under
# exactly the same admission rules; everything else stays single-slot.
CPU_ONLY_RESOURCE_CLASSES = frozenset({"cpu_only"})

# R-15: how long an abandoned-but-still-running operation may hold the
# accelerator slot before the arbiter gives up on it. See register_orphan().
try:
    ORPHAN_MAX_HOLD_SEC = 60.0
except ValueError:
    ORPHAN_MAX_HOLD_SEC = 60.0


class MeetingEpoch:
    """Identity of the current meeting, so a job of an OLD session can never
    run inside (or be charged to) the current one. This is correctness, not
    environment policy: it never looks at power, thermal or memory state.

    `start_session()` is called after a durable capture session is admitted
    (every Start path does); each new session gets a monotonically increasing
    in-process epoch. `finish_session()` marks Stop; repeating either boundary
    for the same session is idempotent. The arbiter serializes all methods on
    its condition lock.
    """

    def __init__(self):
        self._session_id: str | None = None
        self._session_epoch = 0
        self._finished = False

    @staticmethod
    def _identity(session_id: str) -> str:
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("meeting session identity is invalid")
        return session_id

    def start_session(self, session_id: str) -> tuple[int, bool]:
        """Commit one successfully-admitted session; return (epoch, changed)."""
        identity = self._identity(session_id)
        if identity == self._session_id:
            return self._session_epoch, False
        self._session_epoch += 1
        self._session_id = identity
        self._finished = False
        return self._session_epoch, True

    def finish_session(self, session_id: str) -> bool:
        identity = self._identity(session_id)
        if identity != self._session_id or self._finished:
            return False
        self._finished = True
        return True

    def is_live(self, session_id: str) -> bool:
        """True while this is the current meeting and Stop has not been accepted."""
        return session_id == self._session_id and not self._finished

    def epoch_for(self, session_id: str) -> int | None:
        """Return the current immutable epoch for this session, else None."""
        return self._session_epoch if session_id == self._session_id else None


class Priority(enum.IntEnum):
    # A person waiting at an idle UI outranks recovery/backlog work. Live
    # capture still wins independently: Start cancels the registered chat
    # token before admission and the Ollama client closes cooperatively. This
    # separate lane prevents a large durable MT recovery backlog from
    # repeatedly killing every cold chat model load while the HUD says Ready.
    USER_INTERACTIVE = 0
    FINAL_ASR = 1
    FINAL_MT = 2
    STRICT_MT_RETRY = 3
    DEFERRED_MT = 4
    OPTIONAL = 5


class JobDeferred(RuntimeError):
    """The durable caller must persist this authoritative job for recovery.

    ``reason`` names why admission was refused when the arbiter knows it (a
    short code, never meeting content); None otherwise."""

    reason: str | None = None


class JobCancelled(RuntimeError):
    """Optional/obsolete work was cancelled before or during admission.

    ``cause`` says who cancelled it (e.g. "thermal:critical",
    "preempted by chat (USER_INTERACTIVE)"), or None when the raiser did not
    know."""

    def __init__(self, *args, cause: str | None = None):
        super().__init__(*args)
        self.cause = cause


class OperationWatchdogTimeout(JobCancelled):
    """`run_bounded`'s operation exceeded its wall-clock budget (or the
    caller's cancel signal fired) before returning on its own.

    Subclasses JobCancelled on purpose: every existing call site that submits
    through the arbiter already treats JobCancelled as "this job's work was
    obsoleted, handle it exactly like a scheduler-level cancel" (see
    run_arbitrated / _commit_tick / the final-decode call site). A watchdog
    timeout should degrade the same way with zero new call-site plumbing —
    the distinct subclass only exists so logs/tests can tell "the scheduler
    cancelled this" apart from "the underlying engine never returned."
    """


class CancelToken:
    def __init__(self):
        self._event = threading.Event()
        self._callbacks: list[Callable[[], None]] = []
        self._lock = threading.Lock()
        # Who set the event first; the one line that explains a cancelled job.
        self.cause: str | None = None

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def event(self) -> threading.Event:
        return self._event

    def on_cancel(self, callback: Callable[[], None]) -> None:
        with self._lock:
            if self._event.is_set():
                callback()
            else:
                self._callbacks.append(callback)

    def cancel(self, cause: str | None = None) -> None:
        with self._lock:
            if self._event.is_set():
                return
            self.cause = cause
            self._event.set()
            callbacks, self._callbacks = self._callbacks, []
        for callback in callbacks:
            try:
                callback()
            except Exception:
                pass


@dataclass
class ResourceJob:
    session_id: str
    channel: str
    kind: str
    priority: Priority
    resource_class: str = "accelerator_quality"
    model_digest: str = "unknown"
    payload_reference: str | None = None
    created_at: float = field(default_factory=time.monotonic)
    deadline: float | None = None
    cancel_token: CancelToken = field(default_factory=CancelToken)
    job_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    # R0.001: job_id's this job must wait behind (e.g. a revision job that
    # supersedes a specific preview, or a diarization pass that depends on a
    # specific final). Empty by default — no existing caller sets this, so
    # admission order for every currently-implemented job kind is byte-for-byte
    # unchanged; `_pick()` only special-cases a job once something actually
    # names a dependency. A referenced job_id that is neither active nor
    # waiting (already finished, cancelled, or never existed) is treated as
    # satisfied — dependencies gate ordering, they are not a second admission
    # channel and can never deadlock a job open forever.
    dependencies: tuple[str, ...] = ()
    # Artifact-producing operations historically held a session producer
    # lease for their complete runtime.  Keep that fail-closed default for
    # every caller.  A job may opt out only when its operation is pure model
    # inference and performs its own short, digest-verified publication lease
    # afterwards (currently the summary and minutes post-jobs).
    lease_artifacts_during_operation: bool = True
    # Only the in-meeting rolling work sets this: admission then ignores
    # speech_active(). Honoured for "deliverable_extract" and
    # LIVE_DIARIZATION_KIND only.
    speech_tolerant: bool = False
    # The one-bounded-call tail extraction Stop itself starts for the rolling
    # minutes / open items: the only "deliverable_extract" admitted after Stop.
    stop_tail: bool = False
    # Kinds of the jobs that were running when this one was queued (set by
    # run()); content-free timing evidence of what it had to wait behind.
    queued_behind: tuple[str, ...] = ()


@dataclass
class _Waiting:
    sequence: int
    job: ResourceJob


class ResourceArbiter:
    """Quality-accelerator admission with priority/channel fairness.

    Calls execute on their submitting worker thread after deterministic
    admission. That avoids a second executor and lets existing ML libraries
    retain their thread affinity.  The production default is one job at a
    time.  M-57's evidence-gated ``dual_slot`` experiment may admit exactly
    one FINAL_ASR beside exactly one FINAL_MT; all other work remains strictly
    single-slot.

    ``asr_beside_mt`` is the one-directional live rule (2026-12-18): a
    FINAL_ASR may start beside a FINAL_MT that is already running, so the next
    caption's speech recognition never waits out the previous utterance's
    whole translation (1-4 s in a measured replay). The reverse never holds:
    a translation is not admitted while a recognition runs or is queued, and
    nothing else overlaps.
    """

    THERMAL_STATES = {"nominal", "fair", "serious", "critical", "unknown"}
    PRESSURE_STATES = {"nominal", "fair", "serious", "critical", "unknown"}

    def __init__(self, enabled: bool = True, speech_active: Callable[[], bool] | None = None,
                 recording_active: Callable[[], bool] | None = None,
                 trace_limit: int = 2_000, starvation_sec: float = 1.0,
                 dual_slot: bool = False, asr_beside_mt: bool = False):
        self.enabled = enabled
        self.dual_slot = bool(dual_slot)
        self.asr_beside_mt = bool(asr_beside_mt)
        self.speech_active = speech_active or (lambda: False)
        self.recording_active = recording_active or (lambda: False)
        self._cv = threading.Condition()
        self._waiting: list[_Waiting] = []
        self._active: ResourceJob | None = None
        # Kept separate from `_active` so every pre-M-57 caller/test retaining
        # the established single-active shape stays compatible.  A peer can
        # only exist when `_active` is the complementary FINAL_ASR/FINAL_MT.
        self._active_peer: ResourceJob | None = None
        # The CPU lane: at most one CPU-only job, beside the main slot.
        self._active_cpu: ResourceJob | None = None
        # The rolling lane: at most one in-meeting extraction, beside the main
        # slot (see the 2026-12-17 note above).
        self._active_rolling: ResourceJob | None = None
        # Captions-first gate state (see rolling_call_boundary).
        self._last_caption_event = float("-inf")   # a caption job queued or finished
        self._last_speech_seen = float("-inf")     # speech_active() last read True
        self._rolling_force_at = 0.0               # when a forced call becomes allowed
        self._rolling_seen_at = float("-inf")      # the gate was last evaluated
        # Disabling priority scheduling leaves capture exclusion and meeting
        # ownership in effect for post-meeting and in-meeting deliverable work.
        self._unscheduled_deliverables: dict[int, ResourceJob] = {}
        self._sequence = 0
        self._last_channel: str | None = None
        self._thermal_state = "unknown"
        self._pressure_state = "unknown"
        self._power_source: str | None = None
        self._trace = collections.deque(maxlen=trace_limit)
        self._trace_sequence = 0
        self._queue_ms = collections.deque(maxlen=200)
        self._deferred_current: set[str] = set()
        self._deferred_lifetime = 0
        self._starvation_sec = max(0.0, float(starvation_sec))
        # A scheduler operation can return after it closes a timed-out HTTP
        # response while the transport's worker thread is still unwinding.
        # Track those workers independently: queue-empty/_active=None alone is
        # not sufficient evidence that the app-owned model runtime is idle.
        self._transports: dict[str, dict[str, Any]] = {}
        # R-15 (QA audit 2026-08-08 N-10): operations whose CALLER was released
        # by run_bounded's watchdog but which are still physically executing on
        # an abandoned thread. See register_orphan().
        self._orphans: dict[str, dict[str, Any]] = {}
        self._meeting_epoch = MeetingEpoch()

    def start_new_meeting(self, session_id: str) -> bool:
        """Commit the meeting epoch after this session's capture admission.

        The protocol handler must call this only after the durable recorder
        and capture-recovery OPENs own ``session_id``. A repeat for the same
        session (reconnect, delayed model attachment, or duplicate Start) is
        idempotent. A different admitted session
        gets a fresh epoch.
        """
        cause = f"new meeting {session_id}"
        with self._cv:
            # A new live meeting preempts every older optional extraction.
            # Epoch identity keeps an old session's job out of this meeting;
            # cancellation stops that stale operation from using the
            # accelerator and delaying this meeting in the first place.
            for waiting in self._waiting:
                if (
                    waiting.job.session_id != session_id
                    and waiting.job.priority >= Priority.OPTIONAL
                ):
                    waiting.job.cancel_token.cancel(cause)
            for active in self._active_jobs():
                if (
                    active.session_id != session_id
                    and active.priority >= Priority.OPTIONAL
                ):
                    active.cancel_token.cancel(cause)
            for active in self._unscheduled_deliverables.values():
                if active.session_id != session_id:
                    active.cancel_token.cancel(cause)
            _epoch, changed = self._meeting_epoch.start_session(session_id)
            if changed:
                self._rolling_seen_at = float("-inf")   # the force clock restarts with the meeting
            self._cv.notify_all()
            return changed

    def finish_meeting(self, session_id: str | None) -> bool:
        """Mark the meeting finished when an accepted Stop ends capture."""
        if not session_id:
            return False
        with self._cv:
            finished = self._meeting_epoch.finish_session(session_id)
            if finished:
                self._cancel_rolling(session_id, "meeting stopped")
                self._cv.notify_all()
            return finished

    def _cancel_rolling(self, session_id: str, cause: str) -> None:
        """Stop: cancel this meeting's in-flight and queued rolling jobs at
        once (the Stop tail is exempt). Caller holds
        ``_cv``."""
        doomed = [item.job for item in self._waiting]
        doomed += list(self._active_jobs()) + list(self._unscheduled_deliverables.values())
        for job in doomed:
            if (job.session_id == session_id and job.kind in ROLLING_KINDS
                    and not job.stop_tail):
                job.cancel_token.cancel(cause)

    def _refuse_stopped_rolling(self, job: ResourceJob) -> None:
        if self._rolling_stopped(job):
            refused = JobDeferred(f"{job.kind} refused: its meeting was stopped")
            refused.reason = "meeting_stopped"
            raise refused

    def _rolling_stopped(self, job: ResourceJob) -> bool:
        """A rolling job of a meeting whose Stop was accepted (not the tail)."""
        return (job.kind in ROLLING_KINDS and not job.stop_tail
                and self._meeting_epoch.epoch_for(job.session_id) is not None
                and not self._meeting_epoch.is_live(job.session_id))

    def _active_jobs(self) -> tuple[ResourceJob, ...]:
        """Return the complete active set. Caller must hold ``_cv``."""
        return tuple(job for job in (self._active, self._active_peer, self._active_cpu,
                                     self._active_rolling)
                     if job is not None)

    def _dual_pair_allowed(self, job: ResourceJob) -> bool:
        """Whether ``job`` may use the narrowly-scoped second slot.

        This is intentionally an allowlist, not a generic capacity counter.
        M-57's ``dual_slot``: exactly the FINAL_ASR/FINAL_MT priority pair, in
        either order. ``asr_beside_mt``: only a FINAL_ASR arriving while a
        FINAL_MT runs. Strict retries, deferred drains, optional work,
        critical state, and orphaned operations can never overlap anything.
        """
        if ((not self.dual_slot and not self.asr_beside_mt) or self._active is None
                or self._active_peer is not None or self._orphans
                or self._thermal_state == "critical"
                or self._pressure_state == "critical"):
            return False
        if (self._active.resource_class != "accelerator_quality"
                or job.resource_class != "accelerator_quality"):
            return False
        if self.dual_slot:
            return {self._active.priority, job.priority} == {
                Priority.FINAL_ASR,
                Priority.FINAL_MT,
            }
        return (job.priority == Priority.FINAL_ASR
                and self._active.priority == Priority.FINAL_MT)

    @staticmethod
    def _cpu_lane(job: ResourceJob) -> bool:
        return job.resource_class in CPU_ONLY_RESOURCE_CLASSES

    @staticmethod
    def _rolling_lane(job: ResourceJob) -> bool:
        return job.kind == "deliverable_extract"

    def _is_caption_job(self, job: ResourceJob) -> bool:
        """Live caption work: ASR, live/preview MT, chat, speaker labelling,
        anything on the main slot that is not a deliverable."""
        return (not self._rolling_lane(job) and not self._cpu_lane(job)
                and job.kind not in DELIVERABLE_KINDS)

    def _captions_busy(self) -> bool:
        """A caption/ASR/live-MT job is running or queued. Caller holds ``_cv``."""
        if any(job is not None and self._is_caption_job(job)
               for job in (self._active, self._active_peer)):
            return True
        return any(self._is_caption_job(item.job) and not item.job.cancel_token.is_cancelled()
                   for item in self._waiting)

    def _rolling_gate(self, job: ResourceJob) -> tuple[bool, bool]:
        """(open, forced): whether this rolling job may start a model call now.

        Open when no caption job is running or queued and nothing was heard or
        captioned for ROLLING_QUIET_SEC. With no such gap for
        ROLLING_FORCE_AFTER_SEC it opens at a caption-idle instant (forced; at
        most one per ROLLING_FORCED_INTERVAL_SEC), and ROLLING_FORCE_HARD_SEC
        later even beside a caption. The Stop tail, an idle meeting (nothing
        recording) and a stopped meeting are not gated. Caller holds ``_cv``."""
        if (job.stop_tail or not self.recording_active()
                or not self._meeting_epoch.is_live(job.session_id)):
            return True, False
        now = time.monotonic()
        # A long model call can go unpolled while its chunk still owns the lane.
        # Keep the interval measured from its start, including inference time.
        if now - self._rolling_seen_at > 10.0 and (
                self._active_rolling is None or self._active_rolling.session_id != job.session_id):
            self._rolling_force_at = now + ROLLING_FORCE_AFTER_SEC
        self._rolling_seen_at = now
        try:
            if self.speech_active():
                self._last_speech_seen = now
        except Exception:
            self._last_speech_seen = now
        busy = self._captions_busy()
        if busy:
            self._last_caption_event = now
        if (not busy
                and now - max(self._last_caption_event, self._last_speech_seen)
                >= ROLLING_QUIET_SEC):
            self._rolling_force_at = now + ROLLING_FORCE_AFTER_SEC
            return True, False
        if now >= self._rolling_force_at and (
                not busy or now >= self._rolling_force_at + ROLLING_FORCE_HARD_SEC):
            return True, True
        return False, False

    def _rolling_boundary(self, job: ResourceJob) -> float:
        started = time.monotonic()
        with self._cv:
            while True:
                if job.cancel_token.is_cancelled():
                    raise JobCancelled(job.job_id, cause=job.cancel_token.cause)
                allowed, forced = self._rolling_gate(job)
                now = time.monotonic()
                if allowed:
                    if forced:
                        self._rolling_force_at = now + ROLLING_FORCED_INTERVAL_SEC
                    if not job.stop_tail:
                        self._event("rolling_call", job, forced=forced,
                                    waited_ms=(now - started) * 1000)
                    return now - started
                if now - started >= ROLLING_BOUNDARY_MAX_WAIT_SEC:
                    raise JobCancelled(job.job_id, cause="rolling call waited for captions")
                self._cv.wait(timeout=ROLLING_POLL_SEC)

    def _note_caption_event(self, job: ResourceJob) -> None:
        if self._is_caption_job(job):
            self._last_caption_event = time.monotonic()

    def _slot_available(self, job: ResourceJob) -> bool:
        if self._cpu_lane(job):
            return self._active_cpu is None
        if self._rolling_lane(job):
            return self._active_rolling is None
        if self._active is None:
            return self._active_peer is None
        return self._dual_pair_allowed(job)

    def _activate(self, job: ResourceJob) -> None:
        if self._cpu_lane(job):
            self._active_cpu = job
            return
        if self._rolling_lane(job):
            self._active_rolling = job
            return
        if self._active is None:
            self._active = job
            return
        if not self._dual_pair_allowed(job):  # defensive invariant
            raise RuntimeError("invalid ResourceArbiter dual-slot admission")
        self._active_peer = job

    def _deactivate(self, job: ResourceJob) -> None:
        if self._active_cpu is job:
            self._active_cpu = None
        elif self._active_rolling is job:
            self._active_rolling = None
        elif self._active_peer is job:
            self._active_peer = None
        elif self._active is job:
            # Keep the compatibility field populated while the peer remains.
            self._active = self._active_peer
            self._active_peer = None

    @property
    def thermal_state(self) -> str:
        with self._cv:
            return self._thermal_state

    def cancel_session(self, session_id: str) -> None:
        """Cancel queued and admitted work for exactly one purge target."""
        cause = f"session {session_id} purged or retired"
        with self._cv:
            for waiting in self._waiting:
                if waiting.job.session_id == session_id:
                    waiting.job.cancel_token.cancel(cause)
            for active in self._active_jobs():
                if active.session_id == session_id:
                    active.cancel_token.cancel(cause)
            for active in self._unscheduled_deliverables.values():
                if active.session_id == session_id:
                    active.cancel_token.cancel(cause)
            self._event("session_cancel", session_id=session_id)
            self._cv.notify_all()

    # Thermal state, memory pressure and power source are recorded and traced
    # but never refuse, defer or cancel work (2026-12-16 owner decision:
    # "everything always runs"). Critical memory pressure only serialises: it
    # turns the dual slot off (see _dual_pair_allowed).
    def set_thermal_state(self, state: str) -> None:
        if state not in self.THERMAL_STATES:
            raise ValueError(f"unknown thermal state: {state}")
        with self._cv:
            self._thermal_state = state
            self._event("thermal", state=state)
            self._cv.notify_all()

    def set_pressure_state(self, state: str) -> None:
        if state not in self.PRESSURE_STATES:
            raise ValueError(f"unknown pressure state: {state}")
        with self._cv:
            self._pressure_state = state
            self._event("pressure", state=state)
            self._cv.notify_all()

    def set_power_source(self, source: str | None) -> None:
        if source not in {None, "ac", "battery"}:
            raise ValueError(f"unknown power source: {source}")
        with self._cv:
            self._power_source = source
            self._event("power", source=source)
            self._cv.notify_all()

    def _event(self, event: str, job: ResourceJob | None = None, **extra: Any) -> None:
        self._trace_sequence += 1
        self._trace.append({"monotonic": time.monotonic(), "event": event,
                            "sequence": self._trace_sequence,
                            "job_id": job.job_id if job else None,
                            "session_id": job.session_id if job else None,
                            "channel": job.channel if job else None,
                            "kind": job.kind if job else None,
                            # R0.001: resource_class was declared on every
                            # ResourceJob but never read anywhere (a dead
                            # field). Surfacing it in the trace makes it a
                            # real, observable part of the scheduler record
                            # instead of write-only metadata, with zero
                            # admission-behavior change.
                            "resource_class": job.resource_class if job else None,
                            **extra})

    def _wrap_up_outlasts(self, wrap_up: ResourceJob, arrival: ResourceJob) -> bool:
        """Whether a wrap-up document keeps its place against this arrival.

        Translation of a stopped meeting's backlog keeps arriving while the
        app is idle (the durable MT recovery drain; it escalates to FINAL_MT
        after a couple of minutes). Cancelling every active or queued wrap-up
        job on each arrival meant no document could ever finish. With no
        recording the arrival simply waits its turn in the single slot; a
        chat question and final ASR still pre-empt, and any capture
        (`recording_active`) pre-empts as before.
        """
        return (
            wrap_up.kind in POST_MEETING_SMALL_KINDS
            and arrival.priority in {
                Priority.FINAL_MT, Priority.STRICT_MT_RETRY, Priority.DEFERRED_MT,
            }
            and not self.recording_active()
        )

    @staticmethod
    def _speech_tolerated(job: ResourceJob) -> bool:
        return bool(job.speech_tolerant) and job.kind in {
            "deliverable_extract", LIVE_DIARIZATION_KIND}

    def _refusal_reason(self, job: ResourceJob) -> str | None:
        """Why an OPTIONAL in-meeting job is not admitted right now, as a short
        code (no content). Caller holds ``_cv``. Only the kinds with in-meeting
        admission rules answer; the others return None."""
        if job.kind not in ROLLING_KINDS:
            return None
        if self._rolling_stopped(job):
            return "meeting_stopped"
        if job.kind == LIVE_DIARIZATION_KIND:
            if not self.recording_active():
                return "not_recording"
            return "cpu_lane_busy"
        if self.speech_active() and not self._speech_tolerated(job):
            return "speech_active"
        if self._meeting_epoch.epoch_for(job.session_id) is None:
            return "no_session_epoch"
        if not self._rolling_gate(job)[0]:
            return "no_gap"
        return "slot_busy"

    def _allowed(self, job: ResourceJob) -> bool:
        """Admission is priority and correctness only: no power, thermal or
        memory-pressure rule refuses anything (2026-12-16 owner decision)."""
        if job.priority < Priority.OPTIONAL:
            return True
        if job.kind in DELIVERABLE_KINDS:
            # Someone speaking keeps a non-speech-tolerant rolling job out; a post-
            # meeting job never runs on the meeting still being recorded (but
            # does run beside another meeting's capture); a job of an old
            # session never runs in the current meeting.
            if self._rolling_stopped(job):
                return False
            if job.kind == LIVE_DIARIZATION_KIND:
                # CPU lane (<= 2 ONNX threads, off the accelerator): needs no
                # speech gap and no idle model, so it runs continuously.
                return self._cpu_lane(job) and bool(self.recording_active())
            if self.speech_active() and not self._speech_tolerated(job):
                return False
            if job.kind == "deliverable_extract":
                return (self._meeting_epoch.epoch_for(job.session_id) is not None
                        and self._rolling_gate(job)[0])
            # The MT caller can return before its transport closes; keep the old
            # context isolated until that I/O retires.
            return not (self._meeting_epoch.is_live(job.session_id) or self._transports)
        # Speaker labeling, preview/revision MT, resample revision, overlap
        # detection, chat: OPTIONAL priority (every authoritative job still
        # preempts them) and nothing else.
        return True

    def _unmet_dependencies(self, job: ResourceJob) -> bool:
        """True if `job` names a dependency job_id that is still active or
        waiting (R0.001). A dependency satisfies itself the moment its job_id
        leaves both `_active` and `_waiting`, however that happened
        (finished, cancelled, or deferred) — dependencies gate ordering only,
        never introduce a separate durability/deadlock requirement.

        A CANCELLED waiting job is already satisfied even though it is still
        physically in `_waiting`: `_pick()` filters cancelled jobs out of
        `eligible`, so it is guaranteed never to execute, and it removes
        itself from `_waiting` only when its own submitting thread next wakes
        (up to one 0.25s condition-wait tick later). Treating it as an unmet
        dependency in the meantime is a real priority inversion, not just an
        academic one: `run()` cancels every queued OPTIONAL job the instant
        authoritative work is queued, so an authoritative job that declares an
        optional prerequisite (a revision that supersedes a specific preview,
        say) would be blocked for up to a full tick by the very job its own
        arrival just killed. It can never execute, so waiting on it buys
        nothing and costs live latency."""
        if not job.dependencies:
            return False
        blockers = set(job.dependencies)
        # NB: an ACTIVE job is deliberately still a blocker even when
        # cancelled — it is physically executing its operation until that
        # operation returns, and the single-slot rule already makes every
        # other job wait for it regardless.
        if any(active.job_id in blockers for active in self._active_jobs()):
            return True
        return any(item.job.job_id in blockers for item in self._waiting
                    if item.job.job_id != job.job_id
                    and not item.job.cancel_token.is_cancelled())

    def _pick(self) -> _Waiting | None:
        eligible = [item for item in self._waiting
                    if not item.job.cancel_token.is_cancelled() and self._allowed(item.job)
                    and not self._unmet_dependencies(item.job)
                    and self._slot_available(item.job)]
        if not eligible:
            return None
        now = time.monotonic()
        # Strict priority handles normal bursts. Once authoritative work has
        # aged, earliest-deadline-first prevents continuous ASR from starving MT.
        aged = [
            item for item in eligible
            if item.job.priority <= Priority.DEFERRED_MT
            and now - item.job.created_at >= self._starvation_sec
        ]
        if aged:
            return min(
                aged,
                key=lambda item: (
                    item.job.deadline if item.job.deadline is not None else float("inf"),
                    item.sequence,
                ),
            )
        priority = min(item.job.priority for item in eligible)
        same = sorted((item for item in eligible if item.job.priority == priority),
                      key=lambda item: item.sequence)
        if self._last_channel is not None:
            other = next((item for item in same
                          if item.job.channel != self._last_channel), None)
            if other is not None:
                return other
        return same[0]

    def run(self, job: ResourceJob, operation: Callable[[], Any]) -> Any:
        if (
            not job.lease_artifacts_during_operation
            and job.kind
            not in {
                "summary",
                "diarization",
                "finalize",
                "minutes",
                "open_items",
                "archive",
                "vad_recovery",
                "meeting_memory",
                "full_retranscribe",
            }
        ):
            raise ValueError(
                "artifact-lease-free inference is restricted to digest-verified jobs"
            )
        if not self.enabled:
            # Disabling priority scheduling does not disable capture exclusion
            # or meeting ownership: a signed profile may turn arbitration off,
            # but it may not grant unowned deliverable work.
            if job.kind == LIVE_DIARIZATION_KIND:
                raise JobDeferred("in-meeting diarization needs admission control")
            post_meeting = (
                job.priority >= Priority.OPTIONAL
                and job.kind in POST_MEETING_DELIVERABLE_KINDS
            )
            tracked = post_meeting or job.kind == "deliverable_extract"
            with self._cv:
                self._refuse_stopped_rolling(job)
                if self._orphans:
                    raise JobDeferred("model operation retirement is not proven")
                if post_meeting and self._meeting_epoch.is_live(job.session_id):
                    raise JobDeferred("post-meeting work is blocked by its own live capture")
                if post_meeting and self._transports:
                    raise JobDeferred("post-meeting work is blocked by active model transport")
                if (
                    job.kind == "deliverable_extract"
                    and self._meeting_epoch.epoch_for(job.session_id) is None
                ):
                    raise JobDeferred(
                        "deliverable_extract has no session-owned meeting"
                    )
                if tracked:
                    self._unscheduled_deliverables[id(job)] = job
            try:
                lease = (
                    session_lifecycle.artifact_producer(job.session_id)
                    if job.lease_artifacts_during_operation
                    else contextlib.nullcontext()
                )
                with lease:
                    if post_meeting and job.cancel_token.is_cancelled():
                        raise JobCancelled(job.job_id, cause=job.cancel_token.cause)
                    return operation()
            finally:
                with self._cv:
                    if tracked:
                        self._unscheduled_deliverables.pop(id(job), None)
                    self._cv.notify_all()
        with self._cv:
            self._refuse_stopped_rolling(job)
            self._sequence += 1
            waiting = _Waiting(self._sequence, job)
            self._waiting.append(waiting)
            job.queued_behind = tuple(sorted(active.kind for active in self._active_jobs()))
            self._event("queued", job, priority=int(job.priority),
                        behind=list(job.queued_behind))
            self._note_caption_event(job)
            if job.priority <= Priority.DEFERRED_MT:
                # Authoritative live work invalidates queued previews/revisions.
                cause = f"preempted by {job.kind} ({job.priority.name})"
                for item in self._waiting:
                    # Rolling extraction has its own lane: a caption neither
                    # cancels it nor waits for it.
                    if (item is not waiting and item.job.priority >= Priority.OPTIONAL
                            and not self._rolling_lane(item.job)
                            and not self._wrap_up_outlasts(item.job, job)):
                        item.job.cancel_token.cancel(cause)
                for active in self._active_jobs():
                    if (active.priority >= Priority.OPTIONAL
                            and not self._rolling_lane(active)
                            and not self._wrap_up_outlasts(active, job)):
                        active.cancel_token.cancel(cause)
            while True:
                if job.cancel_token.is_cancelled():
                    self._waiting.remove(waiting)
                    self._event("cancelled", job)
                    self._cv.notify_all()
                    raise JobCancelled(job.job_id, cause=job.cancel_token.cause)
                now = time.monotonic()
                if job.deadline is not None and now >= job.deadline:
                    self._waiting.remove(waiting)
                    self._record_deferred(job)
                    reason = self._refusal_reason(job)
                    self._event("deferred", job, reason="deadline", refusal=reason)
                    self._cv.notify_all()
                    deferred = JobDeferred(f"{job.kind} exceeded admission deadline")
                    deferred.reason = reason
                    raise deferred
                # R-15: `_orphans` is a hard admission block. An abandoned
                # watchdogged decode is STILL running on the accelerator (and
                # still holding main.py's stt_gpu_lock); admitting anything
                # else here recreates exactly the Whisper/Ollama Metal
                # contention this arbiter exists to prevent.
                picked = self._pick() if not self._orphans else None
                if picked is waiting:
                    self._waiting.remove(waiting)
                    self._activate(job)
                    if not self._cpu_lane(job):
                        self._last_channel = job.channel  # GPU fairness only
                    self._cv.notify_all()
                    queued_ms = (now - job.created_at) * 1000
                    self._queue_ms.append(queued_ms)
                    self._event(
                        "started",
                        job,
                        queue_ms=queued_ms,
                        active_job_count=len(self._active_jobs()),
                        dual_slot=self._active_peer is not None,
                    )
                    break
                timeout = ROLLING_POLL_SEC if (
                    self._rolling_lane(job) and not job.stop_tail) else 0.25
                if job.deadline is not None:
                    timeout = min(timeout, max(0.001, job.deadline - now))
                self._cv.wait(timeout=timeout)
        try:
            if job.cancel_token.is_cancelled():
                raise JobCancelled(job.job_id, cause=job.cancel_token.cause)
            lease = (
                session_lifecycle.artifact_producer(job.session_id)
                if job.lease_artifacts_during_operation
                else contextlib.nullcontext()
            )
            gated = self._rolling_lane(job) and not job.stop_tail
            token = _ROLLING_CALL.set((self, job)) if gated else None
            try:
                with lease:
                    return operation()
            finally:
                if token is not None:
                    _ROLLING_CALL.reset(token)
        finally:
            with self._cv:
                self._note_caption_event(job)
                active_count = len(self._active_jobs())
                self._event("finished", job,
                            cancelled=job.cancel_token.is_cancelled(),
                            active_job_count_before_finish=active_count)
                self._deactivate(job)
                self._cv.notify_all()

    def _record_deferred(self, job: ResourceJob) -> None:
        if job.job_id not in self._deferred_current:
            self._deferred_current.add(job.job_id)
            self._deferred_lifetime += 1

    def resolve_deferred(self, job_id: str) -> bool:
        """Remove one currently durable deferred job after its drain commits."""
        with self._cv:
            existed = job_id in self._deferred_current
            self._deferred_current.discard(job_id)
            if existed:
                self._event("deferred_resolved", resolved_job_id=job_id)
                self._cv.notify_all()
            return existed

    @contextlib.contextmanager
    def transport_activity(self, kind: str = "model_transport"):
        """Hold an idle-blocking lease for the actual model/HTTP lifetime.

        The lease belongs on the thread performing I/O, not merely around the
        scheduler caller.  That distinction keeps a timed-out request visible
        until its socket worker has genuinely exited.
        """
        transport_id = str(uuid.uuid4())
        with self._cv:
            self._transports[transport_id] = {
                "kind": kind,
                "started_at": time.monotonic(),
            }
            self._event(
                "transport_started",
                transport_id=transport_id,
                transport_kind=kind,
            )
            self._cv.notify_all()
        try:
            yield transport_id
        finally:
            with self._cv:
                transport = self._transports.pop(transport_id, None)
                self._event(
                    "transport_finished",
                    transport_id=transport_id,
                    transport_kind=(transport or {}).get("kind", kind),
                )
                self._cv.notify_all()

    def register_orphan(self, done: threading.Event, *,
                        kind: str = "abandoned_operation",
                        max_hold_sec: float | None = None) -> str:
        """Reserve the accelerator slot for an operation the caller has given
        up waiting for but which is STILL PHYSICALLY RUNNING (R-15, QA audit
        2026-08-08 N-10).

        `run_bounded` bounds how long the CALLER waits; Python cannot kill the
        worker thread, so an abandoned mlx-whisper decode keeps running (and
        keeps holding main.py's `stt_gpu_lock`) after `OperationWatchdogTimeout`
        propagates. `run()`'s `finally` then cleared `_active`, so the arbiter
        believed the accelerator was free and happily admitted an Ollama MT
        call to run CONCURRENTLY with a live Whisper decode on the same Metal
        device — the precise contention the single-slot rule exists to prevent,
        and it only ever happened in the already-degraded state where the
        machine could least afford it.

        Registering the still-running operation keeps admission blocked until
        `done` is set. It is deliberately NOT a `ResourceJob`: it has no
        priority, cannot be preempted, and nothing can be scheduled ahead of it
        — it is a statement about the hardware, not a request for it.

        `max_hold_sec` bounds that statement, because R0.004's original point
        still holds: a decode that never returns AT ALL must not starve every
        other resource class forever. In practice an abandoned decode is slow,
        not hung, and finishes seconds after the watchdog gives up. If one
        really never finishes, the hold is released with a loud line — a
        degraded machine is a better outcome than a frozen one — and the fact
        is recorded in the trace either way.
        """
        if max_hold_sec is None:
            max_hold_sec = ORPHAN_MAX_HOLD_SEC
        orphan_id = str(uuid.uuid4())
        with self._cv:
            # If a dual pair was already admitted when one operation became an
            # orphan, cooperatively stop both scheduler-owned calls.  The
            # orphan itself cannot be killed, but no peer or future job is
            # allowed to continue sharing the accelerator knowingly.
            for active in self._active_jobs():
                active.cancel_token.cancel(f"orphaned {kind} holds the accelerator")
            self._orphans[orphan_id] = {"kind": kind, "started_at": time.monotonic()}
            self._event("orphan_started", orphan_id=orphan_id, orphan_kind=kind)
            self._cv.notify_all()

        def _reap():
            finished = done.wait(timeout=max_hold_sec if max_hold_sec > 0 else None)
            if not finished:
                print(f"[arbiter] WARN abandoned {kind} still running after "
                      f"{max_hold_sec:.0f}s — releasing the accelerator slot; "
                      f"concurrent model work is now possible on this device",
                      flush=True)
            with self._cv:
                orphan = self._orphans.pop(orphan_id, None)
                self._event("orphan_finished", orphan_id=orphan_id,
                            orphan_kind=(orphan or {}).get("kind", kind),
                            completed=finished)
                self._cv.notify_all()

        threading.Thread(target=_reap, daemon=True,
                         name=f"arbiter-orphan-{kind}").start()
        return orphan_id

    def orphan_count(self) -> int:
        """How many abandoned-but-still-running operations hold the slot."""
        with self._cv:
            return len(self._orphans)

    def is_idle(self) -> bool:
        """True only when admission, execution, and model transport are idle."""
        with self._cv:
            return (
                not self._active_jobs()
                and not self._waiting
                and not self._transports
                and not self._orphans
            )

    def wait_for_idle(self, timeout: float | None = None) -> bool:
        """Wait for complete scheduler/runtime quiescence.

        Returns False at the deadline instead of treating missing evidence as
        idle.  This is suitable for bounded app shutdown paths.
        """
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self._cv:
            while (self._active_jobs()
                   or self._waiting
                   or self._transports or self._orphans):
                if deadline is None:
                    self._cv.wait(timeout=None)
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cv.wait(timeout=remaining)
            return True

    def snapshot(self) -> dict[str, Any]:
        with self._cv:
            values = sorted(self._queue_ms)
            active_jobs = self._active_jobs()
            p95 = None
            if values:
                index = round((len(values) - 1) * 0.95)
                p95 = values[index]
            return {
                "thermal_state": self._thermal_state,
                "pressure_state": self._pressure_state,
                "power_source": self._power_source,
                "active_resource_job": self._active.kind if self._active else None,
                "active_resource_jobs": [job.kind for job in active_jobs],
                "active_resource_job_count": len(active_jobs),
                "arbiter_dual_slot_enabled": self.dual_slot,
                "scheduler_queue_ms_p95": round(p95, 1) if p95 is not None else None,
                "deferred_job_count": len(self._deferred_current),
                "deferred_job_lifetime_total": self._deferred_lifetime,
                "queued_job_count": len(self._waiting),
                "inflight_transport_count": len(self._transports),
                "orphan_operation_count": len(self._orphans),
                "scheduler_idle": (
                    not active_jobs
                    and not self._waiting
                    and not self._transports
                    and not self._orphans
                ),
            }

    def trace(self) -> list[dict[str, Any]]:
        with self._cv:
            return list(self._trace)


def run_arbitrated(
    arbiter: "ResourceArbiter | None",
    job: ResourceJob,
    operation: Callable[[], Any],
    *,
    on_cancelled: Callable[[JobCancelled], Any] | None = None,
    on_deferred: Callable[[JobDeferred], Any] | None = None,
) -> Any:
    """Uniform start/cancel/terminal-contract adapter around ``arbiter.run``.

    R0.003a/b (MALBIT_2X_PRODUCTION_MASTER_PLAN_2026-07-27.md): every kind of
    expensive model work (Whisper STT, Ollama MT) is expected to submit
    through the SAME three-part shape — (1) start: build a ResourceJob and
    hand it plus the real operation to the arbiter; (2) cancel: JobCancelled
    means this job was obsoleted (disposable/optional work, or an
    authoritative job the arbiter force-cancelled) and the caller decides
    what "dropped" means for it; (3) terminal/deferred: JobDeferred means
    authoritative work missed its admission deadline or was deferred at
    critical thermal/pressure and must be handled durably rather than
    silently lost.

    Before this helper existed, the MT call site (``Pipeline._run_translation``)
    hand-rolled its own try/except around ``arbiter.run`` distinguishing
    JobCancelled from JobDeferred, while the STT call site (``_locked_stt``)
    called ``arbiter.run`` directly with no such handling — the two adapters
    had the same DATA (ResourceJob) but different CODE shapes for the
    cancel/terminal half of the contract. Both now call through this one
    function so that half is shared code, not parallel hand-written copies
    that can silently drift apart. `on_cancelled`/`on_deferred` are left to
    the caller (defaulting to a re-raise) because what "cancelled" or
    "deferred" *means* downstream is adapter-specific — MT drops disposable
    previews/revisions and durably re-queues deferred finals; STT (which has
    no durable MT-style backlog) treats either outcome as "skip this tick,
    audio capture already durable independent of decode" — but the
    submit/observe-outcome shape itself is now identical for both.
    """
    if arbiter is None:
        return operation()
    try:
        return arbiter.run(job, operation)
    except JobCancelled as exc:
        if on_cancelled is not None:
            return on_cancelled(exc)
        raise
    except JobDeferred as exc:
        if on_deferred is not None:
            return on_deferred(exc)
        raise


def run_bounded(operation: Callable[[], Any], *, timeout_sec: float,
                 cancel_event: threading.Event | None = None,
                 poll_interval: float = 0.05,
                 on_abandoned: Callable[[threading.Event], None] | None = None) -> Any:
    """Run a zero-arg ``operation`` with a hard wall-clock bound, for engines
    (mlx-whisper's ``transcribe``, unlike Ollama's HTTP calls) that expose no
    mid-call cancel hook at all.

    R0.004 (MALBIT_2X_PRODUCTION_MASTER_PLAN_2026-07-27.md §11): before this
    existed, ``ResourceArbiter.run()`` called ``operation()`` synchronously and
    held ``self._active`` set until it returned — a genuinely hung decode
    would therefore never release the scheduler slot, starving every other
    resource class (Ollama MT, speaker jobs, the other channel's ASR) forever,
    not just the same channel's next decode. Mirrors translate.py's
    ``_run_with_hard_timeout`` (same shape: run the real call on a daemon
    thread, bound how long the CALLER waits for it), but stops one level
    short of that function's forced-recovery step: Ollama is a separate OS
    process Tauri can restart, while mlx-whisper runs in-process with no
    equivalent kill switch (that gap is R0.003a, "Authority Whisper adapter",
    tracked separately and still pending). What this DOES guarantee: the
    caller — and therefore the arbiter's admission slot — is freed within
    `timeout_sec` (or as soon as `cancel_event` fires) regardless of whether
    `operation` itself ever returns.

    Correctness note for callers: the abandoned background thread is NEVER
    killed (Python cannot do this) and keeps running `operation` to
    completion whenever that happens. If `operation` touches shared mutable
    state that a LATER call could also touch (e.g. a StreamingSTT instance's
    audio buffers), the caller MUST hold a real mutual-exclusion lock INSIDE
    `operation` itself (not just rely on arbiter admission) so a subsequent
    call safely blocks on that lock instead of running concurrently with the
    abandoned one. `_locked_stt` in main.py does exactly this with
    `server.stt_gpu_lock`.

    R-15 (QA audit 2026-08-08 N-10): that lock protects the caller's own state,
    but it says nothing to the SCHEDULER — which cleared its slot the moment
    this function raised and then admitted an Ollama MT call alongside the
    still-running Whisper decode. `on_abandoned` closes that hole: it is
    invoked exactly once, with the operation's completion Event, at the moment
    the caller gives up, so the caller can keep the accelerator reserved until
    the abandoned thread really finishes (see
    `ResourceArbiter.register_orphan`). It must not block and must not raise;
    a failure there is swallowed so the watchdog still fires.
    """
    result: dict[str, Any] = {}
    done = threading.Event()
    # Raw threads do not inherit ContextVars. Capture the caller's immutable
    # decode context before launch so an abandoned meeting-A worker privately
    # retains A while later callers are free to activate meeting B.
    operation_context = contextvars.copy_context()

    def _abandon():
        if on_abandoned is None:
            return
        try:
            on_abandoned(done)
        except Exception:
            pass

    def runner():
        try:
            result["value"] = operation_context.run(operation)
        except BaseException as e:  # noqa: BLE001 - re-raised on the caller
            result["error"] = e
        finally:
            done.set()

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    deadline = time.monotonic() + max(0.0, timeout_sec)
    while not done.is_set():
        if cancel_event is not None and cancel_event.is_set():
            _abandon()
            raise OperationWatchdogTimeout("bounded operation cancelled before completion")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _abandon()
            raise OperationWatchdogTimeout(
                f"bounded operation exceeded {timeout_sec:.1f}s watchdog")
        done.wait(timeout=min(poll_interval, remaining))
    if "error" in result:
        raise result["error"]
    return result.get("value")
