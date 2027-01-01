"""D0.008 / D0.009 / D0.010 — Stop, recovery, and cross-session isolation.

Three items that look separate and are really one question: **when a session
ends, does every piece of work end up in the right place, or does it end up
nowhere?**

## `D0.008` — normal/fault Stop controller

Acceptance: *"Healthy <250 ms; fault discontinuity/timeout truthful."* The
second clause is the hard one. It is trivial to make Stop fast by not waiting
for the capture helpers; what it must not do is return the *healthy* answer
when it did not actually get a clean seal. So `StopController` has exactly two
outcomes and they are never confused:

* **healthy** — every channel acknowledged end-of-stream inside the healthy
  budget, PCM flushed, offsets durable. Reports `sealed`, meets the SLO.
* **fault** — a channel did not acknowledge inside its own, separate, larger
  budget. This records an explicit per-channel discontinuity, is reported
  against the FAULT budget rather than the 250 ms one, and drives the session
  to `complete_degraded`/`failed`. It never claims the normal SLO.

Everything is injected — clock, per-channel EOS probe, flush, journal writer —
so both paths are exercised deterministically instead of by real timing luck.

## `D0.009` — recovery supervisor

Acceptance: *"At-least-once execution, idempotent commit."* The supervisor
never asks "did this job run?", because that is unanswerable after a crash. It
asks "is there a committed RESULT?", which the journal can answer. Anything
without one is resumed; committing converges because the idempotency key and
the output digest make a second commit of the same work a no-op.

The one subtlety is a `running` job: it is only interrupted if it was claimed
by a **different boot**. A job running under the current boot belongs to a
live worker and stealing it would produce two executions of the same expensive
model call on a laptop that is already thermally constrained.

## `D0.010` — cross-session finalizer isolation

Acceptance: *"Late result stays in original session."* A finalizer for meeting
A can still be running when the user starts meeting B — that is the whole
point of `M2.006`'s separate Stop control task. `SessionFinalizerRegistry`
routes every result by the session id the JOB carries, never by which session
is active, and refuses outright to write a result into a session that did not
create the job. Refusing is the correct failure: an out-of-place transcript
line in someone else's meeting is worse than a missing one, because it is not
detectable by the person reading it.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Iterable

import job_journal
import storage_v3
from job_journal import (
    JobEvent,
    JobJournal,
    JobProjection,
    JobReduction,
    TERMINAL_JOB_STATES,
)

# Master plan §10.5. The healthy number is a release maximum, not a target:
# the p95 goal is 200 ms and this is the line past which the healthy path is
# not entitled to call itself healthy.
HEALTHY_SEAL_BUDGET_MS = 250
# Deliberately a different, larger, SEPARATE budget. Reusing the healthy one
# would force the fault path either to lie or to give up before the helpers
# have had a realistic chance to drain.
FAULT_SEAL_BUDGET_MS = 8_000
# How often the controller re-probes for end-of-stream while waiting.
EOS_POLL_MS = 5


class StopError(RuntimeError):
    pass


@dataclass(frozen=True)
class ChannelSeal:
    """What one channel's stream looked like at seal time."""

    channel: str
    end_sample: int
    eos_acknowledged: bool
    discontinuity: str | None = None


@dataclass
class StopOutcome:
    """The truthful record of one Stop.

    `healthy` is computed, never passed in — a caller cannot assert a clean
    stop it did not get.
    """

    session_id: str
    state: str
    elapsed_ms: int
    budget_ms: int
    channels: list[ChannelSeal] = field(default_factory=list)
    timed_out: bool = False
    faults: list[str] = field(default_factory=list)
    stale: bool = False
    reason_code: str | None = None
    # False when this call did NOT run the seal sequence — a stale id, or an
    # idempotent second Stop. Callers must check it before writing anything
    # derived from `channels`, which is empty in those cases; treating an
    # empty seal list as "zero samples captured" would zero a real session's
    # sample counts on a double Stop.
    performed: bool = False

    @property
    def sealed(self) -> bool:
        return self.state == "sealed"

    @property
    def healthy(self) -> bool:
        return (self.sealed and not self.timed_out and not self.faults
                and all(c.eos_acknowledged for c in self.channels)
                and self.elapsed_ms < HEALTHY_SEAL_BUDGET_MS)

    @property
    def terminal_state_hint(self) -> str:
        """What the finalizer should drive this session to when it finishes.

        A stop with a discontinuity can still produce a perfectly usable
        recording, so the honest answer is `complete_degraded` — the audio is
        there AND the user is told a gap exists. Only a stop that never sealed
        is `failed`.
        """
        if not self.sealed:
            return "failed"
        return "complete" if self.healthy else "complete_degraded"

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "state": self.state,
            "elapsed_ms": self.elapsed_ms,
            "budget_ms": self.budget_ms,
            "healthy": self.healthy,
            "timed_out": self.timed_out,
            "performed": self.performed,
            "stale": self.stale,
            "reason_code": self.reason_code,
            "faults": list(self.faults),
            "terminal_state_hint": self.terminal_state_hint,
            "channels": [
                {"channel": c.channel, "end_sample": c.end_sample,
                 "eos_acknowledged": c.eos_acknowledged,
                 "discontinuity": c.discontinuity}
                for c in self.channels
            ],
        }


class StopController:
    """Master plan §10.4, step for step, with every dependency injected.

    `revoke_frames` runs BEFORE waiting for end-of-stream, which is the
    ordering that makes the wait bounded: if new frames could still arrive, a
    chatty helper could keep the session un-sealable indefinitely.
    """

    def __init__(self, *,
                 channels: Iterable[str] = storage_v3.CHANNELS,
                 eos_probe: Callable[[str], bool] | None = None,
                 flush_channel: Callable[[str], int] | None = None,
                 revoke_frames: Callable[[], None] | None = None,
                 persist_pending: Callable[[], None] | None = None,
                 record_transition: Callable[[str], None] | None = None,
                 clock_ms: Callable[[], int] | None = None,
                 sleep_ms: Callable[[int], None] | None = None,
                 healthy_budget_ms: int = HEALTHY_SEAL_BUDGET_MS,
                 fault_budget_ms: int = FAULT_SEAL_BUDGET_MS):
        self.channels = tuple(channels)
        self._eos_probe = eos_probe or (lambda channel: True)
        self._flush = flush_channel or (lambda channel: 0)
        self._revoke = revoke_frames or (lambda: None)
        self._persist_pending = persist_pending or (lambda: None)
        self._record = record_transition or (lambda state: None)
        self._clock = clock_ms or (lambda: time.monotonic_ns() // 1_000_000)
        self._sleep = sleep_ms or (lambda ms: time.sleep(ms / 1000.0))
        self.healthy_budget_ms = int(healthy_budget_ms)
        self.fault_budget_ms = int(fault_budget_ms)

    def stop(self, requested_session_id: str, active_session_id: str | None,
             *, lifecycle_state: str = "recording") -> StopOutcome:
        started = self._clock()

        # 1. Compare requested ID with active ID.
        if active_session_id is None or requested_session_id != active_session_id:
            return StopOutcome(session_id=requested_session_id,
                               state=lifecycle_state, elapsed_ms=0,
                               budget_ms=self.healthy_budget_ms, stale=True,
                               reason_code="stale_session")

        # 2. recording -> quiescing, fsynced by the caller's recorder.
        outcome_state = storage_v3.apply_lifecycle(lifecycle_state, "stop")
        if not outcome_state.applied:
            # Idempotent second Stop, or an illegal one. Either way this is
            # not a new stop and must not restart the seal sequence.
            return StopOutcome(session_id=requested_session_id,
                               state=outcome_state.state, elapsed_ms=0,
                               budget_ms=self.healthy_budget_ms,
                               reason_code=outcome_state.reason)
        self._record("quiescing")

        # 3. Revoke new-frame authorization.
        self._revoke()

        # 4. Explicit per-channel EOS, or a bounded, RECORDED timeout.
        acknowledged, timed_out = self._await_eos(started)
        budget = self.healthy_budget_ms if not timed_out else self.fault_budget_ms

        # 5/6. Flush PCM, capture durable end offsets, persist pending spans.
        seals: list[ChannelSeal] = []
        faults: list[str] = []
        for channel in self.channels:
            try:
                end_sample = int(self._flush(channel))
                flush_error = None
            except Exception as exc:
                end_sample, flush_error = 0, f"{channel}:flush_failed:{exc}"
            gap = None
            if not acknowledged.get(channel, False):
                gap = f"{channel}:no_eos_within_{self.fault_budget_ms}ms"
                faults.append(gap)
            if flush_error:
                faults.append(flush_error)
                gap = gap or flush_error
            seals.append(ChannelSeal(channel=channel, end_sample=end_sample,
                                     eos_acknowledged=acknowledged.get(channel, False),
                                     discontinuity=gap))
        try:
            self._persist_pending()
        except Exception as exc:
            faults.append(f"pending_spans_failed:{exc}")

        # 7/8. quiescing -> sealed, then acknowledge.
        sealed = storage_v3.apply_lifecycle("quiescing", "seal")
        state = sealed.state if sealed.applied else "failed"
        self._record(state)
        elapsed = self._clock() - started
        return StopOutcome(
            session_id=requested_session_id, state=state, elapsed_ms=elapsed,
            budget_ms=budget, channels=seals, timed_out=timed_out,
            faults=faults, performed=True,
            reason_code=("eos_timeout" if timed_out
                         else "capture_fault" if faults else None),
        )

    def _await_eos(self, started: int) -> tuple[dict[str, bool], bool]:
        """Poll for end-of-stream. Returns (per-channel ack, timed_out).

        Two budgets, in sequence: the healthy one first, and only if that
        expires does the controller keep waiting on the fault budget. That way
        a healthy stop is never slowed down by a timeout designed for a wedged
        helper, and a wedged helper is never mistaken for a healthy stop.
        """
        acknowledged = {channel: False for channel in self.channels}
        deadline = started + self.healthy_budget_ms
        timed_out = False
        while True:
            for channel in self.channels:
                if not acknowledged[channel]:
                    try:
                        acknowledged[channel] = bool(self._eos_probe(channel))
                    except Exception:
                        # A probe that raises is not an acknowledgement. Fail
                        # closed: treat it as "no EOS" and let the fault path
                        # report the discontinuity.
                        acknowledged[channel] = False
            if all(acknowledged.values()):
                return acknowledged, timed_out
            now = self._clock()
            if now >= deadline:
                if timed_out:
                    return acknowledged, True
                # Escalate once, to the separate fault budget.
                timed_out = True
                deadline = started + self.fault_budget_ms
                if now >= deadline:
                    return acknowledged, True
            self._sleep(EOS_POLL_MS)


# --------------------------------------------------------------------------
# D0.009 — recovery supervisor.
# --------------------------------------------------------------------------

# States a crash can leave behind that still represent unfinished work.
RESUMABLE_STATES = frozenset({"pending", "running", "deferred"})


@dataclass(frozen=True)
class ResumeItem:
    job_id: str
    kind: str
    session_id: str
    idempotency_key: str
    previous_state: str
    reason: str


@dataclass
class RecoveryPlan:
    resume: list[ResumeItem] = field(default_factory=list)
    live: list[str] = field(default_factory=list)
    settled: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "resume": [
                {"job_id": i.job_id, "kind": i.kind, "session_id": i.session_id,
                 "previous_state": i.previous_state, "reason": i.reason}
                for i in self.resume
            ],
            "live": list(self.live),
            "settled": list(self.settled),
        }


def plan_recovery(reduction: JobReduction, *, current_boot_id: str
                  ) -> RecoveryPlan:
    """Decide what to resume, from the journal alone. Pure and deterministic.

    Sorted by job_id so two runs over the same journal produce the same plan
    in the same order — a recovery pass whose order depends on dict iteration
    is a recovery pass that cannot be reasoned about after an incident.
    """
    plan = RecoveryPlan()
    for job_id, job in sorted(reduction.jobs.items()):
        if job.state in TERMINAL_JOB_STATES:
            plan.settled.append(job_id)
            continue
        if job.state == "running" and job.boot_id == current_boot_id:
            # Owned by a worker in THIS process. Resuming would double-run it.
            plan.live.append(job_id)
            continue
        if job.state in RESUMABLE_STATES:
            plan.resume.append(ResumeItem(
                job_id=job_id, kind=job.kind, session_id=job.session_id,
                idempotency_key=job.idempotency_key, previous_state=job.state,
                reason=("interrupted_by_crash" if job.state == "running"
                        else f"never_{job.state}_past"),
            ))
        else:                                  # pragma: no cover - defensive
            plan.settled.append(job_id)
    return plan


@dataclass(frozen=True)
class CommitResult:
    """Outcome of committing a job's output. `committed` is False for an
    idempotent repeat, which is a SUCCESS, not a failure — callers must not
    treat it as an error path."""

    job_id: str
    committed: bool
    idempotent: bool
    conflict: bool
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.committed or self.idempotent


def commit_job_result(journal: JobJournal, projection: JobProjection, *,
                      output_digest: str, output_location: str | None = None,
                      boot_id: str = "", process_epoch: str = "") -> CommitResult:
    """Idempotent result commit (D0.009's second clause).

    Executing twice is legal under at-least-once; committing twice must not
    produce two artifacts. So a repeat commit with the same digest is accepted
    and does nothing, and a repeat with a DIFFERENT digest is refused with the
    first-committed value left in place — deterministic, and it never silently
    replaces an artifact a user may already have read.
    """
    if projection.state == "complete":
        if projection.output_digest == output_digest:
            return CommitResult(projection.job_id, False, True, False,
                                "already committed with identical digest")
        return CommitResult(projection.job_id, False, False, True,
                            f"already committed {projection.output_digest!r}")
    journal.append(JobEvent(
        event_type="completed", job_id=projection.job_id, kind=projection.kind,
        session_id=projection.session_id, job_scope=projection.job_scope,
        subject_id=projection.subject_id,
        idempotency_key=projection.idempotency_key,
        utterance_id=projection.utterance_id, channel=projection.channel,
        start_sample=projection.start_sample, end_sample=projection.end_sample,
        direction=projection.direction, output_digest=output_digest,
        output_location=output_location, boot_id=boot_id,
        process_epoch=process_epoch,
    ))
    return CommitResult(projection.job_id, True, False, False)


# --------------------------------------------------------------------------
# D0.010 — cross-session finalizer isolation.
# --------------------------------------------------------------------------

class CrossSessionWrite(RuntimeError):
    """A result tried to land in a session that did not create its job."""


class SessionFinalizerRegistry:
    """Routes late results to the session that owns them.

    Holds one open `JobJournal` per finalizing session. The active session is
    tracked ONLY so the registry can refuse a write that would land there by
    mistake — it is never used to pick a destination, which is the bug this
    item exists to prevent.
    """

    def __init__(self):
        self._journals: dict[str, JobJournal] = {}
        self._active_session_id: str | None = None

    # -- registration ----------------------------------------------------
    def register(self, session_id: str, journal: JobJournal) -> None:
        if session_id in self._journals:
            raise CrossSessionWrite(f"session {session_id} already registered")
        self._journals[session_id] = journal

    def set_active(self, session_id: str | None) -> None:
        self._active_session_id = session_id

    @property
    def finalizing(self) -> tuple[str, ...]:
        return tuple(sorted(self._journals))

    def release(self, session_id: str) -> None:
        journal = self._journals.pop(session_id, None)
        if journal is not None:
            journal.close()

    def close(self) -> None:
        for session_id in list(self._journals):
            self.release(session_id)

    # -- routing ---------------------------------------------------------
    def journal_for(self, session_id: str) -> JobJournal:
        journal = self._journals.get(session_id)
        if journal is None:
            raise CrossSessionWrite(
                f"no finalizer registered for session {session_id}")
        return journal

    def commit(self, session_id: str, projection: JobProjection, *,
               output_digest: str, output_location: str | None = None,
               boot_id: str = "", process_epoch: str = "") -> CommitResult:
        """Commit a result INTO ITS OWN SESSION.

        Two independent checks, because they catch different bugs: the
        projection's own `session_id` must match (the job knows where it came
        from), and the destination must not be the currently active session
        unless that is genuinely the job's session (a stale worker holding an
        old projection would otherwise write into the live meeting).
        """
        if projection.session_id != session_id:
            raise CrossSessionWrite(
                f"job {projection.job_id} belongs to session "
                f"{projection.session_id}, not {session_id}")
        if (self._active_session_id is not None
                and session_id != self._active_session_id
                and projection.session_id == self._active_session_id):
            raise CrossSessionWrite(   # pragma: no cover - contradictory input
                "projection claims the active session but was routed elsewhere")
        journal = self.journal_for(session_id)
        return commit_job_result(journal, projection,
                                 output_digest=output_digest,
                                 output_location=output_location,
                                 boot_id=boot_id, process_epoch=process_epoch)

    def reject_active_session_write(self, projection: JobProjection) -> None:
        """Assert that a job from a previous session cannot target the live one.

        Called by the finalizer before it hands a result to anything that
        writes into "the current session". Raises rather than returning a
        boolean so a caller cannot forget to check the answer.
        """
        if (self._active_session_id is not None
                and projection.session_id != self._active_session_id):
            return
        if self._active_session_id is None:
            return
        # projection.session_id == active: legal only if it is registered as
        # the finalizing session too, which happens when Stop has sealed but a
        # new session has not started yet.
        if projection.session_id not in self._journals:
            raise CrossSessionWrite(
                f"job {projection.job_id} would write into the active session "
                f"{self._active_session_id} without a registered finalizer")

    def __enter__(self) -> "SessionFinalizerRegistry":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def new_job_id() -> str:
    return str(uuid.uuid4())


__all__ = [
    "HEALTHY_SEAL_BUDGET_MS", "FAULT_SEAL_BUDGET_MS",
    "ChannelSeal", "StopOutcome", "StopController", "StopError",
    "RESUMABLE_STATES", "ResumeItem", "RecoveryPlan", "plan_recovery",
    "CommitResult", "commit_job_result",
    "CrossSessionWrite", "SessionFinalizerRegistry", "new_job_id",
    "job_journal",
]
