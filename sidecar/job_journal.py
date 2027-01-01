"""D0.004 / D0.005 — the durable job event journal, its legal transitions, and
the pure reducer that projects it.

`D0.004`'s acceptance is *"invalid/replayed transition deterministic"* and
`D0.005`'s is *"journal replay byte-stable within declared encoding"*. Both are
statements about a FUNCTION, not about a file format, so everything that
decides anything lives in `reduce_jobs()` — a pure fold with no clock, no
filesystem and no globals. `JobJournal` at the bottom is the thin I/O shell
that appends events and re-derives the projection; it makes no decisions of
its own.

## Why the transitions are shaped the way they are

The execution contract from the master plan is **at least once with idempotent
result commit**, not exactly-once. Three consequences drive this table:

* `started` from `running` is **legal**. A job that was running when the
  process died is restarted by the recovery supervisor; if that were an
  illegal transition, every crash would poison the journal and the work would
  be stranded rather than redone.
* `completed` on an already-complete job is **idempotent when the output
  digest matches** and a recorded **conflict when it does not**. The
  first-committed output wins, deterministically, because "the last writer
  wins" would make the surviving artifact depend on scheduling.
* An event that is genuinely illegal is **recorded as a rejection**, never
  silently dropped. A dropped event is indistinguishable from an event that
  was never written, which is exactly the ambiguity that makes lost work
  invisible.

## Byte stability

Every record is `storage_v3.canonical_json_bytes` (sorted keys, no
whitespace, `ensure_ascii=False`). The projection is serialised the same way,
so replaying a journal twice produces byte-identical output — that is the
declared encoding `D0.005` is measured against. Floats are rejected by the
validator: a float's repr is stable in CPython but its *arithmetic* is not
something a durability guarantee should rest on, so all times are integer
milliseconds/nanoseconds and all identities are strings.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable

import storage_faults
import storage_v3
from storage_codec import StorageCodec
from storage_v3 import SingleWriterAppendLog, canonical_json_bytes

JOB_SCHEMA_VERSION = 1

# The ONE job-kind registry. The master plan says "D0 and R0 import one shared
# job-kind registry; duplicate enums are prohibited" — so anything that needs
# this list imports it from here rather than restating it.
JOB_KINDS = (
    "final_asr",
    "final_mt",
    "strict_mt_retry",
    "speaker_embedding",
    "revision",
    "diarization",
    "summary",
    "minutes",
    "open_items",
    "audio_encode",
    "ledger_extract",
    "local_search_answer",
)

JOB_SCOPES = ("utterance", "session", "project")

JOB_EVENT_TYPES = ("created", "started", "progress", "completed", "deferred",
                   "failed", "cancelled")

JOB_STATES = ("pending", "running", "complete", "deferred", "failed",
              "cancelled")

TERMINAL_JOB_STATES = frozenset({"complete", "failed", "cancelled"})

# event_type -> (states it may be applied from, state it produces).
# `None` in the "from" set means "the job does not exist yet".
LEGAL_JOB_TRANSITIONS: dict[str, tuple[frozenset[str | None], str | None]] = {
    "created":   (frozenset({None}), "pending"),
    "started":   (frozenset({"pending", "deferred", "running"}), "running"),
    "progress":  (frozenset({"running"}), None),      # no state change
    "completed": (frozenset({"running", "pending"}), "complete"),
    "deferred":  (frozenset({"pending", "running"}), "deferred"),
    "failed":    (frozenset({"pending", "running"}), "failed"),
    "cancelled": (frozenset({"pending", "running", "deferred"}), "cancelled"),
}

_P_JOB_APPEND = storage_faults.register_point("jobs.append")
_P_JOB_PROJECTION = storage_faults.register_point("jobs.projection_commit")


class JobEventError(ValueError):
    """A malformed event. Never appended — the journal's value is that
    everything in it is well formed."""


# --------------------------------------------------------------------------
# The event record.
# --------------------------------------------------------------------------

@dataclass
class JobEvent:
    """One append-only job event, exactly the master plan §10.2 record.

    Fields left `None` are meaningful: a session- or project-scoped job leaves
    `utterance_id`/`channel`/`start_sample`/`end_sample` null, and the
    validator enforces that rather than letting a caller invent a fake
    utterance id for a summary job.
    """

    event_type: str
    job_id: str
    kind: str
    session_id: str
    job_scope: str = "utterance"
    subject_id: str = ""
    schema_version: int = JOB_SCHEMA_VERSION
    event_sequence: int = 0
    idempotency_key: str = ""
    utterance_id: str | None = None
    channel: str | None = None
    start_sample: int | None = None
    end_sample: int | None = None
    attempt: int = 0
    retry_limit: int = 1
    boot_id: str = ""
    process_epoch: str = ""
    created_monotonic_ns: int = 0
    created_wall_time: str = ""
    original_budget_ms: int = 0
    wall_deadline: str = ""
    last_durable_progress: str = ""
    dependency_job_ids: list[str] = field(default_factory=list)
    runtime_digest: str = ""
    model_digest: str = ""
    prompt_digest: str | None = None
    validator_digest: str | None = None
    glossary_digest: str | None = None
    effective_config_digest: str = ""
    direction: str | None = None
    input_manifest_digest: str = ""
    input_digest: str = ""
    output_digest: str | None = None
    output_location: str | None = None
    result_event_sequence: int | None = None
    last_error_code: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def validate_job_event(event: dict) -> None:
    """Fail closed on anything that would make replay ambiguous."""
    if not isinstance(event, dict):
        raise JobEventError("job event is not an object")
    for name in ("event_type", "job_id", "kind", "session_id", "job_scope"):
        if not event.get(name):
            raise JobEventError(f"job event is missing {name}")
    if event["event_type"] not in JOB_EVENT_TYPES:
        raise JobEventError(f"unknown event_type: {event['event_type']!r}")
    if event["kind"] not in JOB_KINDS:
        raise JobEventError(f"unknown job kind: {event['kind']!r}")
    if event["job_scope"] not in JOB_SCOPES:
        raise JobEventError(f"unknown job_scope: {event['job_scope']!r}")
    if event["job_scope"] != "utterance":
        for name in ("utterance_id", "channel", "start_sample", "end_sample"):
            if event.get(name) is not None:
                raise JobEventError(
                    f"{event['job_scope']}-scoped job must leave {name} null")
    if event.get("channel") is not None and event["channel"] not in storage_v3.CHANNELS:
        raise JobEventError(f"unknown channel: {event['channel']!r}")
    for name in ("start_sample", "end_sample"):
        value = event.get(name)
        if value is not None and (not isinstance(value, int)
                                  or isinstance(value, bool) or value < 0):
            raise JobEventError(f"{name} must be a non-negative int or null")
    start, end = event.get("start_sample"), event.get("end_sample")
    if start is not None and end is not None and end < start:
        raise JobEventError("end_sample precedes start_sample")
    _reject_floats(event, "job event")


def _reject_floats(obj: Any, where: str) -> None:
    """Byte stability (D0.005) is only achievable over a float-free schema."""
    if isinstance(obj, float):
        raise JobEventError(
            f"{where} contains a float; use integer ms/ns or a string")
    if isinstance(obj, dict):
        for key, value in obj.items():
            _reject_floats(value, f"{where}.{key}")
    elif isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            _reject_floats(value, f"{where}[{index}]")


def canonical_idempotency_key(*, job_scope: str, subject_id: str, kind: str,
                              input_manifest_digest: str,
                              direction: str | None = None,
                              runtime_digest: str = "",
                              model_digest: str = "",
                              prompt_digest: str | None = None,
                              validator_digest: str | None = None,
                              glossary_digest: str | None = None,
                              effective_config_digest: str = "") -> str:
    """The master plan's canonical identity hash, verbatim in field order.

    Every digest that changes the OUTPUT is in the key, which is what makes
    "at least once" safe: re-running a job with the same inputs converges on
    the same artifact, while changing the model or the glossary correctly
    produces a different job rather than silently reusing a stale result.
    """
    parts = [job_scope, subject_id, kind, input_manifest_digest,
             direction or "", runtime_digest, model_digest, prompt_digest or "",
             validator_digest or "", glossary_digest or "",
             effective_config_digest]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# D0.005 — the pure reducer.
# --------------------------------------------------------------------------

@dataclass
class JobProjection:
    """Current state of one job, derived only from its events."""

    job_id: str
    kind: str
    session_id: str
    job_scope: str
    subject_id: str
    state: str
    attempt: int = 0
    restarts: int = 0
    idempotency_key: str = ""
    # Boot that most recently claimed this job. A job left `running` under a
    # DIFFERENT boot_id is an interrupted job, not a live one — that
    # distinction is what lets the recovery supervisor (D0.009) resume work
    # without stealing a job from a process that is still executing it.
    boot_id: str = ""
    process_epoch: str = ""
    utterance_id: str | None = None
    channel: str | None = None
    start_sample: int | None = None
    end_sample: int | None = None
    direction: str | None = None
    output_digest: str | None = None
    output_location: str | None = None
    last_error_code: str | None = None
    last_event_sequence: int = 0
    progress_events: int = 0
    dependency_job_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Rejection:
    """One event the reducer refused, and exactly why.

    Kept in the result instead of raised: one bad event must not make an
    entire meeting's job history unreadable, and a caller that wants strictness
    can simply assert this list is empty.
    """

    index: int
    job_id: str
    event_type: str
    reason: str
    detail: str = ""


@dataclass
class JobReduction:
    """Three outcome buckets, deliberately kept apart.

    `idempotent` is not `rejections`: a replayed event under an at-least-once
    contract is CORRECT behaviour, and lumping it in with malformed events
    would make "the journal replayed cleanly" untestable. `conflicts` is
    separate again because a divergent output digest is the one case a human
    may need to look at.
    """

    jobs: dict[str, JobProjection]
    rejections: list[Rejection]
    conflicts: list[Rejection]
    idempotent: list[Rejection]
    seen_events: int

    def to_dict(self) -> dict:
        return {
            "schema_version": JOB_SCHEMA_VERSION,
            "jobs": {job_id: projection.to_dict()
                     for job_id, projection in sorted(self.jobs.items())},
            "rejections": [asdict(r) for r in self.rejections],
            "conflicts": [asdict(r) for r in self.conflicts],
            "idempotent": [asdict(r) for r in self.idempotent],
            "seen_events": self.seen_events,
        }


def reduce_jobs(events: Iterable[dict]) -> JobReduction:
    """Fold job events into current state. Pure, total, order-deterministic.

    "Deterministic" here means something specific and testable: for a given
    event LIST the output is fully determined, including which events were
    rejected and why. Nothing consults a clock, the filesystem, or the
    environment.
    """
    jobs: dict[str, JobProjection] = {}
    rejections: list[Rejection] = []
    conflicts: list[Rejection] = []
    idempotent: list[Rejection] = []
    # (job_id, event_sequence) already applied — the durable dedup that makes
    # an at-least-once journal safe to replay.
    applied: set[tuple[str, int]] = set()
    seen = 0

    for index, raw in enumerate(events):
        seen += 1
        try:
            validate_job_event(raw)
        except JobEventError as exc:
            rejections.append(Rejection(index, str(raw.get("job_id", "")),
                                        str(raw.get("event_type", "")),
                                        "malformed", str(exc)))
            continue
        job_id = str(raw["job_id"])
        event_type = str(raw["event_type"])
        sequence = int(raw.get("event_sequence") or 0)
        if sequence and (job_id, sequence) in applied:
            idempotent.append(Rejection(
                index, job_id, event_type, "replayed",
                f"event_sequence {sequence} already applied"))
            continue

        current = jobs.get(job_id)
        from_states, to_state = LEGAL_JOB_TRANSITIONS[event_type]
        current_state = current.state if current else None

        if current_state not in from_states:
            outcome = _handle_out_of_order(index, job_id, event_type,
                                           current, raw)
            bucket = (conflicts if outcome.reason == "output_conflict"
                      else idempotent if outcome.reason == "idempotent_commit"
                      else rejections)
            bucket.append(outcome)
            if sequence:
                applied.add((job_id, sequence))
            continue

        if current is None:
            current = JobProjection(
                job_id=job_id, kind=str(raw["kind"]),
                session_id=str(raw["session_id"]),
                job_scope=str(raw["job_scope"]),
                subject_id=str(raw.get("subject_id") or ""),
                state="pending",
                idempotency_key=str(raw.get("idempotency_key") or ""),
                utterance_id=raw.get("utterance_id"),
                channel=raw.get("channel"),
                start_sample=raw.get("start_sample"),
                end_sample=raw.get("end_sample"),
                direction=raw.get("direction"),
                boot_id=str(raw.get("boot_id") or ""),
                process_epoch=str(raw.get("process_epoch") or ""),
                dependency_job_ids=[str(d) for d in
                                    (raw.get("dependency_job_ids") or [])],
            )
            jobs[job_id] = current
        elif str(raw["session_id"]) != current.session_id:
            # D0.010 in miniature: a job belongs to the session that created
            # it, forever. An event claiming otherwise is refused rather than
            # allowed to migrate a result into whatever session is active now.
            rejections.append(Rejection(
                index, job_id, event_type, "session_mismatch",
                f"job belongs to {current.session_id}, event claims "
                f"{raw['session_id']}"))
            continue

        if event_type == "started":
            if current.state == "running":
                current.restarts += 1
            current.attempt = max(current.attempt,
                                  int(raw.get("attempt") or 0))
            # The claiming boot is whoever started it LAST, so a resumed job
            # correctly reports the process that owns it now.
            current.boot_id = str(raw.get("boot_id") or current.boot_id)
            current.process_epoch = str(
                raw.get("process_epoch") or current.process_epoch)
        elif event_type == "progress":
            current.progress_events += 1
        elif event_type == "completed":
            current.output_digest = raw.get("output_digest")
            current.output_location = raw.get("output_location")
        elif event_type in ("failed", "deferred", "cancelled"):
            current.last_error_code = raw.get("last_error_code")

        if to_state is not None:
            current.state = to_state
        current.last_event_sequence = max(current.last_event_sequence, sequence)
        if sequence:
            applied.add((job_id, sequence))

    return JobReduction(jobs=jobs, rejections=rejections, conflicts=conflicts,
                        idempotent=idempotent, seen_events=seen)


def _handle_out_of_order(index: int, job_id: str, event_type: str,
                         current: JobProjection | None, raw: dict
                         ) -> Rejection:
    """Decide what an event arriving in an impossible state means.

    Split out because these three cases are the entire substance of
    "invalid/replayed transition deterministic" and each has a different right
    answer.
    """
    if current is None:
        return Rejection(index, job_id, event_type, "unknown_job",
                         "event for a job with no 'created' record")
    if event_type == "completed" and current.state == "complete":
        incoming = raw.get("output_digest")
        if incoming == current.output_digest:
            # Idempotent result commit: the same work was done twice (at least
            # once execution) and converged. Not an error.
            return Rejection(index, job_id, event_type, "idempotent_commit",
                             "identical output digest")
        return Rejection(index, job_id, event_type, "output_conflict",
                         f"committed {current.output_digest!r}, "
                         f"rejected {incoming!r}")
    if current.state in TERMINAL_JOB_STATES:
        return Rejection(index, job_id, event_type, "terminal",
                         f"job is already {current.state}")
    return Rejection(index, job_id, event_type, "illegal_transition",
                     f"{event_type} is not legal from {current.state}")


def projection_bytes(reduction: JobReduction) -> bytes:
    """The declared encoding of a projection. Same bytes for the same journal,
    every time — that is what `D0.005` is asserting."""
    return canonical_json_bytes(reduction.to_dict())


# --------------------------------------------------------------------------
# The I/O shell.
# --------------------------------------------------------------------------

JOBS_LOG_NAME = "jobs.v3"
JOBS_PROJECTION_NAME = "jobs.projection.v3"


class JobJournal:
    """Append-only job journal for one session, plus a rebuildable projection.

    The projection is a CACHE. It is atomically replaced and can be deleted at
    any time without losing anything, because `rebuild()` re-derives it from
    the journal. Treating it as a cache rather than as state is what keeps the
    journal authoritative.
    """

    def __init__(self, directory: str, codec: StorageCodec, *,
                 writable: bool = True):
        self.directory = os.path.abspath(directory)
        self.codec = codec
        self.path = os.path.join(self.directory, JOBS_LOG_NAME)
        self.projection_path = os.path.join(self.directory, JOBS_PROJECTION_NAME)
        self._log: SingleWriterAppendLog | None = None
        if writable:
            # Recovery may intentionally address an already-existing session
            # through macOS's ``/.vol/<device>/<inode>`` namespace. Calling
            # makedirs(exist_ok=True) still tries to inspect protected ``/.vol``
            # ancestors and can fail with EPERM even though the anchored leaf
            # is usable. Creation belongs to the live start path; a journal
            # reopen only needs to create the leaf when it is genuinely absent.
            if not os.path.isdir(self.directory):
                os.makedirs(self.directory, mode=0o700, exist_ok=True)
            self._log = SingleWriterAppendLog(self.path, codec)

    @property
    def tail_repair(self) -> storage_v3.TailRepair:
        return self._log.repair if self._log else storage_v3.TailRepair()

    def append(self, event: JobEvent | dict) -> int:
        if self._log is None:
            raise storage_v3.SessionStorageError("job journal opened read-only")
        payload = event.to_dict() if isinstance(event, JobEvent) else dict(event)
        payload.setdefault("schema_version", JOB_SCHEMA_VERSION)
        payload["event_sequence"] = self._log.sequence + 1
        validate_job_event(payload)
        storage_faults.checkpoint(_P_JOB_APPEND)
        return self._log.append(canonical_json_bytes(payload))

    def read_events(self) -> list[dict]:
        payloads, _repair = storage_v3.read_log(self.path, self.codec)
        events: list[dict] = []
        for payload in payloads:
            try:
                events.append(json.loads(payload.decode("utf-8")))
            except (ValueError, UnicodeDecodeError):   # pragma: no cover
                continue
        return events

    def rebuild(self) -> JobReduction:
        return reduce_jobs(self.read_events())

    def commit_projection(self, reduction: JobReduction | None = None
                          ) -> JobReduction:
        """Atomically replace the projection cache. Through the codec, so the
        projection is no more readable at rest than the journal it summarises
        (D0.003's "no plaintext temp" applies to derived files too)."""
        reduction = reduction if reduction is not None else self.rebuild()
        storage_faults.checkpoint(_P_JOB_PROJECTION)
        storage_v3.atomic_write_record(self.projection_path,
                                       projection_bytes(reduction), self.codec)
        return reduction

    def load_projection(self) -> dict | None:
        payload = storage_v3.read_atomic_record(self.projection_path, self.codec)
        if payload is None:
            return None
        return json.loads(payload.decode("utf-8"))

    def close(self) -> None:
        if self._log is not None:
            self._log.close()
            self._log = None

    def __enter__(self) -> "JobJournal":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
