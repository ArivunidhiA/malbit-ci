"""`D0.008` / `D0.009` / `D0.010` — the live wiring for the v3 storage layer.

`storage_v3`, `job_journal`, `pcm_chunks`, `session_stop` and `session_store_v3`
were all built and proven in isolation while v2 stayed the shipped default.
This module is the *only* thing that connects them to a running
`SidecarServer`, and it is reachable **only** when the operator sets
`session_v3_mirror=true`. With the option omitted — the default —
`create_supervisor()` returns `None`, every call site in `main.py` /
`protocol_handlers.py` / `session_recovery.py` is a single
`if self._v3 is not None:` that is False, and not one byte of this file runs.

## What `session_v3_mirror=true` means here

**v2 stays authoritative.** Under `3` the session is still recorded by
`DurableSessionRecorder` into `sessions/`, byte for byte as it is under `2`.
v3 runs as a parallel, durable *mirror* of the same canonical PCM into
`sessions-v3/`, sealed by `session_stop.StopController`, finalized through
`session_stop.SessionFinalizerRegistry`, and recovered at startup by
`session_stop.plan_recovery`. That is deliberate and it is the whole safety
argument: a defect anywhere in the new layer can lose a v3 mirror, and the
irreplaceable meeting audio is still sitting in v2's session directory.

(Before this module existed, `session_v3_mirror=true` did something strictly
worse than nothing: `_new_session_recorder()` mapped every value except `"2"`
to the legacy format-1 `SessionRecorder`, so asking for the NEWEST format
silently selected the OLDEST one. `session_recovery._new_session_recorder`
now maps `"3"` to the v2 durable recorder plus this mirror.)

## Directory disjointness is a safety property, not tidiness

v3 sessions live in `<v2 sessions base>-v3`, which is a SIBLING of v2's
`sessions/` and can never be nested inside it (a directory named `X-v3` is not
under `X`). `recover_durable_sessions()`/`recover_orphaned_sessions()` walk
v2's tree and would meet directories they do not understand *while looking for
work to redo*; `recover_v3_sessions()` walks only the v3 tree. Neither can
reach the other, which is what makes it safe to exercise this layer on a
machine that holds real recordings.

## Why the live Stop controller waits for nothing

`StopController` takes two budgets so that a wedged capture helper is never
mistaken for a healthy stop. On the live path both are set to **0**, and that
is not a shortcut: by the time this runs, `SidecarServer` has already done its
own bounded (3 s) `_wait_for_capture_helpers()` pass and FROZEN the verdict in
`_capture_stop_observations`. Waiting again could not change that verdict, and
it would seal the v3 mirror *later* than v2 — i.e. the mirror would claim audio
past the authoritative recording's own boundary. So the controller probes the
frozen verdict exactly once. The healthy-SLO clause is unaffected:
`StopOutcome.healthy` measures elapsed time against the module-level
`HEALTHY_SEAL_BUDGET_MS` (250 ms), not against the injected budget, so a slow
seal still reports itself as not healthy.

## What gets journalled, and why exactly that

`job_journal.JOB_KINDS` declares ten kinds; this bridge journals five, and the
choice is evidence-driven rather than tidy. A v3 job event is a promise that
`plan_recovery()` will hand the work back to somebody after a crash, so the
only defensible entries are ones some code really schedules and really runs:

* `audio_encode`  — v3's OWN artifact (`sessions-v3/<id>/audio.wav`). Created
  at seal, executed and committed by the finalizer or by recovery.
* `diarization` / `summary` — verbatim `DurableSessionRecorder.stop()`'s
  `post_jobs` verdict, executed by `post_job_runner.run_diarization/summary`.
* `final_asr` / `final_mt` — one pair per unresolved `pending_finals.jsonl`
  row, which is exactly what makes v2 set `post_jobs["finalize"]`.
  `post_job_runner.run_finalize` really does both steps per row (Whisper
  decode, then translate) and commits them as separate durable steps, so two
  jobs is the truthful count, not one.

The other five are absent on purpose. `strict_mt_retry` happens inside a single
translate call with no durable per-attempt record; `speaker_embedding`,
`ledger_extract` and `local_search_answer` are scheduled by no code in this
repository at all; `revision` is a live UI re-translate that is never persisted
and cannot outlive the process. `deferred_jobs.jsonl` (the durable MT-admission
backlog) is the one real journal deliberately NOT mirrored: its rows carry a
`kind` that may be a final, a preview or a revision, and its jobs are claimed
under a lease (`claim_authoritative_mt`), so faithfully mirroring it means
mirroring a second scheduler's semantics — and mis-labelling a `revision` row
as `final_mt` would be the invention this checklist exists to prevent.

The post-job entries are created in `pending`, never `deferred`, even though
v2's `post_jobs` calls them "deferred". That is not sloppiness: `completed` is
legal only from `pending`/`running`, so a `deferred` entry could not be closed
by `commit_job_result()` without a `started` event first, and `pending` is
anyway the literally true statement from this journal's point of view — v3
created the job and never started it.

The per-channel probe maps the server's own EOS verdict:

* `acknowledged`  -> True. The helper explicitly declared end-of-stream.
* `not_required`  -> True. A legacy macOS recording has no admitted helper
  authority requiring an EOS handshake. There is no evidence of a gap, so
  recording a discontinuity here would be a false fault. Admitted helpers
  always require an EOS verdict.
* `timeout`       -> False. A helper that was asked and did not answer is a
  genuine discontinuity, and the seal is reported as a fault stop.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
from typing import Callable

from malbit_config import diarization_enabled

import job_journal
import pcm_chunks
import session_store_v3
import session_lifecycle
import session_stop
import storage_codec
import storage_v3
from job_journal import JobEvent, JobJournal
from platform_paths import sessions_root
from session_store_v3 import PCM_SUFFIX, SessionStoreV3
from session_stop import (
    CrossSessionWrite,
    SessionFinalizerRegistry,
    StopOutcome,
    commit_job_result,
    new_job_id,
    plan_recovery,
)
from storage_v3 import canonical_json_bytes

# The one job kind this bridge EXECUTES. `audio_encode` is already in
# job_journal.JOB_KINDS -- the shared registry the master plan requires -- and
# it is the real work the finalizer does: derive `audio.wav` from the durable
# chunked PCM. Journalling it is what gives D0.009 something genuine to resume
# and D0.010 something genuine to route.
ENCODE_JOB_KIND = "audio_encode"

# The deferred work v2 ACTUALLY schedules when a session stops, journalled here
# so `plan_recovery()` can see it after a crash. Every one of these is read off
# a decision `DurableSessionRecorder.stop()` really makes -- its `post_jobs`
# dict and the `pending_finals.jsonl` rows that dict is derived from -- and
# every one is really executed by `post_job_runner.py`. Nothing is journalled
# speculatively: a kind in `job_journal.JOB_KINDS` that no code schedules
# (`ledger_extract`, `local_search_answer`) is deliberately absent, because a
# journal entry for work that will never run is worse than no entry at all --
# `plan_recovery` would resume it forever and the resume list would stop
# meaning anything.
DIARIZATION_JOB_KIND = "diarization"      # post_jobs["diarization"]
SUMMARY_JOB_KIND = "summary"              # post_jobs["summary"]
MINUTES_JOB_KIND = "minutes"              # post_jobs["minutes"] (F2, 2026-08-04)
OPEN_ITEMS_JOB_KIND = "open_items"        # post_jobs["open_items"] (F3, 2026-08-04)
FINAL_ASR_JOB_KIND = "final_asr"          # post_jobs["finalize"], decode step
FINAL_MT_JOB_KIND = "final_mt"            # post_jobs["finalize"], translate step
POST_JOB_KINDS = (DIARIZATION_JOB_KIND, SUMMARY_JOB_KIND, MINUTES_JOB_KIND,
                  OPEN_ITEMS_JOB_KIND, FINAL_ASR_JOB_KIND, FINAL_MT_JOB_KIND)

# Which kinds `recover_v3_sessions()` may run ITSELF. v3 is a shadow: the audio
# mirror in `sessions-v3/` is v3's own artifact and nobody else will ever derive
# it, so recovery must. Everything in POST_JOB_KINDS writes into v2's session
# directory and is executed by v2's resource-arbiter-gated post-job runner;
# running it here as well would be a SECOND scheduler for the same work, which
# is precisely what "v3 stays a shadow" forbids. So recovery plans those jobs,
# reports them, and leaves them resumable -- it never marks work complete that
# it did not do.
V3_OWNED_JOB_KINDS = frozenset({ENCODE_JOB_KIND})

# Session PCM is mono 16 kHz end to end (main.SESSION_SAMPLE_RATE, and
# post_job_runner.FINALIZE_SAMPLE_RATE, which is the clock the finalize replay
# actually slices the span at). Restated rather than imported for the same
# reason `live_sessions_root()` re-derives the sessions base: this module does
# not import main.py.
SESSION_SAMPLE_RATE = 16_000

# EOS verdicts (SidecarServer._wait_for_capture_helpers) that count as a real
# end-of-stream acknowledgement. See the module docstring.
EOS_ACKNOWLEDGED_STATUSES = frozenset({"acknowledged", "not_required"})


def v3_enabled() -> bool:
    """True only when the operator explicitly opted in. Default is v2."""
    return session_store_v3.v3_enabled()


def live_sessions_root() -> str:
    """Keep the live v3 mirror beside the resolved v2 session root."""
    return os.path.abspath(sessions_root()) + "-v3"


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _session_job_key(session_id: str, kind: str, sample_counts: dict) -> str:
    """Identity of a session-scoped job over these exact sealed samples.

    The input manifest is the sealed per-channel sample counts, so re-running
    the job over the same durable bytes converges on the same job identity
    (at-least-once is safe) while a session that captured different audio can
    never collide with it. `kind` is part of the canonical key, so the encode,
    the diarization and the summary of one session are three distinct jobs.

    Honest limitation: `summary` is derived from the TRANSCRIPT, not from the
    audio, and the transcript lives in v2's tree, which this module must not
    read as an input to its own identities (the two trees' disjointness is a
    safety property, not tidiness). Its manifest is therefore the audio the
    session captured — coarser than the truth, but coarse in the safe
    direction: it changes whenever the recording does, so it can never make two
    genuinely different summaries share one identity.
    """
    return job_journal.canonical_idempotency_key(
        job_scope="session", subject_id=session_id, kind=kind,
        input_manifest_digest=_digest(canonical_json_bytes(
            {"channel_sample_counts": dict(sorted(sample_counts.items()))})),
    )


def _encode_idempotency_key(session_id: str, sample_counts: dict) -> str:
    return _session_job_key(session_id, ENCODE_JOB_KIND, sample_counts)


def _span_job_key(kind: str, span: dict) -> str:
    """Identity of "replay this utterance's final ASR/MT over this exact span".

    Keyed on the span, NOT on the `pending_finals.jsonl` row id: the row id
    carries a random suffix, so two rows journalled for one utterance would
    otherwise look like two jobs. `post_job_runner.run_finalize` dedupes by
    utterance, and this key converges the same way.
    """
    return job_journal.canonical_idempotency_key(
        job_scope="utterance", subject_id=str(span["utterance_id"]), kind=kind,
        input_manifest_digest=_digest(canonical_json_bytes(span)),
    )


def deferred_session_post_jobs() -> tuple[str, ...]:
    """The session-scoped post-jobs v2 is about to schedule, as job kinds.

    These automatic expressions match `DurableSessionRecorder.stop()`:
    `MALBIT_DIARIZE` and `MALBIT_AUTO_SUMMARY` both default on. Optional
    documents are excluded regardless of historical persistent preferences;
    only later explicit per-meeting requests admit those v2 jobs. Restated
    here rather than imported because the mirror seals BEFORE v2's `stop()`
    runs, so there is no `post_jobs` dict to read yet — sealing after it
    would mean journalling nothing at all for a process killed in between,
    which is the exact crash window D0.009 is about.
    """
    kinds: list[str] = []
    if diarization_enabled():
        kinds.append(DIARIZATION_JOB_KIND)
    # F-09 (2026-08-08): one shared predicate for the summary default; see
    # storage_v3.auto_summary_enabled. This site was already correct -- it is
    # aligned rather than changed.
    if storage_v3.auto_summary_enabled():
        kinds.append(SUMMARY_JOB_KIND)
    # Optional documents are never admitted by Stop or persistent preferences.
    # Per-meeting requests are later owned by the authoritative v2 scheduler.
    return tuple(kinds)


def pending_final_spans(directory: str | None) -> list[dict]:
    """The unresolved `pending_finals.jsonl` rows of one v2 session, as spans.

    Read through v2's own `_read_pending_final_jobs`, which already heals a torn
    journal tail and subtracts `pending_finals.done.jsonl`; re-implementing that
    here would be a second reader that can disagree with the one v2's recovery
    and `run_finalize` actually use. Imported lazily inside the function so this
    module keeps its module-level import graph free of the sidecar's session
    layer (see `live_sessions_root`).

    Read-only, and the only place this bridge looks at v2's tree at all.
    """
    if not directory or not os.path.isdir(directory):
        return []
    try:
        import session_recovery
    except Exception:                          # pragma: no cover - defensive
        return []
    spans: dict[str, dict] = {}
    for row in session_recovery._read_pending_final_jobs(directory):
        utterance_id = row.get("utterance_id")
        if utterance_id in (None, ""):
            continue
        channel = row.get("channel")
        start = _samples(row.get("audio_start"))
        end = max(start, _samples(row.get("audio_end")))
        span = {
            "utterance_id": str(utterance_id),
            # A channel outside the declared set would be rejected by
            # `validate_job_event`; recording it as null loses one detail
            # instead of losing the whole job.
            "channel": channel if channel in storage_v3.CHANNELS else None,
            "start_sample": start,
            "end_sample": end,
        }
        spans.setdefault(canonical_json_bytes(span).decode("utf-8"), span)
    return [spans[key] for key in sorted(spans)]


def _samples(seconds) -> int:
    try:
        return max(0, int(float(seconds or 0.0) * SESSION_SAMPLE_RATE))
    except (TypeError, ValueError):            # pragma: no cover - defensive
        return 0


def _wav_digest(directory: str) -> tuple[str, str | None]:
    """(digest, location) of the derived audio, or of its absence.

    A missing `audio.wav` still gets a stable, distinguishable digest rather
    than an empty string: committing "" as the output of a failed encode would
    make a later successful encode look like a CONFLICTING result instead of
    the first real one.
    """
    wav = os.path.join(directory, "audio.wav")
    if not os.path.isfile(wav):
        return _digest(b"malbit/v3/no-audio"), None
    hasher = hashlib.sha256()
    with open(wav, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest(), "audio.wav"


def eos_probe_from_end_offsets(end_offsets: dict) -> Callable[[str], bool]:
    """The real server's frozen per-channel EOS verdict, as a probe.

    Injected into `StopController` in place of the unit tests' fake, which is
    the entire point of the item: the controller decides healthy-vs-fault from
    what the capture helpers actually did in a live meeting.
    """
    def probe(channel: str) -> bool:
        row = end_offsets.get(channel)
        if row is None:
            # A channel that was not part of this session has nothing to
            # acknowledge. Treating it as un-acknowledged would invent a
            # discontinuity on a stream that never existed.
            return True
        return row.get("status") in EOS_ACKNOWLEDGED_STATUSES
    return probe


# --------------------------------------------------------------------------
# The per-session mirror.
# --------------------------------------------------------------------------

class V3SessionMirror:
    """One `DurableSessionRecorder`'s v3 shadow. Never reused across sessions.

    Ownership matches v2's own rule exactly (`_new_session_recorder`'s
    docstring: "a recorder is never recycled after its session reaches
    sealed"). A mirror is attached to a recorder, follows it through exactly
    one session, and is discarded with it — which is why a late v3 finalizer
    cannot possibly hold the mirror the next meeting is writing into.
    """

    def __init__(self, supervisor: "V3Supervisor"):
        self.supervisor = supervisor
        self.store: SessionStoreV3 | None = None
        self.session_id: str | None = None
        self.job_id: str | None = None
        self.outcome: StopOutcome | None = None
        self.faults: list[str] = []
        self.disabled = False

    # -- fault containment ----------------------------------------------
    def _fail(self, stage: str, exc: BaseException) -> None:
        """Record a v3 failure and stand down. NEVER re-raised into v2.

        v2 owns the authoritative recording under this flag; a mirror that
        cannot keep up must stop mirroring, loudly, rather than take the real
        meeting down with it. Every fault is retained and surfaced
        (`supervisor.faults`) so "v3 was silently off" is not a possible
        outcome of a green test run.
        """
        detail = self._note(stage, exc)
        self.disabled = True
        print(f"[v3] mirror disabled after {detail}", flush=True)

    def _note(self, stage: str, exc: BaseException) -> str:
        """Record a fault WITHOUT standing down.

        For work that is strictly additional to the mirror itself — the
        post-job entries below — the same reasoning that stops a v3 fault from
        taking v2 down applies one level in: failing to journal a note about
        v2's diarization must not cost us the audio mirror that is the whole
        point of the layer. Still surfaced on `supervisor.faults`, so it can
        never be a silent degradation.
        """
        detail = f"{stage}:{type(exc).__name__}:{exc}"
        self.faults.append(detail)
        self.supervisor.faults.append(detail)
        return detail

    # -- capture ---------------------------------------------------------
    def open(self, session_id: str, mode: str, language_policy: str) -> None:
        if self.disabled or self.store is not None:
            return
        try:
            store = SessionStoreV3(root=self.supervisor.root)
            store.start(session_id, mode=mode or "meeting",
                        language_policy=language_policy or "auto")
            self.store = store
            self.session_id = session_id
            self.supervisor.registry.set_active(session_id)
            print(f"[v3] mirroring session {session_id} -> {store.paths.directory}",
                  flush=True)
        except Exception as exc:
            self._fail("open", exc)

    def add(self, channel: str, payload) -> None:
        if self.disabled or self.store is None:
            return
        try:
            self.store.add_audio(channel, payload)
        except Exception as exc:
            self._fail("add_audio", exc)

    # -- stop ------------------------------------------------------------
    def revoke(self, session_id: str) -> None:
        """Stop accepting frames, synchronously, before the seal is dispatched.

        `StopController` revokes too — this is not a replacement for that, it
        is what makes the threaded seal safe. `handle_command` runs the seal in
        a worker thread, so the event loop keeps delivering audio frames while
        it runs; without revoking on the loop FIRST there is a window in which
        `ChunkedPCMWriter.add_samples` and `flush()` can interleave on the same
        descriptor. Cheap, idempotent, and it can only ever end a session's
        capture early — never extend it past v2's own boundary.
        """
        if self.store is not None and self.session_id == session_id:
            self.store._revoke_frames()

    def seal(self, session_id: str, end_offsets: dict,
             v2_directory: str | None = None) -> StopOutcome | None:
        """Run the real Stop controller against the server's frozen verdict.

        `v2_directory` is the authoritative recorder's own session directory,
        read (never written) to learn which final ASR/MT replays v2 will
        schedule. `None` — a recorder with no directory, or the v2-only
        default path — simply journals no `final_*` jobs.
        """
        if self.disabled or self.store is None:
            return None
        if self.session_id != session_id:
            # The seam D0.010 exists to protect. A mirror only ever seals its
            # own session; refusing is correct, because sealing someone else's
            # would write this session's sample counts into their record.
            self._fail("seal", CrossSessionWrite(
                f"mirror owns {self.session_id}, asked to seal {session_id}"))
            return None
        try:
            channels = tuple(sorted(
                set(end_offsets) | set(self.store.active_channels)))
            controller = self.store.stop_controller(
                channels=channels,
                eos_probe=eos_probe_from_end_offsets(end_offsets),
                healthy_budget_ms=0, fault_budget_ms=0)
            outcome = self.store.stop(session_id, controller=controller)
            self.outcome = outcome
            if outcome.performed:
                self._journal_encode_job(outcome)
                self._journal_post_jobs(outcome, v2_directory)
                self.supervisor.registry.register(session_id, self.store.jobs)
            return outcome
        except Exception as exc:
            self._fail("seal", exc)
            return None

    def _journal_encode_job(self, outcome: StopOutcome) -> None:
        """Create (not start) the encode job the finalizer will run.

        Left in `pending` on purpose: if the process dies between the seal and
        the finalizer, `plan_recovery` sees a job that never ran and resumes
        it. Marking it `running` here would instead make it look like a job a
        live worker owns.
        """
        counts = {seal.channel: seal.end_sample for seal in outcome.channels}
        self.job_id = new_job_id()
        self.store.jobs.append(JobEvent(
            event_type="created", job_id=self.job_id, kind=ENCODE_JOB_KIND,
            session_id=self.session_id, job_scope="session",
            subject_id=self.session_id,
            idempotency_key=_encode_idempotency_key(self.session_id, counts),
            boot_id=self.store.record["boot_id"],
            process_epoch=self.store.record["process_epoch"],
        ))

    def _journal_post_jobs(self, outcome: StopOutcome,
                           v2_directory: str | None) -> list[str]:
        """Journal the deferred work v2's Stop is about to schedule.

        Created in `pending` and never started here — v3 does not execute any
        of it (see `V3_OWNED_JOB_KINDS`). The value is that a kill anywhere
        after this point leaves `plan_recovery()` able to name the work that
        was owed, per kind, instead of the single `audio_encode` entry the
        journal used to carry.

        Contained: a failure is recorded on `supervisor.faults` but does not
        disable the mirror, because none of this is what makes the mirror
        worth having.
        """
        if self.store is None or self.session_id is None:
            return []
        counts = {seal.channel: seal.end_sample for seal in outcome.channels}
        journalled: list[str] = []
        try:
            for kind in deferred_session_post_jobs():
                self.store.jobs.append(self._session_post_job(kind, counts))
                journalled.append(kind)
            for span in pending_final_spans(v2_directory):
                # The decode, then the translate that consumes it. The
                # dependency is real: `run_finalize` translates the text its
                # own decode produced, so an MT replay without its ASR job is
                # not a runnable unit.
                asr_id = new_job_id()
                self.store.jobs.append(
                    self._span_job(FINAL_ASR_JOB_KIND, asr_id, span))
                self.store.jobs.append(
                    self._span_job(FINAL_MT_JOB_KIND, new_job_id(), span,
                                   dependency_job_ids=[asr_id]))
                journalled += [FINAL_ASR_JOB_KIND, FINAL_MT_JOB_KIND]
        except Exception as exc:
            self._note("journal_post_jobs", exc)
        if journalled:
            print(f"[v3] journalled deferred post-jobs for {self.session_id}: "
                  f"{', '.join(journalled)}", flush=True)
        return journalled

    def _session_post_job(self, kind: str, counts: dict) -> JobEvent:
        return JobEvent(
            event_type="created", job_id=new_job_id(), kind=kind,
            session_id=self.session_id, job_scope="session",
            subject_id=self.session_id,
            idempotency_key=_session_job_key(self.session_id, kind, counts),
            boot_id=self.store.record["boot_id"],
            process_epoch=self.store.record["process_epoch"],
        )

    def _span_job(self, kind: str, job_id: str, span: dict,
                  dependency_job_ids: list[str] | None = None) -> JobEvent:
        return JobEvent(
            event_type="created", job_id=job_id, kind=kind,
            session_id=self.session_id, job_scope="utterance",
            subject_id=span["utterance_id"],
            idempotency_key=_span_job_key(kind, span),
            utterance_id=span["utterance_id"], channel=span["channel"],
            start_sample=span["start_sample"], end_sample=span["end_sample"],
            dependency_job_ids=list(dependency_job_ids or []),
            boot_id=self.store.record["boot_id"],
            process_epoch=self.store.record["process_epoch"],
        )

    # -- finalize --------------------------------------------------------
    def finalize(self, outcome: StopOutcome) -> dict | None:
        """Derive the audio and commit the result INTO THIS SESSION.

        Blocking; the supervisor runs it in a worker thread. Every write goes
        through `SessionFinalizerRegistry`, so the destination is chosen by the
        session id the JOB carries even when a different meeting is already
        recording by the time this runs.
        """
        if self.store is None or self.session_id is None:
            return None
        session_id = self.session_id
        try:
            record = self.store.finalize(outcome, write_wav=True)
            if self.job_id is not None:
                journal = self.supervisor.registry.journal_for(session_id)
                projection = journal.rebuild().jobs[self.job_id]
                # Assert, before writing anything, that this result cannot
                # land in whatever session is live right now.
                self.supervisor.registry.reject_active_session_write(projection)
                digest, location = _wav_digest(self.store.paths.directory)
                result = self.supervisor.registry.commit(
                    session_id, projection, output_digest=digest,
                    output_location=location,
                    boot_id=self.store.record["boot_id"],
                    process_epoch=self.store.record["process_epoch"])
                self.supervisor.commits[session_id] = result
                journal.commit_projection()
            return record
        except Exception as exc:
            self._fail("finalize", exc)
            return None
        finally:
            self.supervisor.registry.release(session_id)
            try:
                self.store.close()
            except Exception:                  # pragma: no cover - defensive
                pass

    def close(self) -> None:
        if self.store is not None:
            try:
                self.store.close()
            except Exception:                  # pragma: no cover - defensive
                pass


# --------------------------------------------------------------------------
# The per-server supervisor.
# --------------------------------------------------------------------------

class V3Supervisor:
    """Owns the cross-session state the mirrors deliberately do not.

    Exactly one `SessionFinalizerRegistry` per server, because the property
    `D0.010` asserts is a relationship BETWEEN sessions: meeting A's finalizer
    is still open while meeting B is recording. Nothing here is shared with
    v2 — no v2 object holds a reference to any of it, and the only reference
    in the other direction is the `_v3_mirror` attribute this class installs
    on a recorder it is told about.
    """

    def __init__(self, root: str | None = None):
        self.root = root or live_sessions_root()
        self.registry = SessionFinalizerRegistry()
        self.finalizers: dict[str, asyncio.Task] = {}
        self.outcomes: dict[str, StopOutcome] = {}
        self.commits: dict[str, session_stop.CommitResult] = {}
        self.eos_verdicts: dict[str, dict] = {}
        self.faults: list[str] = []

    # -- attachment ------------------------------------------------------
    def attach(self, recorder) -> V3SessionMirror | None:
        """Give one v2 recorder its own mirror. Returns it (or None).

        Called where v2 already mints a recorder: `SidecarServer.__init__` and
        `_detach_sealed_session`'s rotation. Attaching per recorder rather than
        per server is what keeps sessions isolated by construction.
        """
        if recorder is None or not hasattr(recorder, "_v3_mirror"):
            return None
        mirror = V3SessionMirror(self)
        recorder._v3_mirror = mirror
        return mirror

    @staticmethod
    def mirror_of(recorder) -> V3SessionMirror | None:
        return getattr(recorder, "_v3_mirror", None)

    def close_recorder(self, recorder) -> None:
        """Release the mirror owned by one recorder during forced teardown.

        Normal Stop deliberately leaves a sealed recorder's mirror alive for
        its detached finalizer.  Process/server teardown has a different
        owner: only the *active* recorder is passed here, so its v3 store and
        session-lifetime producer lease cannot outlive an orderly shutdown.
        """
        mirror = self.mirror_of(recorder)
        if mirror is not None:
            mirror.close()

    # -- stop ------------------------------------------------------------
    def revoke(self, session_id: str, recorder) -> None:
        """Called on the event loop, immediately before `seal` is threaded."""
        mirror = self.mirror_of(recorder)
        if mirror is not None:
            mirror.revoke(session_id)

    def seal(self, session_id: str, recorder, end_offsets: dict
             ) -> StopOutcome | None:
        mirror = self.mirror_of(recorder)
        if mirror is None:
            return None
        self.eos_verdicts[session_id] = {
            channel: dict(row) for channel, row in end_offsets.items()}
        # v2's own session directory, which is still `recorder.dir` here: the
        # mirror seals BEFORE `DurableSessionRecorder.seal()`/`stop()`, and
        # `stop()` is what eventually clears it. Read-only, and only to learn
        # which final ASR/MT replays v2 will schedule.
        outcome = mirror.seal(session_id, end_offsets,
                              getattr(recorder, "dir", None))
        if outcome is not None:
            self.outcomes[session_id] = outcome
        return outcome

    def schedule_finalize(self, session_id: str, recorder) -> asyncio.Task | None:
        """Start the detached v3 finalizer for a sealed session.

        A task, not an await: the next Start must be able to overtake it, which
        is exactly the condition `D0.010` is about.
        """
        mirror = self.mirror_of(recorder)
        outcome = self.outcomes.get(session_id)
        if mirror is None:
            return None
        if outcome is None or not outcome.performed:
            # Nothing to finalize: the seal was refused or failed. Release the
            # session's descriptors rather than leaving an exclusive lock held
            # on a session no finalizer will ever come back for.
            mirror.close()
            return None
        existing = self.finalizers.get(session_id)
        if existing is not None:
            return existing

        def finalize_admitted():
            try:
                with session_lifecycle.artifact_producer(session_id):
                    return mirror.finalize(outcome)
            except (
                session_lifecycle.SessionPurged,
                session_lifecycle.SessionWorkBusy,
            ):
                return None

        task = asyncio.create_task(
            asyncio.to_thread(finalize_admitted),
            name=f"v3-finalizer:{session_id}")
        self.finalizers[session_id] = task
        return task

    def close(self, active_recorder=None) -> None:
        if active_recorder is not None:
            self.close_recorder(active_recorder)
        self.registry.close()
        self.registry.set_active(None)


def create_supervisor(root: str | None = None) -> V3Supervisor | None:
    """The single gate. `None` -- and therefore no v3 code at all -- unless
    `session_v3_mirror=true` is explicitly set."""
    if not v3_enabled():
        return None
    return V3Supervisor(root)


# --------------------------------------------------------------------------
# D0.009 — the startup recovery supervisor.
# --------------------------------------------------------------------------

def recover_v3_sessions(
    root: str | None = None, *, codec=None, session_names: object | None = None,
) -> int:
    """Resume every v3 session a crash left unfinished. Returns how many.

    Called from `main()` next to v2's `recover_orphaned_sessions()` /
    `recover_durable_sessions()`, and ONLY when the flag is on. It walks the v3
    tree exclusively; v2's two passes walk theirs. Neither can see the other's
    sessions, which is asserted in both directions by the test suite.

    At-least-once with an idempotent commit, as `D0.009` requires: the pass
    never asks "did the encode run?" (unanswerable after a kill) but "is there
    a committed result?", which the journal answers. Re-running it over an
    already-recovered tree therefore does nothing the second time.
    """
    if not v3_enabled():
        return 0
    root = root or live_sessions_root()
    # Import lazily: session_recovery imports this bridge while composing the
    # v2 recorder, but by startup execution time the module is fully loaded.
    import session_recovery as legacy_recovery

    try:
        root_descriptor, root_identity, anchored_children = (
            legacy_recovery._open_recovery_directory(root)
        )
    except (OSError, legacy_recovery.SessionPersistenceError):
        return 0
    try:
        if anchored_children:
            try:
                scan_root = legacy_recovery._descriptor_recovery_path(
                    root_descriptor, root_identity)
            except legacy_recovery.SessionPersistenceError:
                return 0
        else:  # Windows pathname is pinned by its non-share-delete handle.
            scan_root = root
        codec = codec or storage_codec.select_codec()
        boot = storage_v3._boot_id()
        recovered = 0
        for entry in session_store_v3.scan_for_recovery(
            scan_root, codec=codec, current_boot_id=boot,
            session_names=session_names,
        ):
            if session_lifecycle.is_tombstoned(entry.session_id):
                continue
            if entry.error:
                print(f"[v3] recovery skipped {entry.session_id}: {entry.error}",
                      flush=True)
                continue
            try:
                with session_lifecycle.artifact_producer(entry.session_id):
                    with legacy_recovery._anchored_recovery_session(
                        root,
                        root_descriptor,
                        root_identity,
                        entry.session_id,
                        expected_identity=entry.directory_identity,
                    ) as (worker_directory, _descriptor, _identity, _anchored):
                        if worker_directory is None:
                            continue
                        if _recover_one(
                            worker_directory, codec=codec, boot_id=boot,
                        ):
                            recovered += 1
            except storage_v3.WriterConflict:
                # A live sidecar still owns this session. Refusing to touch it
                # is the correct outcome, not a failure: recovering a session
                # that is still recording would corrupt the meeting in progress.
                print(
                    f"[v3] recovery skipped {entry.session_id}: still owned by "
                    "a live writer",
                    flush=True,
                )
            except (
                session_lifecycle.SessionPurged,
                session_lifecycle.SessionWorkBusy,
            ):
                continue
            except Exception as exc:
                print(f"[v3] recovery failed for {entry.session_id}: {exc}",
                      flush=True)
        return recovered
    finally:
        os.close(root_descriptor)


def _recover_one(directory: str, *, codec, boot_id: str) -> bool:
    store = SessionStoreV3.reopen(directory, codec=codec)
    try:
        outcome = _seal_after_crash(store, boot_id=boot_id)
        _resume_jobs(store, boot_id=boot_id)
        # `write_wav=False`: the encode is a JOURNALLED job, and `_resume_jobs`
        # above already ran and committed it. Letting `finalize` re-derive the
        # same audio would do the expensive work twice and, worse, would do it
        # OUTSIDE the job whose committed result is supposed to describe it.
        _derive_audio(store)
        if store.state not in storage_v3.TERMINAL_STATES:
            store.finalize(outcome, write_wav=False)
        return True
    finally:
        store.close()


def _seal_after_crash(store: SessionStoreV3, *, boot_id: str) -> StopOutcome:
    """Seal an interrupted session through the SAME `StopController`.

    Budgets are zero and the EOS probe answers False for every channel that
    was still open, because the helpers died with the process that owned them:
    there is nobody left to acknowledge anything, and waiting 8 s at startup
    for processes that no longer exist would be theatre. The result is a
    truthful FAULT stop — a per-channel discontinuity and
    `complete_degraded` — which is exactly what an interrupted recording is.
    """
    directory = store.paths.directory

    def durable_end(channel: str) -> int:
        path = os.path.join(directory, f"{channel}{PCM_SUFFIX}")
        if not os.path.isfile(path):
            return 0
        return int(pcm_chunks.read_pcm_index(path, store.codec).total_samples)

    channels = tuple(sorted(
        channel for channel in storage_v3.CHANNELS
        if os.path.isfile(os.path.join(directory, f"{channel}{PCM_SUFFIX}"))))
    controller = store.stop_controller(
        channels=channels or storage_v3.CHANNELS,
        eos_probe=lambda channel: False,
        flush_channel=durable_end,
        healthy_budget_ms=0, fault_budget_ms=0)
    return store.stop(store.record["session_id"], controller=controller)


def _resume_jobs(store: SessionStoreV3, *, boot_id: str) -> None:
    """Run `plan_recovery` over the session's own journal and finish the work.

    "Finish" means the work v3 owns. A planned `diarization`/`summary`/
    `final_asr`/`final_mt` job is REPORTED and left exactly as it is: its
    artifact belongs to v2's session directory, its executor is v2's
    resource-arbiter-gated post-job runner, and this pass has neither the
    models loaded nor the right to be a second scheduler for it. Leaving it
    resumable is the truthful outcome — marking it complete here would claim
    work nobody did, which is the one thing at-least-once must never do.
    """
    journal = store.jobs
    counts = dict(store.record.get("channel_sample_counts") or {})
    if not _has_encode_job(journal):
        # A session killed before its seal never got as far as journalling the
        # encode. Record it as `created` (never `running`) so the plan below
        # treats it as work that has provably not happened.
        journal.append(JobEvent(
            event_type="created", job_id=new_job_id(), kind=ENCODE_JOB_KIND,
            session_id=store.record["session_id"], job_scope="session",
            subject_id=store.record["session_id"],
            idempotency_key=_encode_idempotency_key(
                store.record["session_id"], counts),
            boot_id=boot_id, process_epoch=store.record["process_epoch"]))
    reduction = journal.rebuild()
    plan = plan_recovery(reduction, current_boot_id=boot_id)
    handed_off: list[str] = []
    for item in plan.resume:
        if item.kind not in V3_OWNED_JOB_KINDS:
            handed_off.append(item.kind)
            continue
        _derive_audio(store)
        digest, location = _wav_digest(store.paths.directory)
        commit_job_result(journal, reduction.jobs[item.job_id],
                          output_digest=digest, output_location=location,
                          boot_id=boot_id,
                          process_epoch=store.record["process_epoch"])
    if handed_off:
        print(f"[v3] {store.record['session_id']}: "
              f"{len(handed_off)} job(s) left for v2's post-job runner "
              f"({', '.join(sorted(set(handed_off)))})", flush=True)
    journal.commit_projection()


def _has_encode_job(journal: JobJournal) -> bool:
    return any(job.kind == ENCODE_JOB_KIND
               for job in journal.rebuild().jobs.values())


def _derive_audio(store: SessionStoreV3) -> None:
    """Rebuild `audio.wav` from durable chunks. Idempotent by existence check —
    the file is written to a temp name and atomically renamed by
    `pcm_chunks`, so one that exists is one that finished."""
    directory = store.paths.directory
    wav = os.path.join(directory, "audio.wav")
    if os.path.isfile(wav):
        return
    present = {channel: path for channel, path in store.paths.pcm.items()
               if os.path.isfile(path)}
    if not present:
        return
    if len(present) > 1:
        pcm_chunks.stream_mix_wav(present, wav, store.codec)
    else:
        channel, path = next(iter(present.items()))
        pcm_chunks.stream_wav(path, wav, store.codec)


__all__ = [
    "ENCODE_JOB_KIND", "EOS_ACKNOWLEDGED_STATUSES",
    "DIARIZATION_JOB_KIND", "SUMMARY_JOB_KIND", "MINUTES_JOB_KIND",
    "OPEN_ITEMS_JOB_KIND", "FINAL_ASR_JOB_KIND", "FINAL_MT_JOB_KIND",
    "POST_JOB_KINDS", "V3_OWNED_JOB_KINDS", "SESSION_SAMPLE_RATE",
    "V3SessionMirror", "V3Supervisor",
    "create_supervisor", "deferred_session_post_jobs",
    "eos_probe_from_end_offsets", "live_sessions_root", "pending_final_spans",
    "recover_v3_sessions", "v3_enabled",
]
