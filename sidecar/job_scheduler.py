"""
Malbit sidecar - jobs / scheduler / runtime-adapter layer.

MOD.003 (Wave 5 module decomposition, completed 2026-07-31): pure
extraction from main.py's SidecarServer, in the same shape MOD.001
(protocol_handlers) and MOD.002 (session_recovery) already established.
This module holds the work-scheduling side of the server:

  * the resource-sample adapter and the runtime metrics/idle broadcast loop
    that feed ResourceArbiter its thermal/pressure/power inputs,
  * the deferred post-job machinery (`finalize`/`diarization`/`summary`) --
    selection, durable status writes, execution and the polling loop,
  * the durable deferred-MT job queue (persistence, staging, reservation,
    claiming and completion) that backs Ollama-outage recovery and
    admission spill.

Every method below is a byte-for-byte relocation of what used to live
directly on SidecarServer; no control flow, ordering, or return value was
changed. `SidecarServer` (main.py) remains the composition root and still
owns all the state these methods read and mutate (`self.resource_arbiter`,
`self.mt_backlog`, `self._durable_mt_*`, the pipelines, ...).

Import-cycle note: identical to protocol_handlers.py -- main.py cannot be
imported by name from here (it normally runs as `__main__`), so main.py
hands this module a reference to itself via `bind_main_module()`. See
protocol_handlers.py's module docstring for the full explanation. Every
main.py-defined name used below is reached through `_main.<name>`, which is
also what keeps monkeypatching `main.X` visible here under pytest.
"""

import asyncio
import collections
import contextlib
import inspect
import json
import os
import sys
from startup_context import get_startup_context
import sqlite3
import stat
import threading
import time
import uuid
import weakref
from pathlib import Path

import asr_lineage
from mt_identity import (
    _DEFERRED_DURABLE_FIELDS,
    _OWNER_PROOF_FIELDS as _OWNER_PROOF_FIELDS,
    _owner_proof_manifest_digest,
    _source_digest,
    source_digest_matches,
)
import rolling_summary_wiring
import session_lifecycle
from translate import update_resource_state
from storage_v3 import OPTIONAL_POST_JOBS, post_job_requested, summary_choice_ready
from resource_arbiter import (
    JobCancelled,
    JobDeferred,
    Priority as ResourcePriority,
    ResourceArbiter,
    ResourceJob,
)

# Bound by main.py right after `import job_scheduler` -- see the module
# docstring above for why this isn't a plain `import main`.
_main = None
AUTHORITATIVE_RESULT_COMPLETION_CONTRACT = "authoritative_result.v1"
_MT_FAIRNESS_TABLE = "authoritative_mt_fairness"


def bind_main_module(module):
    global _main
    _main = module


def _ensure_mt_fairness_schema(connection) -> None:
    """Install the small restart-durable row-local retry ledger."""
    connection.execute(
        f"CREATE TABLE IF NOT EXISTS {_MT_FAIRNESS_TABLE} ("
        "session_id TEXT NOT NULL, job_id TEXT NOT NULL, "
        "source_digest TEXT NOT NULL, attempts INTEGER NOT NULL, "
        "cooldown_until REAL NOT NULL, updated_at REAL NOT NULL, "
        "PRIMARY KEY(session_id,job_id,source_digest))"
    )


def session_completion_fields(state: dict) -> dict:
    """Project only type-safe durable completeness fields onto the wire."""
    record_complete = state.get("record_complete")
    if type(record_complete) is not bool:
        record_complete = None
    transcript_incomplete = state.get("transcript_incomplete")
    if type(transcript_incomplete) is not bool:
        transcript_incomplete = None
    pending_final_jobs = pending_mt_jobs = None
    incomplete = state.get("record_incomplete_counts")
    if isinstance(incomplete, dict):
        pending_final = incomplete.get("pending_final_jobs")
        pending_mt = incomplete.get("admitted_mt_jobs")
        if type(pending_final) is int and pending_final >= 0:
            pending_final_jobs = pending_final
        if type(pending_mt) is int and pending_mt >= 0:
            pending_mt_jobs = pending_mt
        open_intervals = incomplete.get("open_capture_intervals")
        review_required = incomplete.get("review_required")
        if (
            record_complete is False and pending_final_jobs == pending_mt_jobs == 0
            and type(open_intervals) is int and open_intervals == 0
            and type(review_required) is int and review_required > 0
        ):
            transcript_incomplete = True
    return {
        "record_complete": record_complete,
        "transcript_incomplete": transcript_incomplete,
        "pending_final_jobs": pending_final_jobs,
        "pending_mt_jobs": pending_mt_jobs,
    }


# END_OF_MEETING_UX §2.2 -- session-relative artifact each post-job kind
# produces, for the frontend's readSessionFile/open_session_artifact calls.
# "notes_export" is echo-only: F5 writes it inline at seal, not through this
# scheduler (§2.3-4), so it has no scan-tuple/valid-kind-set/argv-gate entry
# below, but the wire still needs to describe it, hence its presence here.
POST_JOB_ARTIFACTS = {
    "finalize": None,
    "notes_export": None,
    "diarization": "diarization.txt",
    "summary": "summary.txt",
    "minutes": "minutes.docx",
    "open_items": None,  # reconciliation writes ledger events, not a file;
    # the xlsx exists only after an explicit export
    # (MASTER_PLAN §5.1-5)
    # Plan 12 (2026-08-19), WP-A4: archive regeneration at Stop -- a new,
    # explicitly-named archival transcript file, never a rewrite of
    # transcript.txt/utterances.jsonl (see sidecar/archive_regen.py's module
    # docstring for why). Gated end-to-end behind MALBIT_ARCHIVE_REGEN
    # (default 0/off).
    "archive": "transcript_archive.txt",
    # Plan 16 (2026-08-19) §4, WP-VM4: VAD-recovery at Stop -- a second-chance
    # decode pass over spans the LIVE finalize gate rejected (catalog item
    # 42). Same "new file, never a rewrite of transcript.txt/utterances.jsonl"
    # discipline as "archive" above (see sidecar/vad_recovery.py's module
    # docstring). The projection file is the artifact named here (matching
    # "archive"'s own convention of naming the human-readable .txt, not the
    # companion .jsonl); `recovered_utterances.jsonl` is the machine-readable
    # sibling this same job writes. Gated end-to-end behind MALBIT_VAD_RECOVERY
    # (default 0/off).
    "vad_recovery": "transcript_recovered.txt",
    # 2026-08-20 (EX-2 wiring): "meeting_memory" writes rows into the
    # cross-meeting SQLite store (sidecar/meeting_memory.py's
    # `discussion_items` table, a separate App-Support-dir database file, not
    # a session-relative artifact) -- same "writes a durable record, not a
    # file" shape as "open_items" above, so `None` here for the identical
    # reason. Gated end-to-end behind MALBIT_MEETING_MEMORY (default 0/off).
    "meeting_memory": None,
    # 2026-12-13: one whole-recording decode after Stop. Minutes and open items
    # read this file instead of the live line-by-line text when it exists
    # (sidecar/full_retranscribe.py); gated by MALBIT_FULL_RETRANSCRIBE
    # (default on).
    "full_retranscribe": "transcript_full.jsonl",
}

# "deferred" (item 20 / D-2, plan 05 WP-S3) is accepted by the BUILDER here
# so the JobDeferred branch can report its durable outcome. The frontend
# accepts and renders this vocabulary; MALBIT_POST_JOB_DEFERRED_STATUS=0 is
# retained only as a rollback switch for mixed-version deployments.
_POST_JOB_STATUSES = frozenset(
    {"queued", "blocked", "running", "complete", "failed", "deferred"}
)


def post_job_update_message(
    session_id: str,
    kind: str,
    status: str,
    detail: str | None = None,
    blocked_reason: str | None = None,
) -> dict:
    """The one construction point for the `post_job_update` wire message
    (§2.2). Sidecar-side only -- the frontend never hand-builds this dict;
    it feeds the shared fixture instead (the `lang`-vs-`language` drift trap,
    AUDIT §3.4)."""
    if kind not in POST_JOB_ARTIFACTS:
        raise ValueError(f"unknown post-job kind: {kind}")
    if status not in _POST_JOB_STATUSES:
        raise ValueError(f"unknown post-job status: {status}")
    return {
        "type": "post_job_update",
        "session_id": session_id,
        "kind": kind,
        "status": status,
        "detail": detail,
        "blocked_reason": blocked_reason,
        "artifact": POST_JOB_ARTIFACTS[kind],
    }


def build_post_job_complete_message(
    session_id: str,
    kind: str,
    status: str,
    detail: str | None,
    artifact_path: str | None = None,
    summary_text: str | None = None,
    summary_json: dict | None = None,
) -> dict:
    """The exact `post_job_complete` wire dict -- the ONLY builder for this
    message (F4 §3.3a). Field names are contract: documented in
    docs/CONTRACTS.md and mirrored by the committed fixture
    src/test-fixtures/post_job_complete_summary.json (generated from THIS
    function). Never rename fields here without regenerating the fixture and
    updating CONTRACTS.md -- the `lang`-vs-`language` drift class this guards
    against is AUDIT §3.4's cautionary tale.

    This message has no `lang`/`language` field and never will: summary
    output is English by contract (§5.3 of the F4 spec)."""
    msg = {
        "type": "post_job_complete",
        "session_id": session_id,
        "kind": kind,
        "status": status,
        "detail": detail,
        "artifact_path": artifact_path,
    }
    if kind == "summary" and status == "complete":
        msg["summary_text"] = summary_text or ""
        msg["summary_json"] = summary_json
    return msg


# The bounded post-Stop window puts the stopped meeting's transcript completion
# and summary first. Power source, thermal state and memory pressure never hold
# a post-meeting job back (2026-12-16 owner decision).
EAGER_WINDOW_SEC = 15 * 60.0
EAGER_KINDS = frozenset({"finalize", "summary"})

# Item 19 / D-1 (17 Aug audit, plan 05 WP-S4): the scheduler's scan/preference
# order for deferred post-jobs, and the DAG of HARD dependencies among them.
# A kind whose dependency tuple is non-empty is only a selectable candidate
# once every dependency's own post-job status is no longer "deferred" (i.e.
# it resolved one way or another -- complete, failed, or disabled); an empty
# tuple means always selectable. "diarization" is deliberately NOT a
# dependency of "minutes" -- it is only a soft want expressed via ordering
# (see _deferred_post_jobs' docstring): preferred first when it is itself
# eligible, never a blocker when it is not.
POST_JOB_ORDER = (
    "finalize",
    "diarization",
    "archive",
    "vad_recovery",
    "summary",
    # The documents come straight after the live summary; the whole-recording
    # re-decode is a later quality upgrade and never holds them back.
    "minutes",
    "open_items",
    "full_retranscribe",
    "meeting_memory",
)
# Post-job kinds that never use the GPU/accelerator. They run in the arbiter's
# CPU lane and the loop below does not wait for them before starting the next
# job; their dependents (archive) still wait through POST_JOB_DEPS.
CPU_LANE_POST_JOB_KINDS = frozenset({"diarization"})
POST_JOB_DEPS: dict[str, tuple[str, ...]] = {
    "finalize": (),
    "diarization": ("finalize",),
    # Plan 12 (2026-08-19), WP-A4/§3.3: unlike "minutes"' merely-soft want for
    # diarization (ordering preference only), "archive" has a genuine HARD
    # dependency on diarization -- the language-trust gate (archive_regen.
    # assess_session) needs diarization's own speaker COUNT to detect the
    # "confident monolingual tag despite multiple real diarized speakers"
    # collapse signature (the 17 Aug failure mode this plan targets). A
    # session where diarization is disabled/failed still resolves this
    # dependency (any non-"deferred" status unblocks a dependent kind, per
    # `_deferred_post_jobs`'s own contract below) -- it just means the trust
    # gate runs with `speaker_count=None` and degrades to the signals it does
    # have, never that "archive" is stuck forever behind a diarization that
    # will never run.
    "archive": ("finalize", "diarization"),
    # Plan 16 (2026-08-19) §4.4/WP-VM4: unlike "archive" immediately above,
    # diarization is only a WEAK, OPTIONAL, corroborating signal for
    # "vad_recovery" (an adjacency-to-a-diarized-turn heuristic inside
    # `vad_recovery.select_recovery_candidates`'s own pre-filter, per the
    # plan's §4.4 WP-VM1 description) -- never a blocker. So, deliberately
    # UNLIKE "archive", diarization is NOT in this tuple: "vad_recovery" has
    # exactly one hard dependency, the same one "summary"/"minutes" have --
    # the session's transcript must be sealed/complete before a recovery pass
    # can read `asr_drops.jsonl` and the session's retained raw audio. A
    # session where diarization is disabled/failed/still-deferred never
    # blocks "vad_recovery" the way it would "archive".
    "vad_recovery": ("finalize",),
    # C1c (2026-08-26): when archive repair is enabled, every authored
    # deliverable waits for it and reads its repaired transcript. When archive
    # is disabled/failed, that dependency is resolved and consumers fall back
    # to the immutable live transcript.
    #
    # 2026-12-13: "summary" no longer waits for "finalize" while a transcript
    # with real lines is already on disk (finalize can replay leftover audio
    # for many minutes). See `summary_blocking_deps`: with no lines yet it
    # still waits. A summary that ran early is recorded as partial
    # (SUMMARY_PARTIAL_PREFIX) and refreshed once when finalize adds lines.
    "summary": ("archive",),
    # 2026-12-13: "minutes" and "open_items" follow the summary's rule
    # (`partial_blocking_deps`): they read the transcript lines already on
    # disk instead of waiting for a slow `finalize`. A document built while
    # finalize is still outstanding carries a draft line and is regenerated
    # once after finalize completes (`_requeue_partial_documents`).
    #
    # 2026-12-14: neither waits for "full_retranscribe" (a 20-minute meeting
    # held the notes back for ~20 minutes). They read the live text now; a
    # transcript_full.jsonl that already exists is still preferred (runner).
    "minutes": ("archive",),
    "open_items": ("archive",),
    # Independent of finalize: it decodes the recorded audio, not the live text.
    "full_retranscribe": (),
    # 2026-08-20 (EX-2 wiring): "meeting_memory" reshapes whichever of
    # "minutes"/"open_items" already ran for this session into cross-meeting
    # rows -- cheaply, with zero LLM calls -- and only falls back to its own
    # (LLM-costing) transcript re-extraction when neither produced anything
    # to reuse. That "consume already-computed output when it exists"
    # ordering is what makes "minutes" and "open_items" HARD dependencies
    # here, the same shape as "archive"'s hard dependency on "diarization"
    # above: if either is itself still "deferred" for this session,
    # "meeting_memory" is not yet a candidate, so it never reads a partial
    # result. Both default OFF (MALBIT_POST_MINUTES/MALBIT_POST_OPEN_ITEMS),
    # so in this project's real config both resolve to "disabled" at seed
    # time -- an already-resolved (non-"deferred") status per
    # `_deferred_post_jobs()`'s own contract -- which is exactly what lets
    # "meeting_memory" run standalone (transcript fallback) when neither is
    # scheduled, never blocked forever waiting on a job nobody asked for.
    # "finalize" is here for the same reason it is everywhere else in this
    # table: a session with no committed transcript has nothing for any of
    # the three data sources (minutes/open_items/transcript) to read.
    "meeting_memory": ("finalize", "minutes", "open_items"),
}


SUMMARY_PARTIAL_PREFIX = "partial_summary:"
INCOMPLETE_SUMMARY = "The saved summary does not cover the full transcript."
# Minutes / open items: the marker lives in session.json `post_job_partial`
# (artifact_status only knows the summary), set when the job completes with a
# draft document and cleared when the job is re-queued for its one refresh.
PARTIAL_DOCUMENT_PREFIX = "partial_document:"
PARTIAL_DOCUMENT_KINDS = ("minutes", "open_items")
PARTIAL_OK_KINDS = frozenset({"summary", *PARTIAL_DOCUMENT_KINDS})
# 2026-12-13: a finalize whose only outstanding work is a cooled translation
# retry is "done with draft": its transcript is already on disk, so it must not
# read as "waiting to retry" nor hold speakers back. The durable status stays
# "deferred" (the quiet background retry survives a restart); this marker in
# `post_job_partial["finalize"]` records the line count the draft stands on.
FINALIZE_DRAFT_PREFIX = "draft_finalize:"


def finalize_draft_lines(state: dict) -> int | None:
    marker = state.get("post_job_partial")
    value = marker.get("finalize") if isinstance(marker, dict) else None
    return value if type(value) is int and value > 0 else None


def transcript_line_count(directory: str) -> int:
    """Non-blank lines in transcript.txt (0 when absent or unreadable)."""
    try:
        with open(os.path.join(directory, "transcript.txt"), encoding="utf-8", errors="replace") as source:
            return sum(1 for line in source if line.strip())
    except OSError:
        return 0


def summary_blocking_deps(state: dict, directory: str | None) -> tuple[str, ...]:
    """Hard dependencies of "summary" for THIS session right now."""
    return partial_blocking_deps(state, directory, "summary")


def partial_blocking_deps(
    state: dict, directory: str | None, kind: str
) -> tuple[str, ...]:
    """Hard dependencies of summary/minutes/open_items for THIS session now.

    `finalize` blocks only while the transcript has no lines yet; once it has
    lines the job runs from them (and is marked partial).
    """
    deps = POST_JOB_DEPS[kind]
    jobs = state.get("post_jobs")
    if (
        isinstance(jobs, dict)
        and jobs.get("finalize") == "deferred"
        and not (directory and transcript_line_count(directory) > 0)
    ):
        return ("finalize",) + deps
    if (
        kind == "summary"
        and isinstance(jobs, dict)
        and jobs.get("finalize") == "deferred"
        and finalize_draft_lines(state) is None
        and rolling_summary_published(directory)
    ):
        # Stop already put a summary of the meeting on screen. The full pass
        # would only compete with the queued-final drain for the model and then
        # be redone when the drain adds lines: run it once, after the drain.
        return ("finalize",) + deps
    return deps


def rolling_summary_published(directory: str | None) -> bool:
    """True when summary.txt/summary.json hold the notes Stop published from
    the rolling summary (complete or not): a usable summary is already there."""
    if not directory:
        return False
    try:
        with open(os.path.join(directory, "summary.json"), encoding="utf-8") as source:
            structured = json.load(source)
        with open(os.path.join(directory, "summary.txt"), encoding="utf-8") as source:
            text = source.read()
    except (OSError, ValueError):
        return False
    return (isinstance(structured, dict) and isinstance(structured.get("rolling"), dict)
            and bool(text.strip()))


def document_partial_lines(state: dict, kind: str) -> int | None:
    """Line count a draft minutes/open-items document was built from."""
    marker = state.get("post_job_partial")
    value = marker.get(kind) if isinstance(marker, dict) else None
    return value if type(value) is int and value >= 0 else None


def document_is_partial(directory: str, kind: str) -> bool:
    """Whether the document the runner just published is a draft.

    The runner is the authority: it stamps `partial` into the artifact it
    wrote (minutes.json / the open-items receipt's config), so a restarted
    attempt that began after finalize resolved still reports truthfully.
    """
    try:
        if kind == "minutes":
            with open(os.path.join(directory, "minutes.json"), encoding="utf-8") as source:
                return json.load(source).get("partial") is True
        with open(os.path.join(directory, "open_items_receipt.json"), encoding="utf-8") as source:
            return (json.load(source).get("config") or {}).get("partial") is True
    except (OSError, ValueError, AttributeError):
        return False


def summary_partial_lines(state: dict) -> int | None:
    """Line count a partial summary was started from, else None."""
    artifacts = state.get("artifact_status")
    entry = artifacts.get("summary") if isinstance(artifacts, dict) else None
    detail = entry.get("detail") if isinstance(entry, dict) else None
    if isinstance(detail, str) and detail.startswith(SUMMARY_PARTIAL_PREFIX):
        try:
            return int(detail[len(SUMMARY_PARTIAL_PREFIX):])
        except ValueError:
            return None
    return None


def _direct_child_on_windows(argv: list, options: dict) -> dict:
    """Start the interpreter itself, not a virtual environment's launcher.

    The launcher is a separate process, so the worker would see it as its
    parent and exit as orphaned. ``multiprocessing`` does the same thing.
    """
    launcher = sys.executable
    if argv[0] != launcher or sys._base_executable == launcher:
        return options
    argv[0] = sys._base_executable
    env = dict(options.get("env") or os.environ, __PYVENV_LAUNCHER__=launcher)
    return {**options, "env": env}


class PostJobScanOverflow(RuntimeError):
    """The bounded restart-recovery directory ceiling was exceeded."""


class PostJobRuntimeTimeout(RuntimeError):
    """A post-job child exceeded its finite execution lease."""


class PostJobRetryableInputChanged(RuntimeError):
    """A post-job rejected a stale input and remains durable/retryable."""

    reason = "source_changed"


class PostJobRetryableAuthorityBusy(PostJobRetryableInputChanged):
    """A lease-split child could not acquire transient session authority."""

    reason = "authority_busy"


class PostJobTranslationCooling(RuntimeError):
    def __init__(self, retry_at):
        super().__init__("Waiting for the translation retry cooldown")
        self.retry_at = retry_at


class PostJobNoLongerEligible(RuntimeError):
    """A redundant child found that its durable promise is already terminal."""


class PostJobPreparedPublicationCorrupt(RuntimeError):
    """A durable prepared generation failed closed and needs operator repair."""


# A post-job attempt that leaves its job deferred made no progress. A stopped
# meeting's jobs are rediscovered the moment an attempt ends, so without a wait
# a child that cannot run was respawned every second. Each such attempt waits
# 5 s, doubling to 5 min; success clears it.
POST_JOB_BACKOFF_BASE_SEC = 5.0
POST_JOB_BACKOFF_MAX_SEC = 300.0

_SUMMARY_RETRYABLE_EXIT_CODE = 75
_SUMMARY_NOT_ELIGIBLE_EXIT_CODE = 76
_DIARIZATION_PUBLICATION_CORRUPT_EXIT_CODE = 77
_FINALIZE_TRANSLATION_COOLDOWN_EXIT_CODE = 78
_SUMMARY_EMPTY_RECORDING_EXIT_CODE = 79


def _finalize_input_stamp(directory):
    # A newly admitted utterance or independently completed translation must
    # wake Finalize even if one of its earlier translations is still cooling.
    stamp = []
    for name in ("session.json", "pending_finals.jsonl", "deferred_jobs.jsonl",
                 "deferred_jobs.done.jsonl", "events.jsonl", "capture_processing_intervals.jsonl"):
        try:
            info = os.stat(os.path.join(directory, name), follow_symlinks=False)
        except FileNotFoundError:
            stamp.append(None)
        except OSError:
            return None
        else:
            stamp.append((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return tuple(stamp)


def _finalize_retry_at(log):
    end = log.tell()
    log.seek(max(0, end - 256))
    tail = log.read(256).splitlines()
    log.seek(end)
    marker = b"[finalize retry at] "
    for line in reversed(tail):
        if line.startswith(marker):
            try:
                retry_at = float(line[len(marker):])
            except ValueError:
                return None
            now = time.time()
            if now < retry_at <= now + 4 * _main.MT_DURABLE_FAIRNESS_COOLDOWN_SEC:
                return retry_at
            break
    return None


_LEASE_SPLIT_POST_JOB_KINDS = frozenset(
    {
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
)


class _PostJobCandidateBatch(list):
    """One bounded slice of a full directory-discovery epoch."""

    def __init__(self, values=(), *, epoch: str | None = None, complete: bool = False):
        super().__init__(values)
        self.epoch = epoch
        self.complete = complete


_POST_JOB_DISCOVERY_LOCK = threading.Lock()
_POST_JOB_DISCOVERY_STATE: dict | None = None


def post_job_eligible_kinds(
    snapshot: dict,
    recording: bool,
    eager_active: bool,
    hot_minutes_active: bool = False,
) -> frozenset:
    """Every requested post-meeting job is always eligible.

    No power-source, thermal, memory-pressure or capture state removes a kind
    (2026-12-16 owner decision); the live meeting's own jobs are held back per
    session by ``_capture_blocks_post_jobs`` and captions keep priority in the
    arbiter. The arguments are kept for call compatibility."""
    return frozenset(POST_JOB_ARTIFACTS) - {"notes_export"}


def post_job_wait_reason(*, candidates, runnable, recording, recovery_left, health, held_back) -> str | None:
    """Why the post-job loop is not running anything this poll (None: it is running).

    The loop used to sit silent for as long as it waited; a reason that changes
    is logged once so a stalled meeting can be told from an idle app."""
    if runnable:
        return None
    if recovery_left is not None and recovery_left > 0 and not candidates:
        return (f"startup recovery window, {recovery_left:.0f} s left: only interrupted "
                "meetings are looked at")
    if not candidates:
        return "nothing deferred" + (f"; held back: {', '.join(held_back)}" if held_back else "")
    names = ", ".join(sorted({f"{os.path.basename(d)[:8]}:{k}" for d, k in candidates})[:6])
    if recording:
        return f"{len(candidates)} deferred ({names}) wait for the meeting being recorded"
    if health:
        return f"{len(candidates)} deferred ({names}) wait for the model: {health}"
    return f"{len(candidates)} deferred ({names}) not eligible this poll"


def documents_before_slow_prerequisites(runnable: list) -> list:
    """Per meeting, run ready minutes/open_items ahead of the slow kinds.

    The loop runs one job at a time, so a long finalize replay, diarization or
    whole-recording re-decode would otherwise hold the notes back for as long
    as it takes, even though a ready document depends on none of them
    (POST_JOB_DEPS). Only the meeting's own slots are reordered; other
    meetings keep their positions.
    """
    slow = {"finalize": 1, "diarization": 1, "vad_recovery": 1, "full_retranscribe": 2}
    slots: dict = {}
    for index, (directory, _kind) in enumerate(runnable):
        slots.setdefault(directory, []).append(index)
    result = list(runnable)
    for indexes in slots.values():
        # Documents and the slow kinds only trade places; everything else
        # (summary, archive, ...) keeps its slot.
        movable = [i for i in indexes
                   if runnable[i][1] in PARTIAL_DOCUMENT_KINDS or runnable[i][1] in slow]
        ordered = sorted(
            (runnable[i] for i in movable), key=lambda candidate: slow.get(candidate[1], 0))
        for index, candidate in zip(movable, ordered):
            result[index] = candidate
    return result


# The kinds that make up a stopped meeting's notes. Until they are done, older
# meetings' leftovers wait (EAGER_WINDOW_SEC bounds how long): measured, a
# re-queued summary of the PREVIOUS meeting ran for 2.5 minutes ahead of the
# meeting just stopped, whose own summary was still behind its archive job.
STOP_SEAL_GRACE_SEC = 60.0
STOPPED_DOCUMENT_KINDS = ("finalize", "diarization", "archive", "summary", "minutes", "open_items")
_REFRESH_ARTIFACTS = {
    "summary": "summary.txt",
    "minutes": "minutes.json",
    "open_items": "open_items_receipt.json",
}


def is_document_refresh(directory: str, kind: str) -> bool:
    """A document job whose document is already on disk (a regeneration)."""
    name = _REFRESH_ARTIFACTS.get(kind)
    return name is not None and os.path.exists(os.path.join(directory, name))


def _append_post_job_log(directory, payload):
    from output_budget_errors import OutputBudgetRefused
    if type(payload) is not bytes or len(payload) > 65536:
        raise OutputBudgetRefused("bounded exact post-job log bytes required")
    with open(os.path.join(directory, "post-jobs.log"), "ab") as target:
        target.write(payload)


def _drain_post_job_log(directory, source):
    source.flush()
    source.seek(0)

    def chunks_from_file():
        while block := source.read(65536):
            yield block

    chunks = chunks_from_file()
    first = True
    for block in chunks:
        _append_post_job_log(directory, block)
        first = False
    if first:
        _append_post_job_log(directory, b"")


class JobSchedulerMixin:
    def _schedule_broadcast_from_worker(self, message: dict) -> None:
        """Schedule one broadcast without leaking an un-awaited coroutine.

        ``run_coroutine_threadsafe`` can fail before it takes ownership (for
        example, a test or shutdown path supplies a closed loop).  Creating the
        coroutine inside that call used to leave it unclosed on this path.
        """
        coroutine = None
        try:
            coroutine = self.broadcast(message)
            asyncio.run_coroutine_threadsafe(coroutine, self.loop)
            coroutine = None
            origins = getattr(self, "_summary_stop_origins", {})
            origin = origins.get(message.get("session_id"))
            if (message.get("type") == "post_job_complete"
                    and message.get("kind") == "summary"
                    and message.get("status") == "complete"
                    and (message.get("summary_text") or "").strip()
                    and origin is not None and origin[0] == os.getpid()):
                ready_ns = time.monotonic_ns()
                if ready_ns >= origin[1]:
                    # Artifact availability upper bound; never UI delivery/presentation.
                    print("[summary-timing] " + json.dumps({
                        "session_id": message["session_id"], "process_id": origin[0],
                        "clock_domain": "process_monotonic_ns", "stop_monotonic_ns": origin[1],
                        "summary_payload_ready_monotonic_ns": ready_ns,
                        "stop_to_summary_publication_ms": (ready_ns - origin[1]) / 1_000_000,
                        "measurement": "upper_bound",
                        "boundary": "loaded_payload_scheduled_for_broadcast",
                    }), flush=True)
                    origins.pop(message["session_id"], None)
        except Exception:
            if coroutine is not None and inspect.iscoroutine(coroutine):
                coroutine.close()

    def _broadcast_post_job_update(
        self,
        session_id: str,
        kind: str,
        status: str,
        *,
        detail: str | None = None,
        blocked_reason: str | None = None,
    ) -> None:
        """Schedule a post-job update safely from a worker thread."""
        if (
            kind == "summary"
            and status in {"queued", "blocked", "running", "deferred"}
            and rolling_summary_wiring.summary_published(session_id)
        ):
            return  # Stop already published a complete rolling summary
        try:
            message = post_job_update_message(
                session_id, kind, status, detail, blocked_reason
            )
            self._schedule_broadcast_from_worker(message)
        except Exception:
            pass

    def _speech_active(self) -> bool:
        pipelines = (self.pipeline, self.pipeline_system)
        return any(
            pipeline is not None
            and (
                getattr(pipeline, "recording", False)
                and getattr(getattr(pipeline, "vad", None), "in_speech", False)
            )
            for pipeline in pipelines
        )

    def _on_resource_sample(self, sample: dict):
        previous_pressure = self.resource_snapshot.get("pressure_state") or self.resource_snapshot.get("memory_pressure")
        self.resource_snapshot = {**self.resource_snapshot, **sample}
        state = sample.get("thermal_state")
        pressure = sample.get("pressure_state") or sample.get("memory_pressure")
        if state in ResourceArbiter.THERMAL_STATES:
            update_resource_state(thermal_state=state)
            try:
                self.resource_arbiter.set_thermal_state(state)
            except Exception:
                pass
        if pressure in ResourceArbiter.PRESSURE_STATES:
            try:
                self.resource_arbiter.set_pressure_state(pressure)
                loop = getattr(self, "loop", None)
                observed = getattr(self, "_startup_resource_observed", None)
                if loop is not None and observed is not None and not observed.is_set():
                    loop.call_soon_threadsafe(observed.set)
                if pressure == "nominal" and previous_pressure in {"fair", "serious", "critical"}:
                    if loop is not None:
                        loop.call_soon_threadsafe(self._post_job_wakeup.set)
            except Exception:
                pass
        power_source = sample.get("power_source")
        if power_source in {"ac", "battery"}:
            update_resource_state(power_source=power_source)
            try:
                self.resource_arbiter.set_power_source(power_source)
            except Exception:
                pass

    def _capture_runtime_telemetry(self) -> dict[str, dict]:
        """Build additive capture telemetry; omit any malformed source."""
        telemetry: dict[str, dict] = {}
        try:
            ingress = self._capture_ingress_metrics_snapshot()
            json.dumps(ingress, allow_nan=False)
            telemetry["capture_ingress"] = ingress
        except BaseException:
            pass
        try:
            coordinator = getattr(
                getattr(self, "active_recorder", None),
                "_capture_durability",
                None,
            )
            snapshotter = getattr(coordinator, "metrics_snapshot", None)
            if callable(snapshotter):
                durability = snapshotter().to_wire()
                json.dumps(durability, allow_nan=False)
                telemetry["capture_durability"] = durability
        except BaseException:
            pass
        return telemetry

    async def _runtime_metrics_loop(self):
        expected = time.monotonic() + 1.0
        trace_sequence = 0
        # 2026-07-26 (audit LAT-04): self.pipeline is never reset to None after
        # the first session (kept alive on purpose for warm restarts), so this
        # loop broadcast a full metrics message every second forever, even
        # fully idle between meetings. Idle draw should be near-zero.
        idle_last_broadcast = 0.0
        IDLE_BROADCAST_INTERVAL_SEC = 30.0
        # R0.001: CPU%/RSS of the draft-ASR child doesn't need sub-second
        # freshness the way audio metrics do, and each sample shells out to
        # `ps` -- throttled independently of the 1s broadcast cadence so a
        # long recording doesn't spawn a `ps` process every single second.
        draft_asr_last_sampled = 0.0
        DRAFT_ASR_SAMPLE_INTERVAL_SEC = 5.0
        draft_asr_resource_sample: dict | None = None
        while not self._shutting_down:
            await asyncio.sleep(max(0.0, expected - time.monotonic()))
            now = time.monotonic()
            lag_ms = max(0.0, (now - expected) * 1000)
            expected = now + 1.0
            if getattr(self, "_trace_scheduler", False):
                # Recovery continues after recording metrics become idle.
                # Keep scheduler diagnostics local and advance across ring wraps.
                for row in self.resource_arbiter.trace():
                    if row["sequence"] <= trace_sequence:
                        continue
                    trace_sequence = row["sequence"]
                    metrics = {
                        key: row[key]
                        for key in ("sequence", "monotonic", "event", "kind",
                                    "state", "reason", "queue_ms", "cancelled",
                                    "orphan_kind", "transport_kind")
                        if key in row
                    }
                    with contextlib.suppress(OSError, ValueError):
                        print("[scheduler] " + json.dumps(metrics, separators=(",", ":")),
                              flush=True)
            if self.pipeline is None:
                continue
            self.pipeline.metrics.record_event_loop_lag(lag_ms)
            any_recording = bool(getattr(self.pipeline, "recording", False)) or bool(
                getattr(self.pipeline_system, "recording", False)
            )
            if not any_recording:
                if now - idle_last_broadcast < IDLE_BROADCAST_INTERVAL_SEC:
                    continue
                idle_last_broadcast = now
            summary = self.pipeline.metrics.summary()
            system_pipeline = self.pipeline_system
            draft_dropped = getattr(self.pipeline, "_draft_dropped_ms", 0.0)
            audio_dropped = getattr(self.pipeline, "_audio_dropped_ms", 0.0)
            transcript_incomplete = bool(
                getattr(self.pipeline, "_transcript_incomplete", False)
            )
            if system_pipeline is not None:
                draft_dropped += getattr(system_pipeline, "_draft_dropped_ms", 0.0)
                audio_dropped += getattr(system_pipeline, "_audio_dropped_ms", 0.0)
                transcript_incomplete = bool(
                    transcript_incomplete
                    or getattr(system_pipeline, "_transcript_incomplete", False)
                )
            # P2-4: the steady-state (idle-safe) home for these -- unlike
            # draft_final_divergence, which is meaningful only per commit and
            # stays in main.py's per-commit broadcast.
            audio_shed_count = getattr(self.pipeline, "_audio_shed_count", 0)
            shed_burst_seq = getattr(self.pipeline, "_shed_burst_seq", 0)
            draft_asr_failures = getattr(self.pipeline, "_draft_asr_failures", 0)
            draft_mt_failures = getattr(
                self.pipeline, "_draft_mt_failures", 0
            ) + getattr(
                getattr(self.pipeline, "translator", None),
                "_draft_translate_failures",
                0,
            )
            if system_pipeline is not None:
                audio_shed_count += getattr(system_pipeline, "_audio_shed_count", 0)
                shed_burst_seq = max(
                    shed_burst_seq, getattr(system_pipeline, "_shed_burst_seq", 0)
                )
                draft_asr_failures += getattr(system_pipeline, "_draft_asr_failures", 0)
                draft_mt_failures += getattr(system_pipeline, "_draft_mt_failures", 0)
            # R0.001: the one default-on subprocess the resource arbiter has
            # never had visibility into (see draft_asr.py's module docstring
            # and resource_usage()). Off the hot path: throttled well below
            # the 1s broadcast cadence, and the actual `ps` call runs in a
            # worker thread so a slow/hung `ps` cannot stall this event loop
            # the way a direct subprocess.run() call here would.
            if now - draft_asr_last_sampled >= DRAFT_ASR_SAMPLE_INTERVAL_SEC:
                draft_asr_last_sampled = now
                drafter = getattr(self.pipeline, "_draft_asr", None) or getattr(
                    system_pipeline, "_draft_asr", None
                )
                draft_asr_resource_sample = (
                    await asyncio.to_thread(drafter.resource_usage)
                    if drafter is not None
                    else None
                )
            capture_telemetry = self._capture_runtime_telemetry()
            await self.broadcast(
                {
                    "type": "metrics",
                    **summary,
                    "session_id": self.session_id,
                    "channels": _main.channel_summaries(
                        self.pipeline.metrics,
                        system_pipeline.metrics
                        if system_pipeline is not None
                        else None,
                    ),
                    **self.resource_arbiter.snapshot(),
                    **self.resource_snapshot,
                    "audio_dropped_ms": round(audio_dropped, 1),
                    "transcript_incomplete": transcript_incomplete,
                    "draft_dropped_ms": round(draft_dropped, 1),
                    "audio_shed_count": audio_shed_count,
                    "shed_burst_seq": shed_burst_seq,
                    "draft_asr_failures": draft_asr_failures,
                    "draft_mt_failures": draft_mt_failures,
                    "draft_asr_resource_sample": draft_asr_resource_sample,
                    "runtime_version": _main.sys.version.split()[0],
                    "model_digest": get_startup_context().models.llm_digest,
                    **capture_telemetry,
                }
            )
    @staticmethod
    def _deferred_kind_ready(state: dict, kind: str, directory: str | None = None) -> bool:
        jobs = state.get("post_jobs", {})
        dependencies = (
            partial_blocking_deps(state, directory, kind)
            if kind in PARTIAL_OK_KINDS
            else POST_JOB_DEPS.get(kind, ())
        )
        return (
            isinstance(jobs, dict)
            and jobs.get(kind) == "deferred"
            and post_job_requested(state, kind)
            and (kind not in OPTIONAL_POST_JOBS or summary_choice_ready(state))
            and not any(
                jobs.get(dependency) == "deferred" and post_job_requested(state, dependency)
                # Speakers read the transcript already on disk; a finalize that
                # is only waiting on a cooled translation retry does not hold
                # them back (the late line is relabelled afterwards).
                and not (
                    kind == "diarization" and dependency == "finalize"
                    and finalize_draft_lines(state) is not None
                )
                for dependency in dependencies
            )
        )

    @staticmethod
    def _discover_ready_summary_work(session_id: str) -> tuple[str, str] | None:
        if session_id in ("", ".", "..") or os.path.basename(session_id) != session_id:
            return None
        from summary_recovery import read_member, recovery_supported

        if not recovery_supported():
            return None
        directory = os.path.join(_main._sessions_base(), session_id)
        try:
            if session_lifecycle.is_tombstoned(session_id):
                return None
            state = json.loads(read_member(directory, "session.json", _main.POST_JOB_STATE_MAX_BYTES))
        except (OSError, ValueError, session_lifecycle.SessionWorkBusy):
            return None
        jobs = state.get("post_jobs") if isinstance(state, dict) else None
        if not isinstance(jobs, dict) or state.get("session_id") != session_id:
            return None

        def ready_kind(kind: str) -> str | None:
            if jobs.get(kind) != "deferred" or not post_job_requested(state, kind):
                return None
            if JobSchedulerMixin._deferred_kind_ready(state, kind, directory):
                return kind
            dependencies = (
                partial_blocking_deps(state, directory, kind)
                if kind in PARTIAL_OK_KINDS
                else POST_JOB_DEPS[kind]
            )
            for dependency in dependencies:
                ready = ready_kind(dependency)
                if ready is not None:
                    return ready
            return None

        ready = ready_kind("summary")
        return (directory, ready) if ready is not None else None

    @staticmethod
    def _discover_session_post_jobs(session_id: str) -> list[tuple[str, str]]:
        """Ready jobs of one session, in POST_JOB_ORDER, read from its own state.

        The bounded history scan can take many polls to reach a meeting that
        was just stopped, so the loop reads that one session directly."""
        if session_id in ("", ".", "..") or os.path.basename(session_id) != session_id:
            return []
        from summary_recovery import read_member, recovery_supported

        if not recovery_supported():
            return []
        directory = os.path.join(_main._sessions_base(), session_id)
        try:
            if session_lifecycle.is_tombstoned(session_id):
                return []
            state = json.loads(read_member(directory, "session.json", _main.POST_JOB_STATE_MAX_BYTES))
        except (OSError, ValueError, session_lifecycle.SessionWorkBusy):
            return []
        if not isinstance(state, dict) or state.get("session_id") != session_id:
            return []
        return [
            (directory, kind) for kind in POST_JOB_ORDER
            if JobSchedulerMixin._deferred_kind_ready(state, kind, directory)
        ]

    @staticmethod
    def _owed_summary_steps() -> list[tuple[str, str]]:
        """Windows startup: the ready steps of every meeting that still owes a
        summary (cut off by Save & close), newest meeting first.

        shortcut: reads every session.json on each startup poll; index them if
        a long history makes the first five minutes busy."""
        root = _main._sessions_base()
        owed = []
        try:
            names = os.listdir(root)
        except OSError:
            return []
        for name in names:
            directory = os.path.join(root, name)
            if session_lifecycle.is_tombstoned(name):
                continue
            try:
                with open(os.path.join(directory, "session.json"), "rb") as source:
                    state = json.loads(source.read(_main.POST_JOB_STATE_MAX_BYTES + 1))
            except (OSError, ValueError):
                continue
            if not isinstance(state, dict) or state.get("session_id") != name:
                continue
            jobs = state.get("post_jobs")
            if not isinstance(jobs, dict) or jobs.get("summary") != "deferred":
                continue
            owed.extend(
                (str(state.get("created_at") or ""), directory, kind)
                # The unfinished transcript first; the rest only if the summary waits on it.
                for kind in ("finalize", "summary", "archive", "diarization")
                if JobSchedulerMixin._deferred_kind_ready(state, kind, directory)
            )
        owed.sort(key=lambda row: row[0], reverse=True)  # stable: keeps step order
        return [(directory, kind) for _created, directory, kind in owed]

    def _stopped_meeting_documents_pending(self, session_id: str | None) -> bool:
        """The meeting just stopped still owes notes, inside the eager window."""
        if not session_id or os.path.basename(session_id) != session_id:
            return False
        since_stop = time.monotonic() - getattr(self, "_last_stop_monotonic", float("-inf"))
        if since_stop >= EAGER_WINDOW_SEC:
            return False
        # Stop wakes this loop before the detached seal has written the
        # meeting's post_jobs: while that is still happening the meeting is
        # owed its notes, not free to be overtaken by older work.
        sealing = since_stop < STOP_SEAL_GRACE_SEC
        from summary_recovery import read_member, recovery_supported

        if not recovery_supported():
            return False
        directory = os.path.join(_main._sessions_base(), session_id)
        try:
            if session_lifecycle.is_tombstoned(session_id):
                return False
            state = json.loads(read_member(directory, "session.json", _main.POST_JOB_STATE_MAX_BYTES))
        except (OSError, ValueError, session_lifecycle.SessionWorkBusy):
            return sealing
        jobs = state.get("post_jobs") if isinstance(state, dict) else None
        if not isinstance(state, dict) or state.get("session_id") != session_id:
            return sealing
        if not isinstance(jobs, dict) or not jobs:
            return sealing
        return any(
            jobs.get(kind) == "deferred" and post_job_requested(state, kind)
            # A finalize that only awaits a cooled translation retry is done
            # with draft; it must not hold other meetings back.
            and not (kind == "finalize" and finalize_draft_lines(state) is not None)
            for kind in STOPPED_DOCUMENT_KINDS
        )

    @staticmethod
    def _notes_outstanding(directory: str) -> bool:
        """True while this meeting still owes finalize/summary/minutes/open
        items/etc. (requested and still deferred), whether or not a step of
        them is runnable right now."""
        from summary_recovery import read_member

        try:
            if os.name == "nt":  # read_member needs POSIX dir_fd; without this nothing is ever owed
                with open(os.path.join(directory, "session.json"), "rb") as source:
                    raw = source.read(_main.POST_JOB_STATE_MAX_BYTES + 1)
            else:
                raw = read_member(directory, "session.json", _main.POST_JOB_STATE_MAX_BYTES)
            state = json.loads(raw)
        except (OSError, ValueError, session_lifecycle.SessionWorkBusy):
            return False
        jobs = state.get("post_jobs") if isinstance(state, dict) else None
        if not isinstance(jobs, dict):
            return False
        return any(
            jobs.get(kind) == "deferred" and post_job_requested(state, kind)
            for kind in STOPPED_DOCUMENT_KINDS
            if kind != "diarization"      # CPU lane: never holds the model slot
        )

    def _yield_to_stopped_meeting(self, session_id: str) -> bool:
        """A running job of another meeting gives way to a just-stopped one."""
        stopped = getattr(self, "_last_stopped_session", None)
        if not stopped or stopped == session_id:
            return False
        now = time.monotonic()
        cached = getattr(self, "_stopped_pending_cache", None)
        if cached is not None and cached[0] == stopped and now - cached[1] < 1.0:
            return cached[2]
        pending = self._stopped_meeting_documents_pending(stopped)
        self._stopped_pending_cache = (stopped, now, pending)
        return pending

    @staticmethod
    def _deferred_post_jobs(
        *, startup_recoveries: set[str] | None = None
    ) -> list[tuple[str, str]]:
        """Every (directory, kind) whose post-job is "deferred" AND whose
        hard dependencies (POST_JOB_DEPS) are themselves resolved (not
        "deferred"), across all sessions, in POST_JOB_ORDER preference
        within each session.

        Item 19 / D-1 (17 Aug audit) fix. The old `_deferred_post_job`
        returned only the FIRST deferred kind in a fixed scan order with no
        regard for whether a later kind actually depended on an earlier one.
        One stalled job -- e.g. `finalize` stuck behind a never-completing
        utterance -- was therefore re-selected by the poll loop every single
        cycle, and every independent kind behind it in the fixed order
        (`summary`, `minutes`, `open_items`) was permanently unreachable even
        though `open_items` depends on nothing at all. This returns every
        candidate whose OWN dependencies are satisfied, so the poll loop can
        pick any one of them that is also currently eligible instead of being
        wedged on whichever kind happens to sort first.

        A kind with no entry in POST_JOB_DEPS (or an empty dependency tuple)
        is always dependency-satisfied. "diarization" is a soft want for
        "minutes", not a hard dependency -- it is not in minutes' dependency
        tuple, so a still-deferred diarization never blocks minutes; it is
        merely ordered first in POST_JOB_ORDER, so it is picked ahead of
        minutes only when diarization is ALSO currently eligible. If
        diarization is ineligible (battery) or has already failed, minutes
        proceeds without it, exactly as decision 46's "minutes softly wants
        diarization" calls for -- no separate mechanism needed.
        """
        global _POST_JOB_DISCOVERY_STATE
        root = _main._sessions_base()
        candidates: list[tuple[str, str]] = []
        if not os.path.isdir(root):
            return candidates
        # A process cursor, rather than a repeatedly reopened prefix, makes the
        # finite poll fair. Ordinary files are first-class traversal work too:
        # each one consumes entry, encoded-name byte and wall-clock budget even
        # though it can never yield a post-job candidate.
        session_limit = max(1, _main.POST_JOB_SCAN_MAX_SESSIONS)
        entry_limit = max(1, _main.POST_JOB_SCAN_MAX_ENTRIES)
        deadline = time.monotonic() + max(0.01, _main.POST_JOB_SCAN_MAX_SEC)
        per_state_limit = max(1, _main.POST_JOB_STATE_MAX_BYTES)
        scan_byte_limit = max(
            per_state_limit + 256,
            max(1, _main.POST_JOB_SCAN_MAX_BYTES),
        )
        bytes_left = scan_byte_limit
        canonical_root = os.path.realpath(root)
        with _POST_JOB_DISCOVERY_LOCK:
            state = _POST_JOB_DISCOVERY_STATE
            recovery_only = startup_recoveries is not None
            if state is not None and (
                state.get("root") != canonical_root
                or state.get("recovery_only") != recovery_only
            ):
                iterator = state.get("iterator")
                if iterator is not None:
                    with contextlib.suppress(OSError):
                        iterator.close()
                state = None
                _POST_JOB_DISCOVERY_STATE = None
            if state is None:
                state = {
                    "root": canonical_root,
                    "recovery_only": recovery_only,
                    "iterator": os.scandir(root),
                    "pending": _main.collections.deque(),
                    "exhausted": False,
                    # Stable across every bounded slice in this process and
                    # unique from a half-finished epoch left by a prior one.
                    "epoch": uuid.uuid4().hex,
                }
                _POST_JOB_DISCOVERY_STATE = state
            try:
                name_max = int(os.pathconf(root, "PC_NAME_MAX"))
            except (AttributeError, OSError, ValueError):
                name_max = 255
            name_reserve = max(1, min(name_max, 64 * 1024)) + 1
            entries_used = 0
            sessions_used = 0

            while sessions_used < session_limit and time.monotonic() < deadline:
                if not state["pending"]:
                    if state["exhausted"]:
                        break
                    if entries_used >= entry_limit or bytes_left < name_reserve:
                        break
                    try:
                        entry = next(state["iterator"])
                    except StopIteration:
                        with contextlib.suppress(OSError):
                            state["iterator"].close()
                        state["iterator"] = None
                        state["exhausted"] = True
                        continue
                    entries_used += 1
                    entry_bytes = len(os.fsencode(entry.name)) + 1
                    if entry_bytes > bytes_left:
                        raise PostJobScanOverflow(
                            "post-job directory entry exceeds byte budget"
                        )
                    bytes_left -= entry_bytes
                    try:
                        is_session = entry.is_dir(follow_symlinks=False)
                    except OSError:
                        is_session = False
                    if is_session:
                        state["pending"].append(entry.name)
                    continue

                name = state["pending"][0]
                directory = os.path.join(root, name)
                if session_lifecycle.is_tombstoned(name):
                    state["pending"].popleft()
                    sessions_used += 1
                    continue
                state_path = os.path.join(directory, "session.json")
                try:
                    metadata = os.stat(state_path, follow_symlinks=False)
                except OSError:
                    state["pending"].popleft()
                    sessions_used += 1
                    continue
                if (
                    not stat.S_ISREG(metadata.st_mode)
                    or metadata.st_nlink != 1
                    or metadata.st_size > per_state_limit
                ):
                    # Advance before surfacing the invalid artifact: a single
                    # malicious/stale session must not permanently fence every
                    # valid session that follows it.
                    state["pending"].popleft()
                    sessions_used += 1
                    raise PostJobScanOverflow(
                        "post-job state file identity/size is invalid"
                    )
                if int(metadata.st_size) > bytes_left:
                    break
                state["pending"].popleft()
                sessions_used += 1
                try:
                    with open(state_path, "rb") as source:
                        payload = source.read(int(metadata.st_size) + 1)
                    bytes_left -= len(payload)
                    if len(payload) != int(metadata.st_size):
                        continue
                    parsed = json.loads(payload.decode("utf-8"))
                except (OSError, ValueError, UnicodeError, json.JSONDecodeError):
                    continue
                if not isinstance(parsed, dict):
                    continue
                if parsed.get("session_id") != name:
                    continue
                post_jobs = parsed.get("post_jobs", {})
                if not isinstance(post_jobs, dict):
                    continue
                recovered_here = startup_recoveries is not None and directory in startup_recoveries
                # Stop may have sealed every speech job just before exit.
                # On Mac, resume the requested documents and their summary
                # without opening the startup window to background upgrades.
                owed_documents = (
                    startup_recoveries is not None and sys.platform == "darwin"
                    and post_jobs.get("finalize") == "complete"
                    and any(post_jobs.get(k) == "deferred" and post_job_requested(parsed, k)
                            for k in ("minutes", "open_items"))
                )
                if startup_recoveries is not None and not (recovered_here or owed_documents):
                    completion = session_completion_fields(parsed)
                    if completion["record_complete"] is not False or not (
                        completion["pending_final_jobs"] or completion["pending_mt_jobs"]
                    ):
                        continue
                # Preference remains within a session; durable service
                # sequence and the traversal cursor provide cross-session
                # fairness.
                kinds = POST_JOB_ORDER
                if owed_documents:
                    kinds = ("summary", "minutes", "open_items")
                elif startup_recoveries is not None:
                    kinds = ("finalize",)
                    if recovered_here and post_jobs.get("finalize") == "complete":
                        kinds += ("summary",)
                for kind in kinds:
                    if JobSchedulerMixin._deferred_kind_ready(parsed, kind, directory):
                        candidates.append((directory, kind))

            complete = state["exhausted"] and not state["pending"]
            epoch = str(state["epoch"])
            if complete:
                _POST_JOB_DISCOVERY_STATE = None
        # A filtered pass cannot prove that absent historical jobs went away.
        # Only an unfiltered epoch can prune the durable service queue.
        return _PostJobCandidateBatch(
            candidates, epoch=None if recovery_only else epoch, complete=complete,
        )

    @staticmethod
    def _deferred_post_job() -> tuple[str, str] | None:
        """Single-candidate convenience view over `_deferred_post_jobs()`:
        the highest-preference dependency-satisfied deferred job, with no
        eligibility (`kinds`) filtering. Used by tests/diagnostics, and by
        `_post_job_loop` as the "what's blocking" fallback when nothing is
        both eligible and dependency-satisfied this poll -- the loop's actual
        run decision goes through `_deferred_post_jobs()` directly so a stuck
        top-preference kind can never hide an eligible one behind it."""
        candidates = JobSchedulerMixin._deferred_post_jobs()
        return candidates[0] if candidates else None

    @staticmethod
    def _write_post_job_state(
        directory: str, kind: str, status: str, detail: str | None = None,
        *, user_request_id: str | None = None, require_failed: bool = False,
        expected_session_id: str | None = None, summary_recovery_request_id: str | None = None,
        expected_summary_recovery: dict | None = None,
    ) -> dict:
        # Artifact leases protect purge, not concurrent session.json writers.
        with session_lifecycle.exclusive_operation(
            os.path.basename(directory), "post-job-session-state"
        ):
            return JobSchedulerMixin._write_post_job_state_locked(
                directory, kind, status, detail, user_request_id=user_request_id,
                require_failed=require_failed, expected_session_id=expected_session_id, summary_recovery_request_id=summary_recovery_request_id,
                expected_summary_recovery=expected_summary_recovery,
            )

    @staticmethod
    def _write_explicit_minutes_request(directory: str, *, expected_session_id: str, owner_request_id: str) -> dict:
        return JobSchedulerMixin._write_post_job_state(
            directory, "minutes", "deferred", user_request_id=owner_request_id,
            expected_session_id=expected_session_id)

    @staticmethod
    def _write_post_job_state_locked(
        directory: str, kind: str, status: str, detail: str | None = None,
        *, user_request_id: str | None = None, require_failed: bool = False,
        expected_session_id: str | None = None, summary_recovery_request_id: str | None = None,
        expected_summary_recovery: dict | None = None,
    ) -> dict:
        state_path = os.path.join(directory, "session.json")
        try:
            with open(state_path, encoding="utf-8") as source:
                state = json.load(source)
            state = JobSchedulerMixin._transform_post_job_state(
                directory, state, kind, status, detail, user_request_id=user_request_id,
                require_failed=require_failed, expected_session_id=expected_session_id,
                summary_recovery_request_id=summary_recovery_request_id,
                expected_summary_recovery=expected_summary_recovery)
            temporary = state_path + ".tmp"
            if os.name == "nt":  # owner-only before content; rename keeps it
                from windows_session_output import create_private_file
                create_private_file(temporary, fresh=True)
            with open(temporary, "w", encoding="utf-8") as output:
                json.dump(state, output, ensure_ascii=False, indent=2, sort_keys=True)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            if os.name == "nt":  # waits out a brief reader of the old file
                from windows_session_output import replace_file
                replace_file(temporary, state_path)
            else:
                os.replace(temporary, state_path)
            return state
        except OSError as error:
            raise _main.SessionPersistenceError("post-job state commit unavailable") from error

    @staticmethod
    def _transform_post_job_state(
        directory: str, state: dict, kind: str, status: str, detail: str | None = None,
        *, user_request_id: str | None = None, require_failed: bool = False,
        expected_session_id: str | None = None, summary_recovery_request_id: str | None = None,
        expected_summary_recovery: dict | None = None,
    ) -> dict:
        # END_OF_MEETING_UX §2.3-2: "minutes"/"open_items" only update the
        # post_jobs map below -- the summary-specific artifact_status
        # bookkeeping a few lines down stays summary-only, since those two
        # are derived deliverables, not session integrity artifacts. Plan 12
        # (2026-08-19), WP-A4: "archive" gets the exact same treatment as
        # "minutes"/"open_items" -- a derived deliverable, no artifact_status/
        # recoverable_work bookkeeping of its own. Plan 16 (2026-08-19) §4,
        # WP-VM4: "vad_recovery" gets the identical treatment for the
        # identical reason -- a derived deliverable (recovered_utterances.
        # jsonl/transcript_recovered.txt), never a session-completeness
        # artifact. 2026-08-20 (EX-2 wiring): "meeting_memory" joins the same
        # bucket for the same reason -- it writes rows into a separate
        # cross-meeting SQLite store (never a session-relative file, see
        # POST_JOB_ARTIFACTS above), further still from a session integrity
        # artifact than "archive"/"vad_recovery"'s own new files.
        if kind not in {
            "diarization",
            "summary",
            "finalize",
            "minutes",
            "open_items",
            "archive",
            "vad_recovery",
            "meeting_memory",
            "full_retranscribe",
        }:
            raise _main.SessionPersistenceError(f"invalid post-job kind: {kind}")
        if status not in _main.DurableSessionRecorder.ARTIFACT_STATUS_VALUES:
            raise _main.SessionPersistenceError(f"invalid post-job status: {status}")
        selected = expected_session_id or os.path.basename(os.path.normpath(directory))
        if (not isinstance(state, dict) or state.get("session_id") != selected
                or os.path.basename(os.path.normpath(directory)) != selected):
            raise _main.SessionPersistenceError("post-job manifest identity does not match selected meeting")
        if (kind == "summary" and require_failed and "summary_recovery" in state
                and summary_recovery_request_id is None):
            raise _main.SessionPersistenceError("recovered summary retry requires a fresh supported recovery request")
        if expected_summary_recovery is not None:
            from summary_recovery import attempt_identity, read_pair
            try:
                if attempt_identity(directory, state) != expected_summary_recovery:
                    raise ValueError("summary attempt owner changed")
                if (state.get("post_jobs") or {}).get("summary") != "deferred":
                    raise ValueError("recovery attempt no longer pending")
                if status == "complete" and state.get("summary_recovery") is not None:
                    read_pair(directory, state)
            except (OSError, ValueError, KeyError) as error:
                raise _main.SessionPersistenceError("summary recovery attempt changed") from error
        if summary_recovery_request_id is not None:
            from summary_recovery import recovery_receipt
            if kind != "summary" or status != "deferred" or user_request_id is not None:
                raise _main.SessionPersistenceError("invalid summary recovery transition")
            try:
                state["summary_recovery"] = recovery_receipt(directory, state, summary_recovery_request_id, retry=require_failed)
            except (OSError, ValueError, KeyError) as error:
                raise _main.SessionPersistenceError("saved recording identity unavailable for summary recovery") from error
        if require_failed and (
            (state.get("post_jobs") or {}).get(kind) != "failed"
            or not post_job_requested(state, kind)
        ):
            raise _main.SessionPersistenceError("post-job is no longer retryable")
        if kind in OPTIONAL_POST_JOBS and (user_request_id is not None or require_failed) and not summary_choice_ready(state):
            raise _main.SessionPersistenceError("meeting summary must resolve before choosing documents")
        if user_request_id is not None:
            prior = (state.get("post_jobs") or {}).get(kind)
            if state.get("lifecycle_state") not in {"complete", "complete_degraded"}:
                raise _main.SessionPersistenceError("meeting is not sealed")
            if prior == "complete" or (prior == "deferred" and post_job_requested(state, kind)):
                raise _main.SessionPersistenceError("artifact is already requested or complete")
        post_jobs = dict(state.get("post_jobs") or {})
        post_jobs[kind] = status
        state["post_jobs"] = post_jobs
        if kind in PARTIAL_DOCUMENT_KINDS:
            partial = dict(state.get("post_job_partial") or {})
            if (
                status == "complete"
                and isinstance(detail, str)
                and detail.startswith(PARTIAL_DOCUMENT_PREFIX)
            ):
                try:
                    partial[kind] = int(detail[len(PARTIAL_DOCUMENT_PREFIX):])
                except ValueError:
                    partial.pop(kind, None)
            else:
                partial.pop(kind, None)
            if partial:
                state["post_job_partial"] = partial
            else:
                state.pop("post_job_partial", None)
        if kind == "finalize":
            partial = dict(state.get("post_job_partial") or {})
            if (
                status == "deferred"
                and isinstance(detail, str)
                and detail.startswith(FINALIZE_DRAFT_PREFIX)
            ):
                try:
                    partial["finalize"] = int(detail[len(FINALIZE_DRAFT_PREFIX):])
                except ValueError:
                    partial.pop("finalize", None)
            else:
                partial.pop("finalize", None)
            if partial:
                state["post_job_partial"] = partial
            else:
                state.pop("post_job_partial", None)
        if user_request_id is not None:
            if kind not in OPTIONAL_POST_JOBS or not user_request_id.strip():
                raise _main.SessionPersistenceError("invalid optional artifact request")
            requests = dict(state.get("post_job_requests") or {})
            requests[kind] = user_request_id
            state["post_job_requests"] = requests
        artifacts = state.get("artifact_status")
        if artifacts is None:
            # F-09 (2026-08-08 audit): reconstructing a missing ledger from
            # `_initial_artifact_status()` seeds `summary` from the CURRENT
            # environment, which is not necessarily the environment this
            # session was sealed under -- and this runs in a separate,
            # later-launched process. The session's own recorded `post_jobs`
            # is the authoritative statement of what it was promised, so a
            # session that sealed with `summary: "disabled"` cannot acquire a
            # ledger entry claiming a summary is owed (which would pin it at
            # `complete_degraded` forever, since nothing will ever run a
            # disabled job).
            artifacts = _main.DurableSessionRecorder._initial_artifact_status()
            recorded_summary = (state.get("post_jobs") or {}).get("summary")
            if recorded_summary in _main.DurableSessionRecorder.ARTIFACT_STATUS_VALUES:
                artifacts["summary"] = dict(
                    artifacts["summary"],
                    status=recorded_summary,
                    expected=0 if recorded_summary == "disabled" else 1,
                    completed=1 if recorded_summary == "complete" else 0,
                )
        artifacts = {name: dict(entry) for name, entry in artifacts.items()}
        _main.DurableSessionRecorder._validate_artifact_status(artifacts)
        if kind == "summary":
            # Delivery can finish with a usable draft while coverage failed.
            if status == "complete" and detail == INCOMPLETE_SUMMARY:
                status = "failed"
            artifacts["summary"]["status"] = status
            artifacts["summary"]["expected"] = 1
            artifacts["summary"]["completed"] = 1 if status == "complete" else 0
            if detail:
                artifacts["summary"]["detail"] = detail
            else:
                artifacts["summary"].pop("detail", None)
        existing_extra = [
            row
            for row in state.get("recoverable_work", [])
            if row.get("artifact")
            not in _main.DurableSessionRecorder.RECOVERABLE_ARTIFACTS
            and row.get("artifact") not in ("diarization", "open_items")
        ]
        if post_jobs.get("diarization") in {"deferred", "failed"}:
            existing_extra.append(
                {
                    "artifact": "diarization",
                    "status": post_jobs["diarization"],
                    **({"detail": detail} if kind == "diarization" and detail else {}),
                }
            )
        if post_jobs.get("open_items") in {"deferred", "failed"}:
            existing_extra.append(
                {
                    "artifact": "open_items",
                    "status": post_jobs["open_items"],
                    **({"detail": detail} if kind == "open_items" and detail else {}),
                }
            )
        state["artifact_status"] = artifacts
        state["recoverable_work"] = _main.DurableSessionRecorder._recoverable_work(
            artifacts, existing_extra
        )
        state["phase"] = kind
        state["updated_at"] = _main._datetime.datetime.now(
            _main._datetime.timezone.utc
        ).isoformat()
        if detail is not None and not detail.startswith(
            (SUMMARY_PARTIAL_PREFIX, PARTIAL_DOCUMENT_PREFIX, FINALIZE_DRAFT_PREFIX)
        ):
            state["detail"] = detail
        else:
            state.pop("detail", None)
        state["lifecycle_state"] = (
            "complete_degraded" if state["recoverable_work"] else "complete"
        )
        return state

    @staticmethod
    def _requeue_partial_summary(directory: str) -> bool:
        """Re-queue a partial summary exactly once after finalize resolves.

        Only when finalize is no longer deferred and the transcript now has
        more lines than the summary started from. Re-queuing clears the
        partial marker, so the refreshed summary cannot be re-queued again.
        """
        with open(os.path.join(directory, "session.json"), encoding="utf-8") as source:
            state = json.load(source)
        jobs = state.get("post_jobs") or {}
        started_from = summary_partial_lines(state)
        if (
            started_from is None
            or jobs.get("summary") != "complete"
            or jobs.get("finalize") == "deferred"
            or transcript_line_count(directory) <= started_from
        ):
            return False
        JobSchedulerMixin._write_post_job_state(directory, "summary", "deferred")
        return True

    @staticmethod
    def _requeue_diarization_after_late_finalize(directory: str, started_from: int) -> bool:
        """Speakers ran on a draft transcript; label lines finalize added since."""
        with open(os.path.join(directory, "session.json"), encoding="utf-8") as source:
            state = json.load(source)
        if (
            (state.get("post_jobs") or {}).get("diarization") != "complete"
            or transcript_line_count(directory) <= started_from
        ):
            return False
        JobSchedulerMixin._write_post_job_state(directory, "diarization", "deferred")
        return True

    @staticmethod
    def _requeue_partial_documents(directory: str) -> list[str]:
        """Re-queue each draft minutes/open-items document exactly once.

        Only after finalize is no longer deferred. Re-queuing clears the
        `post_job_partial` marker, so the refreshed document (which carries no
        marker unless finalize is somehow still outstanding) is never queued
        a second time.
        """
        with open(os.path.join(directory, "session.json"), encoding="utf-8") as source:
            state = json.load(source)
        jobs = state.get("post_jobs") or {}
        if jobs.get("finalize") == "deferred":
            return []
        requeued = []
        for kind in PARTIAL_DOCUMENT_KINDS:
            if document_partial_lines(state, kind) is None or jobs.get(kind) != "complete":
                continue
            JobSchedulerMixin._write_post_job_state(directory, kind, "deferred")
            requeued.append(kind)
        return requeued

    def _post_job_backed_off(self, directory: str, kind: str) -> bool:
        gate = getattr(self, "_post_job_gates", {}).get((directory, kind))
        return gate is not None and time.monotonic() < gate[0]

    def _post_job_next_attempt(self) -> float | None:
        """Earliest monotonic time a backed-off job may run again."""
        due = [gate[0] for gate in list(getattr(self, "_post_job_gates", {}).values())
               if gate[0] > time.monotonic()]
        return min(due) if due else None

    def _back_off_post_job(self, directory: str, kind: str, reason: str) -> None:
        """Record a no-progress attempt: say why once, and wait before retrying."""
        gates = self.__dict__.setdefault("_post_job_gates", {})
        attempts = gates.get((directory, kind), (0.0, 0))[1] + 1
        delay = min(POST_JOB_BACKOFF_MAX_SEC,
                    POST_JOB_BACKOFF_BASE_SEC * 2 ** (attempts - 1))
        gates[(directory, kind)] = (time.monotonic() + delay, attempts)
        line = (f"[post-jobs] {kind} made no progress ({reason}); "
                f"attempt {attempts}, next try in {delay:.0f}s\n")
        try:
            with session_lifecycle.artifact_producer(os.path.basename(directory)):
                _append_post_job_log(directory, line.encode("utf-8"))
        except Exception:
            print(line.rstrip(), flush=True)

    def _clear_post_job_backoff(self, directory: str, kind: str) -> None:
        getattr(self, "_post_job_gates", {}).pop((directory, kind), None)

    def _capture_blocks_post_jobs(self, session_id: str | None = None) -> bool:
        """Only the meeting being recorded right now is off limits to its own
        post-jobs (its audio and transcript are still being written). Another
        meeting's post-jobs run beside a recording; captions keep priority in
        the arbiter. With no ``session_id`` nothing is blocked."""
        return bool(session_id) and session_id == getattr(self, "session_id", None)

    def _recording_or_starting(self) -> bool:
        return bool(
            getattr(self, "_capture_start_pending", 0)
            or getattr(self, "_capture_only_active", False)
            or getattr(self, "session_id", None) is not None
            or any(
                getattr(getattr(self, name, None), "recording", False)
                for name in ("pipeline", "pipeline_system")
            )
        )

    # Windows memory relief: give the translation model back before a
    # post-meeting job unless a meeting is recording; Ollama reloads it when
    # something needs it.
    def _ollama_translator(self):
        # Only the Ollama the app started on its own private port: never unload a
        # model from an Ollama the owner runs.
        if get_startup_context().transport.ollama_port is None:
            return None
        translator = getattr(getattr(self, "pipeline", None), "translator", None)
        return translator if getattr(translator, "uses_ollama", False) else None

    async def _release_translation_model(self, settle_seconds: float = 5.0):
        translator = self._ollama_translator()
        if translator is None or self._recording_or_starting():
            return
        starts = getattr(self, "_recording_starts", 0)
        await asyncio.to_thread(translator.unload)
        print("[post-jobs] translation model released", flush=True)
        with translator._warmup_condition:
            if translator._warmup_state == "ready":
                translator._warmup_state = "idle"  # so warmup() loads it again
        # A recording asked for during the unload may not be marked as capturing yet.
        if self._recording_or_starting() or getattr(self, "_recording_starts", 0) != starts:
            self._restore_translation_model()
            return
        await asyncio.sleep(settle_seconds)  # let the memory monitor see it

    def _restore_translation_model(self):
        """A new recording takes priority: load what was released, off the loop."""
        self._recording_starts = getattr(self, "_recording_starts", 0) + 1
        translator = self._ollama_translator()
        if translator is None or translator._warmup_state != "idle":
            return None

        async def warm():
            try:  # captions do not wait for this; say why translations might
                await asyncio.to_thread(translator.warmup)
            except Exception as exc:  # the next translation loads it
                print(f"[post-jobs] translation reload failed: {type(exc).__name__}", flush=True)
                await self.update_health(detail="translations may be late")

        self._translation_reload = asyncio.create_task(warm())
        return self._translation_reload

    def _run_post_job(self, directory: str, kind: str):
        session_id = os.path.basename(directory)
        if kind in _LEASE_SPLIT_POST_JOB_KINDS:
            # These runners snapshot every inference input and publish under
            # a second short lease. Keep the scheduler's publication lease
            # alive through state/event I/O, but never across model calls.
            publication_leases = []
            try:
                return self._run_post_job_admitted(
                    directory,
                    kind,
                    publication_leases=publication_leases,
                )
            finally:
                for lease in reversed(publication_leases):
                    lease.close()
        try:
            with session_lifecycle.artifact_producer(session_id):
                return self._run_post_job_admitted(directory, kind)
        except (
            session_lifecycle.SessionPurged,
            session_lifecycle.SessionWorkBusy,
        ):
            return

    def _run_post_job_admitted(
        self, directory: str, kind: str, *, publication_leases=None
    ):
        session_id = os.path.basename(directory)

        from summary_recovery import attempt_identity
        with open(os.path.join(directory, "session.json"), encoding="utf-8") as source:
            initial_state = json.load(source)
        finalize_input = _finalize_input_stamp(directory) if kind == "finalize" else None
        saved_transcript_entries = None
        progress_checked_at = float("-inf")
        progress_owner = None
        if kind == "finalize":
            try:
                progress_owner = os.stat(directory, follow_symlinks=False)
            except OSError:
                pass

        def publish_finalize_progress(*, force=False):
            nonlocal saved_transcript_entries, progress_checked_at
            if kind != "finalize" or progress_owner is None:
                return
            now = time.monotonic()
            if not force and now - progress_checked_at < 1.0:
                return
            progress_checked_at = now
            try:
                current_owner = os.stat(directory, follow_symlinks=False)
                if (not stat.S_ISDIR(current_owner.st_mode)
                        or (current_owner.st_dev, current_owner.st_ino)
                        != (progress_owner.st_dev, progress_owner.st_ino)):
                    return
                state_path = os.path.join(directory, "session.json")
                flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
                with os.fdopen(os.open(state_path, flags), "rb") as source:
                    opened, named = os.fstat(source.fileno()), os.lstat(state_path)
                    if (not stat.S_ISREG(opened.st_mode) or not stat.S_ISREG(named.st_mode)
                            or opened.st_nlink != 1 or opened.st_size > 1024 * 1024
                            or (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino)):
                        return
                    raw = source.read(1024 * 1024 + 1)
                if len(raw) > 1024 * 1024:
                    return
                current = json.loads(raw)
                if not isinstance(current, dict):
                    return
                count = current["artifact_status"]["transcript"]["completed"]
                if (current.get("session_id") != session_id
                        or current.get("record_complete") is not False
                        or type(count) is not int or count < 0
                        or (saved_transcript_entries is not None
                            and count <= saved_transcript_entries)):
                    return
            except (OSError, ValueError, TypeError, KeyError, RecursionError):
                return
            saved_transcript_entries = count
            # This is the whole saved-entry count, not a percentage or the
            # number recovered in this pass. Remaining work needs exact proof.
            try:
                self._schedule_broadcast_from_worker({
                    "type": "session_state", "session_id": session_id,
                    "state": "finalizing", "phase": "finalize",
                    "completed": count, "total": 0, "detail": None,
                    "recoverable": True, "record_complete": False,
                })
            except Exception:
                pass  # Progress is display-only and cannot stop durable recovery.
        initial_summary_owner = attempt_identity(directory, initial_state) if kind == "summary" else None
        # A summary started while finalize is still replaying is partial; the
        # line count it started from decides whether finalize later added any.
        partial_summary_lines = (
            transcript_line_count(directory)
            if kind == "summary"
            and (initial_state.get("post_jobs") or {}).get("finalize") == "deferred"
            else None
        )

        def write_attempt_state(directory, kind, status, detail=None):
            return self._write_post_job_state(directory, kind, status, detail,
                expected_summary_recovery=initial_summary_owner)

        def job_still_deferred() -> bool:
            try:
                with open(
                    os.path.join(directory, "session.json"), encoding="utf-8"
                ) as source:
                    current = json.load(source)
            except (OSError, ValueError, json.JSONDecodeError):
                return False
            return (
                current.get("session_id") == session_id
                and (current.get("post_jobs") or {}).get(kind) == "deferred"
                and post_job_requested(current, kind)
                and (kind not in OPTIONAL_POST_JOBS or summary_choice_ready(current))
            )

        def diarization_transaction_prepared() -> bool:
            if kind != "diarization":
                return False
            transaction = os.path.join(directory, ".diarization-publication-v1")
            intent = os.path.join(transaction, "intent.json")
            try:
                directory_stat = os.lstat(transaction)
                intent_stat = os.lstat(intent)
            except OSError:
                return False
            return (
                stat.S_ISDIR(directory_stat.st_mode)
                and not stat.S_ISLNK(directory_stat.st_mode)
                and stat.S_ISREG(intent_stat.st_mode)
                and not stat.S_ISLNK(intent_stat.st_mode)
                and intent_stat.st_nlink == 1
                and 0 < intent_stat.st_size <= 4 * 1024 * 1024
            )

        def finalize_transaction_prepared() -> bool:
            if kind != "finalize":
                return False
            try:
                import post_job_runner

                return post_job_runner.finalize_generation_prepared(
                    Path(directory)
                )
            except Exception:
                return False

        def archive_transaction_prepared() -> bool:
            if kind != "archive":
                return False
            try:
                import post_job_runner

                return post_job_runner.archive_generation_prepared(Path(directory))
            except Exception:
                return False

        def vad_recovery_transaction_prepared() -> bool:
            if kind != "vad_recovery":
                return False
            try:
                import vad_recovery

                return vad_recovery.vad_generation_prepared(Path(directory))
            except Exception:
                return False

        def minutes_transaction_prepared() -> bool:
            if kind != "minutes":
                return False
            try:
                import minutes

                return minutes.minutes_generation_prepared(directory)
            except Exception:
                # An unreadable exact control path is still prepared authority;
                # the child must receive it and quarantine with exit 77.
                return os.path.lexists(
                    os.path.join(directory, ".minutes-publication-v2"))

        def open_items_transaction_prepared() -> bool:
            if kind != "open_items":
                return False
            try:
                import open_items_transaction

                return open_items_transaction.generation_prepared(directory)
            except Exception:
                # An unreadable exact control path is still durable authority;
                # the child must quarantine it rather than recompute.
                return os.path.lexists(
                    os.path.join(directory, ".open-items-publication-v1"))

        resource_job = ResourceJob(
            session_id=session_id,
            channel="session",
            kind=kind,
            priority=ResourcePriority.OPTIONAL,
            resource_class="cpu_only" if kind in CPU_LANE_POST_JOB_KINDS else "accelerator_quality",
            # No admission deadline: a post-job waits on the arbiter's condition
            # and is admitted the moment the slot frees (a rolling job of its own
            # meeting is cancelled at Stop). A deadline here only turned a busy
            # slot into a deferral plus exponential backoff.
            deadline=None,
            model_digest=(
                get_startup_context().models.llm_digest
                # END_OF_MEETING_UX §2.3: minutes/open_items are LLM jobs on
                # the same resident qwen3:8b as summary (never a second
                # loaded model -- OLLAMA_MAX_LOADED_MODELS=1 is pinned).
                # 2026-08-20 (EX-2 wiring): "meeting_memory" joins this same
                # group -- like "archive"'s own comment below admits for
                # itself, this is an approximation, not a complete
                # description: its cheap reshape paths (minutes_result/
                # open_items_decisions available) call the LLM zero times,
                # and only its transcript-fallback path
                # (meeting_memory._rows_from_transcript) actually loads
                # qwen3:8b -- but qwen3:8b is the only model this kind can
                # EVER touch, so the qwen3 tag is never wrong, only
                # sometimes an overstatement of cost, the same shape "open_
                # items" already has for a meeting with nothing to
                # reconcile.
                if kind in ("summary", "minutes", "open_items", "meeting_memory")
                else get_startup_context().models.asr_digest
                # 2026-08-20 fix: "archive" (archive_regen.run()) was falling
                # to the "diarization-local" else-branch below and getting
                # tagged as local CPU-only clustering, but its dominant cost
                # is actually the same whisper-large-v3 re-decode class as
                # "finalize" -- it also invokes the live qwen3 translator for
                # changed utterances, so this tag is an approximation of the
                # dominant cost, not a complete description. Plan 16
                # (2026-08-19) §4, WP-VM4: "vad_recovery" (vad_recovery.run())
                # joins the same branch for the same underlying reason --
                # `decode_recovery_candidate` is a whisper-large-v3-turbo
                # decode per candidate (via `archive_regen._dual_decode`), not
                # local CPU clustering; it never calls the qwen3 translator
                # (recovery is ASR-only, §4.4/WP-VM3), so the approximation
                # here is if anything closer to exact for this kind than for
                # "archive".
                if kind in ("finalize", "archive", "vad_recovery", "full_retranscribe")
                else "diarization-local"
            ),
            payload_reference=directory,
            lease_artifacts_during_operation=kind not in _LEASE_SPLIT_POST_JOB_KINDS,
        )
        # Item 20 / D-2 (17 Aug audit, plan 05 WP-S3) fix: this used to
        # unconditionally broadcast "running" here, before the arbiter had
        # even attempted admission -- a lie whenever admission then failed,
        # and (combined with the silent JobDeferred swallow below) the last
        # word the HUD ever heard for this kind, with no end condition.
        # "queued" here, "running" moved to the first line of operation()
        # below (i.e. only once resource_arbiter.run() has actually admitted
        # the job and is about to invoke it) -- both are existing wire
        # statuses, so this reordering needs no frontend change.
        self._broadcast_post_job_update(session_id, kind, "queued")

        def interrupted():
            return (getattr(self, "_shutting_down", False)
                    or resource_job.cancel_token.is_cancelled()
                    or self._capture_blocks_post_jobs(session_id)
                    or self._yield_to_stopped_meeting(session_id))

        def interruption() -> JobCancelled:
            """The cancellation, carrying who stopped this job."""
            if resource_job.cancel_token.is_cancelled():
                cause = resource_job.cancel_token.cause or "cancelled with no recorded cause"
            elif getattr(self, "_shutting_down", False):
                cause = "sidecar shutting down"
            elif self._capture_blocks_post_jobs(session_id):
                cause = "capture started"
            else:
                cause = "a newer meeting was stopped"
            return JobCancelled(resource_job.job_id, cause=cause)

        def operation():
            if not job_still_deferred():
                raise PostJobNoLongerEligible("post-job has no current per-meeting request")
            self._broadcast_post_job_update(session_id, kind, "running")
            runtime_deadline = time.monotonic() + max(
                0.01, _main.POST_JOB_RUNTIME_MAX_SEC
            )
            grace = max(0.01, _main.POST_JOB_TERMINATE_GRACE_SEC)
            runner = os.path.join(os.path.dirname(_main.__file__), "post_job_runner.py")
            # Lease-split stdout is staged outside the session while pure
            # inference runs. It reaches the normal log only after a
            # publication lease is reacquired.
            import tempfile

            staged_log = kind in _LEASE_SPLIT_POST_JOB_KINDS
            log_context = (tempfile.TemporaryFile(mode="w+b") if staged_log else
                           open(os.path.join(directory, "post-jobs.log"), "ab"))
            with log_context as log:
                captured = 0
                capture_eof = False

                def capture_one():
                    nonlocal captured,capture_eof
                    from output_budget_errors import OutputBudgetRefused

                    if not staged_log or capture_eof:
                        return False
                    try:
                        block = os.read(child.stdout.fileno(), 65536)
                    except BlockingIOError:
                        return False
                    if not block:
                        capture_eof = True
                        return False
                    if captured + len(block) > 64 * 1024**2:
                        raise OutputBudgetRefused("post-job log capture byte bound")
                    log.write(block)
                    captured += len(block)
                    return True

                def finish_capture():
                    if not staged_log:
                        return
                    deadline = time.monotonic() + grace
                    while not capture_eof:
                        progress = capture_one()
                        if time.monotonic() >= deadline:
                            raise PostJobRuntimeTimeout(
                                "post-job log pipe did not reach EOF"
                            )
                        if not progress:
                            time.sleep(0.01)

                def last_worker_line() -> str:
                    try:
                        finish_capture()
                        log.flush()
                        log.seek(0)
                        lines = log.read().decode("utf-8", "replace").splitlines()
                        return next((line for line in reversed(lines) if line.strip()), "")[:300]
                    except Exception:
                        return ""

                retirement_pending = False

                def stop_child() -> None:
                    nonlocal retirement_pending
                    if retirement_pending:
                        return
                    child.terminate()
                    try:
                        child.wait(timeout=grace)
                    except _main._subprocess.TimeoutExpired:
                        child.kill()
                        try:
                            child.wait(timeout=grace)
                        except _main._subprocess.TimeoutExpired as error:
                            retirement_pending = True
                            retired = threading.Event()
                            self.resource_arbiter.register_orphan(
                                retired, kind="post_job_child", max_hold_sec=0
                            )

                            def await_retirement():
                                try:
                                    child.wait()
                                except BaseException:
                                    # A failed wait cannot prove physical retirement.
                                    return
                                retired.set()

                            threading.Thread(
                                target=await_retirement, daemon=True,
                                name="post-job-child-retirement",
                            ).start()
                            raise PostJobRuntimeTimeout("post-job child reap deadline") from error

                # Start intent precedes the arbiter's new-meeting cancellation.
                if interrupted():
                    raise interruption()
                if kind == "minutes":
                    # Stop is still extracting the rolling minutes' tail: wait
                    # (bounded) for it rather than extract the same tail twice.
                    import rolling_minutes
                    rolling_minutes.wait_finished(
                        os.path.basename(os.path.normpath(directory)), interrupted)
                # A managed worker must retire if its sidecar disappears.
                child_argv = [
                    _main.sys.executable, "-B", runner, kind, directory,
                    "--managed-parent-pid", str(os.getpid()),
                ]
                if kind in {"summary", "minutes", "open_items"}:
                    import config

                    child_argv.extend(["--document-languages", config.document_langs()])
                from ollama_broker_transport import worker_broker_options

                transport = (
                    worker_broker_options()
                    if kind in {"summary", "finalize", "archive", "minutes",
                                "open_items", "meeting_memory",
                                "full_retranscribe"}
                    else contextlib.nullcontext({})
                )
                with transport as options:
                    if os.name == "nt":
                        options = _direct_child_on_windows(child_argv, options)
                    child = _main._subprocess.Popen(
                        child_argv,
                        stdin=_main._subprocess.DEVNULL,
                        stdout=_main._subprocess.PIPE if staged_log else log,
                        stderr=_main._subprocess.STDOUT,
                        **options,
                    )
                try:
                    if staged_log:
                        os.set_blocking(child.stdout.fileno(), False)
                    while child.poll() is None:
                        publish_finalize_progress()
                        if interrupted():
                            primary = interruption()
                            try:
                                stop_child()
                            except Exception as secondary:
                                primary.add_note("Child termination refused: "+type(secondary).__name__)
                            raise primary
                        if time.monotonic() >= runtime_deadline:
                            primary=PostJobRuntimeTimeout(
                                f"{kind} worker exceeded "
                                f"{_main.POST_JOB_RUNTIME_MAX_SEC:.3f}s; "
                                "recovery remains deferred"
                            )
                            try:
                                stop_child()
                            except Exception as secondary:
                                primary.add_note("Child termination refused: "+type(secondary).__name__)
                            raise primary
                        if not capture_one():
                            time.sleep(0.1)
                    publish_finalize_progress(force=True)
                    if kind == "finalize" and child.returncode == _FINALIZE_TRANSLATION_COOLDOWN_EXIT_CODE:
                        finish_capture()
                        raise PostJobTranslationCooling(_finalize_retry_at(log))
                    if (
                        kind in _LEASE_SPLIT_POST_JOB_KINDS
                        and child.returncode == _SUMMARY_RETRYABLE_EXIT_CODE
                    ):
                        raise PostJobRetryableInputChanged(
                            f"{kind} source changed during inference; "
                            "recovery remains deferred"
                        )
                    if (
                        kind in _LEASE_SPLIT_POST_JOB_KINDS
                        and child.returncode == _SUMMARY_NOT_ELIGIBLE_EXIT_CODE
                    ):
                        refusal = PostJobNoLongerEligible(
                            f"{kind} is no longer deferred for this session"
                        )
                        # The worker's own last line says why it refused.
                        refusal.worker_line = last_worker_line()
                        raise refusal
                    if kind in _LEASE_SPLIT_POST_JOB_KINDS and child.returncode == 3:
                        # post_job_runner uses this outcome for both a durable
                        # purge fence and transient lifecycle-lock contention.
                        # The publication-lease acquisition in the surrounding
                        # exception handler distinguishes them: a real purge
                        # raises SessionPurged and returns without touching the
                        # deleted session, while contention reacquires normally
                        # and must remain deferred for the winning worker/retry.
                        # Treating the latter as a generic worker failure made
                        # two same-session schedulers race a healthy finalize
                        # generation into a permanent failed state.
                        raise PostJobRetryableAuthorityBusy(
                            f"{kind} worker could not acquire session authority; "
                            "recovery remains deferred"
                        )
                    if (
                        kind in {
                            "diarization", "finalize", "archive", "vad_recovery",
                            "minutes", "open_items", "meeting_memory",
                        }
                        and child.returncode
                        == _DIARIZATION_PUBLICATION_CORRUPT_EXIT_CODE
                    ):
                        raise PostJobPreparedPublicationCorrupt(
                            f"{kind} prepared publication is corrupt"
                        )
                    if child.returncode != 0:
                        # Start may cancel the job as poll observes its exit.
                        # Keep an interrupted attempt retryable, while still
                        # accepting a worker that already published successfully.
                        if interrupted():
                            raise interruption()
                        if kind == "summary" and child.returncode == _SUMMARY_EMPTY_RECORDING_EXIT_CODE:
                            raise RuntimeError("empty_recording")
                        raise RuntimeError(f"{kind} worker exited {child.returncode}")
                    finish_capture()
                except BaseException as primary:
                    try:
                        if child.poll() is None:
                            stop_child()
                        finish_capture()
                    except Exception as secondary:
                        primary.add_note("Post-job log capture refused: "+type(secondary).__name__)
                    try:
                        if kind in _LEASE_SPLIT_POST_JOB_KINDS:
                            lease = session_lifecycle.acquire_artifact_producer(session_id)
                            publication_leases.append(lease)
                        if staged_log:
                            _drain_post_job_log(directory, log)
                    except Exception as secondary:
                        primary.add_note("Post-job log persistence refused: "+type(secondary).__name__)
                    raise
                else:
                    if kind in _LEASE_SPLIT_POST_JOB_KINDS:
                        lease = session_lifecycle.acquire_artifact_producer(
                            session_id
                        )
                        publication_leases.append(lease)
                    if staged_log:
                        _drain_post_job_log(directory, log)
                finally:
                    if staged_log and child.stdout is not None:
                        primary = _main.sys.exc_info()[1]
                        try:
                            child.stdout.close()
                        except BaseException as secondary:
                            if primary is None:
                                raise
                            try:
                                primary.add_note("Post-job pipe close refused: " + type(secondary).__name__)
                            except BaseException:
                                pass

        wire_status = None
        retry_later = None
        try:
            self.resource_arbiter.run(resource_job, operation)
        except (
            session_lifecycle.SessionPurged,
            session_lifecycle.SessionWorkBusy,
        ):
            # A durable purge tombstone is terminal for this producer.  Do
            # not rewrite session.json to "failed" after deletion.
            return
        except JobCancelled as cancelled:
            # Keep the durable request deferred. The next poll may report a
            # different candidate, so correct this job's live status here.
            if job_still_deferred():
                if self._capture_blocks_post_jobs(session_id):
                    self._last_blocked_broadcast = (session_id, kind, "recording")
                    self._broadcast_post_job_update(
                        session_id, kind, "blocked", blocked_reason="recording"
                    )
                else:
                    self._back_off_post_job(
                        directory, kind,
                        getattr(cancelled, "cause", None)
                        or "cancelled with no recorded cause")
                    self._broadcast_post_job_update(session_id, kind, "deferred")
            return
        except JobDeferred as exc:
            # Item 20 / D-2 fix: this branch used to be a bare `return` --
            # no state write, no journal entry, no broadcast -- so a job that
            # burned its admission deadline (e.g. the arbiter's own battery
            # refusal, root cause 23c) vanished without a trace and the HUD
            # spinner had no end condition. `post_jobs[kind]` is already
            # "deferred" on disk (unchanged since it was first enqueued --
            # there is nothing to rewrite there), so only the journal entry
            # and the broadcast are new:
            if kind in _LEASE_SPLIT_POST_JOB_KINDS:
                try:
                    publication_leases.append(
                        session_lifecycle.acquire_artifact_producer(session_id)
                    )
                except (
                    session_lifecycle.SessionPurged,
                    session_lifecycle.SessionWorkBusy,
                ):
                    return
            self._back_off_post_job(directory, kind, f"not admitted: {exc}")
            append_event = getattr(_main._RECORDER, "_append_external_event", None)
            if callable(append_event):
                append_event(
                    session_id,
                    "post_job",
                    {"kind": kind, "status": "deferred", "detail": str(exc)},
                )
            # The renderer now accepts and visibly renders "deferred", so the
            # honest terminal outcome is default-on. Keep a rollback switch
            # for a mixed-version package; old renderers safely ignore this
            # additive tick and still retain the earlier queued state.
            if True:
                self._broadcast_post_job_update(
                    session_id,
                    kind,
                    "deferred",
                    detail=str(exc),
                    blocked_reason="admission_timeout",
                )
            return
        except PostJobNoLongerEligible as exc:
            # A concurrent/redundant runner observed complete/disabled state.
            # Its child published no summary artifact; never overwrite that
            # terminal state with complete, failed or deferred here. A job
            # that is still deferred was refused by its own worker: wait
            # instead of respawning it every second.
            if job_still_deferred():
                self._back_off_post_job(
                    directory, kind, getattr(exc, "worker_line", "") or str(exc))
            return
        except PostJobTranslationCooling as exc:
            if job_still_deferred():
                lines = transcript_line_count(directory)
                steady = (
                    exc.retry_at is not None and finalize_input is not None
                    and _finalize_input_stamp(directory) == finalize_input
                )
                if lines == 0:
                    self._broadcast_post_job_update(session_id, kind, "deferred", detail=str(exc))
                elif finalize_draft_lines(initial_state) != lines:
                    # Done with draft: the transcript is on disk and only a
                    # cooled translation retry remains. Report it finished and
                    # keep retrying quietly (durable status stays "deferred").
                    write_attempt_state(
                        directory, kind, "deferred", f"{FINALIZE_DRAFT_PREFIX}{lines}"
                    )
                    self._broadcast_post_job_update(
                        session_id, kind, "complete",
                        detail="draft: some lines are still being translated",
                    )
                    # The write above changed session.json; the retry wait must
                    # describe the state after it or it is cancelled at once.
                    finalize_input = _finalize_input_stamp(directory)
                if steady:
                    return exc.retry_at, finalize_input
            return
        except PostJobRetryableInputChanged as exc:
            # The child proved its snapshotted transcript went stale before
            # publication. Preserve durable eligibility so the scanner can
            # run again against the new exact source.
            if not job_still_deferred():
                # Another producer may have completed/disabled the summary in
                # the short child-exit -> parent-publication handoff. Never
                # roll that terminal state back to deferred.
                return
            state = write_attempt_state(
                directory, kind, "deferred", str(exc)
            )
            self._back_off_post_job(directory, kind, str(exc))
            append_event = getattr(_main._RECORDER, "_append_external_event", None)
            if callable(append_event):
                append_event(
                    session_id,
                    "post_job",
                    {
                        "kind": kind,
                        "status": "deferred",
                        "detail": str(exc),
                        "reason": getattr(exc, "reason", "source_changed"),
                    },
                )
            wire_status = "failed"
            self._broadcast_post_job_update(
                session_id, kind, "failed", detail=str(exc)
            )
        except PostJobRuntimeTimeout as exc:
            # The attempt failed, but the promised work is still retryable.
            # Keep the durable state deferred; report a recognized terminal
            # attempt status so the HUD never remains stuck at "running".
            state = write_attempt_state(directory, kind, "deferred", str(exc))
            append_event = getattr(_main._RECORDER, "_append_external_event", None)
            if callable(append_event):
                append_event(
                    session_id,
                    "post_job",
                    {
                        "kind": kind,
                        "status": "deferred",
                        "detail": str(exc),
                        "reason": "runtime_timeout",
                    },
                )
            wire_status = "failed"
            self._broadcast_post_job_update(session_id, kind, "failed", detail=str(exc))
        except PostJobPreparedPublicationCorrupt as exc:
            state = write_attempt_state(directory, kind, "failed", str(exc))
            append_event = getattr(_main._RECORDER, "_append_external_event", None)
            if callable(append_event):
                append_event(
                    session_id,
                    "post_job",
                    {
                        "kind": kind,
                        "status": "failed",
                        "detail": str(exc),
                        "reason": "prepared_publication_corrupt",
                    },
                )
            self._broadcast_post_job_update(session_id, kind, "failed", detail=str(exc))
        except Exception as exc:
            # A diarization child can be killed after durable generation intent
            # and after any one of the three constant-time canonical renames.
            # Marking that state failed would strand a mixed generation. Keep
            # it deferred so the next child resumes the exact staged output;
            # it must never recompute from partially projected canonical input.
            prepared_diarization = (
                diarization_transaction_prepared() and job_still_deferred()
            )
            prepared_finalize = (
                finalize_transaction_prepared() and job_still_deferred()
            )
            prepared_archive = (
                archive_transaction_prepared() and job_still_deferred()
            )
            prepared_vad_recovery = (
                vad_recovery_transaction_prepared() and job_still_deferred()
            )
            prepared_minutes = (
                minutes_transaction_prepared() and job_still_deferred()
            )
            prepared_open_items = (
                open_items_transaction_prepared() and job_still_deferred()
            )
            prepared_publication = (
                prepared_diarization
                or prepared_finalize
                or prepared_archive
                or prepared_vad_recovery
                or prepared_minutes
                or prepared_open_items
            )
            durable_status = "deferred" if prepared_publication else "failed"
            state = write_attempt_state(
                directory, kind, durable_status, str(exc)
            )
            if kind == "finalize" and prepared_publication:
                # The exact replay stays durable, but a failure that repeats
                # must not be re-run every second ahead of the meeting's other
                # jobs: wait one cooldown, or until the session's inputs change.
                retry_later = time.time() + _main.MT_DURABLE_FAIRNESS_COOLDOWN_SEC
            elif prepared_publication:
                self._back_off_post_job(directory, kind, str(exc))
            append_event = getattr(_main._RECORDER, "_append_external_event", None)
            if callable(append_event):
                append_event(
                    session_id,
                    "post_job",
                    {
                        "kind": kind,
                        "status": durable_status,
                        "detail": str(exc),
                        **(
                            {"reason": "prepared_publication_interrupted"}
                            if prepared_publication
                            else {}
                        ),
                    },
                )
            self._broadcast_post_job_update(session_id, kind, "failed", detail=str(exc))
        else:
            self._clear_post_job_backoff(directory, kind)
            incomplete_summary = (
                kind == "summary" and partial_summary_lines is None
                and rolling_summary_published(directory)
                and not rolling_summary_wiring.published_complete(directory)
            )
            # A minutes/open-items document the runner stamped as a draft is
            # marked partial; the marker is what the one refresh keys on.
            partial_document = (
                kind in PARTIAL_DOCUMENT_KINDS and document_is_partial(directory, kind)
            )
            detail = None
            if partial_summary_lines is not None:
                detail = f"{SUMMARY_PARTIAL_PREFIX}{partial_summary_lines}"
            elif incomplete_summary:
                detail = INCOMPLETE_SUMMARY
            elif partial_document:
                detail = f"{PARTIAL_DOCUMENT_PREFIX}{transcript_line_count(directory)}"
            state = write_attempt_state(directory, kind, "complete", detail)
            if kind == "finalize" and finalize_draft_lines(initial_state) is not None:
                try:
                    JobSchedulerMixin._requeue_diarization_after_late_finalize(
                        directory, finalize_draft_lines(initial_state)
                    )
                except (OSError, _main.SessionPersistenceError) as exc:
                    print(f"[post-jobs] speaker refresh skipped: {exc}", flush=True)
            if kind == "finalize" or partial_summary_lines is not None:
                try:
                    JobSchedulerMixin._requeue_partial_summary(directory)
                except (OSError, _main.SessionPersistenceError) as exc:
                    print(f"[post-jobs] partial summary refresh skipped: {exc}", flush=True)
            if kind in {
                "diarization", "archive", "vad_recovery", "minutes", "open_items",
            }:
                # The child deliberately retains its exact generation intent
                # until this parent makes `complete` durable. Clean only the
                # now-empty transaction under the publication lease; a crash
                # before here leaves restart convergence metadata intact.
                try:
                    import post_job_runner

                    if kind == "diarization":
                        cleanup = post_job_runner.cleanup_completed_diarization_publication
                    elif kind == "archive":
                        cleanup = post_job_runner.cleanup_completed_archive_publication
                    elif kind == "minutes":
                        import minutes

                        cleanup = minutes.cleanup_completed_minutes_publication
                    elif kind == "open_items":
                        import open_items_transaction

                        cleanup = open_items_transaction.cleanup_completed_generation
                    else:
                        import vad_recovery

                        cleanup = vad_recovery.cleanup_completed_vad_publication
                    cleanup(Path(directory))
                except Exception as exc:
                    print(
                        f"[post-jobs] completed {kind} transaction cleanup "
                        f"deferred: {exc}",
                        flush=True,
                    )
            # After the transaction cleanup above (it needs the job still
            # "complete"), so a draft re-queued here never leaves its private
            # generation behind for the refresh to trip over.
            if kind == "finalize" or partial_document:
                try:
                    JobSchedulerMixin._requeue_partial_documents(directory)
                except (OSError, _main.SessionPersistenceError) as exc:
                    print(f"[post-jobs] partial document refresh skipped: {exc}", flush=True)
            append_event = getattr(_main._RECORDER, "_append_external_event", None)
            if callable(append_event):
                append_event(
                    session_id, "post_job", {"kind": kind, "status": "complete"}
                )
            self._broadcast_post_job_update(session_id, kind, "complete")
            # C1c: archive mining runs in the isolated worker, which has no
            # WebSocket clients. Relay only bounded, typed candidate payloads.
            # They remain proposals; confirm_candidate_term is still the sole
            # production-admission path.
            if kind == "archive":
                candidate_path = os.path.join(directory, "archive_term_candidates.json")
                try:
                    if os.path.getsize(candidate_path) > 1024 * 1024:
                        raise ValueError("archive term-candidate artifact is oversized")
                    with open(candidate_path, encoding="utf-8") as source:
                        candidate_artifact = json.load(source)
                    candidates = candidate_artifact.get("candidates")
                    if not isinstance(candidates, list):
                        raise ValueError("archive term-candidate artifact is malformed")
                    for candidate in candidates:
                        if (
                            isinstance(candidate, dict)
                            and candidate.get("type") == "term_candidate"
                        ):
                            self._schedule_broadcast_from_worker(candidate)
                except FileNotFoundError:
                    pass  # MALBIT_TERM_LEARN is off; no candidate work promised
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    print(
                        f"[post-jobs] archive candidate relay skipped: {exc}",
                        flush=True,
                    )
        self._schedule_broadcast_from_worker(
            {
                "type": "session_state",
                "session_id": session_id,
                "state": state["lifecycle_state"],
                "phase": kind,
                "completed": 1,
                "total": 1,
                "detail": state.get("detail"),
                "recoverable": True,
                **{
                    **session_completion_fields(state),
                    # A summary written while finalize is still replaying is
                    # partial: the HUD's "Partial summary" label reads this.
                    **(
                        {"transcript_incomplete": True}
                        if (
                            (kind == "summary" and summary_partial_lines(state) is not None)
                            or (
                                kind in PARTIAL_DOCUMENT_KINDS
                                and document_partial_lines(state, kind) is not None
                            )
                        )
                        and (state.get("post_jobs") or {}).get("finalize") == "deferred"
                        else {}
                    ),
                },
            }
        )
        # F4 §3.3b: post_job_complete carries the actual payload (summary
        # text/structured JSON today; F2 adds minutes' docx_path the same
        # way). Kept as a SEPARATE broadcast from session_state above rather
        # than folded in -- session_state already has other consumers
        # (sessionLifecycle/SessionBrowser) with lifecycle-state semantics
        # that must stay exactly as they are.
        summary_text = summary_json = artifact_path = None
        job_status = wire_status or state["post_jobs"].get(kind, "failed")
        if kind == "summary" and job_status == "complete":
            try:
                with open(
                    os.path.join(directory, "summary.txt"), encoding="utf-8"
                ) as f:
                    summary_text = f.read()
                artifact_path = os.path.join(directory, "summary.txt")
            except OSError:
                summary_text = ""
            try:
                with open(
                    os.path.join(directory, "summary.json"), encoding="utf-8"
                ) as f:
                    summary_json = json.load(f)
            except (OSError, ValueError, json.JSONDecodeError):
                summary_json = None  # v1 output: text only, no structure yet
            if state.get("summary_recovery") is not None:
                from summary_recovery import read_pair
                try:
                    summary_text, summary_json = read_pair(directory, state)
                except (OSError, ValueError):
                    summary_text, summary_json, artifact_path = "", None, None
        elif kind == "minutes" and job_status == "complete":
            # F2 §6.2: minutes.json's own docx_path -- null for a "skipped"
            # (too-short transcript) generation, which still reports
            # post-job "complete" (§8) but produced no artifact.
            try:
                with open(
                    os.path.join(directory, "minutes.json"), encoding="utf-8"
                ) as f:
                    minutes_status = json.load(f)
                if minutes_status.get("status") == "complete":
                    artifact_path = minutes_status.get("docx_path")
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        elif kind == "open_items" and job_status == "complete":
            # Publish only a persistent receipt-bound workbook, never the nominal
            # filename for a successful no-items transaction.
            import open_items_transaction

            try:
                receipt = open_items_transaction.verify_persistent_receipt(Path(directory))
                if receipt.get("outcome") == "complete":
                    artifact_path = os.path.join(directory, "open_items.xlsx")
            except (OSError, ValueError, open_items_transaction.OpenItemsTransactionError):
                pass
        self._schedule_broadcast_from_worker(
            build_post_job_complete_message(
                session_id,
                kind,
                job_status,
                state.get("detail"),
                artifact_path=artifact_path,
                summary_text=summary_text,
                summary_json=summary_json,
            )
        )
        if kind == "summary" and job_status == "complete":
            # Deliver the local summary before copying it to the meeting folder,
            # which can be on slow external storage.
            try:
                import meeting_export

                meeting_export.project_session(directory)
            except Exception:
                pass  # a projection failure must never fail the job
        if retry_later is not None:
            # Stamped last, so this run's own state writes do not cancel the wait.
            return retry_later, _finalize_input_stamp(directory)

    async def _hot_minutes_active(self) -> bool:
        """F2 §5.8g: prune `self._minutes_hot` of expired deadlines and of
        any session whose `session.json` no longer says
        `post_jobs["minutes"] == "deferred"` (already ran, failed, or the
        session vanished), then report whether anything real remains."""
        root = _main._sessions_base()
        now = time.monotonic()
        entries = tuple(self._minutes_hot.items())
        if not entries:
            return False

        def stale_entries():
            stale = []
            for session_id, deadline in entries:
                if now >= deadline:
                    stale.append((session_id, deadline))
                    continue
                try:
                    with open(
                        os.path.join(root, session_id, "session.json"), encoding="utf-8"
                    ) as f:
                        state = json.load(f)
                except (OSError, ValueError, json.JSONDecodeError):
                    stale.append((session_id, deadline))
                    continue
                if state.get("post_jobs", {}).get("minutes") != "deferred":
                    stale.append((session_id, deadline))
            return stale

        for session_id, deadline in await asyncio.to_thread(stale_entries):
            # Stop may rearm this session while its old disk read waits.
            if self._minutes_hot.get(session_id) == deadline:
                self._minutes_hot.pop(session_id, None)
        return bool(self._minutes_hot)

    def _persist_post_job_cursor(self, directory: str, kind: str) -> None:
        cursor = (os.path.basename(directory), kind)
        # Retire the attempted identity from the durable service queue. If it
        # remains deferred, the next discovery inserts it at the tail; newer
        # lexically-earlier sessions therefore cannot perpetually overtake an
        # older waiter. A crash before this commit may repeat one idempotent
        # attempt, but never skips the older waiter.
        try:
            os.makedirs(os.path.dirname(self._post_job_schedule_path()), exist_ok=True)
            conn = sqlite3.connect(
                self._post_job_schedule_path(), timeout=0.05, isolation_level=None
            )
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS jobs ("
                    "seq INTEGER PRIMARY KEY AUTOINCREMENT,"
                    "session_id TEXT NOT NULL,kind TEXT NOT NULL,"
                    "UNIQUE(session_id,kind))"
                )
                conn.execute("DELETE FROM jobs WHERE session_id=? AND kind=?", cursor)
                conn.execute("COMMIT")
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        except (OSError, sqlite3.Error) as exc:
            print(
                f"[post-jobs] durable service queue update unavailable: "
                f"{type(exc).__name__}",
                flush=True,
            )

    def _rotate_post_job_candidates(
        self,
        candidates: list[tuple[str, str]],
    ) -> list[tuple[str, str]]:
        epoch = getattr(candidates, "epoch", None)
        epoch_complete = bool(getattr(candidates, "complete", False))
        if not candidates and not (epoch and epoch_complete):
            return []
        raw = {}
        for directory, kind in candidates:
            raw[(os.path.basename(directory), kind)] = (directory, kind)
        path = self._post_job_schedule_path()
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            conn = sqlite3.connect(path, timeout=0.05, isolation_level=None)
            try:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS jobs ("
                    "seq INTEGER PRIMARY KEY AUTOINCREMENT,"
                    "session_id TEXT NOT NULL,kind TEXT NOT NULL,"
                    "seen_epoch TEXT,"
                    "UNIQUE(session_id,kind))"
                )
                columns = {
                    str(row[1]) for row in conn.execute("PRAGMA table_info(jobs)")
                }
                if "seen_epoch" not in columns:
                    conn.execute("ALTER TABLE jobs ADD COLUMN seen_epoch TEXT")
                identity_to_candidate = {}
                by_session = collections.OrderedDict()
                for identity, candidate in raw.items():
                    by_session.setdefault(identity[0], []).append((identity, candidate))
                # One short producer lease and transaction per session keeps
                # descriptor use constant. Commit happens while the lease is
                # still held, so a purge can neither overtake publication nor
                # accept a stale pre-purge discovery snapshot.
                for session_id, session_candidates in by_session.items():
                    try:
                        lease = session_lifecycle.acquire_artifact_producer(
                            session_id, timeout=0.01
                        )
                    except (
                        session_lifecycle.SessionPurged,
                        session_lifecycle.SessionWorkBusy,
                    ):
                        continue
                    with lease:
                        conn.execute("BEGIN IMMEDIATE")
                        try:
                            for identity, candidate in session_candidates:
                                if epoch:
                                    conn.execute(
                                        "INSERT INTO jobs(session_id,kind,seen_epoch) "
                                        "VALUES(?,?,?) ON CONFLICT(session_id,kind) "
                                        "DO UPDATE SET seen_epoch=excluded.seen_epoch",
                                        (identity[0], identity[1], epoch),
                                    )
                                else:
                                    conn.execute(
                                        "INSERT OR IGNORE INTO jobs(session_id,kind) "
                                        "VALUES(?,?)",
                                        identity,
                                    )
                                identity_to_candidate[identity] = candidate
                            conn.execute("COMMIT")
                        except BaseException:
                            with contextlib.suppress(sqlite3.Error):
                                conn.execute("ROLLBACK")
                            raise
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if epoch and epoch_complete:
                        conn.execute(
                            "DELETE FROM jobs WHERE seen_epoch IS NULL "
                            "OR seen_epoch<>?",
                            (epoch,),
                        )
                    elif not epoch:
                        if identity_to_candidate:
                            conn.execute(
                                "CREATE TEMP TABLE IF NOT EXISTS current_jobs ("
                                "session_id TEXT NOT NULL,kind TEXT NOT NULL,"
                                "UNIQUE(session_id,kind))"
                            )
                            conn.execute("DELETE FROM current_jobs")
                            conn.executemany(
                                "INSERT INTO current_jobs(session_id,kind) VALUES(?,?)",
                                identity_to_candidate,
                            )
                            conn.execute(
                                "DELETE FROM jobs WHERE NOT EXISTS ("
                                "SELECT 1 FROM current_jobs "
                                "WHERE current_jobs.session_id=jobs.session_id "
                                "AND current_jobs.kind=jobs.kind)"
                            )
                        else:
                            conn.execute("DELETE FROM jobs")
                    ordered = list(
                        conn.execute("SELECT session_id,kind FROM jobs ORDER BY seq")
                    )
                    conn.execute("COMMIT")
                except BaseException:
                    with contextlib.suppress(sqlite3.Error):
                        conn.execute("ROLLBACK")
                    raise
            except BaseException as exc:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise PostJobScanOverflow(
                    f"post-job durable service queue unavailable: {type(exc).__name__}"
                ) from exc
            finally:
                conn.close()
        except OSError as exc:
            raise PostJobScanOverflow(
                f"post-job durable service queue unavailable: {type(exc).__name__}"
            ) from exc
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return [
            identity_to_candidate[(str(row[0]), str(row[1]))]
            for row in ordered
            if (str(row[0]), str(row[1])) in identity_to_candidate
        ]

    @staticmethod
    def _post_job_schedule_path() -> str:
        return os.path.join(_main._sessions_base(), ".post_job_schedule.sqlite3")

    async def _wait_for_startup_model_lane(self) -> None:
        """Keep archive workers off the cold-start model critical path.

        ``start()`` creates the post-job heartbeat as soon as the listener is
        live, before crash recovery has created ``_load_task``.  Previously
        that heartbeat could discover old minutes/summary work immediately and
        start a separate Ollama client while live translation was loading the
        same model.  On a single-slot Ollama runtime those requests repeatedly
        cancel/reconfigure one another (post jobs use a 32k context, live MT a
        2k/4k context), turning recovery into load thrash and making the final
        Ready state cold again.

        Constructor-only tests and embedders have no startup-recovery task and
        retain the historical immediate behavior.  Production waits for the
        one tracked model-startup task to settle; cancellation still propagates
        normally during shutdown.
        """
        while True:
            load_task = getattr(self, "_load_task", None)
            if load_task is not None:
                try:
                    await asyncio.shield(load_task)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    # Local finalize work may still be useful after a failed
                    # model load. Per-kind health gating below keeps model-
                    # dependent archive work deferred.
                    pass
                return
            recovery_task = getattr(self, "_startup_recovery_task", None)
            if recovery_task is None:
                return
            if recovery_task.done():
                # A failed recovery never created a model task. Leave the
                # background loop alive, but do not invent model readiness.
                return
            await asyncio.sleep(0.05)

    async def _post_job_loop(self):
        await self._wait_for_startup_model_lane()
        startup_lane_settled_at = time.monotonic()
        startup_recoveries: set[str] = set()
        startup_summary_attempted = False
        prioritized_session = None
        prioritized_kinds: set[str] = set()
        finalize_waits = {}
        held_back: list[str] = []
        last_wait_reason = None
        # CPU-lane jobs (diarization) running in the background: (directory, kind).
        cpu_inflight: set = set()
        cpu_tasks: set = set()

        async def run_cpu_lane(directory, kind):
            try:
                await asyncio.to_thread(self._run_post_job, directory, kind)
                await asyncio.to_thread(self._persist_post_job_cursor, directory, kind)
            except Exception as exc:
                print(f"[post-jobs] {kind} failed: {type(exc).__name__}", flush=True)
            finally:
                cpu_inflight.discard((directory, kind))
                self._post_job_wakeup.set()

        while not self._shutting_down:
            # Consume wakeups before taking the batch's discovery snapshot.
            self._post_job_wakeup.clear()
            startup_grace_remaining = (
                _main.POST_JOB_STARTUP_GRACE_SEC
                - (time.monotonic() - startup_lane_settled_at)
            )
            recovery_only = (
                getattr(self, "_startup_recovery_task", None) is not None
                and self._last_stop_monotonic == float("-inf")
                and startup_grace_remaining > 0
            )
            # END_OF_MEETING_UX §2.2 emission point 2: deferred candidates are
            # looked up regardless of eligibility (not only when `kinds` is
            # non-empty) purely so an ineligible poll can report WHY it's
            # waiting instead of going silent. This is a real, deliberate
            # extra directory scan every ineligible poll; the wrap-up
            # overlay's honesty about battery/thermal/recording stalls
            # (§2.1) depends on it.
            #
            # Item 19 / D-1 (17 Aug audit) fix. `_deferred_post_jobs` already
            # excludes any candidate whose hard dependency is itself still
            # deferred; `kinds` further narrows to what is currently
            # eligible. What is new here is running EVERY such runnable
            # candidate this tick, not just the first: a kind like `finalize`
            # can be independently-eligible and dependency-trivial (it has no
            # dependencies of its own) on EVERY poll for as long as it stays
            # stuck -- e.g. behind a never-completing utterance, exactly the
            # 17 Aug fault -- so it would keep winning "first eligible
            # candidate" forever and a picker that only ever tries one
            # candidate per tick would starve every independent kind behind
            # it (open_items depends on nothing) for just as long. Attempting
            # the whole runnable set this tick means a stuck top-preference
            # job costs this tick's own admission attempt and nothing more --
            # it can no longer hide an independent, currently-eligible kind
            # behind it. Preference order (finalize > diarization > summary >
            # minutes > open_items -- see POST_JOB_ORDER and
            # _deferred_post_jobs' own docstring/comments) still governs the
            # ORDER jobs are attempted in; it is no longer a wall that stops
            # the scan.
            try:
                discover = (
                    lambda: self._deferred_post_jobs(startup_recoveries=startup_recoveries)
                ) if recovery_only else self._deferred_post_jobs
                priority = getattr(self, "_summary_after_stop", None)
                # The meeting the user stopped last goes first until the next
                # Stop; older sessions' leftovers only fill the gaps.
                stopped_session = getattr(self, "_last_stopped_session", None)
                if priority != prioritized_session:
                    prioritized_session = priority
                    prioritized_kinds.clear()
                if (recovery_only
                        or time.monotonic() - self._last_stop_monotonic >= EAGER_WINDOW_SEC):
                    priority = None

                windows_startup = recovery_only and sys.platform == "win32"

                def discover_and_rotate():
                    batch = discover()
                    # Windows picks its startup summaries below, newest first.
                    if windows_startup or (recovery_only and startup_summary_attempted):
                        batch[:] = [candidate for candidate in batch if candidate[1] != "summary"]
                    # The bounded history scan may not see the new meeting.
                    # Read its summary and prerequisites from one exact state.
                    summary_work = self._discover_ready_summary_work(priority) if priority else None
                    if summary_work is not None and summary_work not in batch:
                        batch.append(summary_work)
                    if stopped_session and not recovery_only:
                        for candidate in self._discover_session_post_jobs(stopped_session):
                            if candidate not in batch:
                                batch.append(candidate)
                    ordered = self._rotate_post_job_candidates(batch)
                    now = time.time()
                    for directory, (due, stamp) in list(finalize_waits.items()):
                        if due <= now or _finalize_input_stamp(directory) != stamp:
                            finalize_waits.pop(directory)
                    # The whole-recording re-decode is a quality upgrade: it
                    # runs last, never while this meeting's notes are owed (it
                    # would hold the single model slot for minutes).
                    owed = {directory for directory, kind in ordered
                            if kind == "full_retranscribe" and self._notes_outstanding(directory)}

                    def due(candidate):
                        return ((candidate[1] != "finalize" or candidate[0] not in finalize_waits)
                                and candidate not in cpu_inflight
                                and not (candidate[1] == "full_retranscribe" and candidate[0] in owed)
                                and not self._post_job_backed_off(*candidate))

                    ready = [candidate for candidate in ordered if due(candidate)]
                    # Unfinished transcripts are done: one owed summary at a
                    # time, newest meeting first, so older ones follow it. None
                    # starts while a meeting is being recorded.
                    if windows_startup and not ready and not self._recording_or_starting():
                        ready = [c for c in self._owed_summary_steps() if due(c)][:1]
                    held_back[:] = [f"{os.path.basename(d)[:8]}:{k}" for d, k in ordered
                                    if (d, k) not in ready][:6]
                    return ready, summary_work

                candidates, summary_work = await asyncio.to_thread(discover_and_rotate)
            except PostJobScanOverflow as exc:
                # Explicit fail-closed signal rather than silently ignoring
                # directories beyond a prefix forever.
                print(f"[post-jobs] recovery scan fenced: {exc}", flush=True)
                self.health_detail = str(exc)
                candidates = []
                summary_work = None
            # Discovery may wait on archive locks in its worker. Read the
            # current capture/resource state after that await, before admission.
            hot_minutes = await self._hot_minutes_active()
            snapshot = self.resource_snapshot
            # F4 (2026-08-03): the eager window -- see post_job_eligible_kinds
            # and EAGER_WINDOW_SEC. Every kind is admitted whenever no capture
            # is running; the window only orders the stopped meeting first.
            eager_active = (
                time.monotonic() - self._last_stop_monotonic < EAGER_WINDOW_SEC
            )
            kinds = post_job_eligible_kinds(snapshot, False, eager_active, hot_minutes)
            if getattr(self, "_startup_recovery_task", None) is not None and (
                getattr(self, "health", {}).get("mt") != "ready"
                or getattr(self, "health", {}).get("ollama") != "up"
            ):
                # Finalize seals already-produced local artifacts and is safe
                # without a model. Every other kind may invoke the shared
                # Ollama runtime (directly or through a dependency), so keep it
                # durable instead of hammering a backend startup already known
                # to be degraded/down.
                kinds = frozenset(kinds).intersection({"finalize"})
            live_blocked = [c for c in candidates
                            if self._capture_blocks_post_jobs(os.path.basename(c[0]))]
            runnable = [c for c in candidates if c[1] in kinds and c not in live_blocked]
            recording = bool(live_blocked) and len(live_blocked) == len(candidates)
            health = getattr(self, "health", {}) or {}
            wait_reason = post_job_wait_reason(
                candidates=candidates, runnable=runnable, recording=recording,
                recovery_left=startup_grace_remaining if recovery_only else None,
                health=("mt=%s, ollama=%s" % (health.get("mt"), health.get("ollama"))
                        if getattr(self, "_startup_recovery_task", None) is not None
                        and (health.get("mt") != "ready" or health.get("ollama") != "up")
                        and any(c[1] not in kinds for c in candidates) else ""),
                held_back=held_back,
            )
            if wait_reason != last_wait_reason:
                last_wait_reason = wait_reason
                print(f"[post-jobs] {'waiting: ' + wait_reason if wait_reason else 'running deferred work'}", flush=True)
            if runnable:
                # A ready summary reads sealed transcript lines without
                # waiting for speaker labeling. Swap only jobs for that same
                # meeting so other meetings retain their service positions.
                summary_positions = {
                    directory: index for index, (directory, kind) in enumerate(runnable)
                    if kind == "summary"
                }
                for index, (directory, kind) in enumerate(runnable):
                    if kind == "diarization" and summary_positions.get(directory, -1) > index:
                        summary_index = summary_positions[directory]
                        runnable[index], runnable[summary_index] = runnable[summary_index], runnable[index]
                # Give each step on this meeting's summary path one early
                # turn. Retries return to the durable service order.
                runnable = documents_before_slow_prerequisites(runnable)
                parked = False
                # Stable: order inside every meeting is untouched. The meeting
                # just stopped leads; other meetings' regenerations go behind
                # all first-time work.
                runnable.sort(
                    key=lambda candidate: (
                        os.path.basename(candidate[0]) != stopped_session,
                        os.path.basename(candidate[0]) != stopped_session
                        and is_document_refresh(*candidate),
                    )
                )
                if stopped_session and not recovery_only and await asyncio.to_thread(
                    self._stopped_meeting_documents_pending, stopped_session
                ):
                    # Its notes come first even when no step of them can
                    # start this poll (archive waiting, cooling, backoff).
                    held = [candidate for candidate in runnable
                            if os.path.basename(candidate[0]) != stopped_session]
                    parked = bool(held)
                    runnable = [candidate for candidate in runnable
                                if os.path.basename(candidate[0]) == stopped_session]
                priority_session = (
                    priority if eager_active and priority == getattr(self, "_summary_after_stop", None) else None
                )
                if priority_session is not None:
                    runnable.sort(key=lambda candidate: not (
                        os.path.basename(candidate[0]) == priority_session
                        and candidate[1] not in prioritized_kinds
                        and (candidate[1] == "summary" or candidate == summary_work)
                    ))
                self._last_blocked_broadcast = None
                pass_limit = max(1, _main.POST_JOB_PASS_MAX_JOBS)
                for directory, kind in runnable[:pass_limit]:
                    # Capture can invalidate eligibility. A new seal or
                    # finalized transcript can change which job should run
                    # first. Refresh the batch before dispatching more work.
                    if self._post_job_wakeup.is_set():
                        break
                    if os.path.basename(directory) == priority_session:
                        prioritized_kinds.add(kind)
                        if kind == "summary":
                            self._summary_after_stop = None
                    if recovery_only:
                        # Replay can clear pending counts before final artifact
                        # publication. Keep that recording eligible for retry.
                        startup_recoveries.add(directory)
                        if kind == "summary":
                            startup_summary_attempted = True
                    if kind in CPU_LANE_POST_JOB_KINDS:
                        # One CPU job at a time (the arbiter's lane); the
                        # next GPU-class job starts without waiting for it.
                        if not any(k in CPU_LANE_POST_JOB_KINDS for _d, k in cpu_inflight):
                            cpu_inflight.add((directory, kind))
                            task = asyncio.create_task(run_cpu_lane(directory, kind))
                            cpu_tasks.add(task)
                            task.add_done_callback(cpu_tasks.discard)
                        continue
                    if sys.platform == "win32":
                        await self._release_translation_model()
                    cooldown = await asyncio.to_thread(self._run_post_job, directory, kind)
                    if cooldown is not None:
                        finalize_waits[directory] = cooldown
                    await asyncio.to_thread(
                        self._persist_post_job_cursor, directory, kind
                    )
                    if recovery_only and kind == "summary":
                        break
                    if stopped_session and os.path.basename(directory) == stopped_session:
                        # Finishing a step can make the next one ready.
                        # Rediscover so it runs before any older session's job.
                        self._post_job_wakeup.set()
                        break
                    if kind == "summary":
                        # A resolved summary makes this meeting's minutes and
                        # open items ready; rediscover now so they run ahead
                        # of the finalize/diarization already queued here.
                        self._post_job_wakeup.set()
                        break
                    if (
                        priority_session is not None
                        and (directory, kind) == summary_work
                        and kind != "summary"
                        and not self._post_job_wakeup.is_set()
                    ):
                        next_step = await asyncio.to_thread(self._discover_ready_summary_work, priority_session)
                        if next_step and next_step[1] in kinds and next_step[1] not in prioritized_kinds:
                            self._post_job_wakeup.set()
                            break
                ran = bool(runnable) or not parked
            elif candidates:
                # Nothing eligible to run this poll, but something IS
                # deferred and dependency-satisfied -- report why the front
                # of the preference order is stalled (same reporting shape
                # as before the fix; only the selection above changed).
                blocked_reason = "recording" if recording else None
                directory, kind = candidates[0]
                key = (os.path.basename(directory), kind, blocked_reason)
                if self._last_blocked_broadcast != key:
                    self._last_blocked_broadcast = key
                    self._broadcast_post_job_update(
                        key[0], kind, "blocked", blocked_reason=blocked_reason
                    )
                ran = False
            else:
                self._last_blocked_broadcast = None
                ran = False
            # F4 §3.2e: a fresh Stop sets this event so the summary/finalize
            # pair starts within seconds, not on the next up-to-15s poll.
            # Draining quickly after a successful run (1.0 s) rather than
            # waiting a full idle_sleep matters when several kinds are
            # deferred at once (e.g. finalize then summary back to back).
            idle_sleep = 5.0 if eager_active else 15.0
            if recovery_only:
                idle_sleep = min(idle_sleep, startup_grace_remaining)
            timeout = 1.0 if ran else idle_sleep
            if finalize_waits:
                earliest = min(due for due, _stamp in finalize_waits.values())
                timeout = min(timeout, max(0.001, earliest - time.time()))
            backed_off_until = self._post_job_next_attempt()
            if backed_off_until is not None:
                timeout = min(timeout, max(0.05, backed_off_until - time.monotonic()))
            try:
                await asyncio.wait_for(
                    self._post_job_wakeup.wait(), timeout=timeout
                )
            except asyncio.TimeoutError:
                pass

    @staticmethod
    def _deferred_paths(session_id: str):
        directory = os.path.join(_main._sessions_base(), session_id)
        return (
            directory,
            os.path.join(directory, "deferred_jobs.jsonl"),
            os.path.join(directory, "deferred_jobs.done.jsonl"),
        )

    def retire_session_artifact_work(self, session_id: str) -> None:
        """Drop every volatile scheduler identity after durable tombstone.

        Durable SQLite cleanup belongs exclusively to session_purge's exact
        approved plan. This method removes only RAM copies, including
        plaintext pending-final/open-items payloads.
        """
        arbiter = getattr(self, "resource_arbiter", None)
        cancel_session = getattr(arbiter, "cancel_session", None)
        if callable(cancel_session):
            cancel_session(session_id)
        gates = getattr(self, "_post_job_gates", None)
        if gates:
            for gate in [g for g in gates if os.path.basename(g[0]) == session_id]:
                gates.pop(gate, None)
        if hasattr(self, "_mt_backlog_lock"):
            self._ensure_mt_backlog_tracking()
            with self._mt_backlog_lock:
                self.mt_backlog = collections.deque(
                    job
                    for job in self.mt_backlog
                    if self._mt_backlog_key(job) is None
                    or self._mt_backlog_key(job)[0] != session_id
                )
                for attribute in (
                    "_mt_backlog_queued_keys",
                    "_mt_backlog_inflight_keys",
                    "_mt_backlog_durable_keys",
                    "_mt_backlog_terminal_keys",
                    "_mt_backlog_translation_pending_keys",
                    "_mt_backlog_completion_pending_keys",
                ):
                    values = getattr(self, attribute, set())
                    setattr(
                        self, attribute, {key for key in values if key[0] != session_id}
                    )
                incidents = getattr(self, "_mt_backlog_incident_sessions", None)
                if isinstance(incidents, set):
                    incidents.discard(session_id)
                self._mt_backlog_mutation_generation += 1
        if hasattr(self, "_durable_mt_lock"):
            with self._durable_mt_lock:
                self._durable_mt_claimed = {
                    key
                    for key in getattr(self, "_durable_mt_claimed", set())
                    if key[0] != session_id
                }
                self._durable_mt_hot = {
                    key: value
                    for key, value in getattr(self, "_durable_mt_hot", {}).items()
                    if key[0] != session_id
                }
        rows = getattr(self, "_pending_final_runtime_rows", None)
        if isinstance(rows, dict):
            for directory in list(rows):
                values = rows.get(directory)
                if os.path.basename(directory) == session_id or (
                    isinstance(values, dict)
                    and any(
                        isinstance(row, dict) and row.get("session_id") == session_id
                        for row in values.values()
                    )
                ):
                    rows.pop(directory, None)
        for attribute in ("_pending_final_runtime_mt", "_pending_final_runtime_proofs"):
            values = getattr(self, attribute, None)
            if isinstance(values, dict):
                for key, row in list(values.items()):
                    if isinstance(row, dict) and row.get("session_id") == session_id:
                        values.pop(key, None)
        oi_lock = getattr(self, "_oi_lock", None)
        if oi_lock is not None:
            with oi_lock:
                window = getattr(self, "_oi_window", None)
                if window is not None:
                    self._oi_window = collections.deque(
                        (
                            row
                            for row in window
                            if not isinstance(row, dict)
                            or row.get("session_id") != session_id
                        ),
                        maxlen=getattr(window, "maxlen", None),
                    )
                drops = getattr(self, "_oi_validation_drops", None)
                if isinstance(drops, dict):
                    drops.pop(session_id, None)
        getattr(self, "_minutes_hot", {}).pop(session_id, None)

    @staticmethod
    def _mt_backlog_key(job: dict, *, session_hint: str | None = None):
        """Return the only valid recovery identity: ``(session, job)``.

        Old rows did not always carry ``job_id``.  They can be upgraded only
        when their session and utterance id are both unambiguous; a
        sessionless uid is not globally unique and must never participate in
        deduplication or completion accounting.
        """
        if not isinstance(job, dict):
            return None
        session_id = job.get("session_id") or session_hint
        if not isinstance(session_id, str) or not session_id:
            return None
        job_id = job.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            legacy_id = job.get("id")
            direction = job.get("direction", "")
            if (
                legacy_id is None
                or isinstance(legacy_id, bool)
                or not isinstance(direction, str)
            ):
                return None
            job_id = f"{session_id}:{legacy_id}:{direction}"
            job["job_id"] = job_id
        job["session_id"] = session_id
        return session_id, job_id

    def _ensure_mt_backlog_tracking(self) -> None:
        """Lazily upgrade lightweight test/batch servers to the queue contract."""
        if not hasattr(self, "_mt_backlog_queued_keys"):
            self._mt_backlog_queued_keys = set()
        if not hasattr(self, "_mt_backlog_inflight_keys"):
            self._mt_backlog_inflight_keys = set()
        if not hasattr(self, "_mt_backlog_translation_pending_keys"):
            self._mt_backlog_translation_pending_keys = set()
        if not hasattr(self, "_mt_backlog_completion_pending_keys"):
            self._mt_backlog_completion_pending_keys = set()
        if not hasattr(self, "_mt_backlog_durable_keys"):
            self._mt_backlog_durable_keys = set()
        if not hasattr(self, "_mt_backlog_terminal_keys"):
            self._mt_backlog_terminal_keys = set()
        if not hasattr(self, "_mt_backlog_terminal_order"):
            cap = max(1, int(getattr(_main, "MT_BACKLOG_TERMINAL_CACHE_MAX", 4096)))
            retained = list(self._mt_backlog_terminal_keys)[-cap:]
            self._mt_backlog_terminal_keys = set(retained)
            self._mt_backlog_terminal_order = collections.deque(retained)
        if not hasattr(self, "_mt_backlog_mutation_generation"):
            self._mt_backlog_mutation_generation = 0
        if not hasattr(self, "_mt_backlog_persist_generation"):
            self._mt_backlog_persist_generation = 0
        if not hasattr(self, "_mt_backlog_rescan_required"):
            self._mt_backlog_rescan_required = True
        if not hasattr(self, "_mt_backlog_fifo_fenced"):
            # Lightweight/recovered servers must fail closed until a scan
            # proves that no older durable row exists.
            self._mt_backlog_fifo_fenced = True
        if not hasattr(self, "_mt_backlog_last_scan_monotonic"):
            self._mt_backlog_last_scan_monotonic = 0.0
        if not hasattr(self, "_mt_backlog_admission_lock"):
            import threading

            self._mt_backlog_admission_lock = threading.Lock()
        if not hasattr(self, "_durable_mt_lock"):
            import threading

            self._durable_mt_lock = threading.RLock()
        if not hasattr(self, "_mt_backlog_discovery_lock"):
            import threading

            self._mt_backlog_discovery_lock = threading.Lock()
        if not hasattr(self, "_mt_backlog_discovery_state"):
            self._mt_backlog_discovery_state = None
        for queued in getattr(self, "mt_backlog", ()):
            key = JobSchedulerMixin._mt_backlog_key(queued)
            if key is not None:
                self._mt_backlog_queued_keys.add(key)

    def _close_mt_backlog_discovery(self) -> None:
        """Release a retained bounded-discovery cursor during shutdown.

        Discovery deliberately keeps ``scandir`` open between tiny passes so
        root-prefix churn cannot starve later sessions. That descriptor is
        process-local cache state, not durable authority, and must not outlive
        the server that owns it.
        """
        lock = getattr(self, "_mt_backlog_discovery_lock", None)
        if lock is None:
            return
        with lock:
            state = getattr(self, "_mt_backlog_discovery_state", None)
            if state is not None:
                iterator = state.get("iterator")
                if iterator is not None:
                    with contextlib.suppress(OSError):
                        iterator.close()
                        finalizer = state.get("close")
                        if finalizer is not None:
                            finalizer.detach()
            self._mt_backlog_discovery_state = None

    def _remember_mt_terminal_locked(self, key: tuple[str, str]) -> bool:
        """Remember a completion in a finite process-local LRU-like window.

        The caller owns ``_mt_backlog_lock``.  Durable completion journals and
        the SQLite index remain authority after an old key is evicted, so this
        cache can be bounded without forgetting work or acknowledging work
        that was never committed.
        """
        self._ensure_mt_backlog_tracking()
        if key in self._mt_backlog_terminal_keys:
            return False
        self._mt_backlog_terminal_keys.add(key)
        self._mt_backlog_terminal_order.append(key)
        cap = max(1, _main.MT_BACKLOG_TERMINAL_CACHE_MAX)
        while len(self._mt_backlog_terminal_order) > cap:
            expired = self._mt_backlog_terminal_order.popleft()
            self._mt_backlog_terminal_keys.discard(expired)
        return True

    def _indexed_mt_key_state(self, key: tuple[str, str]) -> str | None:
        """Return an exact indexed state without mirroring the backlog in RAM.

        Positive terminal membership is authoritative because every new
        completion writer publishes ``done_jobs`` under the global recovery
        fence. ``None`` only means the rebuildable index cannot yet answer;
        callers must scan or fail closed before admitting mutable work.
        """
        index_path = os.path.join(_main._sessions_base(), ".mt_backlog_scan.v2.sqlite3")
        if not os.path.isfile(index_path):
            return None
        try:
            conn = sqlite3.connect(index_path, timeout=0.0)
            try:
                tables = {
                    str(row[0])
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' "
                        "AND name IN ('done_jobs','pending_jobs')"
                    )
                }
                if "done_jobs" not in tables:
                    return None
                done = conn.execute(
                    "SELECT completion_contract,outcome,result_bundle_sha256,"
                    "manifest_sha256 FROM done_jobs WHERE session_id=? "
                    "AND job_id=?",
                    key,
                ).fetchone()
                if "pending_jobs" not in tables:
                    return None
                pending = conn.execute(
                    "SELECT unresolved,completion_contract,source_text,direction "
                    "FROM pending_jobs "
                    "WHERE session_id=? AND job_id=?",
                    key,
                ).fetchone()
                terminal = False
                if done is not None and pending is not None:
                    directory, _, _ = self._deferred_paths(key[0])
                    terminal = _main.session_recovery._deferred_mt_completion_is_valid(
                        directory,
                        {
                            "session_id": key[0],
                            "job_id": key[1],
                            "completion_contract": pending[1],
                            "text": pending[2],
                            "direction": pending[3],
                        },
                        {
                            "job_id": key[1],
                            "completion_contract": done[0],
                            "outcome": done[1],
                            "result_bundle_sha256": done[2],
                            "manifest_sha256": done[3],
                        },
                    )
                reopen_pending = False
                if terminal:
                    state = "terminal"
                elif pending is not None and int(pending[0]) == 1:
                    state = "pending"
                elif pending is not None:
                    # Only a corresponding done row may retire an indexed
                    # admission. An invalid v1 proof or orphaned unresolved=0
                    # bit is not authority. Re-open it only after the physical
                    # journal-generation checks below prove this index row is
                    # still bound to the exact files it came from.
                    state = "pending"
                    reopen_pending = True
                else:
                    state = "absent"
                # A rebuildable index is authoritative only while it is bound
                # to the same physical journals it scanned. Inode replacement,
                # truncation, or disappearance invalidates both pending and
                # done membership; otherwise an evicted hot tombstone can
                # suppress a genuinely new row after journal rotation (ABA).
                _, pending_path, done_path = self._deferred_paths(key[0])
                for journal_path in (pending_path, done_path):
                    meta = conn.execute(
                        "SELECT inode,offset,mtime_ns,ctime_ns FROM scan_meta "
                        "WHERE path=?",
                        (journal_path,),
                    ).fetchone()
                    if meta is None:
                        return None
                    try:
                        current = os.stat(journal_path, follow_symlinks=False)
                    except FileNotFoundError:
                        if int(meta[0]) == 0 and int(meta[1]) == 0:
                            continue
                        return None
                    if (
                        not stat.S_ISREG(current.st_mode)
                        or current.st_nlink != 1
                        or int(current.st_ino) != int(meta[0])
                        or int(current.st_size) < int(meta[1])
                        # Same-inode copy-truncate/regrowth can recreate the
                        # old length while replacing every logical row. At an
                        # exact indexed endpoint, nanosecond metadata is an
                        # additional generation fence. Legitimate append is
                        # handled below by its strictly larger size.
                        or (
                            int(current.st_size) == int(meta[1])
                            and (
                                int(current.st_mtime_ns) != int(meta[2])
                                or int(current.st_ctime_ns) != int(meta[3])
                            )
                        )
                        # Pending/absence decisions are exact only at the
                        # indexed endpoint. A later done append can otherwise
                        # make stale `pending` replay translated work twice;
                        # a later pending append can make stale `absent`
                        # authorize a duplicate physical admission.
                        or (
                            state != "terminal" and int(current.st_size) != int(meta[1])
                        )
                    ):
                        return None
                if reopen_pending:
                    conn.execute(
                        "UPDATE pending_jobs SET unresolved=1 "
                        "WHERE session_id=? AND job_id=?",
                        key,
                    )
                    conn.commit()
                return state
            finally:
                conn.close()
        except sqlite3.Error:
            return None

    def _refresh_mt_key_state(self, key: tuple[str, str]) -> str:
        """Resolve one key with bounded indexing; uncertainty stays closed."""
        directory, _, _ = self._deferred_paths(key[0])
        try:
            # The final membership read always runs under the same writer
            # transaction as admission/completion. If the index is stale,
            # rebuild it once outside those locks, then revalidate rather than
            # converting an unproven None into an `absent` authorization.
            for attempt in range(2):
                with _main.session_recovery.admitted_mt_ownership_fence(directory):
                    state = JobSchedulerMixin._indexed_mt_key_state(self, key)
                if state is not None:
                    return state
                if attempt == 0:
                    scan = JobSchedulerMixin._scan_persisted_mt_backlog(self)
                    if not scan.get("scan_complete"):
                        break
        except (OSError, sqlite3.Error, _main.SessionPersistenceError):
            pass
        return "unknown"

    def _scan_persisted_mt_backlog(
        self, *, excluded_admitted_keys=None, terminal_probe_key=None
    ) -> dict:
        self._ensure_mt_backlog_tracking()
        # Recovery refills and live claims both write the same index. Take the
        # existing lock before opening SQLite, including for background scans.
        with self._durable_mt_lock:
            return self._scan_persisted_mt_backlog_locked(
                excluded_admitted_keys=excluded_admitted_keys,
                terminal_probe_key=terminal_probe_key,
            )

    def _scan_persisted_mt_backlog_locked(
        self, *, excluded_admitted_keys=None, terminal_probe_key=None
    ) -> dict:
        """Index one fair, finite snapshot of the durable MT journals.

        An epoch freezes each journal endpoint under the same cross-process
        fence used by admission/completion writers. Sessions are then visited
        round-robin with a small quantum and a durable cursor. Later appends go
        to the next epoch, so a continuously active lexically-first session can
        neither extend this epoch forever nor starve an older session.

        SQLite stores unresolved membership directly. Candidate selection uses
        an index whose leading equality terms and trailing order terms exactly
        match the query; there is no computed sort or historical LEFT JOIN.
        The progress handler is the final wall-clock fuse for every statement.
        JSONL remains authority; this database is only a rebuildable index.
        """
        excluded_admitted = set(excluded_admitted_keys or ())
        base = _main._sessions_base()
        cap = max(0, _main.MT_BACKLOG_MAX)
        result = {
            "rows": [],
            "remaining": 0,
            "admitted": 0,
            "admitted_rows": [],
            "scan_complete": False,
            "durable_keys": set(),
            "terminal_keys": set(),
            "reset_sessions": set(),
            "newer_epoch": False,
        }
        if not os.path.isdir(base):
            result["scan_complete"] = True
            self._authoritative_mt_recovery_pending = False
            return result

        deadline = time.monotonic() + max(0.01, _main.MT_BACKLOG_SCAN_MAX_SEC)
        rows_left = max(1, _main.MT_BACKLOG_SCAN_MAX_ROWS)
        bytes_left = max(1024, _main.MT_BACKLOG_SCAN_MAX_BYTES)
        line_limit = min(bytes_left, 1024 * 1024)
        session_limit = max(1, _main.MT_BACKLOG_SCAN_MAX_SESSIONS)
        entry_limit = max(1, _main.MT_BACKLOG_SCAN_MAX_ENTRIES)
        index_path = os.path.join(base, ".mt_backlog_scan.v2.sqlite3")
        conn = sqlite3.connect(index_path, timeout=0.0)

        def discover_session_batch():
            """Advance one bounded process-local directory traversal.

            A hard prefix fence is not fair: if the sessions root starts with
            more non-session artifacts than ``entry_limit``, reopening
            ``scandir`` on every heartbeat can hide a real session forever.
            Keep the iterator between passes instead.  A content-identity
            cursor in SQLite records entries already consumed in this scan
            cycle, so losing the process-local iterator to a crash cannot
            restart forever at entry zero.  The cursor is never interpreted as
            a path: only an entry returned by ``scandir(base)`` can be skipped,
            and then only when its name + device + inode + mode still match.
            Therefore lexically-earlier insertion, deletion, replacement, and
            rename cannot be skipped like they can by a bare last-name cursor.
            A ready batch is retained until its journal endpoints have
            committed to SQLite, so a lock timeout cannot skip session names.
            """
            nonlocal bytes_left
            canonical_base = os.path.realpath(base)
            with self._mt_backlog_discovery_lock:
                state = self._mt_backlog_discovery_state
                if state is not None and state.get("base") != canonical_base:
                    iterator = state.get("iterator")
                    if iterator is not None:
                        with contextlib.suppress(OSError):
                            state["close"]()
                    state = None
                    self._mt_backlog_discovery_state = None
                if state is None:
                    iterator = os.scandir(base)
                    state = {
                        "base": canonical_base,
                        "iterator": iterator,
                        # Keep the cursor alive across bounded passes, but
                        # release it if a cyclic server is abandoned.
                        "close": weakref.finalize(self, iterator.close),
                        "names": [],
                        "ready": None,
                        "pending_entry": None,
                        "token": 0,
                    }
                    self._mt_backlog_discovery_state = state
                if state["ready"] is not None:
                    names, more, token = state["ready"]
                    return list(names), bool(more), int(token)

                try:
                    name_max = int(os.pathconf(base, "PC_NAME_MAX"))
                except (AttributeError, OSError, ValueError):
                    name_max = 255
                cursor = conn.execute(
                    "SELECT cycle FROM discovery_cursor WHERE singleton=1"
                ).fetchone()
                if cursor is None:
                    discovery_cycle = 1
                    conn.execute(
                        "INSERT INTO discovery_cursor(singleton,cycle) VALUES(1,?)",
                        (discovery_cycle,),
                    )
                else:
                    discovery_cycle = max(1, int(cursor[0]))
                entries_used = 0
                names = state["names"]
                exhausted = False
                entry_name_byte_limit = max(1, min(name_max, 64 * 1024)) + 1
                while len(names) < session_limit and time.monotonic() < deadline:
                    entry = state.get("pending_entry")
                    if entry is None:
                        try:
                            entry = next(state["iterator"])
                        except StopIteration:
                            exhausted = True
                            break
                    else:
                        state["pending_entry"] = None
                    entry_bytes = len(os.fsencode(entry.name)) + 1
                    if entry_bytes > entry_name_byte_limit:
                        raise _main.SessionPersistenceError(
                            "deferred MT directory entry exceeds name bound"
                        )
                    try:
                        metadata = entry.stat(follow_symlinks=False)
                        identity = (
                            int(metadata.st_dev),
                            int(metadata.st_ino),
                            int(metadata.st_mode),
                        )
                    except OSError:
                        # A transiently unreadable entry is not cursor-safe.
                        # It is charged for this pass but revisited next cycle.
                        identity = (-1, -1, -1)
                    pending = conn.execute(
                        "SELECT device,inode,mode,cycle FROM discovery_pending "
                        "WHERE name=?",
                        (entry.name,),
                    ).fetchone()
                    if pending is not None and tuple(map(int, pending)) == (
                        *identity,
                        discovery_cycle,
                    ):
                        # The prior process charged and committed this exact
                        # directory identity but crashed before the containing
                        # epoch commit. Surface it only through the actual
                        # root DirEntry -- never by joining a database name.
                        if stat.S_ISDIR(identity[2]):
                            names.append(entry.name)
                        continue
                    seen = conn.execute(
                        "SELECT device,inode,mode,cycle FROM discovery_seen "
                        "WHERE name=?",
                        (entry.name,),
                    ).fetchone()
                    if seen is not None and tuple(map(int, seen)) == (
                        *identity,
                        discovery_cycle,
                    ):
                        # Restart replay of an already charged exact identity
                        # does not consume the new-work quota. Wall-clock is
                        # still a hard fuse, so memory and callback time stay
                        # bounded even for an enormous root prefix.
                        continue
                    if entries_used >= entry_limit or entry_bytes > bytes_left:
                        # The iterator advanced, but this exact entry has not
                        # been cursor-committed. Retain it in-process; after a
                        # crash the fresh iterator rediscovers it as unseen.
                        state["pending_entry"] = entry
                        return None
                    entries_used += 1
                    bytes_left -= entry_bytes
                    if identity != (-1, -1, -1):
                        cursor_table = (
                            "discovery_pending"
                            if stat.S_ISDIR(identity[2])
                            else "discovery_seen"
                        )
                        conn.execute(
                            f"INSERT INTO {cursor_table}"
                            "(name,device,inode,mode,cycle) VALUES(?,?,?,?,?) "
                            "ON CONFLICT(name) DO UPDATE SET "
                            "device=excluded.device,inode=excluded.inode,"
                            "mode=excluded.mode,cycle=excluded.cycle",
                            (entry.name, *identity, discovery_cycle),
                        )
                    is_session = identity != (-1, -1, -1) and stat.S_ISDIR(identity[2])
                    if is_session:
                        names.append(entry.name)

                if exhausted:
                    with contextlib.suppress(OSError):
                        state["close"]()
                    state["iterator"] = None
                    more = False
                elif len(names) >= session_limit:
                    # We deliberately do not peek past the batch boundary: a
                    # peek is another discovered entry and must spend budget.
                    # If this was the final entry, one finite follow-up pass
                    # observes StopIteration and closes the traversal.
                    more = True
                else:
                    return None
                state["token"] += 1
                state["ready"] = (tuple(names), more, state["token"])
                return list(names), more, int(state["token"])

        def acknowledge_session_batch(token: int, *, more: bool) -> None:
            """Forget a discovery batch only after its epoch is durable."""
            with self._mt_backlog_discovery_lock:
                state = self._mt_backlog_discovery_state
                if state is None or state.get("ready") is None:
                    return
                if int(state["ready"][2]) != int(token):
                    return
                names = tuple(state["ready"][0])
                cursor = conn.execute(
                    "SELECT cycle FROM discovery_cursor WHERE singleton=1"
                ).fetchone()
                current_cycle = max(1, int(cursor[0])) if cursor else 1
                for name in names:
                    # Publish discovery completion only after the frozen
                    # journal endpoints were committed. A crash before here
                    # leaves the exact identity in `discovery_pending`.
                    conn.execute(
                        "INSERT INTO discovery_seen"
                        "(name,device,inode,mode,cycle) "
                        "SELECT name,device,inode,mode,cycle "
                        "FROM discovery_pending WHERE name=? AND cycle=? "
                        "ON CONFLICT(name) DO UPDATE SET "
                        "device=excluded.device,inode=excluded.inode,"
                        "mode=excluded.mode,cycle=excluded.cycle",
                        (name, current_cycle),
                    )
                    conn.execute(
                        "DELETE FROM discovery_pending WHERE name=? AND cycle=?",
                        (name, current_cycle),
                    )
                if more:
                    conn.commit()
                    state["names"] = []
                    state["ready"] = None
                else:
                    next_cycle = current_cycle + 1
                    conn.execute(
                        "INSERT OR REPLACE INTO discovery_cursor"
                        "(singleton,cycle) VALUES(1,?)",
                        (next_cycle,),
                    )
                    # Deleted/renamed names are stale only after a complete
                    # traversal. Reclaim a bounded number per cycle; existing
                    # names are overwritten in place, so the cursor table
                    # never mirrors journal rows in memory.
                    conn.execute(
                        "DELETE FROM discovery_seen WHERE name IN ("
                        "SELECT name FROM discovery_seen WHERE cycle<>? "
                        "LIMIT ?)",
                        (next_cycle - 1, entry_limit),
                    )
                    conn.execute(
                        "DELETE FROM discovery_pending WHERE name IN ("
                        "SELECT name FROM discovery_pending WHERE cycle<>? "
                        "LIMIT ?)",
                        (next_cycle - 1, entry_limit),
                    )
                    conn.commit()
                    self._mt_backlog_discovery_state = None

        def reset_session_discovery() -> None:
            """Restart discovery after an invalidated/uncommitted epoch."""
            with self._mt_backlog_discovery_lock:
                state = self._mt_backlog_discovery_state
                if state is not None:
                    iterator = state.get("iterator")
                    if iterator is not None:
                        with contextlib.suppress(OSError):
                            state["close"]()
                self._mt_backlog_discovery_state = None

        def timed_out() -> int:
            return int(time.monotonic() >= deadline)

        def decrement_legacy(session_id: str) -> None:
            row = conn.execute(
                "SELECT unresolved_count FROM legacy_unresolved WHERE session_id=?",
                (session_id,),
            ).fetchone()
            if row is None:
                return
            count = int(row[0]) - 1
            if count <= 0:
                conn.execute(
                    "DELETE FROM legacy_unresolved WHERE session_id=?", (session_id,)
                )
            else:
                conn.execute(
                    "UPDATE legacy_unresolved SET unresolved_count=? "
                    "WHERE session_id=?",
                    (count, session_id),
                )

        def reset_pending(session_id: str) -> None:
            conn.execute("DELETE FROM pending_jobs WHERE session_id=?", (session_id,))
            conn.execute(
                "DELETE FROM legacy_unresolved WHERE session_id=?", (session_id,)
            )

        def reset_session(session_id: str) -> None:
            result["reset_sessions"].add(session_id)
            reset_pending(session_id)
            conn.execute("DELETE FROM done_jobs WHERE session_id=?", (session_id,))
            conn.execute(
                f"DELETE FROM {_MT_FAIRNESS_TABLE} WHERE session_id=?",
                (session_id,),
            )
            directory, pending_path, done_path = self._deferred_paths(session_id)
            del directory
            conn.execute(
                "DELETE FROM scan_meta WHERE path IN (?,?)", (pending_path, done_path)
            )

        def indexed_completion_is_valid(session_id: str, job_id: str) -> bool:
            pending = conn.execute(
                "SELECT completion_contract,source_text,direction "
                "FROM pending_jobs WHERE session_id=? AND job_id=?",
                (session_id, job_id),
            ).fetchone()
            done = conn.execute(
                "SELECT completion_contract,outcome,result_bundle_sha256,"
                "manifest_sha256 FROM done_jobs WHERE session_id=? "
                "AND job_id=?",
                (session_id, job_id),
            ).fetchone()
            if pending is None or done is None:
                return False
            directory, _, _ = self._deferred_paths(session_id)
            admission = {
                "session_id": session_id,
                "job_id": job_id,
                "completion_contract": pending[0],
                "text": pending[1],
                "direction": pending[2],
            }
            completion = {
                "job_id": job_id,
                "completion_contract": done[0],
                "outcome": done[1],
                "result_bundle_sha256": done[2],
                "manifest_sha256": done[3],
            }
            return _main.session_recovery._deferred_mt_completion_is_valid(
                directory, admission, completion
            )

        def ingest(
            path: str,
            session_id: str,
            *,
            done_file: bool,
            expected_inode: int,
            target: int,
            row_quota: int,
        ) -> bool:
            nonlocal rows_left, bytes_left
            try:
                metadata = os.stat(path, follow_symlinks=False)
            except FileNotFoundError as exc:
                if target <= 0 and expected_inode == 0:
                    prior = conn.execute(
                        "SELECT inode,offset,mtime_ns,ctime_ns FROM scan_meta "
                        "WHERE path=?",
                        (path,),
                    ).fetchone()
                    if prior is not None and (int(prior[0]) != 0 or int(prior[1]) != 0):
                        reset_session(session_id)
                    conn.execute(
                        "INSERT OR REPLACE INTO scan_meta"
                        "(path,inode,offset,mtime_ns,ctime_ns) "
                        "VALUES(?,0,0,0,0)",
                        (path,),
                    )
                    return True
                raise _main.SessionPersistenceError(
                    "deferred MT epoch journal disappeared"
                ) from exc
            if expected_inode == 0:
                raise _main.SessionPersistenceError(
                    "deferred MT epoch journal appeared after its endpoint"
                )
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_nlink != 1
                or int(metadata.st_ino) != int(expected_inode)
                or int(metadata.st_size) < int(target)
            ):
                raise _main.SessionPersistenceError(
                    "deferred MT epoch journal identity changed"
                )
            prior = conn.execute(
                "SELECT inode,offset,mtime_ns,ctime_ns FROM scan_meta WHERE path=?",
                (path,),
            ).fetchone()
            if target <= 0:
                if prior is not None and (
                    int(prior[0]) != int(metadata.st_ino) or int(prior[1]) != 0
                ):
                    reset_session(session_id)
                conn.execute(
                    "INSERT OR REPLACE INTO scan_meta"
                    "(path,inode,offset,mtime_ns,ctime_ns) VALUES(?,?,0,?,?)",
                    (
                        path,
                        int(metadata.st_ino),
                        int(metadata.st_mtime_ns),
                        int(metadata.st_ctime_ns),
                    ),
                )
                return True
            offset = int(prior[1]) if prior else 0
            if prior and (
                int(prior[0]) != int(metadata.st_ino)
                or int(metadata.st_size) < offset
                or offset > target
                or (
                    int(metadata.st_size) == offset
                    and (
                        int(metadata.st_mtime_ns) != int(prior[2])
                        or int(metadata.st_ctime_ns) != int(prior[3])
                    )
                )
            ):
                # Pending and done membership form one journal generation.
                # Rotation of either half invalidates both: retaining old done
                # ids could otherwise suppress a new row that reuses an id.
                reset_session(session_id)
                offset = 0
            if offset >= target:
                return True

            read_rows = 0
            torn_tail = False
            with open(path, "rb") as handle:
                handle.seek(offset)
                while (
                    handle.tell() < target
                    and rows_left > 0
                    and bytes_left > 0
                    and read_rows < row_quota
                    and time.monotonic() < deadline
                ):
                    position = handle.tell()
                    read_cap = min(line_limit, bytes_left, max(1, target - position))
                    raw = handle.readline(read_cap + 1)
                    if not raw:
                        torn_tail = True
                        break
                    if not raw.endswith(b"\n"):
                        if len(raw) > read_cap and read_cap >= line_limit:
                            raise _main.SessionPersistenceError(
                                "deferred MT journal row is oversized"
                            )
                        # An unterminated final fragment was never committed.
                        # Leave its start as the durable cursor and regard this
                        # epoch endpoint as consumed; the append helper heals
                        # that tail before any later committed row.
                        handle.seek(position)
                        torn_tail = True
                        break
                    rows_left -= 1
                    bytes_left -= len(raw)
                    read_rows += 1
                    try:
                        row = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise _main.SessionPersistenceError(
                            "deferred MT journal row is malformed"
                        ) from exc
                    if not isinstance(row, dict):
                        raise _main.SessionPersistenceError(
                            "deferred MT journal row is invalid"
                        )
                    job_id = row.get("job_id")
                    if not isinstance(job_id, str) or not job_id:
                        if done_file:
                            raise _main.SessionPersistenceError(
                                "deferred MT completion identity is invalid"
                            )
                        upgraded = dict(row)
                        key = self._mt_backlog_key(upgraded, session_hint=session_id)
                        if key is None:
                            raise _main.SessionPersistenceError(
                                "deferred MT identity is invalid"
                            )
                        row, job_id = upgraded, key[1]

                    if done_file:
                        pending = conn.execute(
                            "SELECT unresolved,order_class FROM pending_jobs "
                            "WHERE session_id=? AND job_id=?",
                            (session_id, job_id),
                        ).fetchone()
                        prior_valid = indexed_completion_is_valid(session_id, job_id)
                        if not prior_valid:
                            conn.execute(
                                "INSERT INTO done_jobs "
                                "(session_id,job_id,path,position,"
                                "completion_contract,outcome,"
                                "result_bundle_sha256,manifest_sha256) "
                                "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT("
                                "session_id,job_id) DO UPDATE SET path=excluded.path,"
                                "position=excluded.position,completion_contract="
                                "excluded.completion_contract,outcome=excluded.outcome,"
                                "result_bundle_sha256=excluded.result_bundle_sha256,"
                                "manifest_sha256=excluded.manifest_sha256",
                                (
                                    session_id,
                                    job_id,
                                    path,
                                    position,
                                    row.get("completion_contract"),
                                    row.get("outcome"),
                                    row.get("result_bundle_sha256"),
                                    row.get("manifest_sha256"),
                                ),
                            )
                        is_done = prior_valid or indexed_completion_is_valid(
                            session_id, job_id
                        )
                        if pending is not None and int(pending[0]) == 1 and is_done:
                            conn.execute(
                                "UPDATE pending_jobs SET unresolved=0 "
                                "WHERE session_id=? AND job_id=?",
                                (session_id, job_id),
                            )
                            conn.execute(
                                f"DELETE FROM {_MT_FAIRNESS_TABLE} WHERE "
                                "session_id=? AND job_id=?",
                                (session_id, job_id),
                            )
                            if int(pending[1]) == 0:
                                decrement_legacy(session_id)
                    else:
                        row["session_id"] = session_id
                        if not source_digest_matches(row):
                            raise _main.SessionPersistenceError(
                                "deferred MT source/contract digest is invalid"
                            )
                        order = row.get("mt_admission_order")
                        if (
                            isinstance(order, bool)
                            or not isinstance(order, int)
                            or order <= 0
                        ):
                            order = 0
                        order_class = int(order > 0)
                        prior_pending = conn.execute(
                            "SELECT completion_contract,source_text,direction,"
                            "source_digest,"
                            "durable_admission,channel,order_class,admission_order "
                            "FROM pending_jobs WHERE session_id=? AND job_id=?",
                            (session_id, job_id),
                        ).fetchone()
                        durable_admission = int(row.get("durable_admission") is True)
                        channel = "system" if row.get("channel") == "system" else "mic"
                        expected_pending = (
                            row.get("completion_contract"),
                            row.get("text"),
                            row.get("direction"),
                            row.get("source_digest"),
                            durable_admission,
                            channel,
                            order_class,
                            order,
                        )
                        if prior_pending is not None and prior_pending != expected_pending:
                            # An index-fenced backlog retry can get a new sequence
                            # number. Keep the first row's FIFO position. Exact
                            # authoritative admissions still require the same order.
                            same_backlog_retry = (
                                not durable_admission
                                and order_class == 1
                                and prior_pending[:-1] == expected_pending[:-1]
                            )
                            if not same_backlog_retry:
                                raise _main.SessionPersistenceError(
                                    "deferred MT indexed admissions conflict"
                                )
                        inserted = conn.execute(
                            "INSERT OR IGNORE INTO pending_jobs "
                            "(session_id,job_id,path,position,"
                            "durable_admission,order_class,admission_order,"
                            "unresolved,completion_contract,source_text,direction,"
                            "source_digest,channel) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (
                                session_id,
                                job_id,
                                path,
                                position,
                                durable_admission,
                                order_class,
                                order,
                                1,
                                row.get("completion_contract"),
                                row.get("text"),
                                row.get("direction"),
                                row.get("source_digest"),
                                channel,
                            ),
                        ).rowcount
                        is_done = indexed_completion_is_valid(session_id, job_id)
                        if is_done:
                            conn.execute(
                                "UPDATE pending_jobs SET unresolved=0 "
                                "WHERE session_id=? AND job_id=?",
                                (session_id, job_id),
                            )
                        if inserted and not is_done and order_class == 0:
                            conn.execute(
                                "INSERT INTO legacy_unresolved "
                                "(session_id,unresolved_count) VALUES(?,1) "
                                "ON CONFLICT(session_id) DO UPDATE SET "
                                "unresolved_count=unresolved_count+1",
                                (session_id,),
                            )
                    offset = handle.tell()
            conn.execute(
                "INSERT OR REPLACE INTO scan_meta"
                "(path,inode,offset,mtime_ns,ctime_ns) VALUES(?,?,?,?,?)",
                (
                    path,
                    int(metadata.st_ino),
                    offset,
                    int(metadata.st_mtime_ns),
                    int(metadata.st_ctime_ns),
                ),
            )
            return torn_tail or offset >= target

        # Install the wall-clock fuse before any schema migration/index build.
        # CREATE INDEX over a large historical database is precisely the work
        # that otherwise evades the Python loop's deadline.
        conn.set_progress_handler(timed_out, 1000)
        try:
            try:
                os.chmod(index_path, 0o600)
            except OSError:
                pass
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS scan_meta (
                    path TEXT PRIMARY KEY, inode INTEGER NOT NULL,
                    offset INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    ctime_ns INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS done_jobs (
                    session_id TEXT NOT NULL, job_id TEXT NOT NULL,
                    path TEXT, position INTEGER,
                    completion_contract TEXT, outcome TEXT,
                    result_bundle_sha256 TEXT, manifest_sha256 TEXT,
                    PRIMARY KEY(session_id,job_id)
                );
                CREATE TABLE IF NOT EXISTS pending_jobs (
                    session_id TEXT NOT NULL, job_id TEXT NOT NULL,
                    path TEXT NOT NULL, position INTEGER NOT NULL,
                    durable_admission INTEGER NOT NULL,
                    order_class INTEGER NOT NULL,
                    admission_order INTEGER NOT NULL,
                    unresolved INTEGER NOT NULL,
                    completion_contract TEXT,
                    source_text TEXT,
                    direction TEXT,
                    source_digest TEXT,
                    channel TEXT NOT NULL DEFAULT 'mic',
                    PRIMARY KEY(session_id,job_id)
                );
                CREATE TABLE IF NOT EXISTS legacy_unresolved (
                    session_id TEXT PRIMARY KEY,
                    unresolved_count INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS epoch_state (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    next_ordinal INTEGER NOT NULL,
                    remaining INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS discovery_state (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    more INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS discovery_cursor (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    cycle INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS discovery_seen (
                    name TEXT PRIMARY KEY,
                    device INTEGER NOT NULL,
                    inode INTEGER NOT NULL,
                    mode INTEGER NOT NULL,
                    cycle INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS discovery_pending (
                    name TEXT PRIMARY KEY,
                    device INTEGER NOT NULL,
                    inode INTEGER NOT NULL,
                    mode INTEGER NOT NULL,
                    cycle INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS scan_epoch (
                    ordinal INTEGER PRIMARY KEY,
                    session_id TEXT NOT NULL UNIQUE,
                    pending_path TEXT NOT NULL,
                    pending_inode INTEGER NOT NULL,
                    pending_target INTEGER NOT NULL,
                    done_path TEXT NOT NULL,
                    done_inode INTEGER NOT NULL,
                    done_target INTEGER NOT NULL,
                    done_complete INTEGER NOT NULL DEFAULT 0,
                    pending_complete INTEGER NOT NULL DEFAULT 0,
                    incomplete INTEGER NOT NULL DEFAULT 1
                );
                CREATE TABLE IF NOT EXISTS mt_channel_cursor (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    channel TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS authoritative_mt_fairness (
                    session_id TEXT NOT NULL, job_id TEXT NOT NULL,
                    source_digest TEXT NOT NULL, attempts INTEGER NOT NULL,
                    cooldown_until REAL NOT NULL, updated_at REAL NOT NULL,
                    PRIMARY KEY(session_id,job_id,source_digest)
                );
                CREATE INDEX IF NOT EXISTS pending_select_fifo
                    ON pending_jobs(
                        unresolved,durable_admission,order_class,
                        admission_order,session_id,position
                    );
                CREATE INDEX IF NOT EXISTS epoch_incomplete_fifo
                    ON scan_epoch(incomplete,ordinal);
            """)
            # The index is disposable authority cache. Upgrade an older local
            # schema in place, then clear its offsets so every journal row is
            # re-read under the completion-contract rules above.
            required_columns = {
                "scan_meta": {
                    "mtime_ns": "INTEGER NOT NULL DEFAULT 0",
                    "ctime_ns": "INTEGER NOT NULL DEFAULT 0",
                },
                "done_jobs": {
                    "path": "TEXT",
                    "position": "INTEGER",
                    "completion_contract": "TEXT",
                    "outcome": "TEXT",
                    "result_bundle_sha256": "TEXT",
                    "manifest_sha256": "TEXT",
                },
                "pending_jobs": {
                    "completion_contract": "TEXT",
                    "source_text": "TEXT",
                    "direction": "TEXT",
                    "source_digest": "TEXT",
                    "channel": "TEXT NOT NULL DEFAULT 'mic'",
                },
            }
            migrated = False
            for table, columns in required_columns.items():
                present = {
                    str(info[1]) for info in conn.execute(f"PRAGMA table_info({table})")
                }
                for column, declaration in columns.items():
                    if column in present:
                        continue
                    conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN {column} {declaration}"
                    )
                    migrated = True
            if migrated:
                for table in (
                    "scan_meta",
                    "done_jobs",
                    "pending_jobs",
                    "legacy_unresolved",
                    "scan_epoch",
                    "epoch_state",
                    "discovery_state",
                    "discovery_cursor",
                    "discovery_seen",
                    "discovery_pending",
                ):
                    conn.execute(f"DELETE FROM {table}")
                reset_session_discovery()
                conn.commit()
            conn.execute(
                "CREATE INDEX IF NOT EXISTS pending_select_channel ON pending_jobs("
                "unresolved,durable_admission,channel,order_class,admission_order,session_id,position)"
            )
            epoch = conn.execute(
                "SELECT next_ordinal,remaining FROM epoch_state WHERE singleton=1"
            ).fetchone()
            if epoch is None or int(epoch[1]) <= 0:
                # Freeze a new bounded epoch. Admission and completion writers
                # cannot cross this snapshot because they take the same fence.
                discovered = discover_session_batch()
                if discovered is None:
                    conn.execute(
                        "INSERT OR REPLACE INTO discovery_state(singleton,more) "
                        "VALUES(1,1)"
                    )
                    conn.commit()
                    result["remaining"] = 1
                    self._authoritative_mt_recovery_pending = True
                    return result
                session_names, discovery_more, discovery_token = discovered
                with _main.session_recovery.mt_recovery_fence():
                    snapshots = []
                    for session_id in sorted(session_names):
                        if time.monotonic() >= deadline:
                            raise PostJobScanOverflow(
                                "deferred MT epoch snapshot deadline exceeded"
                            )
                        directory, pending_path, done_path = self._deferred_paths(
                            session_id
                        )
                        try:
                            pending_stat = os.stat(pending_path, follow_symlinks=False)
                        except FileNotFoundError:
                            pending_inode = pending_target = 0
                            pending_mtime_ns = pending_ctime_ns = 0
                        else:
                            if (
                                not stat.S_ISREG(pending_stat.st_mode)
                                or pending_stat.st_nlink != 1
                            ):
                                raise _main.SessionPersistenceError(
                                    "deferred MT pending journal is not exclusive"
                                )
                            pending_inode = int(pending_stat.st_ino)
                            pending_target = int(pending_stat.st_size)
                            pending_mtime_ns = int(pending_stat.st_mtime_ns)
                            pending_ctime_ns = int(pending_stat.st_ctime_ns)
                        try:
                            done_stat = os.stat(done_path, follow_symlinks=False)
                        except FileNotFoundError:
                            done_inode = done_target = 0
                            done_mtime_ns = done_ctime_ns = 0
                        else:
                            if (
                                not stat.S_ISREG(done_stat.st_mode)
                                or done_stat.st_nlink != 1
                            ):
                                raise _main.SessionPersistenceError(
                                    "deferred MT completion journal is not exclusive"
                                )
                            done_inode = int(done_stat.st_ino)
                            done_target = int(done_stat.st_size)
                            done_mtime_ns = int(done_stat.st_mtime_ns)
                            done_ctime_ns = int(done_stat.st_ctime_ns)
                        generation_changed = False
                        for journal_path, inode, size, mtime_ns, ctime_ns in (
                            (
                                pending_path,
                                pending_inode,
                                pending_target,
                                pending_mtime_ns,
                                pending_ctime_ns,
                            ),
                            (
                                done_path,
                                done_inode,
                                done_target,
                                done_mtime_ns,
                                done_ctime_ns,
                            ),
                        ):
                            prior = conn.execute(
                                "SELECT inode,offset,mtime_ns,ctime_ns "
                                "FROM scan_meta WHERE path=?",
                                (journal_path,),
                            ).fetchone()
                            if prior is not None and (
                                int(prior[0]) != inode
                                or size < int(prior[1])
                                or (
                                    size == int(prior[1])
                                    and inode != 0
                                    and (
                                        mtime_ns != int(prior[2])
                                        or ctime_ns != int(prior[3])
                                    )
                                )
                            ):
                                generation_changed = True
                        if generation_changed:
                            reset_session(session_id)
                        snapshots.append(
                            (
                                session_id,
                                directory,
                                pending_path,
                                pending_inode,
                                pending_target,
                                done_path,
                                done_inode,
                                done_target,
                            )
                        )
                    conn.execute("DELETE FROM scan_epoch")
                    conn.execute("DELETE FROM epoch_state")
                    conn.execute(
                        "INSERT OR REPLACE INTO discovery_state(singleton,more) "
                        "VALUES(1,?)",
                        (int(discovery_more),),
                    )
                    for ordinal, snapshot in enumerate(snapshots):
                        (
                            session_id,
                            directory,
                            pending_path,
                            pending_inode,
                            pending_target,
                            done_path,
                            done_inode,
                            done_target,
                        ) = snapshot
                        del directory
                        conn.execute(
                            "INSERT INTO scan_epoch "
                            "(ordinal,session_id,pending_path,pending_inode,"
                            "pending_target,done_path,done_inode,done_target) "
                            "VALUES(?,?,?,?,?,?,?,?)",
                            (
                                ordinal,
                                session_id,
                                pending_path,
                                pending_inode,
                                pending_target,
                                done_path,
                                done_inode,
                                done_target,
                            ),
                        )
                    conn.execute(
                        "INSERT INTO epoch_state(singleton,next_ordinal,remaining) "
                        "VALUES(1,0,?)",
                        (len(snapshots),),
                    )
                    conn.commit()
                acknowledge_session_batch(discovery_token, more=discovery_more)
                epoch = (0, len(snapshots))

            next_ordinal, remaining = int(epoch[0]), int(epoch[1])
            discovery_row = conn.execute(
                "SELECT more FROM discovery_state WHERE singleton=1"
            ).fetchone()
            discovery_more = bool(discovery_row and int(discovery_row[0]))
            quantum = max(1, min(32, max(1, rows_left)))
            while (
                remaining > 0
                and rows_left > 0
                and bytes_left > 0
                and time.monotonic() < deadline
            ):
                epoch_row = conn.execute(
                    "SELECT ordinal,session_id,pending_path,pending_inode,"
                    "pending_target,done_path,done_inode,done_target,"
                    "done_complete,pending_complete FROM scan_epoch "
                    "WHERE incomplete=1 AND ordinal>=? "
                    "ORDER BY ordinal LIMIT 1",
                    (next_ordinal,),
                ).fetchone()
                if epoch_row is None:
                    epoch_row = conn.execute(
                        "SELECT ordinal,session_id,pending_path,pending_inode,"
                        "pending_target,done_path,done_inode,done_target,"
                        "done_complete,pending_complete FROM scan_epoch "
                        "WHERE incomplete=1 ORDER BY ordinal LIMIT 1"
                    ).fetchone()
                if epoch_row is None:
                    remaining = 0
                    break
                (
                    ordinal,
                    session_id,
                    pending_path,
                    pending_inode,
                    pending_target,
                    done_path,
                    done_inode,
                    done_target,
                    done_complete,
                    pending_complete,
                ) = epoch_row
                visit_rows = min(quantum, rows_left)
                if not int(done_complete):
                    done_complete = ingest(
                        done_path,
                        session_id,
                        done_file=True,
                        expected_inode=int(done_inode),
                        target=int(done_target),
                        row_quota=visit_rows,
                    )
                if int(done_complete) and not int(pending_complete):
                    pending_complete = ingest(
                        pending_path,
                        session_id,
                        done_file=False,
                        expected_inode=int(pending_inode),
                        target=int(pending_target),
                        row_quota=visit_rows,
                    )
                completed = bool(done_complete and pending_complete)
                if completed:
                    remaining -= 1
                conn.execute(
                    "UPDATE scan_epoch SET done_complete=?,"
                    "pending_complete=?,incomplete=? WHERE ordinal=?",
                    (
                        int(bool(done_complete)),
                        int(bool(pending_complete)),
                        int(not completed),
                        int(ordinal),
                    ),
                )
                next_ordinal = int(ordinal) + 1
                conn.execute(
                    "UPDATE epoch_state SET next_ordinal=?,remaining=? "
                    "WHERE singleton=1",
                    (next_ordinal, remaining),
                )
            conn.commit()

            selected: list[tuple] = []
            admitted_selected: list[tuple] = []
            selection_incomplete = False
            if remaining <= 0 and not discovery_more:
                # Include every completion that raced the body of the epoch,
                # then select while the writer fence is still held.
                with _main.session_recovery.mt_recovery_fence():
                    grew = False
                    epoch_rows = list(
                        conn.execute(
                            "SELECT ordinal,session_id,pending_path,pending_inode,"
                            "pending_target,done_path,done_inode,done_target "
                            "FROM scan_epoch ORDER BY ordinal LIMIT ?",
                            (session_limit + 1,),
                        )
                    )
                    if len(epoch_rows) > session_limit:
                        raise PostJobScanOverflow(
                            "deferred MT epoch session limit exceeded"
                        )
                    for (
                        ordinal,
                        session_id,
                        pending_path,
                        pending_inode,
                        pending_target,
                        done_path,
                        done_inode,
                        done_target,
                    ) in epoch_rows:
                        try:
                            pending_stat = os.stat(pending_path, follow_symlinks=False)
                        except FileNotFoundError:
                            current_pending = current_pending_inode = 0
                            current_pending_mtime = current_pending_ctime = 0
                        else:
                            if (
                                not stat.S_ISREG(pending_stat.st_mode)
                                or pending_stat.st_nlink != 1
                            ):
                                raise _main.SessionPersistenceError(
                                    "deferred MT pending journal is not exclusive"
                                )
                            current_pending = int(pending_stat.st_size)
                            current_pending_inode = int(pending_stat.st_ino)
                            current_pending_mtime = int(pending_stat.st_mtime_ns)
                            current_pending_ctime = int(pending_stat.st_ctime_ns)
                        pending_meta = conn.execute(
                            "SELECT inode,offset,mtime_ns,ctime_ns "
                            "FROM scan_meta WHERE path=?",
                            (pending_path,),
                        ).fetchone()
                        if int(pending_inode) != 0 and (
                            current_pending_inode != int(pending_inode)
                            or current_pending < int(pending_target)
                            or (
                                current_pending == int(pending_target)
                                and pending_meta is not None
                                and (
                                    current_pending_mtime != int(pending_meta[2])
                                    or current_pending_ctime != int(pending_meta[3])
                                )
                            )
                        ):
                            raise _main.SessionPersistenceError(
                                "deferred MT pending journal changed during epoch"
                            )
                        if (
                            int(pending_inode) == 0 and current_pending_inode != 0
                        ) or current_pending > int(pending_target):
                            # Admissions after the frozen endpoint belong to
                            # the next epoch. They keep direct RAM admission
                            # fenced but cannot invalidate this older prefix.
                            result["newer_epoch"] = True
                        try:
                            done_stat = os.stat(done_path, follow_symlinks=False)
                            current_done = int(done_stat.st_size)
                            current_done_inode = int(done_stat.st_ino)
                            current_done_mtime = int(done_stat.st_mtime_ns)
                            current_done_ctime = int(done_stat.st_ctime_ns)
                        except FileNotFoundError:
                            current_done = current_done_inode = 0
                            current_done_mtime = current_done_ctime = 0
                        done_meta = conn.execute(
                            "SELECT inode,offset,mtime_ns,ctime_ns "
                            "FROM scan_meta WHERE path=?",
                            (done_path,),
                        ).fetchone()
                        if int(done_inode) != 0 and (
                            current_done_inode != int(done_inode)
                            or current_done < int(done_target)
                            or (
                                current_done == int(done_target)
                                and done_meta is not None
                                and (
                                    current_done_mtime != int(done_meta[2])
                                    or current_done_ctime != int(done_meta[3])
                                )
                            )
                        ):
                            raise _main.SessionPersistenceError(
                                "deferred MT completion journal changed during epoch"
                            )
                        if (
                            int(done_inode) == 0 and current_done_inode != 0
                        ) or current_done > int(done_target):
                            conn.execute(
                                "UPDATE scan_epoch SET done_inode=?,"
                                "done_target=?,done_complete=0,incomplete=1 "
                                "WHERE ordinal=?",
                                (current_done_inode, current_done, int(ordinal)),
                            )
                            grew = True
                    if grew:
                        remaining = int(
                            conn.execute(
                                "SELECT COUNT(*) FROM scan_epoch WHERE incomplete=1"
                            ).fetchone()[0]
                        )
                        conn.execute(
                            "UPDATE epoch_state SET remaining=? WHERE singleton=1",
                            (remaining,),
                        )
                        conn.commit()
                    else:
                        result["scan_complete"] = True
                        # Historical rows without a global admission sequence
                        # cannot recover their unknowable cross-session order.
                        # Deterministic session+position migration is safer
                        # than the former fail-closed deadlock, which prevented
                        # *every* legacy and modern row from converging whenever
                        # two legacy sessions existed.
                        with self._mt_backlog_lock:
                            known_normal = (
                                {
                                    key
                                    for queued in self.mt_backlog
                                    for key in (self._mt_backlog_key(queued),)
                                    if key is not None
                                }
                                | set(self._mt_backlog_inflight_keys)
                                | set(self._mt_backlog_translation_pending_keys)
                                | set(self._mt_backlog_completion_pending_keys)
                            )
                            available = max(0, cap - len(self.mt_backlog))
                        publish_limit = min(
                            available, max(1, _main.MT_BACKLOG_SCAN_MAX_ROWS)
                        )
                        fetch_limit = max(1, publish_limit + len(known_normal) + 1)
                        indexed_rows = list(
                            conn.execute(
                                "SELECT session_id,job_id,path,position "
                                "FROM pending_jobs INDEXED BY "
                                "pending_select_fifo "
                                "WHERE unresolved=1 AND durable_admission=0 "
                                "ORDER BY order_class,admission_order,"
                                "session_id,position LIMIT ?",
                                (fetch_limit,),
                            )
                        )
                        for indexed in indexed_rows:
                            key = (str(indexed[0]), str(indexed[1]))
                            if key in known_normal:
                                continue
                            selected.append(indexed)
                            if len(selected) > publish_limit:
                                break
                        # A cooled poison head must not hide the next durable
                        # admission after process restart.  The former fixed
                        # LIMIT 2 materialized only the global head, so claim
                        # selection with that head excluded could never see a
                        # disk-only suffix.  Read a bounded prefix large
                        # enough to cross the active exact-key exclusions,
                        # then retain the first two eligible rows (one to
                        # claim, one as the existing "more" signal).
                        admitted_fetch_limit = min(
                            max(2, _main.MT_BACKLOG_SCAN_MAX_ROWS),
                            max(2, len(excluded_admitted) + 2),
                        )
                        # Fetch a bounded prefix from each lane: a long
                        # monologue must not hide the other lane's head.
                        cursor = conn.execute(
                            "SELECT channel FROM mt_channel_cursor WHERE singleton=1"
                        ).fetchone()
                        local_cursor = getattr(self, "_mt_channel_cursor_fallback", None)
                        if local_cursor is not None:
                            cursor = (local_cursor,)
                        lane_heads = []
                        for channel in ("mic", "system"):
                            candidates = list(conn.execute(
                                "SELECT session_id,job_id,path,position,order_class,admission_order "
                                "FROM pending_jobs INDEXED BY pending_select_channel "
                                "WHERE unresolved=1 AND durable_admission=1 AND channel=? "
                                "AND NOT EXISTS (SELECT 1 FROM authoritative_mt_fairness AS fairness "
                                "WHERE fairness.session_id=pending_jobs.session_id "
                                "AND fairness.job_id=pending_jobs.job_id "
                                "AND fairness.source_digest=pending_jobs.source_digest "
                                "AND fairness.cooldown_until>?) "
                                "ORDER BY order_class,admission_order,session_id,position LIMIT ?",
                                (channel, time.time(), admitted_fetch_limit),
                            ))
                            eligible = [row for row in candidates
                                        if (str(row[0]), str(row[1])) not in excluded_admitted]
                            if eligible:
                                lane_heads.append((channel, eligible[0]))
                        lane_heads.sort(key=lambda item: (
                            bool(cursor and item[0] == cursor[0]),
                            item[1][4], item[1][5], item[1][0], item[1][3],
                        ))
                        admitted_selected = [row[:4] for _, row in lane_heads]

            result["admitted"] = len(admitted_selected)
            materialized_bytes = 0
            materialization_incomplete = False

            def materialize(indexed_rows, destination, *, backlog):
                nonlocal materialized_bytes, materialization_incomplete
                for session_id, job_id, path, position in indexed_rows:
                    if (
                        materialized_bytes >= max(1024, _main.MT_BACKLOG_SCAN_MAX_BYTES)
                        or time.monotonic() >= deadline
                    ):
                        materialization_incomplete = True
                        break
                    with open(path, "rb") as source:
                        source.seek(int(position))
                        raw = source.readline(line_limit + 1)
                    if not raw.endswith(b"\n") or len(raw) > line_limit:
                        raise _main.SessionPersistenceError(
                            "indexed deferred MT row is unavailable"
                        )
                    materialized_bytes += len(raw)
                    try:
                        job = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise _main.SessionPersistenceError(
                            "indexed deferred MT row is malformed"
                        ) from exc
                    key = self._mt_backlog_key(job, session_hint=str(session_id))
                    if key != (str(session_id), str(job_id)):
                        raise _main.SessionPersistenceError(
                            "indexed deferred MT identity changed"
                        )
                    if backlog:
                        job["backlog"] = True
                    destination.append(job)
                    result["durable_keys"].add(key)

            if result["scan_complete"]:
                materialize(selected[:publish_limit], result["rows"], backlog=True)
                materialize(
                    admitted_selected[:1], result["admitted_rows"], backlog=False
                )
                if len(selected) > publish_limit:
                    result["remaining"] = 1
            if (
                remaining > 0
                or discovery_more
                or materialization_incomplete
                or selection_incomplete
            ):
                result["scan_complete"] = False
                result["remaining"] = max(1, result["remaining"])
            if result["newer_epoch"]:
                result["remaining"] = max(1, result["remaining"])

            with self._mt_backlog_lock:
                interested = (
                    set(self._mt_backlog_queued_keys)
                    | set(self._mt_backlog_inflight_keys)
                    | set(self._mt_backlog_translation_pending_keys)
                    | set(self._mt_backlog_completion_pending_keys)
                    | set(self._mt_backlog_durable_keys)
                )
            interested.update(getattr(self, "_durable_mt_hot", {}).keys())
            # A queue token can outlive its hot reservation after completion.
            # Probe that exact identity even when it is absent from RAM.
            if terminal_probe_key is not None:
                interested.add(terminal_probe_key)
            for key in interested:
                if indexed_completion_is_valid(*key):
                    result["terminal_keys"].add(key)
            self._authoritative_mt_recovery_pending = (
                not result["scan_complete"]
                or result["newer_epoch"]
                or bool(result["admitted"])
            )
            return result
        except PostJobScanOverflow as exc:
            print(f"[sidecar] deferred MT recovery fenced: {exc}", flush=True)
        except (OSError, sqlite3.Error, _main.SessionPersistenceError) as exc:
            print(
                f"[sidecar] deferred MT bounded scan deferred: {type(exc).__name__}",
                flush=True,
            )
            try:
                conn.rollback()
                # Rotation/identity changes require a fresh endpoint snapshot.
                conn.execute("DELETE FROM scan_epoch")
                conn.execute("DELETE FROM epoch_state")
                conn.execute("DELETE FROM discovery_state")
                conn.commit()
            except sqlite3.Error:
                pass
            reset_session_discovery()
        finally:
            try:
                conn.set_progress_handler(None, 0)
            except sqlite3.Error:
                pass
            conn.close()
        result["remaining"] = max(1, result["remaining"])
        self._authoritative_mt_recovery_pending = True
        return result

    def _merge_persisted_mt_backlog(
        self, scan: dict, *, expected_generation: int, expected_persist_generation: int
    ) -> int:
        """Publish one worker-thread snapshot iff no local mutation raced it."""
        self._ensure_mt_backlog_tracking()
        with self._mt_backlog_lock:
            raced = self._mt_backlog_mutation_generation != expected_generation
            later_arrival = (
                self._mt_backlog_persist_generation != expected_persist_generation
            ) or bool(scan.get("newer_epoch"))
            # The production path mutates the deque only through the helpers
            # below. Rebuilding here also makes restart/batch callers that
            # intentionally replace or clear the deque converge correctly.
            self._mt_backlog_queued_keys = {
                key
                for queued in self.mt_backlog
                for key in (self._mt_backlog_key(queued),)
                if key is not None
            }
            reset_sessions = set(scan.get("reset_sessions") or ())
            if reset_sessions:
                for key in list(self._mt_backlog_terminal_keys):
                    if key[0] in reset_sessions:
                        self._mt_backlog_terminal_keys.discard(key)
                self._mt_backlog_terminal_order = _main.collections.deque(
                    key
                    for key in self._mt_backlog_terminal_order
                    if key[0] not in reset_sessions
                )
            relevant_terminal = scan["terminal_keys"].intersection(
                self._mt_backlog_queued_keys
                | self._mt_backlog_inflight_keys
                | self._mt_backlog_translation_pending_keys
                | self._mt_backlog_completion_pending_keys
                | self._mt_backlog_durable_keys
            )
            did_mutate = False
            if relevant_terminal:
                kept = _main.collections.deque()
                for job in self.mt_backlog:
                    key = self._mt_backlog_key(job)
                    if key in relevant_terminal:
                        self._mt_backlog_queued_keys.discard(key)
                        did_mutate = True
                    else:
                        kept.append(job)
                self.mt_backlog = kept
                for key in relevant_terminal:
                    self._remember_mt_terminal_locked(key)
                    self._mt_backlog_durable_keys.discard(key)
            cap = max(0, _main.MT_BACKLOG_MAX)
            unmerged = 0
            tombstoned_sessions = set()
            rows_to_publish = [] if raced else scan["rows"]
            for job in rows_to_publish:
                key = self._mt_backlog_key(job)
                if key is not None and session_lifecycle.is_tombstoned(key[0]):
                    tombstoned_sessions.add(key[0])
                    continue
                if (
                    key is None
                    or key in self._mt_backlog_terminal_keys
                    or key in self._mt_backlog_queued_keys
                    or key in self._mt_backlog_inflight_keys
                ):
                    continue
                if len(self.mt_backlog) >= cap:
                    unmerged += 1
                    continue
                self.mt_backlog.append(job)
                self._mt_backlog_queued_keys.add(key)
                self._mt_backlog_durable_keys.add(key)
                did_mutate = True
            active_keys = (
                self._mt_backlog_queued_keys
                | self._mt_backlog_inflight_keys
                | self._mt_backlog_translation_pending_keys
                | self._mt_backlog_completion_pending_keys
            )
            self._mt_backlog_durable_keys.intersection_update(active_keys)
            remaining = int(scan.get("remaining", 0)) + unmerged
            if raced or later_arrival:
                remaining = max(1, remaining)
            self._mt_backlog_disk_remaining = remaining
            self._mt_backlog_rescan_required = remaining > 0
            self._mt_backlog_fifo_fenced = remaining > 0
            self._mt_backlog_last_scan_monotonic = time.monotonic()
            if did_mutate:
                self._mt_backlog_mutation_generation += 1
        # Tombstoned rows are suppressed from RAM here. Durable cache deletion
        # is owned exclusively by session_purge's exact consent plan.
        if remaining:
            print(
                f"[sidecar] deferred MT backlog: additional row(s) did not "
                f"fit the bounded in-memory/index pass "
                f"(MALBIT_MT_BACKLOG_MAX={cap}); they remain durable in "
                f"deferred_jobs.jsonl for a later "
                f"bounded refill",
                flush=True,
            )
        if scan.get("admitted"):
            print(
                "[sidecar] deferred MT backlog: durable admission row(s) "
                "are outstanding; they drain via authoritative recovery "
                "and the finalize post-job",
                flush=True,
            )
        return remaining

    def _load_persisted_mt_backlog(self) -> int:
        """Re-materialize the in-memory MT backlog from disk. Returns the
        number of durable rows that did NOT fit in this pass.

        R-3 (2026-08-08 audit, F-03). Two things were wrong here.

        1. Silent truncation. The `len(self.mt_backlog) < MT_BACKLOG_MAX`
           guard dropped every row past the 50th with **no log line at all**,
           so a user whose Ollama had been down for a long meeting simply
           never learned that most of their queued translations had been
           discarded from the replay set. Truncation is now impossible to
           miss: it is counted, logged with the flag that caused it, and the
           surplus is retained on disk for the next batch (`refill_persisted_
           mt_backlog`) rather than being forgotten.

        2. `durable_admission` rows are still skipped here -- deliberately,
           and that part is correct: materializing an arbitrarily large burst
           into RAM at process start is exactly what the journal exists to
           avoid. What was MISSING is that nothing else replayed them either.
           `claim_authoritative_mt()`, their only drainer, is called from a
           loop headed `while self.recording:`, so a crashed session's
           admitted-but-untranslated finals waited for the user to start a NEW
           meeting. That gap is now closed OUTSIDE this method, by
           `session_recovery.recover_durable_sessions` scheduling the
           `finalize` post-job for any session with unresolved rows in
           `deferred_jobs.jsonl` (post_job_runner._replay_admitted_mt), which
           the post-job loop runs whether or not anyone is recording. This
           method keeps RAM publication bounded; convergence no longer depends
           on materializing every durable row at once.
        """
        self._ensure_mt_backlog_tracking()
        with self._mt_backlog_lock:
            self._mt_backlog_fifo_fenced = True
            generation = self._mt_backlog_mutation_generation
            persist_generation = self._mt_backlog_persist_generation
        return self._merge_persisted_mt_backlog(
            self._scan_persisted_mt_backlog(),
            expected_generation=generation,
            expected_persist_generation=persist_generation,
        )

    def refill_persisted_mt_backlog(self) -> int:
        """Top the in-memory backlog back up from disk after it has drained.

        Synchronous compatibility entrypoint for startup and batch callers.
        Live asyncio code uses ``refill_persisted_mt_backlog_async`` so this
        stable journal scan cannot block audio/WebSocket progress. Returns how
        many rows remain outside the bounded RAM queue.
        """
        return self._load_persisted_mt_backlog()

    async def refill_persisted_mt_backlog_async(self, *, force=False) -> int:
        """Scan journals off the event loop and publish race-free."""
        self._ensure_mt_backlog_tracking()
        if not hasattr(self, "_mt_backlog_scan_lock"):
            self._mt_backlog_scan_lock = None
        if self._mt_backlog_scan_lock is None:
            self._mt_backlog_scan_lock = asyncio.Lock()
        async with self._mt_backlog_scan_lock:
            with self._mt_backlog_lock:
                due = (
                    force
                    or self._mt_backlog_rescan_required
                    or time.monotonic() - self._mt_backlog_last_scan_monotonic
                    >= max(0.05, _main.MT_BACKLOG_RESCAN_INTERVAL_SEC)
                )
                if not due:
                    return getattr(self, "_mt_backlog_disk_remaining", 0)
                self._mt_backlog_fifo_fenced = True
                generation = self._mt_backlog_mutation_generation
                persist_generation = self._mt_backlog_persist_generation
            scan = await asyncio.to_thread(self._scan_persisted_mt_backlog)
            return self._merge_persisted_mt_backlog(
                scan,
                expected_generation=generation,
                expected_persist_generation=persist_generation,
            )

    def _persist_deferred_job(self, job: dict) -> bool:
        JobSchedulerMixin._ensure_mt_backlog_tracking(self)
        session_id = job.get("session_id")
        if not session_id:
            return False
        directory, _, _ = self._deferred_paths(str(session_id))
        if not os.path.isdir(directory):
            return False
        job.pop("_mt_already_terminal", None)
        job.pop("_mt_already_pending", None)
        job.pop("_mt_index_uncertain_accounted", None)
        job.setdefault(
            "job_id", f"{session_id}:{job.get('id')}:{job.get('direction', '')}"
        )
        durable_key = (str(session_id), str(job["job_id"]))
        preexisting_durable = bool(job.get("_mt_preexisting_durable"))

        state = JobSchedulerMixin._refresh_mt_key_state(self, durable_key)
        if state == "terminal":
            job["_mt_already_terminal"] = True
            return True
        if state == "pending":
            job["_mt_already_pending"] = True
            return True
        if state == "unknown":
            if preexisting_durable and source_digest_matches(job):
                # This exact frozen payload already crossed durable admission;
                # uncertainty may delay it, but must never append or translate
                # a caller's mutable retry copy.
                job["_mt_index_uncertain_accounted"] = True
                return True
            # A NEW immutable admission must not be lost merely because a
            # bounded archive scan has not reached stable EOF. Append-only
            # duplicate rows with the same key/payload converge in the index;
            # execution remains FIFO-fenced until that index proves whether an
            # older admission or terminal marker already exists.
        try:
            appended = False
            with self._durable_mt_lock:
                # The scanner snapshots each bounded epoch under this same
                # cross-process fence. Spanning sequence allocation and the
                # JSONL fsync prevents an older reserved row from being absent
                # while a later row is indexed and published.
                with _main.session_recovery.admitted_mt_ownership_fence(directory):
                    row = {}
                    state = JobSchedulerMixin._indexed_mt_key_state(self, durable_key)
                    if state == "terminal":
                        # The finite hot tombstone may have evicted this key;
                        # durable completion still vetoes a second admission.
                        job["_mt_already_terminal"] = True
                    elif state == "pending":
                        job["_mt_already_pending"] = True
                    elif state is None:
                        if preexisting_durable and source_digest_matches(job):
                            job["_mt_index_uncertain_accounted"] = True
                        elif preexisting_durable:
                            return False
                        else:
                            state = "absent"
                    if not row and job.get("_mt_index_uncertain_accounted") is not True:
                        if state != "absent":
                            return False
                        if preexisting_durable:
                            # A caller claiming a prior durable admission may
                            # be delayed on uncertainty, but cannot recreate a
                            # missing generation as newly admitted work.
                            return False
                        job["completion_contract"] = (
                            AUTHORITATIVE_RESULT_COMPLETION_CONTRACT
                        )
                        job["source_digest"] = _source_digest(job)
                        order = job.get("mt_admission_order")
                        if (
                            isinstance(order, bool)
                            or not isinstance(order, int)
                            or order <= 0
                        ):
                            job["mt_admission_order"] = (
                                self._allocate_mt_admission_order_locked()
                            )
                        row = {
                            key: value
                            for key, value in job.items()
                            if key in _DEFERRED_DURABLE_FIELDS
                            and isinstance(
                                value, (str, int, float, bool, type(None), list, dict)
                            )
                        }
                        # Append-only by design. Retried writes may repeat a
                        # job_id; one completion marker resolves every copy.
                        _main.session_recovery._append_pending_final_ownership_row(
                            directory,
                            _main.session_recovery.DEFERRED_JOBS_JOURNAL,
                            row,
                            lock_held=True,
                        )
                        appended = True
                if not appended:
                    return True
                note_admission = getattr(self, "_note_durable_mt_admission", None)
                if callable(note_admission):
                    note_admission(row)
                self._authoritative_mt_recovery_pending = True
            # This is a durable-journal generation, not a deque mutation. A
            # concurrent scan may still publish its older frozen prefix, but
            # must leave FIFO fenced for the next epoch.
            with self._mt_backlog_lock:
                self._mt_backlog_persist_generation += 1
                self._mt_backlog_rescan_required = True
            return True
        except (
            OSError,
            json.JSONDecodeError,
            sqlite3.Error,
            _main.SessionPersistenceError,
        ) as exc:
            print(f"[sidecar] failed to persist deferred MT job: {exc}", flush=True)
            return False

    def _allocate_mt_admission_order_locked(self) -> int:
        """Allocate a durable, process-independent global FIFO sequence.

        Gaps are harmless: allocation precedes the authoritative journal
        append, so a crash can waste a number but can never publish a job
        without a stable order. SQLite serializes independent server objects
        and processes sharing the sessions root.
        """
        base = _main._sessions_base()
        os.makedirs(base, exist_ok=True)
        path = os.path.join(base, ".mt_admission_sequence.sqlite3")
        conn = sqlite3.connect(path, timeout=0.05, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS sequence_state ("
                "singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
                "last_value INTEGER NOT NULL)"
            )
            row = conn.execute(
                "SELECT last_value FROM sequence_state WHERE singleton=1"
            ).fetchone()
            prior = int(row[0]) if row else 0
            value = max(time.time_ns(), prior + 1)
            conn.execute(
                "INSERT INTO sequence_state(singleton,last_value) VALUES(1,?) "
                "ON CONFLICT(singleton) DO UPDATE SET last_value=excluded.last_value",
                (value,),
            )
            conn.execute("COMMIT")
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
            return value
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def stage_authoritative_mt(self, job: dict) -> bool:
        """Serialize the exact membership check and durable admission."""
        JobSchedulerMixin._ensure_mt_backlog_tracking(self)
        with self._mt_backlog_admission_lock:
            # Completion and bounded scanning use this re-entrant lock too.
            # Holding it across the exact membership refresh prevents a live
            # completion from making the rebuildable SQLite index transiently
            # busy and turning a valid same-process admission into `unknown`.
            with self._durable_mt_lock:
                return JobSchedulerMixin._stage_authoritative_mt_locked(self, job)

    def _stage_authoritative_mt_locked(self, job: dict) -> bool:
        """Fsync one overflow final into the session journal.

        The journal, not an auxiliary Python collection, is the overflow source
        of truth. This keeps memory bounded even for arbitrarily large bursts.

        M2.002: the source text and direction are FROZEN here, bound by a
        digest, so a kill/restart between admission and the actual translate
        call cannot resume against different text than what was admitted --
        a partially-written journal line, a later revision of the same
        utterance, or an in-place mutation of the job dict would otherwise all
        resume silently and translate something the session never admitted.
        """
        session_id = job.get("session_id")
        if (
            not isinstance(session_id, str)
            or not session_id
            or session_lifecycle.is_blocked_or_tombstoned(session_id)
        ):
            return False
        for flag in (
            "_mt_already_terminal",
            "_mt_already_pending",
            "_mt_index_uncertain_accounted",
            "_mt_preexisting_durable",
        ):
            job.pop(flag, None)
        preexisting_durable = job.get("durable_admission") is True
        if preexisting_durable and not source_digest_matches(job):
            # Never re-bless a replay whose frozen source was mutated.
            return False
        if not asr_lineage.digest_matches(
            job.get("asr_lineage"),
            job.get("asr_lineage_digest"),
            source_text=str(job.get("text") or ""),
            direction=str(job.get("direction") or ""),
        ):
            return False
        try:
            owner_digest = _owner_proof_manifest_digest(job)
        except (TypeError, ValueError):
            return False
        if owner_digest is not None:
            job["pending_final_proof_digest"] = owner_digest
        if not preexisting_durable:
            job["durable_admission"] = True
            job["completion_contract"] = AUTHORITATIVE_RESULT_COMPLETION_CONTRACT
            job["source_digest"] = _source_digest(job)
        job.setdefault("direction", "")
        job["_mt_preexisting_durable"] = preexisting_durable
        try:
            return self._persist_deferred_job(job)
        finally:
            job.pop("_mt_preexisting_durable", None)

    # journal_pending_final_job / resolve_pending_final_job moved to
    # session_recovery.SessionRecoveryMixin (MOD.002) -- SidecarServer
    # inherits them from there; see that module's docstring.

    @staticmethod
    def _authoritative_job_key(job):
        """Return an unambiguous hot-queue token or fail closed.

        Bare job-id strings are deliberately rejected: job ids are only
        session-local, and accepting one can claim another meeting's row.
        """
        if (
            isinstance(job, tuple)
            and len(job) == 2
            and all(isinstance(value, str) and value for value in job)
        ):
            return job
        if isinstance(job, dict):
            session_id, job_id = job.get("session_id"), job.get("job_id")
            if (
                isinstance(session_id, str)
                and session_id
                and isinstance(job_id, str)
                and job_id
            ):
                return session_id, job_id
        return None

    @staticmethod
    def _authoritative_job_id(job) -> str | None:
        key = JobSchedulerMixin._authoritative_job_key(job)
        return key[1] if key is not None else None

    def reserve_authoritative_mt(self, job: dict):
        """Mark a journaled row as represented by the bounded hot queue."""
        key = self._authoritative_job_key(job)
        if key is not None:
            with self._durable_mt_lock:
                self._durable_mt_claimed.add(key)
                if not hasattr(self, "_durable_mt_hot"):
                    self._durable_mt_hot = {}
                self._durable_mt_hot[key] = dict(job)
        return key

    def release_authoritative_mt(self, job: dict) -> bool:
        """Release a volatile reservation so the durable row can be reclaimed.

        The boolean return says whether this process still owned the exact
        composite claim.  Callers which are handling a failed attempt can use
        that distinction without guessing from a session-local ``job_id``.
        """
        key = self._authoritative_job_key(job)
        if key is not None:
            with self._durable_mt_lock:
                hot = getattr(self, "_durable_mt_hot", {})
                released = key in self._durable_mt_claimed or key in hot
                self._durable_mt_claimed.discard(key)
                hot.pop(key, None)
                if released:
                    self._authoritative_mt_recovery_pending = True
                return released
        return False

    def defer_authoritative_mt_retry(self, job: dict):
        """Return one exact failed durable claim to journal authority.

        A completed translation can still fail while its result projections or
        completion marker are being persisted.  The worker has already popped
        the hot token at that point; retaining the process-local claim would
        suppress the journal's only recoverable copy forever.  Validate the
        frozen source digest before releasing so a mutable/error-path copy can
        never redirect a reservation belonging to another payload.
        """
        key = self._authoritative_job_key(job)
        if (
            key is None
            or not (
                job.get("durable_admission") is True
                or job.get("completion_contract")
                == AUTHORITATIVE_RESULT_COMPLETION_CONTRACT
            )
            or not source_digest_matches(job)
        ):
            return None
        with self._durable_mt_lock:
            self._durable_mt_claimed.discard(key)
            getattr(self, "_durable_mt_hot", {}).pop(key, None)
            self._authoritative_mt_recovery_pending = True
        return key

    @staticmethod
    def _authoritative_mt_fairness_identity(job):
        key = JobSchedulerMixin._authoritative_job_key(job)
        digest = job.get("source_digest") if isinstance(job, dict) else None
        if (
            key is None
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(ch not in "0123456789abcdef" for ch in digest)
            or not source_digest_matches(job)
        ):
            return None
        return key[0], key[1], digest

    @staticmethod
    def _authoritative_mt_fairness_path() -> str:
        return os.path.join(_main._sessions_base(), ".mt_backlog_scan.v2.sqlite3")

    @classmethod
    def authoritative_mt_cooldown_until(cls, job: dict) -> float | None:
        identity = cls._authoritative_mt_fairness_identity(job)
        if identity is None:
            return None
        uri = Path(cls._authoritative_mt_fairness_path()).absolute().as_uri() + "?mode=ro"
        try:
            with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=0.05)) as connection:
                row = connection.execute(
                    f"SELECT cooldown_until FROM {_MT_FAIRNESS_TABLE} WHERE session_id=? "
                    "AND job_id=? AND source_digest=? AND cooldown_until>?",
                    (*identity, time.time()),
                ).fetchone()
                return row[0] if row is not None else None
        except (OSError, sqlite3.Error):
            return None

    @classmethod
    def authoritative_mt_in_cooldown(cls, job: dict) -> bool:
        return cls.authoritative_mt_cooldown_until(job) is not None

    @classmethod
    def authoritative_mt_rejections(cls, job: dict) -> int:
        """Validator rejections already counted for this exact frozen row.

        Only rejection cooldowns count (a nonzero ``cooldown_until``): plain
        infrastructure failures leave it at zero, so model outages and
        connection errors can never push a row toward "needs review".
        """
        identity = cls._authoritative_mt_fairness_identity(job)
        if identity is None:
            return 0
        uri = Path(cls._authoritative_mt_fairness_path()).absolute().as_uri() + "?mode=ro"
        try:
            with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=0.05)) as connection:
                row = connection.execute(
                    f"SELECT attempts,cooldown_until FROM {_MT_FAIRNESS_TABLE} "
                    "WHERE session_id=? AND job_id=? AND source_digest=?",
                    identity,
                ).fetchone()
        except (OSError, sqlite3.Error):
            return 0
        return int(row[0]) if row is not None and float(row[1]) > 0 else 0

    @classmethod
    def note_authoritative_mt_failure(cls, job: dict):
        """Durably count one healthy-engine, row-local failure.

        Connection/global-engine outages must not call this method. The
        identity includes the immutable source digest, so a reused local job
        id can never inherit another payload's attempts. Work is one indexed
        row inside a short SQLite transaction; on storage uncertainty the
        caller retains its conservative process-local fallback.
        """
        identity = cls._authoritative_mt_fairness_identity(job)
        if identity is None:
            return None
        path = cls._authoritative_mt_fairness_path()
        now = time.time()
        try:
            connection = sqlite3.connect(path, timeout=0.05, isolation_level=None)
            try:
                connection.execute("BEGIN IMMEDIATE")
                _ensure_mt_fairness_schema(connection)
                prior = connection.execute(
                    f"SELECT attempts,cooldown_until,updated_at FROM {_MT_FAIRNESS_TABLE} "
                    "WHERE session_id=? AND job_id=? AND source_digest=?",
                    identity,
                ).fetchone()
                attempts = int(prior[0]) if prior is not None else 0
                cooldown_until = float(prior[1]) if prior is not None else 0.0
                updated_at = float(prior[2]) if prior is not None else now
                if cooldown_until <= now:
                    updated_at = now
                    base_cooldown = float(_main.MT_DURABLE_FAIRNESS_COOLDOWN_SEC)
                    if job.get("_mt_rejected_output"):
                        base_cooldown = float(_main.MT_REJECTION_RETRY_COOLDOWN_SEC)
                        # A nonzero count with a cooldown tracks repeated
                        # validator rejections of this exact frozen source.
                        cancel_event = job.get("_resource_cancel_event")
                        if cancel_event is not None and cancel_event.is_set():
                            attempts = 0
                        else:
                            attempts = min(3, (attempts if cooldown_until else 0) + 1)
                        cooldown_until = now + base_cooldown * (2 ** max(0, attempts - 1))
                    else:
                        attempts = (0 if cooldown_until else attempts) + 1
                        cooldown_until = 0.0
                        if attempts >= int(_main.MT_DURABLE_FAIRNESS_ATTEMPTS):
                            attempts = 0
                            cooldown_until = now + base_cooldown
                connection.execute(
                    f"INSERT INTO {_MT_FAIRNESS_TABLE} "
                    "(session_id,job_id,source_digest,attempts,cooldown_until,"
                    "updated_at) VALUES(?,?,?,?,?,?) ON CONFLICT("
                    "session_id,job_id,source_digest) DO UPDATE SET "
                    "attempts=excluded.attempts,cooldown_until="
                    "excluded.cooldown_until,updated_at=excluded.updated_at",
                    (*identity, attempts, cooldown_until, updated_at),
                )
                connection.execute("COMMIT")
                return {
                    "key": identity[:2],
                    "attempts": attempts,
                    "cooldown_until": cooldown_until,
                }
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
            finally:
                connection.close()
        except (OSError, sqlite3.Error, ValueError):
            return None

    @classmethod
    def clear_authoritative_mt_failure(cls, job: dict) -> bool:
        identity = cls._authoritative_mt_fairness_identity(job)
        if identity is None:
            return False
        path = cls._authoritative_mt_fairness_path()
        try:
            connection = sqlite3.connect(path, timeout=0.05, isolation_level=None)
            try:
                _ensure_mt_fairness_schema(connection)
                return bool(
                    connection.execute(
                        f"DELETE FROM {_MT_FAIRNESS_TABLE} WHERE session_id=? "
                        "AND job_id=? AND source_digest=?",
                        identity,
                    ).rowcount
                )
            finally:
                connection.close()
        except (OSError, sqlite3.Error):
            return False

    def _pending_authoritative_mt_locked(
        self, *, advance: bool, wanted_key=None, excluded_keys=None
    ):
        if wanted_key is not None:
            # Exact hot claims never scan or advance a journal cursor. The
            # frozen payload was cached only after its fsynced append and is
            # bounded by the hot queue capacity.
            job = getattr(self, "_durable_mt_hot", {}).get(wanted_key)
            if job is None or not source_digest_matches(job):
                return None
            return dict(job)
        try:
            scan = self._scan_persisted_mt_backlog(
                excluded_admitted_keys=excluded_keys
            )
        except (OSError, sqlite3.Error, _main.SessionPersistenceError):
            return False
        if not scan.get("scan_complete"):
            return False
        admitted = scan.get("admitted_rows") or []
        if not admitted:
            return None
        excluded = set(excluded_keys or ())
        job = next(
            (
                row for row in admitted
                if self._authoritative_job_key(row) not in excluded
            ),
            None,
        )
        if job is None:
            return None
        session_id = job.get("session_id")
        if isinstance(session_id, str) and session_lifecycle.is_tombstoned(session_id):
            self.retire_session_artifact_work(session_id)
            return False
        key = self._authoritative_job_key(job)
        if key is None or key in self._durable_mt_claimed:
            return None
        if not source_digest_matches(job):
            print(
                f"[sidecar] deferred MT row {job.get('job_id')} failed its "
                f"frozen source digest; refusing to resume it",
                flush=True,
            )
            return None
        return job

    def _note_authoritative_mt_channel(self, job):
        # Advisory scheduling state must never strand an authoritative claim.
        channel = "system" if job.get("channel") == "system" else "mic"
        self._mt_channel_cursor_fallback = channel
        connection = None
        try:
            connection = sqlite3.connect(self._authoritative_mt_fairness_path(), timeout=0.05)
            connection.execute(
                "CREATE TABLE IF NOT EXISTS mt_channel_cursor ("
                "singleton INTEGER PRIMARY KEY CHECK(singleton=1),channel TEXT NOT NULL)"
            )
            connection.execute(
                "INSERT OR REPLACE INTO mt_channel_cursor VALUES(1,?)", (channel,)
            )
            connection.commit()
            self._mt_channel_cursor_fallback = None
        except (OSError, sqlite3.Error) as exc:
            print(f"[sidecar] MT scheduling cursor not persisted: {exc}", flush=True)
        finally:
            if connection is not None:
                connection.close()

    def claim_authoritative_mt_before(self, token, excluded_keys=None):
        """Claim the next fair lane head ahead of the hot ``token``.

        ``False`` is the fail-closed/not-yet-indexed sentinel; ``None`` means
        the token itself is the oldest row and may be served.
        """
        wanted = self._authoritative_job_key(token)
        if wanted is None:
            return False
        with self._durable_mt_lock:
            try:
                scan = self._scan_persisted_mt_backlog(
                    excluded_admitted_keys=excluded_keys,
                    terminal_probe_key=wanted,
                )
            except (OSError, sqlite3.Error, _main.SessionPersistenceError):
                return False
            if not scan.get("scan_complete"):
                return False
            rows = scan.get("admitted_rows") or []
            if wanted in scan.get("terminal_keys", set()):
                return True
            if not rows:
                return False
            excluded = set(excluded_keys or ())
            job = next(
                (
                    row for row in rows
                    if self._authoritative_job_key(row) not in excluded
                ),
                None,
            )
            if job is None:
                return None
            session_id = job.get("session_id")
            if isinstance(session_id, str) and session_lifecycle.is_tombstoned(
                session_id
            ):
                self.retire_session_artifact_work(session_id)
                return False
            key = self._authoritative_job_key(job)
            if key == wanted:
                return None
            if key is None:
                return False
            if key in self._durable_mt_claimed:
                hot = getattr(self, "_durable_mt_hot", {}).get(key)
                if hot is None or not source_digest_matches(hot):
                    return False
                self._note_authoritative_mt_channel(hot)
                return dict(hot)
            if not source_digest_matches(job):
                return False
            self._note_authoritative_mt_channel(job)
            self._durable_mt_claimed.add(key)
            return job

    def has_authoritative_mt(self) -> bool:
        """O(1) recovery hint; journal scans run only off event-loop paths."""
        with self._durable_mt_lock:
            return bool(
                getattr(self, "_authoritative_mt_recovery_pending", True)
                or self._durable_mt_claimed
                or getattr(self, "_durable_mt_hot", {})
            )

    def claim_reserved_authoritative_mt(self, token):
        """Load one exact ``(session_id, job_id)`` hot-queue reservation."""
        key = self._authoritative_job_key(token)
        if key is None:
            return None
        with self._durable_mt_lock:
            if key not in self._durable_mt_claimed:
                return None
            job = self._pending_authoritative_mt_locked(advance=True, wanted_key=key)
            if isinstance(job, dict):
                self._note_authoritative_mt_channel(job)
            return job

    def claim_authoritative_mt(self, excluded_keys=None):
        """Claim the next fair durable lane head without removing it.

        Completion appends to deferred_jobs.done.jsonl; a crash before that
        append makes the row eligible again on restart.
        """
        with self._durable_mt_lock:
            job = self._pending_authoritative_mt_locked(
                advance=True, excluded_keys=excluded_keys
            )
            if job is False:
                return False
            if job is None:
                return None
            key = self._authoritative_job_key(job)
            if key is None:
                return None
            self._note_authoritative_mt_channel(job)
            self._durable_mt_claimed.add(key)
            return job

    def _mark_deferred_job_done(self, job: dict):
        session_id = job.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            return False
        try:
            with session_lifecycle.artifact_producer(session_id):
                return self._mark_deferred_job_done_admitted(job)
        except session_lifecycle.SessionPurged:
            return False

    def _mark_deferred_job_done_admitted(self, job: dict):
        session_id, job_id = job.get("session_id"), job.get("job_id")
        if not session_id or not job_id:
            return False
        claim_key = (str(session_id), str(job_id))

        def defer_completion_for_retry() -> bool:
            """Return ownership to the journal after a nonterminal attempt.

            The hot-queue token has already been consumed before completion
            is attempted.  Retaining its volatile claim on any fail-closed
            path would make the durable scanner suppress the only remaining
            copy forever.  The fsynced admission is the retry authority.
            """
            with self._durable_mt_lock:
                self._durable_mt_claimed.discard(claim_key)
                getattr(self, "_durable_mt_hot", {}).pop(claim_key, None)
                self._authoritative_mt_recovery_pending = True
            return False

        directory, _, done_path = self._deferred_paths(str(session_id))
        if not os.path.isdir(directory):
            return defer_completion_for_retry()
        marker_confirmed = False
        newly_done = False
        try:
            with self._durable_mt_lock:
                # A bounded pass can expire or lose a transient SQLite race.
                # Give its saved cursor one more pass before deferring this
                # exact completion to the background recovery loop.
                scan = self._scan_persisted_mt_backlog()
                if not scan.get("scan_complete"):
                    scan = self._scan_persisted_mt_backlog()
                    if not scan.get("scan_complete"):
                        return defer_completion_for_retry()
                # Completion is a set transition, not an event counter. Check
                # and append under the same session ownership lock used by
                # stable scanners so retries (especially durable-admission
                # retries) never create duplicate physical done rows.
                with _main.session_recovery.admitted_mt_ownership_fence(directory):
                    index_path = os.path.join(
                        _main._sessions_base(), ".mt_backlog_scan.v2.sqlite3"
                    )
                    conn = sqlite3.connect(index_path, timeout=0.0)
                    try:
                        pending = conn.execute(
                            "SELECT unresolved,order_class,completion_contract,"
                            "source_text,direction FROM pending_jobs "
                            "WHERE session_id=? AND job_id=?",
                            (str(session_id), str(job_id)),
                        ).fetchone()
                        prior_done = conn.execute(
                            "SELECT completion_contract,outcome,"
                            "result_bundle_sha256,manifest_sha256 FROM "
                            "done_jobs WHERE session_id=? AND job_id=?",
                            (str(session_id), str(job_id)),
                        ).fetchone()
                        meta = conn.execute(
                            "SELECT inode,offset FROM scan_meta WHERE path=?",
                            (done_path,),
                        ).fetchone()
                    finally:
                        conn.close()
                    if pending is None:
                        return defer_completion_for_retry()
                    admission = {
                        "session_id": str(session_id),
                        "job_id": str(job_id),
                        "completion_contract": pending[2],
                        "text": pending[3],
                        "direction": pending[4],
                    }
                    if (
                        job.get("text") != admission["text"]
                        or job.get("direction") != admission["direction"]
                    ):
                        return defer_completion_for_retry()
                    if (
                        admission["completion_contract"]
                        == AUTHORITATIVE_RESULT_COMPLETION_CONTRACT
                    ):
                        completion = {
                            "job_id": str(job_id),
                            "completed_at": time.time(),
                            "completion_contract": AUTHORITATIVE_RESULT_COMPLETION_CONTRACT,
                            "outcome": "authoritative_result",
                            "result_bundle_sha256": job.get("result_bundle_sha256"),
                            "manifest_sha256": job.get("manifest_sha256"),
                        }
                    elif admission["completion_contract"] is None:
                        completion = {
                            "job_id": str(job_id),
                            "completed_at": time.time(),
                            "completion_contract": _main.session_recovery.LEGACY_MT_COMPLETION_CONTRACT,
                            "outcome": "legacy_compatibility",
                        }
                    else:
                        return defer_completion_for_retry()

                    def completion_valid(candidate: dict) -> bool:
                        return _main.session_recovery._deferred_mt_completion_is_valid(
                            directory, admission, candidate
                        )

                    if not completion_valid(completion):
                        # For v1 this proves the result DB and both projections,
                        # not merely that the caller supplied two digest-shaped
                        # strings. Invalid/empty translations remain retryable.
                        return defer_completion_for_retry()
                    indexed = None
                    if prior_done is not None:
                        candidate = {
                            "job_id": str(job_id),
                            "completion_contract": prior_done[0],
                            "outcome": prior_done[1],
                            "result_bundle_sha256": prior_done[2],
                            "manifest_sha256": prior_done[3],
                        }
                        if completion_valid(candidate):
                            indexed = candidate
                    # Close the small scan->ownership race without a full-file
                    # read: inspect only bytes appended after the index's
                    # stable cursor. This also preserves physical idempotence
                    # if a prior writer appended the JSONL marker but crashed
                    # before updating SQLite.
                    indexed_position = None
                    if indexed is None and os.path.isfile(done_path):
                        metadata = os.stat(done_path)
                        if meta is None or int(meta[0]) != int(metadata.st_ino):
                            return defer_completion_for_retry()
                        cursor = int(meta[1])
                        rows_left = max(1, _main.MT_BACKLOG_SCAN_MAX_ROWS)
                        bytes_left = max(1024, _main.MT_BACKLOG_SCAN_MAX_BYTES)
                        tail_deadline = time.monotonic() + max(
                            0.01, _main.MT_BACKLOG_SCAN_MAX_SEC
                        )
                        with open(done_path, "rb") as tail:
                            tail.seek(cursor)
                            while (
                                tail.tell() < metadata.st_size
                                and rows_left > 0
                                and bytes_left > 0
                                and time.monotonic() < tail_deadline
                            ):
                                position = tail.tell()
                                raw = tail.readline(min(bytes_left, 1024 * 1024) + 1)
                                if not raw.endswith(b"\n"):
                                    return defer_completion_for_retry()
                                rows_left -= 1
                                bytes_left -= len(raw)
                                try:
                                    tail_row = json.loads(raw.decode("utf-8"))
                                except (UnicodeDecodeError, json.JSONDecodeError):
                                    return defer_completion_for_retry()
                                if tail_row.get("job_id") == str(
                                    job_id
                                ) and completion_valid(tail_row):
                                    indexed = tail_row
                                    indexed_position = position
                                    break
                            if indexed is None and tail.tell() < metadata.st_size:
                                return defer_completion_for_retry()
                    if indexed is None:
                        _main.session_recovery._append_pending_final_ownership_row(
                            directory,
                            _main.session_recovery.DEFERRED_JOBS_DONE_JOURNAL,
                            completion,
                            lock_held=True,
                        )
                        indexed = completion
                        indexed_position = int(meta[1]) if meta is not None else 0
                        newly_done = True
                    marker_confirmed = True
                    if prior_done is None or indexed_position is not None:
                        # Publish the marker to the bounded index before
                        # releasing the ownership lock. A concurrent retry
                        # therefore observes the set transition and cannot
                        # append a second physical row.
                        conn = sqlite3.connect(index_path, timeout=0.0)
                        try:
                            pending = conn.execute(
                                "SELECT unresolved,order_class FROM "
                                "pending_jobs WHERE session_id=? AND job_id=?",
                                (str(session_id), str(job_id)),
                            ).fetchone()
                            conn.execute(
                                "INSERT INTO done_jobs "
                                "(session_id,job_id,path,position,"
                                "completion_contract,outcome,"
                                "result_bundle_sha256,manifest_sha256) "
                                "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT("
                                "session_id,job_id) DO UPDATE SET path=excluded.path,"
                                "position=excluded.position,completion_contract="
                                "excluded.completion_contract,outcome=excluded.outcome,"
                                "result_bundle_sha256=excluded.result_bundle_sha256,"
                                "manifest_sha256=excluded.manifest_sha256",
                                (
                                    str(session_id),
                                    str(job_id),
                                    done_path,
                                    int(indexed_position or 0),
                                    indexed.get("completion_contract"),
                                    indexed.get("outcome"),
                                    indexed.get("result_bundle_sha256"),
                                    indexed.get("manifest_sha256"),
                                ),
                            )
                            if pending is not None and int(pending[0]) == 1:
                                conn.execute(
                                    "UPDATE pending_jobs SET unresolved=0 "
                                    "WHERE session_id=? AND job_id=?",
                                    (str(session_id), str(job_id)),
                                )
                                if int(pending[1]) == 0:
                                    legacy = conn.execute(
                                        "SELECT unresolved_count FROM "
                                        "legacy_unresolved WHERE session_id=?",
                                        (str(session_id),),
                                    ).fetchone()
                                    if legacy is not None and int(legacy[0]) <= 1:
                                        conn.execute(
                                            "DELETE FROM legacy_unresolved "
                                            "WHERE session_id=?",
                                            (str(session_id),),
                                        )
                                    elif legacy is not None:
                                        conn.execute(
                                            "UPDATE legacy_unresolved SET "
                                            "unresolved_count=unresolved_count-1 "
                                            "WHERE session_id=?",
                                            (str(session_id),),
                                        )
                            # Do not advance ``scan_meta`` here. The bounded
                            # tail check above validates rows appended after
                            # the last scan only to deduplicate *this* job; it
                            # does not publish every observed completion into
                            # ``done_jobs``. Keeping the prior cursor makes the
                            # normal scanner ingest those rows (including this
                            # marker) instead of silently skipping a recovery
                            # writer's completion that raced this attempt.
                            conn.commit()
                        finally:
                            conn.close()
                # Do not publish a terminal bit until the authoritative append
                # above has succeeded. The next bounded scan indexes the new
                # marker; physical idempotence remains stable across retries.
                self._durable_mt_claimed.discard((str(session_id), str(job_id)))
                getattr(self, "_durable_mt_hot", {}).pop(
                    (str(session_id), str(job_id)), None
                )
                self.clear_authoritative_mt_failure(job)
                conn = sqlite3.connect(index_path, timeout=0.0)
                try:
                    still_pending = conn.execute(
                        "SELECT 1 FROM pending_jobs INDEXED BY "
                        "pending_select_fifo WHERE unresolved=1 "
                        "AND durable_admission=1 LIMIT 1"
                    ).fetchone()
                finally:
                    conn.close()
                self._authoritative_mt_recovery_pending = still_pending is not None
        except (OSError, sqlite3.Error, _main.SessionPersistenceError) as exc:
            if not marker_confirmed:
                print(f"[sidecar] failed to mark deferred MT complete: {exc}", flush=True)
                return defer_completion_for_retry()
            # The verified journal marker is already durable. Let the scan
            # repair its index without turning a committed caption into an error.
            print(f"[sidecar] deferred MT completion index will refresh: {type(exc).__name__}", flush=True)
            defer_completion_for_retry()

        key = JobSchedulerMixin._mt_backlog_key(job)
        if key is not None and hasattr(self, "_mt_backlog_lock"):
            JobSchedulerMixin._ensure_mt_backlog_tracking(self)
            with self._mt_backlog_lock:
                self._remember_mt_terminal_locked(key)
                self._mt_backlog_durable_keys.discard(key)
                self._mt_backlog_inflight_keys.discard(key)
                kept = _main.collections.deque()
                for queued in self.mt_backlog:
                    queued_key = self._mt_backlog_key(queued)
                    if queued_key == key:
                        self._mt_backlog_queued_keys.discard(queued_key)
                    else:
                        kept.append(queued)
                self.mt_backlog = kept
                self._mt_backlog_mutation_generation += 1
        resource_deferred_id = job.get("_resource_deferred_job_id")
        if resource_deferred_id and newly_done:
            self.resource_arbiter.resolve_deferred(str(resource_deferred_id))
        return True

    # --- Health protocol (ADDITIVE — `status` message semantics unchanged) ---
