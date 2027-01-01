"""
Malbit sidecar - session lifecycle / durable journal / crash-recovery layer.

MOD.002 (Wave 5 module decomposition): pure extraction from main.py. This
module holds the on-disk session recorder hierarchy (`SessionRecorder`, the
disk-backed/journaled `DurableSessionRecorder`), the startup crash-recovery
functions (`recover_durable_sessions`, `recover_orphaned_sessions`), the
pending-final-job journal (`_pending_final_paths`, `_read_pending_final_jobs`,
and `SessionRecoveryMixin.journal_pending_final_job` /
`.resolve_pending_final_job`), and the Stop/seal/finalize state machine
(`SessionRecoveryMixin._durable_capture_end_sample`,
`._has_durable_capture_session`, `._wait_for_capture_helpers`,
`._finalize_detached_session`, `._detach_sealed_session`,
`._finish_stop_teardown`) -- exactly the set MOD.001's docstring flagged as
left for this track. `SessionRecoveryMixin` is a mixin `SidecarServer`
inherits from (alongside `protocol_handlers.ProtocolHandlerMixin`);
`SidecarServer`/`Pipeline` (main.py) remain the composition root and still
own every piece of state these methods read/mutate (`self.active_recorder`,
`self.pipeline`, the `_capture_*`/`_session_finalizers`/`_sealed_sessions`
bookkeeping, etc.). MOD.003 (jobs/scheduler) is expected to extract next what
is deliberately NOT moved here: `stage_authoritative_mt`,
`reserve_authoritative_mt`, `release_authoritative_mt`,
`claim_reserved_authoritative_mt`, `claim_authoritative_mt`,
`_mark_deferred_job_done`, `_persist_deferred_job`,
`_load_persisted_mt_backlog`, `_deferred_paths`, and the rest of
SidecarServer's MT-backlog/deferred-job machinery, all of which stay on
SidecarServer in main.py. Every method/class below is a byte-for-byte
relocation of what used to live directly in main.py; no control flow,
ordering, or return value was changed.

Import-cycle note: main.py imports this module (see the `import
session_recovery` line placed immediately after `SessionPersistenceError`/
`SessionRecorder`/`DurableSessionRecorder`/the recovery functions used to be
defined -- i.e. right after every module-level constant this module's class
bodies need (`SESSION_SAMPLE_RATE`, `DEBUG`, `DEFAULT_SPEAKER`,
`_color_for_speaker_label`, `_recordings_base`, `_sessions_base`) is already
defined, and well before `Pipeline`/`SidecarServer` are), and this module
needs a way back to main.py's namespace for the handful of names that are
only defined later in main.py (`Pipeline`, `UNLOAD_ON_STOP`) or that are
reassigned at runtime (`_RECORDER`). Exactly like protocol_handlers.py
(MOD.001), it deliberately does NOT get there via a plain `import main`: see
protocol_handlers.py's module docstring for the full rationale (main.py is
normally launched directly, `python3 sidecar/main.py` / `python -u main.py`,
in which case Python runs it as `__main__` and never registers it in
`sys.modules["main"]`, so a bare `import main` here would import main.py a
SECOND time and crash on a partially-initialized module). Instead, main.py
hands this module a reference to itself via `bind_main_module()`, called
right after `import session_recovery`.

Every main.py-defined name used below that is either (a) reassigned at
runtime (`_RECORDER`, rotated by `_detach_sealed_session` on every sealed
session) or (b) reachable only later in main.py's module body (`Pipeline`,
`UNLOAD_ON_STOP`) or (c) a value existing tests are known to monkeypatch
(`DEBUG`, `Pipeline`) is accessed as `_main.<name>` (attribute lookup on the
live module object, at call time) rather than via `from main import <name>`
-- an independent, frozen import-time snapshot would miss a later
reassignment and would leave a test's `monkeypatch.setattr(main, ...)`
invisible to this module. `SESSION_SAMPLE_RATE`, `DEFAULT_SPEAKER`, and
`_recordings_base`/`_sessions_base`/`_color_for_speaker_label` are true
invariants (assigned exactly once, at main.py import time, never reassigned,
never monkeypatched by any test in sidecar/tests/) that are also evaluated
inside `DurableSessionRecorder`'s own class body -- which runs to completion
during `import session_recovery` itself, i.e. strictly BEFORE main.py's
subsequent `bind_main_module()` call can run. `_main.<name>` cannot work
there (`_main` is still unset), so `SESSION_SAMPLE_RATE` is duplicated here
as a plain module constant (identical value/meaning to main.SESSION_SAMPLE_RATE)
instead; `_find_ffmpeg` is likewise re-imported directly from ffmpeg_util
(a pure library function, independent of main.py's state either way).
"""

import asyncio
import collections
import config
import copy
import contextlib
import contextvars
import dataclasses
import enum
import errno
import functools
import hashlib
import hmac
import json
import io
import math
import os
from startup_context import get_startup_context
import re
import shutil
import sqlite3
import stat
import sys
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path

from malbit_config import diarization_enabled, get_config

import asr_lineage

try:  # POSIX production path; Windows keeps the in-process serialization.
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None
try:  # pragma: no cover - imported only on Windows
    import msvcrt as _msvcrt
except ImportError:
    _msvcrt = None

import numpy as np

import datetime as _datetime
import subprocess as _subprocess
import wave as _wave

from asr_diagnostics import JOURNAL_NAME as _ASR_DROPS_JOURNAL_NAME
from error_registry import error_message
from ffmpeg_util import find_ffmpeg as _find_ffmpeg
from pcm import CanonicalPCM16

# 2026-08-06 audit (E-10): one pure function, for the divergence add_utterance
# persists below. verify_sampler imports stt (cheap, no cycle) and nothing from
# main.py or this module, so this edge is safe to take at import time.
from verify_sampler import draft_final_divergence as _draft_final_divergence
import meeting_export
import notes_export
import session_purge
import session_lifecycle
import helper_spool
import capture_durability
import capture_hwm
from incident_log import append_capture_incident


def _retention_sweep_failure_summary() -> dict[str, object]:
    """Fixed wire sentinel for one failed scheduled cleanup operation.

    The single failed unit is the sweep operation, not an invented meeting.
    No session identity, path, exception, or partial inventory crosses the
    wire.  Its counts intentionally satisfy the public report-summary schema
    so the existing client can render the bounded automatic-retry notice.
    """
    return {
        "session_count": 1,
        "successful_session_count": 0,
        "failed_session_count": 1,
        "total_bytes": 0,
        "artifact_path_count": 0,
        "artifact_class_counts": {},
    }


_HELPER_SPOOL_NAME = re.compile(r"^(mic|system)-epoch-(\d+)\.pcm$")
_HELPER_MARKER_NAME = re.compile(r"^(mic|system)-reconciled\.json$")


def _atomic_publish_reconciled_pcm(path: str, chunks) -> tuple[str, int]:
    """Stream rebuilt canonical PCM into one fsynced atomic replacement."""

    directory = os.path.dirname(path)
    temporary = os.path.join(
        directory, f".{os.path.basename(path)}.helper-spool-{uuid.uuid4()}.tmp"
    )
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor = os.open(temporary, flags, 0o600)
    digest = hashlib.sha256()
    byte_count = 0
    try:
        for chunk in chunks:
            view = memoryview(chunk)
            offset = 0
            while offset < len(view):
                written = os.write(descriptor, view[offset:])
                if written <= 0:
                    raise OSError("reconciled PCM write made no progress")
                offset += written
            digest.update(view)
            byte_count += len(view)
        os.fsync(descriptor)
    except Exception:
        os.close(descriptor)
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    os.close(descriptor)
    try:
        os.replace(temporary, path)
        dir_fd = os.open(directory, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return digest.hexdigest(), byte_count


def _verified_helper_cleanup_marker(
    directory: str,
    spool_dir: str,
    session_id: str,
    source: str,
) -> dict | None:
    """Revalidate a prior clean spool publication after redundant cleanup.

    A clean reconciliation durably writes ``<source>-reconciled.json`` before
    removing PCM/index spool copies.  Stop may still fail after that point and
    retry.  The marker plus an exact canonical length/hash is therefore the
    durable retry authority; absence returns ``None`` while malformed or stale
    evidence returns an explicit blocking outcome.
    """
    marker_path = os.path.join(spool_dir, f"{source}-reconciled.json")
    if not os.path.lexists(marker_path):
        return None

    def blocked(detail: str) -> dict:
        reason = f"helper_spool_reconciliation_marker_invalid:{detail}"
        return {
            "present": True,
            "complete": False,
            "published": False,
            "verified": False,
            "stream_epochs": [],
            "sample_count": 0,
            "degraded_reasons": [reason],
            "publication_blockers": [reason],
            "observations": [],
        }

    descriptor = None
    try:
        info = os.lstat(marker_path)
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            return blocked("marker_not_regular")
        if info.st_size <= 0 or info.st_size > 1024 * 1024:
            return blocked("marker_size_invalid")
        descriptor = os.open(
            marker_path,
            os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_dev != info.st_dev
            or opened.st_ino != info.st_ino
            or opened.st_size != info.st_size
        ):
            return blocked("marker_identity_changed")
        payload = bytearray()
        while len(payload) < opened.st_size:
            chunk = os.read(descriptor, opened.st_size - len(payload))
            if not chunk:
                break
            payload.extend(chunk)
        if len(payload) != opened.st_size:
            return blocked("marker_read_short")
        marker = json.loads(bytes(payload).decode("utf-8"))
        if not isinstance(marker, dict):
            return blocked("marker_not_object")
        stream_epochs = marker.get("stream_epochs")
        sample_count = marker.get("sample_count")
        digest = marker.get("canonical_sha256")
        if (
            marker.get("schema_version") != 1
            or marker.get("session_id") != session_id
            or marker.get("source") != source
            or marker.get("cleanup")
            != "canonical_verified_before_redundant_spool_removal"
            or not isinstance(stream_epochs, list)
            or not stream_epochs
            or any(not isinstance(epoch, int) or epoch < 0 for epoch in stream_epochs)
            or len(set(stream_epochs)) != len(stream_epochs)
            or not isinstance(sample_count, int)
            or sample_count <= 0
            or not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        ):
            return blocked("marker_fields_invalid")
        canonical_path = os.path.join(directory, f"{source}.pcm")
        actual_digest = helper_spool.hash_regular_file(
            canonical_path,
            expected_size=sample_count * helper_spool.SAMPLE_BYTES,
        )
        if actual_digest != digest:
            return blocked("canonical_digest_mismatch")
        return {
            "present": True,
            "complete": True,
            "published": False,
            "verified": True,
            "stream_epochs": list(stream_epochs),
            "sample_count": sample_count,
            "sha256": digest,
            "degraded_reasons": [],
            "publication_blockers": [],
            "observations": ["verified_reconciliation_marker"],
            "spool_redundant_removed": True,
            "spool_evidence_marker": os.path.basename(marker_path),
        }
    except (OSError, ValueError, UnicodeError, helper_spool.HelperSpoolError) as exc:
        return blocked(type(exc).__name__)
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass


def _inspect_anchored_helper_spool_epoch(
    pcm_path: str,
    *,
    session_id: str,
    source: str,
    stream_epoch: int,
) -> helper_spool.HelperSpoolEpochInspection:
    """Inspect one spool already confined by the recovery directory anchor.

    ``helper_spool.inspect_helper_spool_epoch`` deliberately requires the
    session UUID to be the pathname's parent name. Descriptor-backed recovery
    uses Linux ``/proc/self/fd`` or macOS ``/.vol/<device>/<inode>`` instead,
    so that lexical check cannot express the stronger inode confinement. Keep
    the byte/ledger validation identical while replacing only that path-shape
    precondition with checks against the already-anchored hierarchy.
    """
    path = Path(pcm_path)
    expected_name = f"{source}-epoch-{stream_epoch}.pcm"
    try:
        canonical_session_id = str(uuid.UUID(session_id)) == session_id
    except (ValueError, AttributeError, TypeError):
        canonical_session_id = False
    if (
        not canonical_session_id
        or not path.is_absolute()
        or not _is_descriptor_recovery_path(str(path.parent.parent))
        or source not in {"mic", "system"}
        or not isinstance(stream_epoch, int)
        or isinstance(stream_epoch, bool)
        or stream_epoch < 0
        or path.name != expected_name
        or path.parent.name != "helper-spool"
    ):
        raise helper_spool.HelperSpoolError("anchored helper spool request is invalid")
    root_descriptor = os.open(
        path.parent.parent,
        os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_DIRECTORY", 0),
    )
    try:
        if not stat.S_ISDIR(os.fstat(root_descriptor).st_mode):
            raise helper_spool.HelperSpoolError(
                "anchored helper spool session is not a directory"
            )
    finally:
        os.close(root_descriptor)
    helper_spool._require_safe_directory(path.parent, "helper-spool directory")

    pcm_identity, digest = helper_spool._hash_regular_stream(path, "PCM spool")
    index_path = Path(f"{path}.frames")
    ledger_path = Path(f"{path}.ledger.json")
    reasons: list[str] = []
    if pcm_identity.size % helper_spool.SAMPLE_BYTES:
        reasons.append("odd_pcm_tail:1_byte")
    try:
        index = helper_spool._inspect_index_stream(
            index_path, pcm_byte_count=pcm_identity.size
        )
    except helper_spool.HelperSpoolError as exc:
        if "is missing" not in str(exc):
            raise
        reasons.append("index_missing")
        if pcm_identity.size:
            reasons.append(f"unindexed_pcm_tail:{pcm_identity.size}_bytes")
        index = None
    ledger_body, ledger_identity = helper_spool._read_small_regular(
        ledger_path, "capture spool ledger", optional=True
    )
    ledger = helper_spool._load_ledger(ledger_body, reasons)
    ledger_reasons, observations = helper_spool._validate_ledger_inspection(
        ledger,
        session_id=session_id,
        source=source,
        stream_epoch=stream_epoch,
        pcm_byte_count=pcm_identity.size,
        frame_count=index.frame_count if index else 0,
        first_capture_time_100ns=(index.first_capture_time_100ns if index else None),
        last_capture_time_100ns=(index.last_capture_time_100ns if index else None),
        digest=digest,
    )
    if index:
        reasons.extend(index.reasons)
    reasons.extend(ledger_reasons)
    reasons.extend(helper_spool._native_budget_authority_reasons(path, ledger))
    reasons.extend(helper_spool._ledger_index_authority_reasons(
        ledger, index.sha256 if index else None,
    ))
    degraded = helper_spool._unique(reasons)
    return helper_spool.HelperSpoolEpochInspection(
        session_id=session_id,
        source=source,
        stream_epoch=stream_epoch,
        pcm_path=path,
        index_path=index_path,
        ledger_path=ledger_path,
        pcm_identity=pcm_identity,
        index_identity=index.identity if index else None,
        ledger_identity=ledger_identity,
        pcm_byte_count=pcm_identity.size,
        frame_count=index.frame_count if index else 0,
        indexed_sample_count=index.indexed_sample_count if index else 0,
        first_capture_time_100ns=(index.first_capture_time_100ns if index else None),
        last_capture_time_100ns=(index.last_capture_time_100ns if index else None),
        sha256=digest,
        index_sha256=index.sha256 if index else None,
        ledger_sha256=hashlib.sha256(ledger_body).hexdigest() if ledger_body is not None else None,
        ledger=ledger,
        degraded_reasons=degraded,
        publication_blockers=helper_spool._publication_blockers(degraded),
        observations=helper_spool._unique(observations),
    )


def reconcile_native_helper_spools(
    directory: str,
    session_id: str,
    sources: set[str] | tuple[str, ...] | list[str] | None = None,
) -> dict[str, dict]:
    """Validate all helper epochs and atomically repair canonical channels.

    Helper artifacts are read-only authorities during validation/publication.
    A canonical file is replaced only when every indexed byte for that source
    is exact and the shared mic/system capture-clock origin is known.
    Unclean-but-complete epochs can recover audio while retaining full spool
    evidence; corruption, truncation, coordinate gaps/overlaps, and digest
    conflicts block publish.  Only clean, fully verified source sets get a
    durable evidence marker and redundant helper PCM/index cleanup.
    """

    spool_dir = os.path.join(directory, "helper-spool")
    if not os.path.isdir(spool_dir) or os.path.islink(spool_dir):
        return {}
    _refuse_helper_publication_over_capture_hwm(directory)
    names = sorted(os.listdir(spool_dir))
    caller_requested = {
        source for source in set(sources or ()) if source in {"mic", "system"}
    }
    discovered: dict[str, list[tuple[int, str]]] = {"mic": [], "system": []}
    marker_name_sources = set()
    for name in names:
        match = _HELPER_SPOOL_NAME.fullmatch(name)
        if match is not None:
            source, epoch_text = match.groups()
            discovered[source].append((int(epoch_text), os.path.join(spool_dir, name)))
            continue
        marker_match = _HELPER_MARKER_NAME.fullmatch(name)
        if marker_match is not None:
            marker_name_sources.add(marker_match.group(1))
    raw_sources = {source for source, rows in discovered.items() if rows}

    def blocked_cohort(blocked_sources: set[str], detail: str) -> dict[str, dict]:
        blocked_sources = blocked_sources or {"mic", "system"}
        return {
            source: {
                "present": True,
                "complete": False,
                "published": False,
                "verified": False,
                "stream_epochs": [],
                "sample_count": 0,
                "degraded_reasons": [detail],
                "publication_blockers": [detail],
                "observations": [],
            }
            for source in sorted(blocked_sources)
            if source in {"mic", "system"}
        }

    cohort_path = os.path.join(spool_dir, helper_spool.RECONCILIATION_COHORT_NAME)
    cohort_present = os.path.lexists(cohort_path)
    try:
        cohort_sources = helper_spool.reconciliation_cohort_sources(
            spool_dir, session_id=session_id
        )
    except helper_spool.HelperSpoolError as exc:
        return blocked_cohort(
            # A present but unreadable cohort may already have authorized a
            # partial dual cleanup in a prior process. Its source inventory is
            # unknowable, so conservatively fence both lanes rather than let a
            # missing peer disappear from startup eligibility.
            {"mic", "system"}
            if cohort_present
            else (caller_requested | raw_sources | marker_name_sources),
            f"helper_reconciliation_cohort_invalid:{exc}",
        )
    try:
        marker_expected_sources = helper_spool.reconciliation_marker_expected_sources(
            spool_dir, session_id=session_id
        )
    except helper_spool.HelperSpoolError as exc:
        return blocked_cohort(
            caller_requested
            | raw_sources
            | marker_name_sources
            | set(cohort_sources or ()),
            f"helper_reconciliation_marker_invalid:{exc}",
        )

    requested = (
        caller_requested
        | raw_sources
        | marker_name_sources
        | marker_expected_sources
        | set(cohort_sources or ())
    )
    if cohort_present:
        if cohort_sources is None:
            return blocked_cohort(
                requested, "helper_reconciliation_cohort_missing_identity"
            )
        if caller_requested and caller_requested != set(cohort_sources):
            return blocked_cohort(
                caller_requested | set(cohort_sources),
                "helper_reconciliation_requested_source_subset",
            )
        if requested != set(cohort_sources):
            return blocked_cohort(
                requested | set(cohort_sources),
                "helper_reconciliation_requested_source_set_conflicts_with_cohort",
            )
        try:
            _refuse_helper_publication_over_capture_hwm(directory)
            cohort_outcomes = helper_spool.reconcile_verified_helper_cohort(
                spool_dir, session_id=session_id, requested_sources=cohort_sources
            )
        except helper_spool.HelperSpoolError as exc:
            return blocked_cohort(
                requested | set(cohort_sources),
                f"helper_reconciliation_cohort_invalid:{exc}",
            )
        if cohort_outcomes is None:
            return blocked_cohort(requested, "helper_reconciliation_cohort_disappeared")
        return cohort_outcomes

    # New cohort-bound markers may be partially published only while every raw
    # source is still intact (cohort publication precedes all unlink). In that
    # safe prefix, re-plan the complete expected set and overwrite the partial
    # markers. Any missing peer is legacy/invalid partial cleanup and blocks.
    if marker_expected_sources and not marker_expected_sources.issubset(
        raw_sources | marker_name_sources
    ):
        return blocked_cohort(
            requested, "helper_reconciliation_marker_source_set_incomplete"
        )
    if (
        len(requested) > 1
        and marker_name_sources
        and not requested.issubset(raw_sources)
    ):
        return blocked_cohort(
            requested, "helper_reconciliation_cohort_missing_for_partial_cleanup"
        )

    outcomes: dict[str, dict] = {}
    loaded: dict[str, list[helper_spool.HelperSpoolEpochInspection]] = {}
    for source in sorted(requested):
        if source not in {"mic", "system"}:
            continue
        rows = discovered.get(source) or []
        if not rows:
            marker_outcome = _verified_helper_cleanup_marker(
                directory, spool_dir, session_id, source
            )
            if marker_outcome is not None:
                outcomes[source] = marker_outcome
                continue
            outcomes[source] = {
                "present": False,
                "complete": False,
                "published": False,
                "verified": False,
                "stream_epochs": [],
                "sample_count": 0,
                "degraded_reasons": ["helper_spool_missing"],
                "publication_blockers": ["helper_spool_missing"],
                "observations": [],
            }
            continue
        epochs = []
        errors = []
        for epoch, path in rows:
            try:
                inspect_epoch = (
                    _inspect_anchored_helper_spool_epoch
                    if _is_descriptor_recovery_path(directory)
                    else helper_spool.inspect_helper_spool_epoch
                )
                epochs.append(
                    inspect_epoch(
                        path, session_id=session_id, source=source, stream_epoch=epoch
                    )
                )
            except helper_spool.HelperSpoolError as exc:
                errors.append(f"epoch_{epoch}:{exc}")
        if errors:
            outcomes[source] = {
                "present": True,
                "complete": False,
                "published": False,
                "verified": False,
                "stream_epochs": [epoch for epoch, _ in rows],
                "sample_count": 0,
                "degraded_reasons": errors,
                "publication_blockers": errors,
                "observations": [],
            }
        else:
            loaded[source] = epochs

    # AudioTimeline has one origin shared by both native channels.  If an
    # expected peer source is unavailable, publishing another source against
    # a guessed per-source origin would silently destroy dual alignment.
    if len(requested) > 1 and set(loaded) != requested:
        for source, epochs in loaded.items():
            outcomes[source] = {
                "present": True,
                "complete": False,
                "published": False,
                "verified": False,
                "stream_epochs": [epoch.stream_epoch for epoch in epochs],
                "sample_count": 0,
                "degraded_reasons": ["shared_capture_origin_unprovable"],
                "publication_blockers": ["shared_capture_origin_unprovable"],
                "observations": [],
            }
        return outcomes

    frame_times = [
        int(epoch.first_capture_time_100ns)
        for epochs in loaded.values()
        for epoch in epochs
        if epoch.frame_count and epoch.first_capture_time_100ns is not None
    ]
    shared_origin = min(frame_times) if frame_times else None
    plans: dict[str, helper_spool.HelperSpoolSourcePlan] = {}
    for source, epochs in sorted(loaded.items()):
        try:
            plans[source] = helper_spool.plan_helper_spool_source(
                epochs, origin_capture_time_100ns=shared_origin
            )
        except helper_spool.HelperSpoolError as exc:
            outcomes[source] = {
                "present": True,
                "complete": False,
                "published": False,
                "verified": False,
                "stream_epochs": [epoch.stream_epoch for epoch in epochs],
                "sample_count": 0,
                "degraded_reasons": [str(exc)],
                "publication_blockers": [str(exc)],
                "observations": [],
            }
    for source, plan in sorted(plans.items()):
        outcome = {
            "present": True,
            "complete": bool(plan.complete and plan.sample_count),
            "published": False,
            "verified": False,
            "stream_epochs": list(plan.stream_epochs),
            "sample_count": plan.sample_count,
            "origin_capture_time_100ns": plan.origin_capture_time_100ns,
            "degraded_reasons": list(plan.degraded_reasons),
            "publication_blockers": list(plan.publication_blockers),
            "observations": list(plan.observations),
        }
        if not plan.sample_count:
            outcome["publication_blockers"].append("helper_spool_has_no_indexed_audio")
            outcome["degraded_reasons"].append("helper_spool_has_no_indexed_audio")
        elif plan.complete:
            target = os.path.join(directory, f"{source}.pcm")
            try:
                expected_bytes = plan.sample_count * helper_spool.SAMPLE_BYTES
                direct_epoch = (
                    len(plan.epochs) == 1
                    and len(plan.segments) == 1
                    and plan.segments[0].path == plan.epochs[0].pcm_path
                    and plan.segments[0].offset == 0
                    and plan.segments[0].byte_count == plan.epochs[0].pcm_byte_count
                )
                equal = False
                digest = ""
                if direct_epoch and plan.epochs[0].clean and os.path.lexists(target):
                    # Clean single-epoch fast path: inspection already hashed
                    # the immutable spool, so hash only canonical instead of
                    # reading multi-gigabyte spool bytes a second time.
                    digest = plan.epochs[0].sha256
                    info = os.lstat(target)
                    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
                        raise helper_spool.HelperSpoolError(
                            "canonical PCM target is not a regular file"
                        )
                    if info.st_size == expected_bytes:
                        helper_spool.verify_plan_artifacts_unchanged(plan)
                        canonical_digest = helper_spool.hash_regular_file(
                            target, expected_size=expected_bytes
                        )
                        equal = canonical_digest == digest
                        if equal:
                            outcome["observations"].append(
                                "canonical_clean_ledger_fast_path"
                            )
                else:
                    equal, digest = helper_spool.compare_helper_spool_plan(plan, target)
                if not equal:
                    _refuse_helper_publication_over_capture_hwm(directory)
                    published_digest, published_bytes = _atomic_publish_reconciled_pcm(
                        target, helper_spool.iter_helper_spool_plan(plan)
                    )
                    if published_bytes != expected_bytes:
                        raise helper_spool.HelperSpoolError(
                            "canonical publication byte count mismatch"
                        )
                    canonical_digest = helper_spool.hash_regular_file(
                        target, expected_size=expected_bytes
                    )
                    if canonical_digest != published_digest:
                        raise helper_spool.HelperSpoolError(
                            "canonical publication digest verification failed"
                        )
                    digest = published_digest
                    outcome["published"] = True
                outcome["sha256"] = digest
                outcome["verified"] = True
            except (OSError, helper_spool.HelperSpoolError) as exc:
                outcome["complete"] = False
                outcome["publication_blockers"].append(
                    f"canonical_publication_failed:{exc}"
                )
                outcome["degraded_reasons"].append(
                    f"canonical_publication_failed:{exc}"
                )
        outcomes[source] = outcome

    # Spools are evidence until every requested channel is verified.  Only a
    # fully clean set gets a durable marker followed by redundant PCM/index
    # removal; any blocker or unclean EOS retains the complete spool set.
    cleanup_plans = [plans[source] for source in sorted(requested) if source in plans]
    cleanup_allowed = (
        bool(cleanup_plans)
        and len(cleanup_plans) == len(requested)
        and all(
            (outcomes.get(plan.source) or {}).get("verified") for plan in cleanup_plans
        )
        and all(not plan.degraded_reasons for plan in cleanup_plans)
    )
    if cleanup_allowed:
        try:
            markers = helper_spool.cleanup_verified_helper_spools(
                spool_dir,
                session_id=session_id,
                plans=cleanup_plans,
                canonical_sha256={
                    plan.source: str(outcomes[plan.source]["sha256"])
                    for plan in cleanup_plans
                },
            )
            for source, marker in markers.items():
                outcomes[source]["spool_redundant_removed"] = True
                outcomes[source]["spool_evidence_marker"] = marker
        except (OSError, helper_spool.HelperSpoolError) as exc:
            for plan in cleanup_plans:
                outcomes[plan.source]["spool_redundant_removed"] = False
                outcomes[plan.source]["observations"].append(
                    f"spool_cleanup_deferred:{exc}"
                )
    return outcomes


def _refuse_helper_publication_over_capture_hwm(directory: str) -> None:
    """Keep raw helper evidence from replacing HWM-owned canonical PCM.

    Protocol-v3's HWM authenticates the post-alignment canonical coordinate
    system.  Helper spools retain pre-alignment capture evidence, so even a
    clean helper digest cannot authorize whole-file publication over an HWM
    lane.  Check both at entry and immediately before each mutation to close
    the ordinary finalize/startup split and narrow a concurrent-owner race.
    """
    hwm_path = os.path.join(directory, capture_hwm.CAPTURE_HWM_FILENAME)
    if os.path.lexists(hwm_path):
        raise helper_spool.HelperSpoolError(
            "capture HWM owns canonical PCM; helper publication is forbidden"
        )


# F-09 (2026-08-08 audit): the ONE predicate for "is auto-summary on when
# MALBIT_AUTO_SUMMARY is unset?". Four sites in this file used to disagree
# (two `== "1"`/`!= "1"`, two `!= "0"`), which is how a fresh install could
# seed `summary: disabled` into the artifact ledger and then have seal
# schedule `post_jobs["summary"] = "deferred"` for the same session. Imported
# from storage_v3 (a leaf module session_v3_bridge already pulls in above) so
# the v2 recorder and the v3 mirror cannot drift apart again.
from storage_v3 import OPTIONAL_POST_JOBS, auto_summary_enabled, post_job_requested  # noqa: E402

# 2026-08-20 (HANDOFF.md action item A): the one existing flag-check helper
# archive_regen.py already defines for exactly this purpose (mirrors
# auto_summary_enabled's own "one predicate" rationale above) -- module-level
# import is safe here, archive_regen.py's own imports are stdlib-only.
from archive_regen import archive_regen_enabled  # noqa: E402

# Plan 16 (2026-08-19) §4, WP-VM4: the identical helper vad_recovery.py
# defines for MALBIT_VAD_RECOVERY (mirrors archive_regen_enabled's own
# truthy-parsing idiom, per that function's own docstring) -- module-level
# import is safe here too, vad_recovery.py's only non-stdlib import is
# asr_diagnostics, itself stdlib-only.
from vad_recovery import vad_recovery_enabled  # noqa: E402

# 2026-12-13: seal-time seed for the whole-recording re-decode job.
from full_retranscribe import seed_status as _full_retranscribe_seed_status  # noqa: E402

# 2026-08-20 (EX-2 wiring): the identical helper meeting_memory.py defines
# for MALBIT_MEETING_MEMORY (mirrors archive_regen_enabled/
# vad_recovery_enabled's own truthy-parsing idiom, per that function's own
# docstring) -- module-level import is safe here too: meeting_memory.py's own
# module docstring states it is "standalone by design... no module-level
# side effect at all", and its non-stdlib imports (minutes, ollama_client,
# summarize, platform_paths) are all already safe to import from this file
# (minutes.py in particular is already imported inside this module's own
# post-job commentary and by post_job_runner.py, which imports this module).
from meeting_memory import meeting_memory_enabled as meeting_memory_enabled  # noqa: E402

# Mirrors main.SESSION_SAMPLE_RATE (16 kHz mono end-to-end throughout the
# pipeline). Duplicated as a plain constant -- not `_main.SESSION_SAMPLE_RATE`
# -- because DurableSessionRecorder's class body (RING_SAMPLES/BLOCK_SAMPLES
# below) evaluates it at class-definition time, before main.py has had a
# chance to call bind_main_module(). See module docstring.
SESSION_SAMPLE_RATE = 16000

_main = None


def bind_main_module(module):
    """Called once by main.py, immediately after `import session_recovery`,
    with a reference to main.py's own module object (however it happens to
    be registered in sys.modules -- see the module docstring). Every
    `_main.<name>` lookup below then reads main.py's live, current namespace,
    including any later reassignment (`_RECORDER`) or test monkeypatch
    (`Pipeline`, `DEBUG`)."""
    global _main
    _main = module


class SessionPersistenceError(RuntimeError):
    """A durable session artifact could not be flushed to disk."""


class InsufficientCaptureStorage(SessionPersistenceError):
    """The recording volume is below the required free capacity at Start."""


class CanonicalAppendDisposition(enum.Enum):
    """Exact result of one canonical PCM append transaction."""

    COMMITTED = "committed"
    VERIFIED_NOT_COMMITTED = "verified_not_committed"
    POISONED_UNVERIFIED = "poisoned_unverified"


class CanonicalAppendTicketState(enum.Enum):
    """Allocation-free state machine of a preallocated append ticket."""

    NEW = "new"
    MUTATING = "mutating"
    ROLLED_BACK = "rolled_back"
    COMMITTED = "committed"
    POISONED = "poisoned"


class CanonicalAppendTicket:
    """Preallocated mutable carrier for one production PCM transaction.

    Transport creates this object before it advances any protocol or timeline
    cursor.  Recorder code then classifies the *same* object in place, so no
    result-object allocation can fail after bytes and the exact sample count
    have committed.  ``disposition is None`` means the recorder has not yet
    produced an authoritative classification and must be treated as ambiguous
    by production transport code.
    """

    __slots__ = (
        "channel",
        "state",
        "disposition",
        "prior_count",
        "committed_count",
        "error",
    )

    def __init__(self, channel: str):
        self.channel = channel if channel in ("mic", "system") else "mic"
        self.state = CanonicalAppendTicketState.NEW
        self.disposition = None
        self.prior_count = None
        self.committed_count = None
        self.error = None

    @property
    def committed(self) -> bool:
        return self.disposition is CanonicalAppendDisposition.COMMITTED

    @property
    def retryable(self) -> bool:
        return self.disposition is CanonicalAppendDisposition.VERIFIED_NOT_COMMITTED

    @property
    def cancelled(self) -> asyncio.CancelledError | None:
        return self.error if isinstance(self.error, asyncio.CancelledError) else None


@dataclasses.dataclass(frozen=True)
class CanonicalAppendOutcome:
    """Receipt-bearing result that cannot confuse cancellation with failure."""

    disposition: CanonicalAppendDisposition
    channel: str
    prior_count: int | None = None
    committed_count: int | None = None
    error: BaseException | None = dataclasses.field(
        default=None, compare=False, repr=False
    )

    @property
    def committed(self) -> bool:
        return self.disposition is CanonicalAppendDisposition.COMMITTED

    @property
    def retryable(self) -> bool:
        return self.disposition is CanonicalAppendDisposition.VERIFIED_NOT_COMMITTED

    @property
    def cancelled(self) -> asyncio.CancelledError | None:
        return self.error if isinstance(self.error, asyncio.CancelledError) else None

    def __bool__(self) -> bool:
        return self.committed


class CanonicalAppendCancelled(asyncio.CancelledError):
    """Deferred cancellation carrying an already-classified append result."""

    def __init__(self, outcome: CanonicalAppendOutcome):
        super().__init__("canonical append cancellation deferred")
        self.outcome = outcome


def _with_draft_divergence(record: dict) -> dict:
    """2026-08-06 audit (E-10): make the draft-vs-final divergence DURABLE.

    The pipeline has always computed this per commit and broadcast it on the
    `metrics` message, where it lived exactly as long as the HUD tab did.
    Nothing on disk carried it, so after the meeting there was no way to rank
    the session's utterances by "which ones did the ASR struggle with" — which
    is precisely the ranking E-10's verification step needs. One number per
    row closes that.

    Accepts either form the caller has to hand: a `draft_final_divergence`
    already computed (preferred — it is then byte-identical to the value the
    HUD was shown), or the raw `draft_text_snapshot` the MT job carries, from
    which the same formula is applied here. Neither present means the key is
    simply absent, which reads as "unknown" rather than as a divergence of
    zero — an older session, or a meeting with the draft tier switched off,
    must not look like a meeting where the draft matched perfectly.
    """
    if record.get("draft_final_divergence") is not None:
        return record
    draft = record.get("draft_text_snapshot")
    if not draft:
        return record
    return {
        **record,
        "draft_final_divergence": _draft_final_divergence(
            draft, record.get("asr_text")
        ),
    }


class SessionRecorder:
    """Per-recording-session capture. On start() it creates
    recordings/<YYYY-MM-DD_HH-MM-SS>/ and, on stop(), writes transcript.txt and
    audio.mp3 (wav fallback if ffmpeg is missing). When MALBIT_DEBUG=1 it also
    streams the [vad]/[stt]/[thought]/[speaker] lines to debug.log in that folder.
    Audio captured is the same 16 kHz mono PCM the STT consumes. No network."""

    # B2 fixup (SONNET_FIXUP_PLAN_2026-07-08.md): fixed channel set. Every
    # single-stream session (presentation/online/single-device meeting) only
    # ever populates "mic" — that keeps ALL existing single-stream behavior
    # byte-for-byte unchanged (one populated channel -> the legacy
    # audio.wav/audio.mp3 + whole-buffer-diarization path in stop()). A
    # genuine dual-capture session populates both, which switches stop() to
    # the per-channel path (mic.wav + system.wav + a mixed audio.wav).
    CHANNELS = ("mic", "system")

    # Windows durable sessions keep their text journals owner-only.
    _private_journals = False

    def __init__(self, *, encode_mp3: bool = True):
        self._encode_mp3_enabled = encode_mp3
        self.dir = None
        # Most-recent session dir, retained after stop() clears self.dir, so a
        # post-session "correction" command can target the meeting just ended.
        self.last_dir = None
        self._audio_by_channel = {
            ch: [] for ch in self.CHANNELS
        }  # channel -> list[np.ndarray]
        # Crash-safe fallback: as audio arrives it is ALSO appended to a raw
        # int16 PCM file per channel (<dir>/<channel>.pcm). The RAM buffers above
        # are what stop() turns into audio.wav/.mp3 on a clean stop; the .pcm
        # files are the belt-and-braces copy that survives a sidecar crash/kill
        # before stop() runs — recover_orphaned_sessions() converts them to a wav
        # on the next startup so a lost meeting is never silently empty.
        self._pcm_files = {}  # channel -> open binary append handle
        self._transcript = []  # list[str]
        self._transcript_spans = []  # parallel list[dict] w/ audio time-spans for re-label
        self._log = None  # open debug.log handle (DEBUG only)
        self._latency_pending = collections.deque()
        self._latency_pending_lock = threading.Lock()
        self._latency_drain_scheduled = False

    def start(self):
        self.dir = None
        self._close_pcm_files()
        self._audio_by_channel = {ch: [] for ch in self.CHANNELS}
        self._pcm_files = {}
        self._transcript = []
        self._transcript_spans = []
        try:
            base = _main._recordings_base()
            stamp = _datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            self.dir = os.path.join(base, stamp)
            self.last_dir = self.dir
            os.makedirs(self.dir, exist_ok=True)
            # 2026-07-26 (audit SEC-01): confidential meeting audio/transcripts
            # otherwise inherit the process umask (0755/0644, world-readable).
            # The process-wide umask (see main()) already narrows new files;
            # this also hardens the directory itself in case it pre-existed.
            try:
                os.chmod(self.dir, 0o700)
            except Exception:
                pass
            print(f"[recorder] session -> {self.dir}", flush=True)
        except Exception as e:
            print(f"[recorder] start failed: {e}", flush=True)
            self.dir = None
            return
        # The debug.log open is isolated: a failure here must NOT null self.dir
        # and silently discard the whole session's audio+transcript (a measured
        # cause of empty recording folders).
        if _main.DEBUG:
            try:
                self._log = open(
                    os.path.join(self.dir, "debug.log"), "w", encoding="utf-8"
                )
            except Exception as e:
                print(
                    f"[recorder] debug.log open failed (recording continues): {e}",
                    flush=True,
                )
                self._log = None

    def add_audio(self, audio, channel: str = "mic"):
        """B2 fixup: `channel` defaults to "mic" so every pre-dual-capture
        call site (single-stream Pipeline.ingest, batch.py, tests) keeps
        writing into the SAME channel it always did — one populated channel
        is exactly today's behavior. A genuine dual session's secondary
        Pipeline instance passes channel="system"."""
        if channel not in self._audio_by_channel:
            channel = "mic"
        if self.dir is not None and audio is not None and len(audio):
            arr = np.asarray(audio, dtype=np.float32)
            self._audio_by_channel[channel].append(arr.copy())
            # Belt-and-braces: append raw int16 PCM to <dir>/<channel>.pcm so a
            # crash before stop() still leaves the audio on disk (recovered on
            # next startup). Best-effort — a write failure must never break
            # capture or the RAM path above.
            try:
                fh = self._pcm_files.get(channel)
                if fh is None:
                    fh = open(os.path.join(self.dir, f"{channel}.pcm"), "ab")
                    self._pcm_files[channel] = fh
                ints = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
                fh.write(ints.tobytes())
            except Exception:
                pass

    def _close_pcm_files(self):
        for fh in getattr(self, "_pcm_files", {}).values():
            try:
                fh.close()
            except Exception:
                pass
        self._pcm_files = {}

    def close(self) -> None:
        """Release every long-lived file descriptor owned by this recorder.

        ``stop()``/``seal()`` remain the only APIs that finalize a session;
        this method is the smaller ownership primitive used by process
        teardown and test cleanup after an interrupted lifecycle.  It must not
        rewrite state or delete crash-recoverable PCM.
        """
        self._close_pcm_files()
        log = getattr(self, "_log", None)
        if log is not None:
            try:
                log.close()
            except Exception:
                pass
        self._log = None

    def __del__(self):
        """Last-resort descriptor safety; explicit lifecycle calls come first."""
        try:
            self.close()
        except Exception:
            # Interpreter shutdown may already have cleared module globals.
            pass

    def add_transcript(
        self,
        speaker: str,
        lang: str,
        original: str,
        translation: str,
        audio_start_sec: float = 0.0,
        audio_end_sec: float = 0.0,
        channel: str = "mic",
        utt_id: str | None = None,
    ):
        if self.dir is None or not (original or translation):
            return
        ts = _datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {speaker} ({lang}): {original}\n    -> {translation}"
        if self._private_journals and not self._append_private(
            "transcript.txt", line + "\n", utt_id, (speaker, lang, original, translation)
        ):
            return  # this utterance's line is already saved
        self._transcript.append(line)
        # Parallel structured record carrying the line's session-audio time-span,
        # used post-session to re-label speakers from offline diarization.
        # V16 (Meeting Plan V2): `utt_id` (matches utterances.jsonl's "id" field)
        # lets the relabel pass join to the manifest EXACTLY instead of re-
        # matching audio spans — see _maybe_diarize below.
        self._transcript_spans.append(
            {
                "ts": ts,
                "speaker": speaker,
                "lang": lang,
                "original": original,
                "translation": translation,
                "audio_start": float(audio_start_sec),
                "audio_end": float(audio_end_sec),
                "channel": channel,
                "utt_id": utt_id,
            }
        )
        # Crash-safe incremental write: persist each line immediately so a
        # non-clean stop (crash, kill, WS drop before stop) still leaves every
        # committed line on disk. stop() later rewrites the file with
        # diarization-relabeled speakers; if stop() never runs, this survives.
        if self._private_journals:
            return  # saved above, before the in-memory copy
        try:
            with open(
                os.path.join(self.dir, "transcript.txt"), "a", encoding="utf-8"
            ) as f:
                f.write(line + "\n")
                if getattr(self, "_fail_closed_writes", False):
                    f.flush()
                    os.fsync(f.fileno())
        except Exception as exc:
            if getattr(self, "_fail_closed_writes", False):
                raise SessionPersistenceError(
                    f"could not persist transcript: {exc}"
                ) from exc

    def _append_private(self, name: str, text: str, utterance_id=None, content=None) -> bool:
        """Windows append under owner-only custody; False if already saved.

        ``content`` is for text rows, which carry the current time and no id:
        only the newest version saved for ``utterance_id`` is skipped.
        """
        from windows_session_output import append_existing_journal

        path = os.path.join(self.dir, name)
        saved = self.__dict__.setdefault("_private_rows", {})
        if utterance_id is not None and saved.get((path, utterance_id)) == content:
            return False
        try:
            fresh = append_existing_journal(
                path, text.encode("utf-8"), _MAX_RECOVERY_JOURNAL_BYTES, once=content is None
            )
        except (ValueError, OSError) as exc:
            raise SessionPersistenceError(f"could not persist {name}: {exc}") from exc
        if utterance_id is not None:
            saved[(path, utterance_id)] = content
        return fresh

    def _audio_slice(
        self,
        start_sec: float,
        end_sec: float,
        pad_sec: float = 0.2,
        channel: str = "mic",
    ):
        """Extract a padded slice of the buffered session audio for
        [start_sec, end_sec] (session-audio-clock seconds — the same clock
        Pipeline._consumed_samples/audio_start/audio_end use) WITHOUT
        concatenating the whole session's audio — U28 (meeting-upgrade-plan)
        per-utterance training clips. B2 fixup: slices from the REQUESTED
        channel's own buffer (a system-channel utterance must never be
        sliced from mic audio, or vice versa — that was silently poisoning
        dual-mode training clips). Returns None if nothing overlaps."""
        buf = self._audio_by_channel.get(channel) or []
        if not buf:
            return None
        start_sample = max(0, int((start_sec - pad_sec) * SESSION_SAMPLE_RATE))
        end_sample = int((end_sec + pad_sec) * SESSION_SAMPLE_RATE)
        if end_sample <= start_sample:
            return None
        out = []
        cursor = 0
        for chunk in buf:
            chunk_len = len(chunk)
            chunk_start, chunk_end = cursor, cursor + chunk_len
            if chunk_end > start_sample and chunk_start < end_sample:
                lo = max(0, start_sample - chunk_start)
                hi = min(chunk_len, end_sample - chunk_start)
                if hi > lo:
                    out.append(chunk[lo:hi])
            cursor = chunk_end
            if cursor >= end_sample:
                break
        if not out:
            return None
        return np.concatenate(out)

    def add_utterance(self, record: dict, *, save_clip: bool = True):
        """U28 (meeting-upgrade-plan): append one line to utterances.jsonl —
        the training-grade manifest joining ASR/MT/speaker/language/timing
        per utterance. Crash-safe incremental write, same pattern as
        add_transcript. Also slices + saves a small per-utterance audio clip
        into clips/ by default so a manifest row is
        directly usable for fine-tuning without re-deriving clip boundaries
        from the full session audio later. Best-effort: any failure here
        must never affect the live transcript/translation path."""
        if self.dir is None:
            return
        clip_rel = None
        audio_start = float(record.get("audio_start") or 0.0)
        audio_end = float(record.get("audio_end") or 0.0)
        # C2(a) fixup: a stop-flush-flushed thought (or any record with no
        # real audio span) has audio_end<=audio_start — slicing that would
        # silently produce a junk clip from the SESSION START (pad_sec
        # around [0,0]) mislabeled as this utterance's audio. Skip the clip
        # entirely rather than save wrong training data.
        if save_clip and audio_end > audio_start:
            try:
                clip = self._audio_slice(
                    audio_start,
                    audio_end,
                    channel=record.get("channel") or "mic",
                )
                if clip is not None and clip.size:
                    clip_rel = f"clips/{record.get('id', 'utt')}.wav"
                    clips_dir=os.path.join(self.dir,"clips")
                    os.makedirs(clips_dir,exist_ok=True)
                    self._write_wav(os.path.join(self.dir,clip_rel),clip)
            except Exception as e:
                print(f"[recorder] clip save skipped: {e}", flush=True)
        row = dict(_with_draft_divergence(record))
        row["audio_filepath"] = clip_rel
        if self._private_journals:  # raises, so no event or counter claims an unsaved row
            self._append_private("utterances.jsonl", json.dumps(row, ensure_ascii=False) + "\n")
            return
        try:
            with open(
                os.path.join(self.dir, "utterances.jsonl"), "a", encoding="utf-8"
            ) as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if getattr(self, "_fail_closed_writes", False):
                    f.flush()
                    os.fsync(f.fileno())
        except Exception as e:
            print(f"[recorder] utterances.jsonl write skipped: {e}", flush=True)
            if getattr(self, "_fail_closed_writes", False):
                raise SessionPersistenceError(
                    f"could not persist utterance: {e}"
                ) from e

    def update_overlap(self, utt_id: str, overlap_ratio: float, crosstalk: bool):
        """Live overlap detection (2026-07-25, MALBIT_OVERLAP_LIVE): append one
        row to a SEPARATE side file (overlap.jsonl), never patch
        utterances.jsonl in place — same append-only-manifest principle
        update_revision below already follows (utterances.jsonl stays the
        pipeline's own append-only record; only the offline diarization
        relabel pass is allowed to rewrite it wholesale, and that is a
        one-time post-session operation, not a live per-utterance patch).
        Best-effort; never raises into the background overlap-check thread."""
        if self.dir is None:
            return
        try:
            with open(
                os.path.join(self.dir, "overlap.jsonl"), "a", encoding="utf-8"
            ) as f:
                f.write(
                    json.dumps(
                        {
                            "utt_id": utt_id,
                            "overlap_ratio": round(overlap_ratio, 4),
                            "crosstalk": crosstalk,
                            "ts": _datetime.datetime.now().strftime("%H:%M:%S"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        except Exception as e:
            print(f"[recorder] overlap write skipped: {e}", flush=True)

    def update_revision(self, utt_id: str, new_mt: str):
        """V23: a second-thought revision replaced a line's translation. Update
        the in-memory transcript span in place (so stop()'s diarization rewrite
        persists the revised text) and append the revision to a separate
        `revisions.jsonl` — keeping `utterances.jsonl` append-only and the
        audio/transcript-separation rule intact. Best-effort; never raises into
        the MT worker."""
        if self.dir is None:
            return
        try:

            for span in self._transcript_spans:
                if span.get("utt_id") == utt_id:
                    span["translation"] = new_mt
                    break
            with open(
                os.path.join(self.dir, "revisions.jsonl"), "a", encoding="utf-8"
            ) as f:
                f.write(
                    json.dumps(
                        {
                            "utt_id": utt_id,
                            "revised_mt": new_mt,
                            "ts": _datetime.datetime.now().strftime("%H:%M:%S"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        except Exception as e:
            print(f"[recorder] revision write skipped: {e}", flush=True)

    def update_asr_revision(
        self,
        utt_id: str,
        new_asr: str,
        new_mt: str,
        *,
        session_id: str | None = None,
        channel: str | None = None,
        reason: str = "low_confidence_resample",
        language: str | None = None,
        direction: str | None = None,
    ) -> bool:
        """Persist an automatic source-changing revision append-only.

        Unlike ``update_revision`` this changes what the product claims was
        said, so a live replacement is allowed only after the paired source
        and freshly generated translation have reached ``revisions.jsonl``.
        ``utterances.jsonl`` remains immutable; the in-memory transcript span
        is patched so the normal clean-stop rewrite also reflects the adopted
        pair.  Returns False when durability could not be established.

        WP-L3 (2026-08-17 plan 02, item 9b): `reason`/`language`/`direction`
        are additive, keyword-only, and default to the exact values every
        existing caller already produced (M-53's low-confidence resample
        never changes language) -- so this signature extension is behavior-
        preserving for every caller that does not pass the new arguments.
        When `language` is given, it ALSO patches the transcript span's
        `lang` field -- the key `_format_transcript_line` reads for the
        `(xx)` tag -- so a language-corrected revision's eventual clean-stop
        `transcript.txt` rewrite prints the CORRECTED two-letter code, never
        the original wrong one. This preserves `summarize.py:35`'s parse
        regex (still exactly `[a-z]{2}` inside the parens) and leaves
        `utt_id`/line order/line count untouched -- only the tag and text
        inside the existing line change, in place, same index.  `direction`
        has no transcript.txt column (`_format_transcript_line` never reads
        it) and is recorded on the `revisions.jsonl` row only, for parity
        with the wire `asr_revision` message's own `direction` field.
        """
        active_session = getattr(self, "session_id", None)
        late_session = bool(
            session_id is not None
            and active_session is not None
            and session_id != active_session
        )
        directory = (
            os.path.join(_main._sessions_base(), session_id)
            if late_session
            else self.dir
        )
        if directory is None or not os.path.isdir(directory):
            return False
        try:
            if not late_session:
                for index, span in enumerate(self._transcript_spans):
                    if span.get("utt_id") != utt_id:
                        continue
                    if channel is not None and span.get("channel") != channel:
                        continue
                    span["original"] = new_asr
                    span["translation"] = new_mt
                    if language is not None:
                        span["lang"] = language
                    if index < len(self._transcript):
                        self._transcript[index] = self._format_transcript_line(span)
                    break
            revision_row = {
                "session_id": session_id,
                "utt_id": utt_id,
                "channel": channel,
                "revised_asr": new_asr,
                "revised_mt": new_mt,
                "reason": reason,
                "ts": _datetime.datetime.now().strftime("%H:%M:%S"),
            }
            if language is not None:
                revision_row["revised_lang"] = language
            if direction is not None:
                revision_row["revised_direction"] = direction
            with open(
                os.path.join(directory, "revisions.jsonl"),
                "a",
                encoding="utf-8",
            ) as handle:
                handle.write(json.dumps(revision_row, ensure_ascii=False) + "\n")
                if getattr(self, "_fail_closed_writes", False):
                    handle.flush()
                    os.fsync(handle.fileno())
            return True
        except Exception as e:
            print(f"[recorder] ASR revision write skipped: {e}", flush=True)
            return False

    def update_live_speaker(
        self,
        utt_id: str,
        speaker: str,
        color: str,
        *,
        channel: str,
        session_id: str | None = None,
    ):
        """Persist the late live-speaker decision without rewriting the
        append-only utterance manifest.

        Speaker embedding is intentionally off the final-MT admission path.
        The exact session/channel/utterance key makes the resulting correction
        safe even when another session has already started or dual capture is
        active.  In-memory spans are patched as well, so the normal Stop rewrite
        emits the authoritative label rather than the provisional one.
        """
        active_session = getattr(self, "session_id", None)
        late_session = bool(
            session_id is not None
            and active_session is not None
            and session_id != active_session
        )
        directory = (
            os.path.join(_main._sessions_base(), session_id)
            if late_session
            else self.dir
        )
        if directory is None or not os.path.isdir(directory):
            return
        try:
            if not late_session:
                for index, span in enumerate(self._transcript_spans):
                    if span.get("utt_id") == utt_id and span.get("channel") == channel:
                        span["speaker"] = speaker
                        if index < len(self._transcript):
                            self._transcript[index] = self._format_transcript_line(span)
            with open(
                os.path.join(directory, "speaker_updates.jsonl"), "a", encoding="utf-8"
            ) as f:
                f.write(
                    json.dumps(
                        {
                            "session_id": session_id,
                            "channel": channel,
                            "utterance_id": utt_id,
                            "speaker": speaker,
                            "speakerColor": color,
                            "provisional": False,
                            "ts": _datetime.datetime.now().strftime("%H:%M:%S"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                if getattr(self, "_fail_closed_writes", False):
                    f.flush()
                    os.fsync(f.fileno())
            append_external = getattr(self, "_append_external_event", None)
            append_current = getattr(self, "_append_event", None)
            payload = {
                "utterance_id": utt_id,
                "channel": channel,
                "speaker": speaker,
                "provisional": False,
            }
            if late_session and callable(append_external):
                append_external(session_id, "speaker_update", payload)
            elif callable(append_current):
                append_current("speaker_update", payload)
        except Exception as e:
            print(f"[recorder] live speaker update skipped: {e}", flush=True)

    @staticmethod
    def _format_transcript_line(rec: dict) -> str:
        return (
            f"[{rec.get('ts', '')}] {rec.get('speaker', _main.DEFAULT_SPEAKER)} "
            f"({rec.get('lang', '')}): {rec.get('original', '')}"
            f"\n    -> {rec.get('translation', '')}"
        )

    def log(self, line: str):
        if self._log is not None:
            try:
                self._log.write(line + "\n")
                self._log.flush()
            except Exception:
                pass

    def log_metric(self, line: str):
        """Append one production-safe metric line for post-session analysis.

        Unlike ``debug.log``, this file exists without MALBIT_DEBUG and only
        receives explicitly selected aggregate/timing telemetry. Opening for
        each utterance avoids another long-lived descriptor in crash recovery.
        Metrics are diagnostic evidence, never capture authority, so failure is
        best-effort and cannot interrupt audio admission.
        """
        if self.dir is None:
            return
        try:
            with open(
                os.path.join(self.dir, "metrics.log"), "a", encoding="utf-8"
            ) as handle:
                handle.write(line + "\n")
                handle.flush()
        except Exception:
            pass

    def queue_latency_span(self, session_id, loop, **timings):
        """Bounded diagnostic handoff, independent of transcript publication."""
        directory = self.dir
        incarnation = getattr(self, 'recorder_incarnation', None)
        if (not directory or os.path.basename(os.path.normpath(directory)) != session_id
                or not isinstance(incarnation, str) or not incarnation):
            return False
        with self._latency_pending_lock:
            if len(self._latency_pending) >= 64:
                return False
            self._latency_pending.append((session_id, directory, incarnation, dict(timings)))
            if self._latency_drain_scheduled:
                return True
            self._latency_drain_scheduled = True
            try:
                loop.call_soon_threadsafe(lambda: self._schedule_latency_drain(loop))
            except RuntimeError:
                self._latency_pending.clear()
                self._latency_drain_scheduled = False
                return False
        return True

    def _schedule_latency_drain(self, loop):
        try:
            loop.run_in_executor(None, self._drain_latency_spans)
        except RuntimeError:
            with self._latency_pending_lock:
                self._latency_pending.clear()
                self._latency_drain_scheduled = False

    def _drain_latency_spans(self):
        while True:
            with self._latency_pending_lock:
                if not self._latency_pending:
                    self._latency_drain_scheduled = False
                    return
                session_id, directory, incarnation, timings = self._latency_pending.popleft()
            try:
                self.log_latency_span(session_id, expected_directory=directory,
                                      expected_incarnation=incarnation, **timings)
            except Exception:
                pass  # Optional telemetry cannot damage capture or transcript work.

    def log_latency_span(self, session_id, *, expected_directory=None, expected_incarnation=None, **timings):
        """Best-effort diagnostics for this exact active recording only."""
        directory = self.dir
        if not directory or os.path.basename(os.path.normpath(directory)) != session_id:
            return False
        if ((expected_directory is not None and directory != expected_directory)
                or (expected_incarnation is not None
                    and getattr(self, 'recorder_incarnation', None) != expected_incarnation)):
            return False
        try:
            from latency_trace import append_latency_span
            with session_lifecycle.acquire_artifact_producer(session_id, timeout=0.01), session_lifecycle.exclusive_operation(
                session_id, 'latency-spans', timeout=0.01,
            ):
                if (self.dir != directory or (expected_incarnation is not None
                        and getattr(self, 'recorder_incarnation', None) != expected_incarnation)):
                    return False
                append_latency_span(directory, **timings)
            return True
        except Exception:
            return False

    def stop(self, on_speaker_update=None, *, synchronous: bool = False, diarize_dual: bool = False):
        # V18: on_speaker_update, if given, is forwarded to _maybe_diarize —
        # see its docstring. Optional/backward-compatible: batch.py and any
        # other caller that doesn't pass it gets the exact prior behavior.
        if self.dir is None:
            return
        d = self.dir
        # Flush + close the crash-safe .pcm files first so the RAM path below is
        # the canonical output and the .pcm copies can be cleaned up at the end.
        self._close_pcm_files()
        pcm_by_channel = {
            ch: np.concatenate(chunks)
            for ch, chunks in self._audio_by_channel.items()
            if chunks
        }
        # Nothing was captured (e.g. session started then immediately stopped, or
        # audio never flowed): don't leave an empty session folder behind.
        if not pcm_by_channel and not self._transcript:
            try:
                if self._log is not None:
                    self._log.close()
                self._remove_pcm_files(d)  # so rmdir sees an empty dir
                os.rmdir(d)
                print(f"[recorder] empty session removed -> {d}", flush=True)
            except Exception:
                pass
            self._log = None
            self.dir = None
            return
        # P0-11: default False so the `finally` block's artifact check below
        # is always defined even if the try block fails before the real
        # value (a few lines in) is computed — e.g. transcript.txt itself
        # fails to open (disk-full/permission).
        is_dual = False
        # A WAV that is merely readable after os.replace() is not sufficient
        # authority to retire the crash-safe PCM.  The publishing helper must
        # also have returned after its directory fsync; otherwise a power loss
        # can erase the rename after we have destroyed the only recovery copy.
        wav_publication_durable = False
        try:
            rendered="\n".join(self._transcript)+("\n" if self._transcript else "")
            with open(os.path.join(d, "transcript.txt"), "w", encoding="utf-8") as f:
                f.write(rendered)

            # B2 fixup (SONNET_FIXUP_PLAN_2026-07-08.md): a genuine dual
            # session (both "mic" and "system" populated) writes each
            # channel's OWN lossless wav — losing the system channel
            # entirely (the pre-fixup behavior) meant most of a real
            # meeting's audio, and every system-channel training clip, was
            # silently never saved. audio.wav/.mp3 stay the single, familiar
            # "whole session" playback file in every mode: it's the mic-only
            # buffer in the single-stream case (byte-for-byte the old
            # behavior) or a clipped sum of both channels in dual mode.
            is_dual = "mic" in pcm_by_channel and "system" in pcm_by_channel
            if is_dual:
                for ch, pcm in pcm_by_channel.items():
                    self._write_wav(os.path.join(d, f"{ch}.wav"), pcm)
                mix_pcm = self._mix_channels(pcm_by_channel)
            else:
                mix_pcm = next(iter(pcm_by_channel.values()), None)
            if mix_pcm is not None:
                wav_path = os.path.join(d, "audio.wav")
                self._write_wav(wav_path, mix_pcm)
                wav_publication_durable = True
                if self._encode_mp3_enabled:
                    self._encode_mp3(wav_path, os.path.join(d, "audio.mp3"))
            print(f"[recorder] saved session -> {d}", flush=True)

            # Authoritative offline diarization (who-spoke-when).
            #
            # WP-D3 (2026-08-17 plan, item 17b): hardcoding "system" here
            # assumed the old online-mode shape (mic="You" by construction
            # (U4), so only "system" is ever worth diarizing) — but is_dual
            # is ALSO true for meeting-mode's real dual capture
            # (MALBIT_MEETING_DUAL, default on: a genuine second "system"
            # Pipeline records remote-participant audio alongside "mic"'s
            # real far-field ROOM audio, per docs/CONTRACTS.md's
            # "channel_sample_counts vs capture_end_offsets" note). In an
            # all-in-person meeting the system channel legitimately owns
            # ZERO transcript spans, so the old hardcode sent every relabel
            # pass at a channel whose `target_spans` filter (see
            # _maybe_diarize) is empty — diarization "succeeds" but silently
            # relabels 0 of N lines (the 0-of-80 bug). Explicit dual diarization
            # diarizes every channel that owns spans (see
            # _maybe_diarize_dual); the default (0) keeps a single-channel
            # pass but now PICKS the channel that actually owns the
            # transcript content instead of a hardcoded guess — a strict
            # correctness fix with no plausible downside, so unlike the new
            # per-channel mechanism it is not itself flag-gated.
            if diarize_dual and is_dual:
                self._maybe_diarize_dual(
                    d,
                    pcm_by_channel,
                    list(self._transcript_spans),
                    on_speaker_update=on_speaker_update,
                    synchronous=synchronous,
                )
            else:
                if is_dual:
                    diar_channel = SessionRecorder._pick_diar_channel(
                        pcm_by_channel, self._transcript_spans
                    )
                else:
                    diar_channel = next(iter(pcm_by_channel), None)
                if diar_channel is not None:
                    self._maybe_diarize(
                        d,
                        pcm_by_channel[diar_channel],
                        list(self._transcript_spans),
                        diar_channel=diar_channel,
                        on_speaker_update=on_speaker_update,
                        synchronous=synchronous,
                    )
            # MALBIT_AUTO_SUMMARY (default off): generate summary.txt in the
            # background after the transcript is written. Fully isolated from the
            # stop path (own daemon thread, exception-swallowing) so it can never
            # delay or break Stop.
            self._maybe_summarize(d)
            # V31 (default off): queue this session for the nightly self-learning
            # pass. Marker-file only — the heavy teacher work runs later via the
            # launchd job, never on the Stop path.
            self._maybe_enqueue_learning(d)
        except Exception as e:
            print(f"[recorder] stop failed: {e}", flush=True)
        finally:
            if self._log is not None:
                try:
                    self._log.close()
                except Exception:
                    pass
            self._log = None
            # P0-11 (Jul 21 audit): the crash-safe .pcm files are the ONLY
            # recovery path for this session's audio if the durable
            # artifacts above failed to write (disk-full, permission,
            # WAV/mix, or encoder failure) — exactly the moment the `except`
            # above can fire. Deleting them unconditionally here (the prior
            # behavior) removed the fallback precisely when it was needed.
            # Only delete once the artifacts they exist to protect are
            # verified actually on disk; otherwise leave them so
            # recover_orphaned_sessions() can rebuild audio.wav from them on
            # the next startup instead of the session being silently gone.
            if wav_publication_durable and self._wav_artifacts_ok(
                d, pcm_by_channel, is_dual
            ):
                self._remove_pcm_files(d, channels=pcm_by_channel)
            else:
                print(
                    f"[recorder] save incomplete -> keeping crash-safe "
                    f".pcm recovery files in {d} (will be recovered on "
                    f"next startup)",
                    flush=True,
                )
            self.dir = None
            self._audio_by_channel = {ch: [] for ch in self.CHANNELS}
            self._transcript = []
            self._transcript_spans = []

    @staticmethod
    def _remove_pcm_files(d: str, *, channels=None):
        # The recorder only owns its canonical channel files. Never glob an
        # unexpected future-format artifact. A clean Stop also carries the
        # in-memory source buffers, which let retirement re-prove byte identity
        # while holding exclusive descriptors; a caller without that proof is
        # intentionally preservation-only.
        if not isinstance(channels, dict):
            return False
        owned = {
            channel: pcm
            for channel, pcm in channels.items()
            if channel in SessionRecorder.CHANNELS
        }
        if set(owned) != set(channels):
            return False
        paths = {channel: os.path.join(d, f"{channel}.pcm") for channel in owned}
        validators = {
            channel: (
                lambda path=paths[channel],
                pcm=pcm: DurableSessionRecorder._float_pcm_path_equivalent(path, pcm)
            )
            for channel, pcm in owned.items()
        }
        return DurableSessionRecorder._retire_owned_pcm_set(
            d, paths, validators=validators
        )

    @staticmethod
    def _wav_artifacts_ok(d: str, pcm_by_channel: dict, is_dual: bool) -> bool:
        """P0-11 (Jul 21 audit): best-effort check that the durable artifacts
        stop() was supposed to write are actually present and non-empty on
        disk, before it is safe to delete the crash-safe .pcm recovery
        copies. Never raises — an error here is treated as "not verified",
        which keeps the .pcm files (the safe default)."""
        try:
            if not os.path.exists(os.path.join(d, "transcript.txt")):
                return False
            if not pcm_by_channel:
                return True  # transcript-only session; no audio was expected
            if set(pcm_by_channel) - set(DurableSessionRecorder.CHANNELS):
                return False
            for channel, pcm in pcm_by_channel.items():
                pcm_path = os.path.join(d, f"{channel}.pcm")
                if not DurableSessionRecorder._float_pcm_path_equivalent(pcm_path, pcm):
                    return False
            if is_dual:
                for ch, pcm in pcm_by_channel.items():
                    p = os.path.join(d, f"{ch}.wav")
                    if not DurableSessionRecorder._float_mix_wave_equivalent(
                        {ch: pcm}, p
                    ):
                        return False
                return DurableSessionRecorder._float_mix_wave_equivalent(
                    pcm_by_channel,
                    os.path.join(d, "audio.wav"),
                )
            p = os.path.join(d, "audio.wav")
            return DurableSessionRecorder._float_mix_wave_equivalent(pcm_by_channel, p)
        except Exception:
            return False

    @staticmethod
    def _mix_channels(pcm_by_channel: dict) -> np.ndarray:
        """Sum multiple channels' PCM into one playback mix, padding the
        shorter one with silence (channels can end at slightly different
        sample counts — independent capture streams, independent buffering)
        and clipping to avoid overflow when both are loud simultaneously."""
        arrays = [a for a in pcm_by_channel.values() if a is not None and a.size]
        if not arrays:
            return np.zeros(0, dtype=np.float32)
        n = max(a.size for a in arrays)
        mixed = np.zeros(n, dtype=np.float32)
        for a in arrays:
            mixed[: a.size] += a
        return np.clip(mixed, -1.0, 1.0)

    @staticmethod
    def _write_wav(path: str, pcm: np.ndarray):
        ints = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16)
        if ints.size <= 0:
            raise SessionPersistenceError("cannot publish an empty WAV")
        directory = os.path.dirname(path) or "."
        temporary = os.path.join(
            directory,
            f".{os.path.basename(path)}.write-{uuid.uuid4().hex}.tmp",
        )
        descriptor = -1
        published = False
        try:
            descriptor = os.open(
                temporary,
                os.O_RDWR
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            with os.fdopen(descriptor, "w+b", closefd=False) as output:
                with _wave.open(output, "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(SESSION_SAMPLE_RATE)
                    view = memoryview(ints).cast("B")
                    block_bytes = DurableSessionRecorder.BLOCK_SAMPLES * 2
                    for offset in range(0, len(view), block_bytes):
                        wav.writeframesraw(view[offset : offset + block_bytes])
                output.flush()
                os.fsync(output.fileno())
            if os.name == "nt":  # an open file cannot be renamed there
                os.close(descriptor)
                descriptor = -1
            os.replace(temporary, path)
            _fsync_directory(directory)
            published = True
            if not DurableSessionRecorder._valid_wave(
                path, expected_frames=int(ints.size)
            ):
                raise SessionPersistenceError(
                    "published WAV failed structural validation"
                )
        finally:
            if descriptor >= 0:
                with contextlib.suppress(OSError):
                    os.close(descriptor)
            if not published:
                with contextlib.suppress(OSError):
                    os.unlink(temporary)

    @staticmethod
    def _encode_mp3(wav_path: str, mp3_path: str):
        try:
            _subprocess.run(
                [
                    _find_ffmpeg(),
                    "-v",
                    "quiet",
                    "-y",
                    "-i",
                    wav_path,
                    "-codec:a",
                    "libmp3lame",
                    "-qscale:a",
                    "4",
                    mp3_path,
                ],
                check=True,
            )
            # Retain the lossless recording after the playback derivative is created.
        except Exception as e:
            print(f"[recorder] mp3 encode skipped, kept wav: {e}", flush=True)

    @staticmethod
    def _maybe_enqueue_learning(d: str, *, enabled: bool = False):
        """Explicitly queue a marker naming this session into the
        nightly self-learning queue (`learning/state/queue/`). Marker-only — the
        heavy teacher passes run later via the launchd job, never here. Writes
        outside recordings/ (the queue dir), best-effort, never raises."""
        if not enabled or not d:
            return
        try:
            app_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            queue_dir = os.path.join(app_root, "learning", "state", "queue")
            os.makedirs(queue_dir, exist_ok=True)
            marker = os.path.join(
                queue_dir, os.path.basename(d.rstrip("/")) + ".pending"
            )
            with open(marker, "w", encoding="utf-8") as f:
                f.write(d + "\n")
        except Exception as e:
            print(f"[recorder] learning enqueue skipped: {e}", flush=True)

    @staticmethod
    def _maybe_summarize(d: str):
        """MALBIT_AUTO_SUMMARY=1: write summary.txt (plain-text bilingual bullets +
        action items) via the resident Ollama model, in a daemon thread so it
        never blocks Stop. Waits briefly so the diarization thread's transcript
        rewrite settles first (both only touch labels, not content, so the summary
        is correct either way). Best-effort: any failure is logged and swallowed,
        never propagated to the stop path. Reads transcript.txt read-only; never
        touches the audio.

        F-09 (2026-08-08 audit): this used to read `!= "1"` -- i.e. off on a
        fresh install -- while the durable path's seal scheduled the summary
        as `deferred` under `!= "0"`. Both now go through
        `auto_summary_enabled()`."""
        if not auto_summary_enabled():
            return

        def _run():
            try:
                time.sleep(2.0)  # let the diarization relabel settle
                import summarize as _sum

                entries = _sum.parse_transcript(os.path.join(d, "transcript.txt"))
                if not entries:
                    return
                summary = _sum.summarize(_sum.build_source_text(entries))
                with open(os.path.join(d, "summary.txt"), "w", encoding="utf-8") as f:
                    f.write(summary.rstrip() + "\n")
                print(f"[recorder] auto-summary -> {d}/summary.txt", flush=True)
            except Exception as e:
                print(f"[recorder] auto-summary skipped: {e}", flush=True)

        threading.Thread(target=_run, daemon=True).start()

    @staticmethod
    def _maybe_diarize(
        d: str,
        pcm: np.ndarray,
        spans: list | None = None,
        diar_channel: str = "mic",
        on_speaker_update=None,
        segments: list | None = None,
        output_writer=None,
        input_opener=None,
        synchronous=False,
        *, registry_names: bool = False,
    ):
        """Write diarization.txt (speaker timeline + count) for the session AND
        re-label transcript.txt speakers from that authoritative timeline.
        Off the main thread for live (so a long clip never freezes Stop);
        synchronous when explicitly requested by the offline caller. Disable with
        MALBIT_DIARIZE=0. No-op if the segmentation model isn't downloaded.

        `pcm` is ALWAYS just the single `diar_channel` channel's audio (the
        caller — stop() — already picked it: "system" in a genuine dual
        session, otherwise whichever one channel was recorded). B2 fixup:
        only spans FROM that same channel are eligible for relabeling —
        diarizing system-channel audio and then using its timeline to
        relabel mic-channel ("You") lines would compare apples to oranges
        (different capture streams, different clocks). Every other
        channel's spans keep their existing (already-correct) label
        untouched, merged back in original transcript order.

        `on_speaker_update`, if given, is called (from THIS background thread)
        with one `speaker_update` message dict once relabeling completes —
        V18 (Meeting Plan V2): so a HUD still open on this session retro-
        corrects its speaker labels in place instead of silently diverging
        from the file that was just rewritten. The caller is responsible for
        getting the message onto the event loop (e.g.
        `asyncio.run_coroutine_threadsafe`); never called on failure/no-op."""
        if not diarization_enabled():
            return
        try:
            import diarize as _diar
        except Exception as e:
            print(
                f"[recorder] diarization unavailable (import failed: {e}) — "
                f"{d}/diarization.txt was NOT written this session",
                flush=True,
            )
            return
        if segments is None and not _diar.available():
            # P0 (Jul 21 audit — "feature health and capture readiness are
            # not authoritative"): the Settings panel advertises "Offline
            # diarization" as enabled by default (engineFlags.ts,
            # MALBIT_DIARIZE defaultOn=true) with no signal that the
            # segmentation model it actually needs (sherpa-onnx pyannote,
            # gitignored/machine-local, not fetched by scripts/install.sh)
            # might simply not be on disk — this used to be a completely
            # silent no-op. A real preflight/health broadcast to the
            # frontend is a larger follow-on (needs a status-contract
            # change); until then, at minimum this must be loud in the
            # console instead of invisible, so a missing diarization.txt is
            # diagnosable rather than a mystery.
            print(
                f"[recorder] diarization SKIPPED for {d}: segmentation/embedding "
                f"model not found on disk (see sidecar/diarize.py MODEL_DIR) — "
                f"diarization.txt will NOT be written this session",
                flush=True,
            )
            return

        def _run():
            try:
                # Post-session jobs may supply segments produced from bounded
                # overlapping windows.  This avoids materializing an entire
                # multi-hour recording as float32 while keeping this single
                # authoritative persistence/relabel path.
                segs = segments if segments is not None else _diar.diarize(pcm)
                timeline=_diar.format_timeline(segs)
                if output_writer is not None:
                    output_writer("diarization.txt",timeline.encode("utf-8"))
                else:
                    with open(os.path.join(d,"diarization.txt"),"w",encoding="utf-8") as f:
                        f.write(timeline)
                n = len({s for _, _, s in segs})
                print(
                    f"[recorder] diarization -> {d}/diarization.txt ({n} speakers)",
                    flush=True,
                )
                # Re-label transcript.txt from the authoritative timeline. The
                # initial transcript.txt (live labels) was already written in
                # stop(); only overwrite it when diarization actually produced
                # segments, so a failed/empty diarization leaves live labels.
                if spans and segs:
                    target_spans = [
                        s for s in spans if s.get("channel", "mic") == diar_channel
                    ]
                    if not target_spans:
                        # WP-D3 (2026-08-17 plan, item 17b): this used to be
                        # a silent no-op — diarization "succeeded" but the
                        # picked channel owned none of the transcript spans,
                        # so relabel_transcript below returns [] and nothing
                        # is ever rewritten (the 0-of-80 bug). Loud +
                        # durably journaled instead of invisible.
                        print(
                            f"[recorder] diarization relabel MISMATCH: "
                            f"0/{len(spans)} spans on channel '{diar_channel}' "
                            f"— labels NOT rewritten",
                            flush=True,
                        )
                        append_capture_incident(
                            "diarization_relabel",
                            "channel_mismatch",
                            source="sidecar",
                            session_id=os.path.basename(d.rstrip("/")) if d else None,
                            reason=f"zero-of-{len(spans)}-spans-on-{diar_channel}",
                        )
                    relabeled_target = _diar.relabel_transcript(target_spans, segs)
                    # V20 (2026-07-18 audit fix — flag was documented but never
                    # read): match cluster centroids against the voiceprint
                    # registry. Applied BEFORE screen-OCR fusion so OCR names
                    # override registry guesses (precedence: manual > OCR >
                    # registry). Registry naming is OPT-IN machinery only —
                    # never a required enrollment step (owner decision).
                    SessionRecorder._apply_registry_names(relabeled_target, enabled=registry_names)
                    # V21 (Meeting Plan V2): if the screen-OCR helper wrote name
                    # observations, fuse them into the diarized clusters and
                    # replace "Speaker N" with the real name in the outputs. No-op
                    # when name_observations.jsonl is absent (in-person meetings).
                    SessionRecorder._apply_name_fusion(
                        d, segs, target_spans, relabeled_target,input_opener=input_opener
                    )
                    relabeled_by_id = {
                        id(s): r for s, r in zip(target_spans, relabeled_target)
                    }
                    # Every span not on diar_channel (e.g. mic="You" in dual
                    # mode) passes through untouched — same order as spans.
                    relabeled = [relabeled_by_id.get(id(s), dict(s)) for s in spans]
                    lines = [
                        SessionRecorder._format_transcript_line(r) for r in relabeled
                    ]
                    # Atomic rewrite (temp + os.replace): this runs in a
                    # background thread, so a plain open("w") truncates the file
                    # and a concurrent reader (a test, or the session browser's
                    # read_session_file) can catch the empty window. os.replace is
                    # atomic — a reader always sees the whole old or whole new file.
                    _tmp = os.path.join(d, "transcript.txt.tmp")
                    rendered="\n".join(lines)+("\n" if lines else "")
                    if output_writer is not None:
                        output_writer("transcript.txt",rendered.encode("utf-8"))
                    else:
                        _private_temporary(_tmp)
                        with open(_tmp,"w",encoding="utf-8",newline="\n") as tf:
                            tf.write(rendered)
                        _replace_file(_tmp,os.path.join(d,"transcript.txt"))
                    changed = sum(
                        1
                        for r in relabeled
                        if r.get("speaker") != r.get("live_speaker")
                    )
                    print(
                        f"[recorder] transcript re-labelled from diarization "
                        f"({changed}/{len(relabeled)} lines changed)",
                        flush=True,
                    )
                    # V16 (Meeting Plan V2): relabel utterances.jsonl too, joined
                    # by utt_id (exact — no re-matching by audio span). Only rows
                    # on diar_channel are touched; every other row (e.g. mic="You"
                    # in dual mode) is left byte-identical. asr_text/mt_text are
                    # never modified — training-data content is unaffected.
                    SessionRecorder._relabel_manifest(d, relabeled_target,input_opener=input_opener,output_writer=output_writer)
                    # V18: tell a still-open HUD what changed. utt_id ("utt_<n>")
                    # is the SAME id add_utterance wrote and the SAME numeric id
                    # used as thought_id in confirmed/translation messages
                    # (_enqueue_thought_final sets job["id"] = thought["id"];
                    # _run_final_translation writes "id": f"utt_{uid}") — so the
                    # join back to thought_id is exact, no re-matching needed.
                    if on_speaker_update is not None:
                        updates = []
                        for r in relabeled_target:
                            if r.get("diarization_status") in {"unknown", "ambiguous", "unavailable"}:
                                # Keep unresolved live labels provisional.
                                # The saved row still records the evidence.
                                continue
                            utt_id = r.get("utt_id")
                            if not utt_id or not utt_id.startswith("utt_"):
                                continue
                            try:
                                thought_id = int(utt_id[len("utt_") :])
                            except ValueError:
                                continue
                            diar_speaker = r.get("diar_speaker")
                            if diar_speaker is None:
                                continue
                            # 2026-07-25: `r["speaker"]` may have been overwritten
                            # with a real registry/OCR-fused name by
                            # _apply_registry_names/_apply_name_fusion above (which
                            # run before this block and always leave `speaker` set —
                            # relabel_transcript() itself initializes it to
                            # diar_speaker, so this is never None whenever
                            # diar_speaker isn't). Broadcasting diar_speaker instead
                            # silently discarded a resolved name from the live HUD
                            # even though it was already fused into the manifest.
                            # speakerColor stays keyed on the stable cluster label
                            # (diar_speaker), not the name, so a speaker's color
                            # doesn't change color on a run where they got named.
                            updates.append(
                                {
                                    "thought_id": thought_id,
                                    "speaker": r.get("speaker") or diar_speaker,
                                    "speakerColor": _main._color_for_speaker_label(
                                        diar_speaker
                                    ),
                                }
                            )
                        if updates:
                            try:
                                on_speaker_update(
                                    {
                                        "type": "speaker_update",
                                        "updates": updates,
                                        "speaker_count": n,
                                        "final": True,
                                    }
                                )
                            except Exception as e:
                                print(
                                    f"[recorder] speaker_update callback failed: {e}",
                                    flush=True,
                                )
            except Exception as e:
                print(f"[recorder] diarization skipped: {e}", flush=True)
                # A synchronous post-job caller needs an authoritative failure,
                # not a successful return after a partial staging projection.
                # The historical background path remains best-effort because
                # no caller is waiting to observe its exception.
                if synchronous:
                    raise

        if synchronous:
            _run()
        else:
            import threading

            threading.Thread(target=_run, daemon=True).start()

    @staticmethod
    def _pick_diar_channel(pcm_by_channel: dict, spans: list | None) -> "str | None":
        """WP-D3 (2026-08-17 plan, item 17b): which ONE channel's audio the
        post-Stop diarization pass targets when `_maybe_diarize` is only
        going to be called once, the live default.

        Picks whichever channel owns the plurality of transcript spans,
        instead of the old hardcoded "system" — that hardcode assumed the
        online-mode shape (mic="You", nothing on mic worth diarizing) but
        is_dual is equally true for meeting-mode's real dual capture, where
        mic is the real far-field ROOM channel and system may own zero
        spans in an all-in-person meeting. Diarizing the channel that
        actually owns the transcript content is what `_maybe_diarize`'s
        `target_spans` filter needs to ever relabel anything — see the
        MISMATCH guard in `_maybe_diarize` for the case this still misses
        (e.g. spans tagged to neither known channel).

        Ties (including "no spans at all yet") keep "system" — the
        historical default — for stability. Returns None only when
        `pcm_by_channel` itself is empty (nothing to diarize)."""
        if not pcm_by_channel:
            return None
        spans = spans or []
        counts = {ch: 0 for ch in pcm_by_channel}
        for s in spans:
            ch = s.get("channel", "mic")
            if ch in counts:
                counts[ch] += 1
        return max(counts, key=lambda ch: (counts[ch], ch == "system"))

    @staticmethod
    def _maybe_diarize_dual(
        d: str, pcm_by_channel: dict, spans: list | None = None, on_speaker_update=None,
        output_writer=None,input_opener=None,synchronous=False,
        *, registry_names: bool = False,
    ):
        """Explicit offline pass for every channel owning a transcript span, not just one hardcoded/picked channel — the "always-dual"
        shape decision 37 calls for (in-person room speakers on "mic",
        remote participants' played-back audio on "system", both real and
        both worth relabeling). Speaker namespaces stay disjoint per
        channel (this never merges a mic cluster with a system cluster —
        it just runs the existing single-channel diarize/relabel algorithm
        once per channel and unions the results), matching the offline
        pass's existing per-channel isolation contract.

        Deliberately does NOT reuse `_maybe_diarize` by calling it twice:
        that function does a FULL transcript.txt overwrite from the raw
        `spans` it's given, so a second call using the same original spans
        would silently REVERT the first call's relabeling for every span
        on the first channel (the "other channel's spans pass through
        untouched" contract has no memory of a PRIOR pass). Channels here
        run SERIALLY in one background thread (never one thread per
        channel: two threads racing on the same transcript.txt.tmp path
        would corrupt each other's write) and each channel's relabel is
        layered onto the RUNNING `working` list — which already carries any
        earlier channel's relabeling — so nothing gets reverted.

        diarization.txt gains one `[<channel>]`-headed section per
        diarized channel (additive — grep confirms only tests parse this
        file, never the app).

        Falls back to the single-channel `_maybe_diarize` (via
        `_pick_diar_channel`) when no channel owns any span at all, so
        diarization.txt still gets written — matching `_maybe_diarize`'s
        own "best-effort, never a silent total no-op" contract.
        """
        if not diarization_enabled():
            return
        try:
            import diarize as _diar
        except Exception as e:
            print(
                f"[recorder] diarization unavailable (import failed: {e}) — "
                f"{d}/diarization.txt was NOT written this session",
                flush=True,
            )
            return
        if not _diar.available():
            print(
                f"[recorder] diarization SKIPPED for {d}: segmentation/embedding "
                f"model not found on disk (see sidecar/diarize.py MODEL_DIR) — "
                f"diarization.txt will NOT be written this session",
                flush=True,
            )
            return

        spans = spans or []
        channels = [
            ch
            for ch in pcm_by_channel
            if pcm_by_channel.get(ch) is not None
            and any(s.get("channel", "mic") == ch for s in spans)
        ]
        if not channels:
            diar_channel = SessionRecorder._pick_diar_channel(pcm_by_channel, spans)
            if diar_channel is not None:
                SessionRecorder._maybe_diarize(
                    d,
                    pcm_by_channel[diar_channel],
                    spans,
                    diar_channel=diar_channel,
                    on_speaker_update=on_speaker_update,
                    output_writer=output_writer,input_opener=input_opener,synchronous=synchronous,
                )
            return

        def _run():
            try:
                # Accumulates relabels ACROSS channels: channel 2's
                # pass-through of channel 1's spans must carry channel 1's
                # ALREADY-relabeled dicts forward, not the original
                # live-tracker labels (see docstring).
                working = list(spans)
                sections = []
                total_speakers = 0
                all_updates = []
                for ch in sorted(channels):
                    pcm = pcm_by_channel.get(ch)
                    if pcm is None:
                        continue
                    segs = _diar.diarize(pcm)
                    n = len({s for _, _, s in segs})
                    sections.append(f"[{ch}]\n" + _diar.format_timeline(segs))
                    target_spans = [s for s in working if s.get("channel", "mic") == ch]
                    if not target_spans or not segs:
                        if segs and working:
                            print(
                                f"[recorder] diarization relabel MISMATCH: "
                                f"0/{len(working)} spans on channel '{ch}' — "
                                f"labels NOT rewritten",
                                flush=True,
                            )
                            append_capture_incident(
                                "diarization_relabel",
                                "channel_mismatch",
                                source="sidecar",
                                session_id=os.path.basename(d.rstrip("/"))
                                if d
                                else None,
                                reason=f"zero-of-{len(working)}-spans-on-{ch}",
                            )
                        continue
                    total_speakers += n
                    relabeled_target = _diar.relabel_transcript(target_spans, segs)
                    SessionRecorder._apply_registry_names(relabeled_target, enabled=registry_names)
                    SessionRecorder._apply_name_fusion(
                        d, segs, target_spans, relabeled_target,input_opener=input_opener
                    )
                    relabeled_by_id = {
                        id(s): r for s, r in zip(target_spans, relabeled_target)
                    }
                    # Layer this channel's relabel onto `working` in place of
                    # the matching entries; every other entry (untouched
                    # raw span OR an earlier channel's already-relabeled
                    # dict) passes through exactly as it was.
                    working = [relabeled_by_id.get(id(s), s) for s in working]
                    SessionRecorder._relabel_manifest(d, relabeled_target,input_opener=input_opener,output_writer=output_writer)
                    for r in relabeled_target:
                        if r.get("diarization_status") in {"unknown", "ambiguous", "unavailable"}:
                            continue
                        utt_id = r.get("utt_id")
                        if not utt_id or not utt_id.startswith("utt_"):
                            continue
                        try:
                            thought_id = int(utt_id[len("utt_") :])
                        except ValueError:
                            continue
                        diar_speaker = r.get("diar_speaker")
                        if diar_speaker is None:
                            continue
                        all_updates.append(
                            {
                                "thought_id": thought_id,
                                "speaker": r.get("speaker") or diar_speaker,
                                "speakerColor": _main._color_for_speaker_label(
                                    diar_speaker
                                ),
                            }
                        )

                timeline="\n".join(sections) if sections else _diar.format_timeline([])
                if output_writer is not None:
                    output_writer("diarization.txt",timeline.encode("utf-8"))
                else:
                    with open(os.path.join(d,"diarization.txt"),"w",encoding="utf-8") as f:
                        f.write(timeline)
                print(
                    f"[recorder] diarization -> {d}/diarization.txt "
                    f"({total_speakers} speakers across {len(channels)} channel(s))",
                    flush=True,
                )

                # `working` is the SAME length/order as `spans` — every
                # entry is either the original span object or a same-
                # utterance relabeled replacement (belt-and-braces, mirrors
                # _maybe_diarize's own invariant).
                assert len(working) == len(spans)
                lines = [SessionRecorder._format_transcript_line(r) for r in working]
                _tmp = os.path.join(d, "transcript.txt.tmp")
                rendered="\n".join(lines)+("\n" if lines else "")
                if output_writer is not None:
                    output_writer("transcript.txt",rendered.encode("utf-8"))
                else:
                    _private_temporary(_tmp)
                    with open(_tmp,"w",encoding="utf-8",newline="\n") as tf:
                        tf.write(rendered)
                    _replace_file(_tmp,os.path.join(d,"transcript.txt"))
                changed = sum(
                    1 for r in working if r.get("speaker") != r.get("live_speaker")
                )
                print(
                    f"[recorder] transcript re-labelled from diarization "
                    f"({changed}/{len(working)} lines changed)",
                    flush=True,
                )
                if on_speaker_update is not None and all_updates:
                    try:
                        on_speaker_update(
                            {
                                "type": "speaker_update",
                                "updates": all_updates,
                                "speaker_count": total_speakers,
                                "final": True,
                            }
                        )
                    except Exception as e:
                        print(
                            f"[recorder] speaker_update callback failed: {e}",
                            flush=True,
                        )
            except Exception as e:
                print(f"[recorder] diarization skipped: {e}", flush=True)
                if synchronous:
                    raise

        if synchronous:
            _run()
        else:
            threading.Thread(target=_run, daemon=True).start()

    def add_name_observation(self, obs: dict):
        """V30: append one screen-OCR observation (sent live by the
        `screen-names` helper over WS) to <session>/name_observations.jsonl —
        the file `_apply_name_fusion` reads back at diarization time. Only ever
        writes into the ACTIVE session dir (no session -> observation dropped);
        the schema per row is what `screen_names.fuse_offline` consumes
        (`wall_ts` seconds-of-day + `active_name`/`active_confidence`).
        Best-effort — never raises into the WS handler."""
        if self.dir is None or not isinstance(obs, dict):
            return
        try:
            row = {k: v for k, v in obs.items() if k != "type"}
            if row.get("wall_ts") is None:
                now = _datetime.datetime.now()
                row["wall_ts"] = (
                    now.hour * 3600
                    + now.minute * 60
                    + now.second
                    + now.microsecond / 1e6
                )
            with open(
                os.path.join(self.dir, "name_observations.jsonl"), "a", encoding="utf-8"
            ) as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[recorder] name observation dropped: {e}", flush=True)

    @staticmethod
    def _apply_registry_names(relabeled_target: list, *, enabled: bool = False):
        """Overlay opted-in enrolled real names onto
        diarized clusters by open-set centroid match. Needs the recluster
        diarization backend (the only one that exposes per-cluster centroids,
        diarize.LAST_CENTROIDS); silently no-ops otherwise. `diar_speaker`
        keeps the "Speaker N" cluster label — reversible, like OCR fusion.
        Best-effort: never raises."""
        if not enabled:
            return
        try:
            import diarize as _diar
            import registry as _registry

            cents = dict(getattr(_diar, "LAST_CENTROIDS", None) or {})
            if not cents:
                return
            reg = _registry.SpeakerRegistry().load()
            if not reg.meta.get("speakers"):
                return
            names = {}
            for idx, cent in cents.items():
                cohort = [c for j, c in cents.items() if j != idx]
                m = reg.match(np.asarray(cent, dtype=np.float32), cohort_extra=cohort)
                if m.get("name"):
                    names[f"Speaker {int(idx) + 1}"] = m["name"]
            if not names:
                return
            for r in relabeled_target:
                if r.get("diar_speaker") in names:
                    r["speaker"] = names[r["diar_speaker"]]
            print(
                f"[recorder] registry matched {len(names)} enrolled speaker(s)",
                flush=True,
            )
        except Exception as e:
            print(f"[recorder] registry naming skipped: {e}", flush=True)

    @staticmethod
    def _apply_name_fusion(
        d: str, segs: list, target_spans: list, relabeled_target: list,input_opener=None
    ):
        """V21: read `<session>/name_observations.jsonl` (written live by the
        screen-OCR helper), fuse names onto the diarized clusters, and overwrite
        each relabeled row's `speaker` with the matched real name (keeping
        `diar_speaker` = the "Speaker N" cluster label so the mapping is
        reversible). Mutates `relabeled_target` in place. No-op — and never
        raises — when the observations file is absent (in-person meetings) or the
        wall<->audio anchors can't be built."""
        path = os.path.join(d, "name_observations.jsonl")
        if input_opener is None and not os.path.isfile(path):
            return
        try:
            import screen_names
            import time_map

            observations = []
            with (input_opener("name_observations.jsonl") if input_opener is not None else open(path,"r",encoding="utf-8")) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            observations.append(json.loads(line))
                        except Exception:
                            pass
            anchors = [
                (time_map.parse_wall(s.get("ts")), float(s.get("audio_start") or 0.0))
                for s in target_spans
                if time_map.parse_wall(s.get("ts")) is not None
            ]
            mapper = time_map.WallToAudio(anchors)
            names = screen_names.fuse_offline(observations, segs, mapper)
            if not names:
                return
            for r in relabeled_target:
                cluster = r.get("diar_speaker")
                if cluster in names:
                    r["speaker"] = names[cluster]
            print(
                f"[recorder] fused {len(names)} screen name(s) into speaker labels",
                flush=True,
            )
        except Exception as e:
            print(f"[recorder] name fusion skipped: {e}", flush=True)

    @staticmethod
    def rename_in_session(session_dir: str, old_label: str, new_name: str) -> int:
        """V21/V30 manual-rename fallback: replace a speaker label with a real
        name across a SAVED session's transcript, utterances and summary. Manual
        renames are supreme (they win over any OCR/registry guess). Returns the
        number of manifest rows changed. A zero return is an honest no-op;
        publication failures raise only after the original canonical files
        have been restored and verified.

        Safety (2026-08-11 invariant audit): `session_dir` is CONFINED to one
        of the two server-owned session roots (legacy recordings/ or current
        sessions/). This is the one command that rewrites a SAVED session, so
        a stray/hostile localhost WS client must not be able to point it at an
        arbitrary directory. Before the first rewrite, each file gets a
        one-time `.pre-rename` snapshot so the original labels are always
        recoverable."""
        if not old_label or not new_name:
            return 0
        try:
            bases = {
                os.path.realpath(_main._recordings_base()),
                os.path.realpath(_main._sessions_base()),
            }
            target = os.path.realpath(session_dir)
            if not any(
                target == base or target.startswith(base + os.sep) for base in bases
            ):
                print(
                    f"[recorder] rename refused: {session_dir!r} is outside session roots",
                    flush=True,
                )
                return 0
        except Exception:
            return 0

        def _regular_file(path: str) -> bool:
            try:
                return stat.S_ISREG(os.lstat(path).st_mode)
            except OSError:
                return False

        def _snapshot_once(path: str):
            bak = path + ".pre-rename"
            if os.path.lexists(bak):
                return
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_CLOEXEC"):
                flags |= os.O_CLOEXEC
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            if os.name == "nt":  # mode bits do nothing: create it owner-only first
                from windows_session_output import create_private_file

                if not create_private_file(bak):
                    return
                flags &= ~(os.O_CREAT | os.O_EXCL)
            try:
                destination_fd = os.open(bak, flags, 0o600)
            except OSError:
                if os.name == "nt":  # an empty backup would pass for a real one
                    with contextlib.suppress(OSError):
                        os.unlink(bak)
                raise
            source_fd = None
            try:
                source_flags = os.O_RDONLY
                if hasattr(os, "O_CLOEXEC"):
                    source_flags |= os.O_CLOEXEC
                if hasattr(os, "O_NOFOLLOW"):
                    source_flags |= os.O_NOFOLLOW
                source_fd = os.open(path, source_flags)
                if not stat.S_ISREG(os.fstat(source_fd).st_mode):
                    raise OSError("rename source is not a regular file")
                with (
                    os.fdopen(source_fd, "rb") as source,
                    os.fdopen(destination_fd, "wb") as destination,
                ):
                    source_fd = None
                    destination_fd = None
                    shutil.copyfileobj(source, destination)
            except Exception:
                if source_fd is not None:
                    os.close(source_fd)
                if destination_fd is not None:
                    os.close(destination_fd)
                with contextlib.suppress(OSError):
                    os.unlink(bak)
                raise

        def _stage_text(path: str, text: str) -> str:
            """Write one complete replacement beside its destination."""
            descriptor, temporary = tempfile.mkstemp(
                prefix=f".{os.path.basename(path)}.rename-",
                dir=os.path.dirname(path),
            )
            try:
                with contextlib.suppress(OSError, AttributeError):  # no fchmod on Windows
                    os.fchmod(descriptor, stat.S_IMODE(os.lstat(path).st_mode))
                if os.name == "nt":  # mkstemp's file inherits the folder's access
                    os.close(descriptor)
                    descriptor = -1
                    _private_temporary(temporary)
                    descriptor = os.open(temporary, os.O_WRONLY)
                with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                    descriptor = -1
                    handle.write(text)
                    handle.flush()
                    os.fsync(handle.fileno())
                return temporary
            except Exception:
                if descriptor >= 0:
                    os.close(descriptor)
                with contextlib.suppress(OSError):
                    os.unlink(temporary)
                raise

        def _read_text(path: str) -> str:
            flags = os.O_RDONLY
            if hasattr(os, "O_CLOEXEC"):
                flags |= os.O_CLOEXEC
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            descriptor = os.open(path, flags)
            try:
                if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                    raise OSError("rename source is not a regular file")
                with os.fdopen(descriptor, encoding="utf-8") as handle:
                    descriptor = -1
                    return handle.read()
            finally:
                if descriptor >= 0:
                    os.close(descriptor)

        tpath = os.path.join(session_dir, "transcript.txt")
        mpath = os.path.join(session_dir, "utterances.jsonl")
        for candidate in (tpath, mpath):
            if os.path.lexists(candidate) and not _regular_file(candidate):
                print(
                    f"[recorder] rename refused: {candidate!r} is not a regular file",
                    flush=True,
                )
                return 0
        # The review UI is backed by utterances.jsonl. With no manifest there
        # is no row it can rename and no success it can honestly project.
        if not _regular_file(mpath):
            return 0

        originals = {mpath: _read_text(mpath)}
        out = []
        changed = 0
        for line in originals[mpath].splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except Exception:
                out.append(line)
                continue
            if not isinstance(row, dict):
                out.append(line)
                continue
            if row.get("speaker") == old_label:
                row["speaker"] = new_name
                changed += 1
            out.append(json.dumps(row, ensure_ascii=False))
        if changed == 0:
            return 0

        replacements = {mpath: "".join(line + "\n" for line in out)}
        if _regular_file(tpath):
            originals[tpath] = _read_text(tpath)
            # Transcript lines look like "[HH:MM:SS] <label> (lang): ...".
            rewritten = originals[tpath].replace(f"] {old_label} (", f"] {new_name} (")
            if rewritten == originals[tpath]:
                raise OSError(
                    "speaker label exists in utterances.jsonl but not transcript.txt"
                )
            replacements[tpath] = rewritten

        label_pattern = re.compile(
            rf"(?<!\w){re.escape(old_label)}"
            r"(?=(?:은|는|이|가|을|를|의|에서|에게|에|와|과|도|만|으로|로)?(?!\w))"
        )

        def _rename_summary_text(value):
            return label_pattern.sub(lambda _match: new_name, value)

        for name in ("summary.json", "summary.txt"):
            path = os.path.join(session_dir, name)
            if not os.path.lexists(path):
                continue
            if not _regular_file(path):
                raise OSError("speaker rename summary is not a regular file")
            original = _read_text(path)
            if name.endswith(".json"):
                structured = json.loads(original)
                if isinstance(structured, dict) and "_malbit_summary_publication" in structured:
                    raise ValueError("speaker rename of recovery-bound summaries is unavailable")
                renamed = copy.deepcopy(structured)
                if isinstance(renamed, dict):
                    for section in ("decisions", "action_items", "open_questions", "key_points"):
                        items = renamed.get(section)
                        if not isinstance(items, list):
                            continue
                        for item in items:
                            if not isinstance(item, dict):
                                continue
                            for field in ("text", "owner"):
                                if isinstance(item.get(field), str):
                                    item[field] = _rename_summary_text(item[field])
                if renamed == structured:
                    continue
                rewritten = json.dumps(renamed, ensure_ascii=False, indent=2) + "\n"
            else:
                rewritten = _rename_summary_text(original)
                if rewritten == original:
                    continue
            originals[path] = original
            replacements[path] = rewritten

        # Prepare every byte — including rollback copies — before publishing
        # the canonical files. There is no portable multi-file rename syscall;
        # this transaction therefore publishes in a tight sequence and, on
        # any failure or failed verification, restores every published path
        # from its already-fsynced rollback stage before reporting failure.
        order = [path for path in (tpath, mpath) if path in replacements]
        order.extend(path for path in replacements if path not in order)
        staged: dict[str, str | None] = {}
        rollback: dict[str, str | None] = {}
        try:
            for path in order:
                _snapshot_once(path)
            for path in order:
                staged[path] = _stage_text(path, replacements[path])
                rollback[path] = _stage_text(path, originals[path])

            published: list[str] = []
            try:
                for path in order:
                    os.replace(staged[path], path)
                    staged[path] = None
                    published.append(path)
                for path in order:
                    if _read_text(path) != replacements[path]:
                        raise OSError(f"speaker rename verification failed for {path}")
            except Exception as publication_error:
                rollback_errors = []
                for path in reversed(published):
                    rollback_path = rollback[path]
                    try:
                        os.replace(rollback_path, path)
                        rollback[path] = None
                    except Exception as rollback_error:
                        # A failure may be specific to os.replace (including the
                        # injected second-publication regression). A fresh,
                        # fsynced stage plus POSIX rename is the independent
                        # fallback before we declare rollback failed.
                        fallback = None
                        try:
                            fallback = _stage_text(path, originals[path])
                            os.rename(fallback, path)
                            fallback = None
                        except Exception as fallback_error:
                            rollback_errors.append(
                                (path, rollback_error, fallback_error)
                            )
                        finally:
                            if fallback is not None:
                                with contextlib.suppress(OSError):
                                    os.unlink(fallback)
                for path in order:
                    try:
                        restored = _read_text(path) == originals[path]
                    except Exception as verification_error:
                        rollback_errors.append((path, verification_error))
                    else:
                        if not restored:
                            rollback_errors.append((path, "content mismatch"))
                if rollback_errors:
                    raise OSError(
                        f"speaker rename failed and rollback could not be verified: "
                        f"{rollback_errors!r}"
                    ) from publication_error
                raise OSError(
                    "speaker rename publication failed; original files restored"
                ) from publication_error
        finally:
            for temporary in (*staged.values(), *rollback.values()):
                if temporary is not None:
                    with contextlib.suppress(OSError):
                        os.unlink(temporary)
        return changed

    @staticmethod
    def _relabel_manifest(d: str, relabeled_target: list,input_opener=None,output_writer=None):
        """V16 (Meeting Plan V2): atomically rewrite utterances.jsonl with the
        diarization-authoritative speaker, joined to each row by `utt_id`
        (exact — `relabeled_target` already carries `utt_id` from
        add_transcript, matching the `id` field add_utterance wrote). Adds
        `live_speaker` (the original online-tracker label) and `diar_speaker`
        (this pass's label) alongside the updated `speaker`; every other field
        (asr_text, mt_text, timing, ...) is preserved byte-identical. Rows with
        no match (a different channel, or an older session with no utt_id) are
        left completely untouched. Legacy filesystem use is best-effort;
        explicit staged input/output callbacks propagate failures so refusal
        cannot be reported as successful staged publication."""
        path = os.path.join(d, "utterances.jsonl")
        if input_opener is None and not os.path.isfile(path):
            return
        by_id = {r["utt_id"]: r for r in relabeled_target if r.get("utt_id")}
        if not by_id:
            return
        try:
            with (input_opener("utterances.jsonl") if input_opener is not None else open(path,"r",encoding="utf-8")) as f:
                raw_lines = f.readlines()
        except Exception as e:
            if input_opener is not None:
                raise
            print(f"[recorder] manifest relabel read skipped: {e}", flush=True)
            return
        out_lines = []
        touched = 0
        for line in raw_lines:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except Exception:
                out_lines.append(
                    line.rstrip("\n")
                )  # malformed row: pass through untouched
                continue
            r = by_id.get(row.get("id"))
            if r is not None:
                # 2026-07-25: was `r.get("diar_speaker", ...)`, which re-reads the
                # raw "Speaker N" cluster label and silently discards a real
                # registry/OCR-fused name — relabel_transcript() initializes
                # r["speaker"] to diar_speaker and _apply_registry_names/
                # _apply_name_fusion (run earlier, same pass) overwrite ONLY
                # r["speaker"] with a resolved name, by design, so it never
                # reaches the training manifest even though the docstring above
                # calls `speaker` "the updated" value. r.get("speaker") is always
                # set whenever diar_speaker is (same guarantee), so this is a
                # strict fix, not a behavior change for unnamed sessions.
                row["speaker"] = r.get("speaker") or r.get(
                    "diar_speaker", row.get("speaker")
                )
                row["live_speaker"] = r.get("live_speaker")
                row["diar_speaker"] = r.get("diar_speaker")
                row["diarization_status"] = r.get("diarization_status")
                row["diarization_confidence"] = r.get("diarization_confidence")
                row["diarization_coverage"] = r.get("diarization_coverage")
                row["diarization_candidates"] = r.get("diarization_candidates")
                if "diarization_overlap" in r:
                    row["diarization_overlap"] = r["diarization_overlap"]
                touched += 1
            out_lines.append(json.dumps(row, ensure_ascii=False))
        try:
            _tmp = path + ".tmp"
            rendered="".join(line+"\n" for line in out_lines)
            if output_writer is not None:
                output_writer("utterances.jsonl",rendered.encode("utf-8"))
            else:
                _private_temporary(_tmp)
                with open(_tmp,"w",encoding="utf-8",newline="\n") as f:
                    f.write(rendered)
                _replace_file(_tmp,path)
            print(
                f"[recorder] utterances.jsonl re-labelled from diarization "
                f"({touched}/{len(out_lines)} rows)",
                flush=True,
            )
        except Exception as e:
            if output_writer is not None:
                raise
            print(f"[recorder] manifest relabel write skipped: {e}", flush=True)


def _one_session_authority(method):
    """Windows: one record's rows, event and counter commit without interleaving."""
    if os.name != "nt":
        return method

    @functools.wraps(method)
    def locked(self, *args, **kwargs):
        with self._state_lock:
            return method(self, *args, **kwargs)

    return locked


# Windows: every later label writer rebuilds the meeting's label from
# recoverable_work, so a capture fault needs a row there or it reads "complete".
# Nothing retries this row.
_CAPTURE_INCOMPLETE_WORK = {
    "artifact": "capture",
    "status": "failed",
    "detail": "authoritative audio incomplete",
}


class DurableSessionRecorder(SessionRecorder):
    """Session format v2: disk-backed PCM, atomic state, append-only journal.

    Only a five-second per-channel float ring remains in RAM. Audio slicing,
    WAV creation and mixing read fixed-size blocks from canonical PCM files.
    """

    SCHEMA_VERSION = 2
    RING_SAMPLES = SESSION_SAMPLE_RATE * 5
    BLOCK_SAMPLES = SESSION_SAMPLE_RATE
    MAX_VALIDATED_SESSION_SECONDS = 8 * 60 * 60
    # Startup recovery runs before the sidecar can serve the UI.  Every source
    # and every validation pass therefore has both a finite byte ceiling and a
    # finite wall-clock budget.  Eight hours is already the recorder's public
    # maximum session duration; five minutes leaves ample time for an 879 MiB
    # PCM on slow external storage without permitting a FIFO/growing-file or
    # pathological archive to stall startup forever.
    MAX_RECOVERY_IO_SECONDS = 5 * 60.0
    JOURNAL_RESERVE_BYTES = 64 * 1024**2
    STORAGE_SAFETY_BYTES = 512 * 1024**2
    ARTIFACT_STATUS_VALUES = frozenset(
        {
            "pending",
            "in_progress",
            "complete",
            "deferred",
            "failed",
            "disabled",
        }
    )
    RECOVERABLE_ARTIFACTS = frozenset({"asr", "mt", "transcript", "summary"})
    # Opt-in v3 shadow (session_v3_mirror=true). None on every recorder unless
    # a V3Supervisor attached one -- see session_v3_bridge. Declared as a CLASS
    # attribute so the default path is a single attribute load and a False
    # branch, and so a recorder constructed directly (as most tests do) can
    # never accidentally acquire one.
    _v3_mirror = None

    _private_journals = os.name == "nt"

    def __init__(
        self,
        *,
        encode_mp3: bool = True,
        capture_receipt_mode: capture_hwm.CaptureHWMReceiptMode = (
            capture_hwm.CaptureHWMReceiptMode.FULL_COMMIT_MAIN_V1
        ),
    ):
        super().__init__(encode_mp3=encode_mp3)
        self._fail_closed_writes = True
        self.session_id = None
        self._event_seq = 0
        self._sample_counts = {ch: 0 for ch in self.CHANNELS}
        self._ring_sample_counts = {ch: 0 for ch in self.CHANNELS}
        # File bytes and sample coordinates form one receipt transaction.
        # Keep classification atomic even when an embedder invokes capture
        # from more than one thread.
        self._audio_append_lock = threading.RLock()
        self._seal_lock = threading.Lock()
        self._audio_quiesced = False
        self._state_lock = threading.RLock()
        self._state = {}
        self._external_event_seq: dict[str, int] = {}
        self._sealed = False
        # True only after this recorder exclusively created (or safely claimed
        # the exact helper-spool bootstrap shape of) its candidate directory.
        # A collision path must never mutate the pre-existing victim directory.
        self._owns_staging_dir = False
        # True only after the durable "recording" transition has committed.
        # session_id/dir are staging fields and are not admission authority.
        self._capture_admitted = False
        self._audio_write_error: str | None = None
        # A channel is latched here when an incomplete append cannot be proven
        # rolled back to its exact prior byte boundary. No later frame may earn
        # a canonical receipt against that file until verified helper-spool
        # reconciliation (or recorder rotation) repairs it.
        self._audio_channel_poisoned = {ch: False for ch in self.CHANNELS}
        self._audio_channel_poison: dict[str, dict] = {}
        self._capture_faults: list[str] = []
        # True only while every fault recorded via mark_capture_fault this
        # session is non-fatal to the authenticated canonical prefix: either a
        # client-declared, correctly padded discontinuity or an explicitly
        # recoverable missing terminal after a stable HWM seal. Any ordinary
        # capture fault flips it false permanently. The historical name is
        # retained to avoid widening the already-frozen Stop surface.
        self._capture_fault_all_declared: bool = True
        self._capture_recoverable_prefix_faults: set[str] = set()
        # R-4: `_processing_faults` is now the RENDERED, bounded projection of
        # `_processing_fault_kinds` (the in-memory fold). Every existing reader
        # -- stop()'s degraded test, `_final_artifact_status`'s asr detail,
        # session.json -- keeps seeing a list[str] and is unchanged.
        self._processing_faults: list[str] = []
        self._processing_fault_kinds: dict[str, dict] = {}
        self._processing_fault_overflow: int = 0
        self._processing_fault_last_flush: float = 0.0
        self._processing_fault_dirty: bool = False
        # R-9: per-UTTERANCE artifact accounting. The ledger used to count
        # EVENTS, and streaming re-finals emit `final_asr` 2-3 times for one
        # utterance (main.py re-confirms the still-active thought on every
        # decode and then again when it flushes, with the same thought id), so
        # a completely clean 70-utterance run produced 85 "expected" MT
        # artifacts and self-reported `complete_degraded` with "15 of 85
        # require recovery" -- bookkeeping, not loss. Counting distinct
        # utterance ids is what makes `complete_degraded` mean something.
        self._artifact_utterance_ids: dict[str, set[str]] = {}
        self._external_artifact_utterance_ids: dict[tuple[str, str], set[str]] = {}
        # Deterministic reliability tests can install a callable process-crash
        # injector. It is intentionally not configurable through the
        # environment, so production cannot accidentally enable it.
        self._transition_fault_injector = None
        # Power-loss capture authority is recorder-incarnation scoped.  The
        # UUID is minted for every start() and included in the very first
        # fsynced session.json before a HWM database may be created.  The
        # coordinator is lazy because legacy/browser capture has no protocol-v3
        # helper lease and must keep using the established v2 writer.
        self.recorder_incarnation: str | None = None
        self._capture_durability = None
        self._capture_durability_sealed_receipt = None
        self._capture_hwm_receipt_mode = capture_receipt_mode
        # One immutable-by-convention activation decision is captured before
        # Start acquires a lifecycle lease or creates any session artifact.
        # READY, frame batching, Stop, and recovery must never re-read a
        # process environment that can change while the meeting is live.
        self._capture_authority_selection = None
        self._capture_ingress_metrics = self._empty_capture_ingress_metrics()
        self._capture_durability_init_lock = threading.Lock()
        self._lifecycle_producer_lease = None

    def close(self) -> None:
        """Release recorder descriptors and any live stable-capture owner.

        Process teardown is not a Stop: it must not synthesize a SEALED
        lifecycle or discard crash-recoverable PCM.  It must, however, join
        the non-daemon capture worker.  Otherwise an active protocol-v3
        meeting keeps Python alive indefinitely after shutdown (and after a
        test session has already printed its final result).
        """
        coordinator = None
        close_error: BaseException | None = None
        with self._capture_durability_init_lock:
            coordinator = self._capture_durability
            if coordinator is not None:
                try:
                    coordinator.close()
                except BaseException as exc:
                    close_error = exc
        # Always release the legacy/log descriptors and the session-lifetime
        # producer owner even when stable capture reports a cleanup failure.
        try:
            super().close()
        finally:
            if self.dir is not None:
                self.last_dir = self.dir
                self.dir = None
            self._capture_admitted = False
            lease, self._lifecycle_producer_lease = (
                self._lifecycle_producer_lease,
                None,
            )
            if lease is not None:
                lease.close()
        if close_error is not None:
            raise close_error

    def _inject_transition_fault(self, state: str) -> None:
        injector = self._transition_fault_injector
        if callable(injector):
            injector(state)

    @staticmethod
    def _artifact_entry(
        status: str, *, expected: int = 0, completed: int = 0, detail: str | None = None
    ) -> dict:
        if status not in DurableSessionRecorder.ARTIFACT_STATUS_VALUES:
            raise SessionPersistenceError(f"invalid artifact status: {status}")
        entry = {
            "status": status,
            "expected": max(0, int(expected)),
            "completed": max(0, int(completed)),
        }
        if detail:
            entry["detail"] = str(detail)
        return entry

    @classmethod
    def _initial_artifact_status(cls) -> dict:
        return {
            "asr": cls._artifact_entry("pending"),
            "mt": cls._artifact_entry("pending"),
            "transcript": cls._artifact_entry("pending"),
            # F-09 (2026-08-08 audit): was `== "1"`, which seeded
            # `summary: disabled` on every fresh install while stop() below
            # scheduled `post_jobs["summary"] = "deferred"` for the very same
            # session. One predicate now answers for both.
            "summary": cls._artifact_entry(
                "deferred" if auto_summary_enabled() else "disabled"
            ),
            # The append-only events journal is created and fsynced before the
            # recording state is acknowledged. It is therefore a durable
            # artifact in its own right, rather than an implicit side effect.
            "ledger": cls._artifact_entry("complete", expected=1, completed=1),
        }

    @classmethod
    def _validate_artifact_status(cls, artifacts: dict) -> None:
        expected_names = {"asr", "mt", "transcript", "summary", "ledger"}
        if set(artifacts) != expected_names:
            raise SessionPersistenceError(
                "artifact status ledger is missing required entries"
            )
        for name, entry in artifacts.items():
            if not isinstance(entry, dict):
                raise SessionPersistenceError(
                    f"artifact status entry is not an object: {name}"
                )
            if entry.get("status") not in cls.ARTIFACT_STATUS_VALUES:
                raise SessionPersistenceError(
                    f"invalid {name} artifact status: {entry.get('status')}"
                )
            expected = entry.get("expected")
            completed = entry.get("completed")
            if (
                not isinstance(expected, int)
                or isinstance(expected, bool)
                or not isinstance(completed, int)
                or isinstance(completed, bool)
                or expected < 0
                or completed < 0
            ):
                raise SessionPersistenceError(f"invalid {name} artifact counters")

    @classmethod
    def _recoverable_work(
        cls, artifacts: dict, extra: list[dict] | None = None
    ) -> list[dict]:
        work = []
        for name in sorted(cls.RECOVERABLE_ARTIFACTS):
            entry = artifacts[name]
            if entry["status"] in {"deferred", "failed"}:
                row = {"artifact": name, "status": entry["status"]}
                if entry.get("detail"):
                    row["detail"] = entry["detail"]
                work.append(row)
        for row in extra or []:
            if row not in work:
                work.append(row)
        return work

    def _write_artifact_status(
        self, artifacts: dict, *, extra_recoverable: list[dict] | None = None
    ):
        self._validate_artifact_status(artifacts)
        prior = dict(self._state) if os.name == "nt" else None
        self._state["artifact_status"] = artifacts
        # M-10/C-5: one durable, session-level denominator for whether admitted
        # authoritative utterances reached a persisted MT terminal. Keep this
        # derived from the artifact ledger so crash recovery and late replay
        # update it through the same atomic state write.
        admitted = max(0, int(artifacts["mt"].get("expected", 0)))
        resolved = min(admitted, max(0, int(artifacts["mt"].get("completed", 0))))
        self._state["terminal_resolution"] = {
            "admitted": admitted,
            "resolved": resolved,
            "unresolved": admitted - resolved,
            "rate": (round(resolved / admitted, 6) if admitted else None),
        }
        self._state["recoverable_work"] = self._recoverable_work(
            artifacts, extra_recoverable
        )
        try:
            self._atomic_state()
        except BaseException:
            if prior is not None:  # a retry must not count on an unsaved counter
                self._state.clear()
                self._state.update(prior)
            raise

    def _note_artifact_result(self, artifact: str, utterance_id=None):
        """Durably advance an authoritative derived-artifact counter.

        R-9 (2026-08-08 audit, §4.5). `utterance_id`, when the caller has one,
        makes this idempotent PER UTTERANCE rather than per event. The live
        pipeline re-confirms the still-open thought on every decode and then
        confirms it once more when it flushes, all under the same thought id,
        so `final_asr` fires 2-3 times for one utterance. Counting those as
        separate expected MT artifacts is what made a clean 70-utterance run
        claim "15 of 85 authoritative utterances require recovery" and seal
        itself `complete_degraded`. The EVENT is still journaled every time
        (the ledger is the forensic record); only the COUNTER dedupes.
        """
        if not self.dir or artifact not in {"asr", "mt", "transcript"}:
            return
        with self._state_lock:
            if self._state.get("lifecycle_state") in {
                "complete", "complete_degraded", "failed"
            }:
                committed = self._note_external_artifact_result(
                    self.session_id, artifact, utterance_id
                )
                # The native MT count loop reads this cache while holding the
                # same RLock. Observe the committed disk ledger without ever
                # publishing the stale whole recorder cache again.
                for field in ("artifact_status", "recoverable_work",
                              "lifecycle_state", "updated_at"):
                    self._state[field] = committed[field]
                return
            seen = self._artifact_utterance_ids.setdefault(artifact, set())
            key = str(utterance_id) if utterance_id is not None else None
            if key is not None and key in seen:
                return
            artifacts = {
                name: dict(entry)
                for name, entry in self._state["artifact_status"].items()
            }
            entry = artifacts[artifact]
            entry["completed"] += 1
            entry["status"] = "in_progress"
            if artifact == "asr":
                artifacts["asr"]["expected"] = artifacts["asr"]["completed"]
                artifacts["mt"]["expected"] = artifacts["asr"]["completed"]
                artifacts["transcript"]["expected"] = artifacts["asr"]["completed"]
            self._write_artifact_status(artifacts)
            if key is not None:
                seen.add(key)

    def _final_artifact_status(
        self,
        post_jobs: dict,
        detail: str | None = None,
        unresolved_mt: int = 0,
        pending_asr: int = 0,
    ) -> tuple[dict, list[dict]]:
        """Fold terminal artifact status from counters plus durable liabilities.

        ``unresolved_mt`` (R-3) is admitted MT with no completion marker in
        `deferred_jobs.jsonl`. The mt/transcript counters below can only see
        work that COMPLETED, so a job that was admitted and then abandoned
        looks identical to a job that never existed. Passing the journal's own
        count in is what stops a session with outstanding translations from
        writing `mt: complete`. ``pending_asr`` is the corresponding exact-audio
        liability in `pending_finals.jsonl`; Stop must publish the same ASR
        deferral that startup reconciliation would, not require a later process
        to correct an already-sealed session ledger.
        """
        artifacts = {
            name: dict(entry) for name, entry in self._state["artifact_status"].items()
        }
        expected = artifacts["asr"]["completed"]
        pending_asr = max(0, int(pending_asr))
        # An owned audio range still needs an outcome. Only authoritative
        # speech contributes to the transcript count.
        artifacts["asr"]["expected"] = expected
        if pending_asr:
            artifacts["asr"]["status"] = "deferred"
            artifacts["asr"]["detail"] = (
                f"{pending_asr} authoritative decode(s) remain in "
                f"{PENDING_ASR_DEFERRAL_MARKER}"
            )
        else:
            artifacts["asr"]["status"] = "complete"
            artifacts["asr"].pop("detail", None)
        for name in ("mt", "transcript"):
            artifacts[name]["expected"] = expected
            missing = max(0, expected - artifacts[name]["completed"])
            if missing:
                artifacts[name]["status"] = "deferred"
                artifacts[name]["detail"] = (
                    f"{missing} of {expected} authoritative utterances require recovery"
                )
            else:
                artifacts[name]["status"] = "complete"
                artifacts[name].pop("detail", None)
        if unresolved_mt > 0:
            # R-3: the durable admission journal outranks the counters. These
            # utterances were admitted for translation and never terminally
            # resolved, so the honest terminal state is "deferred, replayable"
            # -- which is what schedules the finalize post-job that actually
            # delivers them.
            artifacts["mt"]["status"] = "deferred"
            artifacts["mt"]["detail"] = _admitted_mt_detail(unresolved_mt)
        if self._processing_faults:
            artifacts["asr"]["status"] = "deferred"
            fault_detail = "; ".join(self._processing_faults)
            existing_detail = str(artifacts["asr"].get("detail") or "")
            artifacts["asr"]["detail"] = (
                f"{existing_detail}; {fault_detail}"
                if existing_detail
                else fault_detail
            )
        summary = post_jobs.get("summary", "disabled")
        if summary not in self.ARTIFACT_STATUS_VALUES:
            raise SessionPersistenceError(f"invalid summary post-job status: {summary}")
        artifacts["summary"]["status"] = summary
        artifacts["summary"]["expected"] = 1 if summary != "disabled" else 0
        artifacts["summary"]["completed"] = 1 if summary == "complete" else 0
        artifacts["ledger"] = self._artifact_entry("complete", expected=1, completed=1)
        extra = []
        if os.name == "nt" and self._state.get("capture_faults"):
            extra.append(dict(_CAPTURE_INCOMPLETE_WORK))
        if post_jobs.get("diarization") in {"deferred", "failed"}:
            extra.append(
                {
                    "artifact": "diarization",
                    "status": post_jobs["diarization"],
                }
            )
        if detail:
            extra.append(
                {
                    "artifact": (
                        "audio_mp3"
                        if "encoder" in detail.lower() or "mp3" in detail.lower()
                        else "audio_encode"
                    ),
                    "status": "deferred",
                    "detail": detail,
                }
            )
        return artifacts, extra

    def _state_path(self):
        return os.path.join(self.dir, "session.json") if self.dir else None

    @classmethod
    def required_storage_bytes(cls, mode: str, *, replay_pcm_samples: int | None = None) -> int:
        channels = 2 if str(mode).lower() in {"meeting", "online", "dual"} else 1
        maximum = SESSION_SAMPLE_RATE * cls.MAX_VALIDATED_SESSION_SECONDS
        samples = maximum if replay_pcm_samples is None else replay_pcm_samples
        if type(samples) is not int or not 0 < samples <= maximum:
            raise SessionPersistenceError("invalid validated replay sample count")
        pcm = 2 * samples
        canonical = pcm * channels
        # Finalization writes one WAV per dual channel plus a mixed WAV; single
        # mode writes one WAV. Canonical PCM remains until derivation succeeds.
        derived = pcm * (channels + 1 if channels == 2 else 1)
        return (
            canonical + derived + cls.JOURNAL_RESERVE_BYTES + cls.STORAGE_SAFETY_BYTES
        )

    def _atomic_state(self):
        if not self.dir:
            return
        if self._state.get("lifecycle_state") in {"complete", "complete_degraded", "failed"}:
            # A terminal state is visible before its journal append completes.
            # Later Stop error publications must not erase an accepted choice.
            # Match the late-counter lock order: recorder, then shared writer.
            with self._state_lock, session_lifecycle.exclusive_operation(
                self.session_id, "post-job-session-state"
            ):
                self._merge_terminal_post_job_state()
                self._write_atomic_state()
            return
        self._write_atomic_state()

    def _merge_terminal_post_job_state(self):
        try:
            with open(self._state_path(), encoding="utf-8") as source:
                current = json.load(source)
        except FileNotFoundError:
            # Preserve the original initial failure-state publication path.
            # A missing manifest cannot have accepted a per-meeting request.
            return
        if not isinstance(current, dict) or current.get("session_id") != self.session_id:
            raise SessionPersistenceError("terminal manifest identity does not match recorder")
        if current.get("lifecycle_state") not in {"complete", "complete_degraded", "failed"}:
            return
        # Keep request ownership and its current job outcome from the same
        # freshly read manifest, never resurrect the recorder's old owner.
        for field in ("post_job_requests", "minutes_explicit_renewal", "capture_minutes_budget_extension"):
            if field in current:
                self._state[field] = current[field]
            else:
                self._state.pop(field, None)
        jobs = dict(self._state.get("post_jobs") or {})
        for kind in OPTIONAL_POST_JOBS:
            if kind in (current.get("post_jobs") or {}):
                jobs[kind] = current["post_jobs"][kind]
            else:
                jobs.pop(kind, None)
        self._state["post_jobs"] = jobs
        self._state["recoverable_work"] = [
            row for row in self._state.get("recoverable_work", [])
            if row.get("artifact") not in OPTIONAL_POST_JOBS
        ] + [row for row in current.get("recoverable_work", [])
             if row.get("artifact") in OPTIONAL_POST_JOBS]
        if current.get("lifecycle_state") == "failed":
            self._state["lifecycle_state"] = "failed"
        elif self._state.get("lifecycle_state") == "complete" and self._state["recoverable_work"]:
            self._state["lifecycle_state"] = "complete_degraded"

    def _write_atomic_state(self):
        path = self._state_path()
        tmp = path + ".tmp"
        body = (
            json.dumps(self._state, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        )
        if os.name == "nt":
            from windows_session_output import create_private_file

            create_private_file(tmp, fresh=True)
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_file(tmp, path)
        if self._state.get("audio_seal_receipt") is not None:
            # Rename visibility is not durable publication. In particular a
            # receipt must never turn a failed directory flush into Stop ACK.
            # Later state replacements retaining the receipt need this too.
            _fsync_directory(self.dir)
            return
        try:
            fd = os.open(self.dir, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass

    def transition(
        self,
        state: str,
        phase: str = "capture",
        detail=None,
        post_jobs: dict | None = None,
        *,
        audio_seal_receipt: dict | None = None,
    ):
        with self._state_lock:
            previous_state = self._state
            self._state = dict(previous_state)
            if audio_seal_receipt is not None:
                # Install the candidate only for its atomic publication. A
                # failed write must not leak close authority into a later
                # degraded/error publication from this recorder cache.
                self._state["audio_seal_receipt"] = audio_seal_receipt
            now = _datetime.datetime.now(_datetime.timezone.utc).isoformat()
            self._state["lifecycle_state"] = state
            self._state["phase"] = phase
            self._state["updated_at"] = now
            self._state["channel_sample_counts"] = dict(self._sample_counts)
            if detail is not None:
                self._state["detail"] = detail
            if post_jobs is not None:
                self._state["post_jobs"] = post_jobs
            try:
                self._atomic_state()
            except BaseException:
                self._state = previous_state
                raise
            self._append_event(
                "state", {"state": state, "phase": phase, "detail": detail}
            )
            if state == "recording":
                self._capture_admitted = True
            self._inject_transition_fault(state)

    def _append_event(self, event: str, payload: dict):
        if not self.dir:
            return
        with self._state_lock:
            self._event_seq += 1
            row = {
                "seq": self._event_seq,
                "event": event,
                "monotonic_ns": time.monotonic_ns(),
                "wall_time": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
                "session_id": self.session_id,
                **payload,
            }
            _append_journal_row(os.path.join(self.dir, "events.jsonl"), row)

    def start(
        self,
        session_id: str | None = None,
        mode: str = "presentation",
        language_policy: str = "auto",
        *,
        replay_pcm_samples: int | None = None,
        meeting_type: str = "other",
    ):
        if self.dir is not None:
            # Idempotent reconnect: never replace an active session.
            return
        from storage_v3 import MEETING_TYPES
        if not isinstance(meeting_type, str) or meeting_type not in MEETING_TYPES:
            raise ValueError("unsupported meeting type")
        # This is deliberately before acquire_artifact_producer(): an unsafe
        # candidate backend may not create a lifecycle lock, session
        # directory, state file, or empty transcript and only then refuse at
        # helper READY.  The same helper is repeated in _start_admitted so a
        # direct/legacy caller cannot bypass this boundary.
        backend, _batch = self._freeze_capture_authority_selection()
        candidate_session = session_id or str(uuid.uuid4())
        lease = None
        try:
            lease = session_lifecycle.acquire_artifact_producer(candidate_session)
            self._lifecycle_producer_lease = lease
            return self._start_admitted(
                candidate_session,
                mode=mode,
                language_policy=language_policy,
                replay_pcm_samples=replay_pcm_samples,
                meeting_type=meeting_type,
            )
        except session_lifecycle.SessionPurged as error:
            if lease is not None:
                lease.close()
            self._lifecycle_producer_lease = None
            raise SessionPersistenceError(
                "purged session identity cannot be reused"
            ) from error
        except session_lifecycle.SessionWorkBusy:
            # A malformed/unreadable lock or tombstone authority is a
            # repairable integrity refusal, not durable proof that this exact
            # meeting was purged.  Preserve the classification for the Start
            # wire path so it can offer a safe retry instead of permanently
            # condemning the requested identity.
            if lease is not None:
                lease.close()
            self._lifecycle_producer_lease = None
            raise
        except BaseException:
            # Revoke every partially-created writer while the lifecycle lease
            # is still held. The directory remains crash-recoverable, but this
            # object cannot append to an unlinked fd after a later purge.
            self.close()
            raise

    def _start_admitted(
        self,
        session_id: str,
        *,
        mode: str = "presentation",
        language_policy: str = "auto",
        replay_pcm_samples: int | None = None,
        meeting_type: str = "other",
    ):
        if self.dir is not None:
            return
        authority_backend, _live_batch_enabled = (
            self._freeze_capture_authority_selection()
        )
        self._close_pcm_files()
        candidate_session = session_id
        if session_lifecycle.is_tombstoned(candidate_session):
            raise SessionPersistenceError("purged session identity cannot be reused")
        self.session_id = candidate_session
        recorder_id = uuid.uuid4()
        if authority_backend is capture_durability.CaptureAuthorityBackend.SQLITE_HWM_V1:
            # UUIDv8 identifies owners that require supplemental alignment.
            # Older readers accept the opaque UUID and unchanged HWM payload.
            recorder_id = uuid.UUID(int=(recorder_id.int & ~(0xF << 76)) | (8 << 76))
        self.recorder_incarnation = str(recorder_id)
        self._capture_durability = None
        self._capture_durability_sealed_receipt = None
        self._capture_ingress_metrics = self._empty_capture_ingress_metrics()
        self._event_seq = 0
        self._sealed = False
        self._audio_quiesced = False
        self._capture_admitted = False
        self._owns_staging_dir = False
        self._audio_write_error = None
        self._audio_channel_poisoned = {ch: False for ch in self.CHANNELS}
        self._audio_channel_poison = {}
        self._low_disk_warned = False
        self._low_disk_hard_warned = False
        self._last_disk_probe_samples = 0
        self._capture_faults = []
        self._capture_fault_all_declared = True
        self._capture_recoverable_prefix_faults = set()
        self._processing_faults = []
        self._processing_fault_kinds = {}
        self._processing_fault_overflow = 0
        self._processing_fault_last_flush = 0.0
        self._processing_fault_dirty = False
        self._artifact_utterance_ids = {}
        self._sample_counts = {ch: 0 for ch in self.CHANNELS}
        self._ring_sample_counts = {ch: 0 for ch in self.CHANNELS}
        self._audio_by_channel = {ch: collections.deque() for ch in self.CHANNELS}
        self._pcm_files = {}
        self._transcript = []
        self._transcript_spans = []
        base = _main._sessions_base()
        os.makedirs(base, mode=0o700, exist_ok=True)
        if replay_pcm_samples is None:
            required = self.required_storage_bytes(mode)
        else:
            required = self.required_storage_bytes(mode, replay_pcm_samples=replay_pcm_samples)
        # Owner rule: never refuse to record.  A short disk only brings the
        # warn-only low-disk notice forward to the first audio; a mid-session
        # ENOSPC is handled by the write-fault path.
        try:
            if shutil.disk_usage(base).free < required:
                self._last_disk_probe_samples = -self.LOW_DISK_PROBE_SAMPLES
        except OSError:
            pass
        candidate_dir = os.path.join(base, self.session_id)
        try:
            os.makedirs(candidate_dir, exist_ok=False)
            owns_staging_dir = True
        except FileExistsError as exc:
            # On macOS the Tauri supervisor must create the helper-local
            # append-before-send directory before the native helper starts;
            # capture authorization deliberately happens only after this
            # recorder starts.  Admit exactly that one pre-created shape and
            # nothing else, so idempotency/session-collision protections stay
            # fail-closed.
            helper_spool = os.path.join(candidate_dir, "helper-spool")
            if (
                os.path.islink(candidate_dir)
                or not os.path.isdir(candidate_dir)
                or set(os.listdir(candidate_dir)) != {"helper-spool"}
                or os.path.islink(helper_spool)
                or not os.path.isdir(helper_spool)
            ):
                raise SessionPersistenceError(
                    "session directory already exists outside the native "
                    "helper-spool bootstrap contract"
                ) from exc
            owns_staging_dir = True
        self.dir = candidate_dir
        self.last_dir = candidate_dir
        self._owns_staging_dir = owns_staging_dir
        # 2026-07-26 (audit SEC-01): harden the durable-format session dir the
        # same way as the legacy SessionRecorder.start() above — this is the
        # DEFAULT format (session_v3_mirror=false), so this is the real path
        # confidential audio/transcripts land on in production.
        try:
            os.chmod(self.dir, 0o700)
        except Exception:
            pass
        if os.name == "nt":  # chmod is a no-op there; custody needs a real DACL
            from windows_session_output import create_private_file, protect_directory

            protect_directory(self.dir)
            for name in ("events.jsonl", "utterances.jsonl", "corrections.jsonl", "transcript.txt"):
                create_private_file(os.path.join(self.dir, name))
        now = _datetime.datetime.now(_datetime.timezone.utc).isoformat()
        self._state = {
            "schema_version": self.SCHEMA_VERSION,
            "session_id": self.session_id,
            "recorder_incarnation": self.recorder_incarnation,
            "created_at": now,
            "updated_at": now,
            "mode": mode,
            "language_policy": language_policy,
            "meeting_type": meeting_type,
            "capture_authority_backend": authority_backend.value,
            "channel_sample_counts": dict(self._sample_counts),
            "app_version": get_startup_context().app_version,
            "runtime_version": sys.version.split()[0],
            "models": {
                "whisper": get_startup_context().models.asr_digest,
                "qwen": get_startup_context().models.llm_digest,
            },
            "lifecycle_state": "starting",
            "phase": "capture",
            "post_jobs": {},
            "artifact_status": self._initial_artifact_status(),
            "terminal_resolution": {
                "admitted": 0,
                "resolved": 0,
                "unresolved": 0,
                "rate": None,
            },
            "recoverable_work": [],
        }
        self._state["recoverable_work"] = self._recoverable_work(
            self._state["artifact_status"]
        )
        self._atomic_state()
        self._append_event("state", {"state": "starting", "phase": "capture"})
        self._inject_transition_fault("starting")
        for name in ("utterances.jsonl", "corrections.jsonl", "transcript.txt"):
            open(os.path.join(self.dir, name), "ab").close()
        if _main.DEBUG:
            self._log = open(os.path.join(self.dir, "debug.log"), "a", encoding="utf-8")
        self.transition("recording")
        print(f"[recorder] durable session -> {self.dir}", flush=True)
        # session_v3_mirror=true only. The v2 session above is complete and
        # durable before the mirror is even asked to exist, and open() swallows
        # its own failures, so the opt-in layer cannot delay or fail a real
        # session's creation. This is the ONE choke point both Start paths
        # funnel through (Pipeline.start() and the capture-before-model branch
        # of handle_command both call this method), which is why the hook is
        # here rather than duplicated in protocol_handlers.
        mirror = self._v3_mirror
        if mirror is not None:
            mirror.open(self.session_id, mode, language_policy)

    def _freeze_capture_authority_selection(
        self,
    ) -> tuple[capture_durability.CaptureAuthorityBackend, bool]:
        """Freeze the HWM receipt and batching policy before Start mutates disk."""
        with self._capture_durability_init_lock:
            if self._capture_authority_selection is None:
                self._capture_authority_selection = (
                    capture_durability.CaptureAuthorityBackend.SQLITE_HWM_V1,
                    config.capture_batching_enabled(),
                )
            return self._capture_authority_selection

    @staticmethod
    def _empty_capture_ingress_metrics() -> dict[str, int]:
        return {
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

    def note_capture_ingress_metrics(
        self,
        snapshot: dict,
        *,
        session_id: str,
        recorder_incarnation: str,
    ) -> bool:
        """Fold one retired queue only into its exact recorder generation."""
        if (
            session_id != self.session_id
            or recorder_incarnation != self.recorder_incarnation
            or not isinstance(snapshot, dict)
        ):
            return False
        required = (
            "pending_records_max",
            "spooled_pending_max",
            "spilled_records_total",
            "spilled_bytes_total",
        )
        values = {}
        for name in required:
            value = snapshot.get(name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                return False
            values[name] = value
        terminal_error = snapshot.get("terminal_error")
        if type(terminal_error) is not bool:
            return False
        try:
            with self._state_lock:
                if (
                    session_id != self.session_id
                    or recorder_incarnation != self.recorder_incarnation
                ):
                    return False
                metrics = self._capture_ingress_metrics
                metrics["completed_queues"] += 1
                metrics["pending_records_sum_queue_max"] += values[
                    "pending_records_max"
                ]
                metrics["pending_records_single_queue_max"] = max(
                    metrics["pending_records_single_queue_max"],
                    values["pending_records_max"],
                )
                metrics["spooled_pending_sum_queue_max"] += values[
                    "spooled_pending_max"
                ]
                metrics["spooled_pending_single_queue_max"] = max(
                    metrics["spooled_pending_single_queue_max"],
                    values["spooled_pending_max"],
                )
                metrics["spilled_records_total"] += values["spilled_records_total"]
                metrics["spilled_bytes_total"] += values["spilled_bytes_total"]
                metrics["terminal_error_count"] += int(terminal_error)
            return True
        except BaseException:
            return False

    def capture_ingress_metrics_snapshot(self) -> dict[str, int]:
        try:
            with self._state_lock:
                return dict(self._capture_ingress_metrics)
        except BaseException:
            return self._empty_capture_ingress_metrics()


    def ensure_capture_durability(self):
        """Create and bind the one macOS power-loss coordinator for this run.

        This synchronous method is called through ``asyncio.to_thread`` by the
        protocol handler.  The dedicated lock is intentionally separate from
        the normal append lock: two helpers can finish READY concurrently, but
        only one may create ``capture_hwm.sqlite3`` and own its PCM descriptors.
        Unsupported platforms fail before publishing a coordinator; callers
        therefore cannot emit a stable-storage acknowledgement on Windows or
        on the Linux test-only fsync profile.
        """
        with self._capture_durability_init_lock:
            existing = self._capture_durability
            if existing is not None:
                return existing
            if (
                self.dir is None
                or self._sealed
                or self._capture_admitted is not True
                or self.session_id is None
                or self.recorder_incarnation is None
            ):
                raise SessionPersistenceError(
                    "stable capture requires one active durable recorder"
                )
            if any(int(value) != 0 for value in self._sample_counts.values()):
                raise SessionPersistenceError(
                    "stable capture cannot assume a lane written by another owner"
                )
            if self._pcm_files:
                raise SessionPersistenceError(
                    "stable capture cannot share canonical PCM descriptors"
                )
            profile = capture_hwm.platform_durability_profile()
            capture_hwm.require_durability_profile(profile)
            selection = self._capture_authority_selection
            if (
                type(selection) is not tuple
                or len(selection) != 2
                or type(selection[0])
                is not capture_durability.CaptureAuthorityBackend
                or type(selection[1]) is not bool
            ):
                raise SessionPersistenceError(
                    "stable capture has no frozen authority selection"
                )
            authority_backend = selection[0]
            receipt_mode = self._capture_hwm_receipt_mode
            if receipt_mode is None:
                raise SessionPersistenceError(
                    "stable capture has no frozen receipt mode"
                )
            # The HWM and PCM barriers below synchronize names *inside* the
            # session directory. Before any stable receipt can refer to that
            # subtree, also make the newly-created/adopted session-directory
            # entry discoverable across power loss from its sessions root.
            capture_hwm.sync_directory_name_barrier(os.path.dirname(self.dir), profile)
            coordinator = capture_durability.CaptureDurabilityCoordinator.create(
                self.dir,
                session_id=self.session_id,
                recorder_incarnation=self.recorder_incarnation,
                durability_profile=profile,
                receipt_mode=receipt_mode,
            )
            snapshot = coordinator.last_snapshot
            if (
                snapshot.session_id != self.session_id
                or snapshot.recorder_incarnation != self.recorder_incarnation
                or snapshot.lifecycle is not capture_hwm.CaptureLifecycle.OPEN
                or coordinator.external_stable_capability_admitted is not False
                or coordinator.authority_backend is not authority_backend
            ):
                with contextlib.suppress(BaseException):
                    coordinator.close()
                raise SessionPersistenceError(
                    "stable capture coordinator failed exact owner read-back"
                )
            # The component keeps its protocol capability property false by
            # design.  Live admission relies on each typed receipt's stronger
            # per-operation power_loss_contract bit, never on a broad flag.
            self._capture_durability = coordinator
            return coordinator

    def project_stable_capture_receipt(self, receipt, audio) -> None:
        """Publish recorder accounting after HWM-owned PCM, without rewriting it.

        The coordinator is the sole file writer for protocol-v3 lanes.  This
        method mirrors its exact committed endpoint into the legacy recorder's
        counters/ring so all downstream span, Stop, and artifact code continues
        to see the same coordinate system.  Any mismatch raises after the HWM
        is already authoritative; the handler must fence rather than retry.
        """
        if type(receipt) is not capture_durability.StableCaptureReceipt:
            raise SessionPersistenceError(
                "stable capture projection requires an exact receipt"
            )
        coordinator = self._capture_durability
        if coordinator is None:
            raise SessionPersistenceError(
                "stable capture projection has no coordinator"
            )
        if (
            not capture_hwm.receipt_contract_valid(
                receipt.durability_profile, receipt.power_loss_contract
            )
            or receipt.authority_backend is not coordinator.authority_backend
            or receipt.receipt_mode is not coordinator.receipt_mode
            or receipt.session_id != self.session_id
            or receipt.recorder_incarnation != self.recorder_incarnation
            or receipt.source not in self.CHANNELS
        ):
            raise SessionPersistenceError(
                "stable capture receipt owner/profile mismatch"
            )
        canonical = audio if isinstance(audio, CanonicalPCM16) else None
        arr = (
            canonical.samples
            if canonical is not None
            else np.asarray(audio, dtype=np.float32)
        )
        if len(arr) != (receipt.canonical_sample_end - receipt.canonical_sample_start):
            raise SessionPersistenceError("stable capture projection length mismatch")
        # Allocate the optional ring payload before publishing the recorder
        # counter.  If this raises, the HWM remains authoritative and protocol
        # fences the generation without pretending the frame was absent.
        ring_copy = arr.copy()
        channel = receipt.source
        with self._audio_append_lock:
            if (
                self._capture_durability is not coordinator
                or self._sealed
                or self._audio_quiesced
                or channel in self._pcm_files
            ):
                raise SessionPersistenceError(
                    "stable capture recorder ownership changed"
                )
            prior_count = int(self._sample_counts[channel])
            if prior_count != receipt.canonical_sample_start:
                raise SessionPersistenceError(
                    "stable capture recorder cursor diverged from HWM"
                )
            snapshot = coordinator.last_snapshot
            lane = snapshot.mic if channel == "mic" else snapshot.system
            grouped = coordinator.journal_receipt_committed(receipt)
            if coordinator.requires_journal_receipt and not grouped:
                raise SessionPersistenceError("grouped capture receipt is not an exact issued receipt")
            if (
                snapshot.session_id != receipt.session_id
                or snapshot.recorder_incarnation != receipt.recorder_incarnation
                # Another lane may commit between this receipt becoming
                # visible and the event loop projecting it.  Global
                # generation is therefore a monotonic lower bound here; the
                # exact source-lane fields below remain the authority.  The
                # same FIFO handler cannot submit a later command for this
                # lane until this projection returns.
                or snapshot.generation < receipt.generation
                or lane.stream_epoch != receipt.stream_epoch
                or lane.lease_incarnation != receipt.lease_incarnation
                or (not grouped and (
                    lane.inclusive_sequence != receipt.sequence
                    or lane.canonical_sample_end != receipt.canonical_sample_end
                    or lane.canonical_byte_end != receipt.canonical_byte_end
                    or lane.canonical_prefix_sha256 != receipt.canonical_prefix_sha256
                ))
                or (grouped and (
                    lane.inclusive_sequence < receipt.sequence
                    or lane.canonical_sample_end < receipt.canonical_sample_end
                    or lane.canonical_byte_end < receipt.canonical_byte_end
                ))
            ):
                raise SessionPersistenceError(
                    "stable capture receipt did not match current HWM"
                )
            try:
                info = os.lstat(os.path.join(self.dir, f"{channel}.pcm"))
            except OSError as exc:
                raise SessionPersistenceError(
                    "stable canonical PCM path is unavailable"
                ) from exc
            if (
                stat.S_ISLNK(info.st_mode)
                or not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or (info.st_size < receipt.canonical_byte_end if grouped
                    else info.st_size != receipt.canonical_byte_end)
            ):
                raise SessionPersistenceError(
                    "stable canonical PCM path/length lost authority"
                )
            self._sample_counts[channel] = receipt.canonical_sample_end
            coordinator.release_journal_receipt(receipt)
            if int(self._sample_counts[channel]) != receipt.canonical_sample_end:
                raise SessionPersistenceError(
                    "stable capture recorder count did not publish exactly"
                )

        # Optional projections cannot revoke the counter/HWM receipt.  The
        # helper already contains independent no-throw containment per sink.
        self._project_canonical_audio_postcommit(channel, ring_copy, canonical, arr)

    def seal_capture_durability(self, *, helper_tail_tokens=()):
        """Drain, seal and close the HWM owner before recorder/WAV sealing."""
        with self._capture_durability_init_lock:
            coordinator = self._capture_durability
            if coordinator is None:
                return None
            existing = self._capture_durability_sealed_receipt
            if existing is not None:
                return existing
            if self.session_id is None or self.recorder_incarnation is None:
                raise SessionPersistenceError(
                    "stable capture Stop lost recorder identity"
                )
            durability_segments = []
            used_recovery_coordinator = False
            helper_tail_starts = {}

            def own_helper_tail(lane):
                # Publish transcription ownership before importing any bytes.
                # An existing capture-only interval already covers the tail.
                intervals = _read_open_capture_processing_intervals(self.dir)
                if not any(
                    row["session_id"] == self.session_id
                    and row["channel"] == lane.source
                    and row["start_sample"] <= lane.canonical_sample_end
                    for row in intervals.values()
                ):
                    self.open_capture_processing_interval(
                        lane.source, lane.canonical_sample_end,
                        window_samples=10 * SESSION_SAMPLE_RATE,
                    )
                helper_tail_starts.setdefault(lane.source, lane.canonical_sample_end)

            def recover_helper_tails(owner):
                if helper_tail_tokens:
                    _recover_capture_hwm_helper_suffix(
                        self.dir, owner, eligible_tokens=helper_tail_tokens,
                        before_append=own_helper_tail,
                    )

            def require_exact_sealed_receipt(owner, candidate):
                snapshot = owner.last_snapshot
                if (
                    type(candidate)
                    is not capture_durability.CaptureLifecycleReceipt
                    or candidate.lifecycle
                    is not capture_hwm.CaptureLifecycle.SEALED
                    or candidate.session_id != self.session_id
                    or candidate.recorder_incarnation
                    != self.recorder_incarnation
                    or candidate.generation != snapshot.generation
                    or candidate.snapshot_sha256 != snapshot.sha256()
                    or not capture_hwm.receipt_contract_valid(
                        candidate.durability_profile,
                        candidate.power_loss_contract,
                    )
                    or candidate.authority_backend is not owner.authority_backend
                    or candidate.receipt_mode is not owner.receipt_mode
                ):
                    raise SessionPersistenceError(
                        "stable capture Stop did not return an exact sealed receipt"
                    )
                return snapshot

            def retain_metrics_segment(role: str, owner) -> None:
                try:
                    body = owner.metrics_snapshot().to_wire()
                    json.dumps(body, allow_nan=False)
                    durability_segments.append({"role": role, "metrics": body})
                except BaseException:
                    pass

            try:
                recover_helper_tails(coordinator)
                receipt = coordinator.stop(
                    session_id=self.session_id,
                    recorder_incarnation=self.recorder_incarnation,
                )
                # Validate before copying a ledger projection into legacy
                # canonical names.  A forged/mismatched typed receipt may not
                # cause any recorder-visible projection and only then fail.
                require_exact_sealed_receipt(coordinator, receipt)
            except capture_durability.CaptureDurabilityPoisoned:
                # An exception after an HWM CAS intentionally poisons the live
                # owner because its in-memory cursor cannot guess the committed
                # outcome. Stop runs only after ingress/FIFO quiescence, so it
                # can release that owner, reopen from authenticated disk truth,
                # trim only an unauthenticated tail, and finish the lifecycle.
                retain_metrics_segment("live", coordinator)
                used_recovery_coordinator = True
                with contextlib.suppress(BaseException):
                    coordinator.close()
                coordinator = capture_durability.CaptureDurabilityCoordinator.recover(
                    self.dir,
                    session_id=self.session_id,
                    recorder_incarnation=self.recorder_incarnation,
                    durability_profile=capture_hwm.platform_durability_profile(),
                    receipt_mode=coordinator.receipt_mode,
                )
                self._capture_durability = coordinator
                recovered = coordinator.last_snapshot
                if recovered.lifecycle is capture_hwm.CaptureLifecycle.OPEN:
                    recover_helper_tails(coordinator)
                    receipt = coordinator.stop(
                        session_id=self.session_id,
                        recorder_incarnation=self.recorder_incarnation,
                    )
                elif recovered.lifecycle is capture_hwm.CaptureLifecycle.DRAINING:
                    receipt = coordinator.seal_recovered_draining(
                        session_id=self.session_id,
                        recorder_incarnation=self.recorder_incarnation,
                    )
                elif recovered.lifecycle is capture_hwm.CaptureLifecycle.SEALED:
                    receipt = capture_durability.CaptureLifecycleReceipt(
                        session_id=recovered.session_id,
                        recorder_incarnation=(recovered.recorder_incarnation),
                        generation=recovered.generation,
                        lifecycle=recovered.lifecycle,
                        snapshot_sha256=recovered.sha256(),
                        durability_profile=(
                            capture_hwm.platform_durability_profile()
                        ),
                        power_loss_contract=(
                            capture_hwm.platform_durability_profile()
                            .supports_power_loss_contract
                        ),
                        receipt_mode=coordinator.receipt_mode,
                    )
                else:  # pragma: no cover - enum validation rejects this
                    raise SessionPersistenceError(
                        "recovered capture HWM lifecycle is invalid"
                    )
            snapshot = require_exact_sealed_receipt(coordinator, receipt)
            retain_metrics_segment(
                "recovery" if used_recovery_coordinator else "live",
                coordinator,
            )
            recovered_projection = []
            recovered_helper_tail = {}
            # The HWM worker has now closed normal admission and verified every
            # complete prefix while publishing SEALED.  Bring the legacy
            # recorder's coordinate projection up to that exact endpoint before
            # it freezes end offsets or creates WAVs.  A lag can happen only
            # when the handler fenced after a committed HWM receipt; rolling
            # HWM back or replaying that frame would duplicate canonical PCM.
            with self._audio_append_lock:
                for channel in self.CHANNELS:
                    lane = snapshot.mic if channel == "mic" else snapshot.system
                    expected = int(lane.canonical_sample_end) if lane.present else 0
                    current = int(self._sample_counts[channel])
                    if current > expected:
                        raise SessionPersistenceError(
                            "recorder sample projection advanced beyond HWM"
                        )
                    if current < expected:
                        self._sample_counts[channel] = expected
                        tail_start = helper_tail_starts.get(channel, expected)
                        if tail_start < expected:
                            recovered_helper_tail[channel] = expected - tail_start
                        if current < tail_start:
                            recovered_projection.append(channel)
                    path = os.path.join(self.dir, f"{channel}.pcm")
                    if expected == 0 and not lane.present:
                        if os.path.exists(path):
                            raise SessionPersistenceError(
                                "unadmitted canonical PCM exists at HWM seal"
                            )
                        continue
                    try:
                        info = os.lstat(path)
                    except OSError as exc:
                        raise SessionPersistenceError(
                            "sealed HWM canonical PCM is unavailable"
                        ) from exc
                    if (
                        stat.S_ISLNK(info.st_mode)
                        or not stat.S_ISREG(info.st_mode)
                        or info.st_nlink != 1
                        or info.st_size != expected * 2
                    ):
                        raise SessionPersistenceError(
                            "sealed HWM canonical PCM lost path/length authority"
                        )
            coordinator.close()
            self._capture_durability_sealed_receipt = receipt
            with self._state_lock:
                self._state["capture_hwm"] = {
                    "status": "sealed",
                    "generation": int(receipt.generation),
                    "snapshot_sha256": receipt.snapshot_sha256,
                    "durability_profile": receipt.durability_profile.value,
                    "power_loss_contract": bool(receipt.power_loss_contract),
                    "recovered_projection_channels": recovered_projection,
                }
                if recovered_helper_tail:
                    self._state["capture_hwm"]["recovered_helper_tail_samples"] = (
                        recovered_helper_tail
                    )
                self._state["channel_sample_counts"] = dict(self._sample_counts)
                self._atomic_state()
            try:
                runtime_metrics = {
                    "schema_version": 1,
                    "session_id": self.session_id,
                    "recorder_incarnation": self.recorder_incarnation,
                    "ingress": self.capture_ingress_metrics_snapshot(),
                    "durability_segments": durability_segments,
                }
                runtime_line = "[capture-runtime] " + json.dumps(
                    runtime_metrics,
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                self.log_metric(runtime_line)
            except BaseException:
                # Final diagnostics are best-effort and never revoke Stop.
                pass
            if recovered_projection:
                self.mark_capture_fault(
                    "stable HWM recovered a committed frame after its live "
                    "projection failed (" + ",".join(recovered_projection) + ")",
                    declared=False,
                )
            return receipt

    @staticmethod
    def _sync_canonical_pcm_handle(handle) -> None:
        """Publish all bytes written through one canonical PCM descriptor."""
        handle.flush()
        os.fsync(handle.fileno())

    @classmethod
    def _rollback_canonical_pcm_append(
        cls,
        handle,
        prior_offset: int,
    ) -> tuple[bool, int | None]:
        """Rollback, sync, and read back one incomplete canonical append."""
        try:
            handle.truncate(prior_offset)
            handle.seek(0, os.SEEK_END)
            cls._sync_canonical_pcm_handle(handle)
            position = int(handle.tell())
            size = int(os.fstat(handle.fileno()).st_size)
            return position == prior_offset and size == prior_offset, size
        except BaseException:
            try:
                size = int(os.fstat(handle.fileno()).st_size)
            except BaseException:
                size = None
            return False, size

    @staticmethod
    def _canonical_pcm_boundary_matches(
        handle,
        sample_counts,
        channel: str,
        *,
        offset: int,
        count: int,
    ) -> bool:
        """Read back one exact file/count boundary without leaking faults."""
        try:
            return (
                int(handle.tell()) == int(offset)
                and int(os.fstat(handle.fileno()).st_size) == int(offset)
                and int(sample_counts[channel]) == int(count)
            )
        except BaseException:
            return False

    def _record_canonical_receipt_failure(
        self,
        channel: str,
        exc: BaseException,
        *,
        stage: str,
        prior_offset: int | None,
        observed_size: int | None,
        rollback_verified: bool,
    ) -> None:
        """Record transient recovery or poison an ambiguous canonical tail."""
        diagnostic = {
            "channel": channel,
            "stage": stage,
            "error_type": type(exc).__name__,
            "prior_offset": prior_offset,
            "observed_size": observed_size,
            "rollback_verified": bool(rollback_verified),
        }
        if rollback_verified:
            diagnostic["outcome"] = "recovered_transient"
            evidence_published = False
            try:
                with self._state_lock:
                    recoveries = dict(
                        self._state.get("canonical_receipt_recoveries") or {}
                    )
                    previous = dict(recoveries.get(channel) or {})
                    recoveries[channel] = {
                        "count": int(previous.get("count", 0)) + 1,
                        "last": dict(diagnostic),
                    }
                    self._state["canonical_receipt_recoveries"] = recoveries
                    self._atomic_state()
                    evidence_published = True
            except BaseException:
                # Evidence is content-free projection. Exact restored file and
                # count boundaries remain authoritative even if the auxiliary
                # state write/logging path is unavailable; poisoning here would
                # make an exact same-frame retry ACK and then fail at seal.
                pass
            if evidence_published:
                # The atomic session state above is the durable recovery
                # evidence. The append-only audit projection and console are
                # optional: a broken journal/stdout after that commit must not
                # retroactively poison an exactly restored PCM boundary.
                with contextlib.suppress(BaseException):
                    self._append_event("canonical_receipt_recovered", diagnostic)
                with contextlib.suppress(BaseException):
                    print(
                        f"[recorder] canonical PCM append recovered at {stage}",
                        flush=True,
                    )
            return

        # An incomplete append whose old boundary is not exactly proven may
        # already have changed canonical bytes. Latch the fatal fault, evict
        # the descriptor, and reject every later frame for this channel until
        # exact helper-spool reconciliation atomically replaces the file.
        self._audio_channel_poisoned[channel] = True
        prior_failures = dict(self._state.get("canonical_receipt_failures") or {})
        first_failure = channel not in prior_failures
        if self._audio_write_error is None:
            self._audio_write_error = str(exc)
        diagnostic.setdefault("outcome", "fatal_unverified")
        self._audio_channel_poison[channel] = dict(diagnostic)
        handle = self._pcm_files.pop(channel, None)
        if handle is not None:
            with contextlib.suppress(Exception):
                handle.close()
        failures = prior_failures
        failures[channel] = diagnostic
        self._state["canonical_receipt_failures"] = failures
        self._state["audio_write_error"] = self._audio_write_error
        with contextlib.suppress(BaseException):
            print(
                f"[recorder] canonical PCM receipt failed at {stage} "
                "(rollback_verified=False)",
                flush=True,
            )
        if first_failure:
            try:
                self.mark_capture_fault(
                    f"canonical PCM write failed: {exc}", declared=False
                )
            except BaseException as fault_exc:  # pragma: no cover - defensive
                with contextlib.suppress(BaseException):
                    print(
                        f"[recorder] could not durably record the write "
                        f"fault: {fault_exc}",
                        flush=True,
                    )
        else:
            with contextlib.suppress(BaseException):
                self._atomic_state()
        with contextlib.suppress(BaseException):
            self._append_event("canonical_receipt_failure", diagnostic)

    def _project_canonical_audio_postcommit(
        self,
        channel: str,
        ring_copy,
        canonical,
        arr,
    ) -> None:
        """Best-effort projections that can never revoke committed PCM.

        This method runs only after both the canonical file append and its
        exact sample count committed. Each projection and its own recovery
        path is independently contained. ``add_audio`` additionally returns
        the committed receipt from a ``finally`` around this call, so even an
        unforeseen failure here cannot be reinterpreted as no admission by
        the transport and retried into a duplicate append.
        """
        try:
            ring = self._audio_by_channel[channel]
            ring.append(ring_copy)
            self._ring_sample_counts[channel] += len(arr)
            while ring and self._ring_sample_counts[channel] > self.RING_SAMPLES:
                removed = ring.popleft()
                self._ring_sample_counts[channel] -= len(removed)
        except BaseException as exc:
            # Ring audio is an optional bounded acceleration cache. Recovery
            # from its failure is optional too: allocation, mapping assignment,
            # counter reset, formatting, print, or stdout flush must not escape.
            try:
                self._audio_by_channel[channel] = collections.deque()
            except BaseException:
                pass
            try:
                self._ring_sample_counts[channel] = 0
            except BaseException:
                pass
            try:
                print(
                    f"[recorder] RAM ring projection skipped: {type(exc).__name__}",
                    flush=True,
                )
            except BaseException:
                pass
        try:
            self._maybe_warn_low_disk()
        except BaseException:
            pass
        # session_v3_mirror=true only, and deliberately AFTER the
        # authoritative write: the v3 mirror sees exactly the bytes v2
        # committed, on the same already-coerced channel, and can never
        # displace or delay them.
        try:
            mirror = self._v3_mirror
            if mirror is not None:
                mirror.add(channel, canonical if canonical is not None else arr)
        except BaseException:
            pass

    def append_audio_ticket(
        self,
        ticket: CanonicalAppendTicket,
        audio,
        channel: str = "mic",
    ) -> None:
        """Classify one append as committed, restored, or poisoned.

        This is an in-process file/count atomicity receipt. It deliberately is
        not the later stable-storage/group-commit ACK boundary. Every
        ``BaseException`` after the old boundary is established is reconciled
        by exact read-back before control returns, so transport code never has
        to guess whether retrying would duplicate canonical PCM.
        """
        if type(ticket) is not CanonicalAppendTicket:
            raise TypeError("canonical append requires a preallocated ticket")
        if (
            ticket.state is not CanonicalAppendTicketState.NEW
            or ticket.disposition is not None
        ):
            raise ValueError("canonical append ticket was already classified")
        if channel not in self.CHANNELS:
            channel = "mic"
        if ticket.channel != channel:
            # This happens before canonical mutation, so an explicit restored
            # classification is safe and lets protocol roll its cursor back.
            ticket.state = CanonicalAppendTicketState.ROLLED_BACK
            ticket.disposition = CanonicalAppendDisposition.VERIFIED_NOT_COMMITTED
            return

        def outcome(
            disposition: CanonicalAppendDisposition,
            *,
            prior_count: int | None = None,
            committed_count: int | None = None,
            error: BaseException | None = None,
        ) -> CanonicalAppendTicket:
            # For COMMITTED this is deliberately the first trusted mutation
            # after exact file+count read-back.  All later slot writes are
            # advisory; transport already has an allocation-free receipt.
            ticket.state = (
                CanonicalAppendTicketState.COMMITTED
                if disposition is CanonicalAppendDisposition.COMMITTED
                else CanonicalAppendTicketState.ROLLED_BACK
                if disposition is CanonicalAppendDisposition.VERIFIED_NOT_COMMITTED
                else CanonicalAppendTicketState.POISONED
            )
            ticket.disposition = disposition
            ticket.prior_count = prior_count
            ticket.committed_count = committed_count
            ticket.error = error
            return ticket

        try:
            if (self.dir is None or self._sealed or self._audio_quiesced
                    or audio is None or not len(audio)):
                outcome(CanonicalAppendDisposition.VERIFIED_NOT_COMMITTED)
                return
            if (
                self._audio_channel_poisoned.get(channel, False)
                or channel in self._audio_channel_poison
            ):
                outcome(CanonicalAppendDisposition.POISONED_UNVERIFIED)
                return
            canonical = audio if isinstance(audio, CanonicalPCM16) else None
            arr = (
                canonical.samples
                if canonical is not None
                else np.asarray(audio, dtype=np.float32)
            )
            payload = (
                canonical.bytes
                if canonical is not None
                else (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            )
            if len(payload) != len(arr) * 2:
                outcome(CanonicalAppendDisposition.VERIFIED_NOT_COMMITTED)
                return
            # Optional projection allocation happens before canonical state.
            ring_copy = arr.copy()
        except BaseException as exc:
            outcome(
                CanonicalAppendDisposition.VERIFIED_NOT_COMMITTED,
                error=exc,
            )
            return

        with self._audio_append_lock:
            # Preparation above can overlap Stop. This lock is the actual
            # byte/count admission boundary, so recheck before opening PCM.
            if self.dir is None or self._sealed or self._audio_quiesced:
                outcome(CanonicalAppendDisposition.VERIFIED_NOT_COMMITTED)
                return
            handle = None
            prior_offset = None
            prior_count = None
            expected_offset = None
            expected_count = None
            observed_size = None
            old_boundary_established = False
            stage = "open"
            try:
                handle = self._pcm_files.get(channel)
                if handle is None:
                    handle = open(
                        os.path.join(self.dir, f"{channel}.pcm"),
                        "ab",
                        buffering=0,
                    )
                    self._pcm_files[channel] = handle
                stage = "preverify"
                prior_offset = int(handle.tell())
                prior_count = int(self._sample_counts[channel])
                observed_size = int(os.fstat(handle.fileno()).st_size)
                expected_prior_offset = prior_count * 2
                if (
                    prior_offset != expected_prior_offset
                    or observed_size != expected_prior_offset
                ):
                    raise OSError(
                        "canonical PCM length did not match its committed count"
                    )
                old_boundary_established = True
                expected_offset = prior_offset + len(payload)
                expected_count = prior_count + len(arr)

                stage = "write"
                ticket.state = CanonicalAppendTicketState.MUTATING
                written = handle.write(payload)
                if written != len(payload):
                    raise OSError("canonical PCM write was short")
                stage = "verify"
                if (
                    int(handle.tell()) != expected_offset
                    or int(os.fstat(handle.fileno()).st_size) != expected_offset
                ):
                    raise OSError("canonical PCM append length was inconsistent")
                stage = "count"
                self._sample_counts[channel] = expected_count
                stage = "count_verify"
                if int(self._sample_counts[channel]) != expected_count:
                    raise OSError("canonical PCM sample count did not commit exactly")
            except BaseException as exc:
                # A custom mapping may commit the new count and then raise.
                # Read the complete new boundary first: rolling it back merely
                # because control flow raised would revoke a real receipt and
                # let protocol retry the same sequence into a duplicate.
                if (
                    handle is not None
                    and expected_offset is not None
                    and expected_count is not None
                    and self._canonical_pcm_boundary_matches(
                        handle,
                        self._sample_counts,
                        channel,
                        offset=expected_offset,
                        count=expected_count,
                    )
                ):
                    ticket.state = CanonicalAppendTicketState.COMMITTED
                    ticket.disposition = CanonicalAppendDisposition.COMMITTED
                    ticket.prior_count = prior_count
                    ticket.committed_count = expected_count
                    ticket.error = exc
                    try:
                        self._project_canonical_audio_postcommit(
                            channel, ring_copy, canonical, arr
                        )
                    except BaseException:
                        pass
                    return

                rollback_file_verified = False
                if old_boundary_established and handle is not None:
                    rollback_file_verified, observed_size = (
                        self._rollback_canonical_pcm_append(handle, int(prior_offset))
                    )
                count_restored = False
                if old_boundary_established:
                    try:
                        self._sample_counts[channel] = int(prior_count)
                    except BaseException:
                        pass
                    count_restored = (
                        self._canonical_pcm_boundary_matches(
                            handle,
                            self._sample_counts,
                            channel,
                            offset=int(prior_offset),
                            count=int(prior_count),
                        )
                        if handle is not None
                        else False
                    )
                rollback_verified = rollback_file_verified and count_restored
                # Classify the preallocated carrier before any poison evidence,
                # str(), dict, logging, or diagnostic work can itself fail.
                ticket.state = (
                    CanonicalAppendTicketState.ROLLED_BACK
                    if rollback_verified
                    else CanonicalAppendTicketState.POISONED
                )
                ticket.disposition = (
                    CanonicalAppendDisposition.VERIFIED_NOT_COMMITTED
                    if rollback_verified
                    else CanonicalAppendDisposition.POISONED_UNVERIFIED
                )
                ticket.prior_count = prior_count
                ticket.error = exc
                if not rollback_verified:
                    # Poison is the safety decision, not a diagnostic. Publish
                    # it before invoking any fallible evidence/logging path so
                    # no later call can append behind an ambiguous boundary.
                    self._audio_channel_poisoned[channel] = True
                    if self._audio_write_error is None:
                        self._audio_write_error = str(exc)
                    self._audio_channel_poison[channel] = {
                        "channel": channel,
                        "stage": stage,
                        "error_type": type(exc).__name__,
                        "prior_offset": prior_offset,
                        "observed_size": observed_size,
                        "rollback_verified": False,
                        "outcome": "fatal_unverified",
                    }
                try:
                    self._record_canonical_receipt_failure(
                        channel,
                        exc,
                        stage=stage,
                        prior_offset=prior_offset,
                        observed_size=observed_size,
                        rollback_verified=rollback_verified,
                    )
                except BaseException:
                    pass
                return

            ticket.state = CanonicalAppendTicketState.COMMITTED
            ticket.disposition = CanonicalAppendDisposition.COMMITTED
            ticket.prior_count = prior_count
            ticket.committed_count = expected_count

        # All optional projections are outside the append lock and behind a
        # no-throw receipt boundary. Nothing here can revoke ``committed``.
        try:
            self._project_canonical_audio_postcommit(channel, ring_copy, canonical, arr)
        except BaseException:
            pass
        return

    def append_audio_outcome(
        self,
        audio,
        channel: str = "mic",
    ) -> CanonicalAppendOutcome:
        """Compatibility allocation-based view; never transport authority."""
        normalized = channel if channel in self.CHANNELS else "mic"
        ticket = CanonicalAppendTicket(normalized)
        self.append_audio_ticket(ticket, audio, channel=normalized)
        return CanonicalAppendOutcome(
            disposition=ticket.disposition,
            channel=ticket.channel,
            prior_count=ticket.prior_count,
            committed_count=ticket.committed_count,
            error=ticket.error,
        )

    def add_audio(self, audio, channel: str = "mic") -> bool:
        """Compatibility bool API over the receipt-bearing transaction.

        Cancellation is the only control-flow signal that must survive the
        compatibility surface. It is re-raised with the exact disposition so
        protocol callers can commit or roll back their cursor before deferring
        cancellation through the accepted FIFO.
        """
        result = self.append_audio_outcome(audio, channel=channel)
        if result.cancelled is not None:
            raise CanonicalAppendCancelled(result) from result.cancelled
        return result.committed

    def open_capture_processing_interval(
        self,
        channel: str,
        start_sample: int,
        *,
        window_samples: int,
    ) -> str:
        """Durably declare a channel capture-only before authorizing frames."""
        if (
            channel not in self.CHANNELS
            or not self.session_id
            or not self.dir
            or self._capture_admitted is not True
            or self._sealed
        ):
            raise SessionPersistenceError(
                "capture-only interval requires an admitted recorder"
            )
        start_sample = max(0, int(start_sample))
        window_samples = max(SESSION_SAMPLE_RATE, int(window_samples))
        existing = _read_open_capture_processing_intervals(self.dir)
        for existing_id, row in existing.items():
            if row["session_id"] != self.session_id:
                raise SessionPersistenceError(
                    "capture-only interval session identity is invalid"
                )
            if row["channel"] != channel:
                continue
            if (
                int(row["start_sample"]) == start_sample
                and int(row["window_samples"]) == window_samples
            ):
                return existing_id
            raise SessionPersistenceError(
                "capture-only channel already has an open interval"
            )
        interval_id = (
            f"capture-only:{self.session_id}:{channel}:{start_sample}:"
            f"{uuid.uuid4().hex[:12]}"
        )
        _append_capture_processing_event(
            self.dir,
            {
                "event": "open",
                "interval_id": interval_id,
                "session_id": self.session_id,
                "channel": channel,
                "start_sample": start_sample,
                "window_samples": window_samples,
                "created_at": time.time(),
            },
        )
        return interval_id

    def close_capture_processing_interval(
        self,
        interval_id: str,
        channel: str,
        end_sample: int,
    ) -> None:
        """Close only after every deterministic pending-final row is durable."""
        if (
            not self.dir
            or not self.session_id
            or self._capture_admitted is not True
            or self._sealed
        ):
            raise SessionPersistenceError(
                "capture-only interval has no durable session"
            )
        intervals = _read_open_capture_processing_intervals(self.dir)
        row = intervals.get(str(interval_id))
        if row is None:
            raise SessionPersistenceError("capture-only interval is not open")
        end_sample = int(end_sample)
        actual_end = int(self._sample_counts.get(channel, 0))
        if (
            row["session_id"] != self.session_id
            or row["channel"] != channel
            or end_sample < int(row["start_sample"])
            or end_sample > actual_end
        ):
            raise SessionPersistenceError(
                "capture-only interval close bounds are invalid"
            )
        _materialize_capture_processing_interval(
            self.dir,
            session_id=self.session_id,
            interval_id=str(interval_id),
            channel=channel,
            start_sample=int(row["start_sample"]),
            end_sample=end_sample,
            window_samples=int(row["window_samples"]),
        )

    def mark_failed_admission(self) -> None:
        """Leave bounded terminal evidence only in a directory this object owns."""
        if not self.dir or self._owns_staging_dir is not True:
            return
        self._close_pcm_files()
        now = _datetime.datetime.now(_datetime.timezone.utc).isoformat()
        try:
            if self._state.get("session_id") == self.session_id:
                self._state["lifecycle_state"] = "failed"
                self._state["phase"] = "capture"
                self._state["detail"] = (
                    "recorder admission failed before capture authorization"
                )
                self._state["updated_at"] = now
                self._atomic_state()
                self._append_event(
                    "state",
                    {
                        "state": "failed",
                        "phase": "capture",
                        "detail": self._state["detail"],
                    },
                )
                return
        except Exception:
            pass
        marker = os.path.join(self.dir, "admission_failed.json")
        temporary = marker + ".tmp"
        try:
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "schema_version": 1,
                        "session_id": self.session_id,
                        "state": "failed",
                        "reason": "recorder_admission_failed",
                        "updated_at": now,
                    },
                    handle,
                    sort_keys=True,
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, marker)
            dir_fd = os.open(self.dir, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass

    # 2026-08-06 audit (R-1b). Free space was checked exactly ONCE, at
    # start(), and never again -- so a disk that filled during a long meeting
    # was discovered at Stop, by which point the audio it would have warned
    # about was already lost. This is the other half of R-1: R-1 makes the
    # loss durable and honest AFTER the fact; this gives the user the minutes
    # of warning in which they can still do something about it.
    #
    # Sampled by sample count rather than by wall clock: it rides the audio
    # path, so it must cost nothing per chunk. At 16 kHz this is one
    # `statvfs` roughly every 30 seconds per channel.
    LOW_DISK_PROBE_SAMPLES = 16_000 * 30
    # Long-meeting floor. Measured 2026-11-08 over the owner's 463 real
    # sessions: a meeting costs ~0.34 GB per hour on disk, all artifacts
    # included, so the 8-hour maximum dual-capture session is ~5.4 GB. Warn at
    # 6 GiB while there is still time to act. Model staging measures its own
    # additional storage need separately. Escalate at
    # the old 512 MiB emergency floor (~half an hour of dual PCM). A single
    # boolean used to stop probing after the first warning, which made an
    # early warning hide a later, materially more urgent state.
    LOW_DISK_SOFT_WARN_BYTES = 6 * 1024 * 1024 * 1024
    LOW_DISK_WARN_BYTES = 512 * 1024 * 1024

    def _maybe_warn_low_disk(self) -> None:
        """Warn once at the product floor and once at the emergency floor."""
        if self._low_disk_hard_warned or not self.dir:
            return
        total = sum(self._sample_counts.values())
        if total - self._last_disk_probe_samples < self.LOW_DISK_PROBE_SAMPLES:
            return
        self._last_disk_probe_samples = total
        try:
            free = shutil.disk_usage(self.dir).free
        except OSError:
            return  # a probe failure is not a disk failure
        if free >= self.LOW_DISK_SOFT_WARN_BYTES:
            return
        hard = free < self.LOW_DISK_WARN_BYTES
        if not hard and self._low_disk_warned:
            return
        if hard:
            self._low_disk_hard_warned = True
            detail = (
                f"Low disk space: {free // (1024 * 1024)} MB free. "
                f"Recording continues, but audio will be lost if the disk "
                f"fills."
            )
            level = "critical"
        else:
            detail = (
                f"Low disk space: {free / (1024**3):.1f} GB free. "
                "Malbit needs about 6 GB free for a long meeting. "
                "Finish this meeting, then delete or move files."
            )
            level = "warning"
        self._low_disk_warned = True
        print(f"[recorder] {detail}", flush=True)
        # Durable, and on the same channel the user already sees faults on.
        try:
            self._state["low_disk_warning"] = detail
            self._state["low_disk_warning_level"] = level
            self._state["low_disk_free_bytes"] = free
            self._atomic_state()
        except Exception:  # pragma: no cover - defensive
            pass
        notifier = getattr(_main, "note_low_disk", None)
        if callable(notifier):
            try:
                notifier(detail, free_bytes=free, level=level)
            except Exception:  # pragma: no cover - defensive
                pass

    def mark_capture_fault(
        self,
        detail: str,
        *,
        declared: bool = False,
        recoverable_prefix: bool = False,
    ):
        """Record an authoritative-audio capture fault.

        ``declared`` must only be passed True by a caller that has proven
        this specific fault is a client-declared, protocol-compliant,
        correctly-padded discontinuity (see
        SidecarServer._fault_is_declared_discontinuity) -- audio is safe and
        accounted for, just with one or more known, zero-padded gaps.
        ``recoverable_prefix`` is reserved for a power-loss-stable HWM prefix
        whose exact PCM endpoint is authenticated and sealed but whose matching
        EOS terminal evidence is absent. Such a session is degraded/replayable,
        not failed canonical storage. The default remains conservative: a
        caller proving neither distinction leaves the session unable to
        downgrade below `failed` in stop().
        """
        detail = str(detail)
        if detail not in self._capture_faults:
            self._capture_faults.append(detail)
        if recoverable_prefix:
            self._capture_recoverable_prefix_faults.add(detail)
        if not declared and not recoverable_prefix:
            self._capture_fault_all_declared = False
        self._state["capture_faults"] = list(self._capture_faults)
        if self._capture_recoverable_prefix_faults:
            self._state["capture_recoverable_prefix_faults"] = sorted(
                self._capture_recoverable_prefix_faults
            )
        else:
            self._state.pop("capture_recoverable_prefix_faults", None)
        self._atomic_state()
        self._append_event(
            "capture_fault",
            {
                "detail": detail,
                "declared": declared,
                "recoverable_prefix": recoverable_prefix,
            },
        )
        # Keep the cross-process operational ledger complete without copying
        # the free-form session detail into it.  The durable session journal
        # remains the authoritative place for the user-facing explanation;
        # this ledger records only a fixed-schema discontinuity token.
        append_capture_incident(
            "capture_fault",
            (
                "recoverable_prefix"
                if recoverable_prefix
                else ("declared" if declared else "undeclared")
            ),
            source="sidecar",
            session_id=self.session_id,
            reason=(
                "stable-prefix-missing-terminal"
                if recoverable_prefix
                else (
                    "declared-discontinuity"
                    if declared
                    else "authoritative-capture-fault"
                )
            ),
        )

    def record_capture_end_offsets(
        self,
        offsets: dict[str, dict],
        *,
        signal_coverage: dict[str, dict] | None = None,
    ):
        """Durably freeze the helper and local end offset for every channel.

        A helper timeout is deliberately represented with a null
        ``helper_final_sample_count`` and the recorder's actual durable sample
        count.  This prevents a missing EOS from being mistaken for a
        successful zero-length tail.

        ``signal_coverage`` (WP-C2, item #2, 2026-08-19 wave): optional,
        additive, per-channel SIGNAL-aware coverage evidence -- e.g.
        ``AudioTimeline.signal_coverage_snapshot()`` -- that complements the
        sample-count-only fields above (see that method's docstring for why
        those alone cannot see digital-silence zero-stuffing). Omitted or
        ``None`` (every caller today) reproduces the exact prior row shape
        byte-for-byte, which is what keeps
        ``test_capture_end_offsets_are_fsynced_into_state_and_journal``'s
        strict-equality assertion passing unchanged. When supplied, a
        channel present in ``signal_coverage`` gains those extra keys
        alongside (never in place of) ``coverage_ratio``/``gap_events``; a
        channel absent from it (e.g. it produced no frames, or the caller
        simply hasn't wired this parameter yet) gets none of the new keys,
        so every existing reader keeps seeing exactly the fields it always
        has.
        """
        normalized = {
            channel: {
                "status": row["status"],
                "durable_end_sample": int(row["durable_end_sample"]),
                "helper_final_sample_count": row.get("helper_final_sample_count"),
                "stream_epoch": row.get("stream_epoch"),
                "sequence": row.get("sequence"),
                "dropped_chunks": row.get("dropped_chunks"),
                "timeout_ms": row.get("timeout_ms"),
                # Coordinate-labelled evidence: payload samples accepted by
                # protocol validation (pre-alignment), and the expected count
                # from capture_started -> Stop, less observed EOS ACK work. These
                # intentionally sit beside, rather than get compared with, the
                # helper's epoch-relative final offset and post-alignment
                # durable sample count.
                "raw_accepted_sample_count": int(
                    row.get("raw_accepted_sample_count", 0)
                ),
                "coverage_expected_sample_count": row.get(
                    "coverage_expected_sample_count"
                ),
                "coverage_ratio": row.get("coverage_ratio"),
                "wall_ms": row.get("wall_ms"),
                **({"eos_ack_wait_ms": row["eos_ack_wait_ms"]} if "eos_ack_wait_ms" in row else {}),
                "covered_ms": row.get("covered_ms"),
                "gap_events": int(row.get("gap_events", 0)),
                "largest_gap_ms": row.get("largest_gap_ms"),
                "helper_spool": row.get("helper_spool"),
                **((signal_coverage or {}).get(channel) or {}),
            }
            for channel, row in sorted(offsets.items())
        }
        with self._state_lock:
            self._state["capture_end_offsets"] = normalized
            self._atomic_state()
            self._append_event("capture_end_offsets", {"channels": normalized})

    def reconcile_native_helper_spools(self, sources) -> dict[str, dict]:
        """Repair canonical PCM from exact native helper epochs at Stop.

        EOS has already stopped admission for these helper connections. Close
        the old append handles before an atomic replacement so a later fsync
        cannot target an unlinked inode.  Source spools remain until canonical
        verification; clean redundant PCM/index may then be removed while the
        helper ledger and a compact reconciliation marker remain.
        """

        if not self.dir or not self.session_id:
            return {}
        for handle in self._pcm_files.values():
            try:
                handle.flush()
                os.fsync(handle.fileno())
            except OSError:
                pass
            try:
                handle.close()
            except OSError:
                pass
        self._pcm_files = {}
        source_set = set(sources)
        outcomes = reconcile_native_helper_spools(
            self.dir, self.session_id, sources=source_set
        )
        if not outcomes:
            return {}
        for channel, outcome in outcomes.items():
            if outcome.get("verified"):
                self._sample_counts[channel] = int(outcome["sample_count"])
                self._audio_channel_poisoned[channel] = False
                self._audio_channel_poison.pop(channel, None)
                failures = dict(self._state.get("canonical_receipt_failures") or {})
                failures.pop(channel, None)
                if failures:
                    self._state["canonical_receipt_failures"] = failures
                else:
                    self._state.pop("canonical_receipt_failures", None)
        all_sources_verified = bool(source_set) and all(
            (outcomes.get(channel) or {}).get("verified") for channel in source_set
        )
        if (
            all_sources_verified
            and not self._audio_channel_poison
            and not any(self._audio_channel_poisoned.values())
        ):
            self._audio_write_error = None
            self._state.pop("audio_write_error", None)
            self._capture_faults = [
                detail
                for detail in self._capture_faults
                if not detail.startswith("canonical PCM write failed:")
            ]
            self._capture_recoverable_prefix_faults.intersection_update(
                self._capture_faults
            )
            if not self._capture_faults:
                self._capture_fault_all_declared = True
            self._state["capture_faults"] = list(self._capture_faults)
            if self._capture_recoverable_prefix_faults:
                self._state["capture_recoverable_prefix_faults"] = sorted(
                    self._capture_recoverable_prefix_faults
                )
            else:
                self._state.pop("capture_recoverable_prefix_faults", None)
        with self._state_lock:
            self._state["channel_sample_counts"] = dict(self._sample_counts)
            self._state["helper_spool_reconciliation"] = outcomes
            self._atomic_state()
            self._append_event("helper_spool_reconciliation", {"channels": outcomes})
        return outcomes

    def clear_recovered_transport_faults(self, channels) -> None:
        """Retract discontinuities whose missing bytes the spool proved."""

        prefixes = tuple(
            f"{channel} authoritative audio discontinuity:" for channel in set(channels)
        )
        if not prefixes:
            return
        retained = [
            detail for detail in self._capture_faults if not detail.startswith(prefixes)
        ]
        if retained == self._capture_faults:
            return
        recovered = [
            detail for detail in self._capture_faults if detail not in retained
        ]
        self._capture_faults = retained
        self._capture_recoverable_prefix_faults.intersection_update(retained)
        if not retained:
            self._capture_fault_all_declared = True
        self._state["capture_faults"] = list(retained)
        if self._capture_recoverable_prefix_faults:
            self._state["capture_recoverable_prefix_faults"] = sorted(
                self._capture_recoverable_prefix_faults
            )
        else:
            self._state.pop("capture_recoverable_prefix_faults", None)
        self._atomic_state()
        self._append_event("capture_fault_recovered", {"details": recovered})

    # --- R-4 (2026-08-08 audit, F-04): fault journaling must not amplify the
    # overload it records ---------------------------------------------------
    #
    # `mark_processing_fault` is called ONCE PER SHED AUDIO FRAME from the
    # already-saturated ingest path (main.py's queue-overrun branch). Its old
    # body ran BOTH durable writes unconditionally on every call:
    #
    #   _atomic_state()  -> full json.dumps of the session state, tmp write,
    #                       flush, fsync, os.replace, open(dir), fsync(dir)
    #   _append_event()  -> torn-tail probe, append, flush, fsync
    #
    # i.e. three fsyncs plus a temp-file create/rename per shed frame, issued
    # precisely when the machine is already too slow to keep the audio queue
    # drained. The code itself showed the asymmetry: the console log line next
    # to the call site was deliberately rate-limited to once per 5 s
    # (main.py's C6 comment) while the far more expensive durable write was
    # not.
    #
    # Worse, `_processing_faults` was an unbounded list re-serialized into
    # session.json on EVERY `_atomic_state()` -- and since the fault string
    # interpolates a varying sample count, every entry was distinct. So the
    # list grew without bound and each rewrite grew with it: O(n^2) bytes
    # fsynced over a session, on the overload path.
    #
    # The fix keeps every forensic fact and drops the amplification. Faults
    # are folded in memory by KIND (the detail with its varying numbers
    # normalized away) into counters + first/last timestamps + total samples +
    # a bounded set of verbatim examples, and the durable write happens on the
    # first sighting of a kind (so a single stray fault is still durable
    # immediately, exactly as before) and at most once per
    # PROCESSING_FAULT_FLUSH_SEC thereafter. seal()/stop() force a final flush,
    # so the numbers that reach disk are always complete and current.
    PROCESSING_FAULT_FLUSH_SEC = 5.0
    # Distinct kinds retained verbatim. Beyond this, kinds are counted into a
    # single overflow line -- the list can no longer grow with the session.
    PROCESSING_FAULT_KINDS_MAX = 16
    PROCESSING_FAULT_EXAMPLES_MAX = 3
    _PROCESSING_FAULT_NUMBER = re.compile(r"\d+(?:\.\d+)?")
    _PROCESSING_FAULT_SAMPLES = re.compile(r"(\d+)\s+(?:canonical\s+)?samples")

    @classmethod
    def _processing_fault_flush_seconds(cls) -> float:
        try:
            return max(
                0.0,
                float(
                    cls.PROCESSING_FAULT_FLUSH_SEC
                ),
            )
        except (TypeError, ValueError):
            return cls.PROCESSING_FAULT_FLUSH_SEC

    @classmethod
    def _processing_fault_kind(cls, detail: str) -> str:
        """Collapse the varying parts of a fault string to its stable shape.

        "...dropped 320 samples..." and "...dropped 640 samples..." are the
        same fault happening twice, not two faults. Without this the dedupe
        guard never fires and the list grows one entry per shed frame.
        """
        return cls._PROCESSING_FAULT_NUMBER.sub("#", str(detail))

    @classmethod
    def _render_processing_fault(cls, record: dict) -> str:
        """One human-readable line per kind, carrying the aggregate.

        A kind seen exactly once renders byte-for-byte as the caller's own
        string -- the single-fault contract (and every reader of
        `session["detail"]`) is unchanged. Only a REPEATED fault gains the
        aggregate suffix, which is precisely the case the old code could not
        represent at all.
        """
        example = record["examples"][0]
        if record["count"] <= 1:
            return example
        parts = [f"x{record['count']}"]
        if record["samples"]:
            parts.append(
                f"{record['samples']} samples total "
                f"({record['samples'] / SESSION_SAMPLE_RATE:.1f}s)"
            )
        parts.append(f"first {record['first_wall']}")
        parts.append(f"last {record['last_wall']}")
        rendered = f"{example} [{'; '.join(parts)}]"
        extra = record["examples"][1:]
        if extra:
            rendered += " (also: " + " | ".join(extra) + ")"
        return rendered

    def _rendered_processing_faults(self) -> list[str]:
        lines = [
            self._render_processing_fault(record)
            for record in self._processing_fault_kinds.values()
        ]
        if self._processing_fault_overflow:
            lines.append(
                f"and {self._processing_fault_overflow} further distinct "
                f"processing fault(s) were folded into this count "
                f"(kind budget {self.PROCESSING_FAULT_KINDS_MAX} reached)"
            )
        return lines

    def mark_processing_fault(self, detail: str):
        """Record recoverable loss after canonical PCM was already written.

        Cheap and non-blocking on the hot path: the fold below is pure memory.
        The durable write is issued on a kind's first sighting and then at
        most once per `PROCESSING_FAULT_FLUSH_SEC`; `flush_processing_faults`
        (called from seal() and stop()) guarantees the last one lands.
        """
        detail = str(detail)
        kind = self._processing_fault_kind(detail)
        now_monotonic = time.monotonic()
        now_wall = _datetime.datetime.now(_datetime.timezone.utc).isoformat()
        samples_match = self._PROCESSING_FAULT_SAMPLES.search(detail)
        samples = int(samples_match.group(1)) if samples_match else 0
        with self._state_lock:
            record = self._processing_fault_kinds.get(kind)
            first_sighting = record is None
            if first_sighting:
                if len(self._processing_fault_kinds) >= self.PROCESSING_FAULT_KINDS_MAX:
                    # Budget exhausted: count it, never grow the list. This is
                    # the O(n^2) tail the audit measured.
                    self._processing_fault_overflow += 1
                    self._processing_fault_dirty = True
                    return
                record = {
                    "count": 0,
                    "samples": 0,
                    "first_wall": now_wall,
                    "last_wall": now_wall,
                    "examples": [],
                }
                self._processing_fault_kinds[kind] = record
            record["count"] += 1
            record["samples"] += samples
            record["last_wall"] = now_wall
            if (
                len(record["examples"]) < self.PROCESSING_FAULT_EXAMPLES_MAX
                and detail not in record["examples"]
            ):
                record["examples"].append(detail)
            self._processing_fault_dirty = True
            due = (
                first_sighting
                or (now_monotonic - self._processing_fault_last_flush)
                >= self._processing_fault_flush_seconds()
            )
        if due:
            self.flush_processing_faults()

    def mark_transcript_incomplete(self, detail: str, *, channel: str) -> None:
        """Persist the structured verdict that authoritative ASR lost speech."""
        channel = str(channel)
        with self._state_lock:
            self._state["transcript_incomplete"] = True
            channels = self._state.get("transcript_incomplete_channels")
            if not isinstance(channels, list):
                channels = []
            self._state["transcript_incomplete_channels"] = sorted({
                *(value for value in channels if isinstance(value, str)),
                channel,
            })
            if os.name == "nt":
                self._state["shed_marks"] = self._state.get("shed_marks", 0) + 1
        # The existing aggregate owns the durable write.  The second flush is
        # normally a no-op, but covers an already-exhausted distinct-kind
        # budget so this structured verdict can never remain memory-only.
        self.mark_processing_fault(detail)
        self.flush_processing_faults()

    def record_shed_ranges(self, channel: str, ranges: list) -> None:
        """Windows: where one pipeline's shed audio sits in the saved recording."""
        with self._state_lock:
            self._state.setdefault("shed_ranges", {}).setdefault(str(channel), []).append(ranges)
            self._atomic_state()

    def flush_processing_faults(self, *, force: bool = False) -> bool:
        """Write the aggregated fault picture to disk. Returns True if it did.

        Idempotent and safe to call from anywhere. `force` is for callers that
        must not return until the numbers are durable (seal/stop); ordinary
        callers rely on `_processing_fault_dirty` so a quiet session pays
        nothing.
        """
        with self._state_lock:
            if not self._processing_fault_dirty and not force:
                return False
            if not self._processing_fault_kinds and not self._processing_fault_overflow:
                self._processing_fault_dirty = False
                return False
            self._processing_faults = self._rendered_processing_faults()
            summary = {
                "kinds": len(self._processing_fault_kinds),
                "events": sum(
                    record["count"] for record in self._processing_fault_kinds.values()
                ),
                "samples": sum(
                    record["samples"]
                    for record in self._processing_fault_kinds.values()
                ),
                "unrepresented_kinds": self._processing_fault_overflow,
            }
            self._state["processing_faults"] = list(self._processing_faults)
            self._state["processing_fault_summary"] = summary
            self._processing_fault_dirty = False
            self._processing_fault_last_flush = time.monotonic()
            self._atomic_state()
            self._append_event(
                "processing_fault",
                {
                    "detail": "; ".join(self._processing_faults),
                    "aggregated": True,
                    **summary,
                },
            )
        return True

    def _audio_slice(
        self,
        start_sec: float,
        end_sec: float,
        pad_sec: float = 0.2,
        channel: str = "mic",
    ):
        if self.dir is None:
            return None
        start = max(0, int((start_sec - pad_sec) * SESSION_SAMPLE_RATE))
        end = min(
            self._sample_counts.get(channel, 0),
            int((end_sec + pad_sec) * SESSION_SAMPLE_RATE),
        )
        if end <= start:
            return None
        handle = self._pcm_files.get(channel)
        if handle is not None:
            handle.flush()
        path = os.path.join(self.dir, f"{channel}.pcm")
        try:
            with open(path, "rb") as source:
                source.seek(start * 2)
                data = source.read((end - start) * 2)
            return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        except OSError:
            return None

    def _append_external_event(self, session_id: str, event: str, payload: dict):
        directory = os.path.join(_main._sessions_base(), session_id)
        if not os.path.isdir(directory):
            return
        with self._state_lock:
            sequence = self._external_event_seq.get(session_id)
            if sequence is None:
                sequence = 0
                for existing in _iter_journal_rows(
                    os.path.join(directory, "events.jsonl")
                ):
                    try:
                        sequence = max(sequence, int(existing.get("seq", 0)))
                    except (TypeError, ValueError):
                        pass
            sequence += 1
            self._external_event_seq[session_id] = sequence
            row = {
                "seq": sequence,
                "event": event,
                "monotonic_ns": time.monotonic_ns(),
                "wall_time": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
                "session_id": session_id,
                **payload,
            }
            _append_journal_row(os.path.join(directory, "events.jsonl"), row)

    def _note_external_artifact_result(
        self, session_id: str, artifact: str, utterance_id=None
    ):
        """Advance a sealed session's ledger when a durable late result lands.

        R-9: same per-utterance idempotence as `_note_artifact_result`. A
        replay that re-commits an utterance must not inflate the sealed
        session's expected counts.
        """
        if artifact not in {"asr", "mt", "transcript"}:
            raise SessionPersistenceError(
                f"unknown external artifact result: {artifact}"
            )
        directory = os.path.join(_main._sessions_base(), session_id)
        state_path = os.path.join(directory, "session.json")
        with self._state_lock, session_lifecycle.exclusive_operation(
            session_id, "post-job-session-state"
        ):
            with open(state_path, encoding="utf-8") as source:
                state = json.load(source)
            if not isinstance(state, dict) or state.get("session_id") != session_id:
                raise SessionPersistenceError("late result manifest identity does not match selected meeting")
            seen = self._external_artifact_utterance_ids.setdefault(
                (str(session_id), artifact), set()
            )
            key = str(utterance_id) if utterance_id is not None else None
            active_seen = (
                self._artifact_utterance_ids.get(artifact, set())
                if session_id == self.session_id else set()
            )
            if key is not None and (key in seen or key in active_seen):
                return state
            artifacts = state.get("artifact_status")
            if artifacts is None:
                artifacts = self._initial_artifact_status()
            artifacts = {name: dict(entry) for name, entry in artifacts.items()}
            self._validate_artifact_status(artifacts)
            artifacts[artifact]["completed"] += 1
            if artifact == "asr":
                expected = artifacts["asr"]["completed"]
                artifacts["asr"]["expected"] = expected
                artifacts["mt"]["expected"] = expected
                artifacts["transcript"]["expected"] = expected
            expected = artifacts["asr"]["completed"]
            for name in ("asr", "mt", "transcript"):
                missing = max(0, expected - artifacts[name]["completed"])
                if missing:
                    artifacts[name]["status"] = "deferred"
                    artifacts[name]["detail"] = (
                        f"{missing} of {expected} authoritative utterances require recovery"
                    )
                else:
                    artifacts[name]["status"] = "complete"
                    artifacts[name].pop("detail", None)
            state["artifact_status"] = artifacts
            existing_extra = [
                row
                for row in state.get("recoverable_work", [])
                if row.get("artifact") not in self.RECOVERABLE_ARTIFACTS
            ]
            state["recoverable_work"] = self._recoverable_work(
                artifacts, existing_extra
            )
            if state.get("lifecycle_state") != "failed":
                state["lifecycle_state"] = (
                    "complete_degraded" if state["recoverable_work"] else "complete"
                )
            state["updated_at"] = _datetime.datetime.now(
                _datetime.timezone.utc
            ).isoformat()
            temporary = state_path + ".tmp"
            _private_temporary(temporary)
            with open(temporary, "w", encoding="utf-8") as output:
                json.dump(state, output, ensure_ascii=False, indent=2, sort_keys=True)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            _replace_file(temporary, state_path)
            if key is not None:
                seen.add(key)
            return state

    @_one_session_authority
    def record_authoritative_asr(self, thought: dict, session_id: str | None = None):
        """Journal a final ASR result before it is acknowledged to the UI."""
        target_session = session_id or self.session_id
        detached = bool(target_session and target_session != self.session_id)
        if not asr_lineage.digest_matches(
            thought.get("asr_lineage"),
            thought.get("asr_lineage_digest"),
            source_text=str(thought.get("text") or ""),
            direction=str(thought.get("direction") or ""),
        ):
            raise SessionPersistenceError(
                "authoritative ASR lineage does not match its source"
            )
        payload = {
            "utterance_id": thought.get("id"),
            "utterance_ids": thought.get("utteranceIds", []),
            "channel": thought.get("channel"),
            "language": thought.get("language"),
            "direction": thought.get("direction"),
            "text": thought.get("text", ""),
            # Internal-only exact decoder provenance. The websocket confirmed
            # payload is assembled separately in main.py and intentionally
            # does not expose this object.
            "asr_lineage": thought.get("asr_lineage"),
            "asr_lineage_digest": thought.get("asr_lineage_digest"),
            "audio_start": thought.get("audio_start"),
            "audio_end": thought.get("audio_end"),
            "audio_start_sample": thought.get("audio_start_sample"),
            "audio_end_sample": thought.get("audio_end_sample"),
            "pending_final_job_id": thought.get("pending_final_job_id"),
            "pending_audio_start_sample": thought.get("pending_audio_start_sample"),
            "pending_audio_end_sample": thought.get("pending_audio_end_sample"),
            "recovery_bundle_sha256": thought.get("recovery_bundle_sha256"),
        }
        # R-9: the thought id IS the utterance identity, and it is stable
        # across the streaming re-finals of the same thought -- which is
        # exactly why it is the right dedupe key for the ledger.
        utterance_id = thought.get("id")
        if detached:
            self._append_external_event(target_session, "final_asr", payload)
            self._note_external_artifact_result(target_session, "asr", utterance_id)
        else:
            self._append_event("final_asr", payload)
            self._note_artifact_result("asr", utterance_id)

    @staticmethod
    def recovered_wall_timestamp(created_at, audio_start) -> str | None:
        if type(audio_start) not in (int, float) or not 0 <= audio_start < math.inf:
            return None
        with contextlib.suppress(TypeError, ValueError, OSError, OverflowError):
            created = _datetime.datetime.fromisoformat(created_at)
            return _datetime.datetime.fromtimestamp(
                created.timestamp() + audio_start
            ).strftime("%H:%M:%S")
        return None

    @_one_session_authority
    def add_transcript(self, *args, **kwargs):
        target_session = kwargs.pop("session_id", None) or self.session_id
        if target_session and target_session != self.session_id:
            directory = os.path.join(_main._sessions_base(), target_session)
            if not os.path.isdir(directory):
                return
            speaker = args[0] if args else kwargs.get("speaker", _main.DEFAULT_SPEAKER)
            lang = args[1] if len(args) > 1 else kwargs.get("lang", "")
            original = args[2] if len(args) > 2 else kwargs.get("original", "")
            translation = args[3] if len(args) > 3 else kwargs.get("translation", "")
            ts = _datetime.datetime.now().strftime("%H:%M:%S")
            audio_start = args[4] if len(args) > 4 else kwargs.get("audio_start_sec")
            with contextlib.suppress(OSError, ValueError):
                with open(os.path.join(directory, "session.json"), encoding="utf-8") as state_file:
                    state = json.load(state_file)
                if isinstance(state, dict) and state.get("session_id") == target_session:
                    ts = self.recovered_wall_timestamp(state.get("created_at"), audio_start) or ts
            line = f"[{ts}] {speaker} ({lang}): {original}\n    -> {translation}\n"
            late = os.path.join(directory, "transcript.txt")
            if os.name == "nt":
                from windows_session_output import append_existing_journal

                try:
                    append_existing_journal(
                        late, line.encode("utf-8"), _MAX_RECOVERY_JOURNAL_BYTES, once=True)
                except (ValueError, OSError) as exc:
                    raise SessionPersistenceError("Windows journal output custody refused") from exc
            else:
                with open(late, "a", encoding="utf-8") as handle:
                    handle.write(line)
                    handle.flush()
                    os.fsync(handle.fileno())
            self._append_external_event(
                target_session,
                "authoritative_transcript",
                {
                    "utterance_id": kwargs.get("utt_id"),
                    "language": lang,
                    "late_result": True,
                    "recovery_bundle_sha256": kwargs.get("recovery_bundle_sha256"),
                },
            )
            self._note_external_artifact_result(
                target_session, "transcript", kwargs.get("utt_id")
            )
            return
        super().add_transcript(*args, **kwargs)
        if self.dir:
            self._append_event(
                "authoritative_transcript",
                {
                    "speaker": args[0] if args else kwargs.get("speaker"),
                    "language": args[1] if len(args) > 1 else kwargs.get("lang"),
                    "utterance_id": kwargs.get("utt_id"),
                    "recovery_bundle_sha256": kwargs.get("recovery_bundle_sha256"),
                },
            )
            self._note_artifact_result("transcript", kwargs.get("utt_id"))

    @_one_session_authority
    def add_utterance(self, record: dict, *, save_clip: bool = True):
        target_session = record.get("session_id") or self.session_id
        record = {**record, "session_id": target_session}
        if target_session and target_session != self.session_id:
            directory = os.path.join(_main._sessions_base(), target_session)
            if not os.path.isdir(directory):
                return
            # E-10: the late/detached path writes its own row rather than
            # going through SessionRecorder.add_utterance, so the divergence
            # has to be derived here too — a recovered utterance is exactly
            # the kind that is worth verifying, and it must not be the one
            # kind the sampler is blind to.
            row = {**_with_draft_divergence(record), "audio_filepath": None}
            late = os.path.join(directory, "utterances.jsonl")
            if os.name == "nt":
                from windows_session_output import append_existing_journal

                try:
                    append_existing_journal(
                        late, (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"),
                        _MAX_RECOVERY_JOURNAL_BYTES, once=True)
                except (ValueError, OSError) as exc:
                    raise SessionPersistenceError("Windows journal output custody refused") from exc
            else:
                _append_journal_row(late, row)
            self._append_external_event(
                target_session,
                "authoritative_result",
                {
                    "utterance_id": record.get("id"),
                    "channel": record.get("channel"),
                    "late_result": True,
                    "recovery_bundle_sha256": record.get("recovery_bundle_sha256"),
                    "asr_lineage_digest": record.get("asr_lineage_digest"),
                },
            )
            self._note_external_artifact_result(target_session, "mt", record.get("id"))
            return
        super().add_utterance(record, save_clip=save_clip)
        if self.dir:
            self._append_event(
                "authoritative_result",
                {
                    "utterance_id": record.get("id"),
                    "channel": record.get("channel"),
                    "audio_start": record.get("audio_start"),
                    "audio_end": record.get("audio_end"),
                    "deferred": bool(record.get("backlog")),
                    "recovery_bundle_sha256": record.get("recovery_bundle_sha256"),
                    "asr_lineage_digest": record.get("asr_lineage_digest"),
                },
            )
            self._note_artifact_result("mt", record.get("id"))

    @classmethod
    def _maximum_recovery_pcm_bytes(cls) -> int:
        return SESSION_SAMPLE_RATE * 2 * cls.MAX_VALIDATED_SESSION_SECONDS

    @classmethod
    def _new_recovery_deadline(cls) -> float:
        budget = float(cls.MAX_RECOVERY_IO_SECONDS)
        if not math.isfinite(budget) or budget <= 0:
            raise SessionPersistenceError(
                "startup recovery I/O budget must be finite and positive"
            )
        return time.monotonic() + budget

    @staticmethod
    def _check_recovery_deadline(deadline: float) -> None:
        if time.monotonic() > deadline:
            raise SessionPersistenceError(
                "startup recovery I/O exceeded its wall-clock budget"
            )

    @staticmethod
    def _recovery_identity(snapshot: os.stat_result) -> tuple[int, ...]:
        return (
            snapshot.st_dev,
            snapshot.st_ino,
            snapshot.st_mode,
            snapshot.st_nlink,
            snapshot.st_size,
            snapshot.st_mtime_ns,
            # Windows: lstat reports creation time, fstat change time.
            0 if os.name == "nt" else snapshot.st_ctime_ns,
        )

    @staticmethod
    def _recovery_payload_identity(snapshot: os.stat_result) -> tuple[int, ...]:
        """Stable content identity; rename may legitimately advance ctime."""
        return (
            snapshot.st_dev,
            snapshot.st_ino,
            snapshot.st_mode,
            snapshot.st_nlink,
            snapshot.st_size,
            snapshot.st_mtime_ns,
        )

    @classmethod
    def _validate_recovery_pcm_snapshot(
        cls, snapshot: os.stat_result, *, label: str
    ) -> None:
        if not stat.S_ISREG(snapshot.st_mode):
            raise SessionPersistenceError(f"{label} is not a regular file")
        if snapshot.st_nlink != 1:
            raise SessionPersistenceError(f"{label} has multiple hard links")
        if snapshot.st_size <= 0 or snapshot.st_size % 2:
            raise SessionPersistenceError(
                f"{label} must contain complete non-empty int16 samples"
            )
        if snapshot.st_size > cls._maximum_recovery_pcm_bytes():
            raise SessionPersistenceError(
                f"{label} exceeds the maximum validated session duration"
            )

    @classmethod
    def _validate_recovery_wave_snapshot(
        cls, snapshot: os.stat_result, *, label: str
    ) -> None:
        if not stat.S_ISREG(snapshot.st_mode):
            raise SessionPersistenceError(f"{label} is not a regular file")
        if snapshot.st_nlink != 1:
            raise SessionPersistenceError(f"{label} has multiple hard links")
        # Our canonical PCM16 WAVs add a small RIFF header.  Keep bounded room
        # for legal metadata chunks while rejecting archive-sized decoys.
        maximum = cls._maximum_recovery_pcm_bytes() + 1024 * 1024
        if snapshot.st_size <= 0 or snapshot.st_size > maximum:
            raise SessionPersistenceError(
                f"{label} exceeds the maximum validated session duration"
            )

    @classmethod
    def _path_still_names_snapshot(cls, path: str, snapshot: os.stat_result) -> bool:
        try:
            current = os.lstat(path)
        except OSError:
            return False
        return stat.S_ISREG(current.st_mode) and cls._recovery_identity(
            current
        ) == cls._recovery_identity(snapshot)

    @staticmethod
    def _stream_pcm_to_wav(pcm_path: str, wav_path: str, *, before_publish=None):
        """Publish a raw PCM file as a bounded-memory, crash-atomic WAV.

        The PCM is the last recoverable copy after a crash.  Writing the WAV
        in place lets a second crash leave a syntactically present but
        truncated file which a later recovery pass can mistake for success.
        Stage beside the destination, fsync the complete header/body, replace
        atomically, then fsync the directory before the caller may retire PCM.
        """
        source_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        source_flags |= getattr(os, "O_NOFOLLOW", 0)
        deadline = DurableSessionRecorder._new_recovery_deadline()
        directory = os.path.dirname(wav_path) or "."
        temporary = os.path.join(
            directory,
            f".{os.path.basename(wav_path)}.recover-{uuid.uuid4().hex}.tmp",
        )
        source_fd = os.open(pcm_path, source_flags)
        temp_flags = (
            os.O_RDWR
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        temp_fd = -1
        published = False
        try:
            before = os.fstat(source_fd)
            DurableSessionRecorder._validate_recovery_pcm_snapshot(
                before, label="canonical PCM"
            )
            temp_fd = _create_temporary(temporary, temp_flags)
            with (
                os.fdopen(source_fd, "rb", closefd=False) as source,
                os.fdopen(temp_fd, "w+b", closefd=False) as output,
            ):
                with _wave.open(output, "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(SESSION_SAMPLE_RATE)
                    remaining = before.st_size
                    while remaining:
                        DurableSessionRecorder._check_recovery_deadline(deadline)
                        block = source.read(
                            min(
                                DurableSessionRecorder.BLOCK_SAMPLES * 2,
                                remaining,
                            )
                        )
                        if not block:
                            raise SessionPersistenceError(
                                "canonical PCM changed while it was being recovered"
                            )
                        if len(block) % 2:
                            raise SessionPersistenceError(
                                "canonical PCM ended on a partial sample"
                            )
                        wav.writeframesraw(block)
                        remaining -= len(block)
                output.flush()
                os.fsync(output.fileno())
            after = os.fstat(source_fd)
            if DurableSessionRecorder._recovery_identity(
                after
            ) != DurableSessionRecorder._recovery_identity(
                before
            ) or not DurableSessionRecorder._path_still_names_snapshot(
                pcm_path, before
            ):
                raise SessionPersistenceError(
                    "canonical PCM changed while it was being recovered"
                )
            DurableSessionRecorder._check_recovery_deadline(deadline)
            if before_publish is not None:
                before_publish()
            os.replace(temporary, wav_path)
            _fsync_directory(directory)
            staged = os.fstat(temp_fd)
            if not DurableSessionRecorder._path_still_names_snapshot(wav_path, staged):
                raise SessionPersistenceError("published WAV path identity changed")
            published = True
            if not DurableSessionRecorder._valid_wave(
                wav_path, expected_frames=before.st_size // 2
            ):
                raise SessionPersistenceError(
                    "published WAV failed structural validation"
                )
        finally:
            if temp_fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(temp_fd)
            with contextlib.suppress(OSError):
                os.close(source_fd)
            if not published:
                with contextlib.suppress(OSError):
                    os.unlink(temporary)

    @staticmethod
    def _stream_mix(paths: list[str], wav_path: str):
        if not paths:
            raise SessionPersistenceError("cannot mix an empty PCM source set")
        if len(paths) > len(DurableSessionRecorder.CHANNELS):
            raise SessionPersistenceError("too many PCM mix sources")
        deadline = DurableSessionRecorder._new_recovery_deadline()
        source_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        source_flags |= getattr(os, "O_NOFOLLOW", 0)
        source_fds: list[int] = []
        sources = []
        before = []
        directory = os.path.dirname(wav_path) or "."
        temporary = os.path.join(
            directory,
            f".{os.path.basename(wav_path)}.recover-{uuid.uuid4().hex}.tmp",
        )
        temp_flags = (
            os.O_RDWR
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        temp_fd = -1
        published = False
        try:
            for path in paths:
                source_fds.append(os.open(path, source_flags))
            sources = [os.fdopen(fd, "rb", closefd=False) for fd in source_fds]
            before = [os.fstat(fd) for fd in source_fds]
            for snapshot in before:
                DurableSessionRecorder._validate_recovery_pcm_snapshot(
                    snapshot, label="mix source"
                )
            temp_fd = _create_temporary(temporary, temp_flags)
            with os.fdopen(temp_fd, "w+b", closefd=False) as output:
                with _wave.open(output, "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(SESSION_SAMPLE_RATE)
                    remaining_bytes = [snapshot.st_size for snapshot in before]
                    while any(remaining_bytes):
                        DurableSessionRecorder._check_recovery_deadline(deadline)
                        blocks = [
                            source.read(
                                min(
                                    DurableSessionRecorder.BLOCK_SAMPLES * 2,
                                    remaining,
                                )
                            )
                            if remaining
                            else b""
                            for source, remaining in zip(sources, remaining_bytes)
                        ]
                        if any(
                            remaining and not block
                            for remaining, block in zip(remaining_bytes, blocks)
                        ):
                            raise SessionPersistenceError(
                                "mix source changed before captured EOF"
                            )
                        if any(len(block) % 2 for block in blocks):
                            raise SessionPersistenceError(
                                "mix source ended on a partial sample"
                            )
                        remaining_bytes = [
                            remaining - len(block)
                            for remaining, block in zip(remaining_bytes, blocks)
                        ]
                        arrays = [
                            np.frombuffer(block, dtype="<i2").astype(np.int32)
                            for block in blocks
                            if block
                        ]
                        size = max(len(array) for array in arrays)
                        mixed = np.zeros(size, dtype=np.int32)
                        for array in arrays:
                            mixed[: len(array)] += array
                        wav.writeframesraw(
                            np.clip(mixed, -32768, 32767).astype("<i2").tobytes()
                        )
                output.flush()
                os.fsync(output.fileno())
            for path, fd, snapshot in zip(paths, source_fds, before):
                after = os.fstat(fd)
                if DurableSessionRecorder._recovery_identity(
                    after
                ) != DurableSessionRecorder._recovery_identity(
                    snapshot
                ) or not DurableSessionRecorder._path_still_names_snapshot(
                    path, snapshot
                ):
                    raise SessionPersistenceError(
                        "mix source changed while it was being recovered"
                    )
            DurableSessionRecorder._check_recovery_deadline(deadline)
            os.replace(temporary, wav_path)
            _fsync_directory(directory)
            staged = os.fstat(temp_fd)
            if not DurableSessionRecorder._path_still_names_snapshot(wav_path, staged):
                raise SessionPersistenceError("published mix WAV path identity changed")
            published = True
            expected_frames = max(snapshot.st_size for snapshot in before) // 2
            if not DurableSessionRecorder._valid_wave(
                wav_path, expected_frames=expected_frames
            ):
                raise SessionPersistenceError(
                    "published mix WAV failed structural validation"
                )
        finally:
            for source in sources:
                with contextlib.suppress(OSError):
                    source.close()
            for fd in source_fds:
                with contextlib.suppress(OSError):
                    os.close(fd)
            if temp_fd >= 0:
                os.close(temp_fd)
            if not published:
                with contextlib.suppress(OSError):
                    os.unlink(temporary)

    @staticmethod
    def _stream_wave_mix(paths: list[str], wav_path: str, *, before_publish=None):
        """Atomically mix already-published channel WAVs in bounded memory."""
        if not paths:
            raise SessionPersistenceError("cannot mix an empty WAV source set")
        if len(paths) > len(DurableSessionRecorder.CHANNELS):
            raise SessionPersistenceError("too many WAV mix sources")
        deadline = DurableSessionRecorder._new_recovery_deadline()
        source_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        source_flags |= getattr(os, "O_NOFOLLOW", 0)
        source_fds: list[int] = []
        source_files = []
        sources = []
        directory = os.path.dirname(wav_path) or "."
        temporary = os.path.join(
            directory,
            f".{os.path.basename(wav_path)}.recover-{uuid.uuid4().hex}.tmp",
        )
        temp_fd = -1
        published = False
        try:
            for path in paths:
                source_fds.append(os.open(path, source_flags))
            before = [os.fstat(fd) for fd in source_fds]
            for snapshot in before:
                DurableSessionRecorder._validate_recovery_wave_snapshot(
                    snapshot, label="WAV mix source"
                )
            source_files = [os.fdopen(fd, "rb", closefd=False) for fd in source_fds]
            sources = [_wave.open(source, "rb") for source in source_files]
            for source in sources:
                if (
                    source.getnchannels() != 1
                    or source.getsampwidth() != 2
                    or source.getframerate() != SESSION_SAMPLE_RATE
                    or source.getcomptype() != "NONE"
                    or source.getnframes() <= 0
                ):
                    raise SessionPersistenceError(
                        "WAV mix source has an unsupported or empty format"
                    )
                if (
                    source.getnframes()
                    > SESSION_SAMPLE_RATE
                    * DurableSessionRecorder.MAX_VALIDATED_SESSION_SECONDS
                ):
                    raise SessionPersistenceError(
                        "WAV mix source exceeds maximum session duration"
                    )
            temp_flags = (
                os.O_RDWR
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0)
            )
            temp_fd = _create_temporary(temporary, temp_flags)
            with os.fdopen(temp_fd, "w+b", closefd=False) as output:
                with _wave.open(output, "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(SESSION_SAMPLE_RATE)
                    remaining_frames = [source.getnframes() for source in sources]
                    while any(remaining_frames):
                        DurableSessionRecorder._check_recovery_deadline(deadline)
                        blocks = [
                            source.readframes(
                                min(
                                    DurableSessionRecorder.BLOCK_SAMPLES,
                                    remaining,
                                )
                            )
                            if remaining
                            else b""
                            for source, remaining in zip(sources, remaining_frames)
                        ]
                        if any(
                            remaining
                            and len(block)
                            != min(
                                DurableSessionRecorder.BLOCK_SAMPLES,
                                remaining,
                            )
                            * 2
                            for remaining, block in zip(remaining_frames, blocks)
                        ):
                            raise SessionPersistenceError(
                                "WAV mix source changed before captured EOF"
                            )
                        if any(len(block) % 2 for block in blocks):
                            raise SessionPersistenceError(
                                "WAV mix source ended on a partial sample"
                            )
                        remaining_frames = [
                            remaining - (len(block) // 2)
                            for remaining, block in zip(remaining_frames, blocks)
                        ]
                        arrays = [
                            np.frombuffer(block, dtype="<i2").astype(np.int32)
                            for block in blocks
                            if block
                        ]
                        size = max(len(array) for array in arrays)
                        mixed = np.zeros(size, dtype=np.int32)
                        for array in arrays:
                            mixed[: len(array)] += array
                        wav.writeframesraw(
                            np.clip(mixed, -32768, 32767).astype("<i2").tobytes()
                        )
                output.flush()
                os.fsync(output.fileno())
            for path, fd, snapshot in zip(paths, source_fds, before):
                after = os.fstat(fd)
                if DurableSessionRecorder._recovery_identity(
                    after
                ) != DurableSessionRecorder._recovery_identity(
                    snapshot
                ) or not DurableSessionRecorder._path_still_names_snapshot(
                    path, snapshot
                ):
                    raise SessionPersistenceError(
                        "WAV mix source changed while it was being recovered"
                    )
            expected_frames = max(source.getnframes() for source in sources)
            DurableSessionRecorder._check_recovery_deadline(deadline)
            if before_publish is not None:
                before_publish()
            os.replace(temporary, wav_path)
            _fsync_directory(directory)
            staged = os.fstat(temp_fd)
            if not DurableSessionRecorder._path_still_names_snapshot(wav_path, staged):
                raise SessionPersistenceError("published mix WAV path identity changed")
            published = True
            if not DurableSessionRecorder._valid_wave(
                wav_path, expected_frames=expected_frames
            ):
                raise SessionPersistenceError(
                    "published mix WAV failed structural validation"
                )
        finally:
            for source in sources:
                with contextlib.suppress(Exception):
                    source.close()
            for source_file in source_files:
                with contextlib.suppress(Exception):
                    source_file.close()
            for fd in source_fds:
                with contextlib.suppress(OSError):
                    os.close(fd)
            if temp_fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(temp_fd)
            if not published:
                with contextlib.suppress(OSError):
                    os.unlink(temporary)

    @staticmethod
    def _valid_wave(path: str, *, expected_frames: int | None = None) -> bool:
        """Validate the complete mono PCM16 payload without materializing it."""
        descriptor = -1
        try:
            deadline = DurableSessionRecorder._new_recovery_deadline()
            flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            flags |= getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(path, flags)
            before = os.fstat(descriptor)
            DurableSessionRecorder._validate_recovery_wave_snapshot(
                before, label="WAV authority"
            )
            with os.fdopen(descriptor, "rb", closefd=False) as source_file:
                with _wave.open(source_file, "rb") as wav:
                    if (
                        wav.getnchannels() != 1
                        or wav.getsampwidth() != 2
                        or wav.getframerate() != SESSION_SAMPLE_RATE
                        or wav.getcomptype() != "NONE"
                    ):
                        return False
                    frames = wav.getnframes()
                    if frames <= 0:
                        return False
                    if (
                        frames
                        > SESSION_SAMPLE_RATE
                        * DurableSessionRecorder.MAX_VALIDATED_SESSION_SECONDS
                    ):
                        return False
                    if expected_frames is not None and frames != expected_frames:
                        return False
                    remaining = frames
                    while remaining:
                        DurableSessionRecorder._check_recovery_deadline(deadline)
                        requested = min(DurableSessionRecorder.BLOCK_SAMPLES, remaining)
                        block = wav.readframes(requested)
                        if len(block) != requested * 2:
                            return False
                        remaining -= requested
                    if wav.readframes(1) != b"":
                        return False
            after = os.fstat(descriptor)
            return DurableSessionRecorder._recovery_identity(
                after
            ) == DurableSessionRecorder._recovery_identity(
                before
            ) and DurableSessionRecorder._path_still_names_snapshot(path, before)
        except (
            OSError,
            EOFError,
            TypeError,
            ValueError,
            _wave.Error,
            SessionPersistenceError,
        ):
            return False
        finally:
            if descriptor >= 0:
                with contextlib.suppress(OSError):
                    os.close(descriptor)

    @staticmethod
    def _pcm_wave_equivalent(pcm_path: str, wav_path: str) -> bool:
        """Return true only when two stable, single-link paths carry the
        identical PCM16 sample stream.

        Frame count and WAV structure are insufficient: a same-length stale
        WAV must never outrank the crash-safe PCM.  Both descriptors stay open
        for the complete bounded comparison and their paths/metadata are
        revalidated after the last byte.
        """
        pcm_fd = -1
        wav_fd = -1
        try:
            deadline = DurableSessionRecorder._new_recovery_deadline()
            flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            flags |= getattr(os, "O_NOFOLLOW", 0)
            pcm_fd = os.open(pcm_path, flags)
            wav_fd = os.open(wav_path, flags)
            pcm_before = os.fstat(pcm_fd)
            wav_before = os.fstat(wav_fd)
            DurableSessionRecorder._validate_recovery_pcm_snapshot(
                pcm_before, label="canonical PCM"
            )
            DurableSessionRecorder._validate_recovery_wave_snapshot(
                wav_before, label="WAV authority"
            )
            frames = pcm_before.st_size // 2
            with (
                os.fdopen(pcm_fd, "rb", closefd=False) as pcm_file,
                os.fdopen(wav_fd, "rb", closefd=False) as wav_file,
                _wave.open(wav_file, "rb") as wav,
            ):
                if (
                    wav.getnchannels() != 1
                    or wav.getsampwidth() != 2
                    or wav.getframerate() != SESSION_SAMPLE_RATE
                    or wav.getcomptype() != "NONE"
                    or wav.getnframes() != frames
                ):
                    return False
                remaining = frames
                while remaining:
                    DurableSessionRecorder._check_recovery_deadline(deadline)
                    requested = min(DurableSessionRecorder.BLOCK_SAMPLES, remaining)
                    pcm_block = pcm_file.read(requested * 2)
                    wav_block = wav.readframes(requested)
                    if len(pcm_block) != requested * 2 or wav_block != pcm_block:
                        return False
                    remaining -= requested
                if pcm_file.read(1) or wav.readframes(1):
                    return False
            pcm_after = os.fstat(pcm_fd)
            wav_after = os.fstat(wav_fd)
            return (
                DurableSessionRecorder._recovery_identity(pcm_after)
                == DurableSessionRecorder._recovery_identity(pcm_before)
                and DurableSessionRecorder._recovery_identity(wav_after)
                == DurableSessionRecorder._recovery_identity(wav_before)
                and DurableSessionRecorder._path_still_names_snapshot(
                    pcm_path, pcm_before
                )
                and DurableSessionRecorder._path_still_names_snapshot(
                    wav_path, wav_before
                )
            )
        except (
            OSError,
            EOFError,
            TypeError,
            ValueError,
            _wave.Error,
            SessionPersistenceError,
        ):
            return False
        finally:
            if wav_fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(wav_fd)
            if pcm_fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(pcm_fd)

    @staticmethod
    def _wave_mix_equivalent(paths: list[str], wav_path: str) -> bool:
        """Verify ``wav_path`` is the exact clipped int16 sum of ``paths``."""
        if not paths or len(paths) > len(DurableSessionRecorder.CHANNELS):
            return False
        source_fds: list[int] = []
        output_fd = -1
        source_files = []
        sources = []
        try:
            deadline = DurableSessionRecorder._new_recovery_deadline()
            flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            flags |= getattr(os, "O_NOFOLLOW", 0)
            for path in paths:
                source_fds.append(os.open(path, flags))
            output_fd = os.open(wav_path, flags)
            before = [os.fstat(fd) for fd in source_fds]
            output_before = os.fstat(output_fd)
            for snapshot in before:
                DurableSessionRecorder._validate_recovery_wave_snapshot(
                    snapshot, label="WAV mix source"
                )
            DurableSessionRecorder._validate_recovery_wave_snapshot(
                output_before, label="mixed WAV authority"
            )
            source_files = [os.fdopen(fd, "rb", closefd=False) for fd in source_fds]
            sources = [_wave.open(source, "rb") for source in source_files]
            output_file = os.fdopen(output_fd, "rb", closefd=False)
            with output_file, _wave.open(output_file, "rb") as output:
                for source in [*sources, output]:
                    if (
                        source.getnchannels() != 1
                        or source.getsampwidth() != 2
                        or source.getframerate() != SESSION_SAMPLE_RATE
                        or source.getcomptype() != "NONE"
                        or source.getnframes() <= 0
                        or source.getnframes()
                        > SESSION_SAMPLE_RATE
                        * DurableSessionRecorder.MAX_VALIDATED_SESSION_SECONDS
                    ):
                        return False
                expected_frames = max(source.getnframes() for source in sources)
                if output.getnframes() != expected_frames:
                    return False
                remaining = [source.getnframes() for source in sources]
                output_remaining = expected_frames
                while output_remaining:
                    DurableSessionRecorder._check_recovery_deadline(deadline)
                    requested = min(
                        DurableSessionRecorder.BLOCK_SAMPLES,
                        output_remaining,
                    )
                    blocks = [
                        source.readframes(min(requested, count)) if count else b""
                        for source, count in zip(sources, remaining)
                    ]
                    if any(
                        len(block) != min(requested, count) * 2
                        for block, count in zip(blocks, remaining)
                    ):
                        return False
                    expected = np.zeros(requested, dtype=np.int32)
                    for block in blocks:
                        if block:
                            samples = np.frombuffer(block, dtype="<i2")
                            expected[: len(samples)] += samples
                    expected_bytes = (
                        np.clip(expected, -32768, 32767).astype("<i2").tobytes()
                    )
                    if output.readframes(requested) != expected_bytes:
                        return False
                    remaining = [count - min(requested, count) for count in remaining]
                    output_remaining -= requested
                if output.readframes(1) or any(
                    source.readframes(1) for source in sources
                ):
                    return False
            after = [os.fstat(fd) for fd in source_fds]
            output_after = os.fstat(output_fd)
            return (
                all(
                    DurableSessionRecorder._recovery_identity(current)
                    == DurableSessionRecorder._recovery_identity(original)
                    and DurableSessionRecorder._path_still_names_snapshot(
                        path, original
                    )
                    for path, original, current in zip(paths, before, after)
                )
                and DurableSessionRecorder._recovery_identity(output_after)
                == DurableSessionRecorder._recovery_identity(output_before)
                and DurableSessionRecorder._path_still_names_snapshot(
                    wav_path, output_before
                )
            )
        except (
            OSError,
            EOFError,
            TypeError,
            ValueError,
            _wave.Error,
            SessionPersistenceError,
        ):
            return False
        finally:
            for source in sources:
                with contextlib.suppress(Exception):
                    source.close()
            for source_file in source_files:
                with contextlib.suppress(Exception):
                    source_file.close()
            if output_fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(output_fd)
            for descriptor in source_fds:
                with contextlib.suppress(OSError):
                    os.close(descriptor)

    @staticmethod
    def _float_pcm_path_equivalent(path: str, pcm: np.ndarray) -> bool:
        """Compare a float capture buffer to canonical PCM in fixed blocks."""
        descriptor = -1
        try:
            deadline = DurableSessionRecorder._new_recovery_deadline()
            flat = np.asarray(pcm, dtype=np.float32).reshape(-1)
            expected_bytes = int(flat.size) * 2
            if (
                flat.size <= 0
                or expected_bytes > DurableSessionRecorder._maximum_recovery_pcm_bytes()
            ):
                return False
            flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            flags |= getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(path, flags)
            before = os.fstat(descriptor)
            DurableSessionRecorder._validate_recovery_pcm_snapshot(
                before, label="canonical PCM"
            )
            if before.st_size != expected_bytes:
                return False
            with os.fdopen(descriptor, "rb", closefd=False) as source:
                for offset in range(0, flat.size, DurableSessionRecorder.BLOCK_SAMPLES):
                    DurableSessionRecorder._check_recovery_deadline(deadline)
                    block = flat[offset : offset + DurableSessionRecorder.BLOCK_SAMPLES]
                    expected = (
                        (np.clip(block, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                    )
                    if source.read(len(expected)) != expected:
                        return False
                if source.read(1):
                    return False
            after = os.fstat(descriptor)
            return DurableSessionRecorder._recovery_identity(
                after
            ) == DurableSessionRecorder._recovery_identity(
                before
            ) and DurableSessionRecorder._path_still_names_snapshot(path, before)
        except (OSError, TypeError, ValueError, SessionPersistenceError):
            return False
        finally:
            if descriptor >= 0:
                with contextlib.suppress(OSError):
                    os.close(descriptor)

    @staticmethod
    def _float_mix_wave_equivalent(
        pcm_by_channel: dict[str, np.ndarray], wav_path: str
    ) -> bool:
        """Verify the clean-stop playback WAV against the float source mix."""
        descriptor = -1
        try:
            arrays = [
                np.asarray(pcm, dtype=np.float32).reshape(-1)
                for channel, pcm in sorted(pcm_by_channel.items())
                if channel in DurableSessionRecorder.CHANNELS
                and pcm is not None
                and np.asarray(pcm).size
            ]
            if not arrays:
                return False
            frames = max(array.size for array in arrays)
            if frames * 2 > DurableSessionRecorder._maximum_recovery_pcm_bytes():
                return False
            deadline = DurableSessionRecorder._new_recovery_deadline()
            flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            flags |= getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(wav_path, flags)
            before = os.fstat(descriptor)
            DurableSessionRecorder._validate_recovery_wave_snapshot(
                before, label="mixed WAV authority"
            )
            with (
                os.fdopen(descriptor, "rb", closefd=False) as source_file,
                _wave.open(source_file, "rb") as wav,
            ):
                if (
                    wav.getnchannels() != 1
                    or wav.getsampwidth() != 2
                    or wav.getframerate() != SESSION_SAMPLE_RATE
                    or wav.getcomptype() != "NONE"
                    or wav.getnframes() != frames
                ):
                    return False
                for offset in range(0, frames, DurableSessionRecorder.BLOCK_SAMPLES):
                    DurableSessionRecorder._check_recovery_deadline(deadline)
                    size = min(
                        DurableSessionRecorder.BLOCK_SAMPLES,
                        frames - offset,
                    )
                    mixed = np.zeros(size, dtype=np.float32)
                    for array in arrays:
                        if offset < array.size:
                            part = array[offset : min(offset + size, array.size)]
                            mixed[: len(part)] += part
                    expected = (
                        (np.clip(mixed, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                    )
                    if wav.readframes(size) != expected:
                        return False
                if wav.readframes(1):
                    return False
            after = os.fstat(descriptor)
            return DurableSessionRecorder._recovery_identity(
                after
            ) == DurableSessionRecorder._recovery_identity(
                before
            ) and DurableSessionRecorder._path_still_names_snapshot(wav_path, before)
        except (
            OSError,
            EOFError,
            TypeError,
            ValueError,
            _wave.Error,
            SessionPersistenceError,
        ):
            return False
        finally:
            if descriptor >= 0:
                with contextlib.suppress(OSError):
                    os.close(descriptor)

    @staticmethod
    def _retire_owned_pcm_set(
        directory: str,
        paths: dict[str, str],
        *,
        validators: dict[str, object] | None = None,
        before_retire=None,
    ) -> bool:
        """Retire one exact mic/system set without deleting captured evidence.

        Each source is opened without following links, must have one hard link,
        and is held under a non-blocking exclusive OS lock.  Names are then
        atomically moved into a private per-session evidence vault.  This is
        intentionally a rename, not lstat-then-unlink: a non-cooperating writer
        can always hold an already-open POSIX descriptor despite advisory file
        locks, so immediate deletion cannot prove that EOF stayed fixed.  The
        WAV becomes the active playback artifact while the exact PCM inode
        remains available to reconcile any late writer. On platforms without a
        real file-lock primitive recovery preserves every PCM at its public name.
        """
        if not paths:
            return True
        if set(paths) - set(DurableSessionRecorder.CHANNELS) or len(paths) > len(
            DurableSessionRecorder.CHANNELS
        ):
            return False
        validators = validators or {}
        descriptors: dict[str, int] = {}
        snapshots: dict[str, os.stat_result] = {}
        staged: dict[str, str] = {}
        locked: set[str] = set()
        try:
            if before_retire is not None:
                before_retire()
            evidence_directory = os.path.join(directory, ".recovered-pcm-evidence")
            os.makedirs(evidence_directory, mode=0o700, exist_ok=True)
            evidence_info = os.lstat(evidence_directory)
            if not stat.S_ISDIR(evidence_info.st_mode) or stat.S_ISLNK(
                evidence_info.st_mode
            ):
                return False
            with contextlib.suppress(OSError):
                os.chmod(evidence_directory, 0o700)
            _fsync_directory(directory)
            flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
            flags |= getattr(os, "O_NOFOLLOW", 0)
            for channel in sorted(paths):
                path = paths[channel]
                descriptor = os.open(path, flags)
                descriptors[channel] = descriptor
                snapshot = os.fstat(descriptor)
                DurableSessionRecorder._validate_recovery_pcm_snapshot(
                    snapshot, label=f"{channel} PCM"
                )
                if not DurableSessionRecorder._path_still_names_snapshot(
                    path, snapshot
                ):
                    return False
                if _fcntl is not None:
                    try:
                        _fcntl.flock(descriptor, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                    except OSError:
                        return False
                elif _msvcrt is not None:  # pragma: no cover - Windows
                    try:
                        os.lseek(descriptor, 0, os.SEEK_SET)
                        _msvcrt.locking(descriptor, _msvcrt.LK_NBLCK, 1)
                    except OSError:
                        return False
                else:  # pragma: no cover - supported hosts have one primitive
                    return False
                locked.add(channel)
                snapshots[channel] = snapshot

            seen_validators = set()
            for channel, validator in validators.items():
                if channel not in paths or not callable(validator):
                    return False
                identity = id(validator)
                if identity in seen_validators:
                    continue
                seen_validators.add(identity)
                if not validator():
                    return False
            for channel in sorted(paths):
                descriptor = descriptors[channel]
                snapshot = snapshots[channel]
                if DurableSessionRecorder._recovery_identity(
                    os.fstat(descriptor)
                ) != DurableSessionRecorder._recovery_identity(
                    snapshot
                ) or not DurableSessionRecorder._path_still_names_snapshot(
                    paths[channel], snapshot
                ):
                    return False

            for channel in sorted(paths):
                path = paths[channel]
                quarantine = os.path.join(
                    evidence_directory,
                    f"{channel}-{uuid.uuid4().hex}.pcm-evidence",
                )
                if before_retire is not None:
                    before_retire()
                os.replace(path, quarantine)
                staged[channel] = quarantine
                current = os.fstat(descriptors[channel])
                if DurableSessionRecorder._recovery_payload_identity(
                    current
                ) != DurableSessionRecorder._recovery_payload_identity(
                    snapshots[channel]
                ) or not DurableSessionRecorder._path_still_names_snapshot(
                    quarantine, current
                ):
                    raise SessionPersistenceError(
                        f"{channel} PCM changed during retirement"
                    )
                snapshots[channel] = current
            _fsync_directory(evidence_directory)
            _fsync_directory(directory)

            # Revalidate the complete quarantined set. New evidence at an old
            # public name leaves both copies for explicit reconciliation.
            for channel in sorted(paths):
                if os.path.lexists(paths[channel]):
                    raise SessionPersistenceError(
                        f"new {channel} PCM evidence appeared during retirement"
                    )
                current = os.fstat(descriptors[channel])
                if DurableSessionRecorder._recovery_identity(
                    current
                ) != DurableSessionRecorder._recovery_identity(
                    snapshots[channel]
                ) or not DurableSessionRecorder._path_still_names_snapshot(
                    staged[channel], current
                ):
                    raise SessionPersistenceError(
                        f"{channel} PCM changed before retirement commit"
                    )
            _fsync_directory(evidence_directory)
            if before_retire is not None:
                before_retire()
            staged.clear()
            return True
        except (OSError, SessionPersistenceError):
            return False
        finally:
            # If staging did not commit, put each exact inode back only when
            # the public name is vacant. Never overwrite concurrently-created
            # evidence; the quarantine name remains recoverable in that case.
            restored = False
            for channel, quarantine in reversed(tuple(staged.items())):
                if not os.path.lexists(quarantine):
                    continue
                if not os.path.lexists(paths[channel]):
                    try:
                        os.replace(quarantine, paths[channel])
                        restored = True
                    except OSError:
                        pass
            if restored:
                with contextlib.suppress(OSError):
                    _fsync_directory(directory)
            for channel in reversed(tuple(descriptors)):
                descriptor = descriptors[channel]
                if channel in locked:
                    if _fcntl is not None:
                        with contextlib.suppress(OSError):
                            _fcntl.flock(descriptor, _fcntl.LOCK_UN)
                    elif _msvcrt is not None:  # pragma: no cover - Windows
                        with contextlib.suppress(OSError):
                            os.lseek(descriptor, 0, os.SEEK_SET)
                            _msvcrt.locking(descriptor, _msvcrt.LK_UNLCK, 1)
                with contextlib.suppress(OSError):
                    os.close(descriptor)

    def reconcile_outstanding_work(
        self, *, event: str = "seal_reconciliation", verify_mt: bool = True
    ) -> dict:
        """Durably record what this session has admitted and not finished.

        R-3 (2026-08-08 audit, F-03). Sealing used to be a pure PCM operation
        with NO completeness check at all, and stop()/finalize/recovery each
        read `pending_finals.jsonl` only -- a journal whose rows are retired
        the instant ASR text reaches MT admission. From that moment an
        utterance's durability lived exclusively in `deferred_jobs.jsonl`,
        which nothing on any completeness path read. An admitted-but-never-
        translated utterance was therefore invisible to every seal, stop,
        finalize and recovery decision the product makes.

        This is the check. It never raises and never blocks the seal: losing
        the meeting because bookkeeping failed would be strictly worse than
        the bug it fixes. Its job is to make the outstanding set DURABLE and
        VISIBLE, so stop() can refuse to call the session complete and the
        finalize post-job can converge on it later.
        """
        directory = self.dir or self.last_dir
        if not directory or not os.path.isdir(directory):
            return {
                "pending_finals": [],
                "pending_mt": [],
                "open_capture_intervals": [{"invalid": True}],
                "pending_final_count": 0,
                "pending_mt_count": 0,
                "open_capture_interval_count": 1,
                "total": 1,
                "reconciliation_error": True,
            }
        try:
            outstanding = outstanding_session_work(
                directory, verify_mt_completions=verify_mt
            )
        except Exception as exc:  # pragma: no cover - defensive
            print(
                f"[recorder] outstanding-work reconciliation failed: {exc}", flush=True
            )
            outstanding = {
                "pending_finals": [],
                "pending_mt": [],
                "open_capture_intervals": [{"invalid": True}],
                "pending_final_count": 0,
                "pending_mt_count": 0,
                "open_capture_interval_count": 1,
                "total": 1,
                "reconciliation_error": True,
            }
        capture_review = _capture_review_count(self._state)
        review_required = outstanding.get("review_required_count", 0) + capture_review
        total = outstanding["total"] + capture_review
        summary = {
            "pending_final_jobs": outstanding["pending_final_count"],
            "admitted_mt_jobs": outstanding["pending_mt_count"],
            "open_capture_intervals": outstanding["open_capture_interval_count"],
            "review_required": review_required,
            # Bounded: forensics, not a second copy of the journal.
            "job_ids": [
                str(row.get("job_id")) for row in outstanding["pending_mt"][:20]
            ],
        }
        try:
            with self._state_lock:
                self._state["outstanding_work"] = summary
                self._state["record_complete"] = total == 0
                self._state["record_incomplete_counts"] = {
                    "pending_final_jobs": outstanding["pending_final_count"],
                    "admitted_mt_jobs": outstanding["pending_mt_count"],
                    "open_capture_intervals": outstanding[
                        "open_capture_interval_count"
                    ],
                    "review_required": review_required,
                    "total": total,
                }
                self._atomic_state()
                self._append_event(event, summary)
        except OSError as exc:  # pragma: no cover - defensive
            print(f"[recorder] could not journal outstanding work: {exc}", flush=True)
        return outstanding

    def seal(self):
        with self._seal_lock:
            return self._seal_quiesced_audio()

    def _admitted_mt_count(self) -> int:
        """Admitted translation rows: the lines of deferred_jobs.jsonl, no proofs."""
        try:
            with open(os.path.join(self.dir, "deferred_jobs.jsonl"), "rb") as handle:
                return sum(1 for _ in handle)
        except OSError:
            return 0   # none, or unreadable: the verified fold reports a real failure

    def outstanding_after_seal(self) -> dict:
        """The answer the seal just computed (one ownership fold per Stop; a fold
        costs 25-43 s at 464 finished translations); a fresh fold only if the
        seal did not run in this process."""
        answer = getattr(self, "_sealed_outstanding", None)
        return answer if answer is not None else outstanding_session_work(str(self.dir))

    def _seal_quiesced_audio(self):
        """Quiesce and durably seal canonical PCM before derived model work.

        Idempotent so Stop/reconnect/SIGTERM races cannot append beyond the
        recorded end offsets or acknowledge a session before fsync completes.

        R-3: "sealed" now also means "we have written down, durably, exactly
        what this session admitted and has not finished" -- see
        `reconcile_outstanding_work`. R-4: and that the aggregated processing
        faults on disk are current rather than up to one flush window stale.
        """
        if self.dir is None or self._sealed:
            return
        if (
            self._capture_durability is not None
            and self._capture_durability_sealed_receipt is None
        ):
            raise SessionPersistenceError(
                "stable capture HWM must seal and close before recorder seal"
            )
        # Wait for an admitted append, then permanently fence this incarnation
        # even if a later fsync/state/journal operation fails. Do not hold the
        # append lock across state work: append-failure diagnostics take it
        # before the state lock. A retry still revalidates canonical paths.
        with self._audio_append_lock:
            self._audio_quiesced = True
        session_id = self.session_id
        try:
            poisoned_channel = next(
                (
                    channel
                    for channel, poisoned in self._audio_channel_poisoned.items()
                    if poisoned
                ),
                None,
            )
            if self._audio_write_error is not None or poisoned_channel is not None:
                failure_detail = (
                    self._audio_write_error
                    or f"canonical {poisoned_channel} lane is poisoned"
                )
                self.transition("failed", detail=failure_detail)
                raise RuntimeError(
                    f"authoritative audio was not durable: {failure_detail}"
                )
            self.transition("quiescing")
            for handle in self._pcm_files.values():
                handle.flush()
                os.fsync(handle.fileno())
            self._close_pcm_files()
            # Every attempt proves durability from canonical paths, not from
            # the ephemeral handle cache. A failed prior attempt closes that
            # cache in ``finally``; retry must still fsync and length-check all
            # admitted channel bytes before it can publish ``sealed``.
            for channel, sample_count in self._sample_counts.items():
                expected_bytes = int(sample_count) * 2
                path = os.path.join(self.dir, f"{channel}.pcm")
                if expected_bytes == 0 and not os.path.exists(path):
                    continue
                try:
                    actual_bytes = os.path.getsize(path)
                except OSError as exc:
                    raise SessionPersistenceError(
                        "canonical PCM is unavailable during seal"
                    ) from exc
                if actual_bytes != expected_bytes or actual_bytes % 2:
                    raise SessionPersistenceError(
                        "canonical PCM length does not match admitted samples"
                    )
                # Windows can only flush a handle that may write.
                access = os.O_RDWR if os.name == "nt" else os.O_RDONLY
                fd = os.open(path, access | getattr(os, "O_CLOEXEC", 0))
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            self.flush_processing_faults()
            try:
                _resolve_sealed_capture_silence(self.dir, session_id)
            except (OSError, SessionPersistenceError) as exc:
                print(f"[recorder] seal silence proof deferred: {type(exc).__name__}", flush=True)
            # A meeting with many finished translations would spend ~40 ms on each
            # proof before it can say "sealed": count them all as pending now
            # (record_complete stays false until finalize proves them).
            self._sealed_outstanding = self.reconcile_outstanding_work(
                verify_mt=self._admitted_mt_count() <= SEAL_MT_VERIFY_MAX
            )
            # Receipt visibility asserts canonical bytes AND their names were
            # already durable. The session name itself lives in recordings/.
            _fsync_directory(self.dir)
            _fsync_directory(os.path.dirname(self.dir))
            receipt = None
            try:
                canonical_identity = (
                    type(self.session_id) is str
                    and str(uuid.UUID(self.session_id)) == self.session_id
                    and type(self.recorder_incarnation) is str
                    and str(uuid.UUID(self.recorder_incarnation)) == self.recorder_incarnation
                    and self._state.get("session_id") == self.session_id
                    and self._state.get("recorder_incarnation") == self.recorder_incarnation
                )
            except ValueError:
                canonical_identity = False
            if canonical_identity:
                receipt = {"version": 1, "session_id": self.session_id,
                           "recorder_incarnation": self.recorder_incarnation}
            self.transition("sealed", audio_seal_receipt=receipt)
            # Publish the in-memory idempotency bit only after the durable
            # lifecycle transition (including its append-only event) commits.
            # Otherwise one failed atomic-state write makes a retry return
            # early while disk still says ``quiescing``.
            self._sealed = True
        except Exception as exc:
            append_capture_incident(
                "session_seal",
                "failed",
                source="sidecar",
                session_id=session_id,
                reason=type(exc).__name__,
            )
            raise
        finally:
            # A failed flush/fsync is exactly when the old implementation
            # skipped the close below it.  Keep the canonical file on disk for
            # recovery, but never keep its descriptor alive after seal exits.
            self._close_pcm_files()
        append_capture_incident(
            "session_seal",
            "sealed_degraded" if self._capture_faults else "sealed",
            source="sidecar",
            session_id=session_id,
            reason=(
                "capture-fault-declared"
                if self._capture_faults
                else "durable-pcm-fsynced"
            ),
        )

    def stop(self, on_speaker_update=None, *, synchronous: bool = False):
        if self.dir is None:
            return
        directory = self.dir
        try:
            self.seal()
            self.transition("finalizing", "audio_encode")
            paths = {
                channel: os.path.join(directory, f"{channel}.pcm")
                for channel, count in self._sample_counts.items()
                if count > 0
            }
            if len(paths) > 1:
                for channel, path in paths.items():
                    self._stream_pcm_to_wav(
                        path, os.path.join(directory, f"{channel}.wav")
                    )
                self._stream_mix(
                    list(paths.values()), os.path.join(directory, "audio.wav")
                )
            elif paths:
                self._stream_pcm_to_wav(
                    next(iter(paths.values())), os.path.join(directory, "audio.wav")
                )
            if paths and self._encode_mp3_enabled:
                self._encode_mp3(os.path.join(directory,"audio.wav"),os.path.join(directory,"audio.mp3"))
            # A deliverable ticked in Settings is owed at Stop: seeded
            # "deferred" with the same request marker the per-meeting Create
            # click writes. Unticked ones stay "disabled" (Create still works).
            import config as _config

            ticked = [
                kind for kind in ("minutes", "open_items")
                if _config.artifact_enabled(kind)
            ]
            if ticked:
                self._state["post_job_requests"] = {
                    **(self._state.get("post_job_requests") or {}),
                    **{kind: f"ticked-at-stop:{self.session_id}" for kind in ticked},
                }
            post = {
                "diarization": "deferred"
                if diarization_enabled()
                else "disabled",
                # F4 (2026-08-03): default flipped on -- the owner requirement
                # (summary shown at meeting end) cannot be met by a flag that
                # defaults off. "0" is the kill switch back to old behavior.
                # F-09 (2026-08-08): shared predicate, same semantics.
                # The Settings tick wins over the startup policy when sent.
                "summary": "deferred" if _config.summary_seed_enabled() else "disabled",
                "minutes": "deferred" if "minutes" in ticked else "disabled",
                # 2026-08-20 (HANDOFF.md action item A, catalog item 62): the
                # one missing seal-time seed for "archive" -- everything else
                # about this kind (POST_JOB_ARTIFACTS, POST_JOB_ORDER,
                # POST_JOB_DEPS["archive"] = ("finalize", "diarization") in
                # job_scheduler.py) was already built and wired in wave 6;
                # only this entry, the thing that actually makes
                # _deferred_post_jobs() ever consider "archive" a candidate,
                # was missing (docs/CONTRACTS.md's job-kind registry
                # disclosed this exact gap by name). Placed next to
                # "diarization" above, not after it, because both kinds are
                # seeded here unconditionally on their own flag -- the HARD
                # dependency on diarization is enforced entirely by
                # POST_JOB_DEPS/_deferred_post_jobs() (any non-"deferred"
                # diarization status, including "disabled" or "failed",
                # unblocks it), not by anything here. Deliberately NOT added
                # to the failure-path `post` dict below (mirroring
                # diarization's own omission there): a Stop that failed
                # during audio encoding is not a session archive regeneration
                # should attempt to improve.
                "archive": "deferred" if archive_regen_enabled() else "disabled",
                # Plan 16 (2026-08-19) §4, WP-VM4: the same seal-time seed for
                # "vad_recovery" (catalog item 42), added the same way
                # "archive" was above -- everything else about this kind
                # (POST_JOB_ARTIFACTS, POST_JOB_ORDER, POST_JOB_DEPS
                # ["vad_recovery"] = ("finalize",) in job_scheduler.py) is
                # built and wired separately; this entry is what actually
                # makes _deferred_post_jobs() ever consider "vad_recovery" a
                # candidate. Placed next to "archive", seeded unconditionally
                # on its own flag (MALBIT_VAD_RECOVERY) -- UNLIKE "archive",
                # there is no hard dependency to enforce elsewhere: "vad_
                # recovery" depends only on "finalize" (diarization is a weak,
                # optional, corroborating signal inside vad_recovery.py's own
                # candidate pre-filter, never a scheduler-level blocker -- see
                # POST_JOB_DEPS's own comment). Deliberately NOT added to the
                # failure-path `post` dict below (mirroring "archive"'s/
                # "diarization"'s own omission there): a Stop that failed
                # during audio encoding is not a session a recovery pass
                # should attempt to improve.
                "vad_recovery": "deferred" if vad_recovery_enabled() else "disabled",
                # Memory is an optional per-meeting choice, not internal
                # repair work. Explicit request authority is independent of
                # whether minutes/open-items were requested for this session.
                "meeting_memory": "disabled",
                # 2026-12-13: whole-recording re-decode that minutes/open_items
                # read instead of the live line-by-line text; default on
                # (MALBIT_FULL_RETRANSCRIBE). Any resolved status releases the
                # documents, which then use the live text.
                "full_retranscribe": _full_retranscribe_seed_status(),
            }
            # 2026-07-31 fix: a normal Stop right after the last word (a
            # completely ordinary thing to do) used to silently and
            # permanently lose that utterance if its ASR/MT didn't finish
            # within STOP_FLUSH_TIMEOUT_SEC -- the canonical PCM stayed safe
            # on disk (mark_processing_fault records the fault), but nothing
            # ever scheduled the actual re-decode/re-translate, unlike crash
            # recovery, which already reaches this exact same "pending final
            # job never resolved" condition correctly (recover_durable_
            # sessions, this module). This directory-scoped check is the
            # SAME test crash recovery uses, so both paths converge on
            # identical, idempotent "finalize" post-job scheduling.
            post["open_items"] = "deferred" if "open_items" in ticked else "disabled"
            # R-4: whatever faults were folded in memory since the last flush
            # window must reach disk before the terminal verdict is computed
            # from `self._processing_faults`.
            self.flush_processing_faults()
            # R-3 (2026-08-08 audit, F-03): reconcile against BOTH durable
            # journals, not just `pending_finals.jsonl`. An utterance whose ASR
            # text reached MT admission has its pending-final row retired
            # immediately (main.py) -- from then on `deferred_jobs.jsonl` is
            # its ONLY durable representation, and stop() never read it. That
            # is how a session with untranslated utterances could seal itself
            # `complete` while the HUD still showed "..." for them.
            outstanding = outstanding_session_work(directory)
            unresolved_mt = outstanding["pending_mt_count"]
            if outstanding["retryable_total"]:
                post["finalize"] = "deferred"
            # full_retranscribe is an optional quality upgrade of documents that
            # still build from the live text; pending, it is not a degradation.
            degraded = any(
                value == "deferred" for kind, value in post.items()
                if kind != "full_retranscribe"
            ) or bool(
                self._processing_faults
            )
            artifacts, extra_work = self._final_artifact_status(
                post,
                unresolved_mt=unresolved_mt,
                pending_asr=outstanding["pending_final_count"],
            )
            self._write_artifact_status(artifacts, extra_recoverable=extra_work)
            degraded = degraded or bool(self._state["recoverable_work"])
            degraded = degraded or bool(_capture_review_count(self._state))
            # `failed` means the audio itself is not durable. seal() has already
            # fsynced, length-checked and sealed the canonical PCM by here, so
            # an undeclared transport fault is a degradation ("saved with
            # gaps"), not a lost meeting; the fault detail stays in
            # capture_faults. Poison / write error / no seal still fail.
            audio_sealed_durable = (
                self._sealed
                and self._audio_write_error is None
                and not self._audio_channel_poison
                and not any(self._audio_channel_poisoned.values())
            )
            if (
                self._capture_faults
                and not self._capture_fault_all_declared
                and not audio_sealed_durable
            ):
                self.transition(
                    "failed",
                    "audio_encode",
                    detail="; ".join(self._capture_faults),
                    post_jobs=post,
                )
            elif self._capture_faults:
                # Every recorded fault is non-fatal to the sealed canonical
                # prefix: a declared/padded discontinuity, a sealed HWM prefix
                # with recoverable missing EOS evidence, or an undeclared
                # transport fault on audio that is sealed and durable. All are
                # explicit degradations, not failures to durably capture the
                # bytes represented by the authenticated endpoint.
                self.transition(
                    "complete_degraded",
                    "audio_encode",
                    detail="; ".join(self._capture_faults),
                    post_jobs=post,
                )
            else:
                self.transition(
                    "complete_degraded" if degraded else "complete",
                    "audio_encode",
                    detail=(
                        "; ".join(self._processing_faults)
                        if self._processing_faults
                        else None
                    ),
                    post_jobs=post,
                )
            append_capture_incident(
                "session_finalize",
                self._state["lifecycle_state"],
                source="sidecar",
                session_id=self.session_id,
                reason="derived-artifacts-accounted",
            )
            # Completion is already committed. A closed diagnostic stdout
            # must not enter the derivation failure path and republish the
            # recorder cache over a concurrently accepted per-meeting choice.
            try:
                print(f"[recorder] durable session sealed -> {directory}", flush=True)
            except OSError:
                pass
        except Exception as exc:
            # `failed` is reserved for failure to make authoritative audio
            # durable. If PCM exists, derived artifacts can recover later.
            pcm_safe = any(
                os.path.isfile(os.path.join(directory, f"{channel}.pcm"))
                and os.path.getsize(os.path.join(directory, f"{channel}.pcm")) > 0
                for channel in self.CHANNELS
            )
            post = None
            if pcm_safe:
                post = dict(self._state.get("post_jobs") or {})
                post.setdefault(
                    "summary",
                    # F-09 (2026-08-08): shared predicate, same semantics.
                    "deferred" if auto_summary_enabled() else "disabled",
                )
                post.setdefault(
                    "open_items",
                    "disabled",
                )
                # R-3: the same reconciliation on the failure path. A stop that
                # died in audio encoding must not be the one route by which an
                # outstanding translation escapes the ledger.
                try:
                    failed_outstanding = outstanding_session_work(directory)
                except OSError:  # pragma: no cover - defensive
                    failed_outstanding = {"pending_mt_count": 0, "total": 0}
                if failed_outstanding.get(
                    "retryable_total", failed_outstanding["total"]
                ):
                    post["finalize"] = "deferred"
                artifacts, extra_work = self._final_artifact_status(
                    post,
                    str(exc),
                    unresolved_mt=failed_outstanding["pending_mt_count"],
                    pending_asr=failed_outstanding.get("pending_final_count", 0),
                )
                self._write_artifact_status(artifacts, extra_recoverable=extra_work)
            # R-3: persist the recovery schedule this branch just computed.
            # It used to be dropped on the floor -- `post` fed only
            # `_final_artifact_status`, and the transition below was called
            # WITHOUT `post_jobs`, so the ledger said `summary: deferred` /
            # `mt: deferred` while `state["post_jobs"]` stayed empty. Nothing
            # ever ran those jobs: `JobSchedulerMixin._deferred_post_job`
            # selects work by scanning `post_jobs`, not the artifact ledger.
            # A stop that failed in audio encoding is exactly the session that
            # most needs its finalize/summary replay to actually happen.
            self.transition(
                "complete_degraded" if pcm_safe else "failed",
                detail=str(exc),
                post_jobs=post,
            )
            append_capture_incident(
                "session_finalize",
                "complete_degraded" if pcm_safe else "failed",
                source="sidecar",
                session_id=self.session_id,
                reason=type(exc).__name__,
            )
            print(f"[recorder] finalization deferred: {exc}", flush=True)
        finally:
            # ``seal()`` normally closes PCM first, but its failure path must
            # obey the same ownership contract. ``close`` is idempotent and
            # deliberately leaves the durable artifacts in place.
            self.close()
            self.last_dir = directory
            self.dir = None
            self._audio_by_channel = {ch: collections.deque() for ch in self.CHANNELS}
            self._ring_sample_counts = {ch: 0 for ch in self.CHANNELS}
            self._transcript = []
            self._transcript_spans = []
            self._sealed = False
            self._processing_faults = []
            self._processing_fault_kinds = {}
            self._processing_fault_overflow = 0
            self._processing_fault_last_flush = 0.0
            self._processing_fault_dirty = False
            # Preserve this recorder incarnation's dedupe identities for
            # admitted native workers that outlive close. start() resets them
            # if an embedding explicitly reuses a recorder; production rotates.


# Module-level singleton so diagnostics, capture and translation share the
# active session. Format-1 sessions remain readable/recoverable, but the
# unfenced legacy writer is no longer selectable for new capture.
def _new_session_recorder():
    """Construct an empty recorder for exactly one capture session.

    A recorder is never recycled after its session reaches ``sealed``.  The
    sealed instance is handed to a background finalizer while a fresh instance
    becomes the capture target.  This ownership rule is what prevents a late
    finalizer write from landing in the next meeting.

    ``session_v3_mirror`` selects optional mirrors while the durable v2
    recorder remains the AUTHORITATIVE writer:

    * ``"2"`` (default) -- the shipped durable v2 recorder. Unchanged.
    * ``"3"`` -- ALSO the v2 durable recorder. v3 is a parallel mirror
      (session_v3_bridge), not a replacement, so the irreplaceable meeting
      audio keeps being written by the code that is actually proven in the
      field. Before that mirror existed this value fell through to the branch
      below, which meant asking for the NEWEST session format silently
      selected the OLDEST one -- a legacy v1 ``SessionRecorder`` with no
      canonical PCM, no journal and no crash recovery.
    * anything else -- fail safely onto the durable v2 writer. Legacy format-1
      remains readable by startup recovery, but can no longer bypass the
      session-lifetime purge fence through a hidden environment value.
    """
    return DurableSessionRecorder()


ADMITTED_MT_DEFERRAL_MARKER = "deferred_jobs.jsonl"
PENDING_ASR_DEFERRAL_MARKER = "pending_finals.jsonl"


def _admitted_mt_detail(unresolved_mt: int) -> str:
    return (
        f"{unresolved_mt} admitted translation(s) have no completion "
        f"marker and will be replayed from {ADMITTED_MT_DEFERRAL_MARKER}"
    )


def _capture_review_count(state: dict) -> int:
    """Count fenced lanes whose terminal capture evidence requires review."""
    offsets = state.get("capture_end_offsets")
    if not isinstance(offsets, dict):
        return 0
    return sum(
        isinstance(offsets.get(source), dict)
        and offsets[source].get("status") == "recovery_required"
        for source in ("mic", "system")
    )


def _shed_audio_recovered(directory: str, state: dict, outstanding: dict, **fold) -> bool:
    """Windows: every stretch live ASR shed was re-decoded, and nothing else is missing."""
    if os.name != "nt" or state.get("transcript_incomplete") is not True:
        return False
    # Audio missing from the recording itself can never be re-decoded.
    if (
        outstanding["total"] or _capture_review_count(state)
        or state.get("capture_faults") or state.get("audio_write_error")
        or state.get("lifecycle_state") == "failed"
    ):
        return False
    # Each pipeline that shed must have saved where; a crash before that keeps the mark.
    ranges = state.get("shed_ranges") or {}
    if not 0 < state.get("shed_marks", 0) <= sum(len(entries) for entries in ranges.values()):
        return False
    try:
        with open(os.path.join(directory, "events.jsonl"), encoding="utf-8") as handle:
            if any(json.loads(line).get("lost_ms") for line in handle if '"lost_ms"' in line):
                return False
        with _pending_final_ownership_lock(directory):
            rows = list(_fold_pending_final_ownership_unlocked(
                directory, **fold)["terminal_by_id"].values())
    except (OSError, ValueError, SessionPersistenceError):
        return False
    for channel, entries in ranges.items():
        done = sorted(
            (row["audio_start_sample"], row["audio_end_sample"]) for row in rows
            if row["channel"] == channel and row["_proof_class"] != "untranscribed_audio"
        )
        for start, end in (span for entry in entries for span in entry):
            for left, right in done:
                if left <= start < right:
                    start = right
            if start < end:
                return False
    return True


def reconcile_session_completion(
    directory: str,
    *,
    expected_session_id: str | None = None,
) -> bool:
    """Serialize completion reconciliation with accepted optional choices."""
    session_id = expected_session_id or os.path.basename(os.path.normpath(directory))
    with session_lifecycle.exclusive_operation(session_id, "post-job-session-state"):
        return _reconcile_session_completion_locked(
            directory, expected_session_id=expected_session_id)


def _reconcile_session_completion_locked(
    directory: str,
    *,
    expected_session_id: str | None = None,
    completion_session: tuple[str, tuple[int, int]] | None = None,
) -> bool:
    """Make an already-terminal session's verdict match its journals, in both
    directions. Returns True if anything on disk changed.

    R-3, and the two halves have to be one function or they drift apart.

    OUTSTANDING -> the session is re-opened: `post_jobs["finalize"]` goes back
    to "deferred" and the `mt` ledger entry says why. Sessions sealed before
    this fix -- and sessions killed after their terminal transition but before
    their MT drained -- sit on disk labelled `complete` with live rows in
    `deferred_jobs.jsonl`, and nothing ever looked at them again, because the
    only drainer runs inside `while self.recording:`. Called from startup
    recovery, this is what makes "recovery converges after a restart" true
    rather than aspirational.

    DRAINED -> the deferral is retracted. Without this the fix would install a
    NEW permanent false alarm of exactly the kind R-9 exists to remove: a
    session marked `mt: deferred` whose replay then found every row already
    resolved would commit nothing, so nothing would ever recompute the ledger
    and it would read `complete_degraded` forever. Only the deferral THIS
    mechanism wrote is retracted (identified by its own detail marker); a
    genuine deferral computed from the counters is left exactly as it is.

    Deliberately quiet: a session whose journals are clean and whose ledger
    already agrees is not rewritten, so a normal startup over hundreds of
    finished sessions touches nothing.
    """
    state_path = os.path.join(directory, "session.json")
    try:
        with open(state_path, encoding="utf-8") as handle:
            state = json.load(handle)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    try:
        outstanding = outstanding_session_work(
            directory, expected_session_id=expected_session_id,
            completion_session=completion_session,
        )
    except OSError:  # pragma: no cover - defensive
        return False
    unresolved_mt = outstanding["pending_mt_count"]
    post_jobs = dict(state.get("post_jobs") or {})
    artifacts = state.get("artifact_status")
    if artifacts is None:
        artifacts = DurableSessionRecorder._initial_artifact_status()
    artifacts = {key: dict(value) for key, value in artifacts.items()}
    try:
        DurableSessionRecorder._validate_artifact_status(artifacts)
    except SessionPersistenceError:
        return False

    entry = artifacts["mt"]
    ours = entry.get("status") == "deferred" and ADMITTED_MT_DEFERRAL_MARKER in str(
        entry.get("detail") or ""
    )
    asr_entry = artifacts["asr"]
    asr_ours = asr_entry.get(
        "status"
    ) == "deferred" and PENDING_ASR_DEFERRAL_MARKER in str(
        asr_entry.get("detail") or ""
    )
    changed = False
    if _shed_audio_recovered(
        directory, state, outstanding, expected_session_id=expected_session_id,
        completion_session=completion_session,
    ):
        # Only the label changes: shed_ranges and processing_faults keep the history.
        state["transcript_incomplete"] = False
        changed = True
    capture_review = _capture_review_count(state)
    review_required = outstanding["review_required_count"] + capture_review
    total = outstanding["total"] + capture_review
    completeness = total == 0
    incomplete_counts = {
        "pending_final_jobs": outstanding["pending_final_count"],
        "admitted_mt_jobs": outstanding["pending_mt_count"],
        "open_capture_intervals": outstanding["open_capture_interval_count"],
        "review_required": review_required,
        "total": total,
    }
    if state.get("record_complete") is not completeness:
        state["record_complete"] = completeness
        changed = True
    if state.get("record_incomplete_counts") != incomplete_counts:
        state["record_incomplete_counts"] = incomplete_counts
        changed = True
    outstanding_summary = {
        "pending_final_jobs": outstanding["pending_final_count"],
        "admitted_mt_jobs": outstanding["pending_mt_count"],
        "open_capture_intervals": outstanding["open_capture_interval_count"],
        "review_required": review_required,
        "job_ids": [str(row.get("job_id")) for row in outstanding["pending_mt"][:20]],
    }
    if state.get("outstanding_work") != outstanding_summary:
        state["outstanding_work"] = outstanding_summary
        changed = True
    if outstanding["retryable_total"]:
        if post_jobs.get("finalize") != "deferred":
            post_jobs["finalize"] = "deferred"
            changed = True
        if unresolved_mt:
            detail = _admitted_mt_detail(unresolved_mt)
            if entry.get("status") != "deferred" or entry.get("detail") != detail:
                entry["status"] = "deferred"
                entry["detail"] = detail
                changed = True
        pending_asr = outstanding["pending_final_count"]
        if pending_asr:
            detail = (
                f"{pending_asr} authoritative decode(s) remain in "
                f"{PENDING_ASR_DEFERRAL_MARKER}"
            )
            if (
                asr_entry.get("status") != "deferred"
                or asr_entry.get("detail") != detail
            ):
                asr_entry["status"] = "deferred"
                asr_entry["detail"] = detail
                changed = True
    elif ours or asr_ours:
        # Everything this mechanism was waiting for has been delivered. Hand
        # the verdict back to the counters that own it.
        missing = max(0, entry["expected"] - entry["completed"])
        if missing:
            entry["status"] = "deferred"
            entry["detail"] = (
                f"{missing} of {entry['expected']} authoritative utterances "
                f"require recovery"
            )
        else:
            entry["status"] = "complete"
            entry.pop("detail", None)
            # 2026-08-23: the journals are fully drained (e.g. a manual
            # `post_job_runner.py finalize` run), so a finalize deferral has
            # nothing left to do. Leaving it "deferred" kept summary/minutes/
            # diarization dependency-blocked in the scheduler forever after
            # an out-of-band recovery.
            if post_jobs.get("finalize") == "deferred":
                post_jobs["finalize"] = "complete"
        changed = True
        if asr_ours:
            asr_missing = max(
                0,
                int(asr_entry.get("expected", 0)) - int(asr_entry.get("completed", 0)),
            )
            if asr_missing:
                asr_entry["status"] = "deferred"
                asr_entry["detail"] = (
                    f"{asr_missing} authoritative decode(s) require recovery"
                )
            else:
                asr_entry["status"] = "complete"
                asr_entry.pop("detail", None)
    prior_review = next(
        (
            row
            for row in state.get("recoverable_work", [])
            if row.get("kind") == "untranscribed_audio_review"
        ),
        None,
    )
    if outstanding["review_required_count"] != int(
        (prior_review or {}).get("count", 0) or 0
    ):
        changed = True
    if capture_review and state.get("lifecycle_state") == "complete":
        changed = True
    if not changed:
        return False

    existing_extra = [
        row
        for row in state.get("recoverable_work", [])
        if row.get("artifact") not in DurableSessionRecorder.RECOVERABLE_ARTIFACTS
        and row.get("kind") != "untranscribed_audio_review"
    ]
    if outstanding["review_required_count"]:
        existing_extra.append(
            {
                "artifact": "asr_review",
                "kind": "untranscribed_audio_review",
                "count": outstanding["review_required_count"],
                "detail": (
                    f"{outstanding['review_required_count']} exact audio range(s) "
                    "completed offline processing without authoritative text and "
                    "require review"
                ),
            }
        )
    state["post_jobs"] = post_jobs
    state["artifact_status"] = artifacts
    state["recoverable_work"] = DurableSessionRecorder._recoverable_work(
        artifacts, existing_extra
    )
    if state.get("lifecycle_state") != "failed":
        state["lifecycle_state"] = (
            "complete_degraded" if state["recoverable_work"] or capture_review else "complete"
        )
    state["updated_at"] = _datetime.datetime.now(_datetime.timezone.utc).isoformat()
    temporary = state_path + ".tmp"
    _private_temporary(temporary)
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    _replace_file(temporary, state_path)
    print(
        f"[recorder] reconciled {os.path.basename(directory)}: "
        f"{outstanding['pending_final_count']} pending ASR job(s), "
        f"{unresolved_mt} admitted MT job(s) outstanding -> "
        f"{state['lifecycle_state']}",
        flush=True,
    )
    return True


def _write_recovery_session_state(
    state_path: str,
    directory: str,
    state: dict,
    *,
    directory_identity: tuple[int, int] | None = None,
    directory_descriptor: int | None = None,
) -> None:
    """Atomically publish recovery authority inside one anchored directory.

    ``recover_durable_sessions`` is willing to inspect only a real session
    directory.  Re-opening ``directory/session.json.tmp`` by pathname after
    that decision would lose the boundary if the directory name were swapped
    for a symlink.  Keep the directory descriptor open for the whole publish
    and use descriptor-relative child operations wherever the platform offers
    them.  The Windows fallback holds a non-share-delete directory handle, so
    its pathname cannot be replaced during the transaction.
    """
    expected_state_path = os.path.join(directory, "session.json")
    if os.path.abspath(state_path) != os.path.abspath(expected_state_path):
        raise SessionPersistenceError(
            "startup recovery state path escaped the session directory"
        )

    try:
        rendered = (
            json.dumps(
                state,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        )
        payload = rendered.encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise SessionPersistenceError(
            "startup recovery state is not valid JSON"
        ) from exc
    if len(payload) > _MAX_RECOVERY_SESSION_STATE_BYTES:
        raise SessionPersistenceError("startup recovery state exceeds its byte bound")

    descriptor, identity, anchored_children = (
        _duplicate_recovery_directory(
            directory_descriptor,
            expected_identity=directory_identity,
        )
        if directory_descriptor is not None
        else _open_recovery_directory(directory, expected_identity=directory_identity)
    )
    temporary_name = f".session.json.recover-{uuid.uuid4().hex}.tmp"
    temporary_path = os.path.join(directory, temporary_name)
    temporary_fd = -1
    published = False
    try:
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        temporary_fd = (
            os.open(temporary_name, flags, 0o600, dir_fd=descriptor)
            if anchored_children
            else _create_temporary(temporary_path, flags)
        )
        view = memoryview(payload)
        offset = 0
        while offset < len(view):
            written = os.write(temporary_fd, view[offset:])
            if written <= 0:
                raise SessionPersistenceError(
                    "startup recovery state write made no progress"
                )
            offset += written
        os.fsync(temporary_fd)
        if anchored_children:
            os.replace(
                temporary_name,
                "session.json",
                src_dir_fd=descriptor,
                dst_dir_fd=descriptor,
            )
        else:  # pragma: no cover - native Windows path is handle-guarded
            _assert_recovery_directory_descriptor(descriptor, identity)
            _replace_file(temporary_path, state_path)
        if os.name == "nt":  # pragma: no cover - exercised on Windows CI
            # ``os.fsync`` cannot portably flush a Win32 directory handle.
            # authoritative_result owns the native NtFlushBuffersFileEx path.
            import authoritative_result

            authoritative_result._fsync_directory(Path(directory))
        else:
            os.fsync(descriptor)
        _assert_recovery_directory_descriptor(descriptor, identity)
        if directory_descriptor is None:
            _assert_recovery_directory(directory, identity)
        published = True
    finally:
        if temporary_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(temporary_fd)
        if not published:
            try:
                if anchored_children:
                    os.unlink(temporary_name, dir_fd=descriptor)
                else:
                    os.unlink(temporary_path)
            except OSError:
                pass
        os.close(descriptor)


_RECOVERY_ANNOTATIONS_FILE = "recovery_transcripts.json"
_MAX_RECOVERY_ANNOTATION_BYTES = 1024 * 1024
_RECOVERY_ANNOTATION_KEY = re.compile(r"(?:mic|system)-(?:0|[1-9][0-9]{0,8})-[1-9][0-9]{0,8}")
_RECOVERY_ANNOTATION_DIGEST = re.compile(r"[0-9a-f]{64}")


def _recovery_annotation_draft(draft: dict) -> dict:
    fields = {"rangeKey", "audioSha256", "text"}
    if type(draft) is not dict or draft.keys() not in (fields, fields | {"review"}):
        raise ValueError
    key, digest, text = draft["rangeKey"], draft["audioSha256"], draft["text"]
    if (not isinstance(key, str) or not _RECOVERY_ANNOTATION_KEY.fullmatch(key)
            or not isinstance(digest, str) or not _RECOVERY_ANNOTATION_DIGEST.fullmatch(digest)
            or not isinstance(text, str)):
        raise ValueError
    if "review" in draft:
        review = draft["review"]
        if not isinstance(review, str) or review not in ("no_speech", "unintelligible") or text != "":
            raise ValueError
        return {"rangeKey": key, "audioSha256": digest, "text": "", "review": review}
    if not 0 < len(text.strip().encode("utf-8")) <= 4096:
        raise ValueError
    return {"rangeKey": key, "audioSha256": digest, "text": text.strip()}


def save_recovery_transcript(directory: str, session_id: str, draft: dict) -> dict:
    """Store a local note for one exact unresolved recording range."""
    try:
        draft = _recovery_annotation_draft(draft)
        supplied = Path(directory)
        if supplied.name != session_id or str(uuid.UUID(session_id)) != session_id:
            raise ValueError
        session = supplied.parent.resolve(strict=True) / session_id
        fs = os
        if os.name == "nt":
            import windows_capture_os as fs

        flags = fs.O_RDONLY | fs.O_DIRECTORY | fs.O_NOFOLLOW | fs.O_CLOEXEC
        with session_lifecycle.artifact_producer(session_id), session_lifecycle.exclusive_operation(
            session_id, "recovery-transcripts"
        ):
            root = fs.open(session.parent, flags)
            try:
                anchor = fs.open(session_id, flags, dir_fd=root)
                try:
                    _save_recovery_annotation_at(fs, anchor, session, session_id, draft)
                finally:
                    fs.close(anchor)
            finally:
                fs.close(root)
        return draft
    except (RuntimeError, OSError, ValueError, TypeError, KeyError, AttributeError):
        raise SessionPersistenceError("could not save recovery transcript") from None


def _save_recovery_annotation_at(fs, anchor: int, session: Path, session_id: str, draft: dict) -> None:
    from authoritative_result import _fsync_directory
    from capture_durability import _write_all

    identity = _recovery_directory_identity(fs.fstat(anchor))
    file_identity = DurableSessionRecorder._recovery_identity
    flags = fs.O_RDONLY | fs.O_CLOEXEC | fs.O_NOFOLLOW | fs.O_NONBLOCK | getattr(fs, "O_BINARY", 0)

    def unchanged() -> None:
        _assert_recovery_directory(str(session), identity)

    def read_file(name, limit, *, missing=False, offset=0, length=None, header=b"", size=None):
        try:
            descriptor = fs.open(name, flags, dir_fd=anchor)
        except FileNotFoundError:
            if missing:
                return None
            raise
        with os.fdopen(descriptor, "rb") as stream:
            before = fs.fstat(stream.fileno())
            if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                    or not 0 < before.st_size <= limit or (size is not None and before.st_size != size)
                    or (name == _RECOVERY_ANNOTATIONS_FILE and before.st_mode & 0o077)):
                raise ValueError
            if name == _RECOVERY_ANNOTATIONS_FILE and os.name == "nt":
                from windows_session_output import require_private
                require_private(stream.fileno())
            if stream.read(len(header)) != header:
                raise ValueError
            stream.seek(offset)
            expected = before.st_size if length is None else length
            payload = stream.read(expected)
            after = fs.fstat(stream.fileno())
            named = fs.stat(name, dir_fd=anchor, follow_symlinks=False)
            if len(payload) != expected or file_identity(before) != file_identity(after) or (
                file_identity(before) != file_identity(named)
            ):
                raise ValueError
        return payload

    manifest = read_file("session.json", 1024 * 1024)
    state = json.loads(manifest.decode("utf-8"))
    if (state["session_id"] != session_id or state["capture_authority_backend"] != "sqlite_hwm_v1"
            or state["lifecycle_state"] != "complete_degraded"):
        raise ValueError
    count = state["record_incomplete_counts"]["review_required"]
    if type(count) is not int or count <= 0:
        raise ValueError

    events = read_file("events.jsonl", 16 * 1024 * 1024)
    lines = events.split(b"\n")
    if len(lines) > 100_001:
        raise ValueError
    found = []
    max_samples = 8 * 3600 * 16_000
    terminal_count = 0
    for line in filter(None, lines):
        event = json.loads(line.decode("utf-8"))
        if type(event) is not dict:
            raise ValueError
        if (event.get("event") != "pending_final_terminal"
                or event.get("disposition") != "untranscribed_audio"):
            continue
        terminal_count += 1
        channel = event["channel"]
        start, end = event["audio_start_sample"], event["audio_end_sample"]
        digest = event["audio_sha256"]
        if channel not in ("mic", "system"):
            raise ValueError
        samples = state["channel_sample_counts"][channel]
        if (event["session_id"] != session_id
                or any(type(value) is not int for value in (start, end, samples))
                or not 0 <= start < end <= min(samples, max_samples)
                or not isinstance(digest, str) or not _RECOVERY_ANNOTATION_DIGEST.fullmatch(digest)):
            raise ValueError
        if draft["rangeKey"] == f"{channel}-{start}-{end}":
            found.append((channel, start, end, samples, digest))
    if terminal_count != count or len(found) != 1:
        raise ValueError
    channel, start, end, samples, digest = found[0]
    if digest != draft["audioSha256"] or end - start > 30 * 16_000 or samples > max_samples:
        raise ValueError

    byte_count, length = samples * 2, (end - start) * 2
    pcm = read_file(f"{channel}.pcm", byte_count, missing=True, offset=start * 2,
                    length=length, size=byte_count)
    if pcm is None:
        header = (b"RIFF" + (byte_count + 36).to_bytes(4, "little")
                  + b"WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\x00\x7d\0\0\x02\0\x10\0data"
                  + byte_count.to_bytes(4, "little"))
        size = byte_count + len(header)
        pcm = read_file(f"{channel}.wav", size, offset=start * 2 + len(header),
                        length=length, header=header, size=size)
    if hashlib.sha256(pcm).hexdigest() != digest:
        raise ValueError

    earlier = read_file(_RECOVERY_ANNOTATIONS_FILE, _MAX_RECOVERY_ANNOTATION_BYTES, missing=True)
    rows = json.loads(earlier.decode("utf-8")) if earlier is not None else {}
    if type(rows) is dict and "version" in rows:
        if rows.keys() != {"version", "reviews"} or type(rows["version"]) is not int or rows["version"] != 2:
            raise ValueError
        rows = rows["reviews"]
    if type(rows) is not dict or any(_recovery_annotation_draft(row)["rangeKey"] != key
                                     for key, row in rows.items()):
        raise ValueError
    rows[draft["rangeKey"]] = draft
    # Keep text-only archives compatible. Older writers must refuse verdicts.
    archive = {"version": 2, "reviews": rows} if any("review" in row for row in rows.values()) else rows
    payload = json.dumps(archive, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(payload) > _MAX_RECOVERY_ANNOTATION_BYTES:
        raise ValueError

    # This temporary is exclusively created with an owner-only ACL on Windows.
    temporary = f".recovery_transcripts.{uuid.uuid4().hex}.tmp"
    temporary_flags = fs.O_WRONLY | fs.O_CREAT | fs.O_EXCL | fs.O_NOFOLLOW | fs.O_CLOEXEC
    if os.name == "nt":
        descriptor = _create_temporary(str(session / temporary), temporary_flags)
    else:
        descriptor = fs.open(temporary, temporary_flags, 0o600, dir_fd=anchor)
    own_temporary = None
    try:
        own_temporary = _recovery_directory_identity(fs.fstat(descriptor))
        _write_all(descriptor, payload)
        os.fsync(descriptor)
        staged = fs.fstat(descriptor)
        if (not stat.S_ISREG(staged.st_mode) or staged.st_mode & 0o077
                or staged.st_nlink != 1 or staged.st_size != len(payload)):
            raise ValueError
        if os.name == "nt":
            from windows_session_output import require_private
            require_private(descriptor)
        if (read_file("session.json", 1024 * 1024) != manifest
                or read_file("events.jsonl", 16 * 1024 * 1024) != events
                or read_file(_RECOVERY_ANNOTATIONS_FILE, _MAX_RECOVERY_ANNOTATION_BYTES, missing=True) != earlier):
            raise ValueError
        unchanged()
        # Windows directory entries can retain old sizes and timestamps until
        # the writer closes. Check size above on the writer and identity here.
        named = fs.stat(temporary, dir_fd=anchor, follow_symlinks=False)
        if (not stat.S_ISREG(named.st_mode) or named.st_nlink != 1
                or getattr(named, "st_reparse_tag", 0)
                or _recovery_directory_identity(named) != own_temporary):
            raise ValueError
        fs.replace(temporary, _RECOVERY_ANNOTATIONS_FILE, src_dir_fd=anchor, dst_dir_fd=anchor)
        if os.name == "nt":
            _fsync_directory(session)
        else:
            os.fsync(anchor)
        unchanged()
    finally:
        os.close(descriptor)
        with contextlib.suppress(FileNotFoundError):
            current = fs.stat(temporary, dir_fd=anchor, follow_symlinks=False)
            if own_temporary == _recovery_directory_identity(current):
                fs.unlink(temporary, dir_fd=anchor)
    if read_file(_RECOVERY_ANNOTATIONS_FILE, _MAX_RECOVERY_ANNOTATION_BYTES) != payload:
        raise ValueError
    unchanged()


def _open_legacy_recovery_input(directory_descriptor, directory_identity,
                                session_id, name):
    """Return one bounded text snapshot through the retained legacy root."""
    if name not in {"utterances.jsonl", "name_observations.jsonl"}:
        raise SessionPersistenceError("legacy recovery input leaf refused")
    descriptor, identity, anchored = _duplicate_recovery_directory(
        directory_descriptor, expected_identity=directory_identity)
    source = -1
    primary = None
    try:
        if not anchored:
            raise SessionPersistenceError("legacy relative input unavailable")
        def fence():
            _assert_recovery_directory_descriptor(descriptor, identity)
            root = os.fstat(descriptor)
            if root.st_uid != os.getuid() or root.st_mode & 0o077:
                raise SessionPersistenceError("legacy recovery private root required")
            with os.scandir(descriptor) as entries:
                for count, entry in enumerate(entries, 1):
                    if (count > 20000 or entry.name in {"session.json", ".session-output-budget.lock"}
                            or entry.name.startswith("capture-sparse-v3")):
                        raise SessionPersistenceError("legacy recovery authority absence refused")
            if session_lifecycle.is_blocked_or_tombstoned(session_id):
                raise SessionPersistenceError("legacy recovery input cancelled")
        fence()
        def snapshot(value):
            if (not stat.S_ISREG(value.st_mode) or value.st_nlink != 1
                    or value.st_uid != os.getuid() or value.st_mode & 0o022
                    or not 0 <= value.st_size <= _MAX_RECOVERY_JOURNAL_BYTES):
                raise SessionPersistenceError("legacy recovery input private regular leaf required")
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns,
                    value.st_ctime_ns, value.st_mode, value.st_uid, value.st_nlink)
        try:
            before = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError:
            # Only an initially absent optional input may become an empty view.
            fence()
            try:
                os.stat(name, dir_fd=descriptor, follow_symlinks=False)
            except FileNotFoundError:
                return io.StringIO("")
            raise SessionPersistenceError("legacy recovery missing input appeared")
        expected = snapshot(before)
        source = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
                         | os.O_NONBLOCK, dir_fd=descriptor)
        if snapshot(os.fstat(source)) != expected:
            raise SessionPersistenceError("legacy recovery input named identity changed")
        raw = bytearray()
        while len(raw) < expected[2]:
            fence()
            block = os.read(source, min(65536, expected[2] - len(raw)))
            if not block:
                raise SessionPersistenceError("legacy recovery input short read")
            raw.extend(block)
        if (os.read(source, 1) or snapshot(os.fstat(source)) != expected
                or snapshot(os.stat(name, dir_fd=descriptor, follow_symlinks=False)) != expected):
            raise SessionPersistenceError("legacy recovery input changed during read")
        fence()
        return io.StringIO(raw.decode("utf-8"), newline="")
    except BaseException as error:
        primary = error
        raise
    finally:
        cleanup_errors = []
        if source >= 0:
            try:
                os.close(source)
            except BaseException as error:
                cleanup_errors.append(error)
        try:
            os.close(descriptor)
        except BaseException as error:
            cleanup_errors.append(error)
        if cleanup_errors:
            if primary is not None:
                primary.add_note("Legacy input cleanup failed: " + ", ".join(type(error).__name__ for error in cleanup_errors))
            else:
                raise cleanup_errors[0]


def _write_legacy_recovery_output(directory_descriptor, directory_identity,
                                  session_id, name, payload):
    """Publish three optional legacy projections through retained authority."""
    if (name not in {"diarization.txt", "transcript.txt", "utterances.jsonl"}
            or type(payload) is not bytes
            or len(payload) > _MAX_RECOVERY_JOURNAL_BYTES):
        raise SessionPersistenceError("legacy recovery output identity/size refused")
    descriptor, identity, anchored = _duplicate_recovery_directory(
        directory_descriptor, expected_identity=directory_identity)
    temporary = None
    output = -1
    temporary_identity = None
    primary = None

    def fence():
        _assert_recovery_directory_descriptor(descriptor, identity)
        directory = os.fstat(descriptor)
        if directory.st_uid != os.getuid() or directory.st_mode & 0o077:
            raise SessionPersistenceError("legacy recovery private root required")
        if session_lifecycle.is_blocked_or_tombstoned(session_id):
            raise SessionPersistenceError("legacy recovery publication cancelled")
        with os.scandir(descriptor) as entries:
            for count, entry in enumerate(entries, 1):
                if (count > 20000 or entry.name in {"session.json", ".session-output-budget.lock"}
                        or entry.name.startswith("capture-sparse-v3")):
                    raise SessionPersistenceError("legacy recovery authority absence refused")
        _assert_recovery_directory_descriptor(descriptor, identity)

    def leaf_snapshot(leaf):
        try:
            value = os.stat(leaf, dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return None
        # A 0700 root makes historical 0644 projections private. Never accept
        # a writable peer, symlink, hardlink, foreign owner or unbounded leaf.
        if (not stat.S_ISREG(value.st_mode) or value.st_nlink != 1
                or value.st_uid != os.getuid() or value.st_mode & 0o022
                or not 0 <= value.st_size <= _MAX_RECOVERY_JOURNAL_BYTES):
            raise SessionPersistenceError("legacy recovery output leaf refused")
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns,
                value.st_ctime_ns, value.st_mode, value.st_uid, value.st_nlink)

    try:
        if not anchored:
            raise SessionPersistenceError("legacy relative output publication unavailable")
        fence()
        before = leaf_snapshot(name)
        temporary = f".{name}.recover-{uuid.uuid4().hex}.tmp"
        output = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                         | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600, dir_fd=descriptor)
        created = os.fstat(output)
        temporary_identity = (created.st_dev, created.st_ino)
        named = leaf_snapshot(temporary)
        if (created.st_nlink != 1 or named is None
                or named[:2] != temporary_identity or named[5] & 0o077):
            raise SessionPersistenceError("legacy recovery temporary named identity changed")
        position = 0
        view = memoryview(payload)
        while position < len(view):
            fence()
            count = os.write(output, view[position:position + 65536])
            if count <= 0:
                raise SessionPersistenceError("legacy recovery output write made no progress")
            position += count
        os.fsync(output)
        fence()
        opened = os.fstat(output)
        fresh = leaf_snapshot(temporary)
        if (fresh is None or fresh[:2] != temporary_identity
                or fresh[:2] != (opened.st_dev, opened.st_ino)
                or fresh[2] != len(payload) or fresh[5] & 0o077
                or leaf_snapshot(name) != before):
            raise SessionPersistenceError("legacy recovery output named identity changed")
        os.replace(temporary, name, src_dir_fd=descriptor, dst_dir_fd=descriptor)
        os.fsync(descriptor)
        fence()
        published = leaf_snapshot(name)
        opened = os.fstat(output)
        if (published is None or published[:4] != fresh[:4]
                or published[5:] != fresh[5:]
                or published[4] != opened.st_ctime_ns):
            raise SessionPersistenceError("legacy recovery published leaf changed")
    except BaseException as error:
        primary = error
        raise
    finally:
        cleanup_errors = []
        if output >= 0:
            try:
                os.close(output)
            except BaseException as error:
                cleanup_errors.append(error)
        # Retire only this helper's own temporary inode, never a swapped peer.
        if temporary_identity is not None:
            try:
                current = os.stat(temporary, dir_fd=descriptor, follow_symlinks=False)
                if (current.st_dev, current.st_ino) == temporary_identity:
                    os.unlink(temporary, dir_fd=descriptor)
            except FileNotFoundError:
                pass
            except BaseException as error:
                cleanup_errors.append(error)
        try:
            os.close(descriptor)
        except BaseException as error:
            cleanup_errors.append(error)
        if cleanup_errors:
            if primary is not None:
                primary.add_note("Legacy output cleanup failed: " + ", ".join(type(error).__name__ for error in cleanup_errors))
            else:
                raise cleanup_errors[0]


_MAX_RECOVERY_SESSION_STATE_BYTES = 16 * 1024 * 1024
_MAX_RECOVERY_JOURNAL_BYTES = 64 * 1024 * 1024


class _RecoveryDirectoryIdentityError(SessionPersistenceError):
    """The pathname stopped naming the real directory recovery admitted."""


def _recovery_directory_identity(metadata: os.stat_result) -> tuple[int, int]:
    return int(metadata.st_dev), int(metadata.st_ino)


def _validate_recovery_directory_metadata(
    metadata: os.stat_result,
    *,
    label: str,
) -> None:
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or int(getattr(metadata, "st_reparse_tag", 0) or 0) != 0
    ):
        raise _RecoveryDirectoryIdentityError(
            f"startup recovery {label} is not a real directory"
        )


def _assert_recovery_directory(
    directory: str,
    expected_identity: tuple[int, int],
) -> None:
    try:
        metadata = os.lstat(directory)
    except OSError as exc:
        raise _RecoveryDirectoryIdentityError(
            "startup recovery session directory disappeared"
        ) from exc
    _validate_recovery_directory_metadata(metadata, label="session")
    if _recovery_directory_identity(metadata) != expected_identity:
        raise _RecoveryDirectoryIdentityError(
            "startup recovery session directory identity changed"
        )


def _assert_recovery_directory_descriptor(
    descriptor: int,
    expected_identity: tuple[int, int],
) -> None:
    try:
        metadata = os.fstat(descriptor)
    except OSError as exc:
        raise _RecoveryDirectoryIdentityError(
            "startup recovery directory anchor disappeared"
        ) from exc
    _validate_recovery_directory_metadata(metadata, label="anchor")
    if _recovery_directory_identity(metadata) != expected_identity:
        raise _RecoveryDirectoryIdentityError(
            "startup recovery directory anchor identity changed"
        )


def _recovery_listdir(descriptor: int) -> list[str]:
    if os.name == "nt":
        from windows_session_output import directory_path

        return os.listdir(directory_path(descriptor))
    return os.listdir(descriptor)


def _recovery_child_entry_exists(
    directory_descriptor: int,
    directory_identity: tuple[int, int],
    name: str,
) -> bool:
    """Test a child name only through the admitted directory descriptor.

    Existing capture authority is security-sensitive dispatch input: a
    pathname replacement must not hide a ledger or inject an HWM after the
    child directory was anchored.  Any entry type counts as present here;
    the authority-specific opener performs the stricter regular-file checks.
    """

    _assert_recovery_directory_descriptor(
        directory_descriptor, directory_identity
    )
    if os.name != "nt" and os.stat not in os.supports_dir_fd:
        raise _RecoveryDirectoryIdentityError(
            "startup recovery descriptor-relative authority probe is unavailable"
        )
    try:
        if os.name == "nt":  # the anchor handle pins the pathname
            from windows_session_output import directory_path

            os.lstat(os.path.join(directory_path(directory_descriptor), name))
        else:
            os.stat(
                name,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
    except FileNotFoundError:
        present = False
    except OSError as exc:
        raise _RecoveryDirectoryIdentityError(
            "startup recovery capture authority entry is unavailable"
        ) from exc
    else:
        present = True
    _assert_recovery_directory_descriptor(
        directory_descriptor, directory_identity
    )
    return present


def _duplicate_recovery_directory(
    descriptor: int,
    *,
    expected_identity: tuple[int, int] | None = None,
) -> tuple[int, tuple[int, int], bool]:
    duplicate = os.dup(descriptor)
    try:
        metadata = os.fstat(duplicate)
        _validate_recovery_directory_metadata(metadata, label="anchor")
        identity = _recovery_directory_identity(metadata)
        if expected_identity is not None and identity != expected_identity:
            raise _RecoveryDirectoryIdentityError(
                "startup recovery directory anchor identity changed"
            )
        return duplicate, identity, os.open in os.supports_dir_fd
    except BaseException:
        os.close(duplicate)
        raise


def _open_recovery_child_directory(
    base: str,
    base_descriptor: int,
    base_identity: tuple[int, int],
    name: str,
    *,
    expected_identity: tuple[int, int] | None = None,
) -> tuple[int, tuple[int, int], bool]:
    """Open one child through the retained sessions-root authority."""
    _assert_recovery_directory_descriptor(base_descriptor, base_identity)
    _assert_recovery_directory(base, base_identity)
    if os.open not in os.supports_dir_fd:
        if os.name != "nt":
            raise _RecoveryDirectoryIdentityError(
                "startup recovery relative child open is unavailable"
            )
        # The root descriptor is a CreateFileW handle opened without
        # FILE_SHARE_DELETE, so the pathname cannot be replaced while this
        # fallback opens the child. The child receives the same guard.
        opened = _open_recovery_directory(
            os.path.join(base, name), expected_identity=expected_identity
        )
        _assert_recovery_directory_descriptor(base_descriptor, base_identity)
        _assert_recovery_directory(base, base_identity)
        return opened

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_DIRECTORY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    descriptor = -1
    try:
        descriptor = os.open(name, flags, dir_fd=base_descriptor)
        metadata = os.fstat(descriptor)
        _validate_recovery_directory_metadata(metadata, label="session")
        identity = _recovery_directory_identity(metadata)
        if expected_identity is not None and identity != expected_identity:
            raise _RecoveryDirectoryIdentityError(
                "startup recovery session directory identity changed"
            )
        entry_metadata = os.stat(name, dir_fd=base_descriptor, follow_symlinks=False)
        _validate_recovery_directory_metadata(entry_metadata, label="session")
        if _recovery_directory_identity(entry_metadata) != identity:
            raise _RecoveryDirectoryIdentityError(
                "startup recovery session changed while it was anchored"
            )
        _assert_recovery_directory_descriptor(base_descriptor, base_identity)
        _assert_recovery_directory(base, base_identity)
        return descriptor, identity, True
    except BaseException:
        if descriptor >= 0:
            with contextlib.suppress(OSError):
                os.close(descriptor)
        raise


def _assert_recovery_child_directory_entry(
    base: str,
    base_descriptor: int,
    base_identity: tuple[int, int],
    name: str,
    directory_descriptor: int,
    directory_identity: tuple[int, int],
    *,
    anchored_children: bool,
) -> None:
    """Verify the root entry still names the anchored child after a worker."""
    _assert_recovery_directory_descriptor(base_descriptor, base_identity)
    if not anchored_children:
        _assert_recovery_directory(os.path.join(base, name), directory_identity)
        return
    try:
        metadata = os.stat(name, dir_fd=base_descriptor, follow_symlinks=False)
    except FileNotFoundError as exc:
        # The sole intentional removal is a canonical UUID directory created
        # before its first state publication. It is removed relative to this
        # same root descriptor and is still empty through the held child fd.
        if os.listdir in os.supports_fd and not os.listdir(directory_descriptor):
            return
        raise _RecoveryDirectoryIdentityError(
            "startup recovery session entry disappeared"
        ) from exc
    except OSError as exc:
        raise _RecoveryDirectoryIdentityError(
            "startup recovery session entry is unavailable"
        ) from exc
    _validate_recovery_directory_metadata(metadata, label="session")
    if _recovery_directory_identity(metadata) != directory_identity:
        raise _RecoveryDirectoryIdentityError(
            "startup recovery session entry identity changed"
        )


def _descriptor_recovery_path(
    descriptor: int,
    expected_identity: tuple[int, int],
) -> str:
    """Return a path whose traversal starts at an already-open directory."""
    _assert_recovery_directory_descriptor(descriptor, expected_identity)
    candidates = (
        os.path.join("/dev/fd", str(descriptor)),
        os.path.join("/proc/self/fd", str(descriptor)),
        os.path.join("/.vol", str(expected_identity[0]), str(expected_identity[1])),
    )
    for candidate in candidates:
        probe = -1
        try:
            # Opening ``candidate/.`` is intentional. macOS exposes directory
            # descriptors through fdescfs, but those nodes are not traversable;
            # a bare stat can therefore look directory-like while
            # ``candidate/child`` fails. Linux procfs descriptors and macOS's
            # volume-id/inode namespace do support traversal. Prove the exact
            # operation legacy workers need, and prove it still names this fd.
            flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            flags |= getattr(os, "O_DIRECTORY", 0)
            probe = os.open(os.path.join(candidate, "."), flags)
            metadata = os.fstat(probe)
        except OSError:
            continue
        finally:
            if probe >= 0:
                os.close(probe)
        if stat.S_ISDIR(metadata.st_mode) and (
            _recovery_directory_identity(metadata) == expected_identity
        ):
            return os.path.join(candidate, ".")
    raise _RecoveryDirectoryIdentityError(
        "startup recovery descriptor-backed worker path is unavailable"
    )


def _is_descriptor_recovery_path(directory: str) -> bool:
    """Whether a path is rooted at a retained POSIX directory identity."""
    normalized = os.path.normpath(os.path.abspath(directory))
    for parent in ("/dev/fd", "/proc/self/fd"):
        prefix = parent + os.sep
        if not normalized.startswith(prefix):
            continue
        descriptor = normalized[len(prefix) :].split(os.sep, 1)[0]
        if descriptor.isdigit():
            return True
    volume_prefix = "/.vol" + os.sep
    if normalized.startswith(volume_prefix):
        components = normalized[len(volume_prefix) :].split(os.sep)
        if len(components) >= 2 and all(
            component.isdigit() for component in components[:2]
        ):
            return True
    return False


@contextlib.contextmanager
def _anchored_recovery_session(
    base: str,
    base_descriptor: int,
    base_identity: tuple[int, int],
    name: str,
    *,
    expected_identity: tuple[int, int] | None = None,
):
    descriptor, identity, anchored_children = _open_recovery_child_directory(
        base,
        base_descriptor,
        base_identity,
        name,
        expected_identity=expected_identity,
    )
    try:
        if anchored_children:
            try:
                worker_directory = _descriptor_recovery_path(descriptor, identity)
            except _RecoveryDirectoryIdentityError:
                # A POSIX host without either a traversable fd namespace or a
                # stable volume-id/inode namespace cannot safely run legacy
                # pathname workers. Yield no worker path and let the caller fail
                # closed after descriptor-relative state inspection.
                worker_directory = None
        else:
            # Windows holds both root and child with non-share-delete handles;
            # those handles prevent the pathname replacement POSIX permits.
            worker_directory = os.path.join(base, name)
        yield worker_directory, descriptor, identity, anchored_children
    finally:
        try:
            _assert_recovery_directory_descriptor(descriptor, identity)
            _assert_recovery_child_directory_entry(
                base,
                base_descriptor,
                base_identity,
                name,
                descriptor,
                identity,
                anchored_children=anchored_children,
            )
        finally:
            os.close(descriptor)
            _assert_recovery_directory_descriptor(base_descriptor, base_identity)
            _assert_recovery_directory(base, base_identity)


def _open_recovery_directory(
    directory: str,
    *,
    expected_identity: tuple[int, int] | None = None,
) -> tuple[int, tuple[int, int], bool]:
    """Open one real directory without following its final path component."""
    try:
        pathname_metadata = os.lstat(directory)
        _validate_recovery_directory_metadata(pathname_metadata, label="session")
        pathname_identity = _recovery_directory_identity(pathname_metadata)
        if expected_identity is not None and pathname_identity != expected_identity:
            raise _RecoveryDirectoryIdentityError(
                "startup recovery session directory identity changed"
            )
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_DIRECTORY", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(directory, flags)
            anchored_children = os.open in os.supports_dir_fd
        except OSError:
            if os.name != "nt":
                raise
            # CreateFileW without FILE_SHARE_DELETE pins the directory name on
            # Windows.  Import lazily to avoid the module-composition cycle.
            import authoritative_result

            descriptor = authoritative_result._open_windows_directory_descriptor(
                Path(directory)
            )
            anchored_children = False
        opened_metadata = os.fstat(descriptor)
        _validate_recovery_directory_metadata(opened_metadata, label="anchor")
        opened_identity = _recovery_directory_identity(opened_metadata)
        if opened_identity != pathname_identity:
            raise _RecoveryDirectoryIdentityError(
                "startup recovery session changed while it was anchored"
            )
        _assert_recovery_directory(directory, opened_identity)
        return descriptor, opened_identity, anchored_children
    except BaseException:
        if "descriptor" in locals():
            with contextlib.suppress(OSError):
                os.close(descriptor)
        raise


def _refuse_framed_windows_recovery_state(
    directory: str, identity: tuple[int, int]
) -> None:
    if os.name != "nt":
        return
    from windows_session_output import ORDINARY_STATE_JOURNAL

    _assert_recovery_directory(directory, identity)
    try:
        os.lstat(os.path.join(directory, ORDINARY_STATE_JOURNAL))
    except FileNotFoundError:
        _assert_recovery_directory(directory, identity)
        return
    raise SessionPersistenceError(
        "ordinary state frames require a shared journal transaction"
    )


def _require_private_recovery_permissions(descriptor: int, mode: int) -> None:
    """Harden the retained POSIX inode before using legacy private state."""
    if os.name != "posix":
        return
    try:
        row = os.fstat(descriptor)
        if row.st_uid != os.getuid():
            raise OSError("recovery inode owner differs")
        if row.st_mode & 0o077:
            os.fchmod(descriptor, mode)
        row = os.fstat(descriptor)
        if row.st_uid != os.getuid() or row.st_mode & 0o077:
            raise OSError("recovery inode remains accessible")
    except OSError as exc:
        raise SessionPersistenceError("startup recovery private permissions unavailable") from exc


def _read_recovery_session_state(
    directory: str,
    *,
    directory_identity: tuple[int, int],
    directory_descriptor: int | None = None,
) -> dict:
    """Read exactly one private ``session.json`` through the directory anchor."""
    descriptor, identity, anchored_children = (
        _duplicate_recovery_directory(
            directory_descriptor,
            expected_identity=directory_identity,
        )
        if directory_descriptor is not None
        else _open_recovery_directory(directory, expected_identity=directory_identity)
    )
    state_fd = -1
    try:
        _require_private_recovery_permissions(descriptor, 0o700)
        _refuse_framed_windows_recovery_state(directory, identity)
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        # Windows opens in text mode by default: CRLF would shorten the read.
        flags |= getattr(os, "O_BINARY", 0)
        state_path = os.path.join(directory, "session.json")
        state_fd = (
            os.open("session.json", flags, dir_fd=descriptor)
            if anchored_children
            else os.open(state_path, flags)
        )
        before = os.fstat(state_fd)
        if (
            not stat.S_ISREG(before.st_mode)
            or int(getattr(before, "st_reparse_tag", 0) or 0) != 0
            or before.st_nlink != 1
            or before.st_size <= 0
            or before.st_size > _MAX_RECOVERY_SESSION_STATE_BYTES
        ):
            raise SessionPersistenceError(
                "startup recovery session state is not a private bounded file"
            )
        _require_private_recovery_permissions(state_fd, 0o600)
        secured = os.fstat(state_fd)
        if (secured.st_dev, secured.st_ino, secured.st_nlink, secured.st_size, secured.st_mtime_ns) != (
            before.st_dev, before.st_ino, before.st_nlink, before.st_size, before.st_mtime_ns
        ) or (os.name == "posix" and secured.st_mode & 0o077):
            raise SessionPersistenceError("startup recovery state changed during permission repair")
        before = secured
        payload = bytearray()
        while len(payload) < before.st_size:
            block = os.read(state_fd, before.st_size - len(payload))
            if not block:
                break
            payload.extend(block)
        after = os.fstat(state_fd)
        if (
            len(payload) != before.st_size
            or after.st_dev != before.st_dev
            or after.st_ino != before.st_ino
            or after.st_mode != before.st_mode
            or after.st_nlink != before.st_nlink
            or after.st_size != before.st_size
            or after.st_mtime_ns != before.st_mtime_ns
            or after.st_ctime_ns != before.st_ctime_ns
        ):
            raise SessionPersistenceError(
                "startup recovery session state changed while it was read"
            )
        _assert_recovery_directory_descriptor(descriptor, identity)
        if directory_descriptor is None:
            _assert_recovery_directory(directory, identity)
        _refuse_framed_windows_recovery_state(directory, identity)
        decoded = json.loads(bytes(payload).decode("utf-8"))
        if not isinstance(decoded, dict):
            raise SessionPersistenceError(
                "startup recovery session state is not an object"
            )
        return decoded
    finally:
        if state_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(state_fd)
        os.close(descriptor)


def _recover_capture_hwm_helper_suffix(
    directory, coordinator, *, eligible_tokens=None, before_append=None,
) -> int:
    """Import an exact aligned suffix under reopened OPEN authority."""
    snapshot = coordinator.last_snapshot
    lanes = [lane for lane in (snapshot.mic, snapshot.system) if lane.present]
    shared_origin = len(lanes) == 2
    if shared_origin and all(lane.alignment is not None for lane in lanes):
        if lanes[0].alignment.origin_100ns != lanes[1].alignment.origin_100ns:
            return 0
    return sum(
        _recover_capture_hwm_lane_suffix(
            directory, coordinator, snapshot, lane, shared_origin, before_append,
        )
        for lane in lanes
        if eligible_tokens is None or (lane.source, lane.stream_epoch) in eligible_tokens
    )


def _recover_capture_hwm_lane_suffix(
    directory, coordinator, snapshot, lane, shared_origin, before_append=None,
) -> int:
    if (
        lane.inclusive_sequence is None
        or (lane.stream_epoch != 0 and lane.prior_terminal_evidence_sha256 is None)
        or lane.alignment_unavailable
        or (shared_origin and lane.alignment is None)
    ):
        return 0
    with contextlib.ExitStack() as stack:
        session_fd, session_identity, anchored = _open_recovery_directory(directory)
        stack.callback(os.close, session_fd)
        if not anchored:
            return 0
        try:
            spool_fd, spool_identity, anchored_spool = _open_recovery_child_directory(
                directory, session_fd, session_identity, "helper-spool",
            )
            stack.callback(os.close, spool_fd)
            suffix = helper_spool.read_sqlite_hwm_suffix(
                spool_fd, session_id=snapshot.session_id, source=lane.source,
                recorder_incarnation=snapshot.recorder_incarnation,
                lease_incarnation=lane.lease_incarnation,
                inclusive_sequence=lane.inclusive_sequence,
                wire_sample_end=lane.helper_wire_sample_end,
                prefix_sha256=lane.canonical_prefix_sha256,
                alignment=lane.alignment,
                shared_origin=shared_origin,
                stream_epoch=lane.stream_epoch,
                canonical_sample_end=lane.canonical_sample_end,
                session_fd=session_fd,
            )
            _assert_recovery_child_directory_entry(
                directory, session_fd, session_identity, "helper-spool",
                spool_fd, spool_identity, anchored_children=anchored_spool,
            )
        except (OSError, _RecoveryDirectoryIdentityError, helper_spool.HelperSpoolError):
            _assert_recovery_directory(directory, session_identity)
            return 0
        _assert_recovery_directory(directory, session_identity)

    if suffix is None:
        return 0
    if before_append is not None:
        before_append(lane)
    payloads, ledger_digest = suffix
    start = lane.canonical_sample_end
    wire_start = lane.helper_wire_sample_end
    alignment = lane.alignment
    for sequence, (payload, wire_count) in enumerate(payloads, lane.inclusive_sequence + 1):
        end = start + len(payload) // helper_spool.SAMPLE_BYTES
        wire_end = wire_start + wire_count
        if alignment is not None:
            alignment = dataclasses.replace(
                alignment, cursor_after=end, recovered_helper_ledger_sha256=ledger_digest,
            )
        intent = capture_durability.CaptureFrameIntent(
            session_id=snapshot.session_id, recorder_incarnation=snapshot.recorder_incarnation,
            source=lane.source, stream_epoch=lane.stream_epoch, lease_incarnation=lane.lease_incarnation,
            sequence=sequence, helper_wire_sample_start=wire_start,
            helper_wire_sample_end=wire_end,
            canonical_sample_start=start, canonical_sample_end=end, canonical_pcm=payload,
            alignment=alignment,
        )
        try:
            coordinator.commit_frame(intent).result(
                timeout=capture_durability.CAPTURE_DURABILITY_CLOSE_TIMEOUT_SECONDS
            )
        except capture_durability.CaptureDurabilityLifecycleError:
            # An OPEN lane can already own terminal evidence. The coordinator
            # refuses that append without changing its canonical bytes.
            if start != lane.canonical_sample_end:
                raise
            return 0
        start = end
        wire_start = wire_end
    return start - lane.canonical_sample_end


def _recover_capture_hwm_first(
    directory: str,
    state: dict,
) -> dict:
    """Validate/trim and seal one authenticated HWM before legacy recovery.

    This is deliberately invoked before helper-spool reconciliation or any v2
    PCM-derived mutation.  The coordinator validates the database owner first,
    verifies each authenticated prefix, and truncates only an unauthenticated
    tail.  Startup then seals OPEN, or finishes an already-durable DRAINING,
    before returning an exact endpoint for ordinary session recovery.
    """
    session_id = state.get("session_id")
    recorder_incarnation = state.get("recorder_incarnation")
    try:
        if str(uuid.UUID(str(session_id))) != session_id:
            raise SessionPersistenceError(
                "capture HWM session identity is not canonical"
            )
        if str(uuid.UUID(str(recorder_incarnation))) != recorder_incarnation:
            raise SessionPersistenceError(
                "capture HWM recorder incarnation is not canonical"
            )
    except (ValueError, AttributeError, TypeError) as exc:
        raise SessionPersistenceError(
            "capture HWM owner identity is unavailable"
        ) from exc

    profile = capture_hwm.platform_durability_profile()
    capture_hwm.require_durability_profile(profile)
    coordinator = capture_durability.CaptureDurabilityCoordinator.recover(
        directory,
        session_id=session_id,
        recorder_incarnation=recorder_incarnation,
        durability_profile=profile,
    )
    initial = coordinator.last_snapshot
    recovered_helper_samples = 0
    try:
        if initial.lifecycle is capture_hwm.CaptureLifecycle.OPEN:
            recovered_helper_samples = _recover_capture_hwm_helper_suffix(directory, coordinator)
            receipt = coordinator.stop(
                session_id=session_id,
                recorder_incarnation=recorder_incarnation,
            )
        elif initial.lifecycle is capture_hwm.CaptureLifecycle.DRAINING:
            receipt = coordinator.seal_recovered_draining(
                session_id=session_id,
                recorder_incarnation=recorder_incarnation,
            )
        elif initial.lifecycle is capture_hwm.CaptureLifecycle.SEALED:
            receipt = None
        else:  # pragma: no cover - enum construction already rejects this
            raise SessionPersistenceError("capture HWM lifecycle is invalid")
        sealed = coordinator.last_snapshot
        if (
            sealed.lifecycle is not capture_hwm.CaptureLifecycle.SEALED
            or sealed.session_id != session_id
            or sealed.recorder_incarnation != recorder_incarnation
            or (
                receipt is not None
                and (
                    type(receipt) is not capture_durability.CaptureLifecycleReceipt
                    or receipt.generation != sealed.generation
                    or receipt.snapshot_sha256 != sealed.sha256()
                    or not capture_hwm.receipt_contract_valid(
                        receipt.durability_profile, receipt.power_loss_contract
                    )
                    or receipt.authority_backend
                    is not capture_durability.CaptureAuthorityBackend.SQLITE_HWM_V1
                    or receipt.receipt_mode is not coordinator.receipt_mode
                    or receipt.durability_profile is not profile
                )
            )
        ):
            raise SessionPersistenceError("startup HWM seal failed exact read-back")
    finally:
        coordinator.close()

    # Terminal evidence is intentionally stored beside, not inside, the
    # cumulative snapshot because it is consumed by an epoch rollover.  Read
    # it from a fresh exact-owner connection after the coordinator releases
    # exclusive ownership; missing evidence is a degraded/recoverable prefix,
    # never a fabricated successful EOS.
    store = capture_hwm.CaptureHWMStore.reopen(
        os.path.join(directory, capture_hwm.CAPTURE_HWM_FILENAME),
        owner_session_id=session_id,
        owner_recorder_incarnation=recorder_incarnation,
        durability_profile=profile,
    )
    try:
        observed = store.read()
        terminal_sources = store.terminal_sources()
    finally:
        store.close()
    if observed != sealed:
        raise SessionPersistenceError("capture HWM changed after startup recovery")

    channel_counts = {}
    present_sources = set()
    lanes = {}
    for lane in (sealed.mic, sealed.system):
        if lane.present:
            present_sources.add(lane.source)
            channel_counts[lane.source] = int(lane.canonical_sample_end)
            lanes[lane.source] = {
                "stream_epoch": int(lane.stream_epoch),
                "inclusive_sequence": lane.inclusive_sequence,
                "helper_wire_sample_end": int(lane.helper_wire_sample_end),
                "canonical_sample_end": int(lane.canonical_sample_end),
                "canonical_prefix_sha256": lane.canonical_prefix_sha256,
            }
        else:
            channel_counts[lane.source] = 0
    missing_terminal = sorted(present_sources - set(terminal_sources))
    state["channel_sample_counts"] = channel_counts
    state["capture_hwm_recovery"] = {
        "status": "sealed",
        "initial_lifecycle": initial.lifecycle.value,
        "generation": int(sealed.generation),
        "snapshot_sha256": sealed.sha256(),
        "durability_profile": profile.value,
        "power_loss_contract": profile.supports_power_loss_contract,
        "terminal_sources": sorted(terminal_sources),
        "missing_terminal_sources": missing_terminal,
        "lanes": lanes,
    }
    if recovered_helper_samples:
        state["capture_hwm_recovery"]["recovered_helper_samples"] = recovered_helper_samples
    if missing_terminal:
        faults = list(state.get("capture_faults") or [])
        detail = (
            "stable HWM recovered an authenticated prefix without durable EOS "
            "terminal evidence for " + ",".join(missing_terminal)
        )
        if detail not in faults:
            faults.append(detail)
        state["capture_faults"] = faults
        recoverable_prefix_faults = list(
            state.get("capture_recoverable_prefix_faults") or []
        )
        if detail not in recoverable_prefix_faults:
            recoverable_prefix_faults.append(detail)
        state["capture_recoverable_prefix_faults"] = sorted(recoverable_prefix_faults)
    return state["capture_hwm_recovery"]






def recover_durable_sessions(
    base: str | None = None,
    *,
    session_names: object | None = None,
) -> int:
    """Idempotently seal/rebuild v2 sessions interrupted by a process crash.

    ``session_names`` is the cooperative-startup cursor: when supplied, only
    that bounded batch is inspected.  The default remains a complete,
    deterministic pass for maintenance tools and older callers.  Keeping the
    cursor outside this function lets the async server yield between batches
    without materialising or sorting an archive-sized directory in memory.
    """
    # Freeze configuration before opening the sessions root or acquiring a
    # per-session producer lease.  An unsafe append-ledger candidate must be
    # rejected before startup recovery can mutate any session.  The on-disk
    # authority is checked independently below; this value only states which
    # backend this process is authorized to resume.
    authority_backend = capture_durability.resolve_capture_authority_backend()
    base = base or _main._sessions_base()
    try:
        base_descriptor, base_identity, _base_anchored = _open_recovery_directory(base)
    except (OSError, SessionPersistenceError):
        return 0
    try:
        return _recover_durable_sessions_anchored(
            base,
            base_descriptor,
            base_identity,
            session_names=session_names,
            authority_backend=authority_backend,
        )
    finally:
        os.close(base_descriptor)


def _recover_durable_sessions_anchored(
    base: str,
    base_descriptor: int,
    base_identity: tuple[int, int],
    *,
    session_names: object | None,
    authority_backend: capture_durability.CaptureAuthorityBackend,
    _retry_busy: bool = True,
) -> int:
    """Recover a bounded batch without releasing its sessions-root anchor."""
    try:
        names = (
            sorted(
                os.listdir(base_descriptor if os.listdir in os.supports_fd else base)
            )
            if session_names is None
            else tuple(session_names)
        )
        _assert_recovery_directory(base, base_identity)
    except (OSError, SessionPersistenceError):
        return 0

    recovered = 0
    busy_names: list[str] = []
    terminal = {"complete", "complete_degraded", "failed"}

    def recover_one(
        name: str,
        directory: str | None,
        logical_directory: str,
        directory_descriptor: int,
        directory_identity: tuple[int, int],
    ) -> None:
        # File presence, not the current environment, identifies existing
        # durable authority.  Refuse a mismatch before the lifecycle producer
        # lease or any legacy/helper-spool recovery can publish bytes.
        ledger_on_disk = False
        hwm_on_disk = False
        if directory is not None:
            ledger_on_disk = _recovery_child_entry_exists(
                directory_descriptor,
                directory_identity,
                "capture-ledger-00000001.log",
            )
            hwm_on_disk = _recovery_child_entry_exists(
                directory_descriptor,
                directory_identity,
                capture_hwm.CAPTURE_HWM_FILENAME,
            )
            if ledger_on_disk and hwm_on_disk:
                raise capture_durability.CaptureDurabilityValidationError(
                    "capture ledger and HWM authorities conflict"
                )
            if ledger_on_disk:
                raise capture_durability.CaptureDurabilityValidationError(
                    "on-disk append-ledger authority disagrees with startup mode"
                )
        try:
            if session_lifecycle.is_tombstoned(name):
                return
            with session_lifecycle.artifact_producer(name), session_lifecycle.exclusive_operation(
                name, "post-job-session-state"
            ):
                recover_one_admitted(
                    name,
                    directory,
                    logical_directory,
                    directory_descriptor,
                    directory_identity,
                    ledger_on_disk,
                    hwm_on_disk,
                )
        except session_lifecycle.SessionPurged:
            return
        except session_lifecycle.SessionWorkBusy as exc:
            print(
                f"[recorder] startup recovery of {name} is waiting: "
                f"{session_lifecycle.failure_reason(exc)}",
                flush=True,
            )
            busy_names.append(name)

    def recover_one_admitted(
        name: str,
        directory: str | None,
        logical_directory: str,
        directory_descriptor: int,
        directory_identity: tuple[int, int],
        admitted_ledger_on_disk: bool,
        admitted_hwm_on_disk: bool,
    ) -> None:
        nonlocal recovered
        state_path = os.path.join(directory or logical_directory, "session.json")
        try:
            state = _read_recovery_session_state(
                logical_directory,
                directory_identity=directory_identity,
                directory_descriptor=directory_descriptor,
            )
            prior_state = copy.deepcopy(state)
        except FileNotFoundError:
            # A process may die after the exclusive mkdir but before the first
            # atomic state publication. Only a canonical UUID directory that
            # is still completely empty and is not a symlink is safe to remove;
            # helper-spool bootstraps and every directory containing evidence
            # remain untouched.
            try:
                canonical_uuid = str(uuid.UUID(name)) == name.lower()
                _assert_recovery_directory_descriptor(
                    directory_descriptor, directory_identity
                )
                if (
                    canonical_uuid
                    and os.listdir in os.supports_fd
                    and os.rmdir in os.supports_dir_fd
                    and not os.listdir(directory_descriptor)
                ):
                    _assert_recovery_directory_descriptor(
                        base_descriptor, base_identity
                    )
                    os.rmdir(name, dir_fd=base_descriptor)
                    recovered += 1
            except (OSError, ValueError, SessionPersistenceError):
                pass
            return
        except (
            OSError,
            UnicodeError,
            ValueError,
            json.JSONDecodeError,
            SessionPersistenceError,
        ):
            append_capture_incident(
                "startup_recovery",
                "failed",
                source="sidecar",
                session_id=None,
                reason="session-state-unreadable",
            )
            return
        try:
            _assert_recovery_directory_descriptor(
                directory_descriptor, directory_identity
            )
            state_session_id = state.get("session_id")
            if (
                not isinstance(state_session_id, str)
                or not state_session_id
                or state_session_id != name
            ):
                # Directory identity is the recovery boundary. Never append
                # work under a state-supplied id that does not name this exact
                # directory.
                append_capture_incident(
                    "startup_recovery",
                    "failed",
                    source="sidecar",
                    session_id=None,
                    reason="session-directory-identity-mismatch",
                )
                return
            declared_backend_value = state.get("capture_authority_backend")
            sparse_present = _recovery_child_entry_exists(directory_descriptor,directory_identity,
                                                          "capture-sparse-v3.session")
            sparse_segments = any(name.startswith("capture-sparse-v3-") and name.endswith(".seg")
                                  for name in _recovery_listdir(directory_descriptor))
            if sparse_present or sparse_segments or declared_backend_value in {
                "append_ledger_v1", "segmented_ledger_v2", "sparse_segmented_v3"
            }:
                append_capture_incident(
                    "startup_recovery", "failed", source="sidecar",
                    session_id=state_session_id, reason="retired-capture-backend",
                )
                return
            if declared_backend_value is not None:
                try:
                    declared_backend = (
                        capture_durability.CaptureAuthorityBackend(
                            declared_backend_value
                        )
                    )
                except (TypeError, ValueError) as exc:
                    raise capture_durability.CaptureDurabilityValidationError(
                        "session declares an unknown capture authority backend"
                    ) from exc
                if declared_backend is not authority_backend:
                    raise capture_durability.CaptureDurabilityValidationError(
                        "session capture authority disagrees with startup mode"
                    )
            if directory is None:
                append_capture_incident(
                    "startup_recovery",
                    "failed",
                    source="sidecar",
                    session_id=state_session_id,
                    reason="descriptor-relative-workers-unavailable",
                )
                return
            hwm_present = _recovery_child_entry_exists(
                directory_descriptor,
                directory_identity,
                capture_hwm.CAPTURE_HWM_FILENAME,
            )
            ledger_present = _recovery_child_entry_exists(
                directory_descriptor,
                directory_identity,
                "capture-ledger-00000001.log",
            )
            if (
                ledger_present is not admitted_ledger_on_disk
                or hwm_present is not admitted_hwm_on_disk
            ):
                raise capture_durability.CaptureDurabilityValidationError(
                    "on-disk capture authority changed during recovery admission"
                )
            if ledger_present:
                raise capture_durability.CaptureDurabilityValidationError(
                    "on-disk append-ledger authority changed during recovery"
                )
            if hwm_present:
                try:
                    _assert_recovery_directory(directory, directory_identity)
                    _recover_capture_hwm_first(directory, state)
                    _assert_recovery_directory(directory, directory_identity)
                    state["updated_at"] = _datetime.datetime.now(
                        _datetime.timezone.utc
                    ).isoformat()
                    # Persist the authenticated endpoint before any v2 journal,
                    # interval, or artifact recovery can observe these files.
                    _write_recovery_session_state(
                        state_path,
                        directory,
                        state,
                        directory_identity=directory_identity,
                        directory_descriptor=directory_descriptor,
                    )
                    recovered += 1
                except _RecoveryDirectoryIdentityError:
                    raise
                except BaseException as exc:
                    faults = list(state.get("capture_faults") or [])
                    detail = (
                        "capture HWM startup recovery failed closed "
                        f"({type(exc).__name__})"
                    )
                    if detail not in faults:
                        faults.append(detail)
                    state["capture_faults"] = faults
                    state["lifecycle_state"] = "failed"
                    state["phase"] = "recovery"
                    state["detail"] = detail
                    state["capture_hwm_recovery"] = {
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "power_loss_contract": False,
                    }
                    state["updated_at"] = _datetime.datetime.now(
                        _datetime.timezone.utc
                    ).isoformat()
                    with contextlib.suppress(BaseException):
                        _write_recovery_session_state(
                            state_path,
                            directory,
                            state,
                            directory_identity=directory_identity,
                            directory_descriptor=directory_descriptor,
                        )
                    append_capture_incident(
                        "startup_recovery",
                        "failed",
                        source="sidecar",
                        session_id=state_session_id,
                        reason="capture-hwm-recovery-failed",
                    )
                    recovered += 1
                    return
                # Only the coordinator can append verified helper data. Raw
                # spool evidence remains intact and cannot replace this inode.
                spool_outcomes = {}
            else:
                try:
                    _assert_recovery_directory(directory, directory_identity)
                    spool_outcomes = reconcile_native_helper_spools(
                        directory, state_session_id
                    )
                    _assert_recovery_directory(directory, directory_identity)
                except _RecoveryDirectoryIdentityError:
                    raise
                except Exception as exc:
                    spool_outcomes = {
                        "unknown": {
                            "present": True,
                            "complete": False,
                            "published": False,
                            "verified": False,
                            "stream_epochs": [],
                            "sample_count": 0,
                            "degraded_reasons": [str(exc)],
                            "publication_blockers": [str(exc)],
                            "observations": [],
                        }
                    }
            if spool_outcomes:
                state["helper_spool_reconciliation"] = spool_outcomes
                channel_counts = dict(state.get("channel_sample_counts") or {})
                capture_faults = list(state.get("capture_faults") or [])
                for channel, outcome in spool_outcomes.items():
                    if outcome.get("verified") and channel in {"mic", "system"}:
                        channel_counts[channel] = int(outcome["sample_count"])
                    blockers = outcome.get("publication_blockers") or []
                    if blockers:
                        detail = (
                            f"{channel} helper spool recovery blocked: "
                            + ",".join(blockers)
                        )
                        if detail not in capture_faults:
                            capture_faults.append(detail)
                state["channel_sample_counts"] = channel_counts
                if capture_faults:
                    state["capture_faults"] = capture_faults
            # Helper spools are part of canonical capture. Publish/validate
            # them before freezing the PCM endpoint of every open capture-only
            # interval, otherwise a crash can leave the verified spool tail
            # outside replay ownership.
            try:
                blocked_spool_channels = {
                    channel
                    for channel, outcome in spool_outcomes.items()
                    if channel in DurableSessionRecorder.CHANNELS
                    and outcome.get("present")
                    and not outcome.get("verified")
                }
                eligible_interval_channels = (
                    set()
                    if "unknown" in spool_outcomes
                    else set(DurableSessionRecorder.CHANNELS) - blocked_spool_channels
                )
                _assert_recovery_directory(directory, directory_identity)
                journal_authority = {}
                if hwm_present and _is_descriptor_recovery_path(directory):
                    journal_authority["_startup_hwm_journal"] = _StartupHwmJournal(
                        directory, name, directory_descriptor, directory_identity
                    )
                recovered_intervals = recover_open_capture_processing_intervals(
                    directory,
                    state_session_id,
                    eligible_channels=eligible_interval_channels,
                    **journal_authority,
                )
                _assert_recovery_directory(directory, directory_identity)
            except _RecoveryDirectoryIdentityError:
                raise
            except Exception as exc:
                faults = list(state.get("capture_faults") or [])
                detail = (
                    "capture-only recovery ownership could not be "
                    f"materialized ({type(exc).__name__})"
                )
                if detail not in faults:
                    faults.append(detail)
                state["capture_faults"] = faults
                state["lifecycle_state"] = "failed"
                state["phase"] = "recovery"
                state["detail"] = detail
                state["updated_at"] = _datetime.datetime.now(
                    _datetime.timezone.utc
                ).isoformat()
                _write_recovery_session_state(
                    state_path,
                    directory,
                    state,
                    directory_identity=directory_identity,
                    directory_descriptor=directory_descriptor,
                )
                recovered += 1
                return
            if recovered_intervals:
                recovered += 1
                append_capture_incident(
                    "startup_recovery",
                    "capture_intervals_recovered",
                    source="sidecar",
                    session_id=state_session_id,
                    reason="capture-only-pcm-scheduled-for-replay",
                )
            if state.get("lifecycle_state") in terminal:
                # Terminal lifecycle labels do not outrank durable unfinished
                # capture ownership. Spool publication and OPEN materialization
                # above run first, then ordinary completion reconciliation can
                # schedule the newly-visible pending work.
                if spool_outcomes and state != prior_state:
                    _write_recovery_session_state(
                        state_path,
                        directory,
                        state,
                        directory_identity=directory_identity,
                        directory_descriptor=directory_descriptor,
                    )
                _assert_recovery_directory(directory, directory_identity)
                # recover_one owns the same state mutex over its entire
                # read/modify/publish transaction; never nest that mutex.
                # SQLite needs a named session path. Its separate completion
                # anchor must still match the directory retained by recovery.
                if _reconcile_session_completion_locked(
                    directory,
                    expected_session_id=state_session_id,
                    completion_session=(logical_directory, directory_identity)
                    if _is_descriptor_recovery_path(directory) else None,
                ):
                    recovered += 1
                    append_capture_incident(
                        "startup_recovery",
                        "completion_reconciled",
                        source="sidecar",
                        session_id=state_session_id,
                        reason="admitted-work-rescheduled",
                    )
                _assert_recovery_directory(directory, directory_identity)
                return
            pcm_paths = []
            for channel in DurableSessionRecorder.CHANNELS:
                path = os.path.join(directory, f"{channel}.pcm")
                if not os.path.lexists(path):
                    continue
                info = os.lstat(path)
                if (
                    stat.S_ISREG(info.st_mode)
                    and info.st_nlink == 1
                    and info.st_size > 0
                ):
                    pcm_paths.append(path)
            _assert_recovery_directory(directory, directory_identity)
        except (
            OSError,
            UnicodeError,
            ValueError,
            json.JSONDecodeError,
            SessionPersistenceError,
        ):
            return
        try:
            _assert_recovery_directory(directory, directory_identity)
            if pcm_paths and not os.path.isfile(os.path.join(directory, "audio.wav")):
                if len(pcm_paths) == 1:
                    DurableSessionRecorder._stream_pcm_to_wav(
                        pcm_paths[0], os.path.join(directory, "audio.wav")
                    )
                else:
                    for path in pcm_paths:
                        channel = os.path.basename(path)[:-4]
                        wav = os.path.join(directory, f"{channel}.wav")
                        if not os.path.isfile(wav):
                            DurableSessionRecorder._stream_pcm_to_wav(path, wav)
                    DurableSessionRecorder._stream_mix(
                        pcm_paths, os.path.join(directory, "audio.wav")
                    )
            _assert_recovery_directory(directory, directory_identity)
            # A journaled capture discontinuity means the canonical bytes that
            # do exist are durable, but the authoritative recording is known
            # incomplete. Recovery must retain that fail-closed verdict rather
            # than laundering it into a merely deferred derived artifact.
            capture_faults = list(state.get("capture_faults") or [])
            recoverable_prefix_faults = set(
                state.get("capture_recoverable_prefix_faults") or []
            )
            # A sealed HWM authenticates the prefix it names. Missing EOS
            # leaves a replayable/possibly-short suffix liability, but does not
            # turn those authenticated bytes into failed canonical storage.
            capture_incomplete = any(
                detail not in recoverable_prefix_faults for detail in capture_faults
            )
            capture_degraded = bool(capture_faults)
            artifacts = state.get("artifact_status")
            # Only the recording's durable promise authorizes recovery work;
            # reconstructing a legacy ledger from current defaults does not.
            summary_owed = (
                isinstance(artifacts, dict)
                and isinstance(artifacts.get("summary"), dict)
                and artifacts["summary"].get("status") == "deferred"
            )
            if artifacts is None:
                artifacts = DurableSessionRecorder._initial_artifact_status()
            artifacts = {key: dict(value) for key, value in artifacts.items()}
            DurableSessionRecorder._validate_artifact_status(artifacts)
            recovery_detail = "interrupted finalization requires deterministic replay"
            for artifact in ("asr", "mt", "transcript"):
                entry = artifacts[artifact]
                # Preserve already-fsynced authoritative results. A crash in a
                # later lifecycle transition must not relabel completed ASR,
                # MT, or transcript work as both complete and recoverable.
                if entry["expected"] > 0 and entry["completed"] >= entry["expected"]:
                    entry["status"] = "complete"
                    entry.pop("detail", None)
                else:
                    entry["status"] = "deferred" if pcm_paths else "failed"
                    entry["detail"] = recovery_detail
            artifacts["ledger"] = DurableSessionRecorder._artifact_entry(
                "complete", expected=1, completed=1
            )
            state["artifact_status"] = artifacts
            state["recoverable_work"] = (
                DurableSessionRecorder._recoverable_work(artifacts) if pcm_paths else []
            )
            state["lifecycle_state"] = (
                "failed" if capture_incomplete or not pcm_paths else "complete_degraded"
            )
            state["phase"] = "recovery"
            state["updated_at"] = _datetime.datetime.now(
                _datetime.timezone.utc
            ).isoformat()
            state["detail"] = (
                "recovered after interrupted finalization; authoritative audio incomplete"
                if capture_incomplete
                else (
                    "recovered stable capture prefix; EOS terminal evidence "
                    "requires replay review"
                    if capture_degraded
                    else "recovered after interrupted finalization"
                )
            )
            # RE_AUDIT_2026-07-27 P1 finding 4: relabeling asr/mt/transcript as
            # "deferred" above only describes the damage — nothing previously
            # drove that work to completion. Any utterance whose live final
            # job (ASR decode and/or MT translate) was journaled but never
            # resolved (see SessionRecoveryMixin.journal_pending_final_job /
            # resolve_pending_final_job, finding 2) is durably identifiable
            # here. Schedule it onto the SAME resource-arbiter-gated
            # background post-job runner already used for diarization/summary
            # (post_job_runner.py) instead of leaving "recoverable_work"
            # sitting inert until a human manually reprocesses it.
            #
            # R-3 (2026-08-08): `deferred_jobs.jsonl` is reconciled here too.
            # `pending_finals.jsonl` alone stops describing an utterance the
            # moment its ASR text is admitted for translation, so reading only
            # that journal made every admitted-but-untranslated utterance
            # invisible to recovery.
            _assert_recovery_directory(directory, directory_identity)
            if (
                pcm_paths
                and outstanding_session_work(
                    directory,
                    expected_session_id=state_session_id,
                )["retryable_total"]
            ):
                post_jobs = dict(state.get("post_jobs") or {})
                post_jobs["finalize"] = "deferred"
                state["post_jobs"] = post_jobs
            # Windows: a normal Stop owes a summary whatever the capture faults,
            # so recovery does too when there is text, or a replay, to summarize.
            summarize_despite_faults = False
            if capture_incomplete and os.name == "nt":
                from job_scheduler import transcript_line_count

                summarize_despite_faults = bool(
                    (state.get("post_jobs") or {}).get("finalize") == "deferred"
                    or transcript_line_count(directory)
                )
            if (
                pcm_paths
                and (not capture_incomplete or summarize_despite_faults)
                and summary_owed
                and auto_summary_enabled()
            ):
                # A crash before Stop leaves post_jobs empty. Restore only
                # the automatic summary, never optional per-meeting choices.
                post_jobs = dict(state.get("post_jobs") or {})
                post_jobs.setdefault("summary", "deferred")
                state["post_jobs"] = post_jobs
            if capture_degraded and os.name == "nt":
                state["recoverable_work"] = state["recoverable_work"] + [
                    dict(_CAPTURE_INCOMPLETE_WORK)
                ]
            _assert_recovery_directory(directory, directory_identity)
            _write_recovery_session_state(
                state_path,
                directory,
                state,
                directory_identity=directory_identity,
                directory_descriptor=directory_descriptor,
            )
            recovered += 1
            append_capture_incident(
                "startup_recovery",
                state["lifecycle_state"],
                source="sidecar",
                session_id=str(state.get("session_id") or ""),
                reason=(
                    "authoritative-audio-incomplete"
                    if capture_incomplete
                    else "interrupted-finalization-recovered"
                ),
            )
        except (OSError, SessionPersistenceError) as exc:
            append_capture_incident(
                "startup_recovery",
                "failed",
                source="sidecar",
                session_id=str(state.get("session_id") or "")
                if isinstance(state, dict)
                else None,
                reason=type(exc).__name__,
            )
            print(f"[recorder] v2 recovery failed for {directory}: {exc}", flush=True)

    for name in names:
        if (
            not isinstance(name, str)
            or not name
            or os.path.basename(name) != name
            or name in {".", ".."}
        ):
            continue
        anchored = False
        try:
            with _anchored_recovery_session(
                base,
                base_descriptor,
                base_identity,
                name,
            ) as (
                directory,
                directory_descriptor,
                directory_identity,
                _anchored_children,
            ):
                anchored = True
                logical_directory = os.path.join(base, name)
                recover_one(
                    name,
                    directory,
                    logical_directory,
                    directory_descriptor,
                    directory_identity,
                )
        except (OSError, SessionPersistenceError):
            # A child symlink, junction/reparse point, FIFO, ordinary file, or
            # an entry/root swapped around the held anchors is outside the
            # durable-session authority boundary. Never reopen it by pathname.
            try:
                canonical_uuid = str(uuid.UUID(name)) == name.lower()
            except (ValueError, AttributeError):
                canonical_uuid = False
            if canonical_uuid:
                append_capture_incident(
                    "startup_recovery",
                    "failed",
                    source="sidecar",
                    session_id=None,
                    reason=(
                        "session-directory-identity-changed"
                        if anchored
                        else "session-directory-not-real"
                    ),
                )
    if busy_names and _retry_busy:
        # One more pass over the meetings whose lease was busy, once the rest are done.
        time.sleep(_RECOVERY_BUSY_RETRY_SEC)
        recovered += _recover_durable_sessions_anchored(
            base,
            base_descriptor,
            base_identity,
            session_names=busy_names,
            authority_backend=authority_backend,
            _retry_busy=False,
        )
    return recovered


def _journal_tail_is_torn(path: str) -> bool:
    """True when an append-only journal's last byte is not a newline.

    That is the on-disk signature of an append that did not complete: a
    short write (ENOSPC, a signal), a kill between the interpreter's buffer
    flush and the record's final bytes, or power loss.  The fragment itself
    is correctly worthless -- it was never fsynced, so nothing ever depended
    on it -- but the MISSING NEWLINE is not harmless, which is why this is
    checked before every append (see `_append_journal_row`).
    """
    try:
        size = os.path.getsize(path)
    except OSError:
        return False
    if size <= 0:
        return False
    try:
        with open(path, "rb") as probe:
            probe.seek(-1, os.SEEK_END)
            return probe.read(1) != b"\n"
    except OSError:
        return False


_JOURNAL_LOCKS_GUARD = threading.Lock()
_JOURNAL_THREAD_LOCKS: dict[str, threading.Lock] = {}
JOURNAL_LOCK_TIMEOUT_SEC = 0.05
# Windows only, and only inside `journal_lock_budget`: the final-decode admission
# write gave up after 50 ms of ordinary contention (62 lost live captions in a
# 45-minute run). Everything else keeps the short budget so a fold that cannot
# get a lock fails at once instead of holding it for tens of seconds.
JOURNAL_LOCK_DECODE_SEC = 1.0 if os.name == "nt" else 0.05
_JOURNAL_LOCK_BUDGET: "contextvars.ContextVar[float | None]" = contextvars.ContextVar(
    "journal_lock_budget", default=None)


@contextlib.contextmanager
def journal_lock_budget(seconds: float):
    """Give journal locks taken on this thread, with no explicit timeout, this budget."""
    token = _JOURNAL_LOCK_BUDGET.set(seconds)
    try:
        yield
    finally:
        _JOURNAL_LOCK_BUDGET.reset(token)
JOURNAL_LOCK_TIMEOUT_MAX_SEC = 5.0
SEAL_MT_VERIFY_MAX = 64   # above this many admitted translations, Stop does not prove each one
JOURNAL_LOCK_POLL_SEC = 0.005


def _journal_thread_lock(path: str) -> threading.Lock:
    # Do not resolve a caller-controlled final component before it has been
    # admitted as a private regular journal. A symlink here used to redirect
    # the lock-file creation outside the session even when the later journal
    # operation failed closed.
    canonical = os.path.abspath(path)
    with _JOURNAL_LOCKS_GUARD:
        return _JOURNAL_THREAD_LOCKS.setdefault(canonical, threading.Lock())


def _journal_lock_timeout_seconds(timeout_sec: float | None = None) -> float:
    """Return one finite, bounded budget for a journal-lock acquisition.

    Journal locks protect latency-critical Stop/recovery transactions.  An
    abandoned *process* releases its OS lock automatically, but a live stalled
    writer used to make every waiter block forever.  Keep the production
    default deliberately small and permit a bounded override for unusually
    slow filesystems and deterministic contention tests.
    """
    value: object = timeout_sec
    if value is None:
        value = _JOURNAL_LOCK_BUDGET.get() or JOURNAL_LOCK_TIMEOUT_SEC
        if value > JOURNAL_LOCK_TIMEOUT_SEC:   # longer budget: never on the event-loop thread
            try:
                asyncio.get_running_loop()
                value = JOURNAL_LOCK_TIMEOUT_SEC
            except RuntimeError:
                pass
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = JOURNAL_LOCK_TIMEOUT_SEC
    if not math.isfinite(parsed):
        parsed = JOURNAL_LOCK_TIMEOUT_SEC
    return max(0.0, min(parsed, JOURNAL_LOCK_TIMEOUT_MAX_SEC))


def _create_temporary(path: str, flags: int) -> int:
    """Exclusive private temporary that is renamed while still open."""
    if os.name == "nt":
        from windows_session_output import open_renamable

        return open_renamable(path)
    return os.open(path, flags, 0o600)


def _private_temporary(path: str) -> None:
    """Windows: a replacement keeps its own DACL, so create it owner-only."""
    if os.name == "nt":
        from windows_session_output import create_private_file

        create_private_file(path, fresh=True)


def _replace_file(temporary: str, path: str) -> None:
    if os.name == "nt":
        from windows_session_output import replace_file

        replace_file(temporary, path)
    else:
        os.replace(temporary, path)


def _fsync_directory(directory: str) -> None:
    """Durably publish a newly-created journal name on POSIX and Windows."""
    try:
        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        if os.name != "nt":
            raise
        # Ordinary os.open cannot open directory handles on Windows. Use the
        # backup-semantics handle required by Win32, and fail closed if the
        # filesystem cannot flush directory metadata.
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        kernel32.CreateFileW.restype = wintypes.HANDLE
        kernel32.FlushFileBuffers.argtypes = [wintypes.HANDLE]
        kernel32.FlushFileBuffers.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.CreateFileW(
            wintypes.LPCWSTR(directory),
            0x40000000,  # FlushFileBuffers requires GENERIC_WRITE.
            0x00000003,  # Share read/write, but fence delete/rename while held.
            None,
            3,
            0x02000000 | 0x80000000,
            None,
        )
        invalid = wintypes.HANDLE(-1).value
        if handle == invalid:
            raise OSError(
                ctypes.get_last_error(),
                "could not open journal directory for durability",
            )
        try:
            if not kernel32.FlushFileBuffers(handle):
                raise OSError(
                    ctypes.get_last_error(), "could not flush journal directory"
                )
        except BaseException as primary:
            if not kernel32.CloseHandle(handle):
                try:
                    primary.add_note(
                        "directory handle cleanup also failed: "
                        f"Win32 error {ctypes.get_last_error()}"
                    )
                except BaseException:
                    pass
            raise
        else:
            if not kernel32.CloseHandle(handle):
                raise OSError(
                    ctypes.get_last_error(), "could not close journal directory"
                )
        return
    try:
        os.fsync(fd)
    except BaseException as primary:
        try:
            os.close(fd)
        except BaseException as cleanup:
            # Retain the actual durability failure even when cleanup fails.
            try:
                primary.add_note(f"directory descriptor cleanup also failed: {cleanup!r}")
            except BaseException:
                pass
        raise
    else:
        os.close(fd)


@contextlib.contextmanager
def _journal_file_lock(
    path: str, *, timeout_sec: float | None = None,
    _startup_hwm_journal: "_StartupHwmJournal | None" = None,
):
    """One bounded path-keyed thread/process journal lock.

    Both layers share one end-to-end deadline: first the in-process mutex, then
    the OS advisory lock.  Neither a wedged thread nor another live process can
    therefore hold Stop/recovery past the configured budget.  Timeout and
    acquisition failures are integrity failures, not permission to continue
    unlocked, so callers receive ``SessionPersistenceError`` and fail closed.
    """
    # Never resolve a caller-controlled journal leaf before it has been
    # admitted as a private regular file. Resolution would let a symlink make
    # lock creation escape the session even though journal I/O later rejects
    # that symlink.
    canonical = os.path.abspath(path)
    lock_path = canonical + ".lock"
    timeout = _journal_lock_timeout_seconds(timeout_sec)
    deadline = time.monotonic() + timeout
    thread_lock = _journal_thread_lock(canonical)
    if timeout == 0.0:
        thread_acquired = thread_lock.acquire(blocking=False)
    else:
        thread_acquired = thread_lock.acquire(timeout=timeout)
    if not thread_acquired:
        raise SessionPersistenceError(
            f"journal lock acquisition timed out after {timeout:.3f}s"
        )

    lock_fd: int | None = None
    process_acquired = False
    try:
        try:
            lock_location = {}
            if _startup_hwm_journal is not None:
                _startup_hwm_journal.fence(path, for_lock=True)
                lock_path = os.path.basename(lock_path)
                lock_location["dir_fd"] = _startup_hwm_journal.descriptor
            lock_fd = os.open(
                lock_path,
                os.O_RDWR
                | os.O_CREAT
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0),
                0o600,
                **lock_location,
            )
            lock_metadata = os.fstat(lock_fd)
            if (
                not stat.S_ISREG(lock_metadata.st_mode)
                or int(getattr(lock_metadata, "st_reparse_tag", 0) or 0) != 0
                or lock_metadata.st_nlink != 1
                or (lock_location and (
                    lock_metadata.st_uid != os.getuid() or lock_metadata.st_mode & 0o022
                ))
            ):
                raise SessionPersistenceError(
                    "journal lock is not a private regular file"
                )
        except OSError as exc:
            raise SessionPersistenceError(
                "journal lock file could not be opened"
            ) from exc

        if _msvcrt is not None and _fcntl is None:  # pragma: no cover - Windows
            # msvcrt locks a byte range and requires that byte to exist.  All
            # contenders address byte zero; racing zero-byte initialization is
            # harmless because both writes contain the same sentinel.
            try:
                if os.fstat(lock_fd).st_size == 0:
                    os.lseek(lock_fd, 0, os.SEEK_SET)
                    os.write(lock_fd, b"\0")
                    os.fsync(lock_fd)
            except OSError as exc:
                raise SessionPersistenceError(
                    "journal lock file could not be initialized"
                ) from exc

        last_contention: OSError | None = None
        while True:
            try:
                if _fcntl is not None:
                    _fcntl.flock(lock_fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                elif _msvcrt is not None:  # pragma: no cover - Windows
                    os.lseek(lock_fd, 0, os.SEEK_SET)
                    _msvcrt.locking(lock_fd, _msvcrt.LK_NBLCK, 1)
                else:  # pragma: no cover - supported targets are POSIX/Windows
                    raise SessionPersistenceError(
                        "cross-process journal locking is unavailable"
                    )
                process_acquired = True
                break
            except InterruptedError:
                # A signal consumed none of the finite acquisition budget.
                pass
            except BlockingIOError as exc:
                last_contention = exc
            except OSError as exc:
                # POSIX reports nonblocking contention as EACCES/EAGAIN;
                # msvcrt uses platform-specific errno/winerror values, so all
                # of its OSErrors are retried only until the same hard budget.
                if _fcntl is not None and exc.errno not in (errno.EACCES, errno.EAGAIN):
                    raise SessionPersistenceError(
                        "journal process lock acquisition failed"
                    ) from exc
                last_contention = exc

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                error = SessionPersistenceError(
                    f"journal lock acquisition timed out after {timeout:.3f}s"
                )
                if last_contention is None:
                    raise error
                raise error from last_contention
            time.sleep(min(JOURNAL_LOCK_POLL_SEC, remaining))

        yield
    finally:
        if lock_fd is not None:
            try:
                if process_acquired:
                    if _fcntl is not None:
                        _fcntl.flock(lock_fd, _fcntl.LOCK_UN)
                    elif _msvcrt is not None:  # pragma: no cover - Windows
                        os.lseek(lock_fd, 0, os.SEEK_SET)
                        _msvcrt.locking(lock_fd, _msvcrt.LK_UNLCK, 1)
            except OSError:
                # Closing the descriptor is the authoritative OS-level
                # release even if an explicit unlock reports a late error.
                pass
            finally:
                os.close(lock_fd)
        thread_lock.release()


class _StartupHwmJournal:
    """Authorize two legacy journal leaves for one held HWM recovery session."""

    def __init__(self, directory, session_id, descriptor, identity):
        if directory != _descriptor_recovery_path(descriptor, identity):
            raise SessionPersistenceError("startup HWM journal alias refused")
        self.directory = directory
        self.session_id = session_id
        self.descriptor = descriptor
        self.identity = identity
        self.fence()

    def fence(self, path=None, *, for_lock=False, for_read=False):
        from bounded_authority_json import decode_source_object

        leaves = {"pending_finals.jsonl", CAPTURE_PROCESSING_INTERVALS_JOURNAL}
        if for_lock or for_read:
            leaves.update({
                "pending_finals.done.jsonl", "events.jsonl",
                DEFERRED_JOBS_JOURNAL, DEFERRED_JOBS_DONE_JOURNAL,
            })
        if for_lock:
            leaves.add(".pending_final_ownership")
        if path is not None and (
            os.path.dirname(os.path.abspath(path)) != os.path.abspath(self.directory)
            or os.path.basename(path) not in leaves
        ):
            raise SessionPersistenceError("startup HWM journal leaf refused")
        _assert_recovery_directory_descriptor(self.descriptor, self.identity)
        _assert_recovery_directory(self.directory, self.identity)
        root = os.fstat(self.descriptor)
        if root.st_uid != os.getuid() or root.st_mode & 0o077:
            raise SessionPersistenceError("startup HWM journal root is not private")
        if session_lifecycle.is_blocked_or_tombstoned(self.session_id):
            raise SessionPersistenceError("startup HWM journal publication cancelled")

        def named_state():
            return os.stat("session.json", dir_fd=self.descriptor, follow_symlinks=False)

        def generation(metadata):
            return (
                metadata.st_dev, metadata.st_ino, metadata.st_mode, metadata.st_uid,
                metadata.st_nlink, metadata.st_size, metadata.st_mtime_ns,
                metadata.st_ctime_ns,
            )

        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        with os.fdopen(os.open("session.json", flags, dir_fd=self.descriptor), "rb") as source:
            opened = os.fstat(source.fileno())
            if (
                not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                or opened.st_uid != os.getuid() or opened.st_mode & 0o022
                or not 0 < opened.st_size <= _MAX_RECOVERY_SESSION_STATE_BYTES
                or generation(named_state()) != generation(opened)
            ):
                raise SessionPersistenceError("startup HWM journal state is not private")
            payload = source.read(opened.st_size + 1)
            if len(payload) != opened.st_size:
                raise SessionPersistenceError("startup HWM journal state changed")
            try:
                state = decode_source_object(payload)
            except (ValueError, UnicodeError) as exc:
                raise SessionPersistenceError("startup HWM journal state is invalid") from exc
            if (
                state.get("session_id") != self.session_id
                or state.get("capture_authority_backend") not in (
                    None, capture_durability.CaptureAuthorityBackend.SQLITE_HWM_V1.value
                )
                or "capture_output_budget_policy" in state
            ):
                raise SessionPersistenceError("startup HWM journal state authority conflicts")

            with os.scandir(self.descriptor) as entries:
                for index, entry in enumerate(entries, 1):
                    if (
                        index > 20000 or entry.name == ".session-output-budget.lock"
                        or entry.name.startswith(("capture-sparse-v3", "capture-ledger-"))
                    ):
                        raise SessionPersistenceError("startup HWM journal authority conflicts")
            hwm = os.stat(
                capture_hwm.CAPTURE_HWM_FILENAME,
                dir_fd=self.descriptor, follow_symlinks=False,
            )
            if (
                not stat.S_ISREG(hwm.st_mode) or hwm.st_nlink != 1
                or hwm.st_uid != os.getuid() or hwm.st_mode & 0o022
            ):
                raise SessionPersistenceError("startup HWM journal authority conflicts")
            if (
                generation(os.fstat(source.fileno())) != generation(opened)
                or generation(named_state()) != generation(opened)
            ):
                raise SessionPersistenceError("startup HWM journal state changed")
        _assert_recovery_directory(self.directory, self.identity)
        _assert_recovery_directory_descriptor(self.descriptor, self.identity)


def _append_journal_row(
    path: str, row: dict, *, _startup_hwm_journal: _StartupHwmJournal | None = None,
) -> None:
    """Durably append one JSON object under a serialized write-all lock."""
    _append_journal_rows(path, (row,), _startup_hwm_journal=_startup_hwm_journal)


def _append_journal_rows(
    path: str, rows: tuple[dict, ...] | list[dict], *,
    _startup_hwm_journal: _StartupHwmJournal | None = None,
) -> None:
    """Append complete JSONL records with one durability boundary.

    M2.003/M2.004 (2026-08-02): every append-only journal here was written as
    a bare ``open(path, "a")`` + ``write(json + "\\n")`` + fsync.  That loses
    durably-committed work.  If a previous append was torn (see
    `_journal_tail_is_torn`), the next record is appended directly onto the
    fragment's line -- ``{"job_id": "a", "chan{"job_id": "b", ...}`` -- and
    every reader in this module decodes that line with a single
    ``json.loads``, fails, and skips it.  The row for job ``b`` was written
    and fsynced, `journal_pending_final_job` returned its id, and the live
    path believed the job was durable, yet neither crash recovery, nor Stop,
    nor `post_job_runner.run_finalize` can ever see it again: the utterance
    is silently lost forever, and one unlucky byte-level tear determines
    which.  Emitting a separating newline first makes an unfinished record
    incapable of hiding the record that follows it, which is what makes
    replay depend only on the events that were committed.

    An unterminated final fragment was never committed. It is truncated to the
    last complete newline *under the same process/thread lock as the append*,
    rather than hidden by inserting a newline in front of it. Interior
    corruption remains visible to strict ownership readers. fsync is
    unconditional: returning is the admission proof callers rely on.
    """
    if not rows:
        return
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode("utf-8")
    if _startup_hwm_journal is not None:
        _startup_hwm_journal.fence(path)
    elif os.name == "nt":
        from windows_session_output import append_existing_journal

        try:
            append_existing_journal(path, payload, _MAX_RECOVERY_JOURNAL_BYTES)
        except (ValueError, OSError) as exc:
            raise SessionPersistenceError("Windows journal output custody refused") from exc
        return
    path = os.path.abspath(path)
    directory = os.path.dirname(path) or "."
    dir_fd = (
        _startup_hwm_journal.descriptor if _startup_hwm_journal is not None else None
    )
    lock_authority = {}
    open_location = {}
    leaf = path
    if dir_fd is not None:
        lock_authority["_startup_hwm_journal"] = _startup_hwm_journal
        open_location["dir_fd"] = dir_fd
        leaf = os.path.basename(path)

    def named_leaf():
        if dir_fd is None:
            return os.lstat(path)
        return os.stat(leaf, dir_fd=dir_fd, follow_symlinks=False)
    flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    if dir_fd is not None:
        flags |= os.O_NONBLOCK
    with _journal_file_lock(path, **lock_authority):
        if _startup_hwm_journal is not None:
            _startup_hwm_journal.fence(path)
        # Creation durability is part of the same authority transaction as the
        # row.  Sampling this before the lock (or fsyncing the parent after the
        # lock is released) lets a second writer return success while the first
        # writer's new directory entry is still vulnerable to power loss.
        try:
            admitted = named_leaf()
            existed = True
        except FileNotFoundError:
            admitted = None
            existed = False
        except OSError as exc:
            raise SessionPersistenceError(
                "durable journal could not be inspected"
            ) from exc
        if admitted is not None and (
            not stat.S_ISREG(admitted.st_mode)
            or int(getattr(admitted, "st_reparse_tag", 0) or 0) != 0
            or admitted.st_nlink != 1
            or admitted.st_size < 0
            or admitted.st_size > _MAX_RECOVERY_JOURNAL_BYTES
        ):
            raise SessionPersistenceError(
                "durable journal is not a private regular file"
            )
        open_flags = flags | (0 if existed else os.O_CREAT | os.O_EXCL)
        try:
            if _startup_hwm_journal is not None and not existed:
                # Fence before O_EXCL. A refusal after creation would leave an
                # empty name that cannot safely be unlinked by inode comparison.
                _startup_hwm_journal.fence(path)
            fd = os.open(leaf, open_flags, 0o600, **open_location)
        except OSError as exc:
            raise SessionPersistenceError(
                "durable journal could not be opened"
            ) from exc
        try:
            opened = os.fstat(fd)
            current = named_leaf()
            if (
                not stat.S_ISREG(opened.st_mode)
                or int(getattr(opened, "st_reparse_tag", 0) or 0) != 0
                or opened.st_nlink != 1
                or (dir_fd is not None and (
                    opened.st_uid != os.getuid() or opened.st_mode & 0o022
                ))
                or current.st_dev != opened.st_dev
                or current.st_ino != opened.st_ino
                or (
                    admitted is not None
                    and (
                        admitted.st_dev != opened.st_dev
                        or admitted.st_ino != opened.st_ino
                    )
                )
            ):
                raise SessionPersistenceError(
                    "durable journal is not a private regular file"
                )
            if _startup_hwm_journal is not None and existed:
                _startup_hwm_journal.fence(path)
            end = os.lseek(fd, 0, os.SEEK_END)
            if end:
                os.lseek(fd, end - 1, os.SEEK_SET)
                if os.read(fd, 1) != b"\n":
                    # Find the last committed record boundary. The incomplete
                    # tail is discarded, never promoted into an interior row.
                    scan_end = end
                    last_newline = -1
                    while scan_end > 0 and last_newline < 0:
                        chunk_start = max(0, scan_end - 64 * 1024)
                        os.lseek(fd, chunk_start, os.SEEK_SET)
                        chunk = os.read(fd, scan_end - chunk_start)
                        index = chunk.rfind(b"\n")
                        if index >= 0:
                            last_newline = chunk_start + index
                            break
                        scan_end = chunk_start
                    os.ftruncate(fd, last_newline + 1 if last_newline >= 0 else 0)
                    os.fsync(fd)
            clean_end = os.lseek(fd, 0, os.SEEK_END)
            if clean_end + len(payload) > _MAX_RECOVERY_JOURNAL_BYTES:
                raise SessionPersistenceError("durable journal exceeds its byte bound")
            view = memoryview(payload)
            written = 0
            try:
                while written < len(view):
                    count = os.write(fd, view[written:])
                    if count <= 0:
                        raise OSError("durable journal append was short")
                    written += count
                os.fsync(fd)
            except BaseException:
                # Do not leave this failed attempt as the next append's
                # interior corruption. The prior fsynced prefix is authority.
                os.ftruncate(fd, clean_end)
                os.fsync(fd)
                raise
        finally:
            os.close(fd)
        if not existed:
            if dir_fd is None:
                _fsync_directory(directory)
            else:
                os.fsync(dir_fd)


def _iter_journal_rows(path: str, *, input_opener=None):
    """Yield every complete JSON object durably present in a journal file.

    The common case is one object per line.  A line that does not decode as
    a whole is rescanned for complete objects embedded in it, so a journal
    that was already fused by a torn append BEFORE `_append_journal_row`
    existed (or by a writer this module does not own) still surfaces the
    committed records it contains instead of dropping them.  Truncated
    fragments decode as nothing and are skipped -- they were never fsynced.

    Deterministic by construction: the same bytes always yield the same
    objects in the same order.
    """
    decoder = json.JSONDecoder()
    try:
        with (open(path, encoding="utf-8") if input_opener is None
              else input_opener(Path(path).name)) as handle:
            observed_bytes = 0
            for line in handle:
                if input_opener is not None:
                    observed_bytes += len(line.encode("utf-8"))
                    if observed_bytes > _MAX_RECOVERY_JOURNAL_BYTES:
                        raise SessionPersistenceError("manifest span input bound")
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    row = None
                if isinstance(row, dict):
                    yield row
                    continue
                if row is not None:
                    continue
                index = line.find("{")
                while index != -1:
                    try:
                        recovered, end = decoder.raw_decode(line, index)
                    except ValueError:
                        index = line.find("{", index + 1)
                        continue
                    if isinstance(recovered, dict):
                        yield recovered
                    index = line.find("{", max(end, index + 1))
    except OSError:
        return


def pending_final_has_authoritative_coverage(
    directory: str,
    pending_row: dict,
    *,
    require_pending_row: bool = False,
) -> bool:
    """Prove one pending decode's exact core is durably committed.

    The proof is the union of ``final_asr`` events explicitly bound to the
    pending job id and original core bounds. Attempted calls, done markers and
    unrelated thought spans are never authority.
    """
    job_id = pending_row.get("job_id")
    session_id = pending_row.get("session_id")
    channel = pending_row.get("channel")
    left = pending_row.get("audio_start_sample")
    right = pending_row.get("audio_end_sample")
    if (
        not isinstance(job_id, str)
        or not job_id
        or not isinstance(session_id, str)
        or not session_id
        or channel not in DurableSessionRecorder.CHANNELS
        or not isinstance(left, int)
        or isinstance(left, bool)
        or left < 0
        or not isinstance(right, int)
        or isinstance(right, bool)
        or right < left
    ):
        return False
    if require_pending_row:
        matches = [
            row
            for row in _strict_journal_rows(
                os.path.join(directory, "pending_finals.jsonl")
            )
            if str(row.get("job_id") or "") == job_id
        ]
        if not matches or any(
            row.get("session_id") != session_id
            or row.get("channel") != channel
            or row.get("audio_start_sample") != left
            or row.get("audio_end_sample") != right
            for row in matches
        ):
            return False
    proofs: list[dict] = []
    for row in _strict_journal_rows(os.path.join(directory, "events.jsonl")):
        if (
            row.get("event") != "pending_final_asr_proof"
            or str(row.get("job_id") or "") != job_id
            or row.get("session_id") != session_id
            or row.get("channel") != channel
            or row.get("audio_start_sample") != left
            or row.get("audio_end_sample") != right
        ):
            continue
        if (
            not str(row.get("text") or "").strip()
            or not isinstance(row.get("text_sha256"), str)
            or row["text_sha256"]
            != hashlib.sha256(str(row["text"]).encode("utf-8")).hexdigest()
        ):
            return False
        proofs.append(row)
    if not proofs:
        return False
    canonical = proofs[0]
    return all(
        row.get("text_sha256") == canonical.get("text_sha256")
        and row.get("language") == canonical.get("language")
        for row in proofs
    )


_StrictJournalPrefixes = dict[str, tuple[bytes, list[dict]]]
_MAX_CACHED_JOURNAL_BYTES = 8 * 1024 * 1024


def _strict_journal_rows(
    path: str, *, _startup_hwm_journal: _StartupHwmJournal | None = None,
    journal_prefixes: _StrictJournalPrefixes | None = None,
) -> list[dict]:
    """Read committed JSONL for ownership decisions; corruption is fatal."""
    lock_authority = {}
    open_location = {}
    leaf = path
    if _startup_hwm_journal is not None:
        lock_authority["_startup_hwm_journal"] = _startup_hwm_journal
        open_location["dir_fd"] = _startup_hwm_journal.descriptor
        leaf = os.path.basename(path)

    def named_leaf():
        if not open_location:
            return os.lstat(path)
        return os.stat(leaf, follow_symlinks=False, **open_location)

    with _journal_file_lock(path, **lock_authority):
        if _startup_hwm_journal is not None:
            _startup_hwm_journal.fence(path, for_read=True)
        try:
            admitted = named_leaf()
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise SessionPersistenceError(
                "durable ownership journal could not be inspected"
            ) from exc
        if (
            not stat.S_ISREG(admitted.st_mode)
            or int(getattr(admitted, "st_reparse_tag", 0) or 0) != 0
            or admitted.st_nlink != 1
            or (open_location and (
                admitted.st_uid != os.getuid() or admitted.st_mode & 0o022
            ))
            or admitted.st_size < 0
            or admitted.st_size > _MAX_RECOVERY_JOURNAL_BYTES
        ):
            raise SessionPersistenceError(
                "durable ownership journal is not a private bounded file"
            )
        descriptor = -1
        try:
            flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            flags |= getattr(os, "O_NOFOLLOW", 0)
            if open_location:
                flags |= os.O_NONBLOCK
            descriptor = os.open(leaf, flags, **open_location)
            before = os.fstat(descriptor)
            if (
                not stat.S_ISREG(before.st_mode)
                or int(getattr(before, "st_reparse_tag", 0) or 0) != 0
                or before.st_nlink != 1
                or (open_location and (
                    before.st_uid != os.getuid() or before.st_mode & 0o022
                ))
                or before.st_size < 0
                or before.st_size > _MAX_RECOVERY_JOURNAL_BYTES
                or before.st_dev != admitted.st_dev
                or before.st_ino != admitted.st_ino
            ):
                raise SessionPersistenceError(
                    "durable ownership journal is not a private bounded file"
                )
            payload_buffer = bytearray()
            while len(payload_buffer) < before.st_size:
                block = os.read(descriptor, before.st_size - len(payload_buffer))
                if not block:
                    break
                payload_buffer.extend(block)
            after = os.fstat(descriptor)
            try:
                current = named_leaf()
            except OSError as exc:
                raise SessionPersistenceError(
                    "durable ownership journal changed while it was read"
                ) from exc
            stable_fields = (
                "st_dev",
                "st_ino",
                "st_mode",
                "st_nlink",
                "st_size",
                "st_mtime_ns",
                "st_ctime_ns",
            )
            if (
                len(payload_buffer) != before.st_size
                or any(
                    getattr(after, field) != getattr(before, field)
                    for field in stable_fields
                )
                or any(
                    getattr(current, field) != getattr(after, field)
                    for field in stable_fields
                    # Windows: lstat reports creation time, fstat change time.
                    if os.name != "nt" or field != "st_ctime_ns"
                )
            ):
                raise SessionPersistenceError(
                    "durable ownership journal changed while it was read"
                )
            payload = bytes(payload_buffer)
        except SessionPersistenceError:
            raise
        except OSError as exc:
            raise SessionPersistenceError(
                "durable ownership journal could not be read"
            ) from exc
        finally:
            if descriptor >= 0:
                with contextlib.suppress(OSError):
                    os.close(descriptor)
    if payload and not payload.endswith(b"\n"):
        newline = payload.rfind(b"\n")
        payload = payload[: newline + 1] if newline >= 0 else b""
    rows: list[dict] = []
    suffix = payload
    if journal_prefixes is not None:
        cached = journal_prefixes.get(path)
        # Compare the complete bytes read under the normal custody checks.
        # Only newline-terminated prefixes can survive an interrupted append.
        if cached is not None and payload.startswith(cached[0]):
            prefix, prefix_rows = cached
            rows.extend(prefix_rows)
            suffix = payload[len(prefix):]
    for raw in suffix.splitlines():
        if not raw.strip():
            continue
        try:
            row = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SessionPersistenceError(
                "durable ownership journal is malformed"
            ) from exc
        if not isinstance(row, dict):
            raise SessionPersistenceError("durable ownership journal row is invalid")
        rows.append(row)
    if journal_prefixes is not None:
        retained_bytes = sum(
            len(prefix) for other_path, (prefix, _) in journal_prefixes.items()
            if other_path != path
        )
        if retained_bytes + len(payload) <= _MAX_CACHED_JOURNAL_BYTES:
            journal_prefixes[path] = (payload, rows)
        else:
            journal_prefixes.pop(path, None)
    return rows


@contextlib.contextmanager
def _pending_final_ownership_lock(
    directory: str,
    *,
    timeout_sec: float | None = None,
    _startup_hwm_journal: _StartupHwmJournal | None = None,
):
    """Serialize the multi-file P -> proof -> terminal -> done protocol.

    The individual JSONL locks prevent torn rows.  This session-scoped lock is
    the transaction boundary that prevents a strict fold from observing a
    terminal/done row without the earlier pending/proof row whose authority it
    consumes.
    """
    # Startup recovery may deliberately pass /dev/fd/N or /proc/self/fd/N so
    # every legacy pathname operation remains rooted in a held session inode.
    # Resolving that path back to a mutable directory name would discard the
    # containment guarantee we acquired before invoking the worker.
    if not _is_descriptor_recovery_path(directory):
        directory = os.path.realpath(directory)
    lock_authority = {}
    if _startup_hwm_journal is not None:
        lock_authority["_startup_hwm_journal"] = _startup_hwm_journal
    with _journal_file_lock(
        os.path.join(directory, ".pending_final_ownership"),
        timeout_sec=timeout_sec, **lock_authority,
    ):
        yield


def _append_pending_final_ownership_row(
    directory: str,
    filename: str,
    row: dict,
    *,
    lock_held: bool = False,
    _startup_hwm_journal: _StartupHwmJournal | None = None,
) -> None:
    def append() -> None:
        if _startup_hwm_journal is None:
            _append_journal_row(os.path.join(directory, filename), row)
        else:
            _append_journal_row(
                os.path.join(directory, filename), row,
                _startup_hwm_journal=_startup_hwm_journal,
            )

    if lock_held:
        append()
    else:
        with _pending_final_ownership_lock(directory):
            append()


_DEFERRED_OWNER_FIELDS = (
    "job_id",
    "session_id",
    "channel",
    "audio_start_sample",
    "audio_end_sample",
    "text_sha256",
    "audio_sha256",
    "language",
    "direction",
)


def _join_authoritative_fragments(left: str, right: str) -> str:
    """Mirror main._join_fragments without creating the main/module cycle."""
    a, b = (left or "").strip(), (right or "").strip()
    if not a:
        return b
    if not b:
        return a

    def is_cjk(ch: str) -> bool:
        value = ord(ch)
        return (
            0xAC00 <= value <= 0xD7A3
            or 0x1100 <= value <= 0x11FF
            or 0x3130 <= value <= 0x318F
            or 0x4E00 <= value <= 0x9FFF
            or 0x3040 <= value <= 0x30FF
        )

    def is_hangul(ch: str) -> bool:
        return 0xAC00 <= ord(ch) <= 0xD7A3

    if is_hangul(a[-1]) and is_hangul(b[0]):
        return a + " " + b
    if is_cjk(a[-1]) and is_cjk(b[0]):
        return a + b
    return a + " " + b


def _deferred_owner_manifest_digest(row: dict) -> str | None:
    """Validate/hash the immutable ordered P -> deferred-MT manifest."""
    pending_ids = row.get("pending_final_job_ids") or []
    proofs = row.get("pending_final_proofs") or []
    if not pending_ids and not proofs:
        if row.get("pending_final_proof_digest") is not None:
            raise SessionPersistenceError(
                "authoritative MT owner digest has no manifest"
            )
        return None
    if (
        not isinstance(pending_ids, list)
        or not isinstance(proofs, list)
        or len(pending_ids) != len(proofs)
        or len(set(pending_ids)) != len(pending_ids)
    ):
        raise SessionPersistenceError("authoritative MT owner manifest is invalid")
    session_id = row.get("session_id")
    channel = row.get("channel")
    language = row.get("language")
    direction = row.get("direction")
    if (
        not isinstance(session_id, str)
        or not session_id
        or channel not in DurableSessionRecorder.CHANNELS
        or not isinstance(language, str)
        or not language
        or not isinstance(direction, str)
        or not direction
    ):
        raise SessionPersistenceError("authoritative MT owner policy is invalid")
    canonical: list[dict] = []
    prior_end = -1
    for pending_id, proof in zip(pending_ids, proofs):
        if (
            not isinstance(pending_id, str)
            or not pending_id
            or not isinstance(proof, dict)
            or proof.get("job_id") != pending_id
        ):
            raise SessionPersistenceError("authoritative MT owner identity is invalid")
        item = {field: proof.get(field) for field in _DEFERRED_OWNER_FIELDS}
        left = item["audio_start_sample"]
        right = item["audio_end_sample"]
        if (
            item["session_id"] != session_id
            or item["channel"] != channel
            or not isinstance(left, int)
            or isinstance(left, bool)
            or left < 0
            or not isinstance(right, int)
            or isinstance(right, bool)
            or right <= left
            or left < prior_end
            or not isinstance(item["text_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", item["text_sha256"])
            or not isinstance(item["audio_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", item["audio_sha256"])
            or item["language"] != language
            or item["direction"] != direction
        ):
            raise SessionPersistenceError("authoritative MT owner proof is invalid")
        canonical.append(item)
        prior_end = right
    digest = hashlib.sha256(
        json.dumps(
            canonical,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if row.get("pending_final_proof_digest") != digest:
        raise SessionPersistenceError(
            "authoritative MT owner manifest digest is invalid"
        )
    return digest


def _deferred_source_digest(row: dict, owner_digest: str | None) -> str:
    digest = hashlib.sha256()
    digest.update(str(row.get("text") or "").encode("utf-8"))
    digest.update(b"\x00")
    digest.update(str(row.get("direction") or "").encode("utf-8"))
    if owner_digest:
        digest.update(b"\x00")
        digest.update(owner_digest.encode("ascii"))
    completion_contract = row.get("completion_contract")
    if completion_contract:
        # The marker is intentionally part of the frozen source digest. If a
        # field-stripping writer turns a v1 admission into a legacy-looking
        # row, the row becomes invalid instead of regaining id-only completion
        # semantics.
        digest.update(b"\x00")
        digest.update(str(completion_contract).encode("ascii"))
    return digest.hexdigest()


def _deferred_immutable_row(row: dict) -> dict:
    """Compare the closed semantic schema, not worker retry annotations."""
    authority_fields = {
        "job_id",
        "id",
        "thought_id",
        "session_id",
        "channel",
        "kind",
        "text",
        "language",
        "direction",
        "speaker",
        "speakerColor",
        "speaker_provisional",
        "audio_start",
        "audio_end",
        "cut_reason",
        "flush_reason",
        "partial_skips",
        "avg_logprob",
        "no_speech_prob",
        "draft_text_snapshot",
        "trace_ids",
        "eos_t",
        "speech_end_t",
        "gate_ms",
        "stt_done",
        "stt_ms",
        "enq_t",
        "durable_admission",
        "source_digest",
        "pending_final_job_ids",
        "pending_final_proofs",
        "pending_final_proof_digest",
        "completion_contract",
        "asr_lineage",
        "asr_lineage_digest",
    }
    return {key: row.get(key) for key in authority_fields}


def _validate_pending_final_asr_proof(row: dict, pending: dict, exact_audio_digest) -> None:
    job_id = row.get("job_id")
    text = row.get("text")
    digest = row.get("text_sha256")
    audio_digest = row.get("audio_sha256")
    if (
        not isinstance(text, str)
        or not text.strip()
        or not isinstance(digest, str)
        or digest != hashlib.sha256(text.encode("utf-8")).hexdigest()
        or not isinstance(audio_digest, str)
        or (exact_audio_digest is None and not re.fullmatch(r"[0-9a-f]{64}", audio_digest))
        or (exact_audio_digest is not None and audio_digest != exact_audio_digest(
            str(pending["channel"]),
            int(pending["audio_start_sample"]),
            int(pending["audio_end_sample"]),
        ))
    ):
        raise SessionPersistenceError(
            "pending-final ASR proof content is invalid"
        )
    lineage_fields_present = "decoder_text" in row or "asr_decision" in row
    if lineage_fields_present:
        try:
            asr_lineage.fragment(
                pending_final_job_id=str(job_id),
                fragment_id=str(pending.get("utterance_id") or job_id),
                decoder_text=row.get("decoder_text"),
                accepted_text=text,
                decision=row.get("asr_decision"),
            )
        except asr_lineage.ASRLineageError as exc:
            raise SessionPersistenceError(
                "pending-final ASR proof lineage is invalid"
            ) from exc


def _pending_final_journal_generation(value) -> tuple:
    return tuple(getattr(value, key) for key in
        ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns", "st_mode", "st_uid", "st_nlink"))


def _read_pending_final_snapshot_audio(directory, channel, left, right, *, expected_digest, deadline, recorder):
    """The FIRST and only PCM read on the optional exact-snapshot proof path."""
    def budget():
        if (type(deadline) not in (int, float) or not math.isfinite(deadline)
            or time.monotonic() >= deadline):
            raise SessionPersistenceError("pending-final ASR snapshot original deadline expired")
    budget()
    if (channel not in DurableSessionRecorder.CHANNELS
        or type(left) is not int or type(right) is not int or left < 0 or right <= left
        or right-left > 16000*120 or type(expected_digest) is not str
        or not re.fullmatch(r"[0-9a-f]{64}", expected_digest)):
        raise SessionPersistenceError("pending-final ASR snapshot range or digest is invalid")
    path = os.path.join(directory, f"{channel}.pcm")
    def generation(value):
        if (not stat.S_ISREG(value.st_mode) or value.st_nlink != 1
            or int(getattr(value, "st_reparse_tag", 0) or 0) != 0
            or (hasattr(os, "getuid") and value.st_uid != os.getuid())
            or value.st_mode & 0o022 or value.st_size < right*2 or value.st_size % 2):
            raise SessionPersistenceError("pending-final ASR snapshot source is not private exact PCM")
        return _pending_final_journal_generation(value)
    live = (getattr(recorder, "session_id", None) == os.path.basename(directory)
            and getattr(recorder, "dir", None) == directory)
    with (recorder._audio_append_lock if live else contextlib.nullcontext()):
        descriptor = None
        try:
            budget()
            if live:
                writer = recorder._pcm_files.get(channel)
                if writer is None or writer.closed:
                    raise SessionPersistenceError("pending-final ASR snapshot retained writer unavailable")
                writer.flush()
            budget()
            admitted = generation(os.lstat(path))
            if live:
                count = recorder._sample_counts.get(channel)
                if (recorder._sealed or recorder._audio_quiesced or type(count) is not int
                    or count < right or writer.tell() != count*2 or admitted[2] != count*2
                    or generation(os.fstat(writer.fileno())) != admitted):
                    raise SessionPersistenceError("pending-final ASR snapshot retained writer changed")
            budget()
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
            os.set_inheritable(descriptor, False)
            if (generation(os.fstat(descriptor)) != admitted or generation(os.lstat(path)) != admitted):
                raise SessionPersistenceError("pending-final ASR snapshot source generation changed")
            budget()
            size = (right-left)*2
            raw = bytearray(size)
            offset = 0
            while offset < size:
                budget()
                block = os.pread(descriptor, min(65536,size-offset), left*2+offset)
                if not block:
                    raise SessionPersistenceError("pending-final ASR snapshot source was truncated")
                raw[offset:offset+len(block)] = block
                offset += len(block)
            if (generation(os.fstat(descriptor)) != admitted or generation(os.lstat(path)) != admitted
                or (live and (writer.closed or recorder._pcm_files.get(channel) is not writer
                    or recorder._sample_counts.get(channel) != count or recorder._sealed
                    or recorder._audio_quiesced or generation(os.fstat(writer.fileno())) != admitted))):
                raise SessionPersistenceError("pending-final ASR snapshot source generation changed")
            if hashlib.sha256(raw).hexdigest() != expected_digest:
                raise SessionPersistenceError("pending-final ASR snapshot audio changed before proof")
            budget()
            return bytes(raw)
        except (OSError, ValueError) as error:
            raise SessionPersistenceError("pending-final ASR snapshot source could not be proved") from error
        finally:
            if descriptor is not None:
                os.close(descriptor)


def _pending_final_proof_admission_unlocked(
    directory: str, job_id: str, *, target_audio=None, max_audio_samples: int | None = None,
) -> dict:
    """Read target authority, never grant recovery/MT terminal coverage.

    All consulted JSONL is strict. Historical PCM/artifact validation remains
    the global recovery/close fold's job; only current target PCM is consumed.
    A retirement marker refuses admission without granting it terminal credit.
    """
    with open(os.path.join(directory, "session.json"), encoding="utf-8") as handle:
        state = json.load(handle)
    if not isinstance(state, dict) or state.get("session_id") != os.path.basename(directory):
        raise SessionPersistenceError("pending-final session directory identity is invalid")
    pending_rows = _strict_journal_rows(os.path.join(directory, "pending_finals.jsonl"))
    events_path = os.path.join(directory, "events.jsonl")
    def events_generation():
        try:
            return _pending_final_journal_generation(os.lstat(events_path))
        except FileNotFoundError:
            return None
    generation = events_generation()
    events = _strict_journal_rows(events_path)
    if events_generation() != generation:
        raise SessionPersistenceError("pending-final winner journal changed while selected")
    done_rows = _strict_journal_rows(os.path.join(directory, "pending_finals.done.jsonl"))
    # Parse unrelated durable journals for committed JSONL corruption, without
    # hydrating unrelated MT artifacts or hashing historical audio.
    _strict_journal_rows(os.path.join(directory, DEFERRED_JOBS_JOURNAL))
    _strict_journal_rows(os.path.join(directory, DEFERRED_JOBS_DONE_JOURNAL))
    pending = None
    identity = ("session_id", "channel", "utterance_id", "audio_start_sample", "audio_end_sample")
    for row in pending_rows:
        if row.get("job_id") != job_id:
            continue
        left, right = row.get("audio_start_sample"), row.get("audio_end_sample")
        if (row.get("session_id") != state["session_id"]
            or row.get("channel") not in DurableSessionRecorder.CHANNELS
            or not isinstance(left, int) or isinstance(left, bool) or left < 0
            or not isinstance(right, int) or isinstance(right, bool) or right <= left):
            raise SessionPersistenceError("pending-final exact bounds or identity are invalid")
        if pending is not None and any(pending.get(key) != row.get(key) for key in identity):
            raise SessionPersistenceError("pending-final ownership rows conflict")
        if pending is None:
            pending = row
    if pending is None:
        raise SessionPersistenceError("pending-final ASR proof does not match its durable owner")
    left, right = pending["audio_start_sample"], pending["audio_end_sample"]
    if max_audio_samples is not None and right - left > max_audio_samples:
        raise SessionPersistenceError("pending-final audio exceeds the proof read bound")
    channel = pending["channel"]
    pcm_path = os.path.join(directory, f"{channel}.pcm")
    if target_audio is None:
        size = os.path.getsize(pcm_path)
        if size % 2 or right > size // 2:
            raise SessionPersistenceError("pending-final exact bounds exceed canonical PCM")
    # An overlapping distinct owner cannot authorize this target.
    for row in pending_rows:
        if row.get("job_id") == job_id or row.get("channel") != channel:
            continue
        other_left, other_right = row.get("audio_start_sample"), row.get("audio_end_sample")
        if isinstance(other_left, int) and isinstance(other_right, int) and left < other_right and right > other_left:
            raise SessionPersistenceError("distinct pending-final ownership ranges overlap")
    retired = any(row.get("job_id") == job_id for row in done_rows)
    for row in events:
        if row.get("job_id") != job_id:
            continue
        if row.get("event") in {"pending_final_committed", "pending_final_terminal"}:
            if any(row.get(key) != pending.get(key) for key in
                   ("session_id", "channel", "audio_start_sample", "audio_end_sample")):
                raise SessionPersistenceError("pending-final terminal proof bounds are invalid")
            retired = True
    if retired:
        return {"pending": pending, "winner": None, "retired": True, "events_generation": generation}
    if target_audio is None:
        with open(pcm_path, "rb") as handle:
            handle.seek(left * 2)
            raw = handle.read((right - left) * 2)
        if len(raw) != (right - left) * 2:
            raise SessionPersistenceError("pending-final ASR proof audio is shorter than its owner")
        audio_digest = hashlib.sha256(raw).hexdigest()
    else:
        # Private caller supplies the strict actual reader, never an ordinary
        # pathname fallback before snapshot limit/deadline/source admission.
        audio_digest = target_audio(channel, left, right)
    winner = None
    for row in events:
        if row.get("job_id") != job_id or row.get("event") != "pending_final_asr_proof":
            continue
        if any(row.get(key) != pending.get(key) for key in
               ("session_id", "channel", "audio_start_sample", "audio_end_sample")):
            raise SessionPersistenceError("pending-final ASR proof has no exact pending owner")
        _validate_pending_final_asr_proof(row, pending, lambda *_: audio_digest)
        if winner is not None and any(winner.get(key) != row.get(key) for key in
                ("text_sha256", "audio_sha256", "language", "direction", "decoder_text", "asr_decision")):
            raise SessionPersistenceError("pending-final ASR proofs conflict")
        winner = row
    return {
        "pending": pending, "winner": winner, "retired": False, "events_generation": generation,
        "audio_sha256": audio_digest,
    }


def _valid_unsupported_language_evidence(evidence: object, threshold: object) -> bool:
    if not isinstance(evidence, dict) or set(evidence) != {
        "mechanism", "top_language", "ko_en_probability_mass",
    }:
        return False
    top = evidence["top_language"]
    mass = evidence["ko_en_probability_mass"]
    return (
        evidence["mechanism"] == "probabilities"
        and isinstance(top, str) and re.fullmatch(r"[a-z]{2,3}", top) is not None
        and top not in {"ko", "en"}
        and type(mass) in (float, int) and type(threshold) in (float, int)
        and 0 <= mass <= threshold <= 1
    )


def _unsupported_language_proof_fields(evidence: object, gate: object) -> dict | None:
    if not isinstance(evidence, dict) or not isinstance(gate, dict) or gate.get("quarantined") is not True:
        return None
    language_evidence = {
        key: evidence.get(key) for key in ("mechanism", "top_language", "ko_en_probability_mass")
    }
    threshold = gate.get("ko_en_mass_threshold")
    if not _valid_unsupported_language_evidence(language_evidence, threshold):
        return None
    return {"language_evidence": language_evidence, "ko_en_mass_threshold": threshold}


def _unsupported_split_offsets(raw: bytes) -> list[int]:
    """Find up to three short pauses inside an otherwise skipped utterance."""
    from vad_silero import SileroPolicyRefused, SileroStreamVAD

    vad = SileroStreamVAD(hangover_ms=160, adaptive_enabled=False)
    if not vad.available:
        return []
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    cuts = []
    minimum_child = 8000
    prior = 0
    for start in range(0, len(audio), 640):
        end = min(len(audio), start + 640)
        try:
            transition = vad.update(audio[start:end])
        except SileroPolicyRefused:
            return []
        if (
            transition["speech_ended"]
            and end - prior >= minimum_child
            and len(audio) - end >= minimum_child
        ):
            cuts.append(end)
            prior = end
            if len(cuts) == 3:
                break
    return cuts


def _replace_pending_final_with_children_unlocked(directory, pending_path, pending, cuts):
    """Publish all replacement audio ranges while holding the pending-final lock."""
    job_id = pending["job_id"]
    start, end = pending["audio_start_sample"], pending["audio_end_sample"]
    bounds = [start, *(start + cut for cut in cuts), end]
    children = [
        {
            **pending,
            "job_id": f"{job_id}:part:{index}",
            "utterance_id": f"{pending['utterance_id']}:part:{index}",
            "audio_start_sample": left,
            "audio_end_sample": right,
            "audio_start": left / 16000,
            "audio_end": right / 16000,
        }
        for index, (left, right) in enumerate(zip(bounds, bounds[1:]))
    ]
    rows = _strict_journal_rows(pending_path)
    ids = {row.get("job_id") for row in rows}
    if any(child["job_id"] in ids for child in children):
        raise SessionPersistenceError("unsupported split recovery identity conflicts")
    # Readers must see the parent or all children. The owner
    # has neither an ASR proof nor a terminal disposition.
    updated = [
        replacement
        for row in rows
        for replacement in (children if row.get("job_id") == job_id else [row])
    ]
    payload = "".join(json.dumps(row) + "\n" for row in updated).encode("utf-8")
    handle = tempfile.NamedTemporaryFile(dir=directory, delete=False)
    try:
        if os.name == "nt":  # its file inherits the folder's access
            handle.close()
            _private_temporary(handle.name)
            handle = open(handle.name, "r+b")
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, pending_path)
        _fsync_directory(directory)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(handle.name)
    return children


def split_pending_final_for_recovery(directory, job_id, cut, expected_audio_sha256):
    """Requeue both parts of one authenticated mixed-language recovery range."""
    if type(cut) is not int:
        return []
    pending_path = os.path.join(directory, "pending_finals.jsonl")
    with _pending_final_ownership_lock(directory):
        ownership = _pending_final_proof_admission_unlocked(
            directory, job_id, max_audio_samples=120 * 16000
        )
        if ownership["retired"] or ownership["winner"] is not None:
            return []
        if ownership["audio_sha256"] != expected_audio_sha256:
            raise SessionPersistenceError("mixed-language audio changed before recovery split")
        pending = ownership["pending"]
        length = pending["audio_end_sample"] - pending["audio_start_sample"]
        if length > 12 * 16000 or not 8000 <= cut <= length - 8000:
            return []
        return _replace_pending_final_with_children_unlocked(
            directory, pending_path, pending, [cut]
        )


_PendingFinalAudioProofs = dict[
    tuple[str, int, int], tuple[tuple, str, bool | None, bool | None]
]

# A `proven_no_speech` terminal is re-derived from canonical PCM on every fold.
# `digital_silence` is exact zeros; `low_energy_silence` is audio in which no
# 30 ms frame reaches the live acoustic gate's absolute RMS floor
# (vad.analyze_voiced_audio min_rms, about -50 dBFS), so that gate could never
# have admitted a word from it. Anything louder stays replayable.
_NO_SPEECH_PROOF_REASONS = frozenset({"digital_silence", "low_energy_silence"})
LOW_ENERGY_SILENCE_FRAME_SAMPLES = 16000 * 30 // 1000
LOW_ENERGY_SILENCE_MAX_FRAME_RMS = 0.0032


def _pcm_is_low_energy_silence(raw: bytes) -> bool:
    samples = np.frombuffer(raw, dtype="<i2")
    if not samples.size:
        return False
    audio = samples.astype(np.float32) / 32768.0
    limit = LOW_ENERGY_SILENCE_MAX_FRAME_RMS ** 2
    whole = audio.size // LOW_ENERGY_SILENCE_FRAME_SAMPLES * LOW_ENERGY_SILENCE_FRAME_SAMPLES
    if whole:
        frames = audio[:whole].reshape(-1, LOW_ENERGY_SILENCE_FRAME_SAMPLES)
        if bool((np.square(frames).mean(axis=1) >= limit).any()):
            return False
    tail = audio[whole:]
    return not (tail.size and float(np.square(tail).mean()) >= limit)


FOLD_LOG_MIN_SEC = 1.0


def _timed_fold(fold):
    """Log a slow ownership fold with the two callers above it, so a run shows
    which path folds again and again (no content, names and seconds only)."""
    @functools.wraps(fold)
    def timed(*args, **kwargs):
        began = time.monotonic()
        try:
            return fold(*args, **kwargs)
        finally:
            took = time.monotonic() - began
            if took >= FOLD_LOG_MIN_SEC:
                frame = sys._getframe(1)
                callers = []
                while frame is not None and len(callers) < 3:
                    callers.append(f"{frame.f_code.co_name}:{frame.f_lineno}")
                    frame = frame.f_back
                print(f"[fold] ownership fold {took:.1f}s <- {' <- '.join(callers)}", flush=True)
    return timed


@_timed_fold
def _fold_pending_final_ownership_unlocked(
    directory: str,
    *,
    expected_session_id: str | None = None,
    completion_session: tuple[str, tuple[int, int]] | None = None,
    _startup_hwm_journal: _StartupHwmJournal | None = None,
    include_mt_completions: bool = True,
    transfer_mt_job_id: str | None = None,
    unresolved_mt_job_id: str | None = None,
    system_echo_only: bool = False,
    audio_proofs: _PendingFinalAudioProofs | None = None,
    journal_prefixes: _StrictJournalPrefixes | None = None,
) -> dict:
    """Strict, identity-bound fold of pending/done/terminal ownership.

    Exact-sample rows participate in the capture-processing liability
    protocol. A ``done`` marker is bookkeeping only and can never retire one;
    it needs a matching durable terminal proof. Legacy float-only rows retain
    their historical done-marker behavior because no OPEN interval delegated
    ownership to them.

    Speech-only callers still verify MT admissions and journal identities.
    They omit the proof and verdict for completed MT projections.

    A live transfer checks PCM for every owner of its selected MT admission.
    It still checks journal structure and ownership across the session, but
    returns only evidence usable for that transfer.

    A replay check for one unresolved MT admission verifies that result's
    completion markers and returns only the selected admission.

    Echo recovery needs only system ranges backed by a durable result.
    It checks every completion marker's identity and proves system projections.
    """
    if transfer_mt_job_id is not None:
        include_mt_completions = False
    if not _is_descriptor_recovery_path(directory):
        directory = os.path.realpath(directory)
    pending_path = os.path.join(directory, "pending_finals.jsonl")
    done_path = os.path.join(directory, "pending_finals.done.jsonl")
    events_path = os.path.join(directory, "events.jsonl")
    has_ownership_rows = any(
        os.path.exists(path)
        for path in (
            pending_path,
            done_path,
            events_path,
        )
    )
    expected_session_id = expected_session_id or os.path.basename(directory)
    if has_ownership_rows:
        try:
            with open(
                os.path.join(directory, "session.json"), encoding="utf-8"
            ) as handle:
                state = json.load(handle)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SessionPersistenceError(
                "pending-final session identity is unavailable"
            ) from exc
        if (
            not isinstance(state, dict)
            or state.get("session_id") != expected_session_id
        ):
            raise SessionPersistenceError(
                "pending-final session directory identity is invalid"
            )

    pcm_sizes: dict[str, int] = {}

    def pcm_sample_count(channel: str) -> int:
        if channel in pcm_sizes:
            return pcm_sizes[channel]
        try:
            size = os.path.getsize(os.path.join(directory, f"{channel}.pcm"))
        except OSError:
            size = 0
        if size % 2:
            raise SessionPersistenceError(
                "pending-final canonical PCM has a misaligned tail"
            )
        pcm_sizes[channel] = size // 2
        return pcm_sizes[channel]

    def read_exact_audio(channel: str, left: int, right: int, *, generation=None) -> bytes:
        path = os.path.join(directory, f"{channel}.pcm")
        expected = (right - left) * 2
        try:
            with open(path, "rb") as handle:
                if generation is not None and (
                    _pending_final_journal_generation(os.fstat(handle.fileno())) != generation
                ):
                    raise SessionPersistenceError("pending-final canonical PCM changed during proof")
                handle.seek(left * 2)
                raw = handle.read(expected)
                if generation is not None and (
                    _pending_final_journal_generation(os.fstat(handle.fileno())) != generation
                ):
                    raise SessionPersistenceError("pending-final canonical PCM changed during proof")
        except OSError as exc:
            raise SessionPersistenceError(
                "pending-final terminal audio is unavailable"
            ) from exc
        if len(raw) != expected:
            raise SessionPersistenceError(
                "pending-final terminal audio is shorter than its proof"
            )
        return raw

    pcm_generations: dict[str, tuple] = {}

    def pcm_generation(path: str) -> tuple:
        try:
            return _pending_final_journal_generation(os.stat(path))
        except OSError as exc:
            raise SessionPersistenceError("pending-final proof audio is unavailable") from exc

    def exact_audio_proof(channel: str, left: int, right: int, *, check_silence=False):
        generation = None
        # Windows st_ctime can be creation time, so it cannot invalidate this cache.
        if audio_proofs is not None and os.name == "posix":
            path = os.path.join(directory, f"{channel}.pcm")
            if path not in pcm_generations:
                pcm_generations[path] = pcm_generation(path)
            generation = pcm_generations[path]
            key = (path, left, right)
            cached = audio_proofs.get(key)
            if cached is not None and cached[0] == generation:
                _, digest, silent, quiet = cached
                if not check_silence or silent is not None:
                    return digest, silent, quiet
        raw = read_exact_audio(channel, left, right, generation=generation)
        digest = hashlib.sha256(raw).hexdigest()
        silent = raw.count(b"\0") == len(raw) if check_silence else None
        quiet = _pcm_is_low_energy_silence(raw) if check_silence else None
        if generation is not None:
            audio_proofs[key] = (generation, digest, silent, quiet)
        return digest, silent, quiet

    def exact_audio_digest(channel: str, left: int, right: int) -> str:
        return exact_audio_proof(channel, left, right)[0]

    def rows(path):
        if journal_prefixes is not None:
            return _strict_journal_rows(
                path, _startup_hwm_journal=_startup_hwm_journal, journal_prefixes=journal_prefixes,
            )
        if _startup_hwm_journal is None:
            return _strict_journal_rows(path)
        return _strict_journal_rows(path, _startup_hwm_journal=_startup_hwm_journal)

    pending_by_id: dict[str, dict] = {}
    pending_order: list[str] = []
    exact_spans: dict[str, list[tuple[int, int, str]]] = {
        channel: [] for channel in DurableSessionRecorder.CHANNELS
    }
    for row in rows(pending_path):
        job_id = row.get("job_id")
        session_id = row.get("session_id")
        channel = row.get("channel")
        if (
            not isinstance(job_id, str)
            or not job_id
            or not isinstance(session_id, str)
            or not session_id
            or channel not in DurableSessionRecorder.CHANNELS
        ):
            raise SessionPersistenceError("pending-final ownership identity is invalid")
        left = row.get("audio_start_sample")
        right = row.get("audio_end_sample")
        exact = left is not None or right is not None
        if exact and (
            not isinstance(left, int)
            or isinstance(left, bool)
            or left < 0
            or not isinstance(right, int)
            or isinstance(right, bool)
            or right <= left
        ):
            raise SessionPersistenceError("pending-final exact bounds are invalid")
        if exact:
            if session_id != expected_session_id:
                raise SessionPersistenceError(
                    "pending-final row session identity is invalid"
                )
            if right > pcm_sample_count(channel):
                raise SessionPersistenceError(
                    "pending-final exact bounds exceed canonical PCM"
                )
        prior = pending_by_id.get(job_id)
        identity_fields = (
            "session_id",
            "channel",
            "utterance_id",
            "audio_start_sample",
            "audio_end_sample",
        )
        if prior is not None and any(
            prior.get(field) != row.get(field) for field in identity_fields
        ):
            raise SessionPersistenceError("pending-final ownership rows conflict")
        if prior is None:
            pending_order.append(job_id)
            pending_by_id[job_id] = row
            if exact:
                exact_spans[channel].append((left, right, job_id))

    for channel, spans in exact_spans.items():
        prior_right = -1
        for left, right, _job_id in sorted(spans):
            if left < prior_right:
                raise SessionPersistenceError(
                    "distinct pending-final ownership ranges overlap"
                )
            prior_right = right

    done_ids: set[str] = set()
    for row in rows(done_path):
        job_id = row.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            raise SessionPersistenceError("pending-final done identity is invalid")
        if job_id not in pending_by_id:
            raise SessionPersistenceError(
                "pending-final done has no matching pending row"
            )
        done_ids.add(job_id)

    deferred_by_id: dict[str, dict] = {}
    deferred_owner_manifests: dict[str, list[dict]] = {}
    delegated_by_pending: dict[str, str] = {}
    for row in rows(os.path.join(directory, DEFERRED_JOBS_JOURNAL)):
        deferred_id = row.get("job_id")
        if not isinstance(deferred_id, str) or not deferred_id:
            raise SessionPersistenceError(
                "authoritative MT admission identity is invalid"
            )
        if row.get("session_id") != expected_session_id:
            raise SessionPersistenceError(
                "authoritative MT admission session identity is invalid"
            )
        owner_digest = _deferred_owner_manifest_digest(row)
        completion_contract = row.get("completion_contract")
        if completion_contract not in {
            None,
            AUTHORITATIVE_RESULT_COMPLETION_CONTRACT,
        }:
            raise SessionPersistenceError(
                "authoritative MT completion contract is unsupported"
            )
        if not asr_lineage.digest_matches(
            row.get("asr_lineage"),
            row.get("asr_lineage_digest"),
            source_text=str(row.get("text") or ""),
            direction=str(row.get("direction") or ""),
        ):
            raise SessionPersistenceError(
                "authoritative MT ASR lineage digest is invalid"
            )
        source_digest = row.get("source_digest")
        if (
            (owner_digest is not None or completion_contract is not None)
            and not source_digest
        ) or (
            source_digest is not None
            and source_digest != _deferred_source_digest(row, owner_digest)
        ):
            raise SessionPersistenceError(
                "authoritative MT admission source digest is invalid"
            )
        prior = deferred_by_id.get(deferred_id)
        if prior is not None and _deferred_immutable_row(
            prior
        ) != _deferred_immutable_row(row):
            raise SessionPersistenceError("authoritative MT admission rows conflict")
        if prior is None:
            deferred_by_id[deferred_id] = row
        pending_ids = row.get("pending_final_job_ids") or []
        if not isinstance(pending_ids, list) or any(
            not isinstance(item, str) or not item for item in pending_ids
        ):
            raise SessionPersistenceError(
                "authoritative MT pending-owner list is invalid"
            )
        for pending_id in pending_ids:
            if pending_id not in pending_by_id:
                raise SessionPersistenceError(
                    "authoritative MT delegation has no pending owner"
                )
            prior_deferred = delegated_by_pending.get(pending_id)
            if prior_deferred is not None and prior_deferred != deferred_id:
                raise SessionPersistenceError(
                    "pending-final owner has conflicting MT delegations"
                )
            delegated_by_pending[pending_id] = deferred_id
        if owner_digest is not None:
            deferred_owner_manifests[deferred_id] = list(row["pending_final_proofs"])

    transfer_pending_ids = (
        set(deferred_by_id.get(transfer_mt_job_id, {}).get("pending_final_job_ids") or ())
        if transfer_mt_job_id is not None else None
    )

    terminal_by_id: dict[str, dict] = {}
    asr_proof_by_id: dict[str, dict] = {}
    recovery_bundle_by_pending: dict[str, dict] = {}
    artifact_steps: dict[str, set[str]] = {}
    final_asr_by_utterance: dict[str, dict] = {}
    artifact_rows_by_utterance: dict[str, dict[str, dict]] = {}
    for row in rows(events_path):
        event = row.get("event")
        if event in {
            "final_asr",
            "authoritative_transcript",
            "authoritative_result",
        }:
            utterance_id = row.get("utterance_id")
            if isinstance(utterance_id, str) and utterance_id:
                artifact_steps.setdefault(utterance_id, set()).add(str(event))
                artifact_rows_by_utterance.setdefault(utterance_id, {})[str(event)] = (
                    row
                )
                if event == "final_asr" and row.get("recovery_bundle_sha256"):
                    prior_final = final_asr_by_utterance.get(utterance_id)
                    if prior_final is not None and any(
                        prior_final.get(field) != row.get(field)
                        for field in (
                            "pending_final_job_id",
                            "text",
                            "language",
                            "direction",
                            "recovery_bundle_sha256",
                        )
                    ):
                        raise SessionPersistenceError(
                            "recovery authoritative ASR rows conflict"
                        )
                    final_asr_by_utterance[utterance_id] = row
            continue
        if event == "pending_final_asr_proof":
            job_id = row.get("job_id")
            pending = pending_by_id.get(str(job_id or ""))
            if pending is None or any(
                row.get(field) != pending.get(field)
                for field in (
                    "session_id",
                    "channel",
                    "audio_start_sample",
                    "audio_end_sample",
                )
            ):
                raise SessionPersistenceError(
                    "pending-final ASR proof has no exact pending owner"
                )
            verify_audio = transfer_pending_ids is None or job_id in transfer_pending_ids
            _validate_pending_final_asr_proof(
                row, pending, exact_audio_digest if verify_audio else None,
            )
            prior = asr_proof_by_id.get(str(job_id))
            if prior is not None and any(
                prior.get(field) != row.get(field)
                for field in (
                    "text_sha256",
                    "audio_sha256",
                    "language",
                    "direction",
                    "decoder_text",
                    "asr_decision",
                )
            ):
                raise SessionPersistenceError("pending-final ASR proofs conflict")
            asr_proof_by_id[str(job_id)] = row
            continue
        if event == "pending_final_recovery_bundle":
            job_id = str(row.get("job_id") or "")
            pending = pending_by_id.get(job_id)
            proof = asr_proof_by_id.get(job_id)
            if (
                pending is None
                or proof is None
                or any(
                    row.get(field) != pending.get(field)
                    for field in (
                        "session_id",
                        "channel",
                        "audio_start_sample",
                        "audio_end_sample",
                    )
                )
            ):
                raise SessionPersistenceError(
                    "pending-final recovery bundle lacks prior authority"
                )
            bundle_payload = {
                "text": row.get("text"),
                "translation": row.get("translation"),
                "language": row.get("language"),
                "direction": row.get("direction"),
            }
            expected_bundle = hashlib.sha256(
                json.dumps(
                    bundle_payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            if (
                row.get("bundle_sha256") != expected_bundle
                or hashlib.sha256(
                    str(row.get("text") or "").encode("utf-8")
                ).hexdigest()
                != proof.get("text_sha256")
                or row.get("language") != proof.get("language")
                or row.get("direction") != proof.get("direction")
                or not isinstance(row.get("translation"), str)
            ):
                raise SessionPersistenceError(
                    "pending-final recovery bundle is invalid"
                )
            prior_bundle = recovery_bundle_by_pending.get(job_id)
            if prior_bundle is not None and prior_bundle != row:
                raise SessionPersistenceError("pending-final recovery bundles conflict")
            recovery_bundle_by_pending[job_id] = row
            continue
        if event not in {"pending_final_committed", "pending_final_terminal"}:
            continue
        job_id = row.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            raise SessionPersistenceError("pending-final terminal identity is invalid")
        pending = pending_by_id.get(job_id)
        if pending is None:
            raise SessionPersistenceError(
                "pending-final terminal has no matching pending row"
            )
        exact = pending.get("audio_start_sample") is not None
        if not exact or any(
            row.get(field) != pending.get(field)
            for field in (
                "session_id",
                "channel",
                "audio_start_sample",
                "audio_end_sample",
            )
        ):
            raise SessionPersistenceError(
                "pending-final terminal proof bounds are invalid"
            )
        disposition = row.get("disposition")
        if event == "pending_final_committed":
            if disposition not in {
                None,
                "committed",
                "authoritative_asr_readback",
            }:
                raise SessionPersistenceError(
                    "pending-final committed disposition is invalid"
                )
            if job_id not in asr_proof_by_id:
                raise SessionPersistenceError(
                    "pending-final commit lacks authoritative ASR coverage"
                )
            recovery_utterance_id = row.get("recovery_utterance_id")
            if recovery_utterance_id is not None:
                final_row = final_asr_by_utterance.get(str(recovery_utterance_id))
                proof = asr_proof_by_id[job_id]
                bundle = recovery_bundle_by_pending.get(job_id)
                artifact_rows = artifact_rows_by_utterance.get(
                    str(recovery_utterance_id), {}
                )
                if (
                    not isinstance(recovery_utterance_id, str)
                    or not recovery_utterance_id
                    or row.get("mt_job_id") is not None
                    or artifact_steps.get(recovery_utterance_id)
                    != {
                        "final_asr",
                        "authoritative_transcript",
                        "authoritative_result",
                    }
                    or final_row is None
                    or bundle is None
                    or final_row.get("pending_final_job_id") != job_id
                    or final_row.get("pending_audio_start_sample")
                    != pending.get("audio_start_sample")
                    or final_row.get("pending_audio_end_sample")
                    != pending.get("audio_end_sample")
                    or hashlib.sha256(
                        str(final_row.get("text") or "").encode("utf-8")
                    ).hexdigest()
                    != proof.get("text_sha256")
                    or final_row.get("language") != proof.get("language")
                    or final_row.get("direction") != proof.get("direction")
                    or any(
                        artifact_rows.get(step, {}).get("recovery_bundle_sha256")
                        != bundle.get("bundle_sha256")
                        for step in (
                            "final_asr",
                            "authoritative_transcript",
                            "authoritative_result",
                        )
                    )
                ):
                    raise SessionPersistenceError(
                        "pending-final recovery commit lacks durable artifacts"
                    )
            else:
                mt_job_id = row.get("mt_job_id")
                mt_row = deferred_by_id.get(str(mt_job_id or ""))
                if (
                    not isinstance(mt_job_id, str)
                    or not mt_job_id
                    or mt_row is None
                    or mt_row.get("session_id") != pending.get("session_id")
                    or job_id not in (mt_row.get("pending_final_job_ids") or [])
                ):
                    raise SessionPersistenceError(
                        "pending-final commit lacks durable MT responsibility"
                    )
            proof_class = "committed"
        else:
            if disposition not in {"proven_no_speech", "untranscribed_audio", "unsupported_language"}:
                raise SessionPersistenceError(
                    "pending-final terminal disposition is invalid"
                )
            digest = row.get("audio_sha256")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise SessionPersistenceError(
                    "pending-final terminal audio proof is invalid"
                )
            silent = quiet = None
            if transfer_pending_ids is None or job_id in transfer_pending_ids:
                actual_digest, silent, quiet = exact_audio_proof(
                    str(pending["channel"]),
                    int(pending["audio_start_sample"]),
                    int(pending["audio_end_sample"]),
                    check_silence=disposition == "proven_no_speech",
                )
                if digest != actual_digest:
                    raise SessionPersistenceError(
                        "pending-final terminal audio digest does not match PCM"
                    )
            if disposition == "proven_no_speech":
                if (
                    row.get("evidence_version") != 1
                    or row.get("reason") not in _NO_SPEECH_PROOF_REASONS
                ):
                    raise SessionPersistenceError(
                        "pending-final silence proof is not certified"
                    )
                if row.get("reason") == "digital_silence" and silent is False:
                    raise SessionPersistenceError(
                        "pending-final silence proof contains nonzero PCM"
                    )
                if row.get("reason") == "low_energy_silence" and quiet is False:
                    raise SessionPersistenceError(
                        "pending-final silence proof contains audible PCM"
                    )
            elif disposition == "unsupported_language":
                if (
                    row.get("evidence_version") != 1
                    or row.get("reason") != "third_language_probability"
                    or not _valid_unsupported_language_evidence(
                        row.get("language_evidence"), row.get("ko_en_mass_threshold")
                    )
                ):
                    raise SessionPersistenceError("pending-final language proof is invalid")
            else:
                if (
                    row.get("evidence_version") != 1
                    or not isinstance(row.get("reason"), str)
                    or not row.get("reason")
                    or not isinstance(row.get("model_config_sha256"), str)
                    or not re.fullmatch(r"[0-9a-f]{64}", row["model_config_sha256"])
                ):
                    raise SessionPersistenceError(
                        "pending-final review proof is incomplete"
                    )
            proof_class = str(disposition)
        prior = terminal_by_id.get(job_id)
        terminal_fields = [
            "session_id",
            "channel",
            "audio_start_sample",
            "audio_end_sample",
            "disposition",
        ]
        if proof_class == "committed":
            terminal_fields.extend(("mt_job_id", "recovery_utterance_id"))
        elif proof_class == "proven_no_speech":
            terminal_fields.extend(
                (
                    "audio_sha256",
                    "evidence_version",
                    "reason",
                )
            )
        elif proof_class == "unsupported_language":
            terminal_fields.extend(("audio_sha256", "evidence_version", "reason",
                                    "language_evidence", "ko_en_mass_threshold"))
        else:
            terminal_fields.extend(
                (
                    "audio_sha256",
                    "evidence_version",
                    "reason",
                    "model_config_sha256",
                )
            )
        if prior is not None and (
            prior.get("_proof_class") != proof_class
            or any(prior.get(field) != row.get(field) for field in terminal_fields)
        ):
            raise SessionPersistenceError("pending-final terminal proofs conflict")
        terminal_by_id[job_id] = {**row, "_proof_class": proof_class}

    # A deferred row is not ownership merely because its caller supplied a
    # self-consistent hash. Reconcile every manifest atom against the exact
    # pending row and the canonical-PCM-bound ASR proof, then mechanically
    # rebuild the admitted thought text from those persisted proof texts.
    for deferred_id, manifest in deferred_owner_manifests.items():
        deferred = deferred_by_id[deferred_id]
        owned_text = ""
        for item in manifest:
            job_id = str(item["job_id"])
            pending = pending_by_id.get(job_id)
            proof = asr_proof_by_id.get(job_id)
            if (
                pending is None
                or proof is None
                or any(
                    item.get(field) != expected
                    for field, expected in (
                        ("session_id", pending.get("session_id")),
                        ("channel", pending.get("channel")),
                        ("audio_start_sample", pending.get("audio_start_sample")),
                        ("audio_end_sample", pending.get("audio_end_sample")),
                        ("text_sha256", proof.get("text_sha256")),
                        ("audio_sha256", proof.get("audio_sha256")),
                        ("language", proof.get("language")),
                        ("direction", proof.get("direction")),
                    )
                )
            ):
                raise SessionPersistenceError(
                    "authoritative MT owner does not match durable ASR proof"
                )
            owned_text = _join_authoritative_fragments(
                owned_text, str(proof.get("text") or "")
            )
        if owned_text != str(deferred.get("text") or ""):
            raise SessionPersistenceError(
                "authoritative MT text is not its canonical owner fold"
            )

    system_terminals = (
        [row for row in terminal_by_id.values() if row["channel"] == "system"]
        if system_echo_only else []
    )
    system_mt_ids = {row.get("mt_job_id") for row in system_terminals}
    deferred_done_ids: set[str] = set()
    for row in rows(
        os.path.join(directory, DEFERRED_JOBS_DONE_JOURNAL)
    ):
        job_id = row.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            raise SessionPersistenceError("deferred MT completion identity is invalid")
        if job_id not in deferred_by_id:
            raise SessionPersistenceError(
                "deferred MT completion has no matching admission"
            )
        if (
            include_mt_completions
            and (unresolved_mt_job_id is None or job_id == unresolved_mt_job_id)
            and (not system_echo_only or job_id in system_mt_ids)
            and _deferred_mt_completion_is_valid(
                directory, deferred_by_id[job_id], row, completion_session=completion_session,
            )
        ):
            deferred_done_ids.add(job_id)

    for path, generation in pcm_generations.items():
        if pcm_generation(path) != generation:
            raise SessionPersistenceError("pending-final canonical PCM changed during proof")

    if system_echo_only:
        return {"system_echo_coverage": [
            (row["audio_start_sample"], row["audio_end_sample"])
            for row in system_terminals
            if row.get("recovery_utterance_id") is not None
            or row.get("mt_job_id") in deferred_done_ids
        ]}

    if unresolved_mt_job_id is not None:
        return {
            "unresolved_mt_admission": (
                None if unresolved_mt_job_id in deferred_done_ids
                else deferred_by_id.get(unresolved_mt_job_id)
            ),
        }

    if transfer_pending_ids is not None:
        return {
            "pending_by_id": pending_by_id,
            "asr_proof_by_id": {
                job_id: asr_proof_by_id[job_id]
                for job_id in transfer_pending_ids if job_id in asr_proof_by_id
            },
            "deferred_by_id": deferred_by_id,
            "delegated_by_pending": delegated_by_pending,
        }

    unresolved: list[dict] = []
    for job_id in pending_order:
        row = pending_by_id[job_id]
        exact = row.get("audio_start_sample") is not None
        if exact:
            if job_id not in terminal_by_id:
                unresolved.append(row)
        elif job_id not in done_ids:
            unresolved.append(row)
    ownership = {
        "pending_by_id": pending_by_id,
        "done_ids": done_ids,
        "terminal_by_id": terminal_by_id,
        "asr_proof_by_id": asr_proof_by_id,
        "deferred_by_id": deferred_by_id,
        "delegated_by_pending": delegated_by_pending,
        "recovery_bundle_by_pending": recovery_bundle_by_pending,
        "unresolved": unresolved,
    }
    if include_mt_completions:
        ownership["deferred_done_ids"] = deferred_done_ids
        ownership["unresolved_mt"] = [
            row for job_id, row in deferred_by_id.items() if job_id not in deferred_done_ids
        ]
    return ownership


def _fold_pending_final_ownership(
    directory: str, *, include_mt_completions: bool = True,
    audio_proofs: _PendingFinalAudioProofs | None = None,
    journal_prefixes: _StrictJournalPrefixes | None = None,
) -> dict:
    with _pending_final_ownership_lock(directory):
        return _fold_pending_final_ownership_unlocked(
            directory, include_mt_completions=include_mt_completions,
            audio_proofs=audio_proofs, journal_prefixes=journal_prefixes,
        )


def read_system_echo_coverage(
    directory: str, *, audio_proofs: _PendingFinalAudioProofs | None = None,
) -> list[tuple[int, int]]:
    with _pending_final_ownership_lock(directory):
        return _fold_pending_final_ownership_unlocked(
            directory, system_echo_only=True, audio_proofs=audio_proofs,
        )["system_echo_coverage"]


def _classify_drop_row(row: dict) -> dict:
    """WP-V1 surfacing (item #9): tag one already-persisted asr_drops.jsonl
    row with the same partition as the live observability queries
    (docs/plans/2026-08-17/03-vad-observability.md, "Live verification +
    acceptance"): distinguish a gate correctly rejecting one of item 0's
    digital-silence capture holes from a gate wrongly rejecting real
    speech, using only fields the row already carries.
    """
    enriched = dict(row)
    zero_ratio = row.get("zero_ratio")
    near_miss = row.get("vad_speech_sec_t015")
    if zero_ratio is None and near_miss is None:
        # Non-gate-path drop (e.g. degenerate/hallucination/scheduler_*) --
        # the VAD ladder in vad_silero.py's rejection_evidence() only ever
        # runs on the audio_gate:* rejection path (WP-V1's own design).
        enriched["classification"] = "no_evidence"
    elif isinstance(zero_ratio, (int, float)) and zero_ratio > 0.5:
        enriched["classification"] = "capture_hole"
    elif isinstance(near_miss, (int, float)) and near_miss >= 0.2:
        enriched["classification"] = "near_miss"
    else:
        enriched["classification"] = "rejected_correctly"
    return enriched


def build_drop_timeline(directory: str | os.PathLike) -> list[dict]:
    """WP-V1 surfacing (item #9, drop-timeline attribution): read one
    session's ``asr_drops.jsonl`` and return every row as a single,
    chronologically-ordered timeline, each tagged with a `classification`
    (see `_classify_drop_row`).

    This session's earlier WP-V1 wave already extended `asr_drops.jsonl`
    (schema v2, `asr_diagnostics.py`'s `build_drop_record`/`note_final`)
    with sample-derived `audio_start_s`/`audio_end_s` (the "0i fix" --
    locatable on the audio timeline, independent of the ~11.8s log-time
    residual `recorded_unix_ms` alone carries) plus threshold-ladder/dBFS/
    zero-ratio rejection evidence (`vad_silero.py`'s `rejection_evidence`).
    What was still missing was a single ordered VIEW over that evidence --
    this function (and `eval/drop_timeline.py`, its thin CLI) is that view,
    not new capture/journal machinery. Investigated before writing this:
    no such view/export existed anywhere in `eval/` or `sidecar/` at the
    time this was built.

    Read-only and tolerant: reuses `_iter_journal_rows` (torn-tail-safe,
    same reader every other journal in this module uses) so a malformed or
    concurrently-being-written journal degrades to "skip the unreadable
    row," never an exception. Returns `[]` for a missing/unreadable file
    (e.g. a session with zero drops never creates one -- see
    `docs/CONTRACTS.md`'s `asr_drops.jsonl` section).

    Ordering: primarily by `audio_start_s` (the audio-timeline clock, v2
    rows on the gate-drop path only); a row missing it (v1 rows, or a v2
    row from the decode-path/scheduler drop sites that never carry
    `audio_start_s` because it was out of scope there) sorts after every
    timestamped row, ordered among themselves by `recorded_unix_ms` (log
    time -- still monotonic, just not audio-timeline-accurate).
    """
    path = os.path.join(str(directory), _ASR_DROPS_JOURNAL_NAME)
    rows = [
        _classify_drop_row(raw)
        for raw in _iter_journal_rows(path)
        if isinstance(raw, dict)
    ]

    def _sort_key(row: dict) -> tuple[int, float]:
        basis = row.get("audio_start_s")
        if isinstance(basis, (int, float)) and not isinstance(basis, bool):
            return (0, float(basis))
        recorded = row.get("recorded_unix_ms")
        return (1, float(recorded) if isinstance(recorded, (int, float)) else 0.0)

    rows.sort(key=_sort_key)
    return rows


def summarize_drop_timeline(rows: list[dict]) -> dict:
    """Aggregate `build_drop_timeline`'s output by classification and by
    drop reason -- the same question
    ``MASTER_CHECKLIST_2026-08-06.md``'s item 18 answered by hand once
    ("~94s of 547s (17%) never reached the transcript: 34
    audio_gate:silero_no_speech (60.9s), 5 degenerate (25.0s)...")
    answered by running code instead, on any session, going forward.
    """
    by_classification: dict[str, dict] = {}
    by_drop_reason: dict[str, dict] = {}
    total_ms = 0.0
    for row in rows:
        raw_ms = row.get("utterance_ms")
        ms = float(raw_ms) if isinstance(raw_ms, (int, float)) else 0.0
        total_ms += ms
        cls = row.get("classification") or "unknown"
        bucket = by_classification.setdefault(cls, {"count": 0, "utterance_ms": 0.0})
        bucket["count"] += 1
        bucket["utterance_ms"] += ms
        reason = row.get("drop_reason") or "unknown"
        rbucket = by_drop_reason.setdefault(reason, {"count": 0, "utterance_ms": 0.0})
        rbucket["count"] += 1
        rbucket["utterance_ms"] += ms
    for bucket in (*by_classification.values(), *by_drop_reason.values()):
        bucket["utterance_ms"] = round(bucket["utterance_ms"], 3)
    return {
        "total_drops": len(rows),
        "total_dropped_ms": round(total_ms, 3),
        "total_dropped_sec": round(total_ms / 1000.0, 3),
        "by_classification": by_classification,
        "by_drop_reason": by_drop_reason,
    }


def _pending_final_paths(session_id: str) -> tuple[str, str, str]:
    """Paths for the RE_AUDIT_2026-07-27 P1 finding-2 pending-final-job
    journal: one durable record per live ASR/MT job, written BEFORE it
    executes (see SessionRecoveryMixin.journal_pending_final_job), so a crash
    mid-decode/translate leaves a resumable record instead of silently
    losing the in-flight utterance. Deliberately session-directory-scoped
    (recomputed from session_id, never from an in-memory recorder's `.dir`)
    so it keeps working correctly across recorder rotation/detach."""
    directory = os.path.join(_main._sessions_base(), session_id)
    return (
        directory,
        os.path.join(directory, "pending_finals.jsonl"),
        os.path.join(directory, "pending_finals.done.jsonl"),
    )


CAPTURE_PROCESSING_INTERVALS_JOURNAL = "capture_processing_intervals.jsonl"
_CAPTURE_COMPLEMENT_APPEND_ROWS = 128


def _capture_processing_interval_path(directory: str) -> str:
    return os.path.join(directory, CAPTURE_PROCESSING_INTERVALS_JOURNAL)


def _append_capture_processing_event(directory: str, row: dict) -> None:
    """Append one interval event after dropping only an uncommitted tail.

    Unlike ordinary evidence journals, this ledger grants/retires ownership.
    A killed CLOSE must therefore leave the preceding OPEN authoritative. A
    final unterminated fragment was never a committed record; truncate just
    that fragment before retrying, while the strict reader below still rejects
    malformed *interior* records.
    """
    _append_pending_final_ownership_row(
        directory, CAPTURE_PROCESSING_INTERVALS_JOURNAL, row
    )


def _read_open_capture_processing_intervals(
    directory: str, *, _startup_hwm_journal: _StartupHwmJournal | None = None,
) -> dict[str, dict]:
    """Strictly fold durable OPEN/CLOSE events; corruption fails closed."""
    path = _capture_processing_interval_path(directory)
    authority = {}
    if _startup_hwm_journal is not None:
        authority["_startup_hwm_journal"] = _startup_hwm_journal
    opened: dict[str, dict] = {}
    open_by_channel: dict[tuple[str, str], str] = {}
    seen_channel_id: dict[tuple[str, str], str] = {}
    closed: dict[str, dict] = {}
    for row in _strict_journal_rows(path, **authority):
        interval_id = str(row.get("interval_id") or "")
        session_id = row.get("session_id")
        channel = row.get("channel")
        if (
            not interval_id
            or not isinstance(session_id, str)
            or not session_id
            or channel not in DurableSessionRecorder.CHANNELS
        ):
            raise SessionPersistenceError(
                "capture processing interval identity is invalid"
            )
        if row.get("event") == "open":
            start = row.get("start_sample")
            window = row.get("window_samples")
            if (
                not isinstance(start, int)
                or isinstance(start, bool)
                or start < 0
                or not isinstance(window, int)
                or isinstance(window, bool)
                or window < SESSION_SAMPLE_RATE
            ):
                raise SessionPersistenceError(
                    "capture processing OPEN bounds are invalid"
                )
            prior = opened.get(interval_id)
            if prior is not None and any(
                prior.get(key) != row.get(key)
                for key in ("session_id", "channel", "start_sample", "window_samples")
            ):
                raise SessionPersistenceError("capture processing OPEN events conflict")
            channel_key = (session_id, channel)
            prior_channel_id = seen_channel_id.get(channel_key)
            prior_close = closed.get(prior_channel_id)
            if (
                prior_channel_id is not None
                and prior_channel_id != interval_id
                and (prior_close is None or start < prior_close["end_sample"])
            ):
                raise SessionPersistenceError(
                    "capture processing channel has overlapping intervals"
                )
            if interval_id in closed:
                raise SessionPersistenceError(
                    "capture processing OPEN occurs after its CLOSE"
                )
            opened[interval_id] = row
            open_by_channel[channel_key] = interval_id
            seen_channel_id[channel_key] = interval_id
        elif row.get("event") == "close":
            end = row.get("end_sample")
            if not isinstance(end, int) or isinstance(end, bool) or end < 0:
                raise SessionPersistenceError(
                    "capture processing CLOSE bounds are invalid"
                )
            prior = opened.get(interval_id)
            if prior is None:
                previous_close = closed.get(interval_id)
                if previous_close is None or any(
                    previous_close.get(key) != row.get(key)
                    for key in ("session_id", "channel", "end_sample")
                ):
                    raise SessionPersistenceError(
                        "capture processing CLOSE has no matching OPEN"
                    )
                continue
            if (
                prior["session_id"] != session_id
                or prior["channel"] != channel
                or end < int(prior["start_sample"])
            ):
                raise SessionPersistenceError(
                    "capture processing CLOSE conflicts with OPEN"
                )
            opened.pop(interval_id, None)
            open_by_channel.pop((session_id, channel), None)
            closed[interval_id] = row
        else:
            raise SessionPersistenceError(
                "capture processing interval event type is invalid"
            )
    if closed:
        exact_claims: dict[tuple[str, str], list[tuple[int, int]]] = {}
        for row in _strict_journal_rows(
            os.path.join(directory, "pending_finals.jsonl"), **authority,
        ):
            left = row.get("audio_start_sample")
            right = row.get("audio_end_sample")
            if left is None and right is None:
                continue
            if (
                not isinstance(left, int)
                or isinstance(left, bool)
                or left < 0
                or not isinstance(right, int)
                or isinstance(right, bool)
                or right <= left
                or not isinstance(row.get("session_id"), str)
                or row.get("channel") not in DurableSessionRecorder.CHANNELS
            ):
                raise SessionPersistenceError(
                    "capture processing successor claim is invalid"
                )
            exact_claims.setdefault((row["session_id"], row["channel"]), []).append(
                (left, right)
            )
        for interval_id, close_row in closed.items():
            open_row = next(
                (
                    row
                    for row in _strict_journal_rows(
                        _capture_processing_interval_path(directory)
                    )
                    if row.get("event") == "open"
                    and row.get("interval_id") == interval_id
                ),
                None,
            )
            if open_row is None:
                raise SessionPersistenceError("capture processing CLOSE lost its OPEN")
            start = int(open_row["start_sample"])
            end = int(close_row["end_sample"])
            if end == start:
                continue
            claims = sorted(
                exact_claims.get((open_row["session_id"], open_row["channel"]), [])
            )
            cursor = start
            for left, right in claims:
                if right <= start or left >= end:
                    continue
                if left != cursor or right > end:
                    raise SessionPersistenceError(
                        "capture processing CLOSE successor partition is invalid"
                    )
                cursor = right
            if cursor != end:
                raise SessionPersistenceError(
                    "capture processing CLOSE lacks exact successor coverage"
                )
    return opened


def _read_capture_recovery_window(directory, channel, start, end, startup_journal=None):
    if not 0 < end - start <= 30 * SESSION_SAMPLE_RATE:
        return None
    leaf = f"{channel}.pcm"
    path = os.path.join(directory, leaf) if startup_journal is None else leaf
    dir_fd = None if startup_journal is None else startup_journal.descriptor
    try:
        before = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_size < end * 2
        ):
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags | getattr(os, "O_BINARY", 0), dir_fd=dir_fd), "rb") as source:
            if os.name == "nt":
                # Windows answers a path stat from the directory entry, which a
                # writer's close updates late (its size/times can still be stale
                # in the first read after Stop), so the first stat disagrees with
                # the handle's. The handle's own answer is the truth there.
                opened = os.fstat(source.fileno())
                if ((opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
                        or not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                        or opened.st_size < end * 2):
                    return None   # not the file the path check saw
                before = opened
            generation = _pending_final_journal_generation(before)
            if _pending_final_journal_generation(os.fstat(source.fileno())) != generation:
                return None
            source.seek(start * 2)
            raw = source.read((end - start) * 2)
            if (
                len(raw) != (end - start) * 2
                or _pending_final_journal_generation(os.fstat(source.fileno())) != generation
            ):
                return None
    except OSError:
        return None
    return raw


def _resolve_sealed_capture_silence(
    directory: str, session_id: str, *, background: bool = False,
    audio_proofs: _PendingFinalAudioProofs | None = None,
) -> None:
    """Retire exact digital silence and sub-gate noise once capture is fenced.

    Silence is certified here, from the canonical PCM, before any replay decode
    is scheduled: a recording that was mostly silent must not spend finalize
    time decoding it. Anything audible is left replayable.
    """
    scan_budget = None if background else 30 * SESSION_SAMPLE_RATE
    with _pending_final_ownership_lock(directory):
        ownership = _fold_pending_final_ownership_unlocked(
            directory, expected_session_id=session_id, include_mt_completions=False,
            audio_proofs=audio_proofs,
        )
        pending = ownership["unresolved"]
        candidates = pending if background else pending[:32]
        terminals: list[dict] = []
        for job in candidates:
            left, right = job.get("audio_start_sample"), job.get("audio_end_sample")
            if (
                left is None or right is None
                or (scan_budget is not None and right - left > scan_budget)
                or not str(job.get("utterance_id", "")).startswith("capture_prefix:")
                or job["job_id"] in ownership["asr_proof_by_id"]
            ):
                continue
            raw = _read_capture_recovery_window(directory, job["channel"], left, right)
            if scan_budget is not None:
                scan_budget -= right - left
            if raw is None:
                continue
            if raw.count(b"\0") == len(raw):
                reason = "digital_silence"
            elif _pcm_is_low_energy_silence(raw):
                reason = "low_energy_silence"
            else:
                continue
            terminals.append({
                "event": "pending_final_terminal",
                "session_id": session_id,
                "job_id": job["job_id"],
                "channel": job["channel"],
                "audio_start_sample": left,
                "audio_end_sample": right,
                "disposition": "proven_no_speech",
                "reason": reason,
                "audio_sha256": hashlib.sha256(raw).hexdigest(),
                "evidence_version": 1,
                "wall_time": time.time(),
            })
        if terminals:
            # Terminal proof first, then the bookkeeping marker, one durability
            # boundary each: hundreds of silent windows must not cost hundreds
            # of fsyncs.
            _append_journal_rows(os.path.join(directory, "events.jsonl"), terminals)
            _append_journal_rows(
                os.path.join(directory, "pending_finals.done.jsonl"),
                [{"job_id": row["job_id"], "resolved_at": time.time()} for row in terminals],
            )


def _partition_capture_recovery_window(directory, channel, start, end, startup_journal):
    """Separate turns at exact digital silence without discarding any samples."""
    minimum_silence = SESSION_SAMPLE_RATE // 2
    raw = (
        _read_capture_recovery_window(directory, channel, start, end, startup_journal)
        if end - start > minimum_silence else None
    )
    if raw is None:
        return [(start, end)]
    nonzero = np.flatnonzero(np.frombuffer(raw, dtype="<i2"))
    if nonzero.size == 0:
        return [(start, end)]
    from archive_audio import FINALIZE_PAD_SECONDS

    padding = int(FINALIZE_PAD_SECONDS * SESSION_SAMPLE_RATE)
    first, last = int(nonzero[0]), int(nonzero[-1]) + 1
    gaps = np.flatnonzero(np.diff(nonzero) > minimum_silence)
    boundaries = [start]
    # Keep decoder context next to the signal; exact-zero edge samples
    # retain their own replay ownership and can be proven silent at seal.
    if first - padding >= minimum_silence:
        boundaries.append(start + first - padding)
    for index in gaps:
        boundaries.extend((start + int(nonzero[index]) + 1, start + int(nonzero[index + 1])))
    if end - start - last - padding >= minimum_silence:
        boundaries.append(start + last + padding)
    boundaries.append(end)
    return list(zip(boundaries, boundaries[1:]))


def _materialize_capture_processing_interval_unlocked(
    directory: str,
    *,
    session_id: str,
    interval_id: str,
    channel: str,
    start_sample: int,
    end_sample: int,
    window_samples: int,
    audio_proofs: _PendingFinalAudioProofs | None = None,
    _startup_hwm_journal: _StartupHwmJournal | None = None,
) -> int:
    """Append deterministic replay windows, then durably CLOSE the interval."""
    start_sample = max(0, int(start_sample))
    end_sample = max(start_sample, int(end_sample))
    rate = int(SESSION_SAMPLE_RATE)
    window_samples = max(rate, int(window_samples))
    pending_path = os.path.join(directory, "pending_finals.jsonl")
    queued = 0
    authority = {}
    if _startup_hwm_journal is not None:
        authority["_startup_hwm_journal"] = _startup_hwm_journal
    ownership = _fold_pending_final_ownership_unlocked(
        directory, expected_session_id=session_id, include_mt_completions=False,
        audio_proofs=audio_proofs,
        **authority,
    )
    existing_rows: dict[str, dict] = ownership["pending_by_id"]
    if any(row.get("session_id") != session_id for row in existing_rows.values()):
        raise SessionPersistenceError(
            "pending-final ownership session identity is invalid"
        )
    # The OPEN remains authoritative across a capture-only -> live handoff.
    # Every live final is journaled with exact integer sample bounds before
    # decode, so those rows are successor ownership. Subtract their union and
    # materialize only gaps: helper-spooled-but-not-yet-delivered audio is
    # recovered after a crash without replaying spans already owned live.
    owned: list[tuple[int, int]] = []

    def add_owned(row: dict) -> None:
        if row.get("session_id") != session_id or row.get("channel") != channel:
            return
        left = row.get("audio_start_sample")
        right = row.get("audio_end_sample")
        if (
            not isinstance(left, int)
            or isinstance(left, bool)
            or not isinstance(right, int)
            or isinstance(right, bool)
            or right < left
        ):
            return
        left = max(start_sample, left)
        right = min(end_sample, right)
        if right > left:
            owned.append((left, right))

    # An unresolved exact pending row is durable successor ownership. A done
    # marker alone never removes it; the strict fold requires a matching
    # terminal replacement first. Valid terminal rows own the same exact core.
    for row in ownership["unresolved"]:
        if row.get("audio_start_sample") is not None:
            add_owned(row)
    for row in ownership["terminal_by_id"].values():
        add_owned(row)
    owned.sort()
    merged: list[list[int]] = []
    for left, right in owned:
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    gaps: list[tuple[int, int]] = []
    cursor = start_sample
    for left, right in merged:
        if cursor < left:
            gaps.append((cursor, left))
        cursor = max(cursor, right)
    if cursor < end_sample:
        gaps.append((cursor, end_sample))

    expected_capture_rows: list[tuple[str, int, int]] = []
    batch: list[dict] = []
    for gap_start, gap_end in gaps:
        windows = (
            bounds
            for window_start in range(gap_start, gap_end, window_samples)
            for bounds in _partition_capture_recovery_window(
                directory, channel, window_start, min(gap_end, window_start + window_samples),
                _startup_hwm_journal,
            )
        )
        for cursor, window_end in windows:
            utterance_id = f"capture_prefix:{channel}:{cursor}:{window_end}"
            pending_row = {
                "job_id": f"{session_id}:{channel}:{utterance_id}",
                "session_id": session_id,
                "channel": channel,
                "utterance_id": utterance_id,
                "audio_start": cursor / float(rate),
                "audio_end": window_end / float(rate),
                "audio_start_sample": cursor,
                "audio_end_sample": window_end,
                "created_at": time.time(),
            }
            prior = existing_rows.get(pending_row["job_id"])
            if prior is None:
                batch.append(pending_row)
                if len(batch) == _CAPTURE_COMPLEMENT_APPEND_ROWS:
                    _append_journal_rows(pending_path, batch, **authority)
                    batch.clear()
                existing_rows[pending_row["job_id"]] = pending_row
            elif any(
                prior.get(key) != pending_row.get(key)
                for key in (
                    "session_id",
                    "channel",
                    "utterance_id",
                    "audio_start_sample",
                    "audio_end_sample",
                )
            ):
                raise SessionPersistenceError(
                    "capture processing pending range conflicts with replay"
                )
            expected_capture_rows.append((pending_row["job_id"], cursor, window_end))
            queued += 1
    _append_journal_rows(pending_path, batch, **authority)
    # A CLOSE is authority that no replay ownership remains open. Re-read the
    # durable pending ledger first so a short/torn append cannot be hidden by
    # the CLOSE record.
    readable = {
        str(row.get("job_id")): row
        for row in _strict_journal_rows(pending_path, **authority)
        if row.get("job_id")
    }
    for job_id, cursor, window_end in expected_capture_rows:
        row = readable.get(job_id)
        if (
            row is None
            or row.get("session_id") != session_id
            or row.get("channel") != channel
            or row.get("audio_start_sample") != cursor
            or row.get("audio_end_sample") != window_end
        ):
            raise SessionPersistenceError(
                "capture processing pending range is not durably readable"
            )
    _append_pending_final_ownership_row(
        directory,
        CAPTURE_PROCESSING_INTERVALS_JOURNAL,
        {
            "event": "close",
            "interval_id": interval_id,
            "session_id": session_id,
            "channel": channel,
            "end_sample": end_sample,
            "created_at": time.time(),
        },
        lock_held=True,
        _startup_hwm_journal=_startup_hwm_journal,
    )
    return queued


def _materialize_capture_processing_interval(
    directory: str,
    *,
    session_id: str,
    interval_id: str,
    channel: str,
    start_sample: int,
    end_sample: int,
    window_samples: int,
    audio_proofs: _PendingFinalAudioProofs | None = None,
    _startup_hwm_journal: _StartupHwmJournal | None = None,
) -> int:
    lock_authority = {}
    if _startup_hwm_journal is not None:
        _startup_hwm_journal.fence()
        lock_authority["_startup_hwm_journal"] = _startup_hwm_journal
    with _pending_final_ownership_lock(directory, **lock_authority):
        return _materialize_capture_processing_interval_unlocked(
            directory,
            session_id=session_id,
            interval_id=interval_id,
            channel=channel,
            start_sample=start_sample,
            end_sample=end_sample,
            window_samples=window_samples,
            audio_proofs=audio_proofs,
            _startup_hwm_journal=_startup_hwm_journal,
        )


def recover_open_capture_processing_intervals(
    directory: str,
    session_id: str,
    *,
    eligible_channels: set[str] | None = None,
    audio_proofs: _PendingFinalAudioProofs | None = None,
    _startup_hwm_journal: _StartupHwmJournal | None = None,
) -> int:
    """Crash-close open capture-only intervals from exact canonical PCM size."""
    descriptor_backed = _is_descriptor_recovery_path(directory)
    if not descriptor_backed:
        directory = os.path.realpath(directory)
    directory_id = session_id if descriptor_backed else os.path.basename(directory)
    if not session_id or session_id != directory_id:
        raise SessionPersistenceError(
            "capture processing session directory identity is invalid"
        )
    queued = 0
    if audio_proofs is None:
        audio_proofs = {}
    authority = {}
    if _startup_hwm_journal is not None:
        authority["_startup_hwm_journal"] = _startup_hwm_journal
    for interval_id, row in _read_open_capture_processing_intervals(directory, **authority).items():
        if str(row.get("session_id") or "") != session_id:
            raise SessionPersistenceError(
                "capture processing interval session identity is invalid"
            )
        channel = str(row.get("channel") or "")
        if channel not in DurableSessionRecorder.CHANNELS:
            raise SessionPersistenceError(
                "capture processing interval channel is invalid"
            )
        if eligible_channels is not None and channel not in eligible_channels:
            # A present native spool with unresolved publication blockers may
            # extend the canonical endpoint. Leave the OPEN authoritative for
            # a later recovery pass rather than freezing a known-short range.
            continue
        pcm_path = os.path.join(directory, f"{channel}.pcm")
        try:
            pcm_bytes = os.path.getsize(pcm_path)
        except OSError:
            pcm_bytes = 0
        if pcm_bytes % 2:
            raise SessionPersistenceError(
                "canonical capture interval has a misaligned PCM tail"
            )
        end_sample = pcm_bytes // 2
        start_sample = int(row.get("start_sample") or 0)
        if end_sample < start_sample:
            raise SessionPersistenceError(
                "canonical capture interval exceeds durable PCM"
            )
        queued += _materialize_capture_processing_interval(
            directory,
            session_id=session_id,
            interval_id=interval_id,
            channel=channel,
            start_sample=start_sample,
            end_sample=end_sample,
            window_samples=int(row.get("window_samples") or (30 * SESSION_SAMPLE_RATE)),
            audio_proofs=audio_proofs,
            _startup_hwm_journal=_startup_hwm_journal,
        )
    return queued


def _read_pending_final_jobs(directory: str) -> list[dict]:
    """Every journaled pending-final job for one session directory that has
    not yet been marked resolved. Used by startup recovery (finding 4:
    re-enqueue rather than merely relabel deferred) and by the `finalize`
    post-job runner (post_job_runner.py) that actually replays them."""
    # Exact-sample rows inherit durable capture-processing liability. A legacy
    # done marker cannot retire them without a strict replacement proof. Keep
    # startup, Stop/completeness and the post runner on the same authority fold
    # instead of letting the historical lenient reader silently hide work.
    return list(_fold_pending_final_ownership(directory)["unresolved"])


# --- R-3 (2026-08-08 audit, F-03): admitted-MT reconciliation ---------------
#
# `pending_finals.jsonl` covers exactly ONE step of an utterance's life: the
# Whisper decode. main.py retires that row the moment ASR text has been handed
# to MT admission, after which the utterance's ONLY durable representation is
# a row in `deferred_jobs.jsonl` (written by
# job_scheduler.stage_authoritative_mt for every authoritative final) that is
# retired by `deferred_jobs.done.jsonl` when -- and only when -- the
# translation has actually been persisted and broadcast.
#
# Before this, no seal, stop, finalize or recovery path read that journal.
# An utterance whose MT was admitted and then never completed (validator retry
# that outlived the session, a killed process, an Ollama outage at the wrong
# moment) was therefore invisible to every completeness check the product has:
# the session reported `complete`, the HUD showed "..." forever, and nothing
# ever scheduled the work again. The measured E2E run had 5 of 70 utterances
# in exactly that state.
#
# These three functions are the shared reconciliation primitive. They are
# deliberately module-level and directory-scoped (never reading an in-memory
# recorder), because the callers span a live recorder (seal/stop), a separate
# post-job process (post_job_runner.run_finalize) and startup recovery.

DEFERRED_JOBS_JOURNAL = "deferred_jobs.jsonl"
DEFERRED_JOBS_DONE_JOURNAL = "deferred_jobs.done.jsonl"
AUTHORITATIVE_RESULT_COMPLETION_CONTRACT = "authoritative_result.v1"
LEGACY_MT_COMPLETION_CONTRACT = "legacy.v0"
LEGACY_MT_COMPLETION_OUTCOMES = frozenset(
    {
        "legacy_compatibility",
        "legacy_result",
        "legacy_invalid_source",
        "legacy_empty_source",
    }
)


def _deferred_mt_completion_is_valid(
    directory: str,
    admission: dict,
    completion: dict,
    *,
    completion_session: tuple[str, tuple[int, int]] | None = None,
) -> bool:
    """Prove that one done row can retire its exact admission generation.

    Pre-contract rows retain their historical id-only behavior. New rows are
    deliberately different: a matching id is bookkeeping, not evidence that
    the selected result and both human-facing projections are durable.
    """
    if completion.get("job_id") != admission.get("job_id"):
        return False
    contract = admission.get("completion_contract")
    if contract is None:
        marker_contract = completion.get("completion_contract")
        outcome = completion.get("outcome")
        if marker_contract not in {None, LEGACY_MT_COMPLETION_CONTRACT}:
            return False
        if outcome is not None and outcome not in LEGACY_MT_COMPLETION_OUTCOMES:
            return False
        return True
    if contract != AUTHORITATIVE_RESULT_COMPLETION_CONTRACT:
        return False
    result_digest = completion.get("result_bundle_sha256")
    manifest_digest = completion.get("manifest_sha256")
    if (
        completion.get("completion_contract") != contract
        or completion.get("outcome") != "authoritative_result"
        or not isinstance(result_digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", result_digest) is None
        or not isinstance(manifest_digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", manifest_digest) is None
        or not isinstance(admission.get("session_id"), str)
        or not isinstance(admission.get("job_id"), str)
        or not isinstance(admission.get("text"), str)
        or not isinstance(admission.get("direction"), str)
    ):
        return False
    try:
        # Lazy by design: session recovery is imported while main.py (which
        # imports authoritative_result) is still composing the sidecar.
        import authoritative_result

        result_directory, result_identity = completion_session or (directory, None)
        binding = authoritative_result.verified_completion_binding(
            result_directory,
            session_id=admission["session_id"],
            job_id=admission["job_id"],
            source_text=admission["text"],
            direction=admission["direction"],
            expected_result_bundle_sha256=result_digest,
            expected_manifest_sha256=manifest_digest,
            **({"expected_session_identity": result_identity} if result_identity is not None else {}),
        )
    except (ImportError, OSError, TypeError, ValueError):
        return False
    return bool(
        binding
        and binding.get("result_bundle_sha256") == result_digest
        and binding.get("manifest_sha256") == manifest_digest
    )


@contextlib.contextmanager
def mt_recovery_fence(*, timeout_sec: float = 0.05):
    """Serialize deferred-MT journal admission, completion, and scan epochs.

    The global admission sequence is allocated before a session-scoped JSONL
    append.  Without a cross-session fence, an incremental scanner can snapshot
    journal endpoints between those two operations and publish a newer job while
    an older sequence is still being appended elsewhere.  A tiny dedicated
    SQLite write transaction provides the same crash-released, cross-process
    mutex on macOS and Windows.  Callers keep only filesystem metadata/fsync
    work inside the fence; acquisition is bounded and fails closed on timeout.
    """
    if _main is None:
        raise SessionPersistenceError("MT recovery fence is not bound")
    base = _main._sessions_base()
    os.makedirs(base, exist_ok=True)
    path = os.path.join(base, ".mt_recovery_fence.sqlite3")
    timeout = max(0.0, float(timeout_sec))
    conn = sqlite3.connect(path, timeout=timeout, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS fence ("
            "singleton INTEGER PRIMARY KEY CHECK(singleton=1))"
        )
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        yield
        conn.execute("COMMIT")
    except BaseException:
        with contextlib.suppress(sqlite3.Error):
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


@contextlib.contextmanager
def admitted_mt_ownership_fence(
    directory: str,
    *,
    journal_timeout_sec: float | None = None,
    mt_timeout_sec: float = 0.05,
):
    """Acquire the two admitted-MT locks in their sole canonical order.

    A completion/admission transaction that took the global SQLite fence and
    then waited for a session ownership journal could deadlock against a
    session transaction waiting for that fence.  Centralizing ownership first
    also ensures journal contention consumes no part of the global scanner's
    availability budget.
    """
    with _pending_final_ownership_lock(directory, timeout_sec=journal_timeout_sec):
        with mt_recovery_fence(timeout_sec=mt_timeout_sec):
            yield


def _read_unresolved_mt_admissions_unlocked(
    directory: str,
    *,
    ownership: dict | None = None,
) -> list[dict]:
    """Every MT job durably admitted for one session that never completed.

    Mirror image of `_read_pending_final_jobs`, over the OTHER journal. Rows
    are deduplicated by `job_id` (the journal is append-only and a retried
    admission may repeat an id -- one completion marker resolves every copy),
    and returned in journal order so replay is deterministic.

    Rows without `durable_admission` are included too: those are the
    Ollama-outage backlog rows `SidecarServer.queue_untranslated` persists,
    which are outstanding translation work by exactly the same definition.
    """
    if ownership is None:
        ownership = _fold_pending_final_ownership_unlocked(directory)
    return list(ownership["unresolved_mt"])


def unfinished_mt_admissions_unproven(directory: str, *, timeout_sec: float = 0.05) -> int:
    """Admitted translation rows with no done marker, from the two journals
    alone: no sqlite proof, no ownership fold (a fold costs ~40 ms per finished
    translation and holds this lock). Only for a health hint; every completeness
    decision still uses the proven `outstanding_session_work`."""
    def ids(name):
        path = os.path.join(directory, name)
        if not os.path.exists(path):
            return set()
        return {row.get("job_id") for row in _iter_journal_rows(path) if row.get("job_id")}

    with _pending_final_ownership_lock(directory, timeout_sec=timeout_sec):
        return len(ids("deferred_jobs.jsonl") - ids("deferred_jobs.done.jsonl"))


def read_unresolved_mt_admissions(directory: str) -> list[dict]:
    with _pending_final_ownership_lock(directory):
        return _read_unresolved_mt_admissions_unlocked(directory)


def read_unresolved_mt_admission(directory: str, job_id: str) -> dict | None:
    """Read one pending MT job without proving unrelated result projections."""
    with _pending_final_ownership_lock(directory):
        return _fold_pending_final_ownership_unlocked(
            directory, unresolved_mt_job_id=job_id,
        )["unresolved_mt_admission"]


def resolve_admitted_mt(
    directory: str,
    job_id: str,
    *,
    result_bundle_sha256: str | None = None,
    manifest_sha256: str | None = None,
    outcome: str | None = None,
) -> None:
    """Append the completion marker that retires one admitted MT row.

    Same file and same `job_id` key `JobSchedulerMixin._mark_deferred_job_done`
    writes, so the live path and the recovery path retire rows through one
    vocabulary. Written through `_append_journal_row` (torn-tail healing): a
    hidden completion marker means an already-delivered translation gets
    replayed and duplicated.
    """
    if not job_id:
        return
    with admitted_mt_ownership_fence(directory):
        admission = None
        for candidate in _strict_journal_rows(
            os.path.join(directory, DEFERRED_JOBS_JOURNAL)
        ):
            if candidate.get("job_id") != str(job_id):
                continue
            if admission is not None and _deferred_immutable_row(
                admission
            ) != _deferred_immutable_row(candidate):
                raise SessionPersistenceError(
                    "authoritative MT admission rows conflict"
                )
            admission = candidate
        if admission is None:
            raise SessionPersistenceError(
                "deferred MT completion has no matching admission"
            )
        contract = admission.get("completion_contract")
        if contract == AUTHORITATIVE_RESULT_COMPLETION_CONTRACT:
            completion = {
                "job_id": str(job_id),
                "completed_at": time.time(),
                "completion_contract": contract,
                "outcome": outcome,
                "result_bundle_sha256": result_bundle_sha256,
                "manifest_sha256": manifest_sha256,
            }
            if not _deferred_mt_completion_is_valid(directory, admission, completion):
                raise SessionPersistenceError(
                    "authoritative MT completion binding is unavailable"
                )
        elif contract is None:
            if result_bundle_sha256 is not None or manifest_sha256 is not None:
                raise SessionPersistenceError(
                    "legacy MT completion cannot consume v1 result digests"
                )
            legacy_outcome = outcome or "legacy_compatibility"
            if legacy_outcome not in LEGACY_MT_COMPLETION_OUTCOMES:
                raise SessionPersistenceError("legacy MT completion outcome is invalid")
            completion = {
                "job_id": str(job_id),
                "completed_at": time.time(),
                "completion_contract": LEGACY_MT_COMPLETION_CONTRACT,
                "outcome": legacy_outcome,
            }
        else:
            raise SessionPersistenceError(
                "authoritative MT completion contract is unsupported"
            )
        for prior in _strict_journal_rows(
            os.path.join(directory, DEFERRED_JOBS_DONE_JOURNAL)
        ):
            if prior.get("job_id") == str(job_id) and _deferred_mt_completion_is_valid(
                directory, admission, prior
            ):
                return
        _append_pending_final_ownership_row(
            directory,
            DEFERRED_JOBS_DONE_JOURNAL,
            completion,
            lock_held=True,
        )


def outstanding_session_work(
    directory: str,
    *,
    expected_session_id: str | None = None,
    completion_session: tuple[str, tuple[int, int]] | None = None,
    verify_mt_completions: bool = True,
) -> dict:
    """The complete "what has this session admitted and not finished?" answer.

    ``verify_mt_completions=False`` skips the per-completion proof (about 40 ms
    each) and counts EVERY admitted translation as pending: an upper bound, so
    a caller can only under-claim completeness, never over-claim it.

    THE reconciliation every completeness decision goes through -- seal(),
    stop(), `post_job_runner.run_finalize` and `recover_durable_sessions` all
    call this rather than reading one journal each and disagreeing.
    """
    try:
        with _pending_final_ownership_lock(directory):
            ownership = _fold_pending_final_ownership_unlocked(
                directory, expected_session_id=expected_session_id,
                completion_session=completion_session,
                include_mt_completions=verify_mt_completions,
            )
            pending_finals = list(ownership["unresolved"])
            pending_mt = (
                _read_unresolved_mt_admissions_unlocked(directory, ownership=ownership)
                if verify_mt_completions else list(ownership["deferred_by_id"].values())
            )
            open_intervals = list(
                _read_open_capture_processing_intervals(directory).values()
            )
            review_required = [
                row
                for row in ownership["terminal_by_id"].values()
                if row.get("_proof_class") == "untranscribed_audio"
            ]
    except (OSError, SessionPersistenceError):
        # A corrupt ownership ledger is itself unresolved work. Keep the
        # completeness verdict fail-closed without leaking malformed content.
        pending_finals = []
        pending_mt = []
        open_intervals = [{"invalid": True}]
        review_required = []
    retryable_total = len(pending_finals) + len(pending_mt) + len(open_intervals)
    return {
        "pending_finals": pending_finals,
        "pending_mt": pending_mt,
        "open_capture_intervals": open_intervals,
        "review_required": review_required,
        "pending_final_count": len(pending_finals),
        "pending_mt_count": len(pending_mt),
        "open_capture_interval_count": len(open_intervals),
        "review_required_count": len(review_required),
        # `untranscribed_audio` is terminally processed and therefore must not
        # be scheduled in a retry loop, but it is not an accuracy-success
        # verdict. Keep the retry denominator separate from the public/durable
        # completeness veto so non-zero audio with no authoritative text stays
        # visibly review-required and can never turn `record_complete` green.
        "retryable_total": retryable_total,
        "total": retryable_total + len(review_required),
    }


def _spans_from_manifest(path: str,*,input_opener=None) -> list | None:
    """V10: reconstruct the transcript-span dicts (the shape relabel_transcript /
    _relabel_manifest consume) from a session's utterances.jsonl. Used by
    diarize-on-recover, where the in-memory _transcript_spans were lost with the
    crashed process but the crash-safe manifest survives on disk. Returns None if
    the manifest is missing/empty (the caller then only writes diarization.txt)."""
    if input_opener is None and not os.path.isfile(path):
        return None
    spans = []
    try:
        rows = _iter_journal_rows(path, input_opener=input_opener)
        for row in rows:
            spans.append(
                {
                    "ts": row.get("wall_ts", ""),
                    "speaker": row.get("speaker", _main.DEFAULT_SPEAKER),
                    "lang": row.get("lang", ""),
                    "original": row.get("asr_text", ""),
                    "translation": row.get("mt_text", ""),
                    "audio_start": float(row.get("audio_start") or 0.0),
                    "audio_end": float(row.get("audio_end") or 0.0),
                    "channel": row.get("channel", "mic"),
                    "utt_id": row.get("id"),
                }
            )
    except Exception:
        return None
    return spans or None


def _is_durable_session_dir(directory: str) -> bool:
    """True when this directory is a v2+ durable session, i.e. owned by
    `recover_durable_sessions` rather than by the legacy orphan pass."""
    try:
        with open(os.path.join(directory, "session.json"), encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return False
    try:
        return int(payload.get("schema_version", 0)) >= 2
    except (TypeError, ValueError):
        return False


_RECOVERED_MARKER_TEXT = (
    "Audio recovered from crash-safe .pcm on startup — this session did not "
    "stop cleanly (sidecar crash/kill), so transcript.txt may be partial or "
    "empty, but the raw audio is intact.\n"
)


def _verified_recovered_marker(directory: str) -> bool:
    """Validate the exact, stable recovery marker without following links."""
    marker = os.path.join(directory, "RECOVERED.txt")
    descriptor = -1
    try:
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(marker, flags)
        before = os.fstat(descriptor)
        expected = _RECOVERED_MARKER_TEXT.encode("utf-8")
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_size != len(expected)
        ):
            return False
        payload = bytearray()
        while len(payload) < len(expected):
            block = os.read(descriptor, len(expected) - len(payload))
            if not block:
                return False
            payload.extend(block)
        if bytes(payload) != expected or os.read(descriptor, 1):
            return False
        after = os.fstat(descriptor)
        return DurableSessionRecorder._recovery_identity(
            after
        ) == DurableSessionRecorder._recovery_identity(
            before
        ) and DurableSessionRecorder._path_still_names_snapshot(marker, before)
    except OSError:
        return False
    finally:
        if descriptor >= 0:
            with contextlib.suppress(OSError):
                os.close(descriptor)


def _ensure_recovered_marker(directory: str, *, before_publish=None) -> bool:
    """Publish and durably verify RECOVERED.txt before PCM retirement."""
    marker = os.path.join(directory, "RECOVERED.txt")
    if os.path.lexists(marker):
        if not _verified_recovered_marker(directory):
            return False
        descriptor = -1
        try:
            descriptor = os.open(
                marker,
                os.O_RDONLY
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0),
            )
            before = os.fstat(descriptor)
            os.fsync(descriptor)
            if not DurableSessionRecorder._path_still_names_snapshot(marker, before):
                return False
            _fsync_directory(directory)
            return _verified_recovered_marker(directory)
        except OSError:
            return False
        finally:
            if descriptor >= 0:
                with contextlib.suppress(OSError):
                    os.close(descriptor)
    temporary = marker + f".{uuid.uuid4().hex}.tmp"
    descriptor = -1
    try:
        descriptor = os.open(
            temporary,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        payload = _RECOVERED_MARKER_TEXT.encode("utf-8")
        offset = 0
        while offset < len(payload):
            written = os.write(descriptor, payload[offset:])
            if written <= 0:
                raise OSError("recovery marker write made no progress")
            offset += written
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = -1
        # Never replace an independently-created marker. Its exact verifier
        # decides whether cleanup is authorized.
        if os.path.lexists(marker):
            return _verified_recovered_marker(directory)
        if before_publish is not None:
            before_publish()
        os.replace(temporary, marker)
        _fsync_directory(directory)
        return _verified_recovered_marker(directory)
    except OSError:
        return False
    finally:
        if descriptor >= 0:
            with contextlib.suppress(OSError):
                os.close(descriptor)
        with contextlib.suppress(OSError):
            os.unlink(temporary)


def _replaceable_recovery_wave(path: str) -> bool:
    """True for absent or private regular invalid WAV paths only."""
    if not os.path.lexists(path):
        return True
    try:
        snapshot = os.lstat(path)
    except OSError:
        return False
    return (
        stat.S_ISREG(snapshot.st_mode)
        and snapshot.st_nlink == 1
        and snapshot.st_size
        <= DurableSessionRecorder._maximum_recovery_pcm_bytes() + 1024 * 1024
    )


def recover_orphaned_sessions(
    base: str | None = None,
    *,
    session_names: object | None = None,
    diarize: bool = False,
    diarize_dual: bool = False,
) -> int:
    """Recover legacy sessions through retained root and child authority.

    Legacy recovery predates the descriptor-anchored durable-session pass and
    performs several pathname operations while publishing and retiring audio.
    Pin both directory identities here and give that worker a descriptor-backed
    child path, so a same-name replacement cannot redirect any mutation.
    """
    base = base or _main._recordings_base()
    try:
        base_descriptor, base_identity, _base_anchored = _open_recovery_directory(base)
    except (OSError, SessionPersistenceError):
        return 0
    try:
        try:
            names = (
                sorted(
                    os.listdir(
                        base_descriptor if os.listdir in os.supports_fd else base
                    )
                )
                if session_names is None
                else tuple(session_names)
            )
            _assert_recovery_directory(base, base_identity)
        except (OSError, SessionPersistenceError, TypeError):
            return 0
        recovered = 0
        for name in names:
            if (
                not isinstance(name, str)
                or not name
                or os.path.basename(name) != name
                or name in {".", ".."}
            ):
                continue
            if session_lifecycle.is_tombstoned(name):
                continue
            try:
                with session_lifecycle.artifact_producer(name):
                    with _anchored_recovery_session(
                        base,
                        base_descriptor,
                        base_identity,
                        name,
                    ) as (worker_directory, _descriptor, _identity, _anchored):
                        if worker_directory is None:
                            continue
                        recovered += _recover_orphaned_sessions_path(
                            worker_directory,
                            session_names=(name,),
                            base_is_session=True,
                            diarize=diarize,
                            diarize_dual=diarize_dual,
                            directory_descriptor=_descriptor if _anchored else None,
                            directory_identity=_identity,
                        )
            except (
                OSError,
                SessionPersistenceError,
                session_lifecycle.SessionPurged,
                session_lifecycle.SessionWorkBusy,
            ):
                continue
        return recovered
    finally:
        os.close(base_descriptor)


def _recover_orphaned_sessions_path(
    base: str,
    *,
    session_names: object | None = None,
    diarize: bool = False,
    diarize_dual: bool = False,
    base_is_session: bool = False,
    directory_descriptor: int | None = None,
    directory_identity: tuple[int, int] | None = None,
) -> int:
    """Startup crash-recovery: convert any per-channel `.pcm` files left by a
    session that never reached a clean stop() into a recovered `audio.wav`, so a
    sidecar crash/kill mid-meeting never silently loses the audio. Sessions that
    finished (a wav already exists) just have their stray `.pcm` cleaned up.
    Best-effort and read-only w.r.t. everything except its own `.pcm` files.
    Returns the number of sessions recovered."""
    if not os.path.isdir(base):
        return 0
    from windows_session_output import ORDINARY_STATE_JOURNAL

    recovered = 0
    names = sorted(os.listdir(base)) if session_names is None else tuple(session_names)
    for name in names:
        if (
            not isinstance(name, str)
            or not name
            or os.path.basename(name) != name
            or name in {".", ".."}
        ):
            continue
        d = base if base_is_session else os.path.join(base, name)
        try:
            directory_info = os.lstat(d)
        except OSError:
            continue
        if not stat.S_ISDIR(directory_info.st_mode) or stat.S_ISLNK(
            directory_info.st_mode
        ):
            continue
        # 2026-08-06 audit (R-5). `_sessions_base()` returns
        # MALBIT_RECORDINGS_DIR when it is set -- the SAME directory
        # `_recordings_base()` returns -- and that variable is a real
        # user-facing setting (src-tauri reads it from config.json). With it
        # set, both recovery passes walk one tree, and this one runs FIRST:
        # it would write audio.wav for a crashed v2 durable session and delete
        # its .pcm files, after which `recover_durable_sessions` found a
        # lifecycle still "recording" with no PCM left, gave up, and marked
        # asr/mt/transcript "failed" -- losing the finalize replay for a
        # meeting whose audio was fine.
        #
        # A schema_version>=2 session belongs to the durable pass, which owns
        # its own crash handling and its own streaming .pcm -> wav path. Skip
        # it here rather than reordering the two passes: ownership is the
        # property that stays true if a third pass is ever added.
        # Presence, not parse success, establishes non-legacy ownership. A
        # torn/malformed/symlinked session.json is evidence for the durable
        # recovery lane and must never be laundered through legacy cleanup.
        if os.path.lexists(os.path.join(d, "session.json")):
            continue

        def require_no_framed_state():
            if directory_descriptor is not None:
                present = _recovery_child_entry_exists(
                    directory_descriptor, directory_identity, ORDINARY_STATE_JOURNAL
                )
            else:
                identity = directory_identity or _recovery_directory_identity(directory_info)
                _assert_recovery_directory(d, identity)
                try:
                    os.lstat(os.path.join(d, ORDINARY_STATE_JOURNAL))
                except FileNotFoundError:
                    _assert_recovery_directory(d, identity)
                    present = False
                else:
                    present = True
            if present:
                raise SessionPersistenceError("framed state owns startup recovery")

        try:
            require_no_framed_state()
        except (OSError, SessionPersistenceError):
            continue

        pcm_presence = {
            channel: os.path.join(d, f"{channel}.pcm")
            for channel in DurableSessionRecorder.CHANNELS
            if os.path.lexists(os.path.join(d, f"{channel}.pcm"))
        }
        if not pcm_presence:
            continue
        # P0-11 (Jul 21 FOLLOW-UP audit): recovery must reason PER CHANNEL, not
        # "does *any* wav exist". The old `has_wav = any(audio/mic/system.wav)`
        # gate deleted EVERY .pcm the moment a single wav was present — so a
        # partial dual save (mic.wav written, system.wav failed, both .pcm
        # correctly retained by stop()'s guard) lost the system channel forever
        # on the next startup: mic.wav made has_wav True, and both .pcm were
        # wiped. A channel's crash-safe .pcm may only be deleted once THAT
        # channel's audio is durably on disk.
        pcm_channels = sorted(pcm_presence)
        pcm_metadata: dict[str, tuple[str, int, tuple[int, ...]]] = {}
        invalid_pcm_channels = set()
        for channel, pcm_path in sorted(pcm_presence.items()):
            try:
                metadata = os.lstat(pcm_path)
            except OSError:
                invalid_pcm_channels.add(channel)
                continue
            try:
                DurableSessionRecorder._validate_recovery_pcm_snapshot(
                    metadata, label=f"{channel} PCM"
                )
            except SessionPersistenceError:
                # Empty, partial-sample, non-regular, and unreadable recovery
                # sources are evidence of an incomplete recovery.  Never
                # delete them merely because they could not be decoded.
                invalid_pcm_channels.add(channel)
                continue
            pcm_metadata[channel] = (
                pcm_path,
                metadata.st_size // 2,
                DurableSessionRecorder._recovery_identity(metadata),
            )
        if not pcm_metadata:
            continue

        # A prior attempt may already have retired one channel's PCM after its
        # own WAV committed.  Include recognizable channel WAVs when deciding
        # whether the remaining source belongs to a multi-channel session;
        # otherwise system.pcm + mic.wav is misclassified as a single stream
        # and audio.wav can be mistaken for the system channel's authority.
        channel_evidence = set(pcm_channels)
        for channel in DurableSessionRecorder.CHANNELS:
            if os.path.lexists(os.path.join(d, f"{channel}.wav")):
                channel_evidence.add(channel)
        is_multi = len(channel_evidence) > 1

        def _channel_persisted(ch: str, _d=d, _multi=is_multi) -> bool:
            # Durably saved iff the channel's OWN lossless wav exists (the
            # per-channel dual-mode file), OR — for a single-stream session —
            # the canonical audio.wav, which IS that one channel. In a DUAL
            # session audio.wav is only a lossy mix, so it does NOT count as a
            # per-channel persist; the separate {mic,system}.wav are the source
            # of truth (per-speaker/training audio).
            metadata = pcm_metadata.get(ch)
            if metadata is None:
                return False
            target = os.path.join(_d, f"{ch}.wav" if _multi else "audio.wav")
            return DurableSessionRecorder._pcm_wave_equivalent(metadata[0], target)

        def _channel_wavs() -> list[str]:
            if not is_multi:
                return []
            paths = []
            for channel in sorted(channel_evidence):
                target = os.path.join(d, f"{channel}.wav")
                metadata = pcm_metadata.get(channel)
                if metadata is not None:
                    if not DurableSessionRecorder._pcm_wave_equivalent(
                        metadata[0], target
                    ):
                        return []
                elif not DurableSessionRecorder._valid_wave(target):
                    return []
                paths.append(target)
            return paths

        def _all_authorities_exact() -> bool:
            if invalid_pcm_channels or set(pcm_metadata) != set(pcm_presence):
                return False
            if not all(_channel_persisted(ch) for ch in pcm_metadata):
                return False
            if not is_multi:
                return True
            sources = _channel_wavs()
            return bool(sources) and DurableSessionRecorder._wave_mix_equivalent(
                sources, os.path.join(d, "audio.wav")
            )

        def _retire_all_pcm() -> bool:
            require_no_framed_state()

            def retirement_authority_exact() -> bool:
                # Re-sync/revalidate the marker inside the descriptor-locked
                # retirement transaction as well as before entering it.
                require_no_framed_state()
                return (
                    _ensure_recovered_marker(d, before_publish=require_no_framed_state)
                    and _all_authorities_exact()
                )

            validators = {
                channel: retirement_authority_exact for channel in pcm_metadata
            }
            return DurableSessionRecorder._retire_owned_pcm_set(
                d,
                {channel: row[0] for channel, row in pcm_metadata.items()},
                validators=validators,
                before_retire=require_no_framed_state,
            )

        if _all_authorities_exact():
            # Every channel is already durably saved elsewhere — these .pcm are
            # stray leftovers of a prior recovery. Backfill and verify the
            # durable marker before atomically retiring the complete set.
            try:
                require_no_framed_state()
                if _ensure_recovered_marker(d, before_publish=require_no_framed_state):
                    _retire_all_pcm()
            except (OSError, SessionPersistenceError):
                pass
            continue
        try:
            published = False
            # Write a per-channel wav for every UN-persisted channel we could
            # validate (dual/multi only — a single-stream session's canonical
            # file is audio.wav). A valid but length-conflicting WAV is neither
            # overwritten nor allowed to retire the PCM: both artifacts remain
            # for explicit reconciliation rather than guessing which is true.
            if is_multi:
                for ch, (pcm_path, _expected_frames, _identity) in pcm_metadata.items():
                    channel_wav = os.path.join(d, f"{ch}.wav")
                    if _channel_persisted(ch):
                        continue
                    if DurableSessionRecorder._valid_wave(channel_wav):
                        append_capture_incident(
                            "startup_recovery",
                            "authority_conflict",
                            source="sidecar",
                            session_id=name,
                            reason=f"{ch}-wav-content-conflicts-with-pcm",
                        )
                        continue
                    if not _replaceable_recovery_wave(channel_wav):
                        append_capture_incident(
                            "startup_recovery",
                            "authority_conflict",
                            source="sidecar",
                            session_id=name,
                            reason=f"{ch}-wav-path-is-not-replaceable",
                        )
                        continue
                    DurableSessionRecorder._stream_pcm_to_wav(
                        pcm_path, channel_wav, before_publish=require_no_framed_state
                    )
                    if not DurableSessionRecorder._pcm_wave_equivalent(
                        pcm_path, channel_wav
                    ):
                        raise SessionPersistenceError(
                            f"recovered {ch} WAV did not match canonical PCM"
                        )
                    published = True

                channel_wavs = _channel_wavs()
                if channel_wavs:
                    audio_wav = os.path.join(d, "audio.wav")
                    if not DurableSessionRecorder._wave_mix_equivalent(
                        channel_wavs, audio_wav
                    ):
                        if DurableSessionRecorder._valid_wave(audio_wav):
                            append_capture_incident(
                                "startup_recovery",
                                "authority_conflict",
                                source="sidecar",
                                session_id=name,
                                reason=(
                                    "audio-wav-content-conflicts-with-channel-wavs"
                                ),
                            )
                            continue
                        if not _replaceable_recovery_wave(audio_wav):
                            append_capture_incident(
                                "startup_recovery",
                                "authority_conflict",
                                source="sidecar",
                                session_id=name,
                                reason="audio-wav-path-is-not-replaceable",
                            )
                            continue
                        DurableSessionRecorder._stream_wave_mix(
                            channel_wavs, audio_wav, before_publish=require_no_framed_state
                        )
                        if not DurableSessionRecorder._wave_mix_equivalent(
                            channel_wavs, audio_wav
                        ):
                            raise SessionPersistenceError(
                                "recovered playback WAV did not match channels"
                            )
                        published = True
            else:
                ch, (pcm_path, _expected_frames, _identity) = next(
                    iter(pcm_metadata.items())
                )
                audio_wav = os.path.join(d, "audio.wav")
                if not _channel_persisted(ch):
                    if DurableSessionRecorder._valid_wave(audio_wav):
                        append_capture_incident(
                            "startup_recovery",
                            "authority_conflict",
                            source="sidecar",
                            session_id=name,
                            reason="audio-wav-content-conflicts-with-pcm",
                        )
                        continue
                    if not _replaceable_recovery_wave(audio_wav):
                        append_capture_incident(
                            "startup_recovery",
                            "authority_conflict",
                            source="sidecar",
                            session_id=name,
                            reason="audio-wav-path-is-not-replaceable",
                        )
                        continue
                    DurableSessionRecorder._stream_pcm_to_wav(
                        pcm_path, audio_wav, before_publish=require_no_framed_state
                    )
                    if not DurableSessionRecorder._pcm_wave_equivalent(
                        pcm_path, audio_wav
                    ):
                        raise SessionPersistenceError(
                            "recovered WAV did not match canonical PCM"
                        )
                    published = True

            if not _all_authorities_exact():
                # One invalid/missing/conflicting peer fences the complete
                # cohort. Never retire a covered channel independently.
                continue

            require_no_framed_state()
            if not _ensure_recovered_marker(d, before_publish=require_no_framed_state):
                # A marker is part of the durable recovery transaction, not a
                # cosmetic afterthought. Retry/backfill it on the next pass.
                continue
            # V10 (Meeting Plan V2): a crash-ended session never ran the offline
            # diarization pass (the 2026-07-13 evening session had NO
            # diarization.txt at all). Optionally run it now on the recovered
            # audio, reusing the exact V16 machinery (backend dispatch, transcript
            # + manifest relabel) by reconstructing transcript spans from the
            # crash-safe utterances.jsonl the incremental writer left on disk.
            # The default startup path only restores audio. Offline callers
            # can explicitly request the existing speaker projection as well.
            if diarize and not os.path.exists(os.path.join(d, "diarization.txt")):
                try:
                    output_writer = input_opener = None
                    if directory_descriptor is not None:
                        def output_writer(leaf, payload):
                            return _write_legacy_recovery_output(
                                directory_descriptor, directory_identity, name, leaf, payload)

                        def input_opener(leaf):
                            return _open_legacy_recovery_input(
                                directory_descriptor, directory_identity, name, leaf)
                    # Diarization itself requires complete in-memory samples.
                    # Keep the default startup path streaming-only; pay this
                    # allocation solely when the operator explicitly enables
                    # synchronous diarization-on-recovery.
                    channels = {}
                    for ch in sorted(channel_evidence):
                        source_path = os.path.join(
                            d, f"{ch}.wav" if is_multi else "audio.wav"
                        )
                        if not DurableSessionRecorder._valid_wave(source_path):
                            continue
                        with _wave.open(source_path, "rb") as source:
                            raw = source.readframes(source.getnframes())
                        channels[ch] = (
                            np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                        )
                    with _wave.open(os.path.join(d, "audio.wav"), "rb") as source:
                        raw_mix = source.readframes(source.getnframes())
                    mix = (
                        np.frombuffer(raw_mix, dtype="<i2").astype(np.float32) / 32768.0
                    )
                    # WP-D3 (2026-08-17 plan, item 17b): same fix as stop()'s
                    # live path — "system" is not always the channel that
                    # owns the transcript spans (see _pick_diar_channel).
                    spans = _spans_from_manifest(
                        os.path.join(d, "utterances.jsonl"), input_opener=input_opener)
                    if (
                        diarize_dual
                        and "mic" in channels
                        and "system" in channels
                    ):
                        SessionRecorder._maybe_diarize_dual(
                            d, channels, spans, output_writer=output_writer,
                            input_opener=input_opener, synchronous=True)
                    else:
                        diar_channel = SessionRecorder._pick_diar_channel(
                            channels, spans
                        )
                        diar_pcm = (
                            channels.get(diar_channel, mix) if diar_channel else mix
                        )
                        SessionRecorder._maybe_diarize(
                            d, diar_pcm, spans, diar_channel=diar_channel or "mic",
                            output_writer=output_writer, input_opener=input_opener,
                            synchronous=True,
                        )
                except Exception as e:
                    print(
                        f"[recorder] diarize-on-recover skipped for {d}: {e}",
                        flush=True,
                    )
            # Revalidate and retire the complete owned set as one locked
            # transaction. Any newly-arrived byte or replaced path preserves
            # the PCM evidence for the next pass.
            _retire_all_pcm()
            if published:
                recovered += 1
            append_capture_incident(
                "startup_recovery",
                "orphan_audio_recovered",
                source="sidecar",
                session_id=name,
                reason="crash-safe-pcm-published",
            )
            print(f"[recorder] recovered orphaned audio -> {d}/audio.wav", flush=True)
        except Exception as e:
            append_capture_incident(
                "startup_recovery",
                "failed",
                source="sidecar",
                session_id=name,
                reason=type(e).__name__,
            )
            print(f"[recorder] recovery failed for {d}: {e}", flush=True)
    if recovered:
        print(f"[recorder] recovered {recovered} crashed session(s)", flush=True)
    return recovered


_SAVE_RETRY_MAX_SEC = 5.0  # longest pause between tries to take the session lease
_SAVE_STALL_SEC = 60.0  # a final save running this long is reported
_SAVE_STALL_AGAIN_SEC = 300.0
_RECOVERY_BUSY_RETRY_SEC = 2.0  # before the second pass over busy meetings at startup
def _pool_state() -> str:
    """How many shared-pool threads are busy, and where (file:function:line, innermost first)."""
    frames = sys._current_frames()
    pool, busy = [], []
    for thread in threading.enumerate():
        if thread.name.startswith("asyncio_") and thread.ident in frames:
            pool.append(thread)
            stack = traceback.extract_stack(frames[thread.ident])
            if stack[-1].name != "_worker":  # an idle pool thread waits inside _worker
                busy.append(_worker_stack(thread.ident, depth=3))
    return f"pool threads {len(pool)}, busy {len(busy)}" + "".join(f" | {item}" for item in busy[:16])


def _worker_stack(thread_id, depth: int = 12) -> str:
    """Innermost frames of one thread as file:function:line, nothing else."""
    frame = sys._current_frames().get(thread_id)
    if frame is None:
        return "no worker thread"
    return " <- ".join(
        f"{item.filename.replace(chr(92), '/').rsplit('/', 1)[-1]}:{item.name}:{item.lineno}"
        for item in reversed(traceback.extract_stack(frame)[-depth:])
    )


class SessionRecoveryMixin:
    """Stop/seal/finalize + pending-final-job-journal methods `SidecarServer`
    (main.py) inherits, alongside `protocol_handlers.ProtocolHandlerMixin`.
    See module docstring for what stays on SidecarServer directly."""

    def journal_pending_final_job(
        self,
        *,
        session_id: str | None,
        channel: str,
        utterance_id,
        audio_start: float | None,
        audio_end: float | None,
        audio_start_sample: int | None = None,
        audio_end_sample: int | None = None,
    ) -> str | None:
        """RE_AUDIT_2026-07-27 P1 finding 2: durably record that a final
        ASR/MT job is about to execute BEFORE any of its work (the Whisper
        decode, then the translate call) runs.

        stage_authoritative_mt/_persist_deferred_job above already journal a
        final MT job once ASR has produced text and it's been admitted for
        translation — but the ASR decode step itself, and the in-flight
        utterance audio buffer feeding it, had no durable record at all: a
        crash (or, historically, Stop's synchronous `pipeline.stop()`
        cancelling `_stt_task` mid-decode) simply dropped it, leaving only a
        human-readable processing-fault string with no way to know WHICH
        utterance was lost or replay it. This journal entry is that missing
        resumable record (session id, channel, utterance id, source audio
        span); resolve_pending_final_job below retires it once the ASR text
        has been produced and handed off (at which point
        stage_authoritative_mt's own journal owns durability for the
        translate step). Best-effort: a write failure is logged, never
        raised — this is a crash-recovery aid, not a correctness gate for
        the live path."""
        if not session_id:
            return None
        directory, pending_path, _ = _pending_final_paths(str(session_id))
        if not os.path.isdir(directory):
            return None
        if channel not in DurableSessionRecorder.CHANNELS:
            return None
        # Capture-only/premodel ranges use deterministic sample-boundary ids.
        # Repeating Stop after a lost acknowledgement, or recovering after a
        # crash between journal and seal, may append the same row again; the
        # reader deduplicates by job_id so that retry never schedules duplicate
        # transcription. Normal live utterances retain unique attempt ids.
        if str(utterance_id).startswith("capture_prefix:"):
            job_id = f"{session_id}:{channel}:{utterance_id}"
        else:
            job_id = f"{session_id}:{channel}:{utterance_id}:{uuid.uuid4().hex[:8]}"
        row = {
            "job_id": job_id,
            "session_id": session_id,
            "channel": channel,
            "utterance_id": utterance_id,
            "audio_start": audio_start,
            "audio_end": audio_end,
            "created_at": time.time(),
        }
        if audio_start_sample is not None or audio_end_sample is not None:
            if (
                not isinstance(audio_start_sample, int)
                or isinstance(audio_start_sample, bool)
                or not isinstance(audio_end_sample, int)
                or isinstance(audio_end_sample, bool)
                or audio_start_sample < 0
                or audio_end_sample <= audio_start_sample
            ):
                return None
            try:
                pcm_bytes = os.path.getsize(os.path.join(directory, f"{channel}.pcm"))
            except OSError:
                return None
            if pcm_bytes % 2 or audio_end_sample > pcm_bytes // 2:
                return None
            row["audio_start_sample"] = audio_start_sample
            row["audio_end_sample"] = audio_end_sample
        try:
            with _pending_final_ownership_lock(directory):
                runtime_rows = self._runtime_pending_final_rows(directory)
                if row.get("audio_start_sample") is not None:
                    for prior in runtime_rows.values():
                        if (
                            prior.get("channel") == channel
                            and prior.get("audio_start_sample") is not None
                            and audio_start_sample < prior["audio_end_sample"]
                            and audio_end_sample > prior["audio_start_sample"]
                        ):
                            return None
                _append_pending_final_ownership_row(
                    directory, "pending_finals.jsonl", row, lock_held=True
                )
                runtime_rows[job_id] = row
        except OSError as exc:
            print(f"[sidecar] failed to journal pending final job: {exc}", flush=True)
            return None
        return job_id

    def record_pending_final_asr_proof(
        self,
        *,
        session_id: str | None,
        job_id: str | None,
        channel: str,
        audio_start_sample: int,
        audio_end_sample: int,
        text: str,
        language: str,
        direction: str,
        decoder_text: str = "",
        decision: str = "legacy_result",
        expected_audio_sha256: str | None = None,
        snapshot_deadline: float | None = None,
        require_new_winner: bool = False,
    ) -> bool:
        """Bind one decoded fragment to its exact durable pending owner.

        This deliberately does not reuse a mutable ThoughtAccumulator span: a
        thought may merge several VAD fragments, while ownership belongs to
        each individual pending core.
        """
        if not session_id or not job_id or not str(text).strip():
            return False
        if type(require_new_winner) is not bool:
            raise SessionPersistenceError("pending-final ASR winner mode is invalid")
        if expected_audio_sha256 is not None and (
            type(expected_audio_sha256) is not str
            or not re.fullmatch(r"[0-9a-f]{64}", expected_audio_sha256)
        ):
            raise SessionPersistenceError("pending-final ASR snapshot digest is invalid")
        def snapshot_budget():
            if expected_audio_sha256 is not None and (
                type(snapshot_deadline) not in (int, float)
                or not math.isfinite(snapshot_deadline)
                or time.monotonic() >= snapshot_deadline
            ):
                raise SessionPersistenceError("pending-final ASR snapshot original deadline expired")
        snapshot_budget()
        directory = os.path.join(_main._sessions_base(), str(session_id))
        left = int(audio_start_sample)
        right = int(audio_end_sample)
        if (channel not in DurableSessionRecorder.CHANNELS
            or not isinstance(audio_start_sample, int) or isinstance(audio_start_sample, bool)
            or not isinstance(audio_end_sample, int) or isinstance(audio_end_sample, bool)
            or left < 0 or right <= left
            or os.path.basename(str(session_id)) != str(session_id)):
            raise SessionPersistenceError("pending-final ASR proof caller identity or bounds are invalid")
        with _pending_final_ownership_lock(directory):
            recorder = getattr(self, "active_recorder", None)
            if (
                getattr(recorder, "session_id", None) == str(session_id)
                and getattr(recorder, "dir", None) == directory
            ):
                handle = getattr(recorder, "_pcm_files", {}).get(channel)
                if handle is not None and expected_audio_sha256 is None:
                    handle.flush()
            # The durable journal, not a per-server cache, arbitrates across
            # live attempts and reopened/recovery owners under the same lock.
            strict_audio = None
            def strict_target(actual_channel, actual_left, actual_right):
                nonlocal strict_audio
                if (actual_channel, actual_left, actual_right) != (channel, left, right):
                    raise SessionPersistenceError("pending-final ASR snapshot reader owner changed")
                strict_audio = _read_pending_final_snapshot_audio(
                    directory, channel, left, right, expected_digest=expected_audio_sha256,
                    deadline=snapshot_deadline, recorder=recorder)
                return hashlib.sha256(strict_audio).hexdigest()
            ownership = _pending_final_proof_admission_unlocked(
                directory, str(job_id), target_audio=strict_target if expected_audio_sha256 is not None else None)
            pending = ownership["pending"]
            if pending is None or any(
                pending.get(field) != value
                for field, value in (
                    ("session_id", str(session_id)),
                    ("channel", channel),
                    ("audio_start_sample", left),
                    ("audio_end_sample", right),
                )
            ):
                raise SessionPersistenceError(
                    "pending-final ASR proof does not match its durable owner"
                )
            if ownership["retired"]:
                return False
            if require_new_winner and ownership["winner"] is not None:
                # Equal replay proves persistence, never a second dispatch.
                return False
            expected_bytes = (right - left) * 2
            try:
                audio_path = os.path.join(directory, f"{channel}.pcm")
                if expected_audio_sha256 is None:
                    with open(audio_path, "rb") as source:
                        source.seek(left * 2)
                        exact_audio = source.read(expected_bytes)
                else:
                    if strict_audio is None:
                        raise SessionPersistenceError("pending-final ASR strict snapshot reader did not produce authority")
                    exact_audio = strict_audio
            except OSError as exc:
                raise SessionPersistenceError(
                    "pending-final ASR proof audio is unavailable"
                ) from exc
            if len(exact_audio) != expected_bytes:
                raise SessionPersistenceError(
                    "pending-final ASR proof audio is shorter than its owner"
                )
            if (expected_audio_sha256 is not None
                and hashlib.sha256(exact_audio).hexdigest() != expected_audio_sha256):
                raise SessionPersistenceError("pending-final ASR snapshot audio changed before proof")
            try:
                lineage_fragment = asr_lineage.fragment(
                    pending_final_job_id=str(job_id),
                    fragment_id=str(pending.get("utterance_id") or job_id),
                    decoder_text=decoder_text,
                    accepted_text=str(text),
                    decision=decision,
                )
            except asr_lineage.ASRLineageError as exc:
                raise SessionPersistenceError(
                    "pending-final ASR lineage is invalid"
                ) from exc
            row = {
                "event": "pending_final_asr_proof",
                "session_id": str(session_id),
                "job_id": str(job_id),
                "channel": channel,
                "audio_start_sample": left,
                "audio_end_sample": right,
                "text": str(text),
                "text_sha256": hashlib.sha256(str(text).encode("utf-8")).hexdigest(),
                "audio_sha256": hashlib.sha256(exact_audio).hexdigest(),
                "language": str(language or ""),
                "direction": str(direction or ""),
                "decoder_text": lineage_fragment["decoder_text"],
                "asr_decision": lineage_fragment["decision"],
                "wall_time": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
            }
            snapshot_budget()
            winner = ownership["winner"]
            if winner is not None:
                # Reuse an identical durable winner, including its original
                # publication time. A differing result must never corrupt the
                # journal or replace the existing in-process winner.
                if any(winner.get(field) != row.get(field) for field in (
                    "text_sha256", "audio_sha256", "language", "direction",
                    "decoder_text", "asr_decision",
                )):
                    raise SessionPersistenceError("pending-final ASR proofs conflict")
                # A complete visible row can survive a lost creation-directory
                # fsync acknowledgment. Re-establish persistence before reuse;
                # reading its bytes alone is not a durability acknowledgment.
                proof_path = os.path.join(directory, "events.jsonl")
                with _journal_file_lock(proof_path):
                    def private_snapshot(value):
                        if (not stat.S_ISREG(value.st_mode)
                            or int(getattr(value, "st_reparse_tag", 0) or 0) != 0
                            or value.st_nlink != 1
                            or (hasattr(os, "getuid") and value.st_uid != os.getuid())
                            or value.st_mode & 0o022
                            or not 0 <= value.st_size <= _MAX_RECOVERY_JOURNAL_BYTES):
                            raise SessionPersistenceError("pending-final replay journal is not private")
                        return _pending_final_journal_generation(value)
                    admitted = private_snapshot(os.lstat(proof_path))
                    if admitted != ownership["events_generation"]:
                        raise SessionPersistenceError("pending-final replay winner journal generation changed")
                    flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
                    flags |= getattr(os, "O_NONBLOCK", 0)
                    flags |= getattr(os, "O_NOFOLLOW", 0)
                    descriptor = os.open(proof_path, flags)
                    try:
                        if (private_snapshot(os.fstat(descriptor)) != admitted
                            or private_snapshot(os.lstat(proof_path)) != admitted):
                            raise SessionPersistenceError("pending-final replay journal identity changed")
                        os.fsync(descriptor)
                        _fsync_directory(directory)
                        if (private_snapshot(os.fstat(descriptor)) != admitted
                            or private_snapshot(os.lstat(proof_path)) != admitted):
                            raise SessionPersistenceError("pending-final replay journal identity changed")
                    finally:
                        os.close(descriptor)
                row = winner
            else:
                _append_pending_final_ownership_row(
                    directory, "events.jsonl", row, lock_held=True
                )
            proofs = getattr(self, "_pending_final_runtime_proofs", None)
            if not isinstance(proofs, dict):
                proofs = self._pending_final_runtime_proofs = {}
            proofs[str(job_id)] = dict(row)
        return True

    def pending_final_asr_proof_snapshot(
        self,
        *,
        session_id: str | None,
        job_id: str | None,
    ) -> dict | None:
        """Return the exact in-process proof atom just durably appended.

        The snapshot is used only to construct the ordered MT-owner manifest;
        the recovery fold independently re-reads and verifies the proof row and
        canonical PCM before granting ownership transfer.
        """
        if not session_id or not job_id:
            return None
        proof = getattr(self, "_pending_final_runtime_proofs", {}).get(str(job_id))
        if not isinstance(proof, dict) or proof.get("session_id") != str(session_id):
            return None
        return dict(proof)

    def commit_pending_final_job(
        self,
        *,
        session_id: str | None,
        job_id: str | None,
        channel: str,
        audio_start_sample: int,
        audio_end_sample: int,
        mt_job_id: str | None = None,
    ) -> bool:
        """Durably prove a pending decode's entire ASR commit before retire.

        A done marker is only an intent to retire and is deliberately not
        coverage authority. This event is written after every thought from the
        decode has committed, binding the original pending id to its exact core
        sample interval so crash recovery can avoid both a hole and a replay.
        """
        if not session_id or not job_id:
            return False
        directory = os.path.join(_main._sessions_base(), str(session_id))
        if not os.path.isdir(directory):
            return False
        left = max(0, int(audio_start_sample))
        right = max(left, int(audio_end_sample))
        with _pending_final_ownership_lock(directory):
            ownership = _fold_pending_final_ownership_unlocked(
                directory, transfer_mt_job_id=str(mt_job_id or ""),
            )
            pending = ownership["pending_by_id"].get(str(job_id))
            if pending is None or any(
                pending.get(field) != value
                for field, value in (
                    ("session_id", str(session_id)),
                    ("channel", channel),
                    ("audio_start_sample", left),
                    ("audio_end_sample", right),
                )
            ):
                raise SessionPersistenceError(
                    "pending-final commit does not match its durable owner"
                )
            if str(job_id) not in ownership["asr_proof_by_id"]:
                raise SessionPersistenceError(
                    "pending-final commit lacks a job-scoped ASR proof"
                )
            deferred = ownership["deferred_by_id"].get(str(mt_job_id or ""))
            if (
                deferred is None
                or deferred.get("session_id") != str(session_id)
                or ownership["delegated_by_pending"].get(str(job_id)) != str(mt_job_id)
            ):
                raise SessionPersistenceError(
                    "pending-final commit lacks durable MT admission"
                )
            _append_pending_final_ownership_row(
                directory,
                "events.jsonl",
                {
                    "event": "pending_final_committed",
                    "session_id": str(session_id),
                    "job_id": str(job_id),
                    "channel": channel,
                    "audio_start_sample": left,
                    "audio_end_sample": right,
                    "mt_job_id": str(mt_job_id),
                    "disposition": "committed",
                    "wall_time": _datetime.datetime.now(
                        _datetime.timezone.utc
                    ).isoformat(),
                },
                lock_held=True,
            )
        return True

    def record_pending_final_unsupported_language(
        self, session_id: str, job_id: str, evidence: dict | None, gate: dict | None,
        *, confirmed_cut: int | None = None,
    ) -> bool:
        """Retire an exclusion or requeue exact ranges at an evidenced cut."""
        if not session_id or not job_id or os.path.basename(session_id) != session_id:
            return False
        proof_fields = _unsupported_language_proof_fields(evidence, gate)
        if proof_fields is None and confirmed_cut is None:
            return False
        directory, pending_path, _ = _pending_final_paths(session_id)
        with _pending_final_ownership_lock(directory):
            ownership = _pending_final_proof_admission_unlocked(
                directory, job_id, max_audio_samples=120 * 16000
            )
            if ownership["retired"] or ownership["winner"] is not None:
                return False
            pending = ownership["pending"]
            start, end = pending["audio_start_sample"], pending["audio_end_sample"]
            if 16000 <= end - start <= 12 * 16000:
                with open(os.path.join(directory, f"{pending['channel']}.pcm"), "rb") as pcm:
                    pcm.seek(start * 2)
                    raw = pcm.read((end - start) * 2)
                if hashlib.sha256(raw).hexdigest() != ownership["audio_sha256"]:
                    raise SessionPersistenceError("unsupported audio changed while selecting recovery")
                if confirmed_cut is None:
                    cuts = _unsupported_split_offsets(raw)
                elif type(confirmed_cut) is int and 8000 <= confirmed_cut <= end - start - 8000:
                    cuts = [confirmed_cut]
                else:
                    return False
                if cuts:
                    try:
                        _replace_pending_final_with_children_unlocked(
                            directory, pending_path, pending, cuts
                        )
                    finally:
                        getattr(self, "_pending_final_runtime_rows", {}).pop(
                            os.path.realpath(directory), None
                        )
                    return confirmed_cut is not None
            if confirmed_cut is not None:
                return False
            _append_pending_final_ownership_row(directory, "events.jsonl", {
                "event": "pending_final_terminal",
                "session_id": session_id,
                "job_id": job_id,
                "channel": pending["channel"],
                "audio_start_sample": pending["audio_start_sample"],
                "audio_end_sample": pending["audio_end_sample"],
                "disposition": "unsupported_language",
                "audio_sha256": ownership["audio_sha256"],
                "evidence_version": 1,
                "reason": "third_language_probability",
                **proof_fields,
            }, lock_held=True)
        return True

    def record_pending_final_dropped(
        self, session_id: str, job_id: str, reason: str,
    ) -> bool:
        """Retire an exact row whose live decode ended with nothing to replay.

        Exact rows are only retired by terminal proof; a bare done marker
        leaves them open and Stop-time finalize decodes them again. This
        records the live decision (the drop reason) as that proof, so a final
        the live path already decided is never replayed. A row that already
        carries an ASR proof or terminal is left to its owner (False).
        """
        if not session_id or not job_id or os.path.basename(session_id) != session_id:
            return False
        token = re.sub(r"[^a-z0-9_.:-]+", "_", str(reason or "").lower()).strip("_")[:64]
        directory, _pending_path, _done_path = _pending_final_paths(session_id)
        with _pending_final_ownership_lock(directory):
            ownership = _pending_final_proof_admission_unlocked(
                directory, job_id, max_audio_samples=120 * 16000
            )
            if ownership["retired"] or ownership["winner"] is not None:
                return False
            pending = ownership["pending"]
            _append_pending_final_ownership_row(directory, "events.jsonl", {
                "event": "pending_final_terminal",
                "session_id": session_id,
                "job_id": job_id,
                "channel": pending["channel"],
                "audio_start_sample": pending["audio_start_sample"],
                "audio_end_sample": pending["audio_end_sample"],
                "disposition": "untranscribed_audio",
                "audio_sha256": ownership["audio_sha256"],
                "evidence_version": 1,
                "reason": token or "live_final_dropped",
                "model_config_sha256": hashlib.sha256(json.dumps({
                    "model": get_config().asr_model or "",
                    "policy": "live_final_decode",
                    "sample_rate": SESSION_SAMPLE_RATE,
                }, sort_keys=True).encode("utf-8")).hexdigest(),
                "wall_time": time.time(),
            }, lock_held=True)
            _append_pending_final_ownership_row(
                directory, "pending_finals.done.jsonl",
                {"job_id": job_id, "resolved_at": time.time()}, lock_held=True,
            )
        return True

    def resolve_pending_final_job(
        self,
        session_id: str | None,
        job_id: str | None,
    ) -> None:
        """Mark a previously-journaled pending final job resolved: either it
        completed normally (ASR text produced and hand off to MT durable
        admission — see journal_pending_final_job), or it was legitimately
        dropped (VAD/hallucination gate, empty decode, a sleep/suspend-gap
        drop) with nothing left to replay. Best-effort: a failure here only
        means startup recovery may redundantly re-run already-completed
        work, never that work is lost — the unresolved row is still there
        and canonical audio is still durable either way."""
        if not session_id or not job_id:
            return
        directory, _, done_path = _pending_final_paths(str(session_id))
        if not os.path.isdir(directory):
            return
        try:
            _append_pending_final_ownership_row(
                directory,
                "pending_finals.done.jsonl",
                {"job_id": job_id, "resolved_at": time.time()},
            )
        except OSError as exc:
            print(f"[sidecar] failed to resolve pending final job: {exc}", flush=True)

    def _durable_capture_end_sample(self, session_id: str, channel: str) -> int:
        if (
            isinstance(self.active_recorder, DurableSessionRecorder)
            and self.active_recorder.session_id == session_id
        ):
            return int(self.active_recorder._sample_counts.get(channel, 0))
        return 0

    def _has_durable_capture_session(self, session_id: str) -> bool:
        return (
            isinstance(self.active_recorder, DurableSessionRecorder)
            and self.active_recorder.session_id == session_id
            and self.active_recorder.dir is not None
            and self.active_recorder._capture_admitted is True
            and not self.active_recorder._sealed
        )

    async def _wait_for_native_helper_ledger_readiness(
        self,
        recorder,
        session_id: str,
        tokens: set[tuple[str, int]] | tuple[tuple[str, int], ...],
        *,
        timeout_seconds: float | None = None,
        poll_seconds: float = 0.05,
    ) -> dict[tuple[str, int], bool]:
        """Boundedly wait for macOS's delayed unclean-spool ledgers.

        The native helper writes ``*.ledger.json`` only after its own 3-second
        EOS-ACK timeout. Stop has the same nominal EOS timeout, so immediately
        reconciling after a lost reverse ACK races a ledger that is just about
        to become the recovery authority. This readiness wait performs no
        publication and trusts no contents; the one subsequent reconciliation
        still validates identity, index, digest, and coverage.
        """
        directory = getattr(recorder, "dir", None)
        if (
            not isinstance(directory, str)
            or getattr(recorder, "session_id", None) != session_id
        ):
            return {}
        if timeout_seconds is None:
            timeout_seconds = 1.25
        try:
            timeout_seconds = float(timeout_seconds)
        except (TypeError, ValueError):
            timeout_seconds = 1.25
        if not math.isfinite(timeout_seconds):
            timeout_seconds = 1.25
        # Native helper EOS/ledger readiness must never turn Stop into an
        # unbounded lifecycle await, even under a hostile environment value.
        timeout_seconds = max(0.0, min(timeout_seconds, 5.0))
        try:
            poll_seconds = float(poll_seconds)
        except (TypeError, ValueError):
            poll_seconds = 0.05
        if not math.isfinite(poll_seconds):
            poll_seconds = 0.05
        poll_seconds = max(0.0, min(poll_seconds, timeout_seconds or 0.0))
        expected = {
            (str(source), int(epoch)): os.path.join(
                directory,
                "helper-spool",
                f"{source}-epoch-{int(epoch)}.pcm.ledger.json",
            )
            for source, epoch in tokens
            if source in DurableSessionRecorder.CHANNELS
        }
        if not expected:
            return {}

        deadline = time.monotonic() + timeout_seconds
        readiness: dict[tuple[str, int], bool] = {}
        while True:
            readiness = {}
            for token, path in expected.items():
                try:
                    readiness[token] = os.path.isfile(path)
                except BaseException:
                    readiness[token] = False
            if all(readiness.values()) or time.monotonic() >= deadline:
                return readiness
            await asyncio.sleep(poll_seconds)

    def _capture_helper_ledger_wait_tokens(
        self,
        session_id: str,
        frozen_tokens: tuple[tuple[object, str, int], ...],
    ) -> set[tuple[str, int]]:
        """Select every admitted macOS generation needing ledger readiness.

        Helpers normally exit before the UI sends Stop, so the live frozen-token
        snapshot can be empty.  Backend and reverse-delivery projections are not
        authority: the prepublished generation terminals survive handler exit and
        Start's projection reset, and are the complete session-scoped inventory.
        """
        selected: set[tuple[str, int]] = set()
        registry = getattr(self, "_capture_authority_registry", None)
        try:
            terminals = tuple(registry.terminals.values())
        except BaseException:
            terminals = ()
        latest_by_source = {}
        for terminal in terminals:
            try:
                if (
                    terminal.session_id != str(session_id)
                    or terminal.admitted is not True
                ):
                    continue
                prior = latest_by_source.get(terminal.source)
                if prior is None or terminal.stream_epoch > prior.stream_epoch:
                    latest_by_source[terminal.source] = terminal
            except BaseException:
                continue
        for terminal in terminals:
            try:
                guard = self._capture_lane_guard(session_id, terminal.source)
                latest_lane_recovery = latest_by_source.get(
                    terminal.source
                ) is terminal and (guard is None or guard.state == "recovery_required")
                relevant = (
                    terminal.ready is True
                    or terminal.state == "recovery_required"
                    or latest_lane_recovery
                )
                if (
                    terminal.session_id == str(session_id)
                    and terminal.admitted is True
                    and relevant
                    and str(terminal.backend).startswith("macos-")
                    and (
                        terminal.state != "acked"
                        or terminal.ack_delivered is not True
                        or latest_lane_recovery
                    )
                ):
                    selected.add((str(terminal.source), int(terminal.stream_epoch)))
            except BaseException:
                # Never infer a durable helper spool from a malformed authority
                # object. Windows/network-only remains excluded.
                continue
        return selected

    async def _wait_for_capture_helpers(
        self,
        session_id: str,
        required: set[str],
        timeout_seconds: float = 3.0,
    ) -> dict[str, dict]:
        """Return one immutable, explicit EOS verdict per required helper.

        All helpers are awaited concurrently, so the fault path is bounded by
        one timeout rather than ``N * timeout``.  Repeating the operation for
        a session returns the frozen first observation and never waits again.
        """
        cached = self._capture_stop_observations.get(session_id)
        if cached is not None:
            # Cached rows are immutable compatibility observations, not capture
            # authority. A later exact lane fence/terminal transition must
            # dominate them on every call. Preserve legacy cache idempotence only
            # when no required channel has ever published v3 authority.
            try:
                exact_authority_exists = any(
                    self._capture_lane_guard(session_id, channel) is not None
                    or self._latest_capture_generation_terminal(session_id, channel)
                    is not None
                    for channel in required
                )
            except BaseException:
                exact_authority_exists = True
            if not exact_authority_exists:
                return {channel: dict(row) for channel, row in cached.items()}

        timeout_seconds = max(0.0, float(timeout_seconds))

        async def observe(channel: str) -> tuple[str, dict]:
            frozen_epochs = {
                int(epoch)
                for _owner, source, epoch in getattr(
                    self, "_draining_capture_tokens", set()
                )
                if source == channel
            }
            frozen_epoch = (
                next(iter(frozen_epochs)) if len(frozen_epochs) == 1 else None
            )
            # The prepublished lane guard dominates every exact terminal and
            # every compatibility projection. The exact terminal reference is
            # frozen before this coroutine's first await; a stale E0 channel row
            # can therefore never satisfy an OPEN/recovery-required E1.
            try:
                lane_guard = self._capture_lane_guard(session_id, channel)
                terminal = self._latest_capture_generation_terminal(
                    session_id, channel, stream_epoch=frozen_epoch
                )
            except BaseException:
                lane_guard = None
                terminal = None
                authority_lookup_failed = True
            else:
                authority_lookup_failed = False

            def recovery_row() -> dict:
                durable_end = self._durable_capture_end_sample(session_id, channel)
                return {
                    "status": "recovery_required",
                    "durable_end_sample": durable_end,
                    "helper_final_sample_count": None,
                    "stream_epoch": (
                        getattr(terminal, "stream_epoch", None)
                        if terminal is not None
                        else frozen_epoch
                    ),
                    "sequence": None,
                    "dropped_chunks": None,
                    "timeout_ms": None,
                }

            if authority_lookup_failed:
                return channel, recovery_row()
            if terminal is not None and lane_guard is None:
                return channel, recovery_row()
            if lane_guard is not None:
                try:
                    if lane_guard.state == "recovery_required":
                        return channel, recovery_row()
                except BaseException:
                    return channel, recovery_row()

            if terminal is not None:
                try:
                    terminal_state = terminal.state
                except BaseException:
                    return channel, recovery_row()
                if terminal_state in {"open", "eos_received"} and timeout_seconds > 0:
                    try:
                        await asyncio.wait_for(
                            terminal.settled.wait(), timeout=timeout_seconds
                        )
                    except asyncio.CancelledError:
                        raise
                    except BaseException:
                        pass
                    try:
                        terminal_state = terminal.state
                    except BaseException:
                        return channel, recovery_row()
                # Settlement is a wakeup hint, not retained lane authority.
                # A concurrent fence or registry rotation while Stop awaited
                # the helper must dominate the old terminal's ACKED state.
                try:
                    if (
                        self._capture_lane_guard(session_id, channel) is not lane_guard
                        or self._latest_capture_generation_terminal(
                            session_id, channel, stream_epoch=frozen_epoch
                        ) is not terminal
                        or lane_guard.state == "recovery_required"
                    ):
                        return channel, recovery_row()
                except BaseException:
                    return channel, recovery_row()
                durable_end = self._durable_capture_end_sample(session_id, channel)
                if terminal_state == "acked":
                    try:
                        helper_final = int(terminal.final_sample_count)
                    except BaseException:
                        return channel, recovery_row()
                    return channel, {
                        "status": "acknowledged",
                        "durable_end_sample": durable_end,
                        "helper_final_sample_count": helper_final,
                        "stream_epoch": terminal.stream_epoch,
                        "sequence": terminal.sequence,
                        "dropped_chunks": terminal.dropped_chunks or 0,
                        "timeout_ms": None,
                        **(
                            {"_eos_timing_ns": terminal.eos_timing_ns}
                            if getattr(terminal, "eos_timing_ns", None) is not None
                            else {}
                        ),
                    }
                if terminal_state in {"eos_received", "recovery_required"}:
                    return channel, recovery_row()
                return channel, {
                    "status": "timeout",
                    "durable_end_sample": durable_end,
                    "helper_final_sample_count": None,
                    "stream_epoch": terminal.stream_epoch,
                    "sequence": None,
                    "dropped_chunks": None,
                    "timeout_ms": round(timeout_seconds * 1000),
                }

            # A published lane with no admitted exact terminal is an authority
            # failure, never permission to trust a stale channel map.
            if lane_guard is not None:
                return channel, recovery_row()

            # Compatibility fallback is reserved for pre-v3 helpers that never
            # had an exact terminal object.
            eos = self._capture_eos.get(channel)
            if eos is None:
                try:
                    await asyncio.wait_for(
                        self._capture_eos_events[channel].wait(),
                        timeout=timeout_seconds,
                    )
                except asyncio.TimeoutError:
                    pass
                eos = self._capture_eos.get(channel)
            durable_end = self._durable_capture_end_sample(session_id, channel)
            if eos is None:
                return channel, {
                    "status": "timeout",
                    "durable_end_sample": durable_end,
                    "helper_final_sample_count": None,
                    "stream_epoch": None,
                    "sequence": None,
                    "dropped_chunks": None,
                    "timeout_ms": round(timeout_seconds * 1000),
                }
            if eos.get("status") == "recovery_required":
                return channel, {
                    "status": "recovery_required",
                    "durable_end_sample": durable_end,
                    "helper_final_sample_count": None,
                    "stream_epoch": eos.get("stream_epoch"),
                    "sequence": eos.get("sequence"),
                    "dropped_chunks": eos.get("dropped_chunks"),
                    "timeout_ms": None,
                }
            return channel, {
                "status": "acknowledged",
                "durable_end_sample": durable_end,
                "helper_final_sample_count": int(eos["final_sample_count"]),
                "stream_epoch": eos.get("stream_epoch"),
                "sequence": eos.get("sequence"),
                "dropped_chunks": eos.get("dropped_chunks", 0),
                "timeout_ms": None,
            }

        rows = await asyncio.gather(*(observe(channel) for channel in sorted(required)))
        result = dict(rows)
        self._capture_stop_observations[session_id] = {
            channel: dict(row) for channel, row in result.items()
        }
        return result

    async def _save_sealed_session(
        self, session_id: str, recorder: DurableSessionRecorder
    ) -> bool:
        """Run ``recorder.stop()`` once; True when it has run.

        Only taking the session lease is retried. ``stop()`` is never run twice:
        it closes the recorder, and a second one beside a hung first could write
        the same files twice. A save that never ends is reported, not repeated;
        the meeting stays "sealed" on disk and the next start finishes it.
        """
        where = {"thread": None, "lease": False}
        loop = asyncio.get_running_loop()

        def own_thread(work):
            """Run ``work`` on a thread of its own: the shared pool can be full of blocked calls."""
            future = loop.create_future()

            def deliver(setter, value):
                if not future.done():
                    setter(value)

            def run():
                try:
                    outcome = (future.set_result, work())
                except BaseException as exc:
                    outcome = (future.set_exception, exc)
                with contextlib.suppress(RuntimeError):  # the loop is already closed
                    loop.call_soon_threadsafe(deliver, *outcome)

            threading.Thread(target=run, name=f"final-save:{session_id}").start()
            return future

        def stop_admitted():
            where["thread"] = threading.get_ident()
            with session_lifecycle.artifact_producer(session_id):
                where["lease"] = True
                recorder.stop()

        failures, delay = 0, 0.5
        while True:
            where.update(thread=None, lease=False)
            begun = time.monotonic()
            print(f"[recorder] final save begins [{session_id}]", flush=True)
            attempt = own_thread(stop_admitted)
            wait = _SAVE_STALL_SEC
            while not (await asyncio.wait({attempt}, timeout=wait))[0]:
                print(
                    f"[recorder] final save still running after "
                    f"{time.monotonic() - begun:.0f}s [{session_id}] "
                    f"lease_taken={where['lease']}; worker: "
                    f"{_worker_stack(where['thread'])}; {_pool_state()}",
                    flush=True,
                )
                await self._broadcast_save_unfinished(
                    session_id, recorder, "Saving is still going on."
                )
                wait = _SAVE_STALL_AGAIN_SEC
            try:
                attempt.result()
            except Exception as exc:
                retry = not where["lease"] and session_lifecycle.lease_retryable(exc)
                if isinstance(exc, session_lifecycle.SessionPurged):
                    try:
                        if session_lifecycle.is_tombstoned(session_id):
                            return False  # deleted: nothing is owed
                    except session_lifecycle.SessionWorkBusy:
                        pass
                    retry = True  # a delete was tried but did not finish
                failures += 1
                if not retry or failures <= 3 or failures % 60 == 0:
                    print(
                        f"[recorder] final save failed [{session_id}] "
                        f"(try {failures}, lease_taken={where['lease']}): "
                        f"{session_lifecycle.failure_reason(exc)}",
                        flush=True,
                    )
                if not retry:
                    await self._broadcast_save_unfinished(
                        session_id,
                        recorder,
                        "Saving did not finish; reopening Malbit completes it.",
                    )
                    return False
                await asyncio.sleep(delay)
                delay = min(delay * 2, _SAVE_RETRY_MAX_SEC)
                continue
            print(
                f"[recorder] final save ended [{session_id}] after "
                f"{time.monotonic() - begun:.1f}s",
                flush=True,
            )
            return True

    async def _broadcast_save_unfinished(
        self, session_id: str, recorder: DurableSessionRecorder, detail: str
    ) -> None:
        """Tell the app this meeting is not finished; the saved state says so too."""
        with contextlib.suppress(Exception):
            from job_scheduler import session_completion_fields

            saved = {}
            directory = recorder.dir or recorder.last_dir
            if directory:
                with contextlib.suppress(Exception):
                    with open(os.path.join(directory, "session.json"), encoding="utf-8") as handle:
                        saved = json.load(handle)
            await self.broadcast(
                {
                    "type": "session_state",
                    "session_id": session_id,
                    "state": "finalizing",
                    "phase": "audio_encode",
                    "completed": 0,
                    "total": 1,
                    "detail": detail,
                    "recoverable": True,
                    **session_completion_fields(saved),
                    "record_complete": False,
                }
            )

    async def _finalize_reporting(
        self, session_id: str, recorder: DurableSessionRecorder
    ) -> None:
        """The finalizer task: whatever fails is logged and shown, never left unread."""
        try:
            await self._finalize_detached_session(session_id, recorder)
        except Exception as exc:
            print(
                f"[recorder] session finalizer failed [{session_id}]: "
                f"{session_lifecycle.failure_reason(exc)}",
                flush=True,
            )
            await self._broadcast_save_unfinished(
                session_id, recorder, "Saving did not finish; reopening Malbit completes it."
            )

    async def _finalize_detached_session(
        self,
        session_id: str,
        recorder: DurableSessionRecorder,
    ) -> None:
        """Derive artifacts for one sealed session without owning capture.

        ``recorder`` is deliberately passed by value and must match
        ``session_id``.  It can therefore never observe the recorder installed
        for a later Start, even when encoding takes minutes.
        """
        if recorder.session_id != session_id:
            raise SessionPersistenceError(
                "detached finalizer/session identity mismatch"
            )

        if not await self._save_sealed_session(session_id, recorder):
            return
        directory = recorder.last_dir
        # END_OF_MEETING_UX §2.2 emission point 1: `post_jobs` is written by
        # recorder.stop() above (inside this detached finalizer), so this is
        # the first point a read of it can find anything -- a read at the
        # stop command's own "finalizing" broadcast always finds nothing.
        # Read the freshly-sealed state back rather than guessing which
        # kinds got enqueued; a separate try/except from the one below so a
        # malformed read here can never suppress the final_state broadcast
        # that follows.
        if directory:
            try:
                with open(
                    os.path.join(directory, "session.json"),
                    encoding="utf-8",
                ) as handle:
                    queued_state = json.load(handle)
                queued_jobs = queued_state.get("post_jobs") or {}
                if queued_jobs.get("minutes") == "deferred" and post_job_requested(
                    queued_state, "minutes"
                ):
                    self._minutes_hot[session_id] = time.monotonic() + 600.0
                if "deferred" in queued_jobs.values():
                    # The Stop wakeup can arrive before this detached writer
                    # publishes the transcript and its post-meeting jobs.
                    self._post_job_wakeup.set()
                for kind, status in queued_jobs.items():
                    if status == "deferred":
                        self._broadcast_post_job_update(session_id, kind, "queued")
            except Exception:
                pass
        final_state = "complete_degraded"
        detail = None
        from job_scheduler import session_completion_fields

        completion = session_completion_fields({})
        if directory:
            try:
                with open(
                    os.path.join(directory, "session.json"),
                    encoding="utf-8",
                ) as handle:
                    saved = json.load(handle)
                if saved.get("session_id") != session_id:
                    raise SessionPersistenceError(
                        "finalizer attempted a cross-session state read"
                    )
                final_state = saved.get("lifecycle_state", "complete_degraded")
                detail = saved.get("detail")
                completion = session_completion_fields(saved)
                if completion["record_complete"] is False and completion["transcript_incomplete"] is not True:
                    pending_final_jobs = completion["pending_final_jobs"]
                    pending_mt_jobs = completion["pending_mt_jobs"]
                    unfinished = []
                    if pending_final_jobs:
                        unfinished.append(f"{pending_final_jobs} speech job(s)")
                    if pending_mt_jobs:
                        unfinished.append(f"{pending_mt_jobs} translation job(s)")
                    completing_detail = "Record still completing" + (
                        f": {', '.join(unfinished)} remain durably queued"
                        if unfinished
                        else ": durable recovery work remains queued"
                    )
                    detail = (
                        f"{detail}; {completing_detail}"
                        if isinstance(detail, str) and detail.strip()
                        else completing_detail
                    )
            except Exception as exc:
                detail = str(exc)
        await self.broadcast(
            {
                "type": "session_state",
                "session_id": session_id,
                "state": final_state,
                "phase": "audio_encode",
                "completed": 1,
                "total": 1,
                "detail": detail,
                "recoverable": final_state != "failed",
                **completion,
            }
        )
        if directory:
            # Copies to the meeting folder can block on external storage.
            # Publish saved state and schedule recovery before projecting them.
            await asyncio.to_thread(meeting_export.project_session, directory)

    def _detach_sealed_session(
        self,
        session_id: str,
        recorder: DurableSessionRecorder,
    ) -> asyncio.Task:
        """Rotate capture ownership and start one idempotent finalizer task."""
        existing = self._session_finalizers.get(session_id)
        if existing is not None:
            return existing
        if recorder is not self.active_recorder or recorder.session_id != session_id:
            raise SessionPersistenceError(
                "cannot detach a recorder that does not own the active session"
            )
        if not recorder._sealed:
            raise SessionPersistenceError("cannot detach a session before durable seal")

        next_recorder = _new_session_recorder()
        # session_v3_mirror=true only. The rotation is where v2 already
        # enforces "one recorder, one session"; the mirror inherits that rule
        # for free by being attached to the NEW recorder here. The sealed
        # session's own mirror stays with `recorder`, which the v3 finalizer
        # below owns -- so a late v3 write cannot reach the next meeting for
        # the same structural reason a late v2 write cannot.
        v3 = getattr(self, "_v3", None)
        if v3 is not None:
            v3.attach(next_recorder)
        self.active_recorder = next_recorder
        _main._RECORDER = next_recorder
        self._sealed_sessions.add(session_id)
        # Clear only the server's active pointer after the recorder ownership
        # rotation. Old generation pipelines/jobs retain their frozen snapshot
        # while the next meeting starts from no context.
        self._meeting_hotword_context = None
        task = asyncio.create_task(
            self._finalize_reporting(session_id, recorder),
            name=f"session-finalizer:{session_id}",
        )
        self._session_finalizers[session_id] = task
        return task

    async def _finish_stop_teardown(
        self,
        stopping_session: str,
        old_recorder: "DurableSessionRecorder",
        old_primary: object | None,
        old_secondary: object | None,
        pending_live_work: bool,
    ) -> None:
        """Everything about retiring a JUST-SEALED session that does not
        need to block the "stop" WebSocket handler from returning — see the
        "stop" branch of handle_command and its RE_AUDIT_2026-07-27 P1
        finding-1 comment. Byte-for-byte the same steps/ordering the old
        inline code performed synchronously, just run from a tracked
        background task instead: cancel the now-orphaned pipeline(s),
        journal a processing fault if live work was still in flight,
        detach+rotate the recorder (existing session-scoped pattern —
        _detach_sealed_session), build the fresh Pipeline the next session
        needs, kick off the best-effort translator unload, then broadcast
        "stopped". handle_command awaits this task (if still running)
        before any command touches session_id/pipeline/active_recorder, so
        moving this off the critical path never risks a subsequent Start
        observing an inconsistent halfway state.

        Wrapped in a try/except: this now runs detached from handle_command's
        own call stack, so an exception here would otherwise only surface as
        an unretrieved-Task-exception warning (and, on the very next command,
        re-raised out of handle_command's own await of this task) instead of
        failing the "stop" request the way the old inline code did — log it
        loudly and tell the frontend, rather than leaving it silently stuck
        on "finalizing" forever."""
        try:
            # Rolling notes first, before anything that can take time: the
            # saved summary sections are published at once (no model call),
            # then only the unprocessed tail is summarised; the notes never
            # wait for finalize, the audio encode or the meeting-folder copy.
            self._start_rolling_summary_publication(
                stopping_session, getattr(old_recorder, "dir", None)
            )
            # Open items: the unread tail is read now, so the post-Stop job
            # finds the tracker already covering the transcript.
            self._start_rolling_open_items_tail(
                stopping_session, getattr(old_recorder, "dir", None)
            )
            for pipeline in (old_primary, old_secondary):
                if pipeline is None:
                    continue
                stop = getattr(pipeline, "stop", None)
                if callable(stop):
                    stop(finalize_recorder=False)
            # Periodic cue checkpoints intentionally write only every 20
            # finals. Once both live pipelines are retired, project the exact
            # tail so short meetings and the final 1-19 lines retain recall
            # evidence. This is best-effort and off the event loop.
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
            if pending_live_work:
                detail = (
                    self._capture_pipeline_detail
                    or "Live authoritative work was unfinished at durable seal; "
                    "canonical PCM is retained for deterministic disk-backed "
                    "replay."
                )
                # 2026-07-31 fix: a normal Stop-with-unfinished-work seal used
                # to only record this human-readable fault -- nothing ever
                # scheduled the actual re-decode/re-translate the way crash
                # recovery already does for the identical "pending final job
                # never resolved" condition (see recover_durable_sessions,
                # this module). Mirror that exact check/behavior here so an
                # ordinary Stop right after the last word (a completely
                # normal thing to do) doesn't permanently lose the trailing
                # utterance just because it crossed STOP_FLUSH_TIMEOUT_SEC.
                # NOTE: the actual "finalize" post-job scheduling for this
                # condition happens inside DurableSessionRecorder.stop()
                # itself (see its `post = {...}` construction) — not here.
                # stop() runs moments later via _finalize_detached_session
                # and unconditionally rebuilds post_jobs from scratch, so
                # anything set here would be silently overwritten. Keeping
                # the scheduling decision in stop() also means it applies
                # correctly however stop() gets reached, not only via this
                # exact code path.
                old_recorder.mark_processing_fault(detail)

            # Release the retired translator before export or pipeline
            # construction can delay memory recovery.
            if _main.UNLOAD_ON_STOP:
                translator = getattr(old_primary or self.pipeline, "translator", None)
                if translator is not None and hasattr(translator, "unload"):
                    threading.Thread(target=translator.unload, daemon=True).start()

            # Finish the inline consent/write before the detached recorder
            # starts replacing session.json under its retained observation.
            _notes_dir = getattr(old_recorder, "dir", None)
            try:
                _notes_written = None
                if _notes_dir:
                    _notes_written = await asyncio.to_thread(
                        notes_export.project_session_notes, _notes_dir
                    )
            finally:
                self._detach_sealed_session(stopping_session, old_recorder)

            if _notes_dir:
                # END_OF_MEETING_UX §10/R7: a synthetic status echo for the
                # wrap-up's Notes row -- there is no scheduler job or worker
                # for this kind (§2.3-4), so "complete" is the only status
                # this kind ever reports, fired only once something was
                # actually (re)written (not on a skip -- empty/flag-off).
                # Default ON as of R7 (2026-08-03): R7's own gate --
                # "F5's inline notes writer lands" -- was already true before
                # this rollout even started (F5 shipped earlier), and R2/R3
                # (the only other dependency) are done as of this pass, so
                # the wrap-up's Notes row can honestly say when export ran.
                if (
                    _notes_written
                    and True
                ):
                    self._broadcast_post_job_update(
                        stopping_session, "notes_export", "complete"
                    )

                # Plan 14 (2026-08-19/20, self-learning glossary, WP-G2/G3):
                # the identical inline-at-seal pattern F5's notes writer just
                # used above -- same point, same best-effort discipline. Off
                # by default; mining/clustering/merge all
                # live in term_variants.py, so this stays a single additive
                # call rather than new logic inline here. Any failure here
                # (a moved learning/ package, a malformed store file) must
                # never affect Stop -- caught and logged, never re-raised.
                if getattr(self, "_term_learning", False):
                    try:
                        import term_variants

                        _transcript_path = os.path.join(_notes_dir, "transcript.txt")
                        if os.path.isfile(_transcript_path):
                            _term_candidates = await asyncio.to_thread(
                                term_variants.detect_and_merge_session,
                                _transcript_path,
                                stopping_session,
                            )
                            for _candidate_payload in _term_candidates:
                                await self.broadcast(_candidate_payload)
                    except Exception as _term_learn_exc:
                        print(
                            f"[recorder] term-learn detection skipped: "
                            f"{_term_learn_exc}",
                            flush=True,
                        )

            # session_v3_mirror=true only, and deliberately AFTER the
            # rotation above: by now `self.active_recorder` is the NEXT
            # session's recorder, so the v3 finalizer starting here provably
            # holds the old session's mirror and nothing else. Scheduled as a
            # task, never awaited, so an immediate Start overtakes it -- which
            # is the condition D0.010 exists to survive.
            v3 = getattr(self, "_v3", None)
            if v3 is not None:
                v3.schedule_finalize(stopping_session, old_recorder)

            # Pipelines are generation-scoped too.  A new instance binds the
            # newly installed recorder, so an immediate Start cannot revive a
            # cancelled worker or redirect an old result into the new session.
            if old_primary is not None:
                self.pipeline = _main.Pipeline(
                    self,
                    self.term_engine,
                    engine=self.engine,
                    stt_override=self.stt,
                )
            if old_secondary is not None:
                self._system_stt_prewarmed = old_secondary.stt
            self.pipeline_system = None
            self._dual_active = False
            self._reset_system_signal_monitor()
            self._capture_pipeline_detail = None
            # F4: open the eager post-job window and wake the loop -- the
            # summary post-job should start within seconds of the seal, not
            # on the next up-to-15s poll and not only on AC power. The
            # written post_jobs (via recorder.stop(), the detached finalizer
            # a few lines above) may not be visible to this exact wakeup --
            # that's fine, the eager cadence (§3.2c) picks it up moments later.
            self._last_stop_monotonic = time.monotonic()
            self._summary_after_stop = stopping_session
            self._last_stopped_session = stopping_session
            self._post_job_wakeup.set()
            print(f"[sidecar] Recording sealed [{stopping_session}]")
            self.session_id = None  # session is over; next start mints a new id
            await self.broadcast(
                {"type": "status", "status": "stopped", "session_id": stopping_session}
            )
            # D-1: when the owner explicitly enables a retention window, run
            # the same purge engine after each successful seal. Default
            # keep-forever returns an empty list and performs no writes.
            retention_event = None
            try:
                retention_reports = await self._run_post_seal_retention_sweep()
                if retention_reports:
                    report_summary = session_purge.purge_report_summary(
                        retention_reports
                    )
                    retention_event = {
                        "type": "retention_sweep_done",
                        # Unsolicited lifecycle event: no request_id exists,
                        # but it still participates in the same stale-snapshot
                        # ordering as Settings responses on this connection.
                        "storage_revision": self._next_storage_revision(),
                        "report_summary": report_summary,
                        "ok": report_summary["failed_session_count"] == 0,
                    }
            except Exception as retention_exc:
                # Stop is already durably successful and truthfully published.
                # Scheduled retention is optional maintenance: its raw local
                # diagnostic belongs in the log, never in a contradictory
                # non-recoverable Stop error or an exception rethrown into the
                # next command.
                print(
                    "[sidecar] post-seal retention sweep will retry after "
                    f"local failure: {retention_exc!r}",
                    flush=True,
                )
                try:
                    retention_event = {
                        "type": "retention_sweep_done",
                        "storage_revision": self._next_storage_revision(),
                        "report_summary": _retention_sweep_failure_summary(),
                        "ok": False,
                    }
                except Exception as retention_notice_build_exc:
                    # Even local revision bookkeeping is subordinate to the
                    # already-published Stop terminal.
                    print(
                        "[sidecar] post-seal retention notice could not be "
                        f"constructed: {retention_notice_build_exc!r}",
                        flush=True,
                    )
                    retention_event = None
            if retention_event is not None:
                try:
                    await self.broadcast(retention_event)
                except Exception as retention_notice_exc:
                    # A best-effort cleanup notice cannot revise Stop truth or
                    # fail the tracked teardown after `status: stopped`.
                    print(
                        "[sidecar] post-seal retention notice delivery failed: "
                        f"{retention_notice_exc!r}",
                        flush=True,
                    )
        except Exception as exc:
            print(
                f"[sidecar] post-seal stop teardown failed for "
                f"{stopping_session}: {exc}",
                flush=True,
            )
            self.session_id = None
            self._meeting_hotword_context = None
            await self.broadcast(
                error_message(
                    "stop_teardown_failed",
                    "session was sealed but could not be fully retired",
                    message="post-seal teardown could not be completed",
                    session_id=stopping_session,
                )
            )
            raise

    def _runtime_pending_final_rows(self, directory: str) -> dict[str, dict]:
        caches = getattr(self, "_pending_final_runtime_rows", None)
        if caches is None:
            caches = self._pending_final_runtime_rows = {}
        key = os.path.realpath(directory)
        rows = caches.get(key)
        if rows is None:
            rows = {}
            for row in _strict_journal_rows(os.path.join(key, "pending_finals.jsonl")):
                job_id = row.get("job_id")
                if not isinstance(job_id, str) or not job_id:
                    raise SessionPersistenceError(
                        "pending-final runtime identity is invalid"
                    )
                prior = rows.get(job_id)
                if prior is not None and prior != row:
                    raise SessionPersistenceError("pending-final runtime rows conflict")
                rows[job_id] = row
            caches[key] = rows
        return rows

    def _note_durable_mt_admission(self, row: dict) -> None:
        job_id = row.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            return
        cache = getattr(self, "_pending_final_runtime_mt", None)
        if cache is None:
            cache = self._pending_final_runtime_mt = {}
        cache[job_id] = dict(row)
