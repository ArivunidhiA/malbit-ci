"""MX.003b — core-session retention and purge: the delete this product promised.

`session_context.describe_policy()` tells the user, in the consent screen, that
"this meeting's audio and transcript are saved on this device until you delete
them." Until this module existed there was no `until you delete them` — nothing
anywhere removed a session. The only delete in the tree was
`SearchIndex.delete_session`, which drops rows from a *cache* that is rebuilt
from the session folders it does not touch. So the sentence the user read was
the one claim in the consent flow the code could not keep. That is what this
file is for.

## Why a folder `rm -rf` is the wrong implementation

A session is not one directory. It is a set of artifact classes scattered
across several roots, and the ones that live *outside* the session folder are
exactly the ones a naive purge strands:

* **v2 legacy recordings** — `<app>/recordings/<id>/` (`main._recordings_base`).
* **v2 durable sessions** — `<app support>/sessions/<id>/` (`main._sessions_base`).
* **v3 sessions** — `<app support>/sessions-v3/<id>/` (`session_store_v3.sessions_root`).
  All three can hold the same id; a build that switched formats leaves the
  older tree behind, and "I deleted it" has to mean all of them.
* **the learning queue marker** — `learning/state/queue/<id>.pending`, written
  by `SessionRecorder._maybe_enqueue_learning` under `MALBIT_LEARN=1`. This one
  lives OUTSIDE every session root by design (the nightly job reads it), and it
  contains the absolute path of the meeting folder. Delete only the folder and
  the marker survives as a durable record that the meeting happened, plus a
  standing instruction to a background job to go process it.
* **the search catalog rows** — `search-index.db` keeps `session_id` and
  per-utterance `doc_id`s in the clear. Rebuildable, yes; still present on
  disk after the folder is gone, and still enough to enumerate a meeting the
  user deleted.
* **the meeting-memory catalog rows** — `meeting-memory.db`'s
  `discussion_items` table stores READABLE meeting text, on purpose (see
  `meeting_memory.py`'s own module docstring: a deliberate departure from
  `search_index.py`'s digest-only design). That makes this leg the privacy
  backstop for that choice rather than an optional nicety: a folder delete
  that left catalog rows behind could expose readable summaries for a
  meeting the user believed they had removed.
  `PurgeRoots.meeting_memory_path` names it, alongside `search_index_path`.
* **the term-candidates review queue** — `term_candidates.local.json`
  (`term_variants.py`, MALBIT_TERM_LEARN) persists up to `MAX_SAMPLES` raw
  160-char transcript sample lines per mined candidate, for human review at
  the next wrap-up. `PurgeRoots.term_candidates_path` names it; the actual
  mutation is owned by `term_variants.purge_session_candidates`, the same
  division `meeting_memory.delete_session` gets above.
* **exports** — today `<session>/exports/` (that is what
  `storage_sentinel.classify` recognises), so the session folder covers them.
  `PurgeRoots.exports` exists for a *tracked external* export destination
  (MX.003c) so that leg is already wired when there is one, rather than being
  discovered missing later.

## Artifact classes are derived, never hand-listed

`storage_sentinel.classify()` already owns the taxonomy of what a Malbit
storage tree contains — journal, projection, pcm, recovery, wal, temp, lock,
session_record, user_artifact, export, unknown — and it fails closed: a file
type nobody has taught it about lands in `unknown`. This module reuses that
function as its *labeller* and removes every file under the session roots
regardless of label. The two properties that combine into the MX.003b
guarantee:

1. removal is unconditional, so a new artifact class is deleted the day it is
   written, without anyone remembering to update a list here; and
2. reporting is by `classify()` label, so `FILE_CLASSES` below is literally
   `storage_sentinel.ROLE_IN_SCOPE`'s keys — the artifact-matrix test builds
   its fixture from that same tuple and fails if a class has no representative,
   which is what makes "a new class cannot be silently missed" checkable
   rather than aspirational.

## Failure modes this refuses, and why each one is here

* **path traversal.** `session_id` reaches this code from a WS command, i.e.
  from the frontend, i.e. from anything that can open a socket on loopback.
  `purge_session("../../..")` must not be a filesystem wipe, so the id is
  validated as a plain identifier BEFORE it is ever joined onto a root.
* **escape through a symlink.** A session directory (or an entry inside one)
  that is a symlink must not turn a purge into a delete of whatever it points
  at. Every removal resolves the parent path and checks containment in a
  declared root, and `os.unlink` is used on link entries — which removes the
  link and never touches the target.
* **purging the live meeting.** Deleting the folder a recorder is mid-write to
  loses audio that is still being captured and leaves a half-open writer
  appending to unlinked inodes. `PurgeRoots.active_session_id` is refused.
* **partial success reported as success.** Anything that could not be removed
  lands in `refused`/`errors`, and the report re-checks the disk afterwards
  and lists `residual` paths. `report.ok` is False if anything survived, so a
  caller cannot show "deleted" on the strength of an assumption.
* **a dry run that mutates.** `dry_run=True` walks and reports exactly the same
  set and calls no removal syscall at all — it is what a confirmation dialog
  should be built from, so the list the user approves is the list that goes.

## What this deliberately does NOT do

* It does not overwrite bytes before unlinking. On a copy-on-write SSD
  filesystem (APFS) overwriting a file's logical blocks does not overwrite the
  physical ones, so scrubbing would be theatre that costs minutes on an hour of
  audio. The real at-rest defence is the encrypted storage profile
  (`storage_codec`); the search catalog gets `secure_delete`/`VACUUM` because
  SQLite genuinely can leave rows in freelist pages and in the `-wal`.
* It does not detect a live writer by probing locks. `active_session_id` is the
  caller's declaration, and the caller (the sidecar) is the only thing that
  knows. A caller that passes `None` is asserting "nothing is recording".
* It is not wired to a WS command or the UI. That is a separate step; this is
  the engine, proven on its own first.
"""
from __future__ import annotations

import datetime as _dt
import contextlib
import hashlib
import json
import math
import os
import re
import sqlite3
import stat as _stat
import struct
from dataclasses import dataclass, field
from pathlib import Path as _Path

import storage_sentinel
import session_lifecycle
from session_context import (
    RetentionPolicy, configured_retention, describe_policy,
)

# Every file-level artifact class, taken straight from the sentinel taxonomy.
# Not copied — referenced. A role added to `storage_sentinel.ROLE_IN_SCOPE`
# appears here on the next import, and the artifact-matrix test fails until it
# has a representative in the fixture.
FILE_CLASSES: tuple[str, ...] = tuple(sorted(storage_sentinel.ROLE_IN_SCOPE))

# Directories, reported separately from their contents so a report reads as
# "the folder is gone" and not merely "the files in it are gone".
CONTAINER_CLASSES: tuple[str, ...] = ("session_dir", "directory")

# The classes that do NOT live under a session directory. These are the ones a
# folder delete strands, which is the whole reason this module exists.
EXTERNAL_CLASSES: tuple[str, ...] = ("learning_queue", "export_root",
                                     "external_artifact", "search_index",
                                     "meeting_memory", "voiceprint",
                                     "term_candidates", "scheduler_state")

ARTIFACT_CLASSES: tuple[str, ...] = (
    FILE_CLASSES + CONTAINER_CLASSES + EXTERNAL_CLASSES)

# The learning queue's marker suffix today (`session_recovery.py`
# `_maybe_enqueue_learning`). Purge matches `<id>.*`, not just this one suffix:
# if the nightly job ever renames a marker to `.done`/`.failed`/`.claimed`,
# that renamed file is still a durable record naming a deleted meeting, and a
# purge keyed to one literal suffix would leave it behind.
LEARNING_MARKER_SUFFIX = ".pending"

# A session id must be a plain filesystem name. Anchored, no separators, no
# leading dot, and `..` is rejected outright below — the id is concatenated
# onto storage roots, so this regex is the boundary between "delete a meeting"
# and "delete an arbitrary path chosen by whoever sent the command".
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class PurgeRefused(Exception):
    """A purge that must not be attempted at all.

    Distinct from a *partial* failure, which is reported in `PurgeReport`
    rather than raised: this is "the request itself is not one we will act on"
    — a malformed id, or the meeting that is recording right now. Raising keeps
    those from being mistaken for an empty, successful purge.
    """


def valid_session_id(session_id: object) -> bool:
    """True only for a plain identifier that is safe to join onto a root.

    Real ids in this codebase are either a v2 timestamp (`2026-06-21_17-32-12`)
    or a uuid4, both of which pass. Everything else — absolute paths, `..`,
    separators, NUL, empty, non-strings — fails, because the only caller is a
    WS command handler taking a string off a socket.
    """
    if not isinstance(session_id, str) or not session_id:
        return False
    if ".." in session_id:
        return False
    if os.sep in session_id or (os.altsep and os.altsep in session_id):
        return False
    return bool(_SESSION_ID_RE.match(session_id))


@dataclass(frozen=True)
class PurgeRoots:
    """Every place a session's bytes can be, declared by the caller.

    Declared rather than discovered on purpose. This object is the *only*
    authority on what a purge is allowed to touch: nothing outside these roots
    is ever removed, so a caller that forgets a root gets a purge that misses
    an artifact class (visible, and caught by the matrix test) instead of a
    purge that wanders into the user's home directory (invisible, and
    unrecoverable).

    Every field is optional so a test — or an install that has never used a
    given format — can declare only the roots that exist.
    """

    recordings: str | None = None        # v2 legacy: <app>/recordings
    sessions: str | None = None          # v2 durable: <app support>/sessions
    sessions_v3: str | None = None       # v3: <app support>/sessions-v3
    learning_queue: str | None = None    # <app>/learning/state/queue
    exports: str | None = None           # tracked external export destination
    # ADR-010 (approved 2026-08-06): the speaker voiceprint store. Biometric
    # data taught by this meeting's audio, which used to survive its deletion.
    speakers: str | None = None          # <app support>/speakers
    search_index_path: str | None = None  # the search-index.db file itself
    meeting_memory_path: str | None = None  # the meeting-memory.db file itself
    # term_variants.py's cross-session review-queue store (MALBIT_TERM_LEARN).
    term_candidates_path: str | None = None
    # The meeting that is recording right now, if any. See the module
    # docstring: passing None asserts that nothing is recording.
    active_session_id: str | None = None

    def session_roots(self) -> tuple[str, ...]:
        """The roots that can contain a `<session_id>/` directory, in the order
        a report lists them. Deduplicated because `MALBIT_RECORDINGS_DIR`
        legitimately points `recordings` and `sessions` at the same place."""
        seen: list[str] = []
        for root in (self.recordings, self.sessions, self.sessions_v3):
            if not root:
                continue
            absolute = os.path.abspath(root)
            if absolute not in seen:
                seen.append(absolute)
        return tuple(seen)

    @classmethod
    def from_env(cls, *, active_session_id: str | None = None) -> "PurgeRoots":
        """The production roots, derived the same way the writers derive them.

        Mirrors, in order: `main._recordings_base()`, `main._sessions_base()`,
        `session_store_v3.sessions_root()` and the queue path built inside
        `session_recovery.SessionRecorder._maybe_enqueue_learning`. It is
        recomputed here rather than imported from `main` so that purge stays
        usable from a tool, a test or a recovery path that must not drag the
        whole sidecar (and its model imports) into the process — and
        `test_session_purge.py` asserts the two agree, so the duplication
        cannot drift silently.
        """
        from platform_paths import (
            legacy_recordings_root, search_index_path, sessions_root, speaker_registry_path,
        )

        # Local, not top-level, for the same reason `platform_paths` is:
        # `meeting_memory` pulls in `minutes`/`ollama_client`/`summarize`,
        # and purge must stay importable by a tool, a test or a recovery
        # path without dragging those in (see the module docstring).
        import meeting_memory
        import term_variants

        app_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sessions = os.path.abspath(sessions_root())
        return cls(
            recordings=os.path.abspath(legacy_recordings_root()),
            sessions=sessions,
            # `session_v3_bridge` derives the v3 root as the v2 one + "-v3"
            # precisely so an override moves both trees together.
            sessions_v3=sessions + "-v3",
            learning_queue=os.path.join(app_root, "learning", "state", "queue"),
            exports=None,
            speakers=speaker_registry_path(),
            search_index_path=search_index_path(),
            meeting_memory_path=meeting_memory.default_db_path(),
            term_candidates_path=term_variants.local_term_candidates_path(),
            active_session_id=active_session_id,
        )


@dataclass
class PurgeReport:
    """What a purge removed, per artifact class — and what it could not.

    Structured rather than a count so the caller can show the user the actual
    list, and so a test can assert per-class coverage instead of "some files
    disappeared". `dry_run` reports are byte-identical in shape to real ones,
    which is the point: the confirmation dialog and the purge agree because
    they are the same enumeration.
    """

    session_id: str
    dry_run: bool = False
    removed: dict[str, list[str]] = field(default_factory=dict)
    bytes_removed: dict[str, int] = field(default_factory=dict)
    # Search-catalog rows, which are not files: {"documents": n, "postings": n}.
    rows_removed: dict[str, int] = field(default_factory=dict)
    # Paths that were found but deliberately NOT deleted (escaped containment).
    refused: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    # Re-checked from disk after the purge. Non-empty means the purge did not
    # hold, whatever the rest of the report says.
    residual: list[str] = field(default_factory=list)
    # Absolute paths read from the session's external-artifact manifest before
    # the session directory (and therefore the manifest) was removed. Kept so
    # the residual re-check can still reach them afterwards.
    external_paths: set[str] = field(default_factory=set)
    # Apply-only consent gate. Never serialized or included in the digest.
    _approved_paths: frozenset[str] | None = field(default=None, repr=False)
    _approved_rows: dict[str, int] | None = field(default=None, repr=False)
    _row_plan_digests: dict[str, str] = field(default_factory=dict, repr=False)
    _approved_row_plan_digests: dict[str, str] | None = field(
        default=None, repr=False
    )
    _path_plan_identities: dict[str, tuple] = field(
        default_factory=dict, repr=False
    )
    _approved_path_plan_identities: dict[str, tuple] | None = field(
        default=None, repr=False
    )
    _recorded_path_count: int = field(default=0, repr=False)
    _visited_entry_count: int = field(default=0, repr=False)
    _scheduler_plans: dict[str, tuple[str, int]] = field(
        default_factory=dict, repr=False
    )

    def _visit(self) -> None:
        """Charge one filesystem entry before retaining or mutating it."""
        self._visited_entry_count += 1
        if self._visited_entry_count > PURGE_PLAN_MAX_PATHS:
            raise PurgeRefused("purge scan exceeds the bounded entry limit")

    def _record(self, artifact_class: str, path: str, size: int = 0) -> None:
        if self._recorded_path_count >= PURGE_PLAN_MAX_PATHS:
            raise PurgeRefused("purge plan exceeds the bounded path limit")
        self.removed.setdefault(artifact_class, []).append(path)
        self._recorded_path_count += 1
        self.bytes_removed[artifact_class] = (
            self.bytes_removed.get(artifact_class, 0) + int(size))

    @property
    def classes(self) -> tuple[str, ...]:
        return tuple(sorted(self.removed))

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(sorted(p for paths in self.removed.values() for p in paths))

    @property
    def total_bytes(self) -> int:
        return sum(self.bytes_removed.values())

    @property
    def ok(self) -> bool:
        """True only when nothing was refused, nothing errored and nothing
        survived. Deliberately strict — a "mostly deleted" meeting is a
        retention promise that was not kept."""
        return not (self.refused or self.errors or self.residual)

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "dry_run": self.dry_run,
            "removed": {k: sorted(v) for k, v in sorted(self.removed.items())},
            "bytes_removed": dict(sorted(self.bytes_removed.items())),
            "rows_removed": dict(sorted(self.rows_removed.items())),
            "refused": list(self.refused),
            "errors": list(self.errors),
            "notes": list(self.notes),
            "residual": list(self.residual),
            "classes": list(self.classes),
            "total_bytes": self.total_bytes,
            "ok": self.ok,
        }

    def describe(self) -> str:
        verb = "would remove" if self.dry_run else "removed"
        lines = [f"session {self.session_id}: {verb} "
                 f"{len(self.paths)} path(s) across {len(self.classes)} "
                 f"artifact class(es), {self.total_bytes} byte(s)"]
        for artifact_class in self.classes:
            lines.append(f"  {artifact_class:<15} "
                         f"{len(self.removed[artifact_class])}")
        for label, items in (("REFUSED", self.refused), ("ERROR", self.errors),
                             ("RESIDUAL", self.residual)):
            for item in items:
                lines.append(f"  {label}: {item}")
        return "\n".join(lines)


PURGE_REPORT_SUMMARY_MAX_COUNT = 100_000
WIRE_SAFE_UINT_MAX = (1 << 53) - 1
PURGE_PLAN_MAX_PATHS = 100_000
STORAGE_SCAN_MAX_ENTRIES = 250_000
STORAGE_SCAN_MAX_UNREADABLE = 4_096
SESSION_METADATA_MAX_BYTES = 1024 * 1024
SHARED_ROW_PLAN_MAX_ROWS = 250_000
SHARED_ROW_PLAN_MAX_VALUE_BYTES = 1024 * 1024
SHARED_ROW_PLAN_MAX_BYTES = 64 * 1024 * 1024
SHARED_ROW_PLAN_MAX_VALUES_PER_ROW = 32
SHARED_ROW_PLAN_MAX_SQL_STEPS = 50_000_000


def purge_report_summary(reports) -> dict[str, object]:
    """Return a constant-size wire projection without paths or diagnostics."""
    if not isinstance(reports, (list, tuple)):
        raise TypeError("purge reports must be a bounded sequence")
    session_count = len(reports)
    if session_count > PURGE_REPORT_SUMMARY_MAX_COUNT:
        raise ValueError("purge report count exceeds wire summary bound")
    successful = 0
    total_bytes = 0
    artifact_path_count = 0
    artifact_class_counts: dict[str, int] = {}
    for report in reports:
        ok = getattr(report, "ok", None)
        byte_count = getattr(report, "total_bytes", None)
        if not isinstance(ok, bool):
            raise TypeError("purge report status is invalid")
        if (
            not isinstance(byte_count, int)
            or isinstance(byte_count, bool)
            or byte_count < 0
            or byte_count > WIRE_SAFE_UINT_MAX
        ):
            raise ValueError("purge report byte count is invalid")
        total_bytes += byte_count
        if total_bytes > WIRE_SAFE_UINT_MAX:
            raise ValueError("purge report byte total exceeds wire bound")
        removed = getattr(report, "removed", None)
        if not isinstance(removed, dict):
            raise TypeError("purge report artifact inventory is invalid")
        for artifact_class, paths in removed.items():
            if artifact_class not in ARTIFACT_CLASSES:
                raise ValueError("purge report artifact class is not allowlisted")
            if not isinstance(paths, (list, tuple)):
                raise TypeError("purge report artifact paths are invalid")
            count = len(paths)
            artifact_path_count += count
            if artifact_path_count > WIRE_SAFE_UINT_MAX:
                raise ValueError("purge artifact count exceeds wire bound")
            artifact_class_counts[artifact_class] = (
                artifact_class_counts.get(artifact_class, 0) + count
            )
        successful += int(ok)
    return {
        "session_count": session_count,
        "successful_session_count": successful,
        "failed_session_count": session_count - successful,
        "total_bytes": total_bytes,
        "artifact_path_count": artifact_path_count,
        "artifact_class_counts": dict(sorted(artifact_class_counts.items())),
    }


def purge_report_plan_digest(report: PurgeReport) -> str:
    """Digest the full local dry-run plan without exposing it on the wire."""
    payload = report.to_dict()
    if not isinstance(payload, dict):
        raise TypeError("purge report plan is invalid")
    payload["row_plan_digests"] = dict(sorted(
        getattr(report, "_row_plan_digests", {}).items()
    ))
    payload["path_plan_identities"] = {
        path: list(identity)
        for path, identity in sorted(
            getattr(report, "_path_plan_identities", {}).items()
        )
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def purge_reports_plan_digest(reports) -> str:
    """Order-independent digest of a bounded complete expired-session plan."""
    if not isinstance(reports, (list, tuple)):
        raise TypeError("purge reports must be a bounded sequence")
    if len(reports) > PURGE_REPORT_SUMMARY_MAX_COUNT:
        raise ValueError("purge report count exceeds plan bound")
    rows = []
    for report in reports:
        session_id = getattr(report, "session_id", None)
        if not valid_session_id(session_id):
            raise ValueError("purge report session identity is invalid")
        rows.append((session_id, purge_report_plan_digest(report)))
    digest = hashlib.sha256()
    digest.update(f"{len(rows)}\n".encode("ascii"))
    for session_id, report_digest in sorted(rows):
        encoded_id = session_id.encode("utf-8")
        digest.update(len(encoded_id).to_bytes(4, "big"))
        digest.update(encoded_id)
        digest.update(bytes.fromhex(report_digest))
    return digest.hexdigest()


# --------------------------------------------------------------------------
# Containment. Every removal in this module goes through these two helpers.
# --------------------------------------------------------------------------

def _resolved_entry(path: str) -> str:
    """Resolve a path's PARENT, leaving the final component symbolic.

    This is the distinction the whole containment check turns on. Resolving the
    whole path would say a symlinked session directory "is" its target, and a
    purge would then either refuse to remove the link (stranding it) or follow
    it out of the root (catastrophic). Resolving only the parent means:
    * the link ENTRY is judged by where it sits — inside the root — so
      `os.unlink` can remove it, and unlink never follows a symlink; while
    * traversal can never proceed *through* it, because the walk below is run
      with `followlinks=False` and never descends into a link.
    """
    absolute = os.path.abspath(path)
    parent = os.path.realpath(os.path.dirname(absolute))
    return os.path.join(parent, os.path.basename(absolute))


def _within(path: str, root: str) -> bool:
    """Is `path` inside the declared root, after resolving symlinks?

    `root` is fully resolved (it is a directory we were told to operate in);
    `path` has only its parent resolved, per `_resolved_entry`. Equality with
    the root counts as inside so the root itself can be named — callers never
    delete a root, but the check should not lie about containment.
    """
    root_real = os.path.realpath(os.path.abspath(root))
    candidate = _resolved_entry(path)
    return (candidate == root_real
            or candidate.startswith(root_real + os.sep))


def _size_of(path: str) -> int:
    try:
        return os.lstat(path).st_size
    except OSError:
        return 0


def _class_of(path: str, session_dir: str) -> str:
    """Label a file with `storage_sentinel.classify`, relative to the session.

    Relative on purpose: `classify` treats any path with an `exports` component
    as an export, so classifying the absolute path would mislabel every file in
    an install that happened to live under a directory called `exports`. The
    label only affects reporting — removal is unconditional either way — but a
    report that mislabels is a report nobody trusts.
    """
    try:
        relative = os.path.relpath(os.path.abspath(path),
                                   os.path.abspath(session_dir))
    except ValueError:                                   # pragma: no cover
        relative = os.path.basename(path)
    return storage_sentinel.classify(relative)


# --------------------------------------------------------------------------
# The legs of a purge.
# --------------------------------------------------------------------------

def _purge_session_tree(session_dir: str, root: str, report: PurgeReport, *,
                        dry_run: bool, top_class: str = "session_dir",
                        force_class: str | None = None) -> None:
    """Remove one session directory and everything under it.

    Bottom-up (`topdown=False`) so children are gone before their parent is
    rmdir'd, and `followlinks=False` so a symlinked subdirectory is listed but
    never descended into — it is unlinked as an entry instead.

    `force_class` overrides the per-file `classify()` label. Used for the
    external export root, where every file is an export by virtue of where it
    sits, not what it is called.
    """
    if not os.path.lexists(session_dir):
        return                                   # idempotent: already purged
    if not _within(session_dir, root):
        report.refused.append(
            f"{session_dir}: resolves outside the declared root {root}")
        return

    if os.path.islink(session_dir):
        # The session "directory" is a symlink. Remove the link, never its
        # target: the target is by definition outside this root, and a purge
        # that followed it would delete a directory the user never named.
        report.notes.append(
            f"{session_dir}: symlink removed, target left untouched "
            f"(outside the declared roots)")
        _remove_entry(session_dir, top_class, report, dry_run=dry_run)
        return

    if not os.path.isdir(session_dir):
        # `<root>/<id>` exists but is a plain file — a stray artifact, or a
        # session directory something replaced with a file. `os.walk` yields
        # nothing for a file, so without this branch it would be reported as
        # "nothing to purge" while sitting there named after the meeting.
        _remove_entry(session_dir, force_class or _class_of(session_dir,
                                                            session_dir),
                      report, dry_run=dry_run)
        return

    # Enumerate the complete tree into a strictly bounded post-order plan
    # before the first unlink.  `os.walk` materializes and sorts every name in
    # a directory before our report cap can run; a hostile million-entry
    # directory could therefore exhaust memory even in a dry preview.
    pending = [(session_dir, False)]
    postorder: list[tuple[str, bool, bool]] = []
    report._visit()
    while pending:
        path, expanded = pending.pop()
        if expanded:
            postorder.append((path, True, False))
            continue
        if not _within(path, root):
            report.refused.append(
                f"{path}: resolves outside the declared root {root}")
            continue
        pending.append((path, True))
        try:
            with os.scandir(path) as entries:
                for entry in entries:
                    report._visit()
                    try:
                        is_directory = entry.is_dir(follow_symlinks=False)
                        is_link = entry.is_symlink()
                    except OSError as error:
                        report.errors.append(f"{entry.path}: {error}")
                        continue
                    if is_directory:
                        pending.append((entry.path, False))
                    else:
                        postorder.append((entry.path, False, is_link))
        except OSError as error:
            report.errors.append(f"{path}: {error}")

    for path, directory, is_link in postorder:
        if is_link:
            report.notes.append(
                f"{path}: symlink removed, target left untouched"
            )
        is_top = os.path.abspath(path) == os.path.abspath(session_dir)
        _remove_entry(
            path,
            (
                top_class
                if is_top
                else force_class
                or ("directory" if directory else _class_of(path, session_dir))
            ),
            report,
            dry_run=dry_run,
            directory=directory,
        )


def _remove_entry(path: str, artifact_class: str, report: PurgeReport, *,
                  dry_run: bool, directory: bool = False) -> None:
    """Record, then (unless this is a dry run) remove one entry.

    Recording happens first and unconditionally so the dry-run report and the
    real report enumerate the identical set — the reason a caller can trust the
    confirmation dialog it builds from a dry run.
    """
    if (
        not dry_run
        and report._approved_paths is not None
        and path not in report._approved_paths
    ):
        report.refused.append(f"{path}: not present in the approved purge plan")
        return
    if dry_run:
        try:
            report._path_plan_identities[path] = _entry_plan_identity(
                path, directory=directory
            )
        except OSError as error:
            report.errors.append(f"{path}: could not snapshot purge identity: {error}")
            return
    elif report._approved_path_plan_identities is not None:
        expected = report._approved_path_plan_identities.get(path)
        try:
            current = _entry_plan_identity(path, directory=directory)
        except FileNotFoundError:
            current = None
        except OSError as error:
            report.errors.append(f"{path}: could not verify purge identity: {error}")
            return
        if current is not None and current != expected:
            report.refused.append(f"{path}: identity changed after purge approval")
            return
    size = 0 if directory else _size_of(path)
    report._record(artifact_class, path, size)
    if dry_run:
        return
    try:
        if directory:
            os.rmdir(path)
        else:
            os.unlink(path)        # never follows a symlink
    except FileNotFoundError:
        pass                       # raced or already gone; still purged
    except OSError as error:
        report.errors.append(f"{path}: {error}")


def _entry_plan_identity(path: str, *, directory: bool) -> tuple:
    stat = os.lstat(path)
    stable = (
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_mode),
    )
    if directory:
        # Child removal necessarily changes a directory's size/timestamps;
        # the descriptor identity still catches replacement and type swaps.
        return (*stable, "directory")
    content_digest = None
    if _stat.S_ISLNK(stat.st_mode):
        content_digest = hashlib.sha256(
            os.readlink(path).encode("utf-8", errors="surrogatepass")
        ).hexdigest()
    elif not _stat.S_ISREG(stat.st_mode):
        raise OSError("purge target is not a regular file")
    elif stat.st_size <= 1024 * 1024:
        # Small manifests/control artifacts get content identity too. Bulk
        # PCM/WAV remains metadata-only so consent latency is not proportional
        # to meeting duration; inode + ctime still catches replacement/write.
        descriptor = os.open(
            path,
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0),  # hash the bytes on disk, not text
        )
        try:
            opened = os.fstat(descriptor)
            if (
                opened.st_dev != stat.st_dev
                or opened.st_ino != stat.st_ino
                or opened.st_mode != stat.st_mode
                or opened.st_size != stat.st_size
            ):
                raise OSError("purge target changed while opening")
            digest = hashlib.sha256()
            remaining = int(opened.st_size)
            while remaining:
                chunk = os.read(descriptor, min(1024 * 1024, remaining))
                if not chunk:
                    raise OSError("purge target shortened while hashing")
                digest.update(chunk)
                remaining -= len(chunk)
            after = os.fstat(descriptor)
            if (
                after.st_size != opened.st_size
                or getattr(after, "st_mtime_ns", None)
                != getattr(opened, "st_mtime_ns", None)
                or getattr(after, "st_ctime_ns", None)
                != getattr(opened, "st_ctime_ns", None)
            ):
                raise OSError("purge target changed while hashing")
            content_digest = digest.hexdigest()
        finally:
            os.close(descriptor)
    return (
        *stable,
        int(stat.st_size),
        int(getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9))),
        int(getattr(stat, "st_ctime_ns", int(stat.st_ctime * 1e9))),
        content_digest,
    )


def _approved_rows_match(
    report: PurgeReport, current: dict[str, int]
) -> bool:
    approved = report._approved_rows
    if approved is None:
        return True
    if all(approved.get(key, 0) == value for key, value in current.items()):
        return True
    report.refused.append("shared-store rows changed after purge approval")
    return False


def _approved_row_plan_matches(
    report: PurgeReport, artifact_class: str, current_digest: str
) -> bool:
    approved = report._approved_row_plan_digests
    if approved is None:
        return True
    if approved.get(artifact_class) == current_digest:
        return True
    report.refused.append("shared-store row identities changed after approval")
    return False


class SharedStorePlanError(ValueError):
    """A shared SQLite row plan cannot be completely hashed within bounds."""


_SCHEDULER_STORES = (
    # Pre-v2 builds used the unsuffixed name. It remains shared durable state
    # after an upgrade and must be scrubbed with the same approved,
    # transactionally verified row plan as the current store.
    ("mt", ".mt_backlog_scan.sqlite3"),
    ("mt", ".mt_backlog_scan.v2.sqlite3"),
    ("post", ".post_job_schedule.sqlite3"),
)
_MT_SCHEDULER_TABLES = {
    "scan_meta": ({"path", "inode", "offset", "mtime_ns", "ctime_ns"}, "path"),
    "done_jobs": ({"session_id", "job_id", "path", "position",
                   "completion_contract", "outcome", "result_bundle_sha256",
                   "manifest_sha256"}, "session_id"),
    "pending_jobs": ({"session_id", "job_id", "path", "position",
                      "durable_admission", "order_class", "admission_order",
                      "unresolved", "completion_contract", "source_text",
                      "direction", "source_digest"}, "session_id"),
    "legacy_unresolved": ({"session_id", "unresolved_count"}, "session_id"),
    "epoch_state": ({"singleton", "next_ordinal", "remaining"}, None),
    "discovery_state": ({"singleton", "more"}, None),
    "discovery_cursor": ({"singleton", "cycle"}, None),
    "discovery_seen": ({"name", "device", "inode", "mode", "cycle"}, "name"),
    "discovery_pending": (
        {"name", "device", "inode", "mode", "cycle"}, "name"
    ),
    "scan_epoch": ({"ordinal", "session_id", "pending_path", "pending_inode",
                    "pending_target", "done_path", "done_inode", "done_target",
                    "done_complete", "pending_complete", "incomplete"},
                   "session_id"),
    "authoritative_mt_fairness": (
        {"session_id", "job_id", "source_digest", "attempts",
         "cooldown_until", "updated_at"},
        "session_id",
    ),
}
if os.name == "nt":
    # job_scheduler creates this; unknown, it made every meeting delete refuse.
    # Mac needs the same line (docs/production-goal/WINDOWS_SHARED_CODE_REQUESTS.md).
    _MT_SCHEDULER_TABLES["mt_channel_cursor"] = ({"singleton", "channel"}, None)
    _MT_SCHEDULER_TABLES["pending_jobs"][0].add("channel")
_POST_SCHEDULER_TABLES = {
    "jobs": ({"seq", "session_id", "kind", "seen_epoch"}, "session_id"),
}


def _quoted_sql_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _scheduler_predicate(
    kind: str, table: str, selector: str, session_id: str, root: str
) -> tuple[str, tuple[str, ...]]:
    if kind == "mt" and table == "scan_meta":
        directory = os.path.join(root, session_id)
        return (
            "path IN (?, ?)",
            (
                os.path.join(directory, "deferred_jobs.jsonl"),
                os.path.join(directory, "deferred_jobs.done.jsonl"),
            ),
        )
    return f"{_quoted_sql_identifier(selector)} = ?", (session_id,)


def _scheduler_store_row_plan(
    connection, kind: str, session_id: str, root: str, *,
    budget: dict[str, int] | None = None,
) -> tuple[int, str, dict[str, tuple[str, tuple[str, ...]]]]:
    """Hash the exact target rows and schema of one durable scheduler cache."""
    allowed = _MT_SCHEDULER_TABLES if kind == "mt" else _POST_SCHEDULER_TABLES
    if budget is None:
        budget = {"rows": 0, "bytes": 0}
    digest = hashlib.sha256()
    _install_sql_step_bound(connection)
    try:
        schema_preflight = connection.execute(
            "SELECT COUNT(*), "
            "MAX(length(CAST(type AS BLOB))), "
            "MAX(length(CAST(name AS BLOB))), "
            "MAX(length(CAST(tbl_name AS BLOB))), "
            "MAX(length(CAST(sql AS BLOB))), "
            "CAST(total(coalesce(length(CAST(type AS BLOB)),0) + "
            "coalesce(length(CAST(name AS BLOB)),0) + "
            "coalesce(length(CAST(tbl_name AS BLOB)),0) + "
            "coalesce(length(CAST(sql AS BLOB)),0)) AS INTEGER) "
            "FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
        ).fetchone()
        schema_count = _check_sql_row_preflight(schema_preflight, budget)
        # Never fetch sqlite_master.sql into Python. A single CREATE VIEW can
        # contain megabytes of literal text; the aggregate above checks its
        # exact encoded length inside SQLite before bounded small-field
        # iteration begins.
        objects = connection.execute(
            "SELECT type,name,tbl_name FROM sqlite_master "
            "WHERE name NOT LIKE 'sqlite_%' ORDER BY type,name LIMIT ?",
            (schema_count + 1,),
        )
        seen_schema = 0
        present = set()
        for object_type, name, table_name in objects:
            seen_schema += 1
            if seen_schema > schema_count:
                raise SharedStorePlanError(
                    "scheduler schema changed during bounded snapshot"
                )
            encoded_object = json.dumps(
                [object_type, name, table_name], separators=(",", ":")
            ).encode("utf-8")
            digest.update(len(encoded_object).to_bytes(8, "big"))
            digest.update(encoded_object)
            if object_type == "index":
                if table_name not in allowed:
                    raise SharedStorePlanError(
                        "scheduler store contains an unexpected index"
                    )
                continue
            if object_type != "table" or name not in allowed:
                raise SharedStorePlanError(
                    "scheduler store contains an unexpected schema object"
                )
            present.add(str(name))
        if seen_schema != schema_count:
            raise SharedStorePlanError(
                "scheduler schema changed during bounded snapshot"
            )
        total = 0
        deletes: dict[str, tuple[str, tuple[str, ...]]] = {}
        for table in sorted(present):
            allowed_columns, selector = allowed[table]
            columns = [
                str(row[1])
                for row in connection.execute(
                    f"PRAGMA table_info({_quoted_sql_identifier(table)})"
                )
            ]
            if (
                not columns
                or any(column not in allowed_columns for column in columns)
                or (selector is not None and selector not in columns)
            ):
                raise SharedStorePlanError(
                    "scheduler store schema is unsupported or incomplete"
                )
            schema = json.dumps(
                [kind, table, columns], separators=(",", ":")
            ).encode("utf-8")
            digest.update(len(schema).to_bytes(8, "big"))
            digest.update(schema)
            if selector is None:
                continue
            predicate, parameters = _scheduler_predicate(
                kind, table, selector, session_id, root
            )
            quoted_columns = [_quoted_sql_identifier(column) for column in columns]
            maximums = ", ".join(
                f"MAX(length(CAST({column} AS BLOB)))"
                for column in quoted_columns
            )
            byte_sum = " + ".join(
                f"coalesce(length(CAST({column} AS BLOB)), 0)"
                for column in quoted_columns
            ) or "0"
            table_name = _quoted_sql_identifier(table)
            preflight = connection.execute(
                f"SELECT COUNT(*), {maximums}, "
                f"CAST(total({byte_sum}) AS INTEGER) FROM {table_name} "
                f"WHERE {predicate}",
                parameters,
            ).fetchone()
            count = _check_sql_row_preflight(
                preflight, budget, fixed_bytes_per_row=8
            )
            rows = connection.execute(
                f"SELECT rowid, {', '.join(quoted_columns)} FROM {table_name} "
                f"WHERE {predicate} ORDER BY rowid LIMIT ?",
                (*parameters, count + 1),
            )
            digest_budget = {"rows": budget["rows"] - count,
                             "bytes": budget["bytes"] - int(preflight[-1])
                             - count * 8}
            hashed = _update_row_digest(
                digest, f"{kind}:{table}", rows, budget=digest_budget
            )
            if hashed != count:
                raise SharedStorePlanError(
                    "scheduler store changed during bounded snapshot"
                )
            total += count
            deletes[table] = (predicate, parameters)
        digest.update(total.to_bytes(8, "big"))
        return total, digest.hexdigest(), deletes
    finally:
        connection.set_progress_handler(None, 0)


def _scheduler_store_identity(path: str) -> tuple:
    if not _shared_store_present(path):
        raise FileNotFoundError(path)
    return _entry_plan_identity(path, directory=False)


def _connect_scheduler_store(path: str, *, read_only: bool):
    """Open SQLite only after a nofollow regular-file descriptor anchors it."""
    flags = os.O_RDONLY if read_only else os.O_RDWR
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        current = os.lstat(path)
        if (
            not _stat.S_ISREG(opened.st_mode)
            or opened.st_nlink != 1
            or (opened.st_dev, opened.st_ino, opened.st_mode, opened.st_size)
            != (current.st_dev, current.st_ino, current.st_mode, current.st_size)
        ):
            raise SharedStorePlanError(
                "scheduler store changed while acquiring authority"
            )
        uri = _Path(os.path.abspath(path)).as_uri()
        uri += "?mode=ro" if read_only else "?mode=rw"
        connection = sqlite3.connect(
            uri, uri=True, timeout=2.0, isolation_level=None
        )
        after = os.lstat(path)
        if (
            after.st_dev != opened.st_dev
            or after.st_ino != opened.st_ino
            or not _stat.S_ISREG(after.st_mode)
        ):
            connection.close()
            raise SharedStorePlanError(
                "scheduler store changed while opening SQLite"
            )
        return connection, descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _scheduler_store_paths(roots: PurgeRoots):
    seen = set()
    for root in roots.session_roots():
        for kind, filename in _SCHEDULER_STORES:
            path = os.path.join(root, filename)
            if path not in seen:
                seen.add(path)
                yield kind, root, path


def _purge_scheduler_state(
    session_id: str, roots: PurgeRoots, report: PurgeReport, *, dry_run: bool
) -> bool:
    """Plan or remove scheduler rows without accepting post-preview drift."""
    stores = []
    budget = {"rows": 0, "bytes": 0}
    try:
        for kind, root, path in _scheduler_store_paths(roots):
            try:
                identity = _scheduler_store_identity(path)
            except FileNotFoundError:
                continue
            connection, descriptor = _connect_scheduler_store(
                path, read_only=dry_run
            )
            stores.append((kind, path, connection, descriptor, 0, "", {}))
            if not dry_run:
                connection.execute("PRAGMA secure_delete=ON")
                connection.execute("BEGIN IMMEDIATE")
            count, digest, deletes = _scheduler_store_row_plan(
                connection, kind, session_id, root, budget=budget
            )
            key = f"scheduler:{kind}:{hashlib.sha256(path.encode()).hexdigest()}"
            report._row_plan_digests[key] = digest
            report._scheduler_plans[path] = (digest, count)
            report._path_plan_identities[path] = identity
            if count:
                report.rows_removed[f"scheduler_{kind}"] = (
                    report.rows_removed.get(f"scheduler_{kind}", 0) + count
                )
                report._record("scheduler_state", path)
            stores[-1] = (
                kind, path, connection, descriptor, count, digest, deletes
            )
        if dry_run:
            return True
        approved = report._approved_row_plan_digests or {}
        approved_identities = report._approved_path_plan_identities or {}
        for kind, path, _connection, _descriptor, count, digest, _deletes in stores:
            key = f"scheduler:{kind}:{hashlib.sha256(path.encode()).hexdigest()}"
            if approved.get(key) != digest:
                report.refused.append(
                    "scheduler rows changed after purge approval"
                )
                return False
            if approved_identities.get(path) != report._path_plan_identities[path]:
                report.refused.append(
                    "scheduler store identity changed after purge approval"
                )
                return False
        # Every database is locked and validated before the first DELETE.
        for _kind, _path, connection, _descriptor, _count, _digest, deletes in stores:
            for table, (predicate, parameters) in deletes.items():
                connection.execute(
                    f"DELETE FROM {_quoted_sql_identifier(table)} WHERE {predicate}",
                    parameters,
                )
        for _kind, _path, connection, _descriptor, _count, _digest, _deletes in stores:
            connection.execute("COMMIT")
        for kind, path, connection, _descriptor, _count, _digest, _deletes in stores:
            checkpoint = connection.execute(
                "PRAGMA wal_checkpoint(TRUNCATE)"
            ).fetchone()
            if checkpoint and int(checkpoint[0]) != 0:
                raise SharedStorePlanError("scheduler WAL checkpoint was busy")
            connection.execute("VACUUM")
            checkpoint = connection.execute(
                "PRAGMA wal_checkpoint(TRUNCATE)"
            ).fetchone()
            if checkpoint and int(checkpoint[0]) != 0:
                raise SharedStorePlanError("scheduler WAL checkpoint was busy")
            left, _digest, _deletes = _scheduler_store_row_plan(
                connection, kind, session_id,
                next(root for candidate_kind, root, candidate_path
                     in _scheduler_store_paths(roots)
                     if candidate_kind == kind and candidate_path == path),
            )
            if left:
                raise SharedStorePlanError("scheduler rows survived deletion")
        return True
    except (OSError, sqlite3.Error, SharedStorePlanError) as error:
        report.errors.append(f"scheduler state purge failed: {error}")
        return False
    finally:
        for _kind, _path, connection, descriptor, *_rest in stores:
            if connection.in_transaction:
                with contextlib.suppress(sqlite3.Error):
                    connection.execute("ROLLBACK")
            connection.close()
            os.close(descriptor)


def _purge_scheduler_batch(
    session_ids: list[str], roots: PurgeRoots,
    approved_by_session: dict[str, PurgeReport],
) -> str | None:
    """Delete many approved session slices from shared scheduler DBs once."""
    stores = []
    budget = {"rows": 0, "bytes": 0}
    try:
        for kind, root, path in _scheduler_store_paths(roots):
            try:
                identity = _scheduler_store_identity(path)
            except FileNotFoundError:
                continue
            connection, descriptor = _connect_scheduler_store(
                path, read_only=False
            )
            stores.append((kind, root, path, connection, descriptor, {}))
            connection.execute("PRAGMA secure_delete=ON")
            connection.execute("BEGIN IMMEDIATE")
            plans = {}
            for session_id in session_ids:
                count, digest, deletes = _scheduler_store_row_plan(
                    connection, kind, session_id, root, budget=budget
                )
                key = (
                    f"scheduler:{kind}:"
                    f"{hashlib.sha256(path.encode()).hexdigest()}"
                )
                approved = approved_by_session[session_id]
                if approved._row_plan_digests.get(key) != digest:
                    raise SharedStorePlanError(
                        "scheduler rows changed after purge approval"
                    )
                if approved._path_plan_identities.get(path) != identity:
                    raise SharedStorePlanError(
                        "scheduler store identity changed after purge approval"
                    )
                plans[session_id] = (count, deletes)
            stores[-1] = (kind, root, path, connection, descriptor, plans)
        # All files, schemas and target rows are locked and verified before
        # the first mutation in any shared database.
        for _kind, _root, _path, connection, _descriptor, plans in stores:
            for session_id in session_ids:
                _count, deletes = plans[session_id]
                for table, (predicate, parameters) in deletes.items():
                    connection.execute(
                        f"DELETE FROM {_quoted_sql_identifier(table)} "
                        f"WHERE {predicate}", parameters
                    )
        for _kind, _root, _path, connection, _descriptor, _plans in stores:
            connection.execute("COMMIT")
        for kind, root, _path, connection, _descriptor, _plans in stores:
            checkpoint = connection.execute(
                "PRAGMA wal_checkpoint(TRUNCATE)"
            ).fetchone()
            if checkpoint and int(checkpoint[0]) != 0:
                raise SharedStorePlanError("scheduler WAL checkpoint was busy")
            connection.execute("VACUUM")
            checkpoint = connection.execute(
                "PRAGMA wal_checkpoint(TRUNCATE)"
            ).fetchone()
            if checkpoint and int(checkpoint[0]) != 0:
                raise SharedStorePlanError("scheduler WAL checkpoint was busy")
            for session_id in session_ids:
                left, _digest, _deletes = _scheduler_store_row_plan(
                    connection, kind, session_id, root
                )
                if left:
                    raise SharedStorePlanError(
                        "scheduler rows survived batch deletion"
                    )
        return None
    except (OSError, sqlite3.Error, SharedStorePlanError) as error:
        return f"scheduler state purge failed: {error}"
    finally:
        for _kind, _root, _path, connection, descriptor, _plans in stores:
            if connection.in_transaction:
                with contextlib.suppress(sqlite3.Error):
                    connection.execute("ROLLBACK")
            connection.close()
            os.close(descriptor)


def _purge_term_voiceprint_batch(
    session_ids: list[str], roots: PurgeRoots,
    approved_by_session: dict[str, PurgeReport],
) -> str | None:
    """Validate then mutate cross-session JSON/biometric stores exactly once."""
    term_path = roots.term_candidates_path
    speaker_dir = roots.speakers
    try:
        term_present = bool(term_path and _shared_store_present(term_path))
        if speaker_dir:
            try:
                speaker_stat = os.lstat(speaker_dir)
            except FileNotFoundError:
                speaker_present = False
            else:
                speaker_present = _stat.S_ISDIR(speaker_stat.st_mode)
                if not speaker_present:
                    raise SharedStorePlanError(
                        "speaker registry root is not a real directory"
                    )
        else:
            speaker_present = False
    except (OSError, SharedStorePlanError) as error:
        return f"shared privacy-store batch purge failed: {error}"
    if not term_present and not speaker_present:
        return None
    try:
        import term_variants
        from registry import SpeakerRegistry, registry_transaction

        with contextlib.ExitStack() as stack:
            # Fixed lock order across every batch caller prevents deadlock.
            if term_present:
                stack.enter_context(term_variants._store_transaction(term_path))
            if speaker_present:
                stack.enter_context(registry_transaction(speaker_dir))
            term_store = None
            registry_store = None
            if term_present:
                term_store = term_variants._load_store_strict(
                    term_path, reject_temporaries=True
                )
                for session_id in session_ids:
                    count, digest = term_variants._session_candidates_plan_from_store(
                        term_store, session_id
                    )
                    approved = approved_by_session[session_id]
                    if (
                        approved._row_plan_digests.get("term_candidates") != digest
                        or approved.rows_removed.get("term_candidates", 0) != count
                    ):
                        raise SharedStorePlanError(
                            "term candidate rows changed after approval"
                        )
                    if (
                        approved._path_plan_identities.get(term_path)
                        != _entry_plan_identity(term_path, directory=False)
                    ):
                        raise SharedStorePlanError(
                            "term candidate store identity changed after approval"
                        )
            if speaker_present:
                registry_store = SpeakerRegistry(
                    directory=speaker_dir
                ).load(strict=True)
                for session_id in session_ids:
                    count, paths, digest = _voiceprint_row_plan(
                        registry_store, session_id, speaker_dir
                    )
                    approved = approved_by_session[session_id]
                    if (
                        approved._row_plan_digests.get("voiceprints") != digest
                        or approved.rows_removed.get("voiceprints", 0) != count
                    ):
                        raise SharedStorePlanError(
                            "voiceprint rows changed after approval"
                        )
                    if (
                        approved._path_plan_identities.get(speaker_dir)
                        != _entry_plan_identity(speaker_dir, directory=True)
                    ):
                        raise SharedStorePlanError(
                            "speaker registry identity changed after approval"
                        )
                    for path in paths:
                        if (
                            approved._path_plan_identities.get(path)
                            != _entry_plan_identity(path, directory=False)
                        ):
                            raise SharedStorePlanError(
                                "voiceprint bank identity changed after approval"
                            )
            # Both stores are fully validated under their writer locks before
            # either shared representation is changed.
            if term_store is not None:
                targets = set(session_ids)
                candidates = term_store.get("candidates", {})
                changed = False
                for key in list(candidates):
                    record = candidates[key]
                    sessions = list(record.get("sessions") or [])
                    if not targets.intersection(sessions):
                        continue
                    record["sessions"] = [
                        value for value in sessions if value not in targets
                    ]
                    record["samples"] = []
                    if not record["sessions"]:
                        del candidates[key]
                    changed = True
                if changed:
                    term_variants._save_store_unlocked(term_path, term_store)
                verified_terms = term_variants._load_store_strict(
                    term_path, reject_temporaries=True
                )
                for session_id in session_ids:
                    remaining, _digest = (
                        term_variants._session_candidates_plan_from_store(
                            verified_terms, session_id
                        )
                    )
                    if remaining:
                        raise SharedStorePlanError(
                            "term candidate rows survived batch purge"
                        )
            if registry_store is not None:
                touched = set()
                for session_id in session_ids:
                    result = registry_store.forget_session(session_id)
                    touched.update(result["speakers_touched"])
                if touched:
                    registry_store.save_speakers(touched)
                verified = SpeakerRegistry(directory=speaker_dir).load(strict=True)
                for session_id in session_ids:
                    rows, _paths, _digest = _voiceprint_row_plan(
                        verified, session_id, speaker_dir
                    )
                    if rows:
                        raise SharedStorePlanError(
                            "voiceprint rows survived batch purge"
                        )
        return None
    except Exception as error:  # noqa: BLE001 - bounded failure terminal
        return f"shared privacy-store batch purge failed: {error}"


def _shared_store_present(path: str) -> bool:
    """Return False only for absence; reject every present non-regular entry."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError as error:
        raise SharedStorePlanError(
            f"shared-store path cannot be inspected: {error}"
        ) from error
    if not _stat.S_ISREG(info.st_mode):
        raise SharedStorePlanError("shared-store path is not a regular file")
    return True


def _update_sql_value_digest(digest, value, budget: dict[str, int]) -> None:
    if value is None:
        tag = b"N"
        payload = b""
    elif isinstance(value, bytes):
        tag = b"B"
        payload = value
    elif isinstance(value, str):
        tag = b"T"
        payload = value.encode("utf-8")
    elif isinstance(value, int):
        if value < -(1 << 63) or value >= (1 << 63):
            raise SharedStorePlanError("shared-store integer exceeds SQLite bounds")
        tag = b"I"
        payload = struct.pack(">q", value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise SharedStorePlanError("shared-store float is not finite")
        tag = b"F"
        payload = struct.pack(">d", value)
    else:
        raise SharedStorePlanError(
            f"shared-store value type is unsupported: {type(value).__name__}"
        )
    size = len(payload)
    if size > SHARED_ROW_PLAN_MAX_VALUE_BYTES:
        raise SharedStorePlanError("shared-store value exceeds the byte limit")
    budget["bytes"] += size
    if budget["bytes"] > SHARED_ROW_PLAN_MAX_BYTES:
        raise SharedStorePlanError("shared-store plan exceeds the byte limit")
    digest.update(tag)
    digest.update(size.to_bytes(8, "big"))
    digest.update(payload)


def _update_row_digest(
    digest, label: str, rows, *, budget: dict[str, int] | None = None
) -> int:
    if budget is None:
        budget = {"rows": 0, "bytes": 0}
    count = 0
    encoded_label = label.encode("ascii")
    digest.update(len(encoded_label).to_bytes(4, "big"))
    digest.update(encoded_label)
    for row in rows:
        budget["rows"] += 1
        if budget["rows"] > SHARED_ROW_PLAN_MAX_ROWS:
            raise SharedStorePlanError("shared-store plan exceeds the row limit")
        if len(row) > SHARED_ROW_PLAN_MAX_VALUES_PER_ROW:
            raise SharedStorePlanError("shared-store row exceeds its value limit")
        digest.update(b"R")
        digest.update(len(row).to_bytes(4, "big"))
        for value in row:
            _update_sql_value_digest(digest, value, budget)
        count += 1
    digest.update(count.to_bytes(8, "big"))
    return count


def _check_sql_row_preflight(
    result, budget: dict[str, int], *, fixed_bytes_per_row: int = 0
) -> int:
    count = int(result[0])
    maximum_lengths = result[1:-1]
    variable_bytes = int(result[-1])
    if count < 0 or variable_bytes < 0:
        raise SharedStorePlanError("shared-store preflight returned invalid bounds")
    if any(
        value is not None and int(value) > SHARED_ROW_PLAN_MAX_VALUE_BYTES
        for value in maximum_lengths
    ):
        raise SharedStorePlanError("shared-store value exceeds the byte limit")
    budget["rows"] += count
    if budget["rows"] > SHARED_ROW_PLAN_MAX_ROWS:
        raise SharedStorePlanError("shared-store plan exceeds the row limit")
    budget["bytes"] += variable_bytes + count * fixed_bytes_per_row
    if budget["bytes"] > SHARED_ROW_PLAN_MAX_BYTES:
        raise SharedStorePlanError("shared-store plan exceeds the byte limit")
    return count


def _install_sql_step_bound(connection):
    remaining = SHARED_ROW_PLAN_MAX_SQL_STEPS
    interval = min(1_000, max(1, remaining))

    def progress():
        nonlocal remaining
        remaining -= interval
        return int(remaining < 0)

    connection.set_progress_handler(progress, interval)


def _purge_external_manifest(session_id: str, roots: PurgeRoots,
                             report: PurgeReport, *, dry_run: bool) -> bool:
    """Remove the files this session wrote OUTSIDE every root above.

    The End-of-Meeting writers (notes export, minutes, open-items) project
    meeting content into `~/Documents/Malbit/...` under names built from a
    date and a title -- names that carry no session id, so no amount of
    pattern matching here could find them. Each writer instead records its
    absolute path in `<session>/external_artifacts.jsonl`, and this leg reads
    that manifest. A new external artifact class is covered the day it is
    written rather than the day someone remembers to teach purge its naming
    convention (2026-08-06 audit, S-1).

    Read from EVERY session root, because the manifest lives inside the
    session directory and this leg must run before that directory is walked
    away. Containment is deliberately *not* applied: the whole point is that
    these paths are outside the declared roots. What bounds this leg instead
    is provenance -- only paths the app itself recorded are removed, and only
    regular files, never directories and never through a symlink.
    """
    import external_artifacts

    # Read every manifest completely before acting on any of them. Returning a
    # trusted-looking empty/prefix result for an oversized control file would
    # let the tree walk delete the only provenance for external documents.
    manifest_entries: list[dict] = []
    for root in roots.session_roots():
        session_dir = os.path.join(root, session_id)
        if not os.path.isdir(session_dir):
            continue
        try:
            manifest_entries.extend(
                external_artifacts.read_entries_strict(session_dir)
            )
        except external_artifacts.ManifestIncompleteError:
            report.refused.append(
                f"{external_artifacts.manifest_path(session_dir)}: "
                "external-artifact manifest is incomplete or exceeds its limits"
            )
            return False

    seen: set[str] = report.external_paths
    for entry in manifest_entries:
        path = entry["path"]
        if path in seen:
            continue
        seen.add(path)
        if not os.path.isabs(path):              # pragma: no cover - defensive
            report.refused.append(
                f"{path}: manifest entry is not an absolute path")
            continue
        if not os.path.lexists(path):
            continue                              # already gone; nothing to do
        ownership = entry.get("ownership")
        if ownership is None:
            # A pathname is not deletion authority.  Legacy rows remain
            # readable for discovery, but an extant file may now belong to a
            # human process that reused the name.
            report.refused.append(
                f"{path}: recorded external artifact lacks exact ownership")
            continue
        if os.path.islink(path) or not os.path.isfile(path):
            # A symlink or directory where a projected document should be is
            # not something this leg created; refuse rather than follow.
            report.refused.append(
                f"{path}: recorded external artifact is not a regular file")
            continue
        if not external_artifacts.verify_owned_path(path, ownership):
            report.refused.append(
                f"{path}: recorded external artifact ownership changed")
            continue
        _remove_entry(path, "external_artifact", report, dry_run=dry_run)
    return True


def _voiceprint_row_plan(store, session_id: str, directory: str):
    digest = hashlib.sha256()
    touched_paths = []
    rows = 0
    touched_speakers = []
    for spk_id in sorted(store._prov):
        langs = store._prov[spk_id]
        speaker_touched = False
        for lang in sorted(langs):
            tags = langs[lang]
            bank = store._banks.get(spk_id, {}).get(lang)
            if bank is None or len(bank) != len(tags):
                raise ValueError("voiceprint bank/provenance length mismatch")
            for index, tag in enumerate(tags):
                if tag != session_id:
                    continue
                vector = bank[index]
                identity = json.dumps(
                    [spk_id, lang, index, str(vector.dtype), list(vector.shape)],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                digest.update(len(identity).to_bytes(8, "big"))
                digest.update(identity)
                raw = vector.tobytes(order="C")
                digest.update(len(raw).to_bytes(8, "big"))
                digest.update(raw)
                rows += 1
                speaker_touched = True
        if speaker_touched:
            touched_speakers.append(spk_id)
            touched_paths.append(os.path.join(directory, f"{spk_id}.npz"))
    metadata = {
        "version": store.meta.get("version"),
        "embedding_model": store.meta.get("embedding_model"),
        "speakers": [
            speaker for speaker in store.meta.get("speakers", [])
            if speaker.get("id") in touched_speakers
        ],
    }
    encoded_metadata = json.dumps(
        metadata,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest.update(len(encoded_metadata).to_bytes(8, "big"))
    digest.update(encoded_metadata)
    registry_path = os.path.join(directory, "registry.json")
    if rows and os.path.isfile(registry_path):
        touched_paths.append(registry_path)
    digest.update(rows.to_bytes(8, "big"))
    return rows, touched_paths, digest.hexdigest()


def _purge_voiceprints(session_id: str, roots: PurgeRoots,
                       report: PurgeReport, *, dry_run: bool) -> None:
    """Unwind this meeting's contribution to the speaker voiceprint bank.

    ADR-010, approved 2026-08-06 (choice 1). Until now a purge deleted a
    meeting's audio and transcript while the biometric vectors that audio
    TAUGHT survived it -- so a deleted meeting kept contributing to a
    colleague's voiceprint, with no way to unwind just that contribution.
    `registry.forget_session` drops the rows this session tagged; the centroid
    is derived from the bank on every read, so dropping rows IS the recompute.

    Reported as `voiceprint` with a row count rather than file paths, because
    what is removed is rows inside a shared per-speaker .npz, not files
    belonging to this session. A speaker left with no rows in any language is
    deleted outright -- a named husk in a biometric store with no biometric
    data left to justify the name is worse than nothing.
    """
    directory = roots.speakers
    if not directory or not os.path.isdir(directory):
        return
    try:
        from registry import SpeakerRegistry, registry_transaction
    except ImportError:                          # pragma: no cover - defensive
        return

    def inspect_and_apply():
        store = SpeakerRegistry(directory=directory).load(strict=True)
        rows, touched_paths, row_digest = _voiceprint_row_plan(
            store, session_id, directory
        )
        report._row_plan_digests["voiceprints"] = row_digest
        if dry_run:
            # Count without mutating, and record the SAME artifact rows the
            # real purge would: a dry run whose enumeration differs from the
            # purge it previews makes the confirmation dialog a lie, which is
            # the one thing this report exists to prevent.
            try:
                report._path_plan_identities[directory] = (
                    _entry_plan_identity(directory, directory=True)
                )
                for path in touched_paths:
                    report._path_plan_identities[path] = _entry_plan_identity(
                        path, directory=False
                    )
            except OSError as error:
                report.errors.append(
                    f"{directory}: voiceprint identity snapshot failed: {error}"
                )
                return
            for path in touched_paths:
                report._record("voiceprint", path)
            if rows:
                report.rows_removed["voiceprints"] = rows
                report.notes.append(
                    f"{rows} voiceprint row(s) contributed by this meeting")
            return
        if report._approved_paths is not None and any(
            path not in report._approved_paths for path in touched_paths
        ):
            report.refused.append(
                "voiceprint banks changed after purge approval"
            )
            return
        if not _approved_rows_match(
            report, {"voiceprints": rows}
        ):
            return
        if not _approved_row_plan_matches(
            report, "voiceprints", row_digest
        ):
            return
        result = store.forget_session(session_id)
        if result["rows_removed"] or result["speakers_deleted"]:
            store.save_speakers(result["speakers_touched"])
            verified = SpeakerRegistry(directory=directory).load(strict=True)
            residual_rows = sum(
                sum(1 for tag in tags if tag == session_id)
                for langs in verified._prov.values()
                for tags in langs.values()
            )
            residual_banks = [
                spk_id for spk_id in result["speakers_deleted"]
                if os.path.exists(os.path.join(directory, f"{spk_id}.npz"))
            ]
            if residual_rows or residual_banks:
                report.residual.append(
                    "voiceprint contribution survived targeted registry save"
                )
                return
            # Record the per-speaker banks that were rewritten, the same way
            # the search catalog records its .db: the FILE survives (it holds
            # other people's voiceprints) but it was touched, and a report
            # that named no artifact class here would under-describe what a
            # purge did to biometric data.
            for path in touched_paths:
                report._record("voiceprint", path)
            report.rows_removed["voiceprints"] = result["rows_removed"]
            report.notes.append(
                f"{result['rows_removed']} voiceprint row(s) removed; "
                f"{len(result['speakers_deleted'])} speaker(s) left empty and "
                f"deleted")

    try:
        if dry_run:
            inspect_and_apply()
        else:
            # Every production registry writer uses this stable sibling lock
            # across load/modify/save. The approved row+metadata snapshot is
            # therefore checked and applied as one cross-process transaction.
            with registry_transaction(directory):
                inspect_and_apply()
    except Exception as error:                   # pragma: no cover - defensive
        # Never raise: a purge that already deleted the meeting must report a
        # voiceprint failure, not abort half-done.
        report.errors.append(f"{directory}: voiceprint purge failed: {error}")


def _purge_learning_markers(session_id: str, roots: PurgeRoots,
                            report: PurgeReport, *, dry_run: bool) -> None:
    """Remove the self-learning queue markers naming this session.

    Matches `<id>` and `<id>.*` rather than only `<id>.pending`, because the
    marker's whole purpose is to name a meeting for later processing: a marker
    the nightly job has renamed still names a meeting the user deleted, and
    still points a background job at a folder that no longer exists.
    """
    queue = roots.learning_queue
    if not queue or not os.path.isdir(queue):
        return
    try:
        matches = []
        with os.scandir(queue) as entries:
            for entry in entries:
                report._visit()
                name = entry.name
                if name == session_id or name.startswith(session_id + "."):
                    matches.append((entry.path, entry.is_dir(follow_symlinks=False)))
    except OSError as error:
        report.errors.append(f"{queue}: {error}")
        return
    for path, is_directory in matches:
        if not _within(path, queue):             # pragma: no cover - defensive
            report.refused.append(
                f"{path}: resolves outside the learning queue root")
            continue
        _remove_entry(
            path,
            "learning_queue",
            report,
            dry_run=dry_run,
            directory=is_directory,
        )


def _purge_export_root(session_id: str, roots: PurgeRoots,
                       report: PurgeReport, *, dry_run: bool) -> None:
    """Remove this session's artifacts from a tracked external export root.

    Exports written *inside* the session folder are already covered by the tree
    walk. This leg is for MX.003c's tracked destination: a `<exports>/<id>/`
    directory, or top-level `<id>.*` files (`<id>.md`, `<id>.pdf`).
    """
    exports = roots.exports
    if not exports or not os.path.isdir(exports):
        return
    directory = os.path.join(exports, session_id)
    if os.path.lexists(directory):
        # Everything under an export destination is reported as `export_root`,
        # not as whatever `classify()` makes of the filename: a copy of the
        # transcript sitting in an export folder is an export, and the report
        # should say where the bytes were, not what they were named.
        _purge_session_tree(directory, exports, report, dry_run=dry_run,
                            top_class="export_root", force_class="export_root")
    try:
        matches = []
        with os.scandir(exports) as entries:
            for entry in entries:
                report._visit()
                if entry.name.startswith(session_id + "."):
                    matches.append(entry.path)
    except OSError as error:                     # pragma: no cover - defensive
        report.errors.append(f"{exports}: {error}")
        return
    for path in matches:
        if not _within(path, exports):           # pragma: no cover - defensive
            report.refused.append(
                f"{path}: resolves outside the declared export root")
            continue
        _remove_entry(path, "export_root", report, dry_run=dry_run)


def _search_index_row_plan(connection, session_id: str):
    digest = hashlib.sha256()
    digest_budget = {"rows": 0, "bytes": 0}
    preflight_budget = {"rows": 0, "bytes": 0}
    owns_snapshot = not connection.in_transaction
    _install_sql_step_bound(connection)
    try:
        if owns_snapshot:
            connection.execute("BEGIN")
        document_count = _check_sql_row_preflight(
            connection.execute(
                "SELECT COUNT(*), MAX(length(CAST(doc_id AS BLOB))), "
                "MAX(length(CAST(session_id AS BLOB))), "
                "MAX(length(CAST(project_id AS BLOB))), "
                "MAX(length(CAST(source_digest AS BLOB))), "
                "MAX(length(CAST(indexed_at AS BLOB))), "
                "CAST(total(coalesce(length(CAST(doc_id AS BLOB)), 0) + "
                "coalesce(length(CAST(session_id AS BLOB)), 0) + "
                "coalesce(length(CAST(project_id AS BLOB)), 0) + "
                "coalesce(length(CAST(source_digest AS BLOB)), 0) + "
                "coalesce(length(CAST(indexed_at AS BLOB)), 0)) "
                "AS INTEGER) FROM documents WHERE session_id = ?",
                (session_id,),
            ).fetchone(),
            preflight_budget,
            fixed_bytes_per_row=8,
        )
        posting_count = _check_sql_row_preflight(
            connection.execute(
                "SELECT COUNT(*), MAX(length(CAST(p.token AS BLOB))), "
                "MAX(length(CAST(p.doc_id AS BLOB))), "
                "CAST(total(coalesce(length(CAST(p.token AS BLOB)), 0) + "
                "coalesce(length(CAST(p.doc_id AS BLOB)), 0)) AS INTEGER) "
                "FROM postings AS p JOIN documents AS d ON d.doc_id = p.doc_id "
                "WHERE d.session_id = ?",
                (session_id,),
            ).fetchone(),
            preflight_budget,
        )
        documents = _update_row_digest(
            digest,
            "documents",
            connection.execute(
                "SELECT doc_id, session_id, project_id, source_digest, indexed_at "
                "FROM documents WHERE session_id = ? ORDER BY doc_id LIMIT ?",
                (session_id, document_count + 1),
            ),
            budget=digest_budget,
        )
        postings = _update_row_digest(
            digest,
            "postings",
            connection.execute(
                "SELECT p.token, p.doc_id FROM postings AS p "
                "JOIN documents AS d ON d.doc_id = p.doc_id "
                "WHERE d.session_id = ? ORDER BY p.doc_id, p.token LIMIT ?",
                (session_id, posting_count + 1),
            ),
            budget=digest_budget,
        )
        return {"documents": documents, "postings": postings}, digest.hexdigest()
    finally:
        connection.set_progress_handler(None, 0)
        if owns_snapshot and connection.in_transaction:
            connection.execute("ROLLBACK")


def _search_index_counts(path: str, session_id: str) -> dict[str, int]:
    """How many catalog rows still name this session. Read-only.

    Opened through a percent-encoded `file:` URI in `mode=ro`, because the
    production catalog lives under "Application Support" — a path with a space
    in it, which a hand-built `file:{path}` URI would mangle.

    Read-only, and therefore safe in a dry run, with one honest caveat: any
    read of a WAL-mode SQLite database materialises its `-wal`/`-shm`
    sidecars, so a dry run can leave those two files behind. They hold no
    meeting content, every ordinary search creates them anyway, and the
    alternative (`immutable=1`, which skips the `-wal`) would let a preview
    UNDER-report rows that were only just committed — a worse failure for a
    privacy-facing count than a stray zero-content sidecar.
    """
    if not _shared_store_present(path):
        return {"documents": 0, "postings": 0}
    uri = _Path(os.path.abspath(path)).as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        counts, _ = _search_index_row_plan(connection, session_id)
    finally:
        connection.close()
    return counts


def _purge_search_index(session_id: str, roots: PurgeRoots,
                        report: PurgeReport, *, dry_run: bool,
                        search_index: object | None) -> None:
    """Drop this session's rows from the search catalog.

    Two paths, and the fallback is the load-bearing one. If the caller already
    has an open `SearchIndex`, use it — `SearchIndex.delete_session` owns the
    DELETE / checkpoint / VACUUM / checkpoint sequence and reimplementing it
    would let the two drift.

    But opening a `SearchIndex` requires the platform key wrapper (MX.003a),
    and a user's delete must not depend on key custody being available: "we
    could not delete your meeting because the Keychain is locked" is not an
    acceptable answer, and the rows in question are identifiers stored in the
    CLEAR (see `search_index.py`'s at-rest note), so no key is needed to
    remove them. Hence the direct-SQL fallback, which performs the same four
    steps for the same reasons: DELETE frees the pages (`secure_delete=ON`
    zeroes them), the first checkpoint empties the `-wal` where the pre-delete
    rows still live, VACUUM rewrites the main file so nothing survives in the
    freelist, and the second checkpoint empties the `-wal` again because
    VACUUM's own writes went through it.
    """
    path = roots.search_index_path
    if not path:
        return
    try:
        if not _shared_store_present(path):
            return
    except SharedStorePlanError as error:
        report.errors.append(f"{path}: search catalog unreadable: {error}")
        return
    try:
        uri = _Path(os.path.abspath(path)).as_uri() + "?mode=ro"
        snapshot = sqlite3.connect(uri, uri=True)
        try:
            before, row_digest = _search_index_row_plan(snapshot, session_id)
        finally:
            snapshot.close()
    except (sqlite3.Error, SharedStorePlanError) as error:
        report.errors.append(f"{path}: search catalog unreadable: {error}")
        return
    report._row_plan_digests["search_index"] = row_digest
    # update(), never assignment: `rows_removed` is shared with the other
    # row-shaped legs (ADR-010's voiceprint counts run before this one), and
    # rebinding the dict silently dropped whatever they had recorded.
    report.rows_removed.update(before)
    if not any(before.values()):
        return
    # The catalog FILE is not removed — it is one per install and holds other
    # sessions. It is recorded so the report names the artifact class that was
    # touched; `rows_removed` carries what actually went.
    report._record("search_index", path)
    if dry_run:
        return
    if path not in (report._approved_paths or {path}):
        report.refused.append("search catalog changed after purge approval")
        return
    if not _approved_rows_match(report, before):
        return

    if search_index is not None and hasattr(search_index, "delete_session"):
        if report._approved_row_plan_digests is not None:
            report.refused.append(
                "approved search cleanup requires transactional catalog authority"
            )
            return
        try:
            search_index.delete_session(session_id)
        except Exception as error:               # noqa: BLE001 - reported, not raised
            report.errors.append(f"{path}: search catalog purge failed: {error}")
        return

    try:
        connection = sqlite3.connect(path, isolation_level=None)
    except sqlite3.Error as error:               # pragma: no cover - defensive
        report.errors.append(f"{path}: {error}")
        return
    try:
        connection.execute("PRAGMA secure_delete=ON")
        connection.execute("BEGIN IMMEDIATE")
        try:
            locked_before, locked_digest = _search_index_row_plan(
                connection, session_id
            )
            if locked_before != before:
                report.refused.append(
                    "shared-store row identities changed after approval"
                )
                connection.execute("ROLLBACK")
                return
            if not _approved_row_plan_matches(
                report, "search_index", locked_digest
            ):
                connection.execute("ROLLBACK")
                return
            connection.execute(
                "DELETE FROM postings WHERE doc_id IN "
                "(SELECT doc_id FROM documents WHERE session_id = ?)",
                (session_id,))
            connection.execute("DELETE FROM documents WHERE session_id = ?",
                               (session_id,))
            connection.execute("COMMIT")
        except sqlite3.Error:
            connection.execute("ROLLBACK")
            raise
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        connection.execute("VACUUM")
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except (sqlite3.Error, SharedStorePlanError) as error:
        report.errors.append(f"{path}: search catalog purge failed: {error}")
    finally:
        connection.close()


def _meeting_memory_row_plan(connection, session_id: str):
    digest = hashlib.sha256()
    digest_budget = {"rows": 0, "bytes": 0}
    preflight_budget = {"rows": 0, "bytes": 0}
    owns_snapshot = not connection.in_transaction
    _install_sql_step_bound(connection)
    try:
        if owns_snapshot:
            connection.execute("BEGIN")
        discussion_columns = {
            str(row[1])
            for row in connection.execute(
                "PRAGMA table_info(discussion_items)"
            ).fetchall()
        }
        base_columns = [
            "id", "session_id", "program", "meeting_date", "kind", "who",
            "headline", "text", "source", "created_at",
        ]
        if not set(base_columns).issubset(discussion_columns):
            raise SharedStorePlanError(
                "meeting-memory discussion schema is incomplete")
        lineage_columns = [
            "generation_id", "source_sha256", "source_line_ids_json",
        ]
        lineage_present = [name in discussion_columns for name in lineage_columns]
        if any(lineage_present) and not all(lineage_present):
            raise SharedStorePlanError(
                "meeting-memory lineage schema is partial")
        selected_columns = base_columns + (
            lineage_columns if all(lineage_present) else [])

        max_terms = ", ".join(
            f"MAX(length(CAST({_quoted_sql_identifier(name)} AS BLOB)))"
            for name in selected_columns[1:]
        )
        byte_terms = " + ".join(
            f"coalesce(length(CAST({_quoted_sql_identifier(name)} AS BLOB)), 0)"
            for name in selected_columns[1:]
        )
        count = _check_sql_row_preflight(
            connection.execute(
                f"SELECT COUNT(*), {max_terms}, "
                f"CAST(total({byte_terms}) AS INTEGER) "
                "FROM discussion_items WHERE session_id = ?",
                (session_id,),
            ).fetchone(),
            preflight_budget,
            fixed_bytes_per_row=8,
        )
        hashed_count = _update_row_digest(
            digest,
            "discussion_items",
            connection.execute(
                f"SELECT {', '.join(map(_quoted_sql_identifier, selected_columns))} "
                "FROM discussion_items "
                "WHERE session_id = ? ORDER BY id LIMIT ?",
                (session_id, count + 1),
            ),
            budget=digest_budget,
        )
        receipt_table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='generation_receipts'"
        ).fetchone() is not None
        receipt_count = 0
        if receipt_table:
            receipt_columns = [
                "session_id", "generation_id", "source_kind", "source_sha256",
                "model_sha256", "prompt_sha256", "policy_sha256", "row_count",
                "rows_sha256", "committed_at",
            ]
            actual_receipt_columns = {
                str(row[1])
                for row in connection.execute(
                    "PRAGMA table_info(generation_receipts)"
                ).fetchall()
            }
            if not set(receipt_columns).issubset(actual_receipt_columns):
                raise SharedStorePlanError(
                    "meeting-memory receipt schema is incomplete")
            receipt_max_terms = ", ".join(
                f"MAX(length(CAST({_quoted_sql_identifier(name)} AS BLOB)))"
                for name in receipt_columns
            )
            receipt_byte_terms = " + ".join(
                f"coalesce(length(CAST({_quoted_sql_identifier(name)} AS BLOB)), 0)"
                for name in receipt_columns
            )
            receipt_preflight = _check_sql_row_preflight(
                connection.execute(
                    f"SELECT COUNT(*), {receipt_max_terms}, "
                    f"CAST(total({receipt_byte_terms}) AS INTEGER) "
                    "FROM generation_receipts WHERE session_id = ?",
                    (session_id,),
                ).fetchone(),
                preflight_budget,
                fixed_bytes_per_row=8,
            )
            receipt_count = _update_row_digest(
                digest,
                "generation_receipts",
                connection.execute(
                    f"SELECT {', '.join(map(_quoted_sql_identifier, receipt_columns))} "
                    "FROM generation_receipts WHERE session_id = ? "
                    "ORDER BY session_id LIMIT ?",
                    (session_id, receipt_preflight + 1),
                ),
                budget=digest_budget,
            )
        else:
            digest.update(b"generation_receipts\0absent\0")
        return hashed_count + receipt_count, digest.hexdigest()
    finally:
        connection.set_progress_handler(None, 0)
        if owns_snapshot and connection.in_transaction:
            connection.execute("ROLLBACK")


def _meeting_memory_store_present(path: str) -> bool:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError as error:
        raise SharedStorePlanError(
            f"meeting-memory path cannot be inspected: {error}") from error
    if (not _stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or (hasattr(os, "geteuid") and info.st_uid != os.geteuid())):
        raise SharedStorePlanError(
            "meeting-memory path is not a private single-link regular file")
    return True


def _meeting_memory_stat_identity(info: os.stat_result) -> tuple[int, ...]:
    return (
        int(info.st_dev), int(info.st_ino), int(info.st_mode),
        int(info.st_nlink), int(getattr(info, "st_uid", 0)),
    )


def _meeting_memory_store_identity(path: str) -> tuple[int, ...]:
    if not _meeting_memory_store_present(path):
        raise FileNotFoundError(path)
    flags = (
        os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        current = os.lstat(path)
        if (_meeting_memory_stat_identity(opened)
                != _meeting_memory_stat_identity(current)):
            raise SharedStorePlanError(
                "meeting-memory catalog changed while reading identity")
        return _meeting_memory_stat_identity(opened)
    finally:
        os.close(descriptor)


def _connect_meeting_memory_store(path: str, *, read_only: bool):
    """Open a catalog only while a no-follow descriptor anchors its inode."""
    flags = os.O_RDONLY if read_only else os.O_RDWR
    flags |= (
        getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        current = os.lstat(path)
        if (not _stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                or (hasattr(os, "geteuid") and opened.st_uid != os.geteuid())
                or (opened.st_dev, opened.st_ino, opened.st_mode,
                    opened.st_nlink, opened.st_uid)
                != (current.st_dev, current.st_ino, current.st_mode,
                    current.st_nlink, current.st_uid)):
            raise SharedStorePlanError(
                "meeting-memory catalog changed while acquiring authority")
        identity = _meeting_memory_stat_identity(opened)
        uri = _Path(os.path.abspath(path)).as_uri()
        uri += ("?mode=ro&nofollow=1" if read_only
                else "?mode=rw&nofollow=1")
        connection = sqlite3.connect(
            uri, uri=True, timeout=2.0, isolation_level=None)
        after = os.lstat(path)
        if (after.st_dev != opened.st_dev or after.st_ino != opened.st_ino
                or not _stat.S_ISREG(after.st_mode)):
            connection.close()
            raise SharedStorePlanError(
                "meeting-memory catalog changed while opening SQLite")
        return connection, descriptor, identity
    except BaseException:
        os.close(descriptor)
        raise


def _meeting_memory_count(path: str, session_id: str) -> int:
    """How many meeting-memory rows still name this session. Read-only.

    Same read-only `file:` URI approach as `_search_index_counts`, and the
    same duplication of the store's own schema (`discussion_items`,
    `session_id`) rather than importing a query helper for it — this is a
    plain COUNT a dry run can run without ever opening the module that owns
    the schema. The same honest caveat applies too: a WAL-mode read can
    materialise `-wal`/`-shm` sidecars, which hold no meeting content and are
    recreated by every ordinary query.
    """
    if not _meeting_memory_store_present(path):
        return 0
    connection, descriptor, _identity = _connect_meeting_memory_store(
        path, read_only=True)
    try:
        count, _ = _meeting_memory_row_plan(connection, session_id)
        return count
    finally:
        connection.close()
        os.close(descriptor)


def _meeting_memory_catalog_paths(
    roots: PurgeRoots, report: PurgeReport,
) -> tuple[str, ...] | None:
    """Resolve every durable catalog location that may contain this session."""
    import meeting_memory
    from startup_context import get_startup_context

    registry = meeting_memory.catalog_registry_path()
    if get_startup_context().meeting_memory_path and not os.path.lexists(registry):
        report.errors.append(
            "meeting-memory custom catalog history is unregistered; "
            "purge cannot prove that an earlier override contains no plaintext"
        )
        return None
    try:
        registered = meeting_memory.registered_catalog_paths()
    except meeting_memory.MeetingMemoryError as error:
        report.errors.append(
            f"{registry}: meeting-memory catalog registry unreadable: {error}"
        )
        return None
    values = set(registered)
    if roots.meeting_memory_path:
        values.add(os.path.abspath(roots.meeting_memory_path))
    return tuple(sorted(values))


def _purge_meeting_memory(session_id: str, roots: PurgeRoots,
                          report: PurgeReport, *, dry_run: bool) -> None:
    """Drop this session's rows from the meeting-memory catalog.

    `meeting_memory.py` stores READABLE meeting text on purpose (see that
    module's own docstring, and the bullet on it near the top of this file),
    so this leg exists to make the purge promise true for it, not as an
    optional nicety. Counting is done here, directly against the file, so a
    dry run can report without ever calling into `meeting_memory` (and
    without the import weight that module carries — see `from_env`'s own
    comment on this); the actual delete is NOT reimplemented here, though —
    The v2 discussion rows and their generation receipt are planned and
    deleted in the same IMMEDIATE transaction. Secure-delete plus a WAL
    truncate removes freed plaintext without a whole-database VACUUM that
    would rewrite and exclusively lock unrelated sessions.
    """
    paths = _meeting_memory_catalog_paths(roots, report)
    if paths is None:
        return
    plans: list[tuple[str, int, str, tuple]] = []
    combined = hashlib.sha256()
    catalog_present = False
    for path in paths:
        try:
            if not _meeting_memory_store_present(path):
                continue
            catalog_present = True
            snapshot, descriptor, identity = _connect_meeting_memory_store(
                path, read_only=True)
            try:
                count, row_digest = _meeting_memory_row_plan(snapshot, session_id)
            finally:
                snapshot.close()
                os.close(descriptor)
            if _meeting_memory_store_identity(path) != identity:
                raise SharedStorePlanError(
                    "meeting-memory catalog changed during bounded snapshot")
        except (OSError, sqlite3.Error, SharedStorePlanError) as error:
            report.errors.append(
                f"{path}: meeting-memory catalog unreadable: {error}")
            return
        report._path_plan_identities[path] = identity
        if report._approved_path_plan_identities is not None:
            approved_identity = report._approved_path_plan_identities.get(path)
            if approved_identity != identity:
                report.refused.append(
                    "meeting-memory catalog identity changed after purge approval"
                )
                return
        if count:
            plans.append((path, count, row_digest, identity))
            combined.update(path.encode("utf-8") + b"\0")
            combined.update(count.to_bytes(8, "big") + row_digest.encode("ascii"))
    if not catalog_present:
        return
    before = sum(count for _path, count, _digest, _identity in plans)
    if not before:
        return
    report._row_plan_digests["meeting_memory"] = combined.hexdigest()
    report.rows_removed["meeting_memory"] = before
    # The catalog FILE is not removed — like search_index_path, it is one per
    # install and holds other sessions' rows too. Recorded so the report
    # names the artifact class that was touched; `rows_removed` carries what
    # actually went.
    for path, _count, _digest, _identity in plans:
        report._record("meeting_memory", path)
    if dry_run:
        return
    planned_paths = {path for path, _count, _digest, _identity in plans}
    if not planned_paths.issubset(report._approved_paths or planned_paths):
        report.refused.append("meeting-memory catalog changed after purge approval")
        return
    if not _approved_rows_match(report, {"meeting_memory": before}):
        return
    if not _approved_row_plan_matches(
        report, "meeting_memory", combined.hexdigest()
    ):
        return
    for path, path_before, path_digest, path_identity in plans:
        connection = None
        descriptor = None
        try:
            connection, descriptor, locked_identity = (
                _connect_meeting_memory_store(path, read_only=False)
            )
            if locked_identity != path_identity:
                report.refused.append(
                    "meeting-memory catalog identity changed before deletion"
                )
                return
            connection.execute("PRAGMA secure_delete=ON")
            connection.execute("BEGIN IMMEDIATE")
            try:
                if _meeting_memory_store_identity(path) != path_identity:
                    report.refused.append(
                        "meeting-memory catalog identity changed while locking"
                    )
                    connection.execute("ROLLBACK")
                    return
                locked_before, locked_digest = _meeting_memory_row_plan(
                    connection, session_id
                )
                if locked_before != path_before or locked_digest != path_digest:
                    report.refused.append(
                        "shared-store row identities changed after approval"
                    )
                    connection.execute("ROLLBACK")
                    return
                connection.execute(
                    "DELETE FROM discussion_items WHERE session_id = ?",
                    (session_id,),
                )
                has_receipts = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' "
                    "AND name='generation_receipts'"
                ).fetchone() is not None
                if has_receipts:
                    connection.execute(
                        "DELETE FROM generation_receipts WHERE session_id = ?",
                        (session_id,),
                    )
                remaining, _remaining_digest = _meeting_memory_row_plan(
                    connection, session_id
                )
                if remaining:
                    raise SharedStorePlanError(
                        "meeting-memory rows remained after transactional delete")
                connection.execute("COMMIT")
            except (sqlite3.Error, SharedStorePlanError):
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except Exception as error:               # noqa: BLE001 - reported, not raised
            report.errors.append(f"{path}: meeting-memory purge failed: {error}")
            return
        finally:
            if connection is not None:
                connection.close()
            if descriptor is not None:
                os.close(descriptor)


def _purge_term_candidates(session_id: str, roots: PurgeRoots,
                           report: PurgeReport, *, dry_run: bool) -> None:
    """Remove this session's contribution to the self-learning term-review
    queue (`term_candidates.local.json`).

    Wave A item 2: WP-G2/WP-G3 (MALBIT_TERM_LEARN) persists up to
    MAX_SAMPLES raw 160-char transcript sample lines per candidate (see
    term_variants.py's own `_sample_for`) -- without this leg those quoted
    lines outlived a purged meeting. The mutation itself is NOT
    reimplemented here: `term_variants.purge_session_candidates` owns the
    store's schema stamping and atomic write, the same division
    `meeting_memory.delete_session` gets for its own store immediately
    above.
    """
    path = roots.term_candidates_path
    if not path:
        return
    # 2026-08-21 (red-team finding, confirmed real, independently
    # reproduced): term_variants._load_store (which both
    # count_session_candidates and purge_session_candidates call through)
    # deliberately fails OPEN on a malformed file -- returns a fresh empty
    # store rather than raising, a reasonable contract for a soft mining
    # cache. That made this except clause dead code: a corrupted store read
    # as "0 candidates", so the purge silently reported full success while
    # the file's actual bytes (including this session's raw quoted
    # transcript samples) were left completely untouched on disk. Parse the
    # file directly here, BEFORE trusting count_session_candidates, so a
    # genuine parse failure is reported rather than swallowed -- matching
    # _purge_meeting_memory's behavior for its own corrupted-store case
    # immediately above.
    import term_variants
    try:
        touched, row_digest = term_variants.session_candidates_plan_strict(
            session_id, store_path=path
        )
    except FileNotFoundError:
        return
    except (OSError, ValueError) as error:
        report.errors.append(f"{path}: term candidates unreadable: {error}")
        return
    report._row_plan_digests["term_candidates"] = row_digest
    report.rows_removed["term_candidates"] = touched
    if not touched:
        return
    # The store FILE is not removed — like search_index_path/
    # meeting_memory_path, it is one per install and holds other sessions'
    # candidates too.
    if dry_run:
        try:
            if not _shared_store_present(path):
                raise OSError("term-candidate store disappeared")
            report._path_plan_identities[path] = _entry_plan_identity(
                path, directory=False
            )
        except (OSError, SharedStorePlanError) as error:
            report.errors.append(
                f"{path}: term candidates identity snapshot failed: {error}"
            )
            return
    report._record("term_candidates", path)
    if dry_run:
        return
    if path not in (report._approved_paths or {path}):
        report.refused.append("term-candidate store changed after purge approval")
        return
    if not _approved_rows_match(report, {"term_candidates": touched}):
        return
    if not _approved_row_plan_matches(
        report, "term_candidates", row_digest
    ):
        return

    try:
        result = term_variants.purge_session_candidates(
            session_id,
            store_path=path,
            expected_plan_digest=row_digest,
        )
        if result.get("touched") != touched:
            report.refused.append(
                "shared-store row identities changed after approval"
            )
    except Exception as error:                   # noqa: BLE001 - reported, not raised
        report.errors.append(f"{path}: term candidates purge failed: {error}")


# --------------------------------------------------------------------------
# The entry point.
# --------------------------------------------------------------------------

def _privacy_control_stores_complete(
    session_id: str, roots: PurgeRoots, report: PurgeReport
) -> bool:
    """Validate shared privacy stores before any session artifact is removed."""
    error_count = len(report.errors)
    try:
        from correction_learning import require_personal_translation_retained

        for root in roots.session_roots():
            require_personal_translation_retained(
                os.path.join(root, session_id), durable=not report.dry_run,
                max_bytes=SHARED_ROW_PLAN_MAX_BYTES,
                max_rows=SHARED_ROW_PLAN_MAX_ROWS, max_value_bytes=SHARED_ROW_PLAN_MAX_VALUE_BYTES,
            )
    except (OSError, ValueError) as error:
        report.errors.append(f"personal correction retention preflight failed: {error}")
    directory = roots.speakers
    if directory and os.path.isdir(directory):
        try:
            from registry import SpeakerRegistry

            store = SpeakerRegistry(directory=directory).load(strict=True)
            _voiceprint_row_plan(store, session_id, directory)
        except Exception as error:  # noqa: BLE001 - refusal is reported
            report.errors.append(
                f"{directory}: voiceprint preflight failed: {error}"
            )

    path = roots.term_candidates_path
    if path:
        try:
            import term_variants

            term_variants.session_candidates_plan_strict(
                session_id, store_path=path
            )
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as error:
            report.errors.append(
                f"{path}: term-candidate preflight failed: {error}"
            )
    index_path = roots.search_index_path
    if index_path:
        try:
            if _shared_store_present(index_path):
                _search_index_counts(index_path, session_id)
        except (sqlite3.Error, SharedStorePlanError) as error:
            report.errors.append(
                f"{index_path}: search-catalog preflight failed: {error}"
            )
    memory_paths = _meeting_memory_catalog_paths(roots, report)
    if memory_paths is not None:
        for memory_path in memory_paths:
            try:
                if _meeting_memory_store_present(memory_path):
                    _meeting_memory_count(memory_path, session_id)
            except (sqlite3.Error, SharedStorePlanError) as error:
                report.errors.append(
                    f"{memory_path}: meeting-memory preflight failed: {error}"
                )
    return len(report.errors) == error_count

def purge_session(
    session_id: str,
    roots: PurgeRoots,
    *,
    dry_run: bool = False,
    search_index: object | None = None,
    approved_plan: PurgeReport | None = None,
    purge_lease: session_lifecycle.PurgeLease | None = None,
    scheduler_already_purged: bool = False,
    shared_batch_already_purged: bool = False,
) -> PurgeReport:
    """Coordinate producers before delegating to the exact purge engine."""
    if dry_run:
        return _purge_session_impl(
            session_id,
            roots,
            dry_run=True,
            search_index=search_index,
            approved_plan=approved_plan,
            scheduler_already_purged=scheduler_already_purged,
            shared_batch_already_purged=shared_batch_already_purged,
        )
    # Preserve the engine's established PurgeRefused boundary for malformed
    # or live identities before lifecycle hashing/lock-file construction.
    if (
        not valid_session_id(session_id)
        or not isinstance(roots, PurgeRoots)
        or (
            roots.active_session_id
            and session_id == roots.active_session_id
        )
    ):
        return _purge_session_impl(
            session_id,
            roots,
            dry_run=False,
            search_index=search_index,
            approved_plan=approved_plan,
            scheduler_already_purged=scheduler_already_purged,
            shared_batch_already_purged=shared_batch_already_purged,
        )
    if purge_lease is not None:
        session_lifecycle.require_purge_lease(purge_lease, session_id)
        return _purge_session_impl(
            session_id,
            roots,
            dry_run=False,
            search_index=search_index,
            approved_plan=approved_plan,
            scheduler_already_purged=scheduler_already_purged,
            shared_batch_already_purged=shared_batch_already_purged,
        )
    try:
        with session_lifecycle.admit_purge(session_id) as owned_lease:
            current = _purge_session_impl(
                session_id,
                roots,
                dry_run=True,
                search_index=search_index,
            )
            if not current.ok:
                # The legacy direct API returns a checked failure report. Run
                # the established fail-closed engine under the producer fence
                # without publishing a tombstone; protocol applies never take
                # this path because an incomplete preview cannot mint consent.
                return _purge_session_impl(
                    session_id,
                    roots,
                    dry_run=False,
                    search_index=search_index,
                )
            if (
                approved_plan is not None
                and purge_report_plan_digest(current)
                != purge_report_plan_digest(approved_plan)
            ):
                current.dry_run = False
                changed_paths = sorted(
                    set(current.paths).symmetric_difference(
                        approved_plan.paths
                    )
                )
                for path in changed_paths:
                    current.refused.append(
                        f"{path}: approved artifact identity changed after preview"
                    )
                current.refused.append(
                    "approved artifact identity changed after preview; "
                    "review it again before deleting"
                )
                return current
            owned_lease.commit()
            return _purge_session_impl(
                session_id,
                roots,
                dry_run=False,
                search_index=search_index,
                approved_plan=current,
                scheduler_already_purged=scheduler_already_purged,
                shared_batch_already_purged=shared_batch_already_purged,
            )
    except session_lifecycle.SessionWorkBusy as error:
        raise PurgeRefused(
            "session artifact work is still active; retry deletion"
        ) from error


def _purge_session_impl(
    session_id: str,
    roots: PurgeRoots,
    *,
    dry_run: bool = False,
    search_index: object | None = None,
    approved_plan: PurgeReport | None = None,
    scheduler_already_purged: bool = False,
    shared_batch_already_purged: bool = False,
) -> PurgeReport:
    """Remove every artifact class belonging to one session.

    Raises `PurgeRefused` for a request that must not be attempted at all (a
    malformed id, or the session that is recording). Everything else — a path
    that escaped containment, an OS error, a row that survived — is reported in
    the returned `PurgeReport` and leaves `report.ok` False, because a purge
    that half-worked must be visible to the caller rather than raising after it
    has already deleted most of a meeting.

    Idempotent: purging an id with nothing on disk returns an empty, ok report.
    """
    if not valid_session_id(session_id):
        raise PurgeRefused(
            f"not a plain session identifier: {session_id!r} — a purge target "
            f"must be a bare directory name (no separators, no '..')")
    if not isinstance(roots, PurgeRoots):
        raise PurgeRefused(
            "purge_session needs an explicit PurgeRoots: the roots are the "
            "only thing that bounds what may be deleted")
    if roots.active_session_id and session_id == roots.active_session_id:
        raise PurgeRefused(
            f"{session_id} is the active session — stop it before purging, "
            f"or its in-flight audio is lost mid-write")
    if approved_plan is not None and (
        dry_run
        or not isinstance(approved_plan, PurgeReport)
        or approved_plan.session_id != session_id
        or approved_plan.dry_run is not True
        or approved_plan.ok is not True
    ):
        raise PurgeRefused("approved purge plan is invalid or incomplete")

    report = PurgeReport(session_id=session_id, dry_run=dry_run)
    if approved_plan is not None:
        report._approved_paths = frozenset(approved_plan.paths)
        report._approved_rows = dict(approved_plan.rows_removed)
        report._approved_row_plan_digests = dict(
            approved_plan._row_plan_digests
        )
        report._approved_path_plan_identities = dict(
            approved_plan._path_plan_identities
        )
        report._scheduler_plans = dict(approved_plan._scheduler_plans)
        if scheduler_already_purged:
            scheduler_paths = approved_plan.removed.get("scheduler_state", ())
            for path in scheduler_paths:
                report._record("scheduler_state", path)
            for key, value in approved_plan.rows_removed.items():
                if key.startswith("scheduler_"):
                    report.rows_removed[key] = value
        if shared_batch_already_purged:
            for artifact_class in ("voiceprint", "term_candidates"):
                for path in approved_plan.removed.get(artifact_class, ()):
                    report._record(artifact_class, path)
            for key in ("voiceprints", "term_candidates"):
                if key in approved_plan.rows_removed:
                    report.rows_removed[key] = approved_plan.rows_removed[key]
    # Every shared privacy store is inspected before ANY removal. In
    # particular this must precede external-manifest processing, because that
    # leg deletes projected documents during an apply.
    if not _privacy_control_stores_complete(session_id, roots, report):
        if not dry_run:
            report.residual = _residual(
                session_id, roots, report.external_paths
            )
        return report
    # Durable scheduler caches carry plaintext source text and replay
    # authority. They participate in the same exact preview/apply digest as
    # every other artifact; a post-preview row insertion is therefore a
    # refusal, never an unreviewed DELETE.
    if (
        not scheduler_already_purged
        and not _purge_scheduler_state(
            session_id, roots, report, dry_run=dry_run
        )
    ):
        if not dry_run:
            report.residual = _residual(
                session_id, roots, report.external_paths
            )
        return report
    # BEFORE the tree walk: the manifest that names the external files lives
    # inside the session directory the walk is about to delete.
    manifest_complete = _purge_external_manifest(
        session_id, roots, report, dry_run=dry_run
    )
    if not manifest_complete:
        if not dry_run:
            report.residual = _residual(
                session_id, roots, report.external_paths
            )
        return report
    # Shared representations must converge before the only retry identity
    # (the session directory) is removed. Another session may legitimately
    # rewrite a shared store after preview; that is a refusal with the target
    # meeting still discoverable, never an orphaned privacy row.
    if not shared_batch_already_purged:
        _purge_voiceprints(session_id, roots, report, dry_run=dry_run)
    _purge_search_index(session_id, roots, report, dry_run=dry_run,
                        search_index=search_index)
    _purge_meeting_memory(session_id, roots, report, dry_run=dry_run)
    if not shared_batch_already_purged:
        _purge_term_candidates(session_id, roots, report, dry_run=dry_run)
    if not dry_run and (report.refused or report.errors):
        report.residual = _residual(session_id, roots, report.external_paths)
        return report
    for root in roots.session_roots():
        _purge_session_tree(os.path.join(root, session_id), root, report,
                            dry_run=dry_run)
    _purge_learning_markers(session_id, roots, report, dry_run=dry_run)
    _purge_export_root(session_id, roots, report, dry_run=dry_run)

    if not dry_run:
        report.residual = _residual(session_id, roots, report.external_paths)
    return report


def _residual(session_id: str, roots: PurgeRoots,
              external_paths: set[str] | None = None) -> list[str]:
    """What is STILL on disk for this session, re-read from the filesystem.

    The report is otherwise a record of what the purge *believes* it did.
    This turns it into a checked claim, in the same spirit as
    `SearchIndex.destroy()` returning its own residuals.
    """
    left: list[str] = []
    visited = 0
    incomplete = False

    def scan_names(root: str):
        nonlocal visited, incomplete
        try:
            with os.scandir(root) as entries:
                for entry in entries:
                    visited += 1
                    if visited > PURGE_PLAN_MAX_PATHS:
                        incomplete = True
                        return
                    yield entry.name
        except OSError:
            incomplete = True
    for root in roots.session_roots():
        path = os.path.join(root, session_id)
        if os.path.lexists(path):
            left.append(path)
    queue = roots.learning_queue
    if queue and os.path.isdir(queue):
        for name in scan_names(queue):
            if name == session_id or name.startswith(session_id + "."):
                left.append(os.path.join(queue, name))
    exports = roots.exports
    if not incomplete and exports and os.path.isdir(exports):
        for name in scan_names(exports):
            if name == session_id or name.startswith(session_id + "."):
                left.append(os.path.join(exports, name))
    for path in sorted(external_paths or ()):
        # The manifest itself is gone with the session directory, which is
        # exactly why the paths were captured during the purge.
        if os.path.lexists(path):
            left.append(path)
    index_path = roots.search_index_path
    if index_path:
        try:
            if (
                _shared_store_present(index_path)
                and any(_search_index_counts(index_path, session_id).values())
            ):
                left.append(index_path)
        except (sqlite3.Error, SharedStorePlanError):
            left.append(index_path)
    try:
        import meeting_memory

        from startup_context import get_startup_context

        registry = meeting_memory.catalog_registry_path()
        if (get_startup_context().meeting_memory_path
                and not os.path.lexists(registry)):
            left.append(registry)
            memory_paths = ()
        else:
            memory_paths = meeting_memory.registered_catalog_paths()
        memory_paths = tuple(sorted({
            *memory_paths,
            *([os.path.abspath(roots.meeting_memory_path)]
              if roots.meeting_memory_path else []),
        }))
    except Exception:  # noqa: BLE001 - unverifiable registry is residual
        left.append(locals().get("registry", "meeting-memory catalog registry"))
        memory_paths = ()
    for memory_path in memory_paths:
        try:
            if (_meeting_memory_store_present(memory_path)
                    and _meeting_memory_count(memory_path, session_id)):
                left.append(memory_path)
        except (sqlite3.Error, SharedStorePlanError):
            left.append(memory_path)
    speakers = roots.speakers
    if speakers and os.path.isdir(speakers):
        try:
            from registry import SpeakerRegistry

            store = SpeakerRegistry(directory=speakers).load(strict=True)
            rows, _, _ = _voiceprint_row_plan(store, session_id, speakers)
            if rows:
                left.append(speakers)
        except Exception:  # noqa: BLE001 - incomplete verification is residual
            left.append(speakers)
    candidates_path = roots.term_candidates_path
    if candidates_path:
        try:
            # Same reasoning as _purge_term_candidates above: parse directly
            # first so a corrupted store is flagged as residual (unverified,
            # so conservatively assumed NOT purged) rather than silently
            # read as "0 candidates" by count_session_candidates's fail-open
            # _load_store.
            import term_variants
            touched, _ = term_variants.session_candidates_plan_strict(
                session_id, store_path=candidates_path
            )
            if touched:
                left.append(candidates_path)
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            left.append(candidates_path)
    if incomplete:
        left.append("residual inventory incomplete: bounded entry limit exceeded")
    return left


# --------------------------------------------------------------------------
# Retention. Deliberately small, and deliberately a no-op by default.
# --------------------------------------------------------------------------

def _session_started_at(session_dir: str) -> float | None:
    """When this session was created, in epoch seconds.

    Prefers the record's own `created_at` over the directory's mtime, because
    mtime moves whenever a post-job (diarization, summary) rewrites a file —
    which would keep restarting the retention clock on a meeting nobody
    touched. Falls back to the directory mtime when the record is missing or
    unreadable (a v3 record may be encrypted; reading it properly needs the
    codec and therefore key custody, and retention must not silently skip a
    session just because the key is not available right now).
    """
    record = os.path.join(session_dir, "session.json")
    try:
        before = os.lstat(record)
        if (
            not _stat.S_ISREG(before.st_mode)
            or before.st_size > SESSION_METADATA_MAX_BYTES
        ):
            return None
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(record, flags)
        try:
            opened = os.fstat(descriptor)
            if (
                opened.st_dev != before.st_dev
                or opened.st_ino != before.st_ino
                or opened.st_mode != before.st_mode
                or opened.st_size != before.st_size
            ):
                return None
            with os.fdopen(descriptor, "rb") as handle:
                descriptor = -1
                payload = handle.read(SESSION_METADATA_MAX_BYTES + 1)
            if len(payload) > SESSION_METADATA_MAX_BYTES:
                return None
            created = json.loads(payload).get("created_at")
        finally:
            if descriptor >= 0:
                os.close(descriptor)
        if isinstance(created, str) and created:
            return _dt.datetime.fromisoformat(created).timestamp()
    except (OSError, RecursionError, UnicodeError, ValueError, AttributeError):
        pass
    try:
        return os.stat(session_dir).st_mtime
    except OSError:                              # pragma: no cover - defensive
        return None


def session_dir_for(session_id: str, roots: PurgeRoots | None = None
                    ) -> str | None:
    """Where this session's directory actually is, or None.

    Every root already knows how to find a session; nothing else did. Added
    for S-1b, where the export gate needs the session's consent record and has
    only an id to go on. Read-only, and it refuses a malformed id for the same
    reason the purge does — the id arrives from a socket.
    """
    if not valid_session_id(session_id):
        return None
    for root in (roots or PurgeRoots.from_env()).session_roots():
        candidate = os.path.join(root, session_id)
        if os.path.isdir(candidate) and not os.path.islink(candidate):
            return candidate
    return None


@dataclass(frozen=True)
class StorageRootInventory:
    """One bounded, fail-closed snapshot of every declared session root.

    An absent optional root is a real snapshot state, not the same thing as an
    unreadable root.  The fingerprint also binds the root inode and complete
    immediate-name set so a preview cannot authorize an apply after a mount,
    directory, or session-set swap.
    """

    session_names_by_root: dict[str, tuple[str, ...]]
    fingerprint: str


def storage_root_inventory(roots: PurgeRoots, *, cancelled=None
                           ) -> StorageRootInventory:
    records: list[dict[str, object]] = []
    names_by_root: dict[str, tuple[str, ...]] = {}
    entry_count = 0
    for root in roots.session_roots():
        _check_storage_cancelled(cancelled)
        try:
            root_stat = os.lstat(root)
        except FileNotFoundError:
            names_by_root[root] = ()
            records.append({"root": root, "state": "absent"})
            continue
        except OSError as error:
            raise PurgeRefused(
                "storage root could not be completely inventoried"
            ) from error
        if not _stat.S_ISDIR(root_stat.st_mode):
            raise PurgeRefused("storage root is not an accessible directory")
        try:
            with os.scandir(root) as entries:
                names = []
                for entry in entries:
                    _check_storage_cancelled(cancelled)
                    entry_count += 1
                    if entry_count > STORAGE_SCAN_MAX_ENTRIES:
                        raise PurgeRefused(
                            "storage roots exceed the bounded entry limit"
                        )
                    names.append(entry.name)
        except FileNotFoundError as error:
            # It existed at lstat: disappearing during the snapshot is drift,
            # not an optional absent-root state.
            raise PurgeRefused(
                "storage root changed during inventory"
            ) from error
        except OSError as error:
            raise PurgeRefused(
                "storage root could not be completely inventoried"
            ) from error
        names.sort()
        frozen_names = tuple(names)
        names_by_root[root] = frozen_names
        records.append({
            "root": root,
            "state": "present",
            "identity": [
                int(root_stat.st_dev), int(root_stat.st_ino),
                int(root_stat.st_mode), int(root_stat.st_mtime_ns),
                int(root_stat.st_ctime_ns),
            ],
            "names": frozen_names,
        })
    fingerprint = hashlib.sha256(json.dumps(
        records, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    return StorageRootInventory(names_by_root, fingerprint)


def retention_due(roots: PurgeRoots,
                  policy: RetentionPolicy | None = None,
                  *, now: float | None = None, cancelled=None,
                  session_names_by_root: dict[str, object] | None = None,
                  ) -> list[str]:
    """Session ids whose age exceeds the policy's retention window.

    Returns nothing when `policy.retain_days is None`, and that is the correct
    behavior rather than a stub. `session_context.describe_policy()` renders
    exactly that policy to the user as "saved on this device until you delete
    them"; auto-deleting under that sentence would make the consent screen a
    lie, which is precisely the drift `session_context` is built to prevent.
    The day `retain_days` becomes a number, this sweep and the sentence the
    user reads change together, because both read the same object.

    2026-08-06 audit (B-2): `policy` now DEFAULTS to the install's configured
    policy rather than to the module-level default. That is the whole
    difference between a mechanism and a feature — before, a deployment could
    set a retention window and this function would still sweep nothing,
    because every caller passed the hardcoded default. It still resolves to
    "keep until deleted" unless a retention policy is saved; see
    `session_context.configured_retention` for why that stays the default.

    The active session is never returned, whatever its age.
    """
    if policy is None:
        policy = configured_retention()
    if policy.retain_days is None:
        return []
    cutoff = (now if now is not None else _dt.datetime.now(
        _dt.timezone.utc).timestamp()) - policy.retain_days * 86400.0
    due: set[str] = set()
    for root in roots.session_roots():
        _check_storage_cancelled(cancelled)
        if session_names_by_root is None:
            inventory = storage_root_inventory(roots, cancelled=cancelled)
            return retention_due(
                roots,
                policy,
                now=now,
                cancelled=cancelled,
                session_names_by_root=inventory.session_names_by_root,
            )
        else:
            names = tuple(session_names_by_root.get(root, ()))
            if len(names) > STORAGE_SCAN_MAX_ENTRIES:
                raise PurgeRefused(
                    "storage root exceeds the bounded entry limit"
                )
        for name in names:
            _check_storage_cancelled(cancelled)
            if (
                not isinstance(name, str)
                or not name
                or os.path.basename(name) != name
                or name in {".", ".."}
            ):
                continue
            path = os.path.join(root, name)
            if not valid_session_id(name) or not os.path.isdir(path):
                continue
            if name == roots.active_session_id:
                continue
            started = _session_started_at(path)
            if started is not None and started < cutoff:
                if (
                    name not in due
                    and len(due) >= PURGE_REPORT_SUMMARY_MAX_COUNT
                ):
                    raise PurgeRefused(
                        "retention plan exceeds the bounded session limit"
                    )
                due.add(name)
    return sorted(due)


def purge_expired(
    roots: PurgeRoots,
    policy: RetentionPolicy | None = None,
    *,
    dry_run: bool = False,
    now: float | None = None,
    search_index: object | None = None,
    session_names_by_root: dict[str, object] | None = None,
    approved_reports: list[PurgeReport] | None = None,
    purge_leases_by_session: dict[
        str, session_lifecycle.PurgeLease
    ] | None = None,
) -> list[PurgeReport]:
    if dry_run or purge_leases_by_session is not None:
        return _purge_expired_impl(
            roots,
            policy,
            dry_run=dry_run,
            now=now,
            search_index=search_index,
            session_names_by_root=session_names_by_root,
            approved_reports=approved_reports,
            purge_leases_by_session=purge_leases_by_session,
        )
    if approved_reports is None:
        # Preserve the direct API's per-session convergence. Re-previewing
        # under each session's exclusive fence is essential for shared stores:
        # deleting A legitimately changes registry/catalog control-file
        # identity before B is visited, so one all-session preview would make
        # B look like hostile drift caused by A's approved mutation.
        reports = []
        total_paths = 0
        for session_id in retention_due(
            roots,
            policy,
            now=now,
            session_names_by_root=session_names_by_root,
        ):
            report = purge_session(
                session_id,
                roots,
                search_index=search_index,
            )
            total_paths += len(report.paths)
            if total_paths > PURGE_PLAN_MAX_PATHS:
                raise PurgeRefused(
                    "retention plan exceeds the cumulative path limit"
                )
            reports.append(report)
        return reports
    baseline = _purge_expired_impl(
        roots,
        policy,
        dry_run=True,
        now=now,
        search_index=search_index,
        session_names_by_root=session_names_by_root,
    )
    expected = approved_reports if approved_reports is not None else baseline
    stack = contextlib.ExitStack()
    try:
        admitted = session_lifecycle.admit_purges(
            [report.session_id for report in baseline]
        )
        leases = {
            lease.session_id: stack.enter_context(lease)
            for lease in admitted
        }
        fenced = _purge_expired_impl(
            roots,
            policy,
            dry_run=True,
            now=now,
            search_index=search_index,
            session_names_by_root=session_names_by_root,
        )
        if purge_reports_plan_digest(fenced) != purge_reports_plan_digest(expected):
            # Direct callers historically receive a checked report rather
            # than an exception for post-preview filesystem drift. Nothing is
            # mutated and, critically, no durable tombstone is published.
            for report in fenced:
                report.dry_run = False
                report.refused.append(
                    "cleanup preview changed; review it again before deleting"
                )
            return fenced
        session_lifecycle.commit_purges(leases.values())
        return _purge_expired_impl(
            roots,
            policy,
            dry_run=False,
            now=now,
            search_index=search_index,
            session_names_by_root=session_names_by_root,
            approved_reports=fenced,
            purge_leases_by_session=leases,
        )
    except session_lifecycle.SessionWorkBusy as error:
        raise PurgeRefused(
            "session artifact work is still active; retry deletion"
        ) from error
    finally:
        stack.close()


def _purge_expired_impl(roots: PurgeRoots,
                  policy: RetentionPolicy | None = None, *,
                  dry_run: bool = False, now: float | None = None,
                  search_index: object | None = None,
                  session_names_by_root: dict[str, object] | None = None,
                  approved_reports: list[PurgeReport] | None = None,
                  purge_leases_by_session: dict[
                      str, session_lifecycle.PurgeLease
                  ] | None = None,
                  ) -> list[PurgeReport]:
    """Purge every session `retention_due` names. Empty under the default
    policy, by design — see `retention_due`."""
    due = retention_due(
        roots, policy, now=now,
        session_names_by_root=session_names_by_root,
    )
    approved_by_session = None
    if approved_reports is not None:
        if dry_run or not isinstance(approved_reports, list):
            raise PurgeRefused("approved retention plan is invalid")
        approved_by_session = {}
        for report in approved_reports:
            if (
                not isinstance(report, PurgeReport)
                or report.session_id in approved_by_session
            ):
                raise PurgeRefused("approved retention plan is ambiguous")
            approved_by_session[report.session_id] = report
        if set(due) != set(approved_by_session):
            raise PurgeRefused("expired session set changed after approval")
    reports = []
    total_paths = 0
    scheduler_already_purged = False
    shared_batch_already_purged = False
    if not dry_run and due:
        preflight = [PurgeReport(session_id=session_id, dry_run=False) for session_id in due]
        for report in preflight:
            _privacy_control_stores_complete(report.session_id, roots, report)
        if any(report.errors for report in preflight):
            return preflight
    if not dry_run and approved_by_session is not None and due:
        error = _purge_scheduler_batch(due, roots, approved_by_session)
        if error is not None:
            failed = []
            for session_id in due:
                report = approved_by_session[session_id]
                report.dry_run = False
                report.errors.append(error)
                failed.append(report)
            return failed
        scheduler_already_purged = True
        error = _purge_term_voiceprint_batch(due, roots, approved_by_session)
        if error is not None:
            failed = []
            for session_id in due:
                report = approved_by_session[session_id]
                report.dry_run = False
                report.errors.append(error)
                failed.append(report)
            return failed
        shared_batch_already_purged = True
    for session_id in due:
        report = purge_session(
            session_id,
            roots,
            dry_run=dry_run,
            search_index=search_index,
            approved_plan=(
                approved_by_session[session_id]
                if approved_by_session is not None
                else None
            ),
            purge_lease=(
                purge_leases_by_session.get(session_id)
                if purge_leases_by_session is not None
                else None
            ),
            scheduler_already_purged=scheduler_already_purged,
            shared_batch_already_purged=shared_batch_already_purged,
        )
        total_paths += len(report.paths)
        if total_paths > PURGE_PLAN_MAX_PATHS:
            raise PurgeRefused(
                "retention plan exceeds the cumulative path limit"
            )
        reports.append(report)
    return reports


# --------------------------------------------------------------------------
# Storage measurement and the warning (2026-08-06 audit, B-2).
#
# The audit's finding was not "retention is off" — retention being off is a
# deliberate, documented decision (`session_context.configured_retention`).
# The finding was that storage was UN-OWNED: 5.3 GB under Application Support,
# 4.2 GB of it across 246 session directories, largest 336 MB, and nothing
# anywhere measured it, capped it, or said a word about it. The user could not
# have known, because nothing told them.
#
# So this is the part that ships by default: a number, and a sentence when the
# number gets large. It deletes nothing. What it does is turn an invisible,
# unbounded commitment into a visible one the owner can act on — which is the
# only honest thing to do under a policy that promises to keep their meetings
# until they say otherwise.
#
# Deliberately cheap and deliberately never fatal. It walks metadata only
# (`os.scandir` + `st_size`, no reads), never follows symlinks, and every
# failure degrades to a smaller number rather than an exception: a disk-usage
# report is not worth failing an export or a WS command over.
# --------------------------------------------------------------------------

# Thresholds apply to saved meetings and exclude the model runtime.
GIGABYTE = 1024 ** 3
STORAGE_WARNING_BYTES = 4 * GIGABYTE
CRITICAL_MULTIPLIER = 2.0

LEVEL_OK = "ok"
LEVEL_WARNING = "warning"
LEVEL_CRITICAL = "critical"


class StorageScanCancelled(RuntimeError):
    """A read-only archive measurement yielded to a capture start."""


def _check_storage_cancelled(cancelled=None) -> None:
    if callable(cancelled) and cancelled():
        raise StorageScanCancelled("storage scan was cancelled")

# Process-level latch for `warn_once_if_pressured`. One line per sidecar run,
# not one per artifact write: a warning repeated forty times an hour is a
# warning nobody reads.
_warned_this_run = False


@dataclass(frozen=True)
class StorageUsage:
    """What the saved meetings actually occupy, per root and in total."""

    total_bytes: int = 0
    session_count: int = 0
    largest_session_id: str | None = None
    largest_bytes: int = 0
    per_root: dict[str, int] = field(default_factory=dict)
    oldest_started_at: float | None = None
    unreadable: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "total_bytes": self.total_bytes,
            "total_gb": round(self.total_bytes / GIGABYTE, 2),
            "session_count": self.session_count,
            "largest_session_id": self.largest_session_id,
            "largest_bytes": self.largest_bytes,
            "per_root": dict(sorted(self.per_root.items())),
            "oldest_started_at": self.oldest_started_at,
            "unreadable": list(self.unreadable),
        }


def _append_unreadable(unreadable: list[str], path: str) -> None:
    if len(unreadable) >= STORAGE_SCAN_MAX_UNREADABLE:
        raise PurgeRefused("storage unreadable set exceeds the bounded limit")
    unreadable.append(path)


def _tree_bytes(
    path: str,
    unreadable: list[str],
    *,
    cancelled=None,
    entry_budget: list[int] | None = None,
) -> int:
    """Bytes under `path`, metadata only, symlinks counted but never followed.

    A symlink is counted as its own (tiny) entry rather than as its target:
    following it would double-count a file that lives elsewhere, or wander out
    of the session tree entirely.
    """
    total = 0
    stack = [path]
    while stack:
        _check_storage_cancelled(cancelled)
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    _check_storage_cancelled(cancelled)
                    if entry_budget is not None:
                        entry_budget[0] += 1
                        if entry_budget[0] > STORAGE_SCAN_MAX_ENTRIES:
                            raise PurgeRefused(
                                "storage tree exceeds the bounded entry limit"
                            )
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        else:
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        _append_unreadable(unreadable, entry.path)
        except OSError:
            _append_unreadable(unreadable, current)
    return total


def storage_usage(
    roots: PurgeRoots,
    *,
    cancelled=None,
    session_names_by_root: dict[str, object] | None = None,
) -> StorageUsage:
    """Measure session roots, failing closed on incomplete/boundless scans."""
    per_root: dict[str, int] = {}
    unreadable: list[str] = []
    total = 0
    count = 0
    largest_id: str | None = None
    largest = 0
    oldest: float | None = None
    entry_budget = [0]

    for root in roots.session_roots():
        _check_storage_cancelled(cancelled)
        root_total = 0
        if session_names_by_root is None:
            try:
                with os.scandir(root) as entries:
                    names = []
                    for entry in entries:
                        entry_budget[0] += 1
                        if entry_budget[0] > STORAGE_SCAN_MAX_ENTRIES:
                            raise PurgeRefused(
                                "storage roots exceed the bounded entry limit"
                            )
                        names.append(entry.name)
                names.sort()
            except FileNotFoundError:
                per_root[root] = 0
                continue
            except OSError:
                per_root[root] = 0
                _append_unreadable(unreadable, root)
                continue
        else:
            names = tuple(session_names_by_root.get(root, ()))
            entry_budget[0] += len(names)
            if entry_budget[0] > STORAGE_SCAN_MAX_ENTRIES:
                raise PurgeRefused(
                    "storage roots exceed the bounded entry limit"
                )
        for name in names:
            _check_storage_cancelled(cancelled)
            path = os.path.join(root, name)
            if not valid_session_id(name):
                continue
            if not os.path.isdir(path) or os.path.islink(path):
                continue
            size = _tree_bytes(
                path,
                unreadable,
                cancelled=cancelled,
                entry_budget=entry_budget,
            )
            root_total += size
            count += 1
            if size > largest:
                largest, largest_id = size, name
            started = _session_started_at(path)
            if started is not None and (oldest is None or started < oldest):
                oldest = started
        per_root[root] = root_total
        total += root_total

    return StorageUsage(
        total_bytes=total, session_count=count, largest_session_id=largest_id,
        largest_bytes=largest, per_root=per_root, oldest_started_at=oldest,
        unreadable=unreadable)


def _human_bytes(value: int) -> str:
    if value >= GIGABYTE:
        return f"{value / GIGABYTE:.1f} GB"
    if value >= 1024 ** 2:
        return f"{value / 1024 ** 2:.0f} MB"
    return f"{value} bytes"


def storage_status(roots: PurgeRoots,
                   policy: RetentionPolicy | None = None, *,
                   environ: dict[str, str] | None = None,
                   now: float | None = None,
                   usage: StorageUsage | None = None,
                   cancelled=None,
                   session_names_by_root: dict[str, object] | None = None,
                   ) -> dict:
    """Usage, the level it puts us at, and one sentence saying so.

    The sentence is generated here, from the same policy object
    `session_context.describe_policy` renders, for the reason that discipline
    exists everywhere else in this area: a warning that has drifted from what
    the code does is worse than no warning. In particular it must never say
    "old meetings will be removed" while `retain_days` is None.
    """
    if policy is None:
        policy = configured_retention(environ)
    if usage is None:
        usage = storage_usage(
            roots,
            cancelled=cancelled,
            session_names_by_root=session_names_by_root,
        )
    _check_storage_cancelled(cancelled)
    threshold = STORAGE_WARNING_BYTES
    critical = int(threshold * CRITICAL_MULTIPLIER)

    if usage.total_bytes >= critical:
        level = LEVEL_CRITICAL
    elif usage.total_bytes >= threshold:
        level = LEVEL_WARNING
    else:
        level = LEVEL_OK

    due = retention_due(
        roots,
        policy,
        now=now,
        cancelled=cancelled,
        session_names_by_root=session_names_by_root,
    )

    parts = [f"Malbit is holding {_human_bytes(usage.total_bytes)} across "
             f"{usage.session_count} saved meeting"
             f"{'' if usage.session_count == 1 else 's'}"]
    if usage.largest_session_id:
        parts[0] += f" (largest {_human_bytes(usage.largest_bytes)})"
    parts[0] += "."
    if policy.retain_days is None:
        # Says exactly what describe_policy() promises, in the same voice, so
        # the warning cannot imply a cleanup that is not going to happen.
        parts.append("Nothing is deleted automatically — meetings are kept "
                     "until you delete them.")
        if level != LEVEL_OK:
            parts.append("Delete the meetings you no longer need, or set a "
                         "retention window, to reclaim this space.")
    else:
        parts.append(describe_policy(policy))
        parts.append(f"{len(due)} meeting{'' if len(due) == 1 else 's'} "
                     f"{'is' if len(due) == 1 else 'are'} past that window.")

    return {
        "level": level,
        "message": " ".join(parts),
        "usage": usage.to_dict(),
        "threshold_bytes": threshold,
        "critical_bytes": critical,
        "retention": {"retain_days": policy.retain_days,
                      "description": describe_policy(policy)},
        "expired_session_ids": due,
    }


def warn_once_if_pressured(roots: PurgeRoots | None = None, *,
                           environ: dict[str, str] | None = None) -> dict | None:
    """Print the storage warning at most once per sidecar run.

    Called from the End-of-Meeting export gate, which is the honest moment for
    it: a meeting has just finished adding its own hundreds of megabytes, and
    the owner is at that instant looking at the documents it produced. Returns
    the status when it warned, None otherwise, so a caller can also surface it.

    `roots` should be the caller's own `PurgeRoots`, carrying its
    `active_session_id`. Without one the fallback below cannot know which
    meeting is live, so under an opted-in retention window the count of
    expiring meetings can include the session that is recording right now --
    a number, never an action, since nothing here deletes and `retention_due`
    excludes the active session wherever it IS declared.

    Never raises, and never blocks on a measurement it cannot take.
    """
    global _warned_this_run
    if _warned_this_run:
        return None
    _warned_this_run = True
    try:
        status = storage_status(roots or PurgeRoots.from_env(),
                                environ=environ)
    except Exception as error:                   # noqa: BLE001 - never fatal
        print(f"[session-purge] storage check skipped: {error}", flush=True)
        return None
    if status["level"] == LEVEL_OK:
        return None
    print(f"[session-purge] {status['level'].upper()}: {status['message']}",
          flush=True)
    return status


def reset_storage_warning() -> None:
    """Re-arm the once-per-run latch. For tests, which need each case to be
    able to observe the warning."""
    global _warned_this_run
    _warned_this_run = False
