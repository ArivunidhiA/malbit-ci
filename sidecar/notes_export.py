"""F5 — project a session's notes.jsonl to a dated markdown file.

<application-data>/exports/<meeting>/Notes.md, one per session,
derived entirely from the session dir (idempotent, safe to re-run).
notes.jsonl remains the only source of truth; this file never writes
into a session directory (audio/transcript-separation rule).
"""
from __future__ import annotations

import datetime
import json
import contextlib
import os
import stat

import export_policy
import external_artifacts
import session_lifecycle
import meeting_folder
from notes import (
    Note,
    NoteStore,
    NoteStoreError,
    reduce_events,
    render_notes_markdown,
)


def enabled() -> bool:
    import config

    return config.artifact_enabled("notes")


def notes_export_dir() -> str:
    return os.path.join(meeting_folder.meeting_export_root(), "Notes")


def _session_started_at(
    session_dir: str, *, note_events: list[dict] | None = None,
) -> datetime.datetime:
    """Local start time: session.json created_at (UTC ISO) -> local; falls
    back to the first note event's `at`, then the dir mtime. Never raises --
    a corrupt/missing session.json must not stop a notes projection."""
    session_json_path = os.path.join(session_dir, "session.json")
    try:
        with open(session_json_path, encoding="utf-8") as handle:
            data = json.load(handle)
        created_at = data.get("created_at") if isinstance(data, dict) else None
        if isinstance(created_at, str) and created_at:
            return datetime.datetime.fromisoformat(created_at).astimezone()
    except (OSError, ValueError, TypeError):
        pass

    try:
        events = (
            NoteStore(session_dir).read_events()
            if note_events is None
            else note_events
        )
        for event in events:
            at = event.get("at") if isinstance(event, dict) else None
            if isinstance(at, (int, float)) and at > 0:
                return datetime.datetime.fromtimestamp(at).astimezone()
    except (NoteStoreError, OSError, ValueError, TypeError):
        pass

    try:
        return datetime.datetime.fromtimestamp(
            os.path.getmtime(session_dir)).astimezone()
    except OSError:
        return datetime.datetime.now().astimezone()


def export_path_for_session(
    session_dir: str, *, note_events: list[dict] | None = None,
    output_dir: str | None = None,
) -> str:
    """Use the recorded meeting folder, or the caller's explicit flat directory."""
    if output_dir is not None:
        started_at = _session_started_at(
            session_dir, note_events=note_events)
        stamp = started_at.strftime("%Y-%m-%d_%H-%M-%S")
        return os.path.join(os.path.abspath(os.path.expanduser(output_dir)), f"{stamp}_notes.md")
    try:
        # create=False (2026-08-06 audit, S-1b): resolving a meeting folder
        # must not create it. The folder is named after the meeting, and
        # creating it here published that name into whatever directory is
        # configured -- including a cloud-synced one -- before anything had
        # checked whether meeting content may go there at all.
        return os.path.join(
            meeting_folder.resolve(session_dir, create=False), "Notes.md")
    except OSError:
        started_at = _session_started_at(
            session_dir, note_events=note_events)
        stamp = started_at.strftime("%Y-%m-%d_%H-%M-%S")
        return os.path.join(notes_export_dir(), f"{stamp}_notes.md")


def render_export(state: dict[str, Note], *, started_at_local: str,
                   session_id: str) -> str:
    """Header + the shared-only render_notes_markdown projection with its
    leading '# Notes' line replaced by a meeting-dated header."""
    body = render_notes_markdown(state)
    _, _, rest = body.partition("\n")
    header = (
        f"# Meeting notes — {started_at_local}\n\n"
        f"_Malbit session {session_id} · written on-device_\n"
    )
    return header + "\n" + rest.lstrip("\n") if rest.strip() else header


def project_session_notes(
    session_dir: str, *, source_events: list[dict] | None = None,
    output_dir: str | None = None,
) -> str | None:
    session_id = os.path.basename(os.path.normpath(session_dir))
    try:
        with session_lifecycle.artifact_producer(session_id):
            return _project_session_notes_admitted(
                session_dir, source_events=source_events, output_dir=output_dir
            )
    except (
        session_lifecycle.SessionPurged,
        session_lifecycle.SessionWorkBusy,
    ):
        return None


def _project_session_notes_admitted(
    session_dir: str, *, source_events: list[dict] | None = None,
    output_dir: str | None = None,
) -> str | None:
    """Write/refresh the projection for one session. Returns the path
    written, or None if skipped. NEVER raises: catches NoteStoreError,
    OSError, ValueError; prints one '[notes-export] ...' line and returns
    None. Rules:
      * flag off -> None
      * no notes.jsonl -> None
      * zero non-deleted notes with body.strip() -> None UNLESS the target
        file already exists (then rewrite it, so post-meeting deletions are
        reflected honestly)
      * write atomically: <path>.tmp in the same dir, flush+fsync,
        os.replace; makedirs(notes_export_dir(), exist_ok=True) first,
        best-effort chmod 0o700 on the dir (matches SEC-01 practice)
    """
    if not enabled():
        return None
    try:
        store = NoteStore(session_dir)
        if not os.path.isfile(store.path):
            return None
        state = (
            store.state()
            if source_events is None
            else reduce_events(source_events)
        )
        has_content = any(
            not note.deleted and note.visibility == "shared" and note.body.strip()
            for note in state.values()
        )
        target = export_path_for_session(
            session_dir, note_events=source_events, output_dir=output_dir)
        if not has_content and not os.path.exists(target):
            return None

        session_id = os.path.basename(os.path.normpath(session_dir))
        started_at = _session_started_at(
            session_dir, note_events=source_events)
        text = render_export(
            state,
            started_at_local=started_at.strftime("%Y-%m-%d %H:%M"),
            session_id=session_id,
        )

        # S-1b (2026-08-06 audit): classify and audit the destination BEFORE
        # the write. Notes are the one artifact a person types by hand, often
        # the frankest thing in the meeting record, and this writer sent them
        # to a configured folder that nothing had ever asked about.
        from atomic_publication import PublicationDirectory
        directory = PublicationDirectory(os.path.dirname(target))
        directory.authorize(session_dir, target, "notes_export")

        # The directory that actually holds `target` -- which is the MEETING
        # folder in the normal case, not `notes_export_dir()`. Creating the
        # flat notes dir here was both wrong for ordinary meeting exports
        # and premature: it happened
        # whether or not the export was allowed. After the gate now, so a
        # refusal leaves nothing behind.
        with directory:
            directory.write(os.path.basename(target), lambda output: output.write(text.encode("utf-8")))
        # S-1: record the write so purge can find it. Artifact first,
        # manifest second -- see external_artifacts' module docstring.
        if not external_artifacts.record(session_dir, target, "notes_export") and os.name == "nt":
            # Deleting the meeting could not find this copy, so do not keep it.
            with contextlib.suppress(FileNotFoundError):
                os.unlink(target)
            print(f"[export] not written: {target!r} could not be tracked for deletion", flush=True)
            return None
        return target
    except export_policy.ExportRefused as refusal:
        # Reported separately from the ordinary failures below, and never
        # folded into them: "the folder you chose uploads to Dropbox" is
        # something the owner can act on, and "skipped" is not.
        decision = refusal.decision
        print(f"[notes-export] REFUSED for {session_dir}: "
              f"{decision.warning if decision else refusal}", flush=True)
        return None
    except (export_policy.AuditRejected, export_policy.AuditTampered) as exc:
        # `AuditTampered` is a RuntimeError and `TypeError` is not in the
        # tuple below, so before this clause either one escaped a function
        # documented as NEVER raising -- and this one is called from the WS
        # note-event branch and from the startup sweep, where an exception
        # aborts every remaining session's projection, not just this one.
        print(f"[notes-export] could not authorize {session_dir}: {exc}",
              flush=True)
        return None
    except (NoteStoreError, OSError, ValueError, TypeError) as exc:
        print(f"[notes-export] skipped for {session_dir}: {exc}", flush=True)
        return None


def _parse_bounded_note_events(payload: bytes, source: str) -> list[dict]:
    """Apply NoteStore's torn-tail rules to an already-bounded snapshot."""
    lines = payload.decode("utf-8").splitlines(keepends=True)
    events: list[dict] = []
    last_index = len(lines) - 1
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError:
            if index == last_index and not line.endswith(("\n", "\r")):
                break
            print(
                f"[notes] skipping corrupt event at line {index + 1} "
                f"in {source}",
                flush=True,
            )
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _bounded_note_events(
    path: str, max_source_bytes: int,
) -> tuple[list[dict], os.stat_result] | None:
    """Read one stable private notes inode without exceeding its budget."""
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)
    try:
        before = os.fstat(descriptor)
        before_identity = (int(before.st_dev), int(before.st_ino))
        if (
            not stat.S_ISREG(before.st_mode)
            or int(getattr(before, "st_reparse_tag", 0) or 0) != 0
            or before.st_nlink != 1
            or before.st_size > max_source_bytes
        ):
            return None
        payload = bytearray()
        while len(payload) <= max_source_bytes:
            block = os.read(
                descriptor,
                min(64 * 1024, max_source_bytes + 1 - len(payload)),
            )
            if not block:
                break
            payload.extend(block)
        after = os.fstat(descriptor)
        if (
            (int(after.st_dev), int(after.st_ino)) != before_identity
            or not stat.S_ISREG(after.st_mode)
            or after.st_nlink != 1
            or after.st_size > max_source_bytes
            or len(payload) > max_source_bytes
            or after.st_size != before.st_size
            or getattr(after, "st_mtime_ns", None)
            != getattr(before, "st_mtime_ns", None)
            # ctime cannot be restored by utime. It fences an in-place,
            # same-inode/same-size rewrite that restores the admitted mtime
            # after this reader has already copied the old bytes.
            or getattr(after, "st_ctime_ns", None)
            != getattr(before, "st_ctime_ns", None)
        ):
            return None
        pathname = os.lstat(path)
        if (
            (int(pathname.st_dev), int(pathname.st_ino)) != before_identity
            or not stat.S_ISREG(pathname.st_mode)
            or pathname.st_nlink != 1
        ):
            return None
        return _parse_bounded_note_events(bytes(payload), path), after
    finally:
        os.close(descriptor)


def sweep_notes_projection(
    bases: list[str], *, session_names_by_base: dict[str, object] | None = None,
    max_source_bytes: int | None = None,
    deferred_sessions: list[str] | None = None,
) -> int:
    """Startup recovery: for each child dir of each base that contains
    notes.jsonl, re-project when the target .md is missing or older than
    notes.jsonl. Returns count written. Contains all exceptions per-session;
    a corrupt session.json must not stop the sweep (handled inside
    _session_started_at's own fallbacks)."""
    if max_source_bytes is not None and (
        not isinstance(max_source_bytes, int)
        or isinstance(max_source_bytes, bool)
        or max_source_bytes <= 0
    ):
        raise ValueError("max_source_bytes must be a positive integer")
    if not enabled():
        return 0
    written = 0
    for base in bases:
        if session_names_by_base is None:
            try:
                entries = os.listdir(base)
            except OSError:
                continue
        else:
            entries = tuple(session_names_by_base.get(base, ()))
        for name in entries:
            if (
                not isinstance(name, str)
                or not name
                or os.path.basename(name) != name
                or name in {".", ".."}
            ):
                continue
            session_dir = os.path.join(base, name)
            try:
                if os.path.islink(session_dir) or not os.path.isdir(session_dir):
                    continue
                notes_path = os.path.join(session_dir, NoteStore.FILENAME)
                if not os.path.isfile(notes_path):
                    continue
                source_events = None
                source_metadata = None
                if max_source_bytes is not None:
                    try:
                        snapshot = _bounded_note_events(
                            notes_path, max_source_bytes)
                    except OSError:
                        snapshot = None
                    if snapshot is None:
                        if deferred_sessions is not None:
                            deferred_sessions.append(session_dir)
                        print(
                            "[notes-export] deferred source outside startup "
                            f"authority/budget {session_dir}: "
                            f"budget={max_source_bytes}",
                            flush=True,
                        )
                        continue
                    source_events, source_metadata = snapshot
                target = export_path_for_session(
                    session_dir, note_events=source_events)
                if os.path.exists(target) and (
                    os.path.getmtime(target) >= (
                        source_metadata.st_mtime
                        if source_metadata is not None
                        else os.path.getmtime(notes_path)
                    )
                ):
                    continue
                if project_session_notes(
                    session_dir, source_events=source_events):
                    written += 1
            except (OSError, UnicodeError) as exc:
                print(f"[notes-export] sweep skipped {session_dir}: {exc}",
                      flush=True)
                continue
    return written
