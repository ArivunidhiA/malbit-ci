"""Stop: the first version of every document, from what the meeting already saved.

The transcript and summary exports, the minutes and the open-items tracker are
written within moments of Stop from transcript.txt, summary.txt,
rolling_minutes.json, rolling_open_items.json and the decision ledger. The speaker labels are the live
ones already in transcript.txt; the diarization job refines them on its own
lane (it needs diarization.txt absent, so no first version of that file is
written). No model is called and nothing waits for finalize, the audio encode
or a post-Stop job. The refine jobs run later, independently,
and replace these files (minutes in place; the tracker draft is removed once
the final tracker is published).

Every writer is best effort and never raises: a draft is only ever an
addition to what the post-Stop jobs produce.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
import sys
import tempfile
import time

import config
import session_lifecycle

DRAFT_SUFFIX = "-DRAFT-0.xlsx"   # not the transaction's own "-DRAFT.xlsx": the two never collide


def _diagnostic(message: str) -> None:
    # The background writer can outlive its launcher's stderr pipe.
    with contextlib.suppress(OSError, ValueError):
        print(f"[stop-draft] {message}", file=sys.stderr, flush=True)


def _log(kind: str, error) -> None:
    """Why a first version was not written: an exception, or a plain reason
    (no meeting content)."""
    reason = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
    _diagnostic(f"{kind} not written: {reason}")


@contextlib.contextmanager
def _step(name: str):
    """One timing line per step, written when it ends however it ends: the
    step's name and milliseconds, never meeting content. A real run shows
    where Stop's time goes, and a step that never ends shows as a start with
    no end."""
    started = time.monotonic()
    try:
        yield
    finally:
        _diagnostic(f"{name}: {round((time.monotonic() - started) * 1000)} ms")


def _read(session_dir: str, name: str) -> str:
    try:
        with open(os.path.join(session_dir, name), encoding="utf-8") as source:
            return source.read()
    except OSError:
        return ""


def minutes_draft(session_dir: str) -> str | None:
    """The minutes packet, assembled from the saved rolling state alone. Every
    None says why on stderr."""
    import minutes
    import rolling_minutes
    import summarize

    if not rolling_minutes.ROLLING_MINUTES:
        _log("minutes", "rolling minutes are switched off")
        return None
    if not config.artifact_enabled("minutes"):
        _log("minutes", "the minutes artifact is switched off")
        return None
    with _step("minutes state"):
        status = minutes._read_minutes_status(session_dir)
        if isinstance(status, dict) and status.get("status") == "complete":
            _log("minutes", "a minutes packet already exists")
            return None   # a draft or a final already exists: never replace it with a lesser one
        rolling = rolling_minutes.RollingMinutes.load(session_dir)
    if rolling is None:
        _log("minutes", f"no usable {rolling_minutes.FILE_NAME} (missing, unreadable or from other prompts)")
        return None
    if not rolling.bullets:
        _log("minutes", "the saved rolling minutes hold no bullets yet")
        return None
    with _step("minutes assemble"):
        transcript = _read_transcript(summarize.preferred_transcript_path(session_dir))
        computation = minutes.compute_minutes_snapshot(
            transcript, utterances_text=_read(session_dir, "utterances.jsonl"),
            meeting_date=minutes._meeting_date(session_dir),
            partial=True, rolling=rolling, draft=True)
    if "minutes" not in computation:
        reason = (computation.get("result") or {}).get("reason", "unknown")
        _log("minutes", f"the rolling state could not be assembled ({reason})")
        return None
    with _step("minutes publish"), session_lifecycle.artifact_producer(
            os.path.basename(os.path.normpath(session_dir))):
        result = minutes.publish_minutes_computation(session_dir, computation)
    path = result.get("docx_path")
    if not path:
        _log("minutes", f"publication returned no document ({result.get('status')})")
    return path


def _read_transcript(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as source:
            return source.read()
    except OSError:
        return ""


def _ledger_rows(session_dir: str) -> list:
    """The tracker rows the meeting kept: the decision ledger when there is one,
    plus the items the rolling extraction saved (rolling_open_items.json), which
    is all most meetings have at Stop."""
    import open_items
    import rolling_open_items
    from decision_ledger import expand_reconciliation_batches, reduce_events

    raw = _read(session_dir, "decisions.jsonl")
    events = []
    for line in raw.splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue   # a torn last line: the rows before it are still good
    events = expand_reconciliation_batches(events)
    state = reduce_events(events)
    session_id = os.path.basename(os.path.normpath(session_dir))
    saved = rolling_open_items.load_state(session_dir, session_id)
    if saved and saved["items"]:
        try:
            rows = _read(session_dir, "utterances.jsonl").splitlines()
            lines = rolling_open_items.manifest_lines(json.loads(row) for row in rows)
        except (ValueError, KeyError, TypeError, AttributeError):
            lines = []  # A torn manifest cannot support inferred assignments.
        if rolling_open_items.matches_prefix(saved, lines):
            planned, _duplicates = rolling_open_items.planned_events(saved, session_id, state)
            state = reduce_events(events + planned)
    return open_items.tracker_rows(list(state.values()))


def _draft_claims(session_dir, folder):
    import external_artifacts

    suffix = f"-{os.path.basename(os.path.normpath(session_dir))[:8]}{DRAFT_SUFFIX}"
    return {row["path"]: row.get("ownership")
            for row in external_artifacts.read_entries_strict(session_dir)
            if row.get("kind") == "open_items" and row["path"].endswith(suffix)
            and os.path.dirname(row["path"]) == os.path.abspath(folder)}


def open_items_draft(session_dir: str) -> str | None:
    """The open-items workbook, from the decision ledger the meeting kept."""
    import external_artifacts
    import meeting_folder
    import meeting_export
    import open_items_transaction as transaction
    import open_items
    from atomic_publication import PublicationDirectory

    if not config.artifact_enabled("open_items"):
        _log("open_items", "the open-items artifact is switched off")
        return None
    with _step("open_items rows"):
        rows = _ledger_rows(session_dir)
    if not rows:
        _log("open_items", "no items in decisions.jsonl or rolling_open_items.json")
        return None
    session_id = os.path.basename(os.path.normpath(session_dir))
    title = open_items.tracker_title(session_dir)
    date = open_items.tracker_date(session_dir)
    stem = config.document_stem(
        "open_items", date=date, fallback_stem=f"{date}-{title.replace(' ', '-')}")
    filename = f"{stem}-{session_id[:8]}{DRAFT_SUFFIX}"
    with session_lifecycle.artifact_producer(session_id):
        with _step("open_items folder"):
            folder = meeting_folder.resolve(
                session_dir,
                before_materialize=lambda f: external_artifacts.authorize(
                    session_dir, os.path.join(f, filename), "open_items"))
        path = os.path.join(folder, filename)
        with _step("open_items build"), tempfile.TemporaryDirectory(
                prefix="malbit-open-items-draft-") as scratch:
            built = os.path.join(scratch, "open_items.xlsx")
            # English: a first version never waits for a translation call.
            open_items.export_xlsx(rows, built, title=title, session_date=date,
                                   langs="en", draft=True,
                                   session_state=meeting_export._export_state(session_dir))
            with open(built, "rb") as source:
                payload = source.read()

        def write_owned(output):
            # Bind the private file before exposing its name to an editor.
            output.write(payload)
            info = os.fstat(output.fileno())
            external_artifacts.record_owned(
                session_dir, path, "open_items", sha256=hashlib.sha256(payload).hexdigest(),
                size=len(payload), device=info.st_dev, inode=info.st_ino, uid=info.st_uid,
                token=secrets.token_hex(32))

        try:
            # Never queue a first draft behind a running refinement.
            with _step("open_items publish"), transaction.transaction_operation(session_dir, timeout=0):
                if os.path.lexists(path) or os.path.lexists(os.path.join(session_dir, transaction.RECEIPT_NAME)):
                    return None
                # An interrupted promotion can leave a valid claim without a file.
                # Never transfer its identity to a replacement workbook.
                claimed = _draft_claims(session_dir, folder)
                if any(os.path.lexists(name) for name in claimed):
                    return None
                if os.path.abspath(path) in claimed:
                    filename = f"{stem}-{secrets.token_hex(4)}-{session_id[:8]}{DRAFT_SUFFIX}"
                    path = os.path.join(folder, filename)
                    external_artifacts.authorize(session_dir, path, "open_items")
                with PublicationDirectory(folder) as publication:
                    publication.write(filename, write_owned, exclusive=True)
        except (FileExistsError, session_lifecycle.SessionWorkBusy):
            return None
    return path


def remove_open_items_draft(session_dir: str) -> None:
    """Retire only the unchanged first workbook published for this meeting."""
    import external_artifacts
    import meeting_folder

    try:
        folder = meeting_folder.recorded_dir(session_dir)
        if not folder:
            return
        for path, ownership in _draft_claims(session_dir, folder).items():
            if external_artifacts.verify_owned_path(path, ownership):
                os.unlink(path)
    except (OSError, external_artifacts.ManifestIncompleteError):
        pass


def publish_at_stop(session_dir: str, announce=None) -> list[str]:
    """Every first version, each independent of the others. `announce(kind,
    path)` is called after each one is on disk. Never raises.

    The documents come first and the transcript/summary export last: the
    export's Korean pass is one local model call per summary bullet, which does
    not return while the model is busy with captions and the post-Stop jobs,
    and everything queued behind it on this thread would wait with it."""
    import meeting_export

    written: list[str] = []
    for kind, writer in (("minutes", minutes_draft), ("open_items", open_items_draft)):
        try:
            with _step(kind):
                path = writer(session_dir)
        except Exception as error:
            _log(kind, error)
            continue
        if path:
            written.append(path)
            if announce is not None:
                try:
                    announce(kind, path)
                except Exception as error:
                    _log(kind + " announcement", error)
    try:
        with _step("export"):
            meeting_export.project_session(session_dir)   # transcript and, once it exists, the summary
    except Exception as error:
        _log("export", error)
    return written
