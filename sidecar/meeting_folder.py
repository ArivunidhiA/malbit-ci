"""One folder per meeting, where a person will actually look for it.

Why this module exists (2026-08-06, owner-directed).

For the developer, everything is findable: session artifacts sit in
`~/Library/Application Support/Malbit/sessions/<id>/` and the repo is right
there. For an END USER — someone who installed the packaged `.app` and has
never seen this source tree — two things were wrong:

  1. The transcript and the summary NEVER LEFT the app-support directory, and
     macOS hides `~/Library` by default. A user could open the minutes .docx
     the meeting produced but could not find the transcript OF THEIR OWN
     MEETING without being told about a hidden folder and a session id.

  2. What did get exported was grouped BY ARTIFACT TYPE — `Minutes/`,
     `Notes/`, `OpenItems/` — so one meeting's outputs were scattered across
     three directories, joined only by a date embedded in three different
     filename conventions.

People do not think "show me all my minutes." They think "the August 6th
manifold meeting." So the unit of organisation is the MEETING, and everything
that meeting produced lives together:

    <application-data>/exports/
      2026-08-06 0902 Coolant Manifold Weekly/
        Demo-MeetingNotes-20260806.docx  <- existing document name preserved
        Demo-ActionItems-20260806.xlsx
        Summary.md
        Transcript.md
        Notes.md

Date-first so the folder list sorts chronologically; time included because
two meetings a day is normal; title last because that is what the eye scans
for. One folder is also the natural thing to zip and email, and it maps 1:1
onto a session, which is what makes `session_purge` able to remove it
completely (every write is recorded in the session's external-artifact
manifest — see `external_artifacts.py`).

The FILE names inside deliberately keep the configured customer-facing
convention (for example, Demo-MeetingNotes-20260806.docx): that
document gets attached to an email as-is, so its name is not ours to
simplify. Only the artifacts with no such convention get plain names.

Existing recorded meeting folders remain authoritative. New folders use the
configured data directory's exports folder, or the private application-data
root's exports folder by default. Existing cloud-folder pointers are not migrated
or granted permission by resolving them.
"""
from __future__ import annotations

import datetime as _datetime
import os
import re
import secrets
import stat
import threading
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

# Characters no filesystem (or Finder user) should have to deal with in a
# folder name. Korean, spaces and ordinary punctuation are all fine and are
# deliberately NOT stripped — a meeting called "냉각수 매니폴드 주간회의" should
# read as itself in Finder, not as a slug.
_UNSAFE = re.compile(r'[/\\:*?"<>|\x00-\x1f]')
_COLLAPSE_SPACE = re.compile(r"\s+")

# Folder names longer than this get truncated. 80 leaves comfortable room for
# the filenames inside before any real path limit, and keeps the folder
# readable in a Finder column.
# Windows paths stop at 260 and the title is in both folder and file name: 60
# leaves room there for a 20-character account name.
MAX_TITLE_CHARS = 60 if os.name == "nt" else 80


def dev_export_root() -> str:
    if os.environ.get("MALBIT_PRODUCTION") == "1":
        return ""
    return os.environ.get("_MALBIT_DEV_EXPORT_ROOT", "")


def meeting_export_root() -> str:
    """The root every per-meeting folder is created under."""
    from malbit_config import get_config

    if root := dev_export_root():
        return os.path.expanduser(root)
    if data_dir := get_config().data_dir:
        return str(Path(data_dir).expanduser().resolve() / "exports")
    from platform_paths import application_data_root

    return str(application_data_root() / "exports")


def require_dev_meeting_folder(path: str | None) -> None:
    if not path or not dev_export_root():
        return
    # A retained recordings directory can carry pointers from a live run.
    # Use the selected development root even when an override replaced scratch.
    try:
        folder = Path(path)
        selected_root = Path(meeting_export_root())
        if (Path(os.path.abspath(selected_root)) in Path(os.path.abspath(folder)).parents
                and selected_root.resolve() in folder.resolve().parents):
            return
    except (OSError, RuntimeError, ValueError):
        pass
    from export_policy import ExportRefused
    raise ExportRefused("recorded meeting folder is outside the development export root")


def safe_title(title: str) -> str:
    """A meeting title reduced to something safe as a folder name.

    Keeps the human-readable form: spaces stay spaces, Hangul stays Hangul.
    Only path-hostile characters are removed. NFC-normalised so a title typed
    on macOS and one typed elsewhere produce the same folder rather than two
    that look identical in Finder.
    """
    text = unicodedata.normalize("NFC", (title or "").strip())
    text = _UNSAFE.sub("", text)
    text = _COLLAPSE_SPACE.sub(" ", text).strip()
    # A leading dot would hide the folder; trailing dots/spaces are stripped
    # by some filesystems and would make the path we recorded not the path
    # that exists.
    text = text.lstrip(".").rstrip(". ")
    if len(text) > MAX_TITLE_CHARS:
        text = text[:MAX_TITLE_CHARS].rstrip(". ")
    return text


def folder_name(started_at: _datetime.datetime, title: str,
                fallback: str) -> str:
    """`YYYY-MM-DD HHMM <title>` — chronological first, scannable second.

    `fallback` (normally the session id) is used when the meeting has no
    usable title, so a folder is never named by date alone: two untitled
    meetings on one day must not collide before `unique_dir` is even reached.
    """
    stamp = started_at.strftime("%Y-%m-%d %H%M")
    name = safe_title(title)
    if not name:
        name = safe_title(fallback) or "Meeting"
    return f"{stamp} {name}"


def claimed_by_other_sessions(session_dir: str | None) -> set[str]:
    """Every meeting folder some OTHER session has already claimed.

    2026-08-07. The pointer files written by `resolve` are the registry, and
    they are the only one that cannot drift: a session records the folder it
    resolved and never un-records it, so "another session's pointer names this
    path" is exactly the question `unique_dir` has to answer. Nothing new is
    stored to make this work, and nothing new has to be cleaned up — a purged
    session takes its pointer, its artifacts and its claim away together.

    Reading the pointers also catches the case a disk check cannot: a session
    that resolved its folder with `create=False` and was then refused by the
    export gate holds a claim on a path that does not exist yet. Two meetings
    would otherwise both "find" that free name and later create it.

    Best-effort. A sessions root we cannot list yields no claims, so what is
    on disk decides on its own — never an exception in the middle of an
    export.
    """
    if not session_dir:
        return set()
    session_dir = os.path.normpath(session_dir)
    root = os.path.dirname(session_dir)
    try:
        names = os.listdir(root)
    except OSError:
        return set()
    claimed = set()
    for name in names:
        sibling = os.path.join(root, name)
        if os.path.normpath(sibling) == session_dir:
            continue
        # A neighbour whose pointer we cannot read is a neighbour with no
        # claim. `recorded_dir` is what guarantees that -- it had to learn to
        # catch ValueError for this loop to be safe (2026-08-07, from review),
        # because a pointer file that is not valid UTF-8 used to raise
        # UnicodeDecodeError, which broke only its own session before and
        # would now break folder resolution for every meeting on the machine.
        recorded = recorded_dir(sibling)
        if recorded:
            claimed.add(os.path.normpath(recorded))
    return claimed


def unique_dir(root: str, name: str, *, session_dir: str | None = None) -> str:
    """`root/name`, or `root/name (2)`, `(3)`, ... if taken by a DIFFERENT
    meeting.

    Reusing an existing folder is the correct behaviour here and the reason
    this is not simply `makedirs(exist_ok=True)` at a computed path: a
    meeting's artifacts are written at different times (minutes at seal,
    open-items on demand, notes on every edit), and each must land in the
    same folder as the others. Only a genuine name COLLISION — same date,
    same minute, same title, different meeting — gets a suffix, and callers
    resolve that once via `meeting_dir(...)` and record the result.

    2026-08-07: that is what the loop was FOR, and it is not what it did. The
    condition was `os.path.exists(candidate) and not os.path.isdir(candidate)`
    — an existing DIRECTORY made the second clause false and returned the
    shared path immediately, so the suffix fired only when a regular FILE held
    the name and never for the directory collision this function exists to
    prevent. Two meetings with the same date, minute and title silently shared
    one folder, and because both then recorded paths inside it in their
    `external_artifacts.jsonl` manifests, purging either meeting deleted the
    other's documents and same-named files overwrote each other.

    The reason "does a directory already exist?" was the wrong question is
    that it cannot tell the two cases apart. Reuse by the SAME meeting never
    reaches this function — `resolve` returns the recorded pointer before
    computing anything — so the discriminator is OWNERSHIP, not existence:
    a name is free only if it is this session's own folder. Anything else
    that exists on disk, and anything another session's pointer claims even
    if it does not exist yet, is taken.

    "Anything else that exists" deliberately includes a directory nobody
    claims — a folder the user made by hand, or one left behind by a session
    whose pointer is gone (2026-08-07, from review). Writing this meeting's
    documents into it would overwrite files we do not own, which is data
    loss; the cost of being wrong the other way is a folder named ` (2)`.

    `session_dir` identifies the asker. Omitting it means no folder is owned,
    so every existing name is taken — the safe reading for a caller that
    cannot say who it is.

    Not locked. Two sessions resolving in the same instant could still both
    see a name as free; meetings on one Mac are sequential, `_record` follows
    immediately, and a lock file would be a durability problem of its own for
    a race that requires two meetings to start in the same minute with the
    same title.
    """
    claimed = claimed_by_other_sessions(session_dir)
    mine = recorded_dir(session_dir) if session_dir else None
    mine = os.path.normpath(mine) if mine else None

    def taken(path: str) -> bool:
        normalized = os.path.normpath(path)
        if mine is not None and normalized == mine:
            return False
        return normalized in claimed or os.path.exists(path)

    candidate = os.path.join(root, name)
    n = 2
    while taken(candidate):
        candidate = os.path.join(root, f"{name} ({n})")
        n += 1
    return candidate


def meeting_dir(started_at: _datetime.datetime, title: str, *,
                fallback: str, create: bool = True,
                session_dir: str | None = None) -> str:
    """Resolve (and by default create) one meeting's folder.

    Best-effort permissions: 0o700 matches the practice used everywhere else
    meeting content is written, and a read-only parent must not stop the
    export — the artifact matters more than its mode.
    """
    root = meeting_export_root()
    path = unique_dir(root, folder_name(started_at, title, fallback),
                      session_dir=session_dir)
    if create:
        os.makedirs(path, exist_ok=True)
        for directory in (root, path):
            try:
                os.chmod(directory, 0o700)
            except OSError:
                pass
    return path


# --------------------------------------------------------------------------
# Resolve ONCE per session, then remember.
#
# The artifacts of one meeting are written at different moments by different
# code paths: notes at Stop, minutes as a post-job a minute later, open-items
# whenever the user exports them. They must all land in the SAME folder, so
# the folder cannot be recomputed independently by each writer -- the title,
# and therefore the name, is not even known yet when the first one runs (it
# comes out of the minutes extraction).
#
# So the first writer resolves it and records the answer inside the session
# directory; everyone after reads that. When the title later becomes known,
# `retitle` upgrades a still-untitled folder in place and repoints both the
# pointer and the external-artifact manifest, so a purge still finds
# everything and no artifact is orphaned by the rename.
# --------------------------------------------------------------------------

POINTER_NAME = "meeting_folder.txt"
_FOLDER_LOCK = threading.RLock()


def _pointer_path(session_dir: str) -> str:
    return os.path.join(session_dir, POINTER_NAME)


def recorded_dir(session_dir: str) -> str | None:
    """The folder already resolved for this session, or None.

    2026-08-07: `ValueError` joined `OSError` here because UnicodeDecodeError
    is one. A pointer file that is not valid UTF-8 is damaged in exactly the
    way a missing one is -- we do not know where this session's folder is --
    and it must produce the same answer rather than an exception thrown into
    whichever writer happened to ask first.
    """
    try:
        with open(_pointer_path(session_dir), encoding="utf-8") as handle:
            path = handle.read().strip()
        return path if path and len(path.splitlines()) == 1 else None
    except (OSError, ValueError):
        return None


@contextmanager
def _observe_resolve_pointer(session_dir):
    """Retain the pointer identity through a folder preflight."""
    from output_budget_errors import OutputBudgetRefused

    refusal = "meeting folder pointer authority changed or is invalid"
    pointer = _pointer_path(session_dir)

    def identity(info):
        return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink,
                info.st_uid, info.st_size, info.st_mtime_ns,
                # Windows: a path's st_ctime is not a handle's.
                info.st_birthtime_ns if os.name == "nt" else info.st_ctime_ns)

    def named():
        try:
            return os.lstat(pointer)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise OutputBudgetRefused(refusal) from exc

    observed = named()
    if observed is None:
        def fence_absence():
            if named() is not None:
                raise OutputBudgetRefused(refusal)

        yield None, fence_absence
        return

    if not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1 or not 0 < observed.st_size <= 8192:
        raise OutputBudgetRefused(refusal)
    initial = identity(observed)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(pointer, flags)
    except OSError as exc:
        raise OutputBudgetRefused(refusal) from exc
    with os.fdopen(fd, "rb") as stream:
        def fence_present():
            current = named()
            if current is None or identity(current) != initial or identity(os.fstat(fd)) != initial:
                raise OutputBudgetRefused(refusal)

        fence_present()
        try:
            raw = stream.read(8193)
            selected = raw.decode("utf-8").strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise OutputBudgetRefused(refusal) from exc
        if len(raw) != observed.st_size or len(selected.splitlines()) != 1:
            raise OutputBudgetRefused(refusal)
        fence_present()
        yield selected, fence_present


def _record(session_dir: str, path: str, *, strict: bool = False) -> None:
    try:
        pointer_path = _pointer_path(session_dir)
        temporary = Path(session_dir) / (".meeting-folder-" + secrets.token_hex(12))
        replace = os.replace
        if os.name == "nt":
            from windows_session_output import create_private_file, replace_file
            if not create_private_file(temporary):
                raise FileExistsError(temporary)
            replace = replace_file
        else:
            fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            if os.name == "nt":
                fd = os.open(temporary, os.O_WRONLY | os.O_BINARY)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(path + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            replace(temporary, pointer_path)
        finally:
            temporary.unlink(missing_ok=True)
    except OSError as exc:
        if strict:
            raise
        print(f"[meeting-folder] could not record {path!r}: {exc}", flush=True)


def _session_started_at(session_dir: str) -> _datetime.datetime:
    """Local start time from session.json's created_at, falling back to the
    directory's mtime. Never raises: a meeting folder must be nameable even
    for a session whose metadata is damaged."""
    import json
    try:
        with open(os.path.join(session_dir, "session.json"),
                  encoding="utf-8") as handle:
            created = json.load(handle).get("created_at")
        if isinstance(created, str) and created:
            return _datetime.datetime.fromisoformat(created).astimezone()
    except (OSError, ValueError, TypeError):
        pass
    try:
        return _datetime.datetime.fromtimestamp(
            os.path.getmtime(session_dir)).astimezone()
    except OSError:
        return _datetime.datetime.now().astimezone()


def _short_id(session_dir: str) -> str:
    """A session id shortened to something a person can still match against
    the app's own session list, without pasting a full UUID into a folder
    name."""
    base = os.path.basename(os.path.normpath(session_dir))
    return base[:8] if len(base) > 8 else base


def resolve(session_dir: str, *, title: str = "",
            create: bool = True,
            before_materialize: Callable[[str], None] | None = None) -> str:
    """Resolve the folder, with an optional exact-folder preflight for export."""
    if before_materialize is not None and not create:
        raise ValueError("meeting folder preflight requires materialization")

    # Stop starts the summary and document writers on separate threads.
    # Both must select the same destination even before a title exists.
    with _FOLDER_LOCK, _observe_resolve_pointer(session_dir) as (existing, fence_pointer):
        require_dev_meeting_folder(existing)
        if existing and not create:
            fence_pointer()
            return existing
        if before_materialize is not None:
            path = existing or meeting_dir(
                _session_started_at(session_dir), title,
                fallback=_short_id(session_dir), create=False,
                session_dir=session_dir)
            before_materialize(path)
            fence_pointer()
            os.makedirs(path, mode=0o700, exist_ok=True)
            if existing is None:
                _record(session_dir, path)
            return path
        if existing:
            fence_pointer()
            try:
                os.makedirs(existing, exist_ok=True)
            except OSError:
                pass
            return existing
        started_at = _session_started_at(session_dir)
        path = meeting_dir(
            started_at, title, fallback=_short_id(session_dir),
            create=create, session_dir=session_dir)
        _record(session_dir, path)
        return path


# A collision suffix `unique_dir` may have appended. Stripped before the
# untitled check below, so a folder that had to be uniquified is still
# recognised as untitled and still gets upgraded when its title arrives.
_SUFFIX = re.compile(r" \(\d+\)$")


def _is_untitled(path: str, session_dir: str) -> bool:
    """True when the folder was named from the session-id fallback, i.e. no
    real title was available when it was created."""
    base = _SUFFIX.sub("", os.path.basename(os.path.normpath(path)))
    return base.endswith(" " + safe_title(_short_id(session_dir)))


def retitle(session_dir: str, title: str) -> str | None:
    """Upgrade a still-untitled meeting folder now that the title is known.

    Returns the folder path (new or unchanged), or None if no folder exists.
    A folder that already carries a real title is left alone: the user may
    have opened, moved or linked it, and renaming twice would be worse than
    a slightly stale name.
    """
    with _FOLDER_LOCK:
        return _retitle(session_dir, title)


def _retitle(session_dir: str, title: str) -> str | None:
    current = recorded_dir(session_dir)
    require_dev_meeting_folder(current)
    if not current or not safe_title(title):
        return current
    if not _is_untitled(current, session_dir):
        return current
    target = unique_dir(
        os.path.dirname(current),
        folder_name(_session_started_at(session_dir), title,
                    _short_id(session_dir)),
        session_dir=session_dir)
    if target == current:
        return current
    import external_artifacts

    # Validate manifest completeness before changing the folder or pointer.
    external_artifacts.read_entries_strict(session_dir)
    try:
        os.rename(current, target)
    except OSError as exc:
        print(f"[meeting-folder] could not retitle {current!r}: {exc}",
              flush=True)
        return current
    _record(session_dir, target, strict=True)
    _repoint_manifest(session_dir, current, target)
    return target


def _repoint_manifest(session_dir: str, old_root: str, new_root: str) -> None:
    """Rewrite recorded external-artifact paths after a folder rename.

    Without this, `session_purge` would look for the meeting's documents at
    their pre-rename paths and silently leave every one of them behind -- the
    exact failure the manifest was built to prevent.
    """
    try:
        import external_artifacts
    except ImportError:                          # pragma: no cover - defensive
        return
    rows = external_artifacts.read_entries_strict(session_dir)
    if not rows:
        return
    changed = False
    for row in rows:
        path = row.get("path", "")
        if path.startswith(old_root + os.sep):
            row["path"] = new_root + path[len(old_root):]
            changed = True
    if not changed:
        return
    import json
    try:
        target = external_artifacts.manifest_path(session_dir)
        tmp = target + ".tmp"
        if os.name == "nt":  # the rename keeps this file's access list
            from windows_session_output import create_private_file

            create_private_file(tmp, fresh=True)
        with open(tmp, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False,
                                        sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        # 2026-08-22: rows carry meeting-identifying export paths. Same
        # privacy class as AU-06.
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            raise
        os.replace(tmp, target)
    except OSError:                              # publication is not complete
        raise
