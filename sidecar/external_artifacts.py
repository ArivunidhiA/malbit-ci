"""A session's record of the files it wrote OUTSIDE its own directory.

Why this exists (2026-08-06 audit, S-1). FOUR End-of-Meeting writers project
meeting content into `~/Documents/Malbit/...`:

  * `notes_export.py`    -> <meeting folder>/Notes.md
  * `minutes.py`         -> <meeting folder>/<stem>.docx
  * `open_items.py`      -> <meeting folder>/<stem>.xlsx
    (driven from protocol_handlers' `open_items_export` branch)
  * `meeting_export.py`  -> <meeting folder>/Transcript.md, Summary.md

The S-1 checklist entry says "three". `meeting_export.py` is the fourth, and
it is the one that projects the TRANSCRIPT itself -- the most sensitive of the
four. It was already recording into this manifest; it was missing from every
list describing the problem, which is exactly how a writer ends up outside a
guard. `KNOWN_KINDS` below now names all five artifact kinds those four
writers produce, so the next such list is generated rather than remembered.

None of those filenames contains the session id, so `session_purge`'s
`<session_id>.*` matching could never find them: a user who deleted a meeting
kept, unknowingly, a readable copy of its content in their Documents folder --
a folder iCloud "Desktop & Documents" syncs by default. The consent screen
promises the meeting is kept "until you delete them", so that gap made the
promise unkeepable rather than merely incomplete.

The fix is a manifest instead of a naming convention. Every external write
appends its absolute path here, INSIDE the session directory, and purge reads
the manifest rather than guessing at names. A new external artifact class is
then covered the day it is written, by construction -- the same reasoning
`storage_sentinel.ROLE_IN_SCOPE` applies to in-session files.

Append-only JSONL, fsynced per line, because the manifest is only useful if it
survives the crash that happens between writing the artifact and sealing the
session. A manifest entry for a file that no longer exists is harmless (purge
skips it); a missing entry is the bug this module exists to prevent, so the
write ordering is deliberately artifact-first, manifest-second: a crash
between the two leaves an unrecorded file (the pre-existing behavior), never a
manifest pointing at a file that was never written.

## The audit half (2026-08-06 audit, S-1b)

Finding the files again closed the PURGE gap. It did not close the EXPORT one:
all four writers put meeting content in a user-visible folder without ever
asking `export_policy` whether that folder is a place meeting content may go.
`~/Documents` is the default, and on a Mac with iCloud "Desktop & Documents"
enabled `~/Documents` is a symlink into `~/Library/Mobile Documents/...` -- so
the transcript of a customer-programme meeting would be uploaded to Apple
within seconds of the meeting ending, with nothing in the app having said so.

`authorize()` below is the gate, and it lives here rather than in each writer
because this module is the one thing all four already import. A writer now
calls `authorize()` before it writes a byte and `record()` after, and the two
together mean: no external write happens without a classified destination and
an audit row, and no external write happens without being findable by purge.

This module never writes into a session's audio/transcript artifacts and is
safe to call from any thread; it does not import the sidecar's ML stack.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
import stat
import threading
import time

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None
try:
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - POSIX
    _msvcrt = None

MANIFEST_NAME = "external_artifacts.jsonl"

# The manifest is a control file consumed by purge, not an arbitrary export
# payload.  Keep every dimension bounded independently: the byte cap limits
# I/O and JSON decoding, the line cap prevents one giant record, and the two
# cardinality caps bound iteration even when the file is mostly blank or
# malformed.  A normal session writes only a handful of rows.
MANIFEST_MAX_BYTES = 4 * 1024 * 1024
MANIFEST_MAX_LINE_BYTES = 16 * 1024
MANIFEST_MAX_LINES = 20_000
MANIFEST_MAX_ENTRIES = 10_000
_MANIFEST_THREAD_LOCK = threading.RLock()


class ManifestIncompleteError(RuntimeError):
    """The complete manifest could not be inspected within its safety limits."""


class OwnershipConflictError(ManifestIncompleteError):
    """A frozen external destination no longer belongs to this producer."""


OWNERSHIP_SCHEMA = 1
_OWNERSHIP_KEYS = {
    "schema", "sha256", "size", "device", "inode", "uid", "token",
}


_WINDOWS = os.name == "nt"
# Windows opens in text mode otherwise: every digest and size here is of bytes.
_BINARY = getattr(os, "O_BINARY", 0)


def _exposed(info: os.stat_result, descriptor: int) -> bool:
    """True unless the file is owner-only: mode 0600, or the Windows DACL."""
    if not _WINDOWS:
        return stat.S_IMODE(info.st_mode) != 0o600
    from windows_session_output import require_private

    try:
        require_private(descriptor)
    except OSError:
        return True
    return False


def _private_create(path: str, flags: int) -> int:
    """``flags`` for ``os.open`` once an owner-only file exists (Windows)."""
    if not _WINDOWS or not flags & os.O_CREAT:
        return flags | _BINARY
    from windows_session_output import create_private_file

    if not create_private_file(path) and flags & os.O_EXCL:
        raise FileExistsError(path)
    return (flags & ~(os.O_CREAT | os.O_EXCL)) | _BINARY


def _file_identity(
    info: os.stat_result,
) -> tuple[int, int, int, int, int, int, int, int]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_nlink,
        info.st_uid,
        info.st_size,
        info.st_mtime_ns,
        # Windows: a path's st_ctime is the creation time, a handle's is not.
        info.st_birthtime_ns if _WINDOWS else info.st_ctime_ns,
    )


# The artifact kinds this manifest is expected to carry. Not enforced -- an
# unknown kind is recorded rather than refused, because refusing to record is
# the one failure mode that reintroduces the gap -- but listed so a reader
# knows what to expect and a test can assert coverage.
KNOWN_KINDS = ("notes_export", "minutes", "open_items", "transcript_export",
               "summary_export")

# What authorises each kind, and the two groups the kinds split into. This is
# the map that replaces `capability_granted=True`.
#
# ON-BY-DEFAULT PROJECTIONS -- notes, transcript, summary. Their own module
# checks the switch before running (`notes_export.enabled()`,
# `meeting_export.enabled()`), so the switch genuinely means "this artifact
# may be written", and reading it here is reading the user's own answer. A
# switched-off artifact therefore gets NO grant, and the gate refuses: the
# writer should not have run, and defence in depth costs nothing here.
#
# ON-DEMAND DOCUMENTS -- minutes, open items. Their switches
# (MALBIT_POST_MINUTES, MALBIT_POST_OPEN_ITEMS, both off by default) mean
# "schedule this automatically", NOT "this may be written". The generators are
# reachable without them: `post_job_retry`, `python minutes.py <session_dir>`,
# and the `open_items_export` command the owner presses in the app. Refusing
# on a switched-off flag would refuse a document the owner had just asked for,
# so for these the REQUEST is the grant -- and the recorded source says
# exactly that, rather than quietly reading as the same thing as a switch.
#
# A kind in neither group gets no derived grant and falls through to whatever
# the session's own consent record says -- absent a record, a denial. Unknown
# fails closed here, unlike in `record()`, because the two failure modes are
# opposite: an unrecorded write is unfindable, an unauthorised one is
# uncontrolled.
KIND_CONSENT = {
    "notes_export": ("notes", None),
    "transcript_export": ("documents", None),
    "summary_export": ("documents", None),
    "minutes": (None, "the owner asked this meeting to produce minutes"),
    "open_items": (None,
                   "the owner asked this meeting to produce an open-items "
                   "tracker"),
}

# The actor recorded for an automatic End-of-Meeting write. Distinguishable in
# the audit from the interactive `export_authorize` command's "owner", because
# "the owner clicked Export" and "the pipeline projected an artifact the owner
# had configured" are different events and an incident review needs to tell
# them apart.
EOM_ACTOR = "owner (end-of-meeting)"

# One authorization per (session, kind, destination) per sidecar run.
#
# The audited FACT is "this meeting's notes were exported to this destination,
# and the policy allowed it". The notes projection rewrites the same file on
# every post-meeting note edit; forty identical rows answer no question the
# first one did not, and `ExportAudit.record()` re-verifies the whole chain on
# every append, so an unbounded row-per-write would make the audit quadratic
# in exactly the artifact that is edited most.
#
# Only ALLOWs are remembered. A refusal is re-decided and re-recorded every
# time it is attempted, because nothing was authorised, and "did anything try
# to leave, and did the guard hold?" is the question refusals exist to answer.
# The key includes the path, so a meeting-folder retitle -- which moves every
# artifact -- re-authorizes against the new destination; and it includes the
# consent ANSWER, so a `deny()` made after something was already exported
# takes effect on the next write rather than at the next restart.
#
# (session id, kind, requested destination, resolved destination, export allowed?)
_authorized: set[tuple[str, str, str, str, bool]] = set()


def manifest_path(session_dir: str) -> str:
    return os.path.join(session_dir, MANIFEST_NAME)


def session_id_of(session_dir: str) -> str:
    """The id purge matches on, derived the way every other caller derives it."""
    return os.path.basename(os.path.normpath(str(session_dir)))


def _denied(context: dict) -> dict:
    """An in-memory copy of `context` with export withheld.

    Deliberately NOT persisted. Writing the denial down would turn "this one
    artifact is switched off" into a standing refusal for every other artifact
    of the meeting, and `decided()` would then make it permanent.
    """
    import session_context

    copy = dict(context or session_context.new_context())
    copy["consent"] = {**(copy.get("consent") or {}), "export": False}
    return copy


def consent_context(session_dir: str, kind: str):
    """The consent record THIS KIND of write is authorised by.

    Two rules, in this order, and the order is the whole point.

    A recorded NO always wins. An artifact switch is a weaker signal than an
    answer someone gave, and must never overwrite one.

    A recorded YES does NOT carry across kinds. `export` is a single scalar in
    `session_context`, so the obvious implementation -- short-circuit on
    `decided()` -- let the first writer's grant authorise every later one: once
    minutes had been exported, the transcript and the notes were allowed too,
    with `MALBIT_NOTES_EXPORT=0`, and the record attributed the transcript's
    export to "the owner asked this meeting to produce minutes". That defeats
    KIND_CONSENT above and misattributes provenance in the one place S-1b
    exists to make trustworthy. So every kind re-derives its own answer, and
    the persisted record only ever gains a grant, never supplies one.
    """
    import session_context

    if kind not in KIND_CONSENT:
        return _denied(session_context.load(session_dir))
    choice, source = KIND_CONSENT[kind]
    if choice is not None:
        import config

        if not config.artifact_enabled(choice):
            return _denied(session_context.load(session_dir))
        source = (f"the {choice!r} artifact was switched on for this meeting "
                  f"({config.ARTIFACT_FLAGS[choice]})")
    return session_context.grant_if_undecided(session_dir, "export", source=source)


def authorize(session_dir: str, path: str, kind: str, *,
              actor: str = EOM_ACTOR, at: float | None = None,
              expected_destination: str | None = None):
    """Classify and audit an external destination BEFORE a byte is written.

    Raises `export_policy.ExportRefused` when the destination is not one this
    meeting's content may go to. Callers must let that propagate to their own
    "never fatal" handler rather than catching it into a silent skip: a
    refusal is a thing the owner needs to see, because it means a document
    they expected does not exist.

    `destination_acknowledged` is deliberately NOT passed. These writers run
    without anyone looking at a dialog, so there is nobody to acknowledge that
    a folder syncs to Dropbox -- and manufacturing a per-destination
    acknowledgement on the user's behalf is precisely the auto-approval this
    gate exists to prevent. A risky destination therefore refuses, loudly,
    rather than exporting quietly.
    """
    import export_policy
    import session_context

    absolute = os.path.abspath(path)
    resolved = os.path.realpath(absolute)
    if expected_destination is not None and resolved != expected_destination:
        raise OSError("publication destination changed before authorization")
    context = consent_context(session_dir, kind)
    # The memo key carries the consent ANSWER, not just the destination. Keyed
    # on the destination alone, a `deny()` made after a meeting had already
    # exported something would not take effect until the sidecar restarted --
    # the gate would keep waving through the path it had already approved.
    # Consent is cheap to re-read (one small JSON); it is the audit chain's
    # verify-and-append that is worth skipping. Deliberately NOT keyed on
    # `consent_recorded_at`: that timestamp moves whenever any kind records a
    # grant, which would invalidate every other kind's memo and put the
    # per-write audit row back.
    key = (session_id_of(session_dir), kind, absolute, resolved,
           session_context.is_allowed(context, "export"))
    if key in _authorized:
        return None

    # B-2 (2026-08-06 audit): the first external artifact of a run is the
    # honest moment to say how much disk the saved meetings occupy — the
    # meeting that just ended added its own share, and the owner is looking at
    # its documents right now. At most one line per sidecar run, and it
    # deletes nothing.
    try:
        import session_purge

        session_purge.warn_once_if_pressured()
    except Exception:                            # noqa: BLE001 - never fatal
        pass

    entry = export_policy.authorize_export(
        absolute,
        audit=export_policy.ExportAudit(
            export_policy.default_audit_directory()),
        actor=actor,
        session_id=session_id_of(session_dir) or export_policy.SESSION_NONE,
        artifact=kind,
        at=time.time() if at is None else float(at),
        context=context,
        destination_acknowledged=False,
    )
    if entry.destination_path != resolved:
        raise OSError("publication destination changed during authorization")
    _authorized.add(key)
    return entry


def forget_authorizations() -> None:
    """Drop the per-run authorization memo.

    Exists for tests, which build a fresh sandbox per case and would otherwise
    inherit a previous case's ALLOW for the same session id and kind.
    """
    _authorized.clear()


@contextlib.contextmanager
def _manifest_transaction(session_dir: str):
    """Serialize manifest updates across threads and processes."""
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    with _MANIFEST_THREAD_LOCK:
        lock = manifest_path(session_dir) + ".lock"
        descriptor = os.open(lock, _private_create(lock, flags), 0o600)
        try:
            info = os.fstat(descriptor)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or _exposed(info, descriptor)
                    or (hasattr(os, "geteuid") and info.st_uid != os.geteuid())):
                raise OSError("manifest lock is not a regular file")
            if _fcntl is not None:
                _fcntl.flock(descriptor, _fcntl.LOCK_EX)
            elif _msvcrt is not None:
                if info.st_size == 0:
                    os.write(descriptor, b"\0")
                    os.fsync(descriptor)
                os.lseek(descriptor, 0, os.SEEK_SET)
                _msvcrt.locking(descriptor, _msvcrt.LK_LOCK, 1)
            else:
                raise OSError("manifest has no process-lock backend")
            yield None
        finally:
            if _fcntl is not None:
                _fcntl.flock(descriptor, _fcntl.LOCK_UN)
            elif _msvcrt is not None and os.fstat(descriptor).st_size:
                os.lseek(descriptor, 0, os.SEEK_SET)
                _msvcrt.locking(descriptor, _msvcrt.LK_UNLCK, 1)
            os.close(descriptor)




def record(session_dir: str, path: str, kind: str) -> bool:
    """Append `path` to the session's external-artifact manifest.

    Returns True when the manifest now carries the path (including when it
    already did -- recording is idempotent, so re-projecting a session's notes
    on every startup sweep does not grow the file without bound).

    NEVER raises. An unwritable manifest must not fail the export that just
    succeeded: the artifact on disk is the user's, and losing it to a
    bookkeeping error would be a worse outcome than an unrecorded write. A
    failure prints one line and returns False so the caller can log it.
    """
    try:
        with _manifest_transaction(session_dir) as budget:
            if budget is None:
                return _record_unlocked(session_dir, path, kind)
            return _record_unlocked(session_dir, path, kind, budget=budget)
    except (OSError, TypeError, UnicodeError, ValueError) as exc:
        print(f"[external-artifacts] could not record {path!r}: {exc}",
              flush=True)
        return False


def record_strict(session_dir: str, path: str, kind: str) -> None:
    """Record one external path or raise before a strict publisher mutates.

    Compatibility writers retain :func:`record`'s best-effort behavior.  A
    transactional writer cannot: publication without this durable purge
    ownership would create an artifact the product cannot later delete.
    """
    if not record(session_dir, path, kind):
        raise ManifestIncompleteError(
            f"external artifact manifest could not record {os.path.abspath(path)!r}"
        )
    rows, _bytes, _lines, complete, _identity = _read_bounded(session_dir)
    absolute = os.path.abspath(path)
    if not complete or not any(
        isinstance(row, dict)
        and row.get("path") == absolute
        and row.get("kind") == kind
        for row in rows
    ):
        raise ManifestIncompleteError(
            f"external artifact manifest lacks {absolute!r}"
        )


def _validate_ownership(value: object) -> dict:
    if not isinstance(value, dict) or set(value) != _OWNERSHIP_KEYS:
        raise ValueError("external artifact ownership schema is invalid")
    digest = value.get("sha256")
    token = value.get("token")
    if (
        value.get("schema") != OWNERSHIP_SCHEMA
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        or not isinstance(token, str)
        or not 32 <= len(token) <= 128
        or any(character not in "0123456789abcdef" for character in token)
    ):
        raise ValueError("external artifact ownership value is invalid")
    for key in ("size", "device", "inode", "uid"):
        item = value.get(key)
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError("external artifact ownership number is invalid")
    return value


def record_owned(
    session_dir: str,
    path: str,
    kind: str,
    *,
    sha256: str,
    size: int,
    device: int,
    inode: int,
    uid: int,
    token: str,
) -> None:
    """Durably bind a path claim to bytes and one producer-created inode.

    The path need not exist yet.  This lets a publisher bind the future final
    hardlink to an already-created private temporary inode before making the
    final name visible.  Purge deletes a bound row only while all of these
    values still match, so a human file that wins the name race is preserved.
    """
    absolute = os.path.abspath(path)
    ownership = _validate_ownership({
        "schema": OWNERSHIP_SCHEMA,
        "sha256": sha256,
        "size": size,
        "device": device,
        "inode": inode,
        "uid": uid,
        "token": token,
    })
    row = {"kind": kind, "ownership": ownership, "path": absolute}
    try:
        with _manifest_transaction(session_dir):
            rows, manifest_bytes, line_count, complete, identity = _read_bounded(
                session_dir)
            if not complete:
                raise ValueError("manifest exceeds its bounded read limits")
            same_path = [item for item in rows if item.get("path") == absolute]
            if same_path:
                if any(item == row for item in same_path):
                    return
                raise ValueError("external artifact path has conflicting ownership")
            if len(rows) >= MANIFEST_MAX_ENTRIES or line_count >= MANIFEST_MAX_LINES:
                raise ValueError("manifest entry limit reached")
            encoded = (json.dumps(
                row, ensure_ascii=False, sort_keys=True,
            ) + "\n").encode("utf-8")
            if (
                len(encoded) > MANIFEST_MAX_LINE_BYTES
                or manifest_bytes + len(encoded) > MANIFEST_MAX_BYTES
            ):
                raise ValueError("manifest ownership row exceeds its bounds")
            flags = os.O_RDWR | os.O_APPEND | getattr(os, "O_CLOEXEC", 0)
            flags |= getattr(os, "O_NOFOLLOW", 0)
            if identity is None:
                flags |= os.O_CREAT | os.O_EXCL
            descriptor = os.open(manifest_path(session_dir),
                                 _private_create(manifest_path(session_dir), flags), 0o600)
            with os.fdopen(descriptor, "ab") as handle:
                info = os.fstat(handle.fileno())
                opened_identity = _file_identity(info)
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_nlink != 1
                    or _exposed(info, handle.fileno())
                    or (hasattr(os, "geteuid") and info.st_uid != os.geteuid())
                    or (identity is not None and opened_identity != identity)
                    or (identity is None and info.st_size != 0)
                    or info.st_size != manifest_bytes
                ):
                    raise ValueError("manifest changed before ownership append")
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            if identity is None and not _WINDOWS:
                directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                directory_flags |= getattr(os, "O_CLOEXEC", 0)
                directory_flags |= getattr(os, "O_NOFOLLOW", 0)
                directory_descriptor = os.open(session_dir, directory_flags)
                try:
                    os.fsync(directory_descriptor)
                finally:
                    os.close(directory_descriptor)
    except (OSError, TypeError, UnicodeError, ValueError) as exc:
        raise ManifestIncompleteError(
            f"external artifact ownership could not commit for {absolute!r}"
        ) from exc


def _replace_projection_manifest(session_dir, rows, identity):
    lines = [(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()
             for row in rows]
    if max(map(len, lines)) > MANIFEST_MAX_LINE_BYTES or sum(map(len, lines)) > MANIFEST_MAX_BYTES:
        raise ManifestIncompleteError("updated manifest exceeds its limits")
    target = manifest_path(session_dir)
    temp = target + "." + secrets.token_hex(12) + ".tmp"
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(temp, _private_create(temp, flags), 0o600)
    info = os.fstat(fd)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.writelines(lines)
            handle.flush()
            os.fsync(handle.fileno())
            info = os.fstat(handle.fileno())
            if _exposed(info, handle.fileno()):
                raise ManifestIncompleteError("projection manifest is not private")
        if (_file_identity(os.lstat(target)) != identity
                or _file_identity(os.lstat(temp)) != _file_identity(info)):
            raise OwnershipConflictError("projection manifest changed")
        os.replace(temp, target)
        if not _WINDOWS:
            parent = os.open(session_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
    finally:
        with contextlib.suppress(FileNotFoundError):
            if os.path.samestat(os.lstat(temp), info):
                os.unlink(temp)


def refresh_projection(session_dir, path, kind, previous, ownership, publish):
    """Claim the staged Markdown before publication, restoring a failed refresh."""
    if kind not in {"transcript_export", "summary_export"}:
        raise ValueError("unexpected projection kind")
    with _manifest_transaction(session_dir):
        rows, _, _, complete, identity = _read_bounded(session_dir)
        matches = [row for row in rows if row["path"] == path]
        if not complete or matches != [{"path": path, "kind": kind, "ownership": previous}]:
            raise OwnershipConflictError("projection receipt changed")
        matches[0]["ownership"] = _validate_ownership(ownership)
        try:
            _replace_projection_manifest(session_dir, rows, identity)
            if not verify_owned_path(path, previous):
                raise OwnershipConflictError("projection changed before publication")
            publish()
        except Exception:
            # A directory sync can fail after the staged file is already visible.
            if not verify_owned_path(path, ownership):
                current, _, _, complete, identity = _read_bounded(session_dir)
                if complete and current == rows:
                    matches[0]["ownership"] = previous
                    _replace_projection_manifest(session_dir, rows, identity)
            raise


def verify_owned_path(path: str, ownership: object) -> bool:
    """Prove that ``path`` is still the exact producer-owned artifact.

    Purge uses this immediately before deletion.  A path-only manifest row is
    deliberately insufficient authority: names can be won or replaced by a
    human process after a publisher records them.
    """
    try:
        expected = _validate_ownership(ownership)
        flags = (
            os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        )
        descriptor = os.open(path, flags | _BINARY)
        try:
            before = os.fstat(descriptor)
            if (
                not stat.S_ISREG(before.st_mode)
                or before.st_nlink != 1
                or before.st_uid != expected["uid"]
                or before.st_dev != expected["device"]
                or before.st_ino != expected["inode"]
                or before.st_size != expected["size"]
            ):
                return False
            digest = hashlib.sha256()
            remaining = expected["size"]
            while remaining:
                chunk = os.read(descriptor, min(1024 * 1024, remaining))
                if not chunk:
                    return False
                remaining -= len(chunk)
                digest.update(chunk)
            if os.read(descriptor, 1):
                return False
            after = os.fstat(descriptor)
            return (
                _file_identity(before) == _file_identity(after)
                and digest.hexdigest() == expected["sha256"]
            )
        finally:
            os.close(descriptor)
    except (OSError, TypeError, ValueError):
        return False


def publish_owned_reservation(
    session_dir: str,
    reservation_path: str,
    destination: str,
    kind: str,
    *,
    sha256: str,
    size: int,
    token: str | None = None,
) -> dict:
    """Publish one private reservation without a path-claim race.

    ``reservation_path`` must be a private, producer-created regular file.
    Its inode is committed to the purge manifest before an exclusive hardlink
    installs the public name.  A crash after either step is restart-safe: the
    same reservation/claim is reused, and an unrelated file at the destination
    is never adopted or overwritten.
    """
    absolute = os.path.abspath(destination)
    reserved_ownership = None
    rows = read_entries_strict(session_dir)
    matching = [row for row in rows if row.get("path") == absolute]
    if matching:
        if len(matching) != 1 or matching[0].get("kind") != kind:
            raise OwnershipConflictError(
                f"external artifact path has conflicting ownership: {absolute!r}"
            )
        ownership = matching[0].get("ownership")
        if (
            isinstance(ownership, dict)
            and ownership.get("sha256") == sha256
            and ownership.get("size") == size
            and verify_owned_path(absolute, ownership)
        ):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(reservation_path)
            return ownership
        # Crash cutpoint after link(2), before the private reservation was
        # removed: both names still identify the one committed inode.
        try:
            current = os.lstat(absolute)
            reserved = os.lstat(reservation_path)
        except OSError:
            current = reserved = None
        if (
            isinstance(ownership, dict)
            and current is not None
            and reserved is not None
            and (current.st_dev, current.st_ino)
            == (reserved.st_dev, reserved.st_ino)
            == (ownership.get("device"), ownership.get("inode"))
            and current.st_nlink == 2
        ):
            os.unlink(reservation_path)
            if verify_owned_path(absolute, ownership):
                return ownership
        if (
            isinstance(ownership, dict)
            and not os.path.lexists(absolute)
            and ownership.get("sha256") == sha256
            and ownership.get("size") == size
            and (token is None or ownership.get("token") == token)
            and verify_owned_path(reservation_path, ownership)
        ):
            # Crash/order cutpoint after the durable claim, before link(2).
            reserved_ownership = ownership
        else:
            raise OwnershipConflictError(
                f"external artifact ownership is stale or conflicting: {absolute!r}"
            )

    if reserved_ownership is not None:
        ownership = reserved_ownership
    else:
        flags = (
            os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            descriptor = os.open(reservation_path, flags | _BINARY)
        except OSError as exc:
            raise ManifestIncompleteError(
                "external artifact reservation is unavailable") from exc
        try:
            before = os.fstat(descriptor)
            if (
                not stat.S_ISREG(before.st_mode)
                or before.st_nlink != 1
                or (hasattr(os, "geteuid") and before.st_uid != os.geteuid())
                or _exposed(before, descriptor)
                or before.st_size != size
            ):
                raise OwnershipConflictError(
                    "external artifact reservation is unsafe")
            digest = hashlib.sha256()
            remaining = size
            while remaining:
                chunk = os.read(descriptor, min(1024 * 1024, remaining))
                if not chunk:
                    raise ManifestIncompleteError(
                        "external artifact reservation is truncated")
                remaining -= len(chunk)
                digest.update(chunk)
            after = os.fstat(descriptor)
            if (
                _file_identity(before) != _file_identity(after)
                or digest.hexdigest() != sha256
            ):
                raise OwnershipConflictError(
                    "external artifact reservation changed")
            ownership = {
                "schema": OWNERSHIP_SCHEMA,
                "sha256": sha256,
                "size": size,
                "device": before.st_dev,
                "inode": before.st_ino,
                "uid": before.st_uid,
                "token": token or secrets.token_hex(32),
            }
        finally:
            os.close(descriptor)

    record_owned(session_dir, absolute, kind, **{
        key: ownership[key]
        for key in ("sha256", "size", "device", "inode", "uid", "token")
    })
    try:
        os.link(reservation_path, absolute,
                **({} if _WINDOWS else {"follow_symlinks": False}))
    except FileExistsError:
        # The only idempotent winner is the exact reservation inode.
        try:
            current = os.lstat(absolute)
            reserved = os.lstat(reservation_path)
        except OSError as exc:
            raise OwnershipConflictError(
                "external artifact destination collision") from exc
        if (current.st_dev, current.st_ino) != (reserved.st_dev, reserved.st_ino):
            raise OwnershipConflictError(
                "external artifact destination collision")
    if not _WINDOWS:
        parent_descriptor = os.open(
            os.path.dirname(absolute),
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
        try:
            os.fsync(parent_descriptor)
        finally:
            os.close(parent_descriptor)
    os.unlink(reservation_path)
    if not verify_owned_path(absolute, ownership):
        raise ManifestIncompleteError(
            "external artifact publication did not preserve ownership")
    return ownership




def _record_unlocked(session_dir: str, path: str, kind: str, *, budget=None) -> bool:
    try:
        absolute = os.path.abspath(path)
        rows, manifest_bytes, line_count, complete, identity = _read_bounded(
            session_dir
        )
        if not complete:
            raise ValueError("manifest exceeds its bounded read limits")
        if absolute in {row["path"] for row in rows}:
            return True
        if len(rows) >= MANIFEST_MAX_ENTRIES:
            raise ValueError("manifest entry limit reached")
        if line_count >= MANIFEST_MAX_LINES:
            raise ValueError("manifest line limit reached")
        row = {"path": absolute, "kind": kind}
        ownership = _ownership_snapshot_if_present(absolute)
        if ownership is not None:
            row["ownership"] = ownership
        encoded = (json.dumps(
            row,
            ensure_ascii=False, sort_keys=True,
        ) + "\n").encode("utf-8")
        if len(encoded) > MANIFEST_MAX_LINE_BYTES:
            raise ValueError("manifest row exceeds the line limit")
        if manifest_bytes + len(encoded) > MANIFEST_MAX_BYTES:
            raise ValueError("manifest byte limit reached")

        flags = os.O_RDWR | os.O_APPEND | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        if identity is None:
            # The bounded snapshot proved absence. O_EXCL makes a file that
            # appeared after that snapshot drift, not an adopted authority.
            flags |= os.O_CREAT | os.O_EXCL
        descriptor = os.open(manifest_path(session_dir),
                             _private_create(manifest_path(session_dir), flags), 0o600)
        with os.fdopen(descriptor, "ab") as handle:
            info = os.fstat(handle.fileno())
            opened_identity = _file_identity(info)
            if (not stat.S_ISREG(info.st_mode)
                    or info.st_nlink != 1
                    or _exposed(info, handle.fileno())
                    or (hasattr(os, "geteuid") and info.st_uid != os.geteuid())
                    or (identity is not None and opened_identity != identity)
                    or (identity is None and info.st_size != 0)
                    or info.st_size != manifest_bytes
                    or info.st_size + len(encoded) > MANIFEST_MAX_BYTES
                    or line_count >= MANIFEST_MAX_LINES
                    or len(rows) >= MANIFEST_MAX_ENTRIES):
                raise ValueError("manifest changed beyond its bounded limits")
            opened_rows, opened_bytes, opened_lines, opened_complete = (
                _read_open_descriptor(handle.fileno(), opened_identity)
            )
            if (
                not opened_complete
                or opened_bytes != manifest_bytes
                or opened_lines != line_count
                or opened_rows != rows
                or opened_bytes + len(encoded) > MANIFEST_MAX_BYTES
                or opened_lines >= MANIFEST_MAX_LINES
                or len(opened_rows) >= MANIFEST_MAX_ENTRIES
            ):
                raise ValueError("opened manifest exceeds its bounded limits")
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        return True
    except (OSError, TypeError, UnicodeError, ValueError) as exc:
        print(f"[external-artifacts] could not record {path!r}: {exc}",
              flush=True)
        return False


def _ownership_snapshot_if_present(path: str) -> dict | None:
    """Best-effort legacy-writer upgrade from path row to exact ownership."""
    flags = (
        os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(path, flags | _BINARY)
    except FileNotFoundError:
        return None
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or (hasattr(os, "geteuid") and before.st_uid != os.geteuid())
            or before.st_size > 512 * 1024 * 1024
        ):
            raise ValueError("external artifact is unsafe or oversized")
        digest = hashlib.sha256()
        remaining = before.st_size
        while remaining:
            chunk = os.read(descriptor, min(1024 * 1024, remaining))
            if not chunk:
                raise ValueError("external artifact is truncated")
            digest.update(chunk)
            remaining -= len(chunk)
        after = os.fstat(descriptor)
        if _file_identity(before) != _file_identity(after):
            raise ValueError("external artifact changed while recording")
        return {
            "schema": OWNERSHIP_SCHEMA,
            "sha256": digest.hexdigest(),
            "size": before.st_size,
            "device": before.st_dev,
            "inode": before.st_ino,
            "uid": before.st_uid,
            "token": secrets.token_hex(32),
        }
    finally:
        os.close(descriptor)


def _read_open_descriptor(
    descriptor: int, identity: tuple[int, int, int, int, int, int, int, int]
) -> tuple[list[dict], int, int, bool]:
    """Parse the bounded manifest from the descriptor whose identity was bound."""
    rows: list[dict] = []
    bytes_read = 0
    line_count = 0
    try:
        if _file_identity(os.fstat(descriptor)) != identity:
            return [], 0, 0, False
        duplicate = os.dup(descriptor)
        with os.fdopen(duplicate, "rb") as handle:
            handle.seek(0)
            while True:
                line = handle.readline(MANIFEST_MAX_LINE_BYTES + 1)
                if not line:
                    break
                bytes_read += len(line)
                line_count += 1
                if (bytes_read > MANIFEST_MAX_BYTES
                        or len(line) > MANIFEST_MAX_LINE_BYTES
                        or line_count > MANIFEST_MAX_LINES):
                    return [], bytes_read, line_count, False
                if not line.endswith(b"\n"):
                    return rows, bytes_read, line_count, False
                try:
                    decoded = line.strip().decode("utf-8")
                except UnicodeDecodeError:
                    return rows, bytes_read, line_count, False
                if not decoded:
                    return rows, bytes_read, line_count, False
                try:
                    row = json.loads(decoded)
                except (RecursionError, ValueError):
                    return rows, bytes_read, line_count, False
                row_path = row.get("path") if isinstance(row, dict) else None
                row_kind = row.get("kind") if isinstance(row, dict) else None
                if (
                    not isinstance(row_path, str)
                    or not row_path
                    or "\0" in row_path
                    or not os.path.isabs(row_path)
                    or not isinstance(row_kind, str)
                    or not row_kind
                    or len(row_kind) > 128
                ):
                    return rows, bytes_read, line_count, False
                if set(row) == {"path", "kind", "ownership"}:
                    try:
                        _validate_ownership(row["ownership"])
                    except ValueError:
                        return rows, bytes_read, line_count, False
                elif set(row) != {"path", "kind"}:
                    return rows, bytes_read, line_count, False
                if len(rows) >= MANIFEST_MAX_ENTRIES:
                    return [], bytes_read, line_count, False
                rows.append(row)
            if _file_identity(os.fstat(handle.fileno())) != identity:
                return [], bytes_read, line_count, False
    except OSError:
        return [], bytes_read, line_count, False
    return rows, bytes_read, line_count, True


def _read_bounded(
    session_dir: str,
) -> tuple[
    list[dict], int, int, bool,
    tuple[int, int, int, int, int, int, int, int] | None,
]:
    """Return bounded rows plus the exact regular-file identity inspected."""
    path = manifest_path(session_dir)
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return [], 0, 0, True, None
    except OSError:
        return [], 0, 0, False, None
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or (not _WINDOWS and stat.S_IMODE(info.st_mode) != 0o600)
        or (hasattr(os, "geteuid") and info.st_uid != os.geteuid())
        or info.st_size > MANIFEST_MAX_BYTES
    ):
        return [], 0, 0, False, None
    identity = _file_identity(info)

    descriptor: int | None = None
    try:
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags | _BINARY)
        if _WINDOWS and _exposed(info, descriptor):
            return [], 0, 0, False, None
        rows, bytes_read, line_count, complete = _read_open_descriptor(
            descriptor, identity
        )
    except OSError:
        return [], 0, 0, False, None
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return rows, bytes_read, line_count, complete, identity


def read(session_dir: str) -> list[dict]:
    """Every well-formed manifest row, in write order, within fixed limits.

    A torn, corrupt, or oversized manifest returns an empty compatibility
    result. Strict mutation callers use :func:`read_paths_strict`, which makes
    that incompleteness explicit so they cannot act on a trusted-looking
    prefix and then destroy the only remaining provenance.
    """
    rows, _, _, complete, _ = _read_bounded(session_dir)
    # Preserve the long-standing compatibility shape.  Strict authority
    # consumers use read_entries_strict() to receive ownership proofs.
    return [
        {"path": row["path"], "kind": row["kind"]}
        for row in rows
    ] if complete else []


def read_paths_strict(session_dir: str) -> list[str]:
    """Recorded paths, or raise when the complete control file is unavailable."""
    rows, _, _, complete, _ = _read_bounded(session_dir)
    if not complete:
        raise ManifestIncompleteError(
            "external-artifact manifest is incomplete or exceeds its limits"
        )
    paths: list[str] = []
    seen: set[str] = set()
    for row in rows:
        path = row["path"]
        if path not in seen:
            seen.add(path)
            paths.append(path)
    return paths


def read_entries_strict(session_dir: str) -> list[dict]:
    """Return the complete validated manifest, including ownership claims."""
    rows, _, _, complete, _ = _read_bounded(session_dir)
    if not complete:
        raise ManifestIncompleteError(
            "external-artifact manifest is incomplete or exceeds its limits"
        )
    return rows


def read_paths(session_dir: str) -> list[str]:
    """The recorded absolute paths, de-duplicated, in write order."""
    try:
        return read_paths_strict(session_dir)
    except ManifestIncompleteError:
        return []
