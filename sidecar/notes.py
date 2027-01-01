"""P1 — meeting notes as an append-only event log.

Design constraints this file exists to satisfy, taken from the P1 checklist
items rather than invented here:

* `P1.002` canonical append / rebuild / torn tail — notes are an EVENT LOG,
  never an in-place mutable document. Current state is a pure reduction over
  the log, so a crash mid-write costs at most the last event, and a torn
  final line is discarded rather than corrupting everything before it.
* `P1.004` a personal note is excluded by default — visibility is a first
  class field with the SAFE default (personal), and promotion to shared is an
  explicit event, never an inferred one.
* `P1.005` evidence pins are sample spans, and a transcript edit that splits
  or merges the pinned utterance marks the pin STALE rather than silently
  redirecting it at different audio. A pin that quietly moves is worse than
  a pin that admits it no longer knows.
* `P1.007` deletion is real: a delete event tombstones the note and the
  reducer stops emitting its body, so what the UI shows matches what is
  actually retained.
* `P1.008` the markdown projection is sanitized — no script, no remote fetch.

Storage is one JSONL file per session, sitting beside that session's other
durable artifacts. Nothing here touches the recording path: notes are written
by the UI thread's command handler, and a notes failure must never affect
capture (see `NoteStoreError` handling at the call sites).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable

NOTES_SCHEMA_VERSION = 2
RICH_BODY_VERSION = 1
RICH_BODY_MAX_BYTES = 262144
RICH_BODY_MAX_NODES = 10000


def rich_body_text(value: Any) -> str:
    """Validate the small local Tiptap subset and project exact plain text.

    Paragraph separators and hard breaks are single newlines, including empty
    paragraphs. Text is literal: neither HTML nor markdown is interpreted.
    The grammar has a maximum depth of three (doc/paragraph/inline).
    """
    if (not isinstance(value, dict) or set(value) != {"version", "doc"}
            or type(value["version"]) is not int
            or value["version"] != RICH_BODY_VERSION):
        raise NoteValidationError("unsupported rich_body version or envelope")
    count = 0
    text_bytes = 0

    def project(node, expected):
        nonlocal count, text_bytes
        count += 1
        if count > RICH_BODY_MAX_NODES or not isinstance(node, dict):
            raise NoteValidationError("rich_body node limit or invalid node")
        kind = node.get("type")
        if not isinstance(kind, str) or kind not in expected:
            raise NoteValidationError("unsupported rich_body node")
        if kind == "text":
            if (set(node) - {"type", "text", "marks"}
                    or not isinstance(node.get("text"), str) or not node["text"]):
                raise NoteValidationError("invalid rich_body text")
            marks = node.get("marks", [])
            if not isinstance(marks, list) or len(marks) > 4:
                raise NoteValidationError("invalid rich_body marks")
            seen = set()
            for mark in marks:
                if (not isinstance(mark, dict) or set(mark) != {"type"}
                        or not isinstance(mark["type"], str)
                        or mark["type"] not in {"bold", "italic", "strike", "code"}
                        or mark["type"] in seen):
                    raise NoteValidationError("unsupported rich_body mark")
                seen.add(mark["type"])
            try:
                text_bytes += len(node["text"].encode("utf-8"))
            except UnicodeError as exc:
                raise NoteValidationError("invalid rich_body text encoding") from exc
            if text_bytes > RICH_BODY_MAX_BYTES:
                raise NoteValidationError("rich_body text limit exceeded")
            return node["text"]
        if kind == "hardBreak":
            if set(node) != {"type"}:
                raise NoteValidationError("invalid rich_body hardBreak")
            return "\n"
        if set(node) - {"type", "content"}:
            raise NoteValidationError("unsupported rich_body attributes")
        content = node.get("content", [])
        if not isinstance(content, list) or len(content) > RICH_BODY_MAX_NODES:
            raise NoteValidationError("invalid rich_body content")
        if kind == "doc":
            if not content:
                raise NoteValidationError("rich_body needs a paragraph")
            return "\n".join(project(child, {"paragraph"}) for child in content)
        return "".join(project(child, {"text", "hardBreak"}) for child in content)

    body = project(value["doc"], {"doc"})
    if len(json.dumps(value, ensure_ascii=False).encode("utf-8")) > RICH_BODY_MAX_BYTES:
        raise NoteValidationError("rich_body byte limit exceeded")
    return body


def _validate_rich_event(event: dict) -> None:
    if "rich_body" not in event:
        return
    if event.get("kind") not in {"note_created", "note_edited"}:
        raise NoteValidationError("rich_body only belongs to note text events")
    if event.get("body") != rich_body_text(event["rich_body"]):
        raise NoteValidationError("body does not match rich_body projection")

# Every event kind the reducer understands. An unknown kind is preserved in
# the log (forward compatibility with a newer build that wrote it) but ignored
# by this reducer rather than guessed at.
EVENT_KINDS = frozenset({
    "note_created",
    "note_edited",
    "note_deleted",
    "note_visibility_changed",
    "pin_added",
    "pin_removed",
    "pin_marked_stale",
})

# P1.004: the default is the private one. A note is personal until its author
# explicitly promotes it.
VISIBILITY_VALUES = ("personal", "shared")
DEFAULT_VISIBILITY = "personal"

ORIGIN_VALUES = ("human", "suggested")
DEFAULT_ORIGIN = "human"


class NoteStoreError(RuntimeError):
    """Raised for a genuine persistence failure the caller must surface.

    Deliberately distinct from a validation error: the UI treats this as
    "your text is still in the editor, we could not save it" (P1.006), never
    as a reason to drop the user's typing.
    """


class NoteValidationError(ValueError):
    """A malformed event. Never written to the log."""


@dataclass(frozen=True)
class EvidencePin:
    """A citation into the recorded audio, by SAMPLE SPAN.

    Sample offsets, not utterance ids: an utterance id is a mutable editorial
    construct that splitting and merging invalidates, whereas the samples a
    speaker actually produced are immutable. `utterance_id` is retained only
    to detect that the utterance it was created against has since changed.
    """

    pin_id: str
    channel: str
    audio_start: float
    audio_end: float
    utterance_id: str | None = None
    utterance_digest: str | None = None
    stale: bool = False
    stale_reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Note:
    note_id: str
    body: str = ""
    visibility: str = DEFAULT_VISIBILITY
    origin: str = DEFAULT_ORIGIN
    created_at: float = 0.0
    updated_at: float = 0.0
    deleted: bool = False
    pins: list[EvidencePin] = field(default_factory=list)
    rich_body: Any = None
    rich_body_read_only: bool = False

    def to_dict(self) -> dict:
        result = {
            "note_id": self.note_id,
            "body": "" if self.deleted else self.body,
            "visibility": self.visibility,
            "origin": self.origin,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "deleted": self.deleted,
            "pins": [pin.to_dict() for pin in self.pins],
        }
        if (self.rich_body is not None or self.rich_body_read_only) and not self.deleted:
            # JSON-native copying supports the depth accepted by our log
            # decoder; Python deepcopy consumes multiple frames per level.
            result["rich_body"] = json.loads(json.dumps(self.rich_body))
            result["rich_body_read_only"] = self.rich_body_read_only
        return result


def utterance_digest(text: str) -> str:
    """Identity of an utterance's TEXT, used to detect split/merge edits."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def _now() -> float:
    return time.time()


def new_event(kind: str, **payload) -> dict:
    if kind not in EVENT_KINDS:
        raise NoteValidationError(f"unknown note event kind: {kind!r}")
    note_id = payload.get("note_id")
    if not note_id or not isinstance(note_id, str):
        raise NoteValidationError("every note event needs a note_id")
    if kind == "note_visibility_changed":
        if payload.get("visibility") not in VISIBILITY_VALUES:
            raise NoteValidationError(
                f"visibility must be one of {VISIBILITY_VALUES}")
    if kind == "note_created":
        origin = payload.get("origin", DEFAULT_ORIGIN)
        if origin not in ORIGIN_VALUES:
            raise NoteValidationError(f"origin must be one of {ORIGIN_VALUES}")
    event = {
        "schema": NOTES_SCHEMA_VERSION,
        "event_id": uuid.uuid4().hex,
        "kind": kind,
        "at": _now(),
        **payload,
    }
    _validate_rich_event(event)
    return event


# --------------------------------------------------------------------------
# P1.002 — the reducer. Pure: (events) -> state. No I/O, no clock, no globals.
# --------------------------------------------------------------------------

def reduce_events(events: Iterable[dict]) -> dict[str, Note]:
    """Rebuild current note state from the whole log, in order.

    Deterministic and total: an event referring to a note that does not exist,
    or carrying a field this version does not understand, is skipped rather
    than raising -- a rebuild must never be the thing that stops a user
    reaching their own notes.
    """
    notes: dict[str, Note] = {}
    for event in events:
        if not isinstance(event, dict):
            continue
        kind = event.get("kind")
        note_id = event.get("note_id")
        if kind not in EVENT_KINDS or not note_id:
            continue
        at = float(event.get("at") or 0.0)

        if kind == "note_created":
            if note_id in notes:
                continue  # replayed create; the first one wins
            notes[note_id] = Note(
                note_id=note_id,
                body=str(event.get("body") or ""),
                visibility=(event.get("visibility")
                            if event.get("visibility") in VISIBILITY_VALUES
                            else DEFAULT_VISIBILITY),
                origin=(event.get("origin")
                        if event.get("origin") in ORIGIN_VALUES
                        else DEFAULT_ORIGIN),
                created_at=at,
                updated_at=at,
            )
            _read_rich_body(notes[note_id], event)
            continue

        note = notes.get(note_id)
        if note is None or note.deleted:
            # P1.007: nothing resurrects a deleted note. An edit arriving
            # after a delete (a slow client, a replayed queue) must not
            # bring the body back.
            continue

        if kind == "note_edited":
            # Old clients cannot flatten rich content; unknown future data is
            # recovery-only even when a current client supplies a replacement.
            if (note.rich_body is not None or note.rich_body_read_only) and (
                    note.rich_body_read_only or "rich_body" not in event):
                continue
            note.body = str(event.get("body") or "")
            _read_rich_body(note, event)
            note.updated_at = at
        elif kind == "note_deleted":
            note.deleted = True
            note.body = ""
            note.rich_body = None
            note.rich_body_read_only = False
            note.pins = []
            note.updated_at = at
        elif kind == "note_visibility_changed":
            visibility = event.get("visibility")
            if visibility in VISIBILITY_VALUES:
                note.visibility = visibility
                note.updated_at = at
        elif kind == "pin_added":
            pin = _pin_from_event(event)
            if pin is not None and not any(p.pin_id == pin.pin_id
                                           for p in note.pins):
                note.pins.append(pin)
                note.updated_at = at
        elif kind == "pin_removed":
            pin_id = event.get("pin_id")
            before = len(note.pins)
            note.pins = [p for p in note.pins if p.pin_id != pin_id]
            if len(note.pins) != before:
                note.updated_at = at
        elif kind == "pin_marked_stale":
            pin_id = event.get("pin_id")
            reason = str(event.get("stale_reason") or "transcript_changed")
            note.pins = [
                EvidencePin(**{**p.to_dict(), "stale": True,
                               "stale_reason": reason})
                if p.pin_id == pin_id else p
                for p in note.pins
            ]
            note.updated_at = at
    return notes


def _read_rich_body(note: Note, event: dict) -> None:
    if "rich_body" not in event:
        return
    try:
        _validate_rich_event(event)
    except NoteValidationError:
        # Retain unknown or malformed stored data verbatim for future recovery.
        note.rich_body_read_only = True
    else:
        note.rich_body_read_only = False
    note.rich_body = json.loads(json.dumps(event["rich_body"]))


def _pin_from_event(event: dict) -> EvidencePin | None:
    pin_id = event.get("pin_id")
    if not pin_id:
        return None
    try:
        start = float(event.get("audio_start"))
        end = float(event.get("audio_end"))
    except (TypeError, ValueError):
        return None
    if end < start:
        return None
    return EvidencePin(
        pin_id=str(pin_id),
        channel=str(event.get("channel") or "mic"),
        audio_start=start,
        audio_end=end,
        utterance_id=(str(event["utterance_id"])
                      if event.get("utterance_id") else None),
        utterance_digest=(str(event["utterance_digest"])
                          if event.get("utterance_digest") else None),
    )


# --------------------------------------------------------------------------
# P1.005 — pin lineage. A transcript edit must never silently redirect a pin.
# --------------------------------------------------------------------------

def stale_pins_for_utterance(
    notes: dict[str, Note], utterance_id: str, new_text: str,
) -> list[tuple[str, str]]:
    """Which pins a change to this utterance invalidates.

    Returns (note_id, pin_id) pairs whose recorded utterance digest no longer
    matches. The caller journals a `pin_marked_stale` event for each.

    The deliberate choice here: a split or merge does NOT remap the pin onto
    whichever fragment looks closest. There is no honest way to know which
    half the note's author meant, and a pin that quietly points at different
    audio than the author cited is a worse failure than one that says it no
    longer knows.
    """
    digest = utterance_digest(new_text)
    stale: list[tuple[str, str]] = []
    for note in notes.values():
        if note.deleted:
            continue
        for pin in note.pins:
            if pin.stale or pin.utterance_id != utterance_id:
                continue
            if pin.utterance_digest and pin.utterance_digest != digest:
                stale.append((note.note_id, pin.pin_id))
    return stale


# --------------------------------------------------------------------------
# P1.008 — sanitized markdown projection. No script, no remote fetch.
# --------------------------------------------------------------------------

# Anything that could execute or phone home when the projection is opened in
# a markdown viewer. Matched on the RAW body before any escaping, and neutered
# rather than merely escaped, so a viewer with lenient HTML handling cannot
# resurrect it.
_SCRIPT_BLOCK_RE = re.compile(
    r"<\s*(script|style|object|iframe)\b[^>]*>.*?<\s*/\s*\1\s*>",
    re.IGNORECASE | re.DOTALL)
_SCRIPTISH_RE = re.compile(
    r"<\s*(script|iframe|object|embed|link|meta|style|svg|img|video|audio)\b"
    r"[^>]*>", re.IGNORECASE)
_CLOSING_SCRIPTISH_RE = re.compile(
    r"<\s*/\s*(script|iframe|object|embed|link|meta|style|svg|video|audio)\s*>",
    re.IGNORECASE)
# javascript:, data:, vbscript: and remote schemes inside markdown links.
_DANGEROUS_URL_RE = re.compile(
    r"(?i)\]\(\s*(javascript|data|vbscript|file|https?|ftp)\s*:")
# Bare autolinks <https://...> and raw event handlers.
_AUTOLINK_RE = re.compile(r"(?i)<\s*(?:https?|ftp|file|data|javascript):[^>]*>")
_EVENT_HANDLER_RE = re.compile(r"(?i)\bon[a-z]+\s*=")
# Markdown image syntax fetches its src on render.
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")


def sanitize_markdown(text: str) -> str:
    """Strip everything that could execute or fetch when rendered."""
    out = text or ""
    out = _IMAGE_RE.sub(r"[image removed: \1]", out)
    # Remove the CONTENT of executable blocks, not just their tags: leaving
    # the body behind as bare text is harmless in a strict renderer but noisy,
    # and a lenient one could reassemble it.
    out = _SCRIPT_BLOCK_RE.sub("[script removed]", out)
    out = _SCRIPTISH_RE.sub("", out)
    out = _CLOSING_SCRIPTISH_RE.sub("", out)
    out = _AUTOLINK_RE.sub("[link removed]", out)
    out = _DANGEROUS_URL_RE.sub("](link removed:", out)
    out = _EVENT_HANDLER_RE.sub("data-removed=", out)
    return out


def render_notes_markdown(
    notes: dict[str, Note], *, include_personal: bool = False,
) -> str:
    """Project notes to markdown.

    P1.004: personal notes are EXCLUDED by default. The caller must opt in
    explicitly, which is what makes "personal" a real guarantee rather than a
    label.
    """
    visible = [
        note for note in notes.values()
        if not note.deleted
        and (include_personal or note.visibility == "shared")
    ]
    visible.sort(key=lambda n: (n.created_at, n.note_id))
    if not visible:
        return "# Notes\n\n_No notes._\n"

    lines = ["# Notes", ""]
    for note in visible:
        body = sanitize_markdown(note.body).strip()
        marker = "" if note.visibility == "shared" else " _(personal)_"
        suffix = "" if note.origin == "human" else " _(suggested)_"
        lines.append(f"## Note{marker}{suffix}")
        lines.append("")
        lines.append(body if body else "_(empty)_")
        lines.append("")
        for pin in note.pins:
            stale = " — STALE, transcript changed" if pin.stale else ""
            lines.append(
                f"- Evidence: {pin.channel} "
                f"{pin.audio_start:.2f}s–{pin.audio_end:.2f}s{stale}"
            )
        if note.pins:
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------
# Durable append-only store.
# --------------------------------------------------------------------------

class NoteStore:
    """One append-only JSONL log per session.

    Append is fsynced before it returns, so the UI can only report "saved"
    once the bytes are actually durable (P1.006 — unsaved text must never be
    silently lost, which starts with never CLAIMING a save that did not
    happen).
    """

    FILENAME = "notes.jsonl"

    def __init__(self, directory: str):
        self.directory = directory
        self.path = os.path.join(directory, self.FILENAME)

    def append(
        self, event: dict, *, expected_live_note_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict:
        if not os.path.isdir(self.directory):
            raise NoteStoreError(f"no session directory at {self.directory}")
        if self.FILENAME == NoteStore.FILENAME:
            # Validate against current state under the same process/thread lock
            # as the append. Subclass journals retain their own event contracts.
            from session_recovery import SessionPersistenceError, _journal_file_lock
            try:
                with _journal_file_lock(self.path):
                    _validate_rich_event(event)
                    if idempotency_key is not None and (
                            not isinstance(idempotency_key, str)
                            or not idempotency_key or len(idempotency_key) > 256):
                        raise NoteValidationError("invalid note idempotency key")
                    if "idempotency_key" in event and event["idempotency_key"] != idempotency_key:
                        raise NoteValidationError("note idempotency key must be supplied explicitly")
                    events = None
                    if idempotency_key is not None:
                        events = self.read_events()
                        for prior in events:
                            if prior.get("idempotency_key") == idempotency_key:
                                metadata = {"schema", "event_id", "at", "idempotency_key"}
                                if ({k: v for k, v in prior.items() if k not in metadata}
                                        != {k: v for k, v in event.items() if k not in metadata}):
                                    raise NoteValidationError("note idempotency key reused for different payload")
                                # A previous flush may have succeeded while fsync
                                # failed. Reestablish durability before ACKing a
                                # visible request; never rewrite or reappend it.
                                try:
                                    with open(self.path, "r+b") as handle:
                                        os.fsync(handle.fileno())
                                except OSError as exc:
                                    raise NoteStoreError(
                                        f"could not sync replayed note event: {exc}"
                                    ) from exc
                                return prior
                    if expected_live_note_id is not None:
                        if (not isinstance(expected_live_note_id, str)
                                or event.get("note_id") != expected_live_note_id):
                            raise NoteValidationError("note live-state guard does not match event")
                    if expected_live_note_id is not None or event.get("kind") == "note_edited":
                        state = reduce_events(events if events is not None else self.read_events())
                        note = state.get(event.get("note_id"))
                        if expected_live_note_id is not None and (note is None or note.deleted):
                            raise NoteValidationError("note no longer exists or was deleted")
                    if event.get("kind") == "note_edited":
                        if note and (note.rich_body is not None or note.rich_body_read_only) and (
                                note.rich_body_read_only or "rich_body" not in event):
                            raise NoteValidationError("rich note requires a supported rich-aware edit")
                    if idempotency_key is not None:
                        event = {**event, "idempotency_key": idempotency_key}
                    return self._append(event)
            except SessionPersistenceError as exc:
                raise NoteStoreError(f"could not lock notes: {exc}") from exc
        return self._append(event)

    def _append(self, event: dict) -> dict:
        line = json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n"
        try:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            # P1.006: disk-full lands here. Raising is the point -- the caller
            # keeps the user's text in the editor and shows a real failure,
            # instead of a false "saved".
            raise NoteStoreError(f"could not append note event: {exc}") from exc
        return event

    def read_events(self) -> list[dict]:
        """Read every well-formed event, discarding only a torn tail.

        P1.002: a crash during append can leave a final partial line. That
        line is dropped; everything before it is intact and still readable.
        A malformed line in the MIDDLE of the file is also skipped, but it is
        reported, because that is corruption rather than an interrupted write.
        """
        if not os.path.isfile(self.path):
            return []
        events: list[dict] = []
        try:
            with open(self.path, encoding="utf-8") as handle:
                lines = handle.readlines()
        except OSError as exc:
            raise NoteStoreError(f"could not read note log: {exc}") from exc

        last_index = len(lines) - 1
        for index, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                event = json.loads(stripped)
            except json.JSONDecodeError:
                if index == last_index and not line.endswith("\n"):
                    break  # torn tail from an interrupted append
                print(f"[notes] skipping corrupt event at line {index + 1} "
                      f"in {self.path}", flush=True)
                continue
            if isinstance(event, dict):
                events.append(event)
        return events

    def state(self) -> dict[str, Note]:
        return reduce_events(self.read_events())
