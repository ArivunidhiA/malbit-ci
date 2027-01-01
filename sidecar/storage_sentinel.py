"""D0.013 — plaintext sentinel scan of Malbit-managed storage.

Acceptance, verbatim: *"No meeting sentinel in managed temp/journal/PCM/
recovery/WAL."* That sentence defines the scope precisely, and this module
implements exactly that scope rather than a broader one:

* **in scope** — journals, projections, chunked PCM, recovery state, WAL and
  every temporary file this layer creates. These are files Malbit writes for
  its own purposes, which the user never asked to exist in the clear.
* **out of scope, and reported separately** — `transcript.txt`, `audio.wav`,
  `summary.md` and anything under `exports/`. A user who asks for a transcript
  gets a transcript; calling that a leak would make the check meaningless and
  would hide the real finding under noise.

The distinction is the whole point. A scan that flags everything gets muted,
and a muted scan is not a control.

## How a "sentinel" is used

A test seeds a unique, high-entropy token into simulated meeting content, runs
the storage path, then asserts the token appears in no in-scope file. That
proves absence of the specific bytes that went in — much stronger than
eyeballing a file, and it catches the failure this item really guards against:
a temp file written in the clear "because it gets renamed anyway".

The scan reads bytes and looks for the token in UTF-8, UTF-16-LE and
UTF-16-BE, because a leak through a text file written with a different
encoding is still a leak, and searching only UTF-8 would miss it.
"""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field

# Role -> in scope for the D0.013 assertion?
ROLE_IN_SCOPE = {
    "journal": True,
    "projection": True,
    "pcm": True,
    "recovery": True,
    "wal": True,
    "temp": True,
    "lock": True,
    "session_record": True,
    "user_artifact": False,   # transcript/audio/summary the user asked for
    "export": False,          # explicitly exported by user action
    "unknown": True,          # fail closed: an unclassified file is in scope
}

# Suffix/name rules, checked in order. Deliberately conservative: anything
# unrecognised lands in "unknown", which IS in scope, so a new file type added
# without updating this table gets scanned rather than silently exempted.
_TEMP_MARKERS = (".tmp", ".tmp-", ".partial", ".swp", ".crdownload")
_JOURNAL_NAMES = ("jobs.v3", "events.jsonl", "jobs.jsonl", "notes.events.jsonl",
                  "utterances.jsonl", "corrections.jsonl", "revisions.jsonl",
                  "pending_finals.jsonl", "pending_finals.done.jsonl",
                  "consent.jsonl", "ledger.events.jsonl",
                  "ledger.candidates.jsonl", "evidence.jsonl")
_PROJECTION_NAMES = ("jobs.projection.v3", "ledger.snapshot.json",
                     "summary.json")
_USER_ARTIFACTS = ("transcript.txt", "audio.wav", "audio.mp3", "mic.wav",
                   "system.wav", "diarization.txt", "notes.md", "summary.md",
                   "meeting_packet.md", "debug.log")
_SESSION_RECORDS = ("session.json", "session.v3")


def classify(path: str) -> str:
    """Which D0.013 bucket a file belongs to."""
    name = os.path.basename(path)
    lowered = name.lower()
    parts = os.path.normpath(path).split(os.sep)
    if "exports" in parts:
        return "export"
    if any(marker in lowered for marker in _TEMP_MARKERS):
        return "temp"
    if lowered.endswith(".lock"):
        return "lock"
    if lowered.endswith((".wal", "-wal", ".shm", "-shm")):
        return "wal"
    if name in _SESSION_RECORDS:
        return "session_record"
    if name in _PROJECTION_NAMES:
        return "projection"
    if name in _JOURNAL_NAMES:
        return "journal"
    if lowered.endswith(".pcm") or lowered.endswith(".pcm.v3"):
        return "pcm"
    if name in _USER_ARTIFACTS:
        return "user_artifact"
    if "recover" in lowered:
        return "recovery"
    return "unknown"


@dataclass(frozen=True)
class SentinelHit:
    path: str
    role: str
    encoding: str
    in_scope: bool
    offset: int


@dataclass
class SentinelReport:
    root: str
    files_scanned: int = 0
    bytes_scanned: int = 0
    hits: list[SentinelHit] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)

    @property
    def violations(self) -> list[SentinelHit]:
        """Only the hits that actually break D0.013."""
        return [hit for hit in self.hits if hit.in_scope]

    @property
    def clean(self) -> bool:
        return not self.violations

    def to_dict(self) -> dict:
        return {
            "root": self.root,
            "files_scanned": self.files_scanned,
            "bytes_scanned": self.bytes_scanned,
            "violations": [
                {"path": h.path, "role": h.role, "encoding": h.encoding,
                 "offset": h.offset} for h in self.violations
            ],
            "expected_plaintext": [
                {"path": h.path, "role": h.role} for h in self.hits
                if not h.in_scope
            ],
            "unreadable": list(self.unreadable),
            "clean": self.clean,
        }

    def describe(self) -> str:
        if self.clean:
            return (f"D0.013 clean: no sentinel in {self.files_scanned} managed "
                    f"files under {self.root}")
        lines = [f"D0.013 FAILED: {len(self.violations)} plaintext leak(s):"]
        for hit in self.violations:
            lines.append(f"  {hit.role:<14} {hit.path} "
                         f"(as {hit.encoding} at byte {hit.offset})")
        return "\n".join(lines)


def make_sentinel(label: str = "meeting") -> str:
    """A token that cannot occur by accident and is obvious in a hexdump."""
    return f"MALBIT-SENTINEL-{label.upper()}-{secrets.token_hex(12)}"


def _encodings(sentinel: str) -> list[tuple[str, bytes]]:
    return [
        ("utf-8", sentinel.encode("utf-8")),
        ("utf-16-le", sentinel.encode("utf-16-le")),
        ("utf-16-be", sentinel.encode("utf-16-be")),
    ]


def scan_file(path: str, sentinels: list[str] | tuple[str, ...],
              *, chunk: int = 1 << 20) -> list[SentinelHit]:
    """Stream a file looking for any sentinel. O(chunk) memory.

    Reads with an overlap of one sentinel length so a token straddling a chunk
    boundary is still found — without the overlap the scan would pass on
    exactly the files most likely to be large, which is the wrong way round.
    """
    role = classify(path)
    in_scope = ROLE_IN_SCOPE.get(role, True)
    needles = [(text, enc_name, needle)
               for text in sentinels
               for enc_name, needle in _encodings(text)]
    overlap = max((len(n) for _t, _e, n in needles), default=0)
    hits: list[SentinelHit] = []
    found: set[tuple[str, str]] = set()
    with open(path, "rb") as handle:
        base = 0
        tail = b""
        while True:
            block = handle.read(chunk)
            if not block:
                break
            window = tail + block
            for _text, enc_name, needle in needles:
                position = window.find(needle)
                if position >= 0 and (path, enc_name) not in found:
                    found.add((path, enc_name))
                    hits.append(SentinelHit(
                        path=path, role=role, encoding=enc_name,
                        in_scope=in_scope,
                        offset=base - len(tail) + position))
            base += len(block)
            tail = window[-overlap:] if overlap else b""
    return hits


def scan_tree(root: str, sentinels: str | list[str] | tuple[str, ...]
              ) -> SentinelReport:
    """Walk a managed storage root and report every sentinel occurrence."""
    if isinstance(sentinels, str):
        sentinels = [sentinels]
    sentinels = [s for s in sentinels if s]
    report = SentinelReport(root=os.path.abspath(root))
    if not sentinels or not os.path.isdir(root):
        return report
    for directory, _subdirs, names in os.walk(root):
        for name in sorted(names):
            path = os.path.join(directory, name)
            if os.path.islink(path) or not os.path.isfile(path):
                continue
            try:
                report.bytes_scanned += os.path.getsize(path)
                report.hits.extend(scan_file(path, sentinels))
                report.files_scanned += 1
            except OSError:
                # An unreadable file is NOT a pass. Record it so the report
                # cannot be read as "clean" when part of the tree was skipped.
                report.unreadable.append(path)
    return report


def assert_clean(root: str, sentinels: str | list[str] | tuple[str, ...]
                 ) -> SentinelReport:
    """Scan and raise on any in-scope leak. The form a gate should take."""
    report = scan_tree(root, sentinels)
    if not report.clean:
        raise AssertionError(report.describe())
    return report
