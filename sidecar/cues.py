"""sidecar/cues.py -- WP-1 (plan 09): the cue engine for the parallel live
deliverables feature.

Spec: docs/plans/2026-08-17/09-parallel-deliverables.md, section 9, "WP-1 --
Cue engine (S)", generalizing section 3.1's lexicons.

This module's `detect()` and `retraction_hits()` are pure, stateless,
CPU-only lexical/regex matching -- no GPU, no model calls, no network.
`note_final()` adds only in-memory bookkeeping plus an occasional off-thread
disk flush. 2026-08-20 (plan 09 section 4, WP-2 next step): its return value
now has ONE real consumer -- sidecar/main.py's call site passes whether this
final's hits were non-empty into open_items_note_final's `cue_hit` param,
which (only when MALBIT_DELIVERABLES=1) can trigger an open-items/decisions
pass earlier than the every-N-finals fallback would have. That is a scoped
slice of WP-2/WP-3, not the full multiplexed extractor plan 09 section 4
describes (no union D1-D5 schema, no sidecar/deliverables.py, no
self-audit/starvation handling) -- those remain unimplemented. With
MALBIT_DELIVERABLES=0 (default) this module's product behavior is unchanged:
detect() still runs unconditionally (no flag) purely for the hit/miss
recall-evidence logging plan 09 section 3.1 describes, and its result is
simply not read by anything. Its purpose right now is exactly what plan 09
section 3.1 says: "Every cue evaluation logs hit/miss per line -- that log
is the recall evidence for stage (b) [the deferred embedding classifier]."

Deliverable ids returned by detect():
     D1 -- follow-up actions
    D2 -- decisions

Korean matching is deliberately substring-on-morpheme, not word-boundary
matching -- eojeol spacing is unreliable in real transcripts (plan 09
section 3.1). This trades some false positives (budgeted, see the WP-1
acceptance test) for guaranteed recall on attached particles/endings like
"확인해야" or "체크밸브를".
"""

from __future__ import annotations

import json
import os
import re
import stat
import threading
import unicodedata
from typing import Iterable

import session_lifecycle

# --- Deliverable ids -----------------------------------------------------

D1 = "D1"  # follow-up actions
D2 = "D2"  # decisions

# --- Stage (a) lexicons (plan 09 section 3.1), shipped as data -----------
# Grow these lists from real-meeting misses; detect()'s logic should not
# need to change to add a phrase.

D1_KO_SUBSTR: tuple[str, ...] = (
    "까지",            # deadline particle
    "해야",             # must (해야 합니다 / 해야 돼요 / 해야겠)
    "하겠습니다", "할게요", "하도록 하겠",  # I/we will
    "부탁드립", "부탁해",  # please do
    "요청",             # request
    "조치",             # action
    "준비",             # prepare
    "마감",             # deadline
    "납기",             # due date
    "제출",             # submit
    "회신", "답변",       # reply
    "전달",             # forward
    "공유",             # share
    "확인 후",           # after checking
    "담당",             # person in charge
    "팔로업", "후속",      # follow-up
)

# Plan 09 section 3.1 lists "다음 주`/`이번 주`/`월요일`/`금요일` + `까지`
# (weekday deadlines)" -- a relative-week/weekday reference PAIRED WITH the
# deadline particle, not either alone. A bare "다음 주" ("next week") is
# usually just a time reference, not a commitment, and firing on it alone
# measurably cost a real false positive on the 17 Aug fixture (line 26:
# "다음 주에는 다시 나옵니다" -- descriptive, not a deadline). "까지" is
# already its own unconditional cue above, so this list only needs to gate
# the weekday word itself on 까지 co-occurring in the same line; it adds no
# additional trigger beyond bare 까지, only additional false-positive
# safety by requiring the same-line pairing the plan actually describes.
D1_KO_WEEKDAY_TERMS: tuple[str, ...] = ("다음 주", "이번 주", "월요일", "금요일")

# "주세요" only counts as a request/action cue when it is attached to (or
# immediately follows, across the single space of the standard Korean
# "-아/어 주세요" honorific-request construction) a verb -- a bare "주세요"
# on its own is too ambiguous to gate on. No morphological analyzer is used
# anywhere in this project's Korean matching (plan 09 section 3.1), so this
# is approximated as: a Hangul syllable immediately before it, or "해"
# optionally followed by one space. Covers both the glued form
# ("보내주세요") and the spaced form ("확인해 주세요" / "공유해 주세요").
D1_KO_JUSEYO_RE = re.compile(r"[가-힣]\s?주세요")

D1_EN_SUBSTR: tuple[str, ...] = (
    "we need to", "we have to", "you have to",
    "i'll ", "we'll ",
    "will send",
    "make sure", "follow up", "action item",
    "due ", "deadline",
    "take care of", "get back to",
    "owner", "responsible for", "asap",
)
D1_EN_PLEASE_RE = re.compile(r"please (send|check|confirm|share|review)")
D1_EN_BY_RE = re.compile(
    r"\bby (monday|tuesday|wednesday|thursday|friday|saturday|sunday"
    r"|next week|end of)\b"
)

D2_KO_SUBSTR: tuple[str, ...] = (
    "하기로",            # decided to -- the single highest-value KO morpheme
    "결정",             # decision
    "확정",             # finalized
    "합의",             # agreed
    "승인",             # approved
    "그렇게 하시죠", "그렇게 합시다",  # let's do that
    "진행하는 걸로", "진행하기로",     # we'll proceed with
    "변경하기로",          # decided to change
    "채택",             # adopted
)
D2_EN_SUBSTR: tuple[str, ...] = (
    "we decided", "let's go with", "let's decide", "agreed", "approved",
    "final decision", "confirmed", "we'll proceed with", "the plan is",
    "settled",
)

RETRACT_KO_SUBSTR: tuple[str, ...] = (
    "취소",             # cancel
    "안 하기로", "하지 않기로",  # decided not to
    "필요 없",           # not needed
    "보류",             # on hold
    "없던 걸로",          # as if it never happened
    "대신",             # instead
    "그게 아니라",         # actually no
    "빼기로",            # decided to drop
)
RETRACT_EN_SUBSTR: tuple[str, ...] = (
    "never mind", "cancel that", "scratch that", "we don't need",
    "on hold", "instead of", "changed our mind", "no longer",
    "drop that", "forget about",
)


# --- Normalization ---------------------------------------------------------

def _normalize(value: str | None) -> str:
    """NFC-normalize and fold typographic apostrophes to straight ones so
    "we don't need" / "we don’t need" both match. Never raises."""
    if not value:
        return ""
    text = unicodedata.normalize("NFC", value)
    return text.replace("’", "'")


def _any_substr(haystack: str, needles: Iterable[str]) -> bool:
    return any(needle in haystack for needle in needles)


def _matched_substr(haystack: str, needles: Iterable[str]) -> set[str]:
    return {needle for needle in needles if needle in haystack}


# --- Pure detectors ---------------------------------------------------------

def detect(text: str | None, translation: str | None) -> set[str]:
    """Return the subset of {D1, D2} whose lexicon matches TEXT or
    TRANSLATION -- whichever language the line happens to be in (plan 09
    section 3.1: "match on text and translation so a cue in either language
    fires"). Pure and stateless: no I/O, no GPU, no side effects, safe to
    call with any string or None. Cost target: < 0.5 ms per call (see
    eval/cues_bench.py-style measurement in the WP-1 test module)."""
    norm = _normalize(text) + "\n" + _normalize(translation)
    lower = norm.lower()

    weekday_deadline = ("까지" in norm and _any_substr(norm, D1_KO_WEEKDAY_TERMS))
    hits: set[str] = set()
    if (_any_substr(norm, D1_KO_SUBSTR)
            or weekday_deadline
            or D1_KO_JUSEYO_RE.search(norm)
            or _any_substr(lower, D1_EN_SUBSTR)
            or D1_EN_PLEASE_RE.search(lower)
            or D1_EN_BY_RE.search(lower)):
        hits.add(D1)
    if _any_substr(norm, D2_KO_SUBSTR) or _any_substr(lower, D2_EN_SUBSTR):
        hits.add(D2)
    return hits


def retraction_hits(text: str | None, translation: str | None) -> set[str]:
    """Return the set of literal retraction-cue phrases (KO+EN, as written
    in RETRACT_KO_SUBSTR/RETRACT_EN_SUBSTR) present in TEXT or TRANSLATION.
    Pure and stateless, same contract as detect(). Feeds the self-audit
    (WP-4) and Stop-reconciliation (WP-8) consumers -- neither is built yet,
    so today this is computed and counted but not acted on."""
    norm = _normalize(text) + "\n" + _normalize(translation)
    lower = norm.lower()
    return _matched_substr(norm, RETRACT_KO_SUBSTR) | _matched_substr(
        lower, RETRACT_EN_SUBSTR)


# --- Per-session hit/miss counters (in-memory + occasional durable flush) --
#
# Mirrors the existing _record_oi_validation_drops pattern
# (sidecar/main.py): accumulate in memory under a lock (cheap), and persist
# to <session_dir>/cue_stats.json only every _FLUSH_EVERY calls, off the
# calling thread, with an atomic os.replace write. This keeps the inline
# commit-path cost near-zero on every call except the rare flush, which
# never blocks the caller either.

_FLUSH_EVERY = 20
_STATS_FILENAME = "cue_stats.json"

_lock = threading.Lock()
_counters: dict[str, dict[str, int]] = {}
_flush_io_lock = threading.Lock()
_flushed_lines: dict[str, int] = {}
_flush_retry: set[str] = set()


def _blank_counters() -> dict[str, int]:
    return {"lines": 0, "hits": 0, "misses": 0, D1: 0, D2: 0, "retractions": 0}


def _session_dir_matches(session_id: str, session_dir: str) -> bool:
    """Reject ambiguous/mismatched destinations before any cue-stat write."""
    if (
        not isinstance(session_id, str)
        or not session_id
        or not isinstance(session_dir, str)
        or not session_dir
        or os.path.basename(os.path.normpath(session_dir)) != session_id
    ):
        return False
    try:
        metadata = os.lstat(session_dir)
        return (
            stat.S_ISDIR(metadata.st_mode)
            and not stat.S_ISLNK(metadata.st_mode)
            and os.path.basename(os.path.realpath(session_dir)) == session_id
        )
    except (OSError, TypeError, ValueError):
        return False


def _flush(
    session_id: str, session_dir: str, snapshot: dict[str, int]
) -> bool:
    """Publish a monotonic, purge-fenced snapshot for one exact session.

    The producer lease is acquired inside the background thread, so a purge
    that wins before the thread starts makes this a no-op rather than allowing
    ``cue_stats.json`` to resurrect the deleted session.  The I/O lock plus a
    current-counter re-snapshot prevents a delayed 20-line flush from
    overwriting a newer 40-line flush.
    """
    if not _session_dir_matches(session_id, session_dir):
        return False
    try:
        with session_lifecycle.artifact_producer(session_id):
            if not _session_dir_matches(session_id, session_dir):
                return False
            with _flush_io_lock:
                with _lock:
                    current = _counters.get(session_id)
                    if current is None:
                        return False
                    candidate = dict(current)
                    candidate_lines = int(candidate.get("lines", 0))
                    if candidate_lines < int(snapshot.get("lines", 0)):
                        candidate = dict(snapshot)
                        candidate_lines = int(candidate.get("lines", 0))
                    if candidate_lines <= _flushed_lines.get(session_id, -1):
                        return False
                path = os.path.join(session_dir, _STATS_FILENAME)
                temporary = (
                    path
                    + f".tmp.{os.getpid()}.{threading.get_ident()}"
                )
                try:
                    with open(temporary, "w", encoding="utf-8") as target:
                        json.dump(candidate, target)
                        target.flush()
                        os.fsync(target.fileno())
                    os.replace(temporary, path)
                finally:
                    try:
                        os.unlink(temporary)
                    except FileNotFoundError:
                        pass
                with _lock:
                    # Start may retire this generation while fsync/replace is
                    # in progress. Never resurrect a process-local key after
                    # its durable meeting state has been detached.
                    if session_id in _counters:
                        _flushed_lines[session_id] = max(
                            _flushed_lines.get(session_id, -1), candidate_lines
                        )
                        _flush_retry.discard(session_id)
                return True
    except (
        OSError,
        session_lifecycle.SessionPurged,
        session_lifecycle.SessionWorkBusy,
    ):
        with _lock:
            if session_id in _counters:
                _flush_retry.add(session_id)
        return False


def note_final(*, session_id: str | None, session_dir: str | None,
               text: str | None, translation: str | None) -> set[str]:
    """Call once per committed final from the live commit path (sidecar/
    main.py, next to open_items_note_final). Runs detect() +
    retraction_hits(), updates in-memory per-session hit/miss counters, and
    -- only every _FLUSH_EVERY calls for this session, off-thread -- persists
    them to <session_dir>/cue_stats.json.

    2026-08-20: the caller (sidecar/main.py) now reads this return value and
    feeds it into open_items_note_final's `cue_hit` param, which only acts on
    it when MALBIT_DELIVERABLES=1 -- see this module's own header docstring.
    The function itself is safe to call with a None session_dir (counters
    simply never reach disk)."""
    hits = detect(text, translation)
    retractions = retraction_hits(text, translation)

    key = session_id or "no-session"
    # A supplied directory is an assertion of durable ownership.  If it does
    # not bind to this exact identity, retain the pure detector result but do
    # not mutate counters or schedule a writer for the wrong meeting.
    if session_dir is not None and not _session_dir_matches(key, session_dir):
        return hits
    with _lock:
        counters = _counters.setdefault(key, _blank_counters())
        counters["lines"] += 1
        if hits:
            counters["hits"] += 1
        else:
            counters["misses"] += 1
        for deliverable_id in hits:
            counters[deliverable_id] = counters.get(deliverable_id, 0) + 1
        if retractions:
            counters["retractions"] += 1
        due = bool(session_dir) and (
            counters["lines"] % _FLUSH_EVERY == 0 or key in _flush_retry
        )
        snapshot = dict(counters) if due else None

    if snapshot is not None:
        try:
            threading.Thread(
                target=_flush,
                args=(key, session_dir, snapshot),
                daemon=True,
            ).start()
        except Exception:
            # Preserve a dirty marker so the very next committed final retries
            # instead of silently waiting for the next 20-line boundary.
            with _lock:
                if key in _counters:
                    _flush_retry.add(key)

    return hits


def flush_session(session_id: str, session_dir: str) -> bool:
    """Durably project the current tail at the final Stop boundary.

    Periodic 20-line checkpoints bound write amplification; this explicit
    final flush prevents short meetings and a 1-19-line tail from losing all
    cue recall evidence. It is intended for a worker thread, never the event
    loop directly.
    """
    if not _session_dir_matches(session_id, session_dir):
        return False
    with _lock:
        current = _counters.get(session_id)
        if current is None:
            return False
        snapshot = dict(current)
    return _flush(session_id, session_dir, snapshot)


def retire_session(session_id: str | None) -> None:
    """Release process-local counters for a meeting generation that ended.

    A delayed flush takes a fresh snapshot under the same lock and therefore
    becomes a no-op once the generation is retired. Durable ``cue_stats.json``
    remains in the session directory; only unbounded process-lifetime cache
    retention is removed here.
    """
    key = session_id or "no-session"
    with _lock:
        _counters.pop(key, None)
        _flushed_lines.pop(key, None)
        _flush_retry.discard(key)


def reset_counters_for_tests(session_id: str | None = None) -> None:
    """Test-only helper: clear in-memory counters so tests don't bleed
    counts across sessions/test cases via this module's shared dict."""
    with _lock:
        if session_id is None:
            _counters.clear()
            _flushed_lines.clear()
            _flush_retry.clear()
        else:
            key = session_id or "no-session"
            _counters.pop(key, None)
            _flushed_lines.pop(key, None)
            _flush_retry.discard(key)
