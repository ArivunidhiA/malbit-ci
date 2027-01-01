"""Self-learning glossary: variant clustering, inline-at-seal detection, the
cross-session confirmation gate, and confirm/reject routing.

Plan 14 (docs/plans/2026-08-19/14-self-learning-glossary.md), work packages
WP-G1-G3 and the term_variants half of WP-G5. Everything here is inert unless
MALBIT_TERM_LEARN=1 (checked by the one caller in session_recovery.py, not
re-checked here -- this module is a pure library, not a flag-reader).

Three things live in this one file rather than three, deliberately: WP-G1
(clustering), WP-G2 (mining + merge), and WP-G3 (the confirmation gate) are
all small, all operate on the same candidate-store shape, and none of them
has a product-facing surface of its own -- session_recovery.py's one seal-time
call and protocol_handlers.py's one confirm_candidate_term handler are the
only two callers, both outside this module.

Every write in this module targets `term_candidates.local.json` only -- never
a base glossary file. The glossary WRITES this module can trigger (via
confirm_candidate) go through terminology.py's own add_local_* functions,
which carry their own base-file-untouched guarantee independently.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import stat
import sys
import threading
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from malbit_config import glossary_override
from platform_paths import application_data_override

import terminology
import session_lifecycle
import generated_protocol

try:  # POSIX/macOS process lock.
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - exercised by Windows CI/package.
    _fcntl = None
try:  # Windows process lock.
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - exercised by macOS/Linux CI.
    _msvcrt = None

# Same single-syllable-class check learning/adopt.py and archive_regen.py use
# to decide which side of a term/translation pair is the Korean one.
_HANGUL_RE = re.compile(r"[가-힣ᄀ-ᇿ㄰-㆏]")

# --- storage location --------------------------------------------------

LOCAL_TERM_CANDIDATES_FILENAME = "term_candidates.local.json"
# v2 (2026-08-20, hotness ranking): added the per-candidate `last_seen`
# field (ISO 8601 UTC), stamped by _merge_cluster_into_store on every merge
# that reaches it. Purely additive -- _load_store has no version-gated
# migration logic today (nothing in this file branches on schema_version on
# read; _save_store always re-tags the current constant on write), so a v1
# file loads exactly as it always has and simply gains `last_seen` values as
# its candidates are next touched. A candidate read before it is ever
# touched again has no last_seen yet; _candidate_age_days below is the
# read-time fallback that keeps that safe (age_days=0.0 on first read, never
# "maximally stale").
STORE_SCHEMA_VERSION = 2
_STORE_THREAD_LOCK = threading.RLock()
STORE_MAX_BYTES = 8 * 1024 * 1024
STORE_MAX_TOP_LEVEL_ENTRIES = 32
STORE_MAX_CANDIDATES = 10_000
STORE_MAX_VARIANTS_PER_CANDIDATE = 256
STORE_MAX_SESSIONS_PER_CANDIDATE = 1_000
STORE_MAX_VARIANT_COUNTS_PER_CANDIDATE = 256
STORE_MAX_DIRECTORY_ENTRIES = 20_000
# JSON numbers cross into JavaScript on the review surface, so the durable
# generation must stay inside Number.MAX_SAFE_INTEGER.  Every successful
# candidate-store publish advances it exactly once; a legacy store with no
# revision is generation zero.
STORE_MAX_REVISION = (1 << 53) - 1
# Product-owner requirement: the proposal inbox stays deliberately small.
# This is server-owned as well as renderer-owned so reconnect can never ship
# an unbounded local history over the websocket.
PENDING_CANDIDATE_SNAPSHOT_LIMIT = 20
# The fixed card count is not, by itself, a wire bound: one locally damaged
# sample/canonical string can still make a 20-card snapshot exceed the shared
# 1 MiB protocol ceiling. Reserve the largest permitted request identity while
# sizing here because protocol_handlers adds it after this function returns.
PENDING_CANDIDATE_REQUEST_ID_MAX = 128

# Sample lines kept per candidate for human review context -- matches
# learning/harvest.py's own _MAX_SAMPLES exactly (§6: "matching harvest.py's
# existing cap").
MAX_SAMPLES = 3

# §7: "the already-shipped, already-numerically-considered gate constants
# from learning/adopt.py's MIN_SESSIONS=2 / MIN_COUNT=2 (the '2x/2-sessions
# rule', lines 35-36)". Mirrored here (with this comment) rather than
# imported: adopt.py lives in the sibling learning/ package, and importing an
# external module into this seal-time hot path for two integers is a bigger
# blast-radius change than duplicating two well-commented constants. Keep in
# sync with learning/adopt.py:35-36 if either changes.
MIN_SESSIONS = 2
MIN_COUNT = 2


def _override_glossary_dir() -> str:
    """Mirrors terminology._override_glossary_dir() exactly (same env-var
    fallback chain), duplicated rather than imported because that function is
    private to terminology.py and this module's own file (term_candidates.
    local.json) is not a terminology.py-owned category -- it is this plan's
    own store, living alongside the glossary overrides only because that is
    the one machine-private, gitignored, non-manifest-pinned directory this
    codebase already has."""
    explicit = glossary_override()
    if explicit:
        return explicit
    app_support = application_data_override()
    if app_support:
        return os.path.join(app_support, "glossary")
    return os.path.join(os.path.dirname(__file__), "..", "glossary")


def local_term_candidates_path() -> str:
    return os.path.join(_override_glossary_dir(), LOCAL_TERM_CANDIDATES_FILENAME)


class CandidateStoreError(ValueError):
    """A candidate control store is malformed or outside its safety bounds."""


def _assert_no_candidate_store_temporaries(path: str) -> None:
    directory = os.path.dirname(path) or "."
    prefix = f".{os.path.basename(path)}."
    try:
        with os.scandir(directory) as entries:
            for count, entry in enumerate(entries, start=1):
                if count > STORE_MAX_DIRECTORY_ENTRIES:
                    raise CandidateStoreError(
                        "candidate-store directory exceeds its entry limit"
                    )
                if entry.name.startswith(prefix):
                    raise CandidateStoreError(
                        f"candidate store has an unpublished snapshot {entry.name!r}"
                    )
    except FileNotFoundError:
        return
    except CandidateStoreError:
        raise
    except OSError as error:
        raise CandidateStoreError(
            f"candidate-store inventory cannot be read: {error}"
        ) from error


def _load_store_strict(
    path: str, *, reject_temporaries: bool = False
) -> dict[str, Any]:
    if reject_temporaries:
        _assert_no_candidate_store_temporaries(path)
    descriptor: int | None = None
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    try:
        before = os.lstat(path)
        if not stat.S_ISREG(before.st_mode):
            raise CandidateStoreError("candidate store is not a regular file")
        if before.st_size > STORE_MAX_BYTES:
            raise CandidateStoreError("candidate store exceeds the byte limit")
        descriptor = os.open(path, flags)
        info = os.fstat(descriptor)
        if (
            info.st_dev != before.st_dev
            or info.st_ino != before.st_ino
            or info.st_mode != before.st_mode
            or info.st_size != before.st_size
        ):
            raise CandidateStoreError("candidate store changed before bounded read")
        with os.fdopen(descriptor, "rb") as source:
            descriptor = None
            payload = source.read(STORE_MAX_BYTES + 1)
        if len(payload) > STORE_MAX_BYTES:
            raise CandidateStoreError("candidate store exceeds the byte limit")
        data = json.loads(payload)
    except (CandidateStoreError, FileNotFoundError):
        raise
    except (OSError, RecursionError, UnicodeError, ValueError) as error:
        raise CandidateStoreError(f"candidate store cannot be read: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)

    return _validate_store(data)


def _validate_store(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict) or len(data) > STORE_MAX_TOP_LEVEL_ENTRIES:
        raise CandidateStoreError("candidate store root is invalid or too large")
    candidates = data.get("candidates")
    if not isinstance(candidates, dict) or len(candidates) > STORE_MAX_CANDIDATES:
        raise CandidateStoreError("candidate collection is invalid or too large")
    revision = data.get("revision", 0)
    if (
        type(revision) is not int
        or revision < 0
        or revision > STORE_MAX_REVISION
    ):
        raise CandidateStoreError("candidate store revision is invalid")
    for candidate in candidates.values():
        if not isinstance(candidate, dict):
            raise CandidateStoreError("candidate row is not an object")
        dimensions = (
            ("variants", list, STORE_MAX_VARIANTS_PER_CANDIDATE),
            ("sessions", list, STORE_MAX_SESSIONS_PER_CANDIDATE),
            ("samples", list, MAX_SAMPLES),
            ("variant_counts", dict, STORE_MAX_VARIANT_COUNTS_PER_CANDIDATE),
        )
        for name, expected_type, maximum in dimensions:
            value = candidate.get(name, expected_type())
            if not isinstance(value, expected_type) or len(value) > maximum:
                raise CandidateStoreError(
                    f"candidate {name} is invalid or exceeds its entry limit"
                )
    return data


def _load_store(path: str) -> dict[str, Any]:
    """Load the soft cache, preserving its historical fail-empty contract.

    This helper is read-only convenience only.  A read/modify/write path must
    use ``_load_store_for_mutation``: treating a present-but-damaged control
    store as empty and then publishing that empty-derived snapshot would erase
    accumulated evidence and prior owner decisions.
    """
    try:
        return _load_store_strict(path)
    except (FileNotFoundError, OSError, ValueError):
        return {"schema_version": STORE_SCHEMA_VERSION, "candidates": {}}


def _load_store_for_mutation(path: str) -> dict[str, Any]:
    """Load authoritative state for a read/modify/write transaction.

    A genuinely absent file is the one valid empty-store initialization case.
    Any existing file that is malformed, oversized, unsafe, or races the
    bounded read remains untouched and fails closed instead of being replaced
    by a snapshot derived from invented empty state.
    """
    try:
        return _load_store_strict(path)
    except FileNotFoundError:
        return {"schema_version": STORE_SCHEMA_VERSION, "candidates": {}}


def _save_store_unlocked(path: str, store: dict[str, Any]) -> int:
    published = dict(store)
    published["schema_version"] = STORE_SCHEMA_VERSION
    revision = published.get("revision", 0)
    if type(revision) is not int or revision < 0 or revision >= STORE_MAX_REVISION:
        raise CandidateStoreError("candidate store revision cannot advance")
    revision += 1
    published["revision"] = revision
    _validate_store(published)
    encoded = (
        json.dumps(published, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")
    if len(encoded) > STORE_MAX_BYTES:
        raise CandidateStoreError("candidate store exceeds the byte limit")
    terminology._atomic_write_json(path, published)
    store["schema_version"] = STORE_SCHEMA_VERSION
    store["revision"] = revision
    return revision


@contextlib.contextmanager
def _store_transaction(path: str):
    """Serialize one candidate-store transaction across threads/processes.

    Atomic replace prevents torn JSON, but it does not make load/modify/save
    atomic: two seal workers could both read revision N and the later replace
    would erase the other meeting's evidence.  The stable sibling ``.lock``
    inode survives store replacement and protects the whole transaction.
    """
    canonical = os.path.realpath(path)
    parent = os.path.dirname(canonical) or "."
    os.makedirs(parent, mode=0o700, exist_ok=True)
    lock_path = canonical + ".lock"
    with _STORE_THREAD_LOCK:
        descriptor = os.open(
            lock_path,
            os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0),
            0o600,
        )
        try:
            if _fcntl is not None:
                _fcntl.flock(descriptor, _fcntl.LOCK_EX)
            elif _msvcrt is not None:
                if os.fstat(descriptor).st_size == 0:
                    os.write(descriptor, b"\0")
                    os.fsync(descriptor)
                os.lseek(descriptor, 0, os.SEEK_SET)
                _msvcrt.locking(descriptor, _msvcrt.LK_LOCK, 1)
            else:  # Never silently fall back to an unprotected RMW.
                raise OSError("candidate store has no process-lock backend")
            yield
        finally:
            try:
                if _fcntl is not None:
                    _fcntl.flock(descriptor, _fcntl.LOCK_UN)
                elif _msvcrt is not None:
                    os.lseek(descriptor, 0, os.SEEK_SET)
                    _msvcrt.locking(descriptor, _msvcrt.LK_UNLCK, 1)
            finally:
                os.close(descriptor)


def _save_store(path: str, store: dict[str, Any]) -> int:
    """Atomically publish a caller-owned snapshot under the process lock.

    Production read/modify/write APIs hold ``_store_transaction`` themselves
    and call ``_save_store_unlocked`` so their earlier read shares this lock.
    This wrapper keeps direct maintenance/test callers from publishing two
    snapshots concurrently, though they should prefer a transactional API.
    """
    with _store_transaction(path):
        return _save_store_unlocked(path, store)


def _utc_now() -> str:
    """ISO 8601 UTC timestamp, seconds precision.

    Mirrors terminology._utc_now() exactly, duplicated rather than imported
    for the same reason as _override_glossary_dir() above: that helper is
    private to terminology.py, and this module's own established convention
    is to duplicate small private helpers rather than reach across the
    module boundary for them.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class CandidateError(ValueError):
    """A term_candidate id or confirm/reject action was invalid. The message
    is shown to the user, same convention as terminology.LiveTermError."""


# --- WP-G1: variant clustering ------------------------------------------

# §2.2: "ratio >= 0.82 for Latin, adjusted for the shorter average length of
# Hangul tokens ... treat both thresholds as provisional pending WP-G1's own
# real-session evaluation, not asserted as final here." WP-G7 (§8) is that
# real-session pass; see MASTER_CHECKLIST_2026-08-06.md's Wave 6 section for
# what it found.
SIMILARITY_THRESHOLD = {
    "acronym": 0.82,
    "proper_noun": 0.82,
    "hangul": 0.72,
}
_DEFAULT_SIMILARITY_THRESHOLD = 0.82


def _char_sim(a: str, b: str) -> float:
    """Levenshtein-ratio character similarity, 0..1.

    Duplicated from learning/mine.py:37-47 (`_char_sim`) rather than
    imported, per Plan 14 WP-G1's own sanctioned fallback ("duplicate with a
    comment if extraction proves awkward across the sidecar/<->learning
    module boundary"). Importing across that boundary would mean adding
    learning/ to sys.path from inside the live sidecar process for one small
    DP function; this file already crosses that boundary once, for the
    mining functions proper (see _import_learning_miners), where reuse of
    genuinely non-trivial logic earns the risk. This one does not. Keep in
    sync with learning/mine.py:37-47 if either changes materially.
    """
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 1.0
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cur[j] = min(
                prev[j] + 1, cur[j - 1] + 1,
                prev[j - 1] + (0 if a[i - 1] == b[j - 1] else 1),
            )
        prev = cur
    return 1.0 - prev[lb] / max(la, lb)


def cluster_variants(counter: "Counter[str]", *, kind: str) -> list[dict[str, Any]]:
    """Group near-duplicate surface forms of one candidate term together.

    §2.2. Pure function over one kind's already-mined Counter -- never
    called across kinds (an acronym counter and a hangul counter are never
    compared to each other) and, by construction of WP-G2's one call per
    session, never across sessions either: the §2.2 point-4 guardrail
    ("cluster members must co-occur in the same session at least once") is
    satisfied structurally by this function only ever seeing one session's
    candidates at a time, rather than needing an extra parameter to enforce
    it -- two similar-looking terms that only ever appear in DIFFERENT
    sessions are never passed to the same call, so they can never merge.

    Returns one dict per cluster: {"kind", "canonical", "variants" (all
    members, canonical first, most-frequent-first among the rest), "count"
    (summed across the cluster)}.
    """
    threshold = SIMILARITY_THRESHOLD.get(kind, _DEFAULT_SIMILARITY_THRESHOLD)
    # Most-frequent-first seed order: a real term's most common spelling is
    # the most representative seed for its own cluster, and processing order
    # only matters for tie-breaking anyway (complete linkage below is
    # order-independent in which items end up together, just not in which
    # cluster object collects them first).
    terms = sorted((t for t in counter.keys() if t), key=lambda t: (-counter[t], t))

    # WP-G7 (real-session pass, 2026-08-20): the first cut of this function
    # used union-find (transitive closure) -- if A~B and B~C both clear the
    # threshold, A and C end up in one cluster even if A and C themselves
    # are nowhere near similar. Real meeting transcripts hit this: "얘기하고"
    # (0.75 similar to "연기하고") transitively absorbed "연결하고" even
    # though "얘기하고"<->"연결하고" is only 0.50 similar -- three genuinely
    # different words in one cluster. Complete linkage (a candidate may only
    # join a cluster if it clears the threshold against EVERY member already
    # in it, not just one) is the direct, minimal fix for exactly this
    # chaining failure mode -- still the same O(n^2) comparison budget, still
    # deterministic, and it is what §2.2 point 4's own "guardrail against
    # over-clustering" language was already asking for, just not yet
    # implemented that strictly.
    clusters: list[list[str]] = []
    for term in terms:
        for cluster in clusters:
            if all(_char_sim(term, member) >= threshold for member in cluster):
                cluster.append(term)
                break
        else:
            clusters.append([term])

    result = []
    for members in clusters:
        ordered = sorted(members, key=lambda t: (-counter[t], t))
        result.append({
            "kind": kind,
            "canonical": ordered[0],
            "variants": ordered,
            "variant_counts": {m: counter[m] for m in members},
            "count": sum(counter[m] for m in members),
        })
    # Deterministic order: most-supported cluster first.
    result.sort(key=lambda c: (-c["count"], c["canonical"]))
    return result


# --- WP-G2: inline-at-seal detection ------------------------------------

def _learning_dir() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "learning")


def _import_learning_miners():
    """Import the existing, unmodified miners from the sibling learning/
    package. §1.4/§1.6: term_mining.py and mine.py are pure, dependency-free
    modules (only `re`/`collections`), so adding learning/ to sys.path here
    costs nothing beyond the two module objects. Raises ImportError/OSError
    on any failure; the one caller (detect_and_merge_session) treats that as
    "nothing to mine this session" rather than letting it propagate -- the
    seal path must never fail because a sibling directory moved."""
    learning_dir = _learning_dir()
    if learning_dir not in sys.path:
        sys.path.insert(0, learning_dir)
    import term_mining  # noqa: E402
    import mine  # noqa: E402
    return term_mining, mine


_EN_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def _known_terms() -> set[str]:
    """The current, effective (base + local) glossary vocabulary, so mining
    only ever surfaces genuinely new terms -- same purpose as
    learning/harvest.py::load_known, sourced from the live engine's own
    loaders instead of re-reading files harvest.py's own way, since this
    runs inside the sidecar process where those loaders are already the
    single source of truth."""
    term_mining, _mine = _import_learning_miners()
    return term_mining.build_known_set(
        protected=terminology.load_protected_terms(),
        domain=terminology.load_domain_glossary(),
        user_dict=terminology.load_user_dictionary(),
        user_vocab=terminology.load_user_vocabulary(),
    )


def _mine_transcript(entries: list[dict]) -> dict[str, "Counter[str]"]:
    """Run the in-scope miners over one session's parsed transcript entries.

    Every miner is called at its most permissive count (min_count=1 for the
    Hangul miner, which defaults to 2) so a single-session singleton is not
    silently dropped before it has a chance to accumulate across sessions --
    §7's MIN_SESSIONS/MIN_COUNT gate is where recurrence is actually
    enforced, not here.

    2026-08-20 (red-team finding, confirmed real): `term_mining.
    extract_proper_noun_candidates` is DELIBERATELY NOT called here anymore.
    Its regex (`_PROPER = r"\\b([A-Z][a-z]+(?:\\s+[A-Z][a-z]+){1,3})\\b"`,
    learning/term_mining.py) is exactly the shape of a person's full name --
    e.g. a two-word Title-Case name -- and has no way to distinguish a name
    from a genuine part/project name; it already produced real name-shaped
    candidates in this session's own real-data mining runs (real full names,
    real first names). That directly violates the product owner's explicit
    instruction this session: mine vocabulary/pronunciation patterns, never
    names. There is no reliable name-exclusion mechanism in this codebase
    (no roster, no NER model, no name dictionary) to safely re-enable this
    with, so it stays off rather than shipping a plausible-looking
    half-safeguard. `termLearningSlice.ts`'s own comment ("this pipeline has
    no name-guessing feature at all") is the intended contract; this is what
    actually makes that true. `extract_acronym_candidates` is unaffected and
    stays in scope -- it requires >= 2 uppercase letters (learning/
    term_mining.py's own comment), which an ordinary Title-Case name can
    never satisfy. A synthetic code such as AX7 can qualify, while a title-case name cannot.
    (2026-08-21: the real names originally quoted in this comment were
    redacted per AU-05, after a follow-up red-team found them still in
    cleartext here -- one of them already pushed to the private remote in
    commit 5451acf; git history itself was not rewritten, only this
    working-tree copy.) "proper_noun" remains a valid value in the
    wire `kind` enum (frontend/protocol still accept it) purely for backward
    compatibility with anything already in an existing local candidate
    store; nothing in this codebase produces a NEW one anymore.
    """
    term_mining, mine = _import_learning_miners()
    known = _known_terms()
    counters: dict[str, Counter] = {
        "acronym": term_mining.extract_acronym_candidates(entries, known),
    }
    hangul_rows = [{'asr_text': e.get('original', ''), 'speaker': e.get('speaker', '')}
                   for e in entries]
    hangul_counts = mine.mine_terms_hangul(hangul_rows, known, min_count=1)
    counters["hangul"] = Counter(hangul_counts)
    return counters


def _sample_for(entries: list[dict], term: str) -> str:
    low = term.strip().lower()
    for e in entries:
        if low and low in (e.get("original", "") or "").lower():
            return (e.get("original", "") or "")[:160]
    return ""


def _accumulate_translation_words(
    rec: dict[str, Any], canonical: str, entries: list[dict],
) -> None:
    """Hangul-only: fold THIS session's evidence into the candidate's own
    persisted, cross-session word-count accumulator, rather than
    recomputing the suggestion from only the entries handed to this one
    call. A candidate's own record already survives across sessions (§6);
    the translation evidence backing its suggested_action must accumulate
    the same way, or a later session with only ONE sample (and therefore no
    internal tie-breaking power of its own) can flip an already-clear
    suggestion decided by earlier sessions' evidence back to a coin flip.
    """
    low = canonical.strip().lower()
    counts = rec.setdefault("_translation_word_counts", {})
    seen = rec.setdefault("_translations_seen", 0)
    for e in entries:
        if low not in (e.get("original", "") or "").lower():
            continue
        translation = e.get("translation", "") or ""
        if not translation:
            continue
        seen += 1
        for word in _EN_WORD_RE.findall(translation):
            normalized = word.lower()
            # Reuse term_mining's own English stopword list (§1.4), extended
            # with everyday nouns/verbs (Wave A, see _is_common_english_word
            # below) so a filler like "the"/"please" -- or a frequent word
            # like "check" -- never outranks the one content word (e.g.
            # "widget") a translation is actually about.
            if _is_common_english_word(normalized):
                continue
            counts[normalized] = counts.get(normalized, 0) + 1
    rec["_translations_seen"] = seen


# Wave A (2026-08-21): a domain_glossary write is a REAL, live glossary
# entry (unlike the review-only candidates queue itself) -- accepting an
# ordinary English word as its key would mistranslate that word everywhere,
# in every future meeting. Extends term_mining._STOP (imported at call time,
# see _import_learning_miners -- that module is not imported at module scope
# here) with the everyday nouns/verbs a meeting transcript is full of that
# _STOP's own short grammar-word list does not cover, rather than
# hand-copying a second, disconnected list.
_COMMON_ENGLISH_EXTRA = frozenset(
    "check checked checking need test tested testing part parts line process "
    "material product customer team meeting report issue problem system "
    "number date time week day month year email call point way case level "
    "value unit sample data result results file name person people place "
    "work working job task item items list note notes plan project update "
    "change changed status current next last first second third one two "
    "three good bad new old big small high low fast slow same different "
    "start end begin finish done ready set now here there over under out "
    "back again also still yet already".split()
)


def _is_common_english_word(word: str) -> bool:
    term_mining, _mine = _import_learning_miners()
    normalized = word.strip().lower()
    return normalized in term_mining._STOP or normalized in _COMMON_ENGLISH_EXTRA


def _suggest_action(kind: str, rec: dict[str, Any]) -> tuple[str, str | None]:
    """§3's heuristic default, applied at merge time (the client may still
    let the user override it -- this only picks the pre-selected radio
    button). Reads accumulated, cross-session evidence off `rec` itself
    (see _accumulate_translation_words), never just the current call's
    entries.

    - acronym: no Hangul in play by construction (term_mining's acronym
      miner only ever matches ASCII tokens) -> protected_terms (pass-
      through is always meaning-safe for an abbreviation).
    - hangul: if the sample lines containing this term have a translation
      that consistently names one recurring English word, suggest
      domain_glossary with that word as the pre-filled translation;
      otherwise user_dictionary (the safest category -- it only ever fires
      as one specific mishearing correction, never a blanket claim).
    - proper_noun: mixed evidence by construction (a capitalized phrase,
      not yet known to be a stable pass-through or a translation pair) ->
      user_dictionary.

    Wave A (2026-08-21): the majority-ratio check alone degenerates at
    seen=2 (``max(1, (2+1)//2) == 1``), pre-filling domain_glossary after a
    single translation ever named that word. ``best_count >= 2 and seen >=
    3`` are now hard floors on top of the ratio, closing that case; a
    candidate that has not yet been translated at least 3 times, by at
    least 2 consistent mentions, falls back to user_dictionary regardless
    of what the ratio alone would say. A best_word that is itself an
    ordinary English word (see _is_common_english_word) never pre-fills
    domain_glossary either -- it would mistranslate that word in every
    future meeting if confirmed as-is.
    """
    if kind == "acronym":
        return "protected_terms", None
    if kind == "hangul":
        seen = rec.get("_translations_seen", 0)
        counts = rec.get("_translation_word_counts", {})
        if seen >= 3 and counts:
            best_word, best_count = Counter(counts).most_common(1)[0]
            if (best_count >= 2 and best_count >= max(1, (seen + 1) // 2)
                    and not _is_common_english_word(best_word)):
                return "domain_glossary", best_word
        return "user_dictionary", None
    return "user_dictionary", None


def _merge_cluster_into_store(
    store: dict[str, Any], session_id: str, cluster: dict[str, Any],
    entries: list[dict],
) -> tuple[str, bool]:
    """Fold one clustered candidate into the store (mutates store in place).

    Mirrors learning/harvest.py::merge_candidates' own accumulate-by-key,
    respect-prior-rejection pattern (§6), duplicated rather than imported
    for the same reason as _char_sim above (this store's schema and the
    dev-only learning/ subsystem's candidates.json schema are deliberately
    NOT the same file or the same code path, §6). Returns
    (candidate_id, was_already_qualifying) so the caller (WP-G3) can tell
    whether this session's update is what newly crossed the confirmation
    gate.

    Per-field merge semantics (hotness-ranking hardening pass, 2026-08-20):
    ``count``/``variant_counts`` accumulate cumulatively across every
    session that ever touches this candidate, forever. ``canonical`` is
    recomputed from the cumulative ``variant_counts`` on every merge EXCEPT
    once the candidate's status is "confirmed" -- a confirmed candidate has
    already had its canonical form written to a real glossary file (see
    confirm_candidate below), and later mining must not silently drift what
    that record claims was confirmed. ``last_seen`` is stamped to now on
    every merge that reaches this far (i.e. every non-rejected merge),
    which is also what makes the review-queue hotness score
    (hotness_score(), applied in detect_and_merge_session) correct: a
    candidate's age is always measured from the last time real evidence
    actually merged into it.
    """
    key = f"{cluster['kind']}:{cluster['canonical']}"
    candidates = store.setdefault("candidates", {})
    rec = candidates.get(key)
    if rec is None:
        rec = {
            "kind": cluster["kind"], "canonical": cluster["canonical"],
            "variants": [], "variant_counts": {}, "count": 0,
            "sessions": [], "samples": [], "status": "pending",
            "suggested_action": None, "suggested_translation": None,
            "last_seen": None,
        }
        candidates[key] = rec

    was_qualifying = (
        rec["status"] == "pending"
        and len(rec["sessions"]) >= MIN_SESSIONS
        and rec["count"] >= MIN_COUNT
    )

    if rec["status"] == "rejected" or session_id in rec["sessions"]:
        # §6 / harvest.py: respect a prior human rejection -- never revived
        # by later sessions re-mining the same surface form. A seal/recovery
        # replay of the SAME session is also idempotent: sessions were already
        # deduped, but counts/translation evidence previously were not.
        return key, was_qualifying

    for variant, count in cluster["variant_counts"].items():
        rec["variant_counts"][variant] = rec["variant_counts"].get(variant, 0) + count
    rec["count"] += cluster["count"]
    if session_id not in rec["sessions"]:
        rec["sessions"].append(session_id)
    rec["last_seen"] = _utc_now()
    # Recompute canonical from cumulative per-variant counts, so the
    # canonical spelling reflects the most-frequent surface form ACROSS all
    # accumulated sessions, not just this one -- UNLESS this candidate has
    # already been confirmed: its canonical form was already written to a
    # real glossary file by confirm_candidate, and must stay immutable from
    # that point on no matter what later evidence arrives. (Bookkeeping
    # fields -- count, variant_counts, sessions, variants, samples -- keep
    # accumulating either way; only the canonical form freezes.)
    if rec["variant_counts"] and rec["status"] != "confirmed":
        rec["canonical"] = sorted(
            rec["variant_counts"].items(), key=lambda kv: (-kv[1], kv[0])
        )[0][0]
    rec["variants"] = sorted(rec["variant_counts"].keys())
    for variant in cluster["variants"]:
        if len(rec["samples"]) >= MAX_SAMPLES:
            break
        sample = _sample_for(entries, variant)
        if sample and sample not in rec["samples"]:
            rec["samples"].append(sample)
    if cluster["kind"] == "hangul":
        _accumulate_translation_words(rec, rec["canonical"], entries)
    action, translation = _suggest_action(cluster["kind"], rec)
    rec["suggested_action"] = action
    rec["suggested_translation"] = translation
    return key, was_qualifying


def _newly_qualified_payload(candidate_id: str, rec: dict[str, Any]) -> dict[str, Any] | None:
    """§7 gate + §3 wire shape. Returns the term_candidate payload if this
    candidate is pending and has (now) cleared MIN_SESSIONS/MIN_COUNT,
    else None."""
    if rec["status"] != "pending":
        return None
    if len(rec["sessions"]) < MIN_SESSIONS or rec["count"] < MIN_COUNT:
        return None
    return {
        "type": "term_candidate",
        "candidate_id": candidate_id,
        "kind": rec["kind"],
        "canonical": rec["canonical"],
        "variants": list(rec["variants"]),
        "count": rec["count"],
        "sessions": len(rec["sessions"]),
        "samples": list(rec["samples"]),
        "suggested_action": rec["suggested_action"],
        "suggested_translation": rec["suggested_translation"],
    }


# --- review-queue hotness ranking ---------------------------------------

def hotness_score(count: int, age_days: float, half_life_days: float = 14.0) -> float:
    """Review-queue ranking score: recent, well-supported candidates surface
    first for human review.

    ``sigmoid(log1p(count))`` rewards accumulated support with diminishing
    returns -- ``log1p`` keeps one huge outlier count from permanently
    dominating the ranking, and the sigmoid squashes that into ``(0, 1)`` so
    it composes cleanly with the multiplicative decay term below.
    ``exp(-ln(2)/half_life_days * age_days)`` is a standard half-life decay:
    the score halves every ``half_life_days`` days since the candidate's
    ``last_seen``.

    Pure function -- no store access, no I/O, no clock reads. Every caller
    supplies ``count`` and ``age_days`` directly, precisely so this stays
    trivially testable and so the sidecar (not the frontend) owns ordering,
    matching this codebase's own pattern of enforcing ordering/limits
    server-side (e.g. MAX_CONTEXT_TURNS in translate.py's adapter) rather
    than trusting the caller.
    """
    sigmoid = 1.0 / (1.0 + math.exp(-math.log1p(count)))
    decay = math.exp(-math.log(2.0) / half_life_days * age_days)
    return sigmoid * decay


def _candidate_age_days(rec: dict[str, Any], *, now: datetime | None = None) -> float:
    """Age, in days, since ``rec`` last received new evidence (its
    ``last_seen``), for hotness_score's ``age_days`` argument.

    Migration safety: a record persisted before ``last_seen`` existed (or
    any record whose ``last_seen`` is missing, blank, or unparseable for
    some other reason) must not be penalized as maximally stale the first
    time it is scored after this change ships -- treated as "just seen"
    (``age_days=0.0``) for THIS read, and ``rec`` is stamped with a real
    ``last_seen`` right here so every read after this one decays normally
    instead of being pinned at "just seen" forever. This does not
    retroactively bury real accumulated candidate work; it only means the
    decay clock starts now instead of at some unknowable past moment.

    Mutates ``rec`` in place on the missing/invalid path (the same record
    object the caller holds, matching _merge_cluster_into_store's own
    in-place mutation convention in this file).
    """
    moment = now or datetime.now(timezone.utc)
    last_seen = rec.get("last_seen")
    seen: datetime | None = None
    if isinstance(last_seen, str) and last_seen:
        try:
            seen = datetime.fromisoformat(last_seen)
        except ValueError:
            seen = None
        else:
            if seen.tzinfo is None:
                seen = seen.replace(tzinfo=timezone.utc)
    if seen is None:
        rec["last_seen"] = moment.isoformat(timespec="seconds")
        return 0.0
    return max(0.0, (moment - seen).total_seconds() / 86400.0)


def pending_candidate_snapshot(*, store_path: str | None = None) -> dict[str, Any]:
    """Return the bounded authoritative review inbox for reconnect recovery.

    Missing state is a valid first-run empty inbox.  Any present-but-invalid
    state fails closed so a damaged durable queue cannot masquerade as "no
    suggestions" in the renderer.  The persisted generation lets the client
    reject a delayed snapshot that arrives after a newer one-shot broadcast.
    """
    path = store_path or local_term_candidates_path()
    try:
        store = _load_store_strict(path)
    except FileNotFoundError:
        store = {
            "schema_version": STORE_SCHEMA_VERSION,
            "revision": 0,
            "candidates": {},
        }

    now = datetime.now(timezone.utc)
    scored: list[tuple[float, str, dict[str, Any]]] = []
    try:
        for candidate_id, stored in store["candidates"].items():
            # _candidate_age_days backfills legacy rows. A snapshot is
            # strictly read-only, so score a shallow copy rather than
            # mutating state that was never published.
            rec = dict(stored)
            payload = _newly_qualified_payload(candidate_id, rec)
            if payload is None:
                continue
            score = hotness_score(
                rec.get("count", 0),
                _candidate_age_days(rec, now=now),
            )
            scored.append((score, candidate_id, payload))
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise CandidateStoreError(
            f"candidate store contains an invalid review row: {error}"
        ) from error

    scored.sort(key=lambda item: (-item[0], item[1]))
    total_pending = len(scored)
    candidates: list[dict[str, Any]] = []
    for _, _, payload in scored[:PENDING_CANDIDATE_SNAPSHOT_LIMIT]:
        trial_candidates = [*candidates, payload]
        trial = {
            "type": "term_candidates_snapshot",
            "store_revision": store.get("revision", 0),
            "candidates": trial_candidates,
            "total_pending": total_pending,
            "truncated": total_pending > len(trial_candidates),
            # The real exact identity is attached by protocol_handlers. Size
            # with the maximum legal identity so the final reply is guaranteed
            # encodable after that correlation field lands.
            # Both quote and backslash are legal in the bounded printable-ASCII
            # request id accepted by protocol_handlers, and either expands to
            # two bytes in JSON.  Reserve that true worst case rather than an
            # unescaped identifier: otherwise a snapshot sized within a few
            # dozen bytes of the ceiling can pass here and then be rejected by
            # the shared encoder after correlation is attached.
            "request_id": "\\" * PENDING_CANDIDATE_REQUEST_ID_MAX,
        }
        try:
            encoded = json.dumps(
                trial,
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        except (MemoryError, OverflowError, TypeError, UnicodeError, ValueError) as error:
            raise CandidateStoreError(
                f"candidate store contains an invalid review row: {error}"
            ) from error
        if len(encoded) > generated_protocol.MAX_WIRE_JSON_BYTES:
            if not candidates:
                raise CandidateStoreError(
                    "candidate review row exceeds the websocket byte limit"
                )
            break
        candidates = trial_candidates

    return {
        "type": "term_candidates_snapshot",
        "store_revision": store.get("revision", 0),
        "candidates": candidates,
        "total_pending": total_pending,
        "truncated": total_pending > len(candidates),
    }


def detect_and_merge_session(
    transcript_path: str, session_id: str, *, store_path: str | None = None,
) -> list[dict[str, Any]]:
    try:
        with session_lifecycle.artifact_producer(session_id):
            return _detect_and_merge_session_admitted(
                transcript_path, session_id, store_path=store_path
            )
    except (
        session_lifecycle.SessionPurged,
        session_lifecycle.SessionWorkBusy,
    ):
        return []


def _detect_and_merge_session_admitted(
    transcript_path: str, session_id: str, *, store_path: str | None = None,
) -> list[dict[str, Any]]:
    """WP-G2 + WP-G3, top to bottom: mine one sealed session's transcript,
    cluster each kind's candidates (WP-G1), merge into the cross-session
    store, and return the term_candidate wire payloads (§3) for every
    candidate that NEWLY crossed the §7 confirmation gate on this call --
    never one that was already past it (no repeat spam) and never one that
    still isn't (no premature prompt). The returned list is ordered by
    hotness_score() descending (recent, well-supported candidates first) --
    this is the one place the review queue's display order is decided; the
    frontend has no sort of its own (see termLearningSlice.ts) and simply
    renders whatever order it receives, matching this codebase's own
    pattern of enforcing ordering server-side (e.g. MAX_CONTEXT_TURNS in
    translate.py's adapter) rather than trusting the caller.

    Synchronous and file-I/O-only by design: the one caller
    (session_recovery.py's seal-time hook) runs this via
    `asyncio.to_thread`, matching every other seal-time addition in this
    codebase. Never raises for "nothing to mine" conditions (missing
    transcript, empty session, a moved learning/ package) -- returns []
    instead, so the caller's own best-effort wrapper is a second line of
    defense, not the only one.
    """
    store_path = store_path or local_term_candidates_path()
    try:
        import summarize  # local import: summarize.py pulls in ollama_client
        entries = summarize.parse_transcript(transcript_path)
    except Exception:
        return []
    if not entries:
        return []
    try:
        counters = _mine_transcript(entries)
    except Exception:
        return []

    with _store_transaction(store_path):
        store = _load_store_for_mutation(store_path)
        touched: list[tuple[str, bool]] = []
        for kind, counter in counters.items():
            if not counter:
                continue
            for cluster in cluster_variants(counter, kind=kind):
                key, was_qualifying = _merge_cluster_into_store(
                    store, session_id, cluster, entries)
                touched.append((key, was_qualifying))
        if not touched:
            return []

        candidates = store["candidates"]
        now = datetime.now(timezone.utc)
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for key, was_qualifying in touched:
            if was_qualifying:
                continue  # already qualified earlier; no repeat push
            rec = candidates.get(key)
            if rec is None:
                continue
            payload = _newly_qualified_payload(key, rec)
            if payload is not None:
                # _candidate_age_days may backfill a missing last_seen; score
                # before publishing so that migration write shares this RMW.
                score = hotness_score(
                    rec.get("count", 0),
                    _candidate_age_days(rec, now=now),
                )
                scored.append((score, key, payload))
        store_revision = _save_store_unlocked(store_path, store)

    # Descending by score; candidate_id is a deterministic tiebreaker so
    # otherwise-equal candidates (e.g. identical count and freshness in the
    # same seal event) don't depend on dict/set iteration order.
    scored.sort(key=lambda item: (-item[0], item[1]))
    payloads = [payload for _, _, payload in scored]
    for payload in payloads:
        payload["store_revision"] = store_revision
    return payloads


# --- WP-G5 (term_variants half): confirm/reject routing -----------------

def _normalize_correct_spelling(raw: Any) -> str:
    """Validate the target half of the existing live-correction contract."""
    if not isinstance(raw, str):
        raise terminology.LiveTermError("the correct spelling must be text")
    target = unicodedata.normalize("NFC", raw).strip()
    if not target:
        raise terminology.LiveTermError("a correction cannot be empty")
    if any(unicodedata.category(char) == "Cc" for char in target):
        raise terminology.LiveTermError("a correction cannot contain line breaks or control characters")
    if "[[" in target or "]]" in target or terminology.contains_placeholder_residue(target):
        raise terminology.LiveTermError("a correction cannot contain placeholder syntax")
    if len(target) > terminology.LIVE_TERM_MAX_LEN:
        raise terminology.LiveTermError(
            f"a correction cannot be longer than {terminology.LIVE_TERM_MAX_LEN} characters"
        )
    if len(target.split()) > terminology.LIVE_TERM_MAX_TOKENS:
        raise terminology.LiveTermError(
            f"that is a phrase, not a term (max {terminology.LIVE_TERM_MAX_TOKENS} words)"
        )
    if not any(char.isalnum() for char in target):
        raise terminology.LiveTermError("a correction needs at least one letter or number")
    return target


def _safe_correction_acronym(value: str) -> bool:
    return (re.fullmatch(r"[A-Z0-9&]{2,6}", value) is not None
            and sum("A" <= char <= "Z" for char in value) >= 2)


def _confirm_as_user_dictionary(
    candidate: dict[str, Any], correct_spelling: str | None = None,
) -> dict[str, Any]:
    """Write every reviewed surface to the owner's explicit correct spelling.

    The mined canonical remains evidence, not correction authority: an edited
    target can replace that surface too. Validate the complete set before the
    first glossary write; omitted targets retain the legacy canonical choice.

    Wave A item 4: `proper_noun=True` used to be passed for every kind,
    unconditionally. That flag is not a label -- terminology.py's
    apply_proper_noun_corrections auto-applies it to already-final,
    authoritative transcript text (bypassing the normal suggestion-only
    gate), and asr_glossary_bias.py/asr_hotword_bias.py promote it straight
    into ASR prompt vocabulary. correction_learning.py's own
    _safe_entity_rewrite only ever sets it for an unmistakable Latin
    acronym or brand spelling, never a semantic Korean
    rewrite. A hangul-kind cluster is a mined WORD-FORM variant grouping
    (e.g. "체크벨브" -> "체크밸브"), a much weaker signal than a
    human-confirmed proper name, so it now gets the same rewrite rule
    WITHOUT the flag: still a real, effective correction, just a
    suggestion-tier one that does not auto-apply to authoritative text or
    get promoted into hotword bias.
    """
    target = _normalize_correct_spelling(
        candidate["canonical"] if correct_spelling is None else correct_spelling
    )
    rules: dict[str, dict[str, Any]] = {}
    for variant in (candidate["canonical"], *candidate.get("variants", [])):
        if isinstance(variant, str) and unicodedata.normalize("NFC", variant).strip() == target:
            continue
        rule = terminology.validate_live_correction(variant, target, "any")
        rule["proper_noun"] = (
            candidate.get("kind") == "acronym"
            and _safe_correction_acronym(rule["from"])
            and _safe_correction_acronym(rule["to"])
        )
        rules[rule["from"]] = rule
    if not rules:
        return {"added": False, "reason": "no_variants_to_correct"}
    # Publish the entire reviewed set once. Explicit False also prevents an
    # older proper-name rule from lending authority to a suggestion-tier edit.
    outcomes = terminology.add_local_dictionary_corrections(list(rules.values()))
    any_added = any(outcome["added"] for outcome in outcomes)
    reasons = [outcome["reason"] for outcome in outcomes]
    # A single variant's own reason always reflects its own outcome (added
    # or not). For 2+ variants, "added" is only an honest summary when at
    # least one write actually landed (any_added) -- otherwise (e.g. every
    # variant was already_present, or every write was refused for its own
    # reason) hardcoding the literal "added" would contradict `added: False`
    # in the same dict, so fall back to the first variant's real reason.
    if len(reasons) == 1:
        reason = reasons[0]
    elif any_added:
        reason = "added"
    else:
        reason = reasons[0]
    return {"added": any_added, "reason": reason}


def _confirm_candidate_transaction(
    candidate_id: str, action: str, *, translation: str | None = None,
    correct_spelling: str | None = None,
    store_path: str | None = None, request_id: str | None = None,
) -> dict[str, Any]:
    """Route one confirm/reject decision (§3) to the right glossary write
    path, update the candidate's own status, and return an outcome dict
    shaped like the sibling add_local_* functions' own {"added","reason"}
    contract.

    Raises CandidateError for an unknown id or action, terminology.
    LiveTermError for a write validated-and-refused by terminology.py, or
    OSError for a write failure -- protocol_handlers.py's confirm_
    candidate_term handler catches all three as the caller's cue to emit an
    error frame and skip reload_glossary, exactly mirroring glossary_term's
    established discipline.
    """
    store_path = store_path or local_term_candidates_path()
    store = _load_store_for_mutation(store_path)
    candidates = store.get("candidates", {})
    candidate = candidates.get(candidate_id)
    if not isinstance(candidate, dict):
        raise CandidateError(f"unknown term candidate: {candidate_id!r}")

    normalized_translation = translation.strip() if isinstance(translation, str) else None
    if correct_spelling is not None and action != "user_dictionary":
        raise CandidateError("correct_spelling applies only to user_dictionary")
    normalized_correct_spelling = (
        _normalize_correct_spelling(
            candidate["canonical"] if correct_spelling is None else correct_spelling
        ) if action == "user_dictionary" else None
    )
    prior_action = candidate.get("decision_action")
    prior_translation = candidate.get("decision_translation")
    prior_correct_spelling = candidate.get("decision_correct_spelling")
    if prior_action == "user_dictionary" and prior_correct_spelling is None:
        prior_correct_spelling = _normalize_correct_spelling(candidate["canonical"])
    prior_outcome = candidate.get("decision_outcome")
    prior_request = candidate.get("decision_request_id")
    if request_id is not None and prior_request == request_id:
        if (prior_action != action or prior_translation != normalized_translation
                or prior_correct_spelling != normalized_correct_spelling):
            raise CandidateError("request_id was already used for another term decision")
        if isinstance(prior_outcome, dict):
            return dict(prior_outcome)
    if candidate.get("status") in {"confirmed", "rejected"} and prior_action is not None:
        if (prior_action != action or prior_translation != normalized_translation
                or prior_correct_spelling != normalized_correct_spelling):
            raise CandidateError("term candidate already has a different decision")
        if isinstance(prior_outcome, dict):
            return dict(prior_outcome)

    if action == "reject":
        candidate["status"] = "rejected"
        outcome = {"added": False, "reason": "rejected"}
        candidate["decision_action"] = action
        candidate["decision_translation"] = normalized_translation
        candidate["decision_request_id"] = request_id
        candidate["decision_outcome"] = outcome
        _save_store_unlocked(store_path, store)
        return outcome

    if action == "protected_terms":
        # Wave A item 6: terminology.py documents the exact hazard this
        # guards (see its _protected_terms_with_user_vocab docstring) --
        # protecting a Korean-only surface verbatim leaks untranslated
        # Hangul into an otherwise-English translation instead of being
        # translated. add_local_protected_term has no Hangul check of its
        # own (it only validates shape, not script), so this is the one
        # place in the confirm path that can catch it before the write.
        if candidate.get("kind") == "hangul":
            raise terminology.LiveTermError(
                "a Hangul term cannot be confirmed as protected_terms -- it "
                "would pass through untranslated into English output; use "
                "domain_glossary instead"
            )
        result = terminology.add_local_protected_term(candidate["canonical"])
    elif action == "user_dictionary":
        result = _confirm_as_user_dictionary(candidate, normalized_correct_spelling)
    elif action == "domain_glossary":
        if not isinstance(translation, str) or not translation.strip():
            raise terminology.LiveTermError(
                "a domain_glossary confirmation needs a translation"
            )
        translation = translation.strip()
        # add_local_domain_glossary_entry's signature is (english_raw,
        # korean_raw) -- writes local[english] = korean, matching
        # domain_glossary.json's real (English key -> Korean value) shape.
        # "hangul" is the only kind _suggest_action ever RECOMMENDS this
        # branch for -- but WrapUpOverlay offers all three actions for every
        # kind (see that file's own ACTION_ORDER comment), so an acronym/
        # proper_noun-kind candidate CAN reach here too, by explicit user
        # choice. Assuming candidate["canonical"] is always the Korean side
        # and `translation` is always the English gloss only held for a
        # hangul-kind candidate; a non-hangul kind confirmed this way had it
        # backwards (flagged during Wave A item 6, fixed here by mirroring
        # learning/adopt.py's own promote_candidate fix: decide orientation
        # from which side actually contains Hangul, not from candidate kind).
        canonical = candidate["canonical"]
        canonical_has_hangul = bool(_HANGUL_RE.search(canonical))
        translation_has_hangul = bool(_HANGUL_RE.search(translation))
        if canonical_has_hangul == translation_has_hangul:
            raise terminology.LiveTermError(
                f"cannot tell which side is English and which is Korean for "
                f"{canonical!r} <-> {translation!r} (domain_glossary.json is "
                f"English-key -> Korean-value, and exactly one side must "
                f"contain Hangul)"
            )
        english, korean = (
            (translation, canonical) if canonical_has_hangul
            else (canonical, translation)
        )
        if canonical_has_hangul:
            # The owner reviewed a Korean source surface. Its English output
            # must never become a match in otherwise-English speech, even
            # when that output is an ordinary word such as "check".
            result = terminology.add_local_ko_only_glossary_entry(english, korean)
        else:
            # Keep the existing Latin-source bilingual path, including its
            # refusal to turn common English words into global replacements.
            if _is_common_english_word(english):
                raise terminology.LiveTermError(
                    f"{english!r} is a common English word -- refusing to "
                    f"make it a domain_glossary key (it would mistranslate that "
                    f"word everywhere); use user_dictionary instead"
                )
            result = terminology.add_local_domain_glossary_entry(english, korean)
    else:
        raise CandidateError(f"unknown confirm action: {action!r}")

    candidate["status"] = "confirmed"
    candidate["decision_action"] = action
    candidate["decision_translation"] = normalized_translation
    candidate["decision_correct_spelling"] = normalized_correct_spelling
    candidate["decision_request_id"] = request_id
    candidate["decision_outcome"] = result
    _save_store_unlocked(store_path, store)
    return result


def confirm_candidate(
    candidate_id: str, action: str, *, translation: str | None = None,
    correct_spelling: str | None = None,
    store_path: str | None = None, request_id: str | None = None,
) -> dict[str, Any]:
    """Confirm/reject one candidate as a serialized store transaction."""
    path = store_path or local_term_candidates_path()
    with _store_transaction(path):
        return _confirm_candidate_transaction(
            candidate_id, action, translation=translation, correct_spelling=correct_spelling,
            store_path=path,
            request_id=request_id,
        )


# --- session purge (privacy leg, MX.003b) --------------------------------
#
# Wave A item 2: `_merge_cluster_into_store` persists up to MAX_SAMPLES raw
# 160-char transcript sample lines per candidate (§6) -- session_purge.py has
# purge legs for seven other stores but none for this one, so a purged
# meeting's verbatim quoted text kept surviving in the review queue. The
# store's write path (schema stamping, atomic replace) stays owned here, the
# same division `meeting_memory.delete_session` gets for its own store, and
# `session_purge._purge_term_candidates` calls these rather than
# reimplementing the mutation.

def _session_candidates_plan_from_store(
    store: dict[str, Any], session_id: str
) -> tuple[int, str]:
    candidates = store.get("candidates", {})
    selected = {
        key: rec for key, rec in candidates.items()
        if session_id in (rec.get("sessions") or [])
    }
    encoded = json.dumps(
        selected,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return len(selected), hashlib.sha256(encoded).hexdigest()


def session_candidates_plan(
    session_id: str, *, store_path: str | None = None
) -> tuple[int, str]:
    """Return exact content identity for candidate rows owned by a session."""
    path = store_path or local_term_candidates_path()
    return _session_candidates_plan_from_store(_load_store(path), session_id)


def session_candidates_plan_strict(
    session_id: str, *, store_path: str | None = None
) -> tuple[int, str]:
    """Privacy-sensitive plan that refuses an incomplete control store."""
    path = store_path or local_term_candidates_path()
    return _session_candidates_plan_from_store(
        _load_store_strict(path, reject_temporaries=True), session_id
    )


def purge_session_candidates(
    session_id: str,
    *,
    store_path: str | None = None,
    expected_plan_digest: str | None = None,
) -> dict[str, int]:
    """Remove one purged session's contribution to every persisted term
    candidate. Conservative by construction: a candidate's `samples` carry
    no per-sample session provenance (see `_sample_for`), so there is no way
    to remove only the sample lines THIS session contributed -- removing the
    session from `sessions` and clearing `samples` in full is the safe
    direction to err. A candidate left with no sessions at all is deleted
    outright, matching session_purge.py's own voiceprint leg's
    no-named-husk rule. Returns {"touched", "removed"} counts."""
    path = store_path or local_term_candidates_path()
    with _store_transaction(path):
        store = (
            _load_store_strict(path, reject_temporaries=True)
            if expected_plan_digest is not None
            else _load_store_for_mutation(path)
        )
        _, current_digest = _session_candidates_plan_from_store(
            store, session_id
        )
        if (
            expected_plan_digest is not None
            and current_digest != expected_plan_digest
        ):
            raise CandidateError("term candidate rows changed after approval")
        candidates = store.get("candidates", {})
        touched = 0
        removed = 0
        for key in list(candidates.keys()):
            rec = candidates[key]
            sessions = rec.get("sessions") or []
            if session_id not in sessions:
                continue
            touched += 1
            rec["sessions"] = [s for s in sessions if s != session_id]
            rec["samples"] = []
            if not rec["sessions"]:
                del candidates[key]
                removed += 1
        if touched:
            _save_store_unlocked(path, store)
        return {"touched": touched, "removed": removed}


def purge_sessions_candidates(
    session_ids: list[str], *, store_path: str | None = None,
    expected_plan_digests: dict[str, str],
) -> dict[str, int]:
    """Atomically remove an approved set of sessions from the shared store."""
    path = store_path or local_term_candidates_path()
    with _store_transaction(path):
        store = _load_store_strict(path, reject_temporaries=True)
        for session_id in session_ids:
            _, current_digest = _session_candidates_plan_from_store(
                store, session_id
            )
            if expected_plan_digests.get(session_id) != current_digest:
                raise CandidateError("term candidate rows changed after approval")
        touched = {session_id: 0 for session_id in session_ids}
        targets = set(session_ids)
        candidates = store.get("candidates", {})
        for key in list(candidates):
            record = candidates[key]
            sessions = list(record.get("sessions") or [])
            removed = targets.intersection(sessions)
            if not removed:
                continue
            for session_id in removed:
                touched[session_id] += 1
            record["sessions"] = [
                session_id for session_id in sessions
                if session_id not in targets
            ]
            # Samples have no per-session provenance; any approved target
            # contribution makes retaining them unsafe.
            record["samples"] = []
            if not record["sessions"]:
                del candidates[key]
        if any(touched.values()):
            _save_store_unlocked(path, store)
        for session_id in session_ids:
            remaining, _ = _session_candidates_plan_from_store(store, session_id)
            if remaining:
                raise CandidateError("term candidate rows survived batch purge")
        return touched


def count_session_candidates(session_id: str, *, store_path: str | None = None
                             ) -> int:
    """Read-only count of candidates `purge_session_candidates` would touch
    -- the dry-run counterpart, matching `_meeting_memory_count`'s own
    read-without-mutating contract in session_purge.py.

    Writers publish complete JSON snapshots with atomic replace while holding
    ``_store_transaction``.  A reader therefore sees either the old complete
    inode or the new complete inode and does not need to create/acquire the
    sibling lock.  That distinction is part of the privacy-preview contract:
    asking what a purge *would* remove must not create files or directories.
    """
    path = store_path or local_term_candidates_path()
    count, _ = session_candidates_plan(session_id, store_path=path)
    return count
