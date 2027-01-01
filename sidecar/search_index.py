"""P4 — search: an ADR you can check, a catalog you can throw away, a
tokenizer chosen by measurement, and a scope you cannot forget to pass.

Why the module has this shape, item by item:

* `P4A.001` index encryption/retention/backup/delete ADR with Windows/macOS
  bindings — the acceptance is "platform key-wrapper/purge obligations
  exact", so the ADR is not prose in a docs file that the code may or may not
  follow. It is a machine-readable object; `describe_adr()` renders the prose
  FROM that object, `unmet_obligations()` checks against the same object, and
  `adr_digest()` gives the stable digest a signature would cover. The retention
  clause is derived from `session_context.DEFAULT_RETENTION`, so the index
  cannot promise a retention the rest of the app does not implement.
  Honest scope note: this module does not sign anything and does not talk to
  Keychain or DPAPI. It records what the platform layer owes, names the exact
  calls, and reports which obligations are unmet — fail-closed, with an
  unknown platform owing EVERYTHING.
* `P4.001` rebuildable protected SQLite catalog — "session folders remain
  authority" is implemented rather than asserted: the catalog stores no
  meeting text at all. It holds keyed digests of tokens plus the identifiers
  the scope filter needs, so a result is a POINTER back into the session
  folder, which the caller must read to show a snippet. A catalog that cannot
  render a result on its own cannot quietly become the source of truth, and
  `rebuild()` is always safe because there is nothing in it that is not
  derivable.
* `P4.002` Korean/ngram tokenizer bakeoff — Korean is agglutinative and does
  not word-segment on spaces: "힘" (force) appears in the transcript as
  "힘을", and a whitespace tokenizer indexes the whole eojeol, so the query
  misses. Both tokenizers are implemented here and compared over a FROZEN
  corpus and query set (`FROZEN_QUERY_SET_VERSION`) so the comparison is
  reproducible and a change to the fixtures is a visible diff. The numbers
  are produced by `bakeoff()`; see `tests/test_search_index.py`, which asserts
  the direction and prints the measurements.
* `P4.003` default session/project authorization scope — `search()` requires
  an explicit `Scope` and there is deliberately NO `Scope.everything()`. The
  scope predicate is applied in the SQL WHERE clause, not by filtering rows in
  Python afterwards, so a bug in ranking or pagination cannot leak a row from
  another project.
* `P4.004` visible glossary expansion/filtering — an expanded query is one
  the user did not type, so every hit carries the `Expansion` that produced
  it and expansions can be disabled individually.
  `measure_expansion_false_positives()` exists because the acceptance is
  "false positives measured", and a short glossary entry inside a longer one
  ("manifold" inside "coolant manifold") is the concrete way expansion goes
  wrong.
* `P4.005` delete/rebuild/checkpoint handling — "DB/WAL rows removed per
  policy" is a statement about BYTES, not about rows the query planner can
  still see. SQLite in WAL mode leaves deleted content in the `-wal` file
  until a checkpoint and in freed pages until a vacuum, so `delete_session()`
  does DELETE, `wal_checkpoint(TRUNCATE)`, `VACUUM`, checkpoint again — and
  the connection sets `secure_delete=ON` before it ever writes.

Only the standard library is used: `sqlite3`, `hmac`, `hashlib`. No new
dependency, and nothing here opens a socket.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass, asdict
from typing import Any, Callable, Iterable, Sequence

from session_context import DEFAULT_RETENTION, RetentionPolicy, describe_policy

INDEX_SCHEMA_VERSION = 1

# 128 bits of keyed digest per token. Truncating SHA-256 this far is still far
# beyond any collision concern for a single user's meeting archive, and it
# halves the largest table in the file.
TOKEN_DIGEST_BYTES = 16
MIN_KEY_BYTES = 16


class SearchIndexError(RuntimeError):
    """The catalog cannot be used as configured. Always recoverable by a
    rebuild -- the catalog is a cache, never the only copy."""


class SearchScopeError(ValueError):
    """A search with no explicit authorization scope (P4.003)."""


# ==========================================================================
# P4A.001 — the ADR, as an object the code actually reads.
# ==========================================================================

@dataclass(frozen=True)
class PlatformBinding:
    """What one platform owes the index, in that platform's own vocabulary."""

    platform: str
    key_wrapper: str
    key_wrapper_api: str
    key_scope: str
    backup_exclusion: str
    purge_calls: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


MACOS_BINDING = PlatformBinding(
    platform="macos",
    key_wrapper="login keychain, this device only",
    key_wrapper_api=(
        "SecItemAdd / SecItemCopyMatching with "
        "kSecAttrAccessibleWhenUnlockedThisDeviceOnly and "
        "kSecAttrSynchronizable = false"
    ),
    key_scope=(
        "unwrappable only while this login keychain is unlocked, only on this "
        "device; never synchronized to iCloud Keychain"
    ),
    backup_exclusion=(
        "NSURLIsExcludedFromBackupKey set on the catalog directory, so Time "
        "Machine never holds a copy the purge cannot reach"
    ),
    purge_calls=(
        "SecItemDelete(the wrapped index key)",
        "unlink search-index.db",
        "unlink search-index.db-wal",
        "unlink search-index.db-shm",
    ),
)

WINDOWS_BINDING = PlatformBinding(
    platform="windows",
    key_wrapper="DPAPI, per-user",
    key_wrapper_api=(
        "CryptProtectData / CryptUnprotectData WITHOUT "
        "CRYPTPROTECT_LOCAL_MACHINE"
    ),
    key_scope=(
        "unwrappable only by this Windows user on this machine; a machine-"
        "scoped blob would let any local administrator read the catalog"
    ),
    backup_exclusion=(
        "catalog lives under %LOCALAPPDATA%, which File History and OneDrive "
        "Known Folder Move do not enrol by default"
    ),
    purge_calls=(
        "overwrite then unlink the DPAPI-wrapped key blob",
        "unlink search-index.db",
        "unlink search-index.db-wal",
        "unlink search-index.db-shm",
    ),
)

PLATFORM_BINDINGS: dict[str, PlatformBinding] = {
    "macos": MACOS_BINDING,
    "windows": WINDOWS_BINDING,
}

# Every obligation the ADR imposes, as ids a test or a platform layer can
# report against. Order is stable so the digest is stable.
OBLIGATIONS: tuple[str, ...] = (
    "key_wrapped_by_platform_store",
    "key_never_written_in_plaintext",
    "catalog_excluded_from_backup",
    "catalog_permissions_owner_only",
    "wal_checkpointed_after_delete",
    "residual_files_purged",
    "retention_not_longer_than_source",
)

# What the catalog holds in the clear. Stated so it can be TESTED: identifiers
# the scope filter needs in SQL, and nothing anybody said.
PLAINTEXT_AT_REST: tuple[str, ...] = (
    "doc_id", "session_id", "project_id", "source_digest", "indexed_at",
)


def adr_document(policy: RetentionPolicy = DEFAULT_RETENTION) -> dict:
    """The ADR, canonical and machine-readable.

    Everything else about P4A.001 -- the prose, the digest, the obligation
    check -- is derived from this one object, which is what keeps the three
    from drifting apart.
    """
    return {
        "adr_id": "ADR-P4A-001",
        "title": "Search index: encryption, retention, backup and delete",
        "schema": INDEX_SCHEMA_VERSION,
        "content_at_rest": {
            # The stdlib sqlite3 module cannot encrypt a database file, and
            # this project takes no new dependencies. So the design removes
            # the thing encryption would protect instead: the catalog never
            # stores meeting text. Tokens are stored as keyed digests under a
            # platform-wrapped key, which is a one-way transform, NOT
            # encryption -- stated plainly here so no reader upgrades it.
            "meeting_text_stored": False,
            "tokens_stored_as": "HMAC-SHA256 truncated to 128 bits",
            "transform_is_encryption": False,
            "plaintext_fields": list(PLAINTEXT_AT_REST),
            "full_disk_encryption_assumed": True,
        },
        "retention": {
            # Derived, not restated. If the app's retention changes, this
            # clause changes with it.
            "source_policy": describe_policy(policy),
            "retain_days": policy.retain_days,
            "index_may_outlive_source": False,
            "leaves_device": policy.leaves_device,
        },
        "obligations": list(OBLIGATIONS),
        "bindings": {name: binding.to_dict()
                     for name, binding in sorted(PLATFORM_BINDINGS.items())},
    }


def adr_digest(policy: RetentionPolicy = DEFAULT_RETENTION) -> str:
    """Stable digest over the canonical ADR.

    This is the value a release signature covers. This module does not sign;
    it makes the thing to be signed reproducible, and makes any edit to the
    obligations or the platform bindings show up as a different digest.
    """
    canonical = json.dumps(adr_document(policy), sort_keys=True,
                           ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def describe_adr(policy: RetentionPolicy = DEFAULT_RETENTION) -> str:
    """The prose form, generated from `adr_document()`.

    Same reasoning as `session_context.describe_policy`: if the sentence is
    written by hand somewhere else, it will eventually describe a system that
    no longer exists.
    """
    document = adr_document(policy)
    lines = [
        f"{document['adr_id']} — {document['title']}",
        f"digest: {adr_digest(policy)}",
        "",
        "At rest: the search catalog stores no meeting text. Search terms are "
        "stored as keyed one-way digests (not encryption) under a key the "
        "operating system wraps; results are pointers back into the session "
        "folder, which remains the only copy of what was said.",
        f"In the clear: {', '.join(document['content_at_rest']['plaintext_fields'])}.",
        f"Retention: {document['retention']['source_policy']} The index never "
        "outlives the session data it caches.",
        "",
    ]
    for name, binding in sorted(document["bindings"].items()):
        lines.append(f"{name}:")
        lines.append(f"  key wrapper — {binding['key_wrapper']} "
                     f"({binding['key_wrapper_api']})")
        lines.append(f"  key scope — {binding['key_scope']}")
        lines.append(f"  backup — {binding['backup_exclusion']}")
        lines.append("  purge — " + "; ".join(binding["purge_calls"]))
    return "\n".join(lines) + "\n"


def unmet_obligations(platform: str, observed: dict[str, Any] | None) -> list[str]:
    """Which ADR obligations are NOT discharged on this platform.

    Fail closed twice over: an unknown platform owes every obligation (an
    unrecognized OS is not an OS with no duties), and an obligation the caller
    did not report on counts as unmet (silence is not compliance).
    """
    if platform not in PLATFORM_BINDINGS:
        return list(OBLIGATIONS)
    observed = observed or {}
    return [name for name in OBLIGATIONS if not bool(observed.get(name))]


def purge_file_paths(db_path: str) -> tuple[str, ...]:
    """The exact files a purge must remove (P4A.001 "purge obligations exact").

    The `-wal` and `-shm` siblings are the whole point: deleting only the `.db`
    leaves a write-ahead log on disk that still contains the postings the user
    asked to be gone.
    """
    return (db_path, f"{db_path}-wal", f"{db_path}-shm")


# ==========================================================================
# P4.002 — tokenizers.
# ==========================================================================

# Hangul syllables and jamo, Han, Hiragana/Katakana. Checked BEFORE the
# generic isalnum() test, because Hangul is alphanumeric to Python and would
# otherwise be swept into the Latin path.
_CJK_RE = re.compile(
    r"[ᄀ-ᇿ぀-ヿ㄰-㆏㐀-䶿"
    r"一-鿿ꥠ-꥿가-힣豈-﫿]"
)

NGRAM_N = 2
# Marks "this character starts a run". Only ever emitted for a query whose run
# is too short to form an n-gram; see `query_tokens_ngrams`. "^" cannot collide
# with a real token because segmentation drops punctuation.
_ANCHOR = "^"


def _segment(text: str) -> list[tuple[str, str]]:
    """Split text into ("alnum" | "cjk", run) segments, dropping separators.

    Punctuation and whitespace are boundaries, never tokens. A Korean run
    delimited this way is an eojeol -- the space-delimited word-phrase that
    carries a stem plus its particles -- which is exactly the unit the
    whitespace tokenizer gets wrong.
    """
    segments: list[tuple[str, str]] = []
    current_kind: str | None = None
    start = 0
    for index, char in enumerate(text or ""):
        if _CJK_RE.match(char):
            kind = "cjk"
        elif char.isalnum():
            kind = "alnum"
        else:
            kind = None
        if kind != current_kind:
            if current_kind is not None:
                segments.append((current_kind, text[start:index]))
            current_kind = kind
            start = index
    if current_kind is not None:
        segments.append((current_kind, (text or "")[start:]))
    return segments


def tokenize_words(text: str) -> list[str]:
    """Whitespace/CJK-aware tokenizer — the baseline.

    Latin and digit runs are lowercased whole words, which is right for
    identifiers ("PPAP", "DEMO-4821-C" -> demo/4821/c). Korean runs are kept
    whole, which is what a whitespace tokenizer necessarily does and is
    precisely where it fails: the transcript's "힘을" is one token, so a query
    for "힘" matches nothing.
    """
    tokens: list[str] = []
    for kind, run in _segment(text):
        tokens.append(run.lower() if kind == "alnum" else run)
    return tokens


def tokenize_ngrams(text: str, n: int = NGRAM_N) -> list[str]:
    """Character-n-gram tokenizer for CJK, whole words for Latin.

    n-gramming Latin as well would turn "PPAP" into {pp, pa, ap} and match
    every acronym in the plant, so the split is deliberate: n-grams solve
    agglutination, and agglutination is a Korean problem.

    Each CJK run also emits an anchor token for its first character, which is
    the only way a one-syllable query can be answered without indexing every
    Hangul unigram (which would match almost everything).
    """
    tokens: list[str] = []
    for kind, run in _segment(text):
        if kind == "alnum":
            tokens.append(run.lower())
            continue
        tokens.append(_ANCHOR + run[0])
        for index in range(len(run) - n + 1):
            tokens.append(run[index:index + n])
    return tokens


def query_tokens_ngrams(query: str, n: int = NGRAM_N) -> list[str]:
    """Query-side n-grams. Differs from the index side on purpose.

    A query's CJK run emits only its n-grams and NOT its anchor, because the
    term the user typed is often a morpheme sitting inside a compound noun
    written without spaces ("매니폴드" inside "냉각수매니폴드"); requiring the
    anchor would refuse those. A run too short to form an n-gram falls back to
    the anchor, which costs the ability to match that syllable mid-word --
    a deliberate trade for not indexing unigrams.
    """
    tokens: list[str] = []
    for kind, run in _segment(query):
        if kind == "alnum":
            tokens.append(run.lower())
        elif len(run) < n:
            tokens.append(_ANCHOR + run[0])
        else:
            for index in range(len(run) - n + 1):
                tokens.append(run[index:index + n])
    return tokens


@dataclass(frozen=True)
class Tokenizer:
    """A tokenizer is an index-side function plus a query-side function.

    They are not the same function: the index must store enough to be probed,
    the query must ask for the least that still identifies a match. Keeping
    both on one object is what stops a catalog being probed with the wrong
    half of a pair.
    """

    name: str
    index: Callable[[str], list[str]]
    query: Callable[[str], list[str]]


WORD_TOKENIZER = Tokenizer("words", tokenize_words, tokenize_words)
NGRAM_TOKENIZER = Tokenizer("ngram2", tokenize_ngrams, query_tokens_ngrams)

# The default is the n-gram tokenizer because the bakeoff measured it, not
# because CJK n-grams are conventional. Re-run
# `tests/test_search_index.py -k bakeoff` after touching either tokenizer.
DEFAULT_TOKENIZER = NGRAM_TOKENIZER

TOKENIZERS: dict[str, Tokenizer] = {
    WORD_TOKENIZER.name: WORD_TOKENIZER,
    NGRAM_TOKENIZER.name: NGRAM_TOKENIZER,
}


# --------------------------------------------------------------------------
# The frozen bakeoff fixtures (P4.002 "frozen Korean/ID query set").
#
# Frozen means versioned and defined once: the bakeoff is only a measurement
# if the thing being measured cannot quietly change underneath it. Bump the
# version when the fixtures change, so a moved number is traceable to a moved
# corpus rather than to a code change.
# --------------------------------------------------------------------------

FROZEN_QUERY_SET_VERSION = 2

FROZEN_CORPUS: tuple[tuple[str, str], ...] = (
    ("d1", "체크 밸브의 스프링 힘을 다시 측정했습니다"),
    ("d2", "냉각수 매니폴드 누설 시험은 통과했습니다"),
    ("d3", "배기 매니폴드는 이번 주에 다루지 않습니다"),
    ("d4", "PPAP submission for the check valve is due on Friday"),
    ("d5", "part DEMO-4821-C failed the pressure test at 250 kPa"),
    ("d6", "주조 공정에서 치수 정밀도 문제가 발견되었습니다"),
    ("d7", "추가공정 없이 진행하기로 결정했습니다"),
    ("d8", "Cpk for the valve seat is above 1.67"),
    ("d9", "스프링 힘 사양을 변경해야 합니다"),
    ("d10", "체크밸브 시트 마모를 확인해 주세요"),
)

# (query, doc_ids that a human considers relevant). The Korean entries are the
# interesting ones: each has a query term that appears in the corpus wearing a
# particle or inside a compound.
FROZEN_QUERIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("스프링 힘", ("d1", "d9")),          # 힘 -> 힘을 : particle attached
    ("체크 밸브", ("d1", "d10")),         # 밸브 -> 밸브의, and spaceless 체크밸브
    ("매니폴드", ("d2", "d3")),           # compound noun, both manifolds
    ("누설", ("d2",)),                    # 누설 -> 누설 (bare) inside a phrase
    ("치수", ("d6",)),                    # 치수 -> 치수 (bare)
    ("가공", ()),                         # no doc is about machining; d7 is
                                          # "추가공정" (an additional process)
    ("PPAP", ("d4",)),
    ("DEMO-4821-C", ("d5",)),
    ("Cpk", ("d8",)),
    ("check valve", ("d4",)),
)


def _matches(tokenizer: Tokenizer, document_text: str, query: str) -> bool:
    """AND semantics: every query probe must be present in the document."""
    indexed = set(tokenizer.index(document_text))
    probes = tokenizer.query(query)
    return bool(probes) and all(probe in indexed for probe in probes)


def bakeoff(
    tokenizer: Tokenizer,
    corpus: Sequence[tuple[str, str]] = FROZEN_CORPUS,
    queries: Sequence[tuple[str, Sequence[str]]] = FROZEN_QUERIES,
) -> dict:
    """Measure one tokenizer over the frozen set. Pure, no database.

    Reports recall and precision separately because they trade against each
    other here: n-grams recover the agglutinated matches a whitespace
    tokenizer loses, and pay for it by matching morphemes that happen to sit
    inside unrelated compounds. A single F-score would hide which side moved.
    """
    true_positives = false_positives = false_negatives = 0
    per_query: list[dict] = []
    for query, relevant in queries:
        expected = set(relevant)
        retrieved = {doc_id for doc_id, text in corpus
                     if _matches(tokenizer, text, query)}
        hits = retrieved & expected
        misses = expected - retrieved
        spurious = retrieved - expected
        true_positives += len(hits)
        false_negatives += len(misses)
        false_positives += len(spurious)
        per_query.append({
            "query": query,
            "expected": sorted(expected),
            "retrieved": sorted(retrieved),
            "missed": sorted(misses),
            "spurious": sorted(spurious),
        })
    recall = (true_positives / (true_positives + false_negatives)
              if (true_positives + false_negatives) else 0.0)
    precision = (true_positives / (true_positives + false_positives)
                 if (true_positives + false_positives) else 0.0)
    return {
        "tokenizer": tokenizer.name,
        "query_set_version": FROZEN_QUERY_SET_VERSION,
        "queries": len(queries),
        "documents": len(corpus),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "recall": recall,
        "precision": precision,
        "per_query": per_query,
    }


# ==========================================================================
# P4.004 — glossary expansion, visible and filterable.
# ==========================================================================

@dataclass(frozen=True)
class Expansion:
    """One alternate query the search will ALSO run, and the term behind it.

    Carried through to every hit. An expanded search is a search the user did
    not type; if the result cannot say which glossary entry put it there, the
    user has no way to tell a good match from the glossary being too eager.
    """

    source_term: str
    expanded_term: str
    direction: str  # "en->ko" or "ko->en"

    def to_dict(self) -> dict:
        return asdict(self)


def load_glossary_pairs() -> dict[str, str]:
    """The domain glossary as {english: korean}.

    Imported lazily: the terminology engine is the translation pipeline's
    dependency, and a process that only wants the ADR or the tokenizers should
    not have to load a glossary to get them.
    """
    from terminology import load_domain_glossary
    return dict(load_domain_glossary())


def expand_query(
    query: str,
    glossary: dict[str, str] | None,
    *,
    disabled_terms: Iterable[str] = (),
) -> list[Expansion]:
    """Every alternate form this query should also look for.

    Matching is substring-on-the-raw-query rather than token-based, because
    glossary entries are multi-word ("coolant manifold") and a token-based
    match would miss them. The cost is over-expansion: a short entry inside a
    longer one fires too, which is the false-positive source
    `measure_expansion_false_positives()` exists to quantify.
    """
    if not glossary:
        return []
    disabled = {term.casefold() for term in disabled_terms}
    lowered = (query or "").casefold()
    expansions: list[Expansion] = []
    for english, korean in glossary.items():
        if not english or not korean:
            continue
        if english.casefold() in disabled or korean in disabled:
            continue
        if english.casefold() in lowered and korean not in (query or ""):
            expansions.append(Expansion(english, korean, "en->ko"))
        elif korean and korean in (query or "") and english.casefold() not in lowered:
            expansions.append(Expansion(korean, english, "ko->en"))
    expansions.sort(key=lambda e: (e.direction, e.source_term))
    return expansions


def measure_expansion_false_positives(
    corpus: Sequence[tuple[str, str]],
    queries: Sequence[tuple[str, Sequence[str]]],
    glossary: dict[str, str],
    *,
    tokenizer: Tokenizer = DEFAULT_TOKENIZER,
) -> dict:
    """What glossary expansion ADDS, split into right and wrong.

    Reported as "added" counts rather than as an overall precision figure,
    because the decision this feeds is "should expansion be on by default",
    and that decision needs to see the two effects separately: recall the
    literal query could never have reached, versus documents dragged in by a
    glossary entry that merely happens to be a substring.
    """
    added_true = added_false = 0
    baseline_true = 0
    expected_total = 0
    details: list[dict] = []
    for query, relevant in queries:
        expected = set(relevant)
        expected_total += len(expected)
        literal = {doc_id for doc_id, text in corpus
                   if _matches(tokenizer, text, query)}
        baseline_true += len(literal & expected)
        expansions = expand_query(query, glossary)
        expanded: set[str] = set()
        for expansion in expansions:
            expanded |= {doc_id for doc_id, text in corpus
                         if _matches(tokenizer, text, expansion.expanded_term)}
        newly = expanded - literal
        added_true += len(newly & expected)
        added_false += len(newly - expected)
        details.append({
            "query": query,
            "expansions": [e.to_dict() for e in expansions],
            "added_correct": sorted(newly & expected),
            "added_wrong": sorted(newly - expected),
        })
    added_total = added_true + added_false
    return {
        "queries": len(queries),
        "baseline_true_positives": baseline_true,
        "added_true_positives": added_true,
        "added_false_positives": added_false,
        "expansion_precision": (added_true / added_total
                                if added_total else 0.0),
        "baseline_recall": (baseline_true / expected_total
                            if expected_total else 0.0),
        "expanded_recall": ((baseline_true + added_true) / expected_total
                            if expected_total else 0.0),
        "per_query": details,
    }


# ==========================================================================
# P4.003 — authorization scope.
# ==========================================================================

@dataclass(frozen=True)
class Scope:
    """Which sessions and projects this search is authorized to see.

    There is deliberately no `Scope.everything()`. Every leak of this kind
    starts as a convenience constructor that one call site uses "just for
    admin", and the scope predicate is the only thing standing between a
    query and another project's meetings. Bulk operations that genuinely need
    to cross the boundary (rebuild, delete) are separate methods with names
    that say so.
    """

    session_ids: frozenset[str] = frozenset()
    project_ids: frozenset[str] = frozenset()

    @classmethod
    def for_session(cls, session_id: str) -> "Scope":
        """The DEFAULT scope: the meeting you are in, and nothing else."""
        return cls(session_ids=frozenset({str(session_id)}))

    @classmethod
    def for_project(cls, project_id: str) -> "Scope":
        return cls(project_ids=frozenset({str(project_id)}))

    def is_empty(self) -> bool:
        return not self.session_ids and not self.project_ids


@dataclass(frozen=True)
class SourceDocument:
    """A unit of indexable text, owned by a session folder.

    The text is passed in and never stored. `source_digest` is what lets the
    catalog notice it has gone stale relative to the folder that owns it.
    """

    doc_id: str
    session_id: str
    project_id: str
    text: str

    @property
    def source_digest(self) -> str:
        return hashlib.sha256((self.text or "").encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SearchHit:
    """A POINTER back into a session folder, not a rendered result.

    There is no snippet field, and that is the design: the catalog holds no
    meeting text, so the caller must go read the session folder to show the
    user anything. See `P4.001` in the module docstring.
    """

    doc_id: str
    session_id: str
    project_id: str
    matched_tokens: int
    expansion: Expansion | None = None

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "session_id": self.session_id,
            "project_id": self.project_id,
            "matched_tokens": self.matched_tokens,
            "expansion": self.expansion.to_dict() if self.expansion else None,
        }


# ==========================================================================
# P4.001 / P4.005 — the catalog.
# ==========================================================================

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS meta ("
    "  key TEXT PRIMARY KEY,"
    "  value TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS documents ("
    "  doc_id TEXT PRIMARY KEY,"
    "  session_id TEXT NOT NULL,"
    "  project_id TEXT NOT NULL,"
    "  source_digest TEXT NOT NULL,"
    "  indexed_at REAL NOT NULL)",
    # WITHOUT ROWID: the whole row is the key, so the extra rowid index would
    # roughly double the largest table for nothing.
    "CREATE TABLE IF NOT EXISTS postings ("
    "  token BLOB NOT NULL,"
    "  doc_id TEXT NOT NULL,"
    "  PRIMARY KEY (token, doc_id)) WITHOUT ROWID",
    "CREATE INDEX IF NOT EXISTS postings_by_doc ON postings(doc_id)",
    "CREATE INDEX IF NOT EXISTS documents_by_session ON documents(session_id)",
    "CREATE INDEX IF NOT EXISTS documents_by_project ON documents(project_id)",
)

_KEY_CHECK_MESSAGE = b"malbit-search-index-key-check-v1"


class SearchIndex:
    """A rebuildable, keyed, scope-enforcing catalog over session text.

    Never the source of truth. Every method that could be mistaken for one
    (`search`) returns pointers; the ones that repair it (`rebuild`,
    `reset`) are always safe to call, because everything in here is derivable
    from the session folders.
    """

    DEFAULT_FILENAME = "search-index.db"

    def __init__(self, path: str, *, key: bytes,
                 tokenizer: Tokenizer = DEFAULT_TOKENIZER):
        if not isinstance(key, (bytes, bytearray)) or len(key) < MIN_KEY_BYTES:
            # Fail closed. A missing or short key means the platform key
            # wrapper did not hand one over, and indexing meeting terms under
            # a guessable key is worse than not indexing them.
            raise SearchIndexError(
                f"the index needs a key of at least {MIN_KEY_BYTES} bytes "
                f"from the platform key wrapper (see ADR-P4A-001)")
        self.path = path
        self._key = bytes(key)
        self._tokenizer = tokenizer

        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, mode=0o700, exist_ok=True)
        # isolation_level=None: explicit transactions only. VACUUM and
        # wal_checkpoint cannot run inside the implicit transaction sqlite3
        # would otherwise open, and P4.005 depends on both.
        self._db = sqlite3.connect(path, isolation_level=None)
        # Must precede any write: secure_delete only zeroes pages freed after
        # it is set.
        self._db.execute("PRAGMA secure_delete=ON")
        self._db.execute("PRAGMA journal_mode=WAL")
        # NORMAL, not FULL. This is a cache; a torn write costs a rebuild, and
        # paying an fsync per commit to protect derivable data would slow the
        # thing down for no durability that matters.
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._restrict_permissions()
        self._ensure_schema()

    # -- lifecycle ---------------------------------------------------------

    def _restrict_permissions(self) -> None:
        """ADR obligation `catalog_permissions_owner_only`, best effort.

        chmod is meaningful on macOS and a near-no-op on Windows, where the
        obligation is discharged by the ACL on %LOCALAPPDATA%. Failing to
        chmod is therefore not fatal -- `unmet_obligations()` is where the
        platform reports whether it actually holds.
        """
        for target in (self.path, f"{self.path}-wal", f"{self.path}-shm"):
            try:
                if os.path.exists(target):
                    os.chmod(target, 0o600)
            except OSError:
                pass

    def _ensure_schema(self) -> None:
        for statement in _SCHEMA:
            self._db.execute(statement)
        stored = dict(self._db.execute("SELECT key, value FROM meta"))

        expected_check = hmac.new(
            self._key, _KEY_CHECK_MESSAGE, hashlib.sha256).hexdigest()
        if not stored:
            self._db.executemany(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                [("schema_version", str(INDEX_SCHEMA_VERSION)),
                 ("tokenizer", self._tokenizer.name),
                 ("key_check", expected_check)],
            )
            return

        if stored.get("schema_version") != str(INDEX_SCHEMA_VERSION):
            raise SearchIndexError(
                f"catalog schema {stored.get('schema_version')!r} != "
                f"{INDEX_SCHEMA_VERSION}; rebuild it")
        if stored.get("key_check") != expected_check:
            # A different key means every stored digest is unreadable garbage.
            # Refusing is the honest answer: silently returning no results
            # would look like an empty archive.
            raise SearchIndexError(
                "catalog was built with a different key; rebuild it")
        if stored.get("tokenizer") != self._tokenizer.name:
            raise SearchIndexError(
                f"catalog was built with the {stored.get('tokenizer')!r} "
                f"tokenizer, not {self._tokenizer.name!r}; rebuild it")

    def close(self) -> None:
        try:
            self._db.close()
        except sqlite3.Error:
            pass

    def __enter__(self) -> "SearchIndex":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # -- token digests -----------------------------------------------------

    def _digest(self, token: str) -> bytes:
        return hmac.new(self._key, token.encode("utf-8"),
                        hashlib.sha256).digest()[:TOKEN_DIGEST_BYTES]

    def token_digest(self, token: str) -> bytes:
        """Exposed so a delete test can look for the exact bytes on disk."""
        return self._digest(token)

    # -- indexing (P4.001) -------------------------------------------------

    def index_document(self, document: SourceDocument) -> int:
        """Index or re-index one document. Returns the posting count."""
        digests = {self._digest(token)
                   for token in self._tokenizer.index(document.text)}
        self._db.execute("BEGIN")
        try:
            self._db.execute("DELETE FROM postings WHERE doc_id = ?",
                             (document.doc_id,))
            self._db.execute(
                "INSERT OR REPLACE INTO documents "
                "(doc_id, session_id, project_id, source_digest, indexed_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (document.doc_id, document.session_id, document.project_id,
                 document.source_digest, time.time()),
            )
            self._db.executemany(
                "INSERT OR IGNORE INTO postings (token, doc_id) VALUES (?, ?)",
                [(digest, document.doc_id) for digest in digests],
            )
            self._db.execute("COMMIT")
        except sqlite3.Error:
            self._db.execute("ROLLBACK")
            raise
        return len(digests)

    def rebuild(self, documents: Iterable[SourceDocument]) -> dict:
        """Throw the catalog away and build it again from source.

        Always safe, by construction: nothing is stored here that is not
        derivable from the session folders, so this is the repair for a
        corrupt catalog, a schema change, a key rotation and a tokenizer
        change alike.
        """
        self._db.execute("BEGIN")
        try:
            self._db.execute("DELETE FROM postings")
            self._db.execute("DELETE FROM documents")
            self._db.execute("COMMIT")
        except sqlite3.Error:
            self._db.execute("ROLLBACK")
            raise
        count = 0
        postings = 0
        for document in documents:
            postings += self.index_document(document)
            count += 1
        self.checkpoint()
        return {"documents": count, "postings": postings}

    def reset(self) -> None:
        """Empty the catalog without deleting the file."""
        self.rebuild(())

    def verify_against_sources(
        self, documents: Iterable[SourceDocument],
    ) -> dict[str, list[str]]:
        """Compare the catalog with the session folders. The folders win.

        Returns what is missing (in source, not indexed), changed (indexed
        under a different digest) and orphaned (indexed, but the source is
        gone). All three are the catalog's problem, never the source's.
        """
        indexed = dict(self._db.execute(
            "SELECT doc_id, source_digest FROM documents"))
        missing: list[str] = []
        changed: list[str] = []
        seen: set[str] = set()
        for document in documents:
            seen.add(document.doc_id)
            stored = indexed.get(document.doc_id)
            if stored is None:
                missing.append(document.doc_id)
            elif stored != document.source_digest:
                changed.append(document.doc_id)
        orphaned = sorted(set(indexed) - seen)
        return {"missing": sorted(missing), "changed": sorted(changed),
                "orphaned": orphaned}

    # -- search (P4.003 / P4.004) -----------------------------------------

    def search(
        self,
        query: str,
        scope: Scope,
        *,
        glossary: dict[str, str] | None = None,
        disabled_expansions: Iterable[str] = (),
        limit: int = 50,
    ) -> list[SearchHit]:
        """Search within an explicit scope. There is no implicit one.

        `scope` is positional and required. An empty scope raises rather than
        matching everything or matching nothing: both silent readings are
        wrong, and only one of them is catastrophic, so neither is chosen.
        """
        if not isinstance(scope, Scope):
            raise SearchScopeError(
                "search requires an explicit Scope; see P4.003")
        if scope.is_empty():
            raise SearchScopeError(
                "an empty Scope is ambiguous between 'nothing' and "
                "'everything'; name the sessions or projects")

        results: dict[str, SearchHit] = {}
        for hit in self._run(query, scope, limit, expansion=None):
            results.setdefault(hit.doc_id, hit)

        for expansion in expand_query(query, glossary,
                                      disabled_terms=disabled_expansions):
            for hit in self._run(expansion.expanded_term, scope, limit,
                                 expansion=expansion):
                # The literal query wins attribution: a document that the
                # user's own words already found should not be labelled as a
                # glossary hit.
                results.setdefault(hit.doc_id, hit)

        return sorted(results.values(),
                      key=lambda h: (-h.matched_tokens, h.doc_id))[:limit]

    def _run(self, query: str, scope: Scope, limit: int,
             *, expansion: Expansion | None) -> list[SearchHit]:
        probes = sorted({self._digest(token)
                         for token in self._tokenizer.query(query)})
        if not probes:
            return []

        clauses = []
        parameters: list[Any] = list(probes)
        token_placeholders = ",".join("?" for _ in probes)

        # The scope predicate goes in the WHERE clause, not in a Python filter
        # over the result rows. A post-filter is only as correct as every code
        # path that touches the list afterwards; this one the database
        # enforces before ranking or LIMIT can see the row.
        if scope.session_ids:
            clauses.append(
                "d.session_id IN (%s)"
                % ",".join("?" for _ in scope.session_ids))
            parameters.extend(sorted(scope.session_ids))
        if scope.project_ids:
            clauses.append(
                "d.project_id IN (%s)"
                % ",".join("?" for _ in scope.project_ids))
            parameters.extend(sorted(scope.project_ids))
        scope_sql = " OR ".join(clauses)

        parameters.append(len(probes))
        parameters.append(limit)
        rows = self._db.execute(
            f"SELECT d.doc_id, d.session_id, d.project_id, "
            f"       COUNT(DISTINCT p.token) AS hits "
            f"FROM postings p JOIN documents d ON d.doc_id = p.doc_id "
            f"WHERE p.token IN ({token_placeholders}) AND ({scope_sql}) "
            f"GROUP BY d.doc_id "
            f"HAVING hits = ? "
            f"ORDER BY hits DESC, d.doc_id ASC "
            f"LIMIT ?",
            parameters,
        ).fetchall()
        return [SearchHit(doc_id=row[0], session_id=row[1], project_id=row[2],
                          matched_tokens=row[3], expansion=expansion)
                for row in rows]

    # -- delete / checkpoint / purge (P4.005, P4A.001) --------------------

    def checkpoint(self) -> None:
        """`wal_checkpoint(TRUNCATE)` — empty the write-ahead log.

        Not a performance call. Until this runs, deleted postings are still
        sitting in the `-wal` file, and "removed from the database" would be
        a claim about the query planner rather than about the disk.
        """
        self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def delete_session(self, session_id: str) -> dict:
        """Remove a session from the catalog, bytes included.

        The four steps are all load-bearing. DELETE frees the pages
        (`secure_delete=ON`, set at connect, zeroes them). The first
        checkpoint empties the `-wal` where the pre-delete rows still live.
        VACUUM rewrites the main file so nothing survives in the freelist.
        The second checkpoint empties the `-wal` again, because VACUUM's own
        writes went through it.
        """
        removed_postings = self._db.execute(
            "SELECT COUNT(*) FROM postings WHERE doc_id IN "
            "(SELECT doc_id FROM documents WHERE session_id = ?)",
            (session_id,),
        ).fetchone()[0]
        self._db.execute("BEGIN")
        try:
            self._db.execute(
                "DELETE FROM postings WHERE doc_id IN "
                "(SELECT doc_id FROM documents WHERE session_id = ?)",
                (session_id,),
            )
            cursor = self._db.execute(
                "DELETE FROM documents WHERE session_id = ?", (session_id,))
            removed_documents = cursor.rowcount
            self._db.execute("COMMIT")
        except sqlite3.Error:
            self._db.execute("ROLLBACK")
            raise
        self.checkpoint()
        self._db.execute("VACUUM")
        self.checkpoint()
        return {"documents_removed": removed_documents,
                "postings_removed": removed_postings}

    def residual_files(self) -> list[str]:
        """Which of the ADR's purge targets are still on disk."""
        return [path for path in purge_file_paths(self.path)
                if os.path.exists(path)]

    def destroy(self) -> list[str]:
        """Close and remove the catalog and both SQLite siblings.

        Returns whatever is STILL there afterwards, so a caller can assert the
        purge obligation held rather than assume it. The wrapped key is the
        platform layer's to delete -- see the binding's `purge_calls`.
        """
        self.close()
        for path in purge_file_paths(self.path):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            except OSError:
                pass
        return [path for path in purge_file_paths(self.path)
                if os.path.exists(path)]
