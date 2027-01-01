"""Small, local, provenance-aware translation memory.

Only explicitly human-approved rows are eligible by default.  A development
run may opt into ``machine_adjudicated`` rows, but that requires an explicit
constructor flag and never changes the evidence label on disk.  Retrieval is a
deterministic character-ngram similarity—not another resident model competing
with Whisper/Ollama for unified memory.

R-19 (2026-08-08 QA audit §6.3, appendix §F/B8) — WHY THIS FILE GREW
-------------------------------------------------------------------
The audit's accuracy verdict was that this product is *data*-starved, not
model-starved, and that fuzzy-match prompting over a verified memory is the
best accuracy-per-effort lever available: manufacturing meetings repeat
the same engineering status and scheduling sentences week after week. An exact
hit skips MT entirely (0 ms instead of
the measured p50 1,666 / p95 3,920 ms of `mt_total_ms`), and a near hit is
worth roughly +2-5 COMET on the matched segment while making the wording
CONSISTENT across meetings — which is what a counterparty actually notices.

Three things were added, and one thing was deliberately not:

  * `retrieve()` — BM25-style fuzzy retrieval over an inverted character-ngram
    index, so lookup does not rescan every row (`search()` is O(rows) with a
    fresh normalise + ngram build per row per call; that is fine for the empty
    production memory and quadratic-feeling once a real memory exists).
    Explicitly enabled by callers with ``fuzzy=True``; otherwise it
    delegates to the historical `search()` so behaviour is byte-identical to
    today.
  * `exact()` is an O(1) dict probe. Recent explicit transcript corrections
    override older exact pairs. Other rows retain their historical precedence.
  * `lookup()` / `format_examples()` — one call for the translator, and a
    prompt block whose text is character-identical to the one
    `Qwen3PromptAdapter._memory_block` already emits, so wiring can move to it
    without changing a single prompt token.

  * NOT loosened: the provenance gate.  `human_verified is True and
    status == "approved"` stays exactly as strict as it was
    (QA_AUDIT_2026-08-08_APPENDIX.md §A "Data gate": every eval producer
    hardcodes ``human_verified: False`` and no path promotes eval rows into
    this memory — that is the correct state, not a bug).  `harvest_candidate()`
    exists precisely so that an automated harvester (e.g. the R-23 QE gate
    picking high-confidence pairs) has an obvious, greppable way to write a
    row that this loader will REFUSE until a human approves it.  Nothing may
    be relabelled human-verified without real human review.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import math
import os
import re
import unicodedata
from pathlib import Path

from platform_paths import refuse_isolated_owner_glossary

_SPACE = re.compile(r"\s+")

DIRECTIONS = frozenset({"ko-en", "en-ko"})
HUMAN_TIER = "human_verified"
FUZZY_APPROVAL_SCOPE = "reusable_phrase"
_VARIABLE_FACT_RE = re.compile(
    r"\d|[$₩€£]|\b(?:today|tomorrow|yesterday|monday|tuesday|wednesday|"
    r"thursday|friday|saturday|sunday|january|february|march|april|may|june|"
    r"july|august|september|october|november|december)\b|"
    r"(?:오늘|내일|어제|월요일|화요일|수요일|목요일|금요일|토요일|일요일|"
    r"\d+\s*(?:월|일|년|시|분))",
    re.IGNORECASE,
)

# BM25 constants.  Standard Robertson/Sparck-Jones defaults; `b` is lowered
# from the usual 0.75 because our "documents" are single sentences whose
# lengths vary far less than a document corpus's do, and full length
# normalisation over-penalises the longer, more specific memory entries that
# are the useful ones here.
BM25_K1 = 1.2
BM25_B = 0.5
NGRAM_SIZE = 3


def _normalise(text: str) -> str:
    return _SPACE.sub(" ", unicodedata.normalize("NFC", text or "").casefold()).strip()


def manual_correction_order(provenance: object) -> tuple[float, int] | None:
    """Order an explicit correction by its saved time and archive revision."""
    if not isinstance(provenance, dict) or provenance.get("kind") != "manual_transcript_correction":
        return None
    native_time = provenance.get("correction_ts_unix")
    revision = provenance.get("correction_revision")
    if type(native_time) is int and native_time > 0:
        return native_time, revision if type(revision) is int and revision >= 0 else 0
    saved_time = provenance.get("correction_ts")
    if not isinstance(saved_time, str):
        return None
    try:
        return datetime.fromisoformat(saved_time).timestamp(), 0
    except (OSError, OverflowError, ValueError):
        return None


def _ngrams(text: str, size: int = NGRAM_SIZE) -> set[str]:
    compact = _normalise(text).replace(" ", "")
    if not compact:
        return set()
    if len(compact) <= size:
        return {compact}
    return {compact[index:index + size] for index in range(len(compact) - size + 1)}


def _ngram_counts(text: str, size: int = NGRAM_SIZE) -> dict[str, int]:
    """Multiset version of `_ngrams` — BM25 needs term frequency, and a repeated
    ngram (common in Korean, where the same particle recurs) genuinely is
    evidence of a closer match than a single occurrence."""
    compact = _normalise(text).replace(" ", "")
    if not compact:
        return {}
    if len(compact) <= size:
        return {compact: 1}
    counts: dict[str, int] = {}
    for index in range(len(compact) - size + 1):
        gram = compact[index:index + size]
        counts[gram] = counts.get(gram, 0) + 1
    return counts


def similarity(left: str, right: str) -> float:
    """Jaccard overlap of character trigrams.  The historical scorer, kept
    unchanged: `search()` and `translate.py`'s live path both depend on its
    exact values."""
    a, b = _ngrams(left), _ngrams(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def fuzzy_admission_eligible(row: dict) -> bool:
    """C1b's explicit admission policy for retrieving similar approved sentences.

    Exact-sentence approval is not reusable-phrase approval. Fuzzy retrieval
    therefore requires an explicit owner-authored scope *and* an explicit true
    bit; missing fields fail closed. Rows carrying variable facts (numbers,
    money, dates/times) remain exact-only even if mislabeled reusable, because
    copying their wording into a merely similar sentence is the dangerous case.
    """
    if row.get("human_verified") is not True:
        return False
    if str(row.get("status") or "").lower() != "approved":
        return False
    if row.get("fuzzy_eligible") is not True:
        return False
    if str(row.get("approval_scope") or "") != FUZZY_APPROVAL_SCOPE:
        return False
    source = str(row.get("src") or row.get("source") or "")
    target = str(row.get("ref") or row.get("target") or "")
    return not (_VARIABLE_FACT_RE.search(source) or _VARIABLE_FACT_RE.search(target))


@dataclass(frozen=True)
class MemoryMatch:
    source: str
    target: str
    direction: str
    score: float
    evidence_class: str
    # Explicit line corrections are approved for an identical sentence, but
    # are too little evidence to steer a merely similar sentence.  Exact()
    # may use these rows; both retrieval implementations must skip them.
    fuzzy_eligible: bool = True

    @property
    def is_human_verified(self) -> bool:
        """The only tier allowed to short-circuit MT or to be presented to the
        model as an approved example in production."""
        return self.evidence_class == HUMAN_TIER


@dataclass(frozen=True)
class MemoryLookup:
    """One call's worth of memory for a translator.

    `exact` is the zero-cost path: when it is not None the caller may return
    its target without any MT call at all (after running it through the normal
    validators, exactly as `translate.py` already does).  `examples` are the
    retrieval-augmented prompt examples for when there is no exact hit.
    """

    exact: MemoryMatch | None
    examples: tuple[MemoryMatch, ...] = ()
    scorer: str = "jaccard"

    @property
    def pairs(self) -> list[tuple[str, str]]:
        """The shape `translate.py` already passes as `memory=`."""
        return [(match.source, match.target) for match in self.examples]

    def prompt_prefix(self, direction: str | None = None) -> str:
        if not self.examples:
            return ""
        return format_examples(self.examples,
                               direction or self.examples[0].direction)


def format_examples(matches, direction: str) -> str:
    """Render retrieved pairs as a prompt prefix.

    Character-identical to `Qwen3PromptAdapter._memory_block`'s output for the
    same input (same header, same two-space indent, same trailing blank line),
    so this can replace that method without moving a single prompt token — the
    prompt shape is pinned by `sidecar/tests/test_translation_memory.py` and
    prefill cost is measured per direction (`translate.py`'s 1117/888-token
    prefills, audit §C F4).

    Accepts either `MemoryMatch` objects or plain (source, target) pairs.
    """
    src_lang, tgt_lang = ("EN", "KO") if direction == "en-ko" else ("KO", "EN")
    lines = []
    for item in list(matches)[:3]:
        if isinstance(item, MemoryMatch):
            source, target = item.source, item.target
        else:
            source, target = item
        source = (source or "").strip().replace("\n", " ")
        target = (target or "").strip().replace("\n", " ")
        if source and target:
            lines.append(f"  {src_lang}: {source}\n  {tgt_lang}: {target}")
    if not lines:
        return ""
    return (
        "Locally approved translation examples (reference only — do NOT "
        "repeat or mention them; translate only the new source):\n"
        + "\n".join(lines) + "\n\n"
    )


def harvest_candidate(source: str, target: str, direction: str, *,
                      evidence_class: str = "machine_harvested",
                      confidence: float | None = None,
                      note: str = "") -> dict:
    """Build a TM CANDIDATE row that this loader will refuse to admit.

    The point of this function is that it cannot be used to sneak machine
    output into the human tier: `human_verified` is hard-coded False and
    `status` is ``pending_review``, so `TranslationMemory` drops the row unless
    a human later edits both fields.  An automated harvester (the R-23 QE gate
    selecting its highest-confidence segments) should write THESE, to a review
    file, and nothing else.

    2026-08-08 audit finding, verbatim in spirit: nothing may be relabelled
    human-verified without real human review.  This is the enforcement point.
    """
    row = {
        "direction": direction,
        "src": (source or "").strip(),
        "ref": (target or "").strip(),
        "evidence_class": evidence_class,
        "human_verified": False,
        "status": "pending_review",
    }
    if confidence is not None:
        row["confidence"] = float(confidence)
    if note:
        row["note"] = note
    return row


class _BM25Index:
    """Inverted character-ngram index with BM25 scoring, per direction.

    Character ngrams rather than words because the query side is Korean half
    the time: Korean is agglutinative, so word-level overlap misses
    "압력을 확인하세요" vs "압력을 다시 확인하세요" far more often than
    character ngrams do — which is the same reason the historical `similarity`
    is character-based.  BM25 on top of that buys IDF: a shared ngram from
    "체크밸브" is worth far more evidence than a shared ngram from "합니다",
    and plain Jaccard cannot tell them apart.

    Scores are normalised by the query's self-score, so an identical source
    scores 1.0 and the `minimum` threshold keeps roughly the same meaning it
    had under Jaccard.  Deterministic: no randomness, no dict-order
    dependence in the output (ties are broken on text).
    """

    def __init__(self, documents: list[str]):
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._lengths: list[int] = []
        for index, document in enumerate(documents):
            counts = _ngram_counts(document)
            length = sum(counts.values())
            self._lengths.append(length)
            for gram, tf in counts.items():
                self._postings.setdefault(gram, []).append((index, tf))
        self._count = len(documents)
        total = sum(self._lengths)
        self._avg_length = (total / self._count) if self._count else 0.0

    def _idf(self, gram: str) -> float:
        """Standard BM25 IDF, and note that a gram the corpus has NEVER seen
        gets the maximum value rather than zero.  That matters only through
        the self-score normaliser below: an unseen gram contributes nothing to
        any document's raw score (it has no postings) but must still count
        against the query's ideal score, or a query made mostly of
        out-of-vocabulary text would divide by a tiny ideal and come out
        looking like a near-perfect match.  Caught by
        `test_no_hit_returns_nothing_rather_than_the_least_bad_row`, which
        scored an unrelated sentence at 0.94 before this."""
        df = len(self._postings.get(gram, ()))
        return math.log(1.0 + (self._count - df + 0.5) / (df + 0.5))

    def _term_score(self, idf: float, tf: int, length: int) -> float:
        if tf <= 0:
            return 0.0
        denominator = tf + BM25_K1 * (
            1.0 - BM25_B + BM25_B * (length / self._avg_length if self._avg_length else 1.0)
        )
        return idf * (tf * (BM25_K1 + 1.0)) / denominator

    def score(self, query: str) -> dict[int, float]:
        """`{document index: normalised score in [0, 1]}` for every document
        sharing at least one ngram with the query."""
        counts = _ngram_counts(query)
        if not counts or not self._count:
            return {}
        query_length = sum(counts.values())
        raw: dict[int, float] = {}
        self_score = 0.0
        for gram, query_tf in counts.items():
            idf = self._idf(gram)
            # The denominator a document identical to the query would produce.
            self_score += self._term_score(idf, query_tf, query_length)
            for index, tf in self._postings.get(gram, ()):
                raw[index] = raw.get(index, 0.0) + self._term_score(
                    idf, tf, self._lengths[index])
        if self_score <= 0.0:
            return {}
        return {index: min(1.0, value / self_score) for index, value in raw.items()}


class TranslationMemory:
    def __init__(self, rows=(), *, allow_machine: bool = False):
        self._rows: list[MemoryMatch] = []
        self._exact: dict[tuple[str, str], MemoryMatch] = {}
        correction_orders: dict[tuple[str, str], tuple[float, int]] = {}
        seen: set[tuple[str, str, str, bool]] = set()
        for row in rows:
            direction = str(row.get("direction") or row.get("dir") or "").strip()
            source = str(row.get("src") or row.get("source") or "").strip()
            target = str(row.get("ref") or row.get("target") or "").strip()
            evidence = str(row.get("evidence_class") or "").strip()
            human_approved = (
                row.get("human_verified") is True
                and str(row.get("status") or "approved").lower() == "approved"
            )
            machine_allowed = allow_machine and evidence == "machine_adjudicated"
            if direction not in DIRECTIONS or not source or not target:
                continue
            if not (human_approved or machine_allowed):
                continue
            match = MemoryMatch(
                source, target, direction, 0.0,
                HUMAN_TIER if human_approved else evidence,
                fuzzy_admission_eligible(row) if human_approved else False,
            )
            exact_key = (direction, _normalise(source))
            previous = self._exact.get(exact_key)
            order = manual_correction_order(row.get("provenance")) if human_approved else None
            previous_order = correction_orders.get(exact_key)
            if (
                previous is None
                or (human_approved and not previous.is_human_verified)
                or (order is not None and (previous_order is None or order > previous_order))
            ):
                self._exact[exact_key] = match
                if order is not None:
                    correction_orders[exact_key] = order
            key = (*exact_key, _normalise(target), human_approved)
            if key not in seen:
                seen.add(key)
                self._rows.append(match)
        self._indexes: dict[str, tuple[_BM25Index, list[MemoryMatch]]] = {}

    @classmethod
    def from_jsonl(cls, path: str | Path | None, *, allow_machine: bool = False):
        if not path:
            return cls()
        source = Path(path).expanduser()
        if not source.is_file():
            return cls()
        with source.open("r", encoding="utf-8") as handle:
            try:
                refuse_isolated_owner_glossary(handle)
            except (OSError, ValueError):
                return cls()
            lines = handle.read().splitlines()
        rows = []
        for line in lines:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                rows.append(item)
        return cls(rows, allow_machine=allow_machine)

    # -- exact ------------------------------------------------------------

    def exact(self, text: str, direction: str) -> MemoryMatch | None:
        """The zero-MT-cost fast path.  Normalised equality only — NFC, case
        folded, whitespace collapsed — and nothing looser: an "exact" hit
        bypasses the model entirely, so it has to actually be the same
        sentence."""
        match = self._exact.get((direction, _normalise(text)))
        if match is None:
            return None
        return MemoryMatch(match.source, match.target, match.direction, 1.0,
                           match.evidence_class, match.fuzzy_eligible)

    # -- fuzzy ------------------------------------------------------------

    def search(self, text: str, direction: str, *, limit: int = 3,
               minimum: float = 0.20) -> list[MemoryMatch]:
        """Historical Jaccard retrieval.  UNCHANGED — `translate.py`'s live
        path calls this, so its ranking and thresholds stay pinned."""
        matches = []
        for row in self._rows:
            if row.direction != direction or not row.fuzzy_eligible:
                continue
            score = similarity(text, row.source)
            if score >= minimum:
                matches.append(MemoryMatch(row.source, row.target, row.direction,
                                           score, row.evidence_class,
                                           row.fuzzy_eligible))
        matches.sort(key=lambda row: (-row.score, row.source, row.target))
        return matches[:max(0, limit)]

    def retrieve(self, text: str, direction: str, *, limit: int = 3,
                 minimum: float = 0.20, fuzzy: bool = False,
                 human_only: bool = False) -> list[MemoryMatch]:
        """Top-k similar approved pairs for retrieval-augmented prompting.

        The default delegates to `search()`. Callers may opt into BM25
        by passing `fuzzy=True`.

        `human_only=True` drops any non-human tier even when the memory was
        loaded with ``allow_machine`` — a development memory must not be able
        to leak machine rows into a path that presents them as approved.
        """
        if not fuzzy:
            matches = self.search(text, direction, limit=limit, minimum=minimum)
            return [m for m in matches if m.is_human_verified] if human_only else matches

        index, rows = self._index_for(direction)
        if not rows:
            return []
        scored = index.score(text)
        matches = []
        for position, score in scored.items():
            if score < minimum:
                continue
            row = rows[position]
            if human_only and not row.is_human_verified:
                continue
            matches.append(MemoryMatch(row.source, row.target, row.direction,
                                       score, row.evidence_class,
                                       row.fuzzy_eligible))
        matches.sort(key=lambda row: (-row.score, row.source, row.target))
        return matches[:max(0, limit)]

    def lookup(self, text: str, direction: str, *, limit: int = 3,
               minimum: float = 0.20, fuzzy: bool = False,
               human_only: bool = False) -> MemoryLookup:
        """Exact fast path + retrieval examples in one call.

        When an exact hit exists the examples are empty: there is nothing to
        prompt with, because the caller is about to skip the model.  Otherwise
        any accidental score-1.0 row is dropped from the examples, matching the
        `score < 1.0` filter `translate.py` already applies.
        """
        hit = self.exact(text, direction)
        if hit is not None and (not human_only or hit.is_human_verified):
            return MemoryLookup(hit, (), "exact")
        examples = [m for m in self.retrieve(text, direction, limit=limit,
                                             minimum=minimum, fuzzy=fuzzy,
                                             human_only=human_only)
                    if m.score < 1.0]
        return MemoryLookup(None, tuple(examples), "bm25" if fuzzy else "jaccard")

    def _index_for(self, direction: str):
        cached = self._indexes.get(direction)
        if cached is None:
            rows = [row for row in self._rows
                    if row.direction == direction and row.fuzzy_eligible]
            cached = (_BM25Index([row.source for row in rows]), rows)
            self._indexes[direction] = cached
        return cached

    # -- introspection ----------------------------------------------------

    def tiers(self) -> dict[str, int]:
        """Row counts per evidence class.  Cheap observability for "is the
        memory actually loaded?", which the audit found is answered "no, it is
        empty" in production because ``MALBIT_MT_MEMORY_PATH`` is unset."""
        counts: dict[str, int] = {}
        for row in self._rows:
            counts[row.evidence_class] = counts.get(row.evidence_class, 0) + 1
        return counts

    def rows(self, direction: str | None = None) -> list[MemoryMatch]:
        return [row for row in self._rows
                if direction is None or row.direction == direction]

    def __len__(self) -> int:
        return len(self._rows)
