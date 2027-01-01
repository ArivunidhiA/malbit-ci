"""P2 — cited claims: multi-span evidence, extraction, and an export gate.

A summary that states "the leak rate was out of spec" is worthless in a
manufacturing meeting unless you can jump to the exact seconds of audio where
someone said it. That is what this module is for: every generated claim
carries the spans it came from, and a claim whose evidence does not check out
never reaches an export.

Covers:
* `P2.001` versioned multi-span evidence schema — a claim usually rests on
  SEVERAL utterances (a number in one, the part it applies to in another), so
  evidence is a list of spans, not one pointer.
* `P2.002` dependency graph / reducer — claims can depend on other claims
  ("therefore we ship Friday" rests on "the retest passed"). Invalidating a
  claim must invalidate everything downstream, so this is a real graph with
  cycle rejection, not a flat list.
* `P2.003` bounded extractor — candidate claims are extracted with a hard
  cap, because an unbounded extractor over a 90-minute meeting is how you
  turn a summary feature into a thermal event on a laptop.
* `P2.004` existence/surface checks — a citation must point at a span that
  exists, lies inside the recording, and whose text actually contains what
  the claim says it does. A model that invents a citation is caught here.
* `P2.005` review-priority signals — reviewer time is finite, so order the
  queue by what is most likely wrong and most costly if wrong.
* `P2.008` export gate — nothing unverified leaves.

Nothing here calls a model. Extraction is deterministic and inspectable; the
LLM-authored path feeds candidates INTO this and is checked by it.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable

EVIDENCE_SCHEMA_VERSION = 1
MAX_MEMORY_SOURCE_LINE_IDS = 64
MAX_CITATION_AUDIO_SECONDS = 18 * 60 * 60

# P2.003: hard ceiling on candidates from one session. Chosen so a long
# meeting still produces a reviewable queue rather than an unreadable one.
MAX_CANDIDATES = 200
# Claims shorter than this are almost always fragments, not assertions.
MIN_CLAIM_CHARS = 12


class CitationError(ValueError):
    pass


@dataclass(frozen=True)
class EvidenceSpan:
    """One exact, human-checkable source span.

    Meeting evidence keeps the original five-field wire shape.  Document
    evidence instead carries an immutable source hash and a format-specific
    locator (page, paragraph, slide, sheet/range, or line range).  A third
    variant, ``meeting_memory``, cites a row of the cross-meeting
    ``discussion_items`` table (see meeting_memory.py): there is no audio to
    point at and no document hash to pin, so its resolvability fields are
    instead the meeting this row came from (``session_id``), when
    (``meeting_date``), and its exact source lines (``source_line_ids``).
    ``program`` is optional because explicitly selected meetings need not be
    assigned to one. These fields play the same "how does a human verify
    this" role audio bounds and a locator play for the other two variants.
    Optional fields are omitted from ``to_dict`` so
    existing meeting clients and the v2 chat fixture do not drift merely
    because document or meeting_memory citations exist.
    """

    channel: str = "mic"
    audio_start: float | None = None
    audio_end: float | None = None
    utterance_id: str | None = None
    text: str = ""
    speaker: str | None = None
    session_id: str | None = None
    correction_applied: bool = False
    source_type: str = "meeting"
    source_id: str | None = None
    source_title: str | None = None
    source_hash: str | None = None
    segment_id: str | None = None
    locator: dict | None = None
    # meeting_memory-only fields. `session_id`/`meeting_date` plus source
    # lineage are the resolvability fields; `program` may be absent for an
    # explicitly selected session. `kind`/`who`/`headline` remain accepted
    # for compatibility with old in-process callers, but are deliberately
    # never serialized or offered to the model: they are derived search
    # metadata, not exact transcript evidence.
    program: str | None = None
    meeting_date: str | None = None
    kind: str | None = None
    who: str | None = None
    headline: str | None = None
    source_line_ids: tuple[int, ...] = ()

    def to_dict(self) -> dict:
        if self.source_type == "document":
            return {
                "source_type": "document",
                "source_id": self.source_id,
                "source_title": self.source_title,
                "source_hash": self.source_hash,
                "segment_id": self.segment_id,
                "locator": dict(self.locator or {}),
                "text": self.text,
            }
        if self.source_type == "meeting_memory":
            # Always include the row's resolvability fields (session/date,
            # exact source lines, and text). Program remains present on the
            # wire but may be null for an explicitly selected meeting.
            # -- the same reasoning the document branch above applies to
            # source_id/source_hash/segment_id/locator. Derived classification
            # must not be laundered into a verified citation.
            return {
                "source_type": "meeting_memory",
                "session_id": self.session_id,
                "program": self.program,
                "meeting_date": self.meeting_date,
                "text": self.text,
                "source_line_ids": list(self.source_line_ids),
            }
        # Preserve the pre-knowledge-base wire contract for unnamed legacy
        # spans; canonical speaker attribution is additive when it exists.
        payload = {
            "channel": self.channel,
            "audio_start": self.audio_start,
            "audio_end": self.audio_end,
            "utterance_id": self.utterance_id,
            "text": self.text,
        }
        if self.speaker:
            payload["speaker"] = self.speaker
        if self.session_id:
            payload["session_id"] = self.session_id
        if self.correction_applied:
            payload["correction_applied"] = True
        return payload

    @property
    def duration(self) -> float:
        if self.audio_start is None or self.audio_end is None:
            return 0.0
        return max(0.0, self.audio_end - self.audio_start)


@dataclass
class Claim:
    claim_id: str
    text: str
    evidence: list[EvidenceSpan] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    verified: bool = False
    failures: list[str] = field(default_factory=list)
    schema: int = EVIDENCE_SCHEMA_VERSION
    # Text of rows next to the cited ones (source language included). Only
    # the number check consults it: a quantity spoken one row before the
    # cited row still grounds the claim. Never serialized, never used for
    # outcome checks.
    number_context: str = ""

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "claim_id": self.claim_id,
            "text": self.text,
            "evidence": [span.to_dict() for span in self.evidence],
            "depends_on": list(self.depends_on),
            "verified": self.verified,
            "failures": list(self.failures),
        }


# --------------------------------------------------------------------------
# P2.004 — existence and surface checks.
# --------------------------------------------------------------------------

# Content words a claim asserts that must actually appear in its evidence.
# Numbers are the sharpest signal: a summary that says "250 kPa" when the
# transcript says "150 kPa" is the single most damaging failure this product
# can have, and it is mechanically detectable.
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")


_FULLWIDTH_DIGITS = {0xFF10 + i: ord("0") + i for i in range(10)}


def normalize_digits(text: str) -> str:
    """Fold fullwidth digits (`１２`) to ASCII.

    Korean IME/ASR text carries fullwidth digits; `１２종` and `12 variants`
    state the same number. Other scripts' digits (Arabic-Indic, etc.) stay
    distinct on purpose: no guessing across numeral systems.
    """
    return text.translate(_FULLWIDTH_DIGITS)


def numbers_in(text: str) -> list[str]:
    """Arabic numbers in text. Digits glued to Hangul counters (`12종`) or
    inside part codes (`ABC7B`) are extracted identically on every side."""
    return _NUMBER_RE.findall(normalize_digits(text or ""))

# High-cost binary outcomes for which a citation can mechanically contradict
# a claim.  This intentionally stays small and conservative: it is not an NLI
# model and must not turn ordinary paraphrase into a false rejection.
_OUTCOME_PATTERNS = {
    "pass": (
        re.compile(r"(?<![A-Za-z])pass(?:ed|es)?(?![A-Za-z])", re.I),
        re.compile(r"(?<![A-Za-z])fail(?:ed|s|ure)?(?![A-Za-z])", re.I),
    ),
    "approval": (
        re.compile(r"(?<![A-Za-z])approv(?:e|ed|es|al)(?![A-Za-z])", re.I),
        re.compile(r"(?<![A-Za-z])reject(?:ed|s|ion)?(?![A-Za-z])", re.I),
    ),
    "target": (
        re.compile(r"(?<![A-Za-z])met(?![A-Za-z])", re.I),
        re.compile(r"(?<![A-Za-z])miss(?:ed|es)?(?![A-Za-z])", re.I),
    ),
    "direction": (
        re.compile(r"(?<![A-Za-z])increas(?:e|ed|es)(?![A-Za-z])", re.I),
        re.compile(r"(?<![A-Za-z])decreas(?:e|ed|es)(?![A-Za-z])", re.I),
    ),
    "통과": (re.compile(r"통과"), re.compile(r"실패")),
    "승인": (re.compile(r"승인"), re.compile(r"거부|반려")),
}
_NEGATED_PREFIX = re.compile(
    r"(?:\bnot\b|\bnever\b|\bdid\s+not\b|\bdoes\s+not\b|"
    r"\bwas\s+not\b|\bwere\s+not\b|\bis\s+not\b|\bhas\s+not\b|"
    r"\bhave\s+not\b|\bhad\s+not\b|\baren't\b|\bisn't\b|"
    r"\bwasn't\b|\bweren't\b|\bhasn't\b|\bhaven't\b|\bhadn't\b|"
    r"\bdidn't\b)(?:\s+been)?\s+$",
    re.I,
)
_NEGATED_APPROVAL_SUFFIX = re.compile(
    r"^\s+(?:has|have|had|was|were|is|are)\s+(?:not|never|n't)\s+"
    r"(?:been\s+)?(?:given|granted|received|obtained|approved)\b",
    re.I,
)
_KOREAN_NEGATED_SUFFIX = re.compile(
    r"^(?:하지\s*(?:않|못)|되지\s*(?:않|못)|아니|"
    r"[을를이가은는]?\s*받지\s*(?:않|못))",
)


def _outcome_polarities(text: str) -> dict[str, set[int]]:
    """Return unambiguous positive/negative outcome mentions by family."""
    outcomes: dict[str, set[int]] = {}
    for family, (positive, negative) in _OUTCOME_PATTERNS.items():
        values: set[int] = set()
        for polarity, pattern in ((1, positive), (-1, negative)):
            for match in pattern.finditer(text or ""):
                prefix = (text or "")[max(0, match.start() - 24):match.start()]
                suffix = (text or "")[match.end():match.end() + 24]
                negated = bool(
                    _NEGATED_PREFIX.search(prefix)
                    or (family == "approval"
                        and _NEGATED_APPROVAL_SUFFIX.search(suffix))
                    or _KOREAN_NEGATED_SUFFIX.search(suffix)
                )
                values.add(-polarity if negated else polarity)
        if values:
            outcomes[family] = values
    return outcomes


def verify_claim(
    claim: Claim, *, recording_duration: float | None = None,
) -> list[str]:
    """Return the reasons this claim's citations do not hold up.

    An empty list means every span exists, sits inside the recording, is
    non-degenerate, and the numbers the claim asserts are actually present in
    the cited text. This is deliberately a SURFACE check — it cannot judge
    whether the claim is a fair summary, and does not pretend to. It catches
    fabricated and misattributed citations, which is a different and
    mechanically decidable question.
    """
    failures: list[str] = []
    if not claim.evidence:
        failures.append("no_evidence")

    for index, span in enumerate(claim.evidence):
        where = f"span[{index}]"
        if span.source_type == "document":
            if not span.source_id:
                failures.append(f"{where}:no_source_id")
            if not span.source_hash:
                failures.append(f"{where}:no_source_hash")
            if not span.segment_id:
                failures.append(f"{where}:no_segment_id")
            if not isinstance(span.locator, dict) or not span.locator:
                failures.append(f"{where}:no_locator")
            if not (span.text or "").strip():
                failures.append(f"{where}:no_text")
            continue
        if span.source_type == "meeting_memory":
            # Resolvability check, the meeting_memory analogue of the
            # document branch above: a human must be able to trace this row
            # back to the meeting and exact source lines it came from.
            # kind/who/headline
            # are not checked here for the same reason source_title is not
            # checked for document -- they are cosmetic, not resolvability.
            if not span.session_id:
                failures.append(f"{where}:no_session_id")
            if not span.meeting_date:
                failures.append(f"{where}:no_meeting_date")
            if not (span.text or "").strip():
                failures.append(f"{where}:no_text")
            if (
                not isinstance(span.source_line_ids, tuple)
                or not span.source_line_ids
                or len(span.source_line_ids) > MAX_MEMORY_SOURCE_LINE_IDS
                or any(
                    isinstance(line_id, bool)
                    or not isinstance(line_id, int)
                    or line_id <= 0
                    for line_id in span.source_line_ids
                )
                or len(set(span.source_line_ids)) != len(span.source_line_ids)
            ):
                failures.append(f"{where}:malformed_source_line_ids")
            continue
        if span.audio_start is None or span.audio_end is None:
            failures.append(f"{where}:missing_audio_bounds")
            if not (span.text or "").strip():
                failures.append(f"{where}:no_text")
            continue
        if (not math.isfinite(span.audio_start)
                or not math.isfinite(span.audio_end)):
            failures.append(f"{where}:nonfinite_audio_bounds")
            continue
        if span.audio_end < span.audio_start:
            failures.append(f"{where}:reversed_span")
            continue
        if span.duration <= 0:
            failures.append(f"{where}:empty_span")
        if span.audio_start < 0:
            failures.append(f"{where}:negative_start")
        if span.audio_end > MAX_CITATION_AUDIO_SECONDS:
            failures.append(f"{where}:audio_bound_exceeds_limit")
        if recording_duration is not None and span.audio_end > recording_duration:
            # A citation past the end of the recording cannot be real.
            failures.append(f"{where}:outside_recording")
        if not (span.text or "").strip():
            failures.append(f"{where}:no_text")

    cited_text = " ".join((span.text or "") for span in claim.evidence)
    claim_numbers = set(numbers_in(claim.text or ""))
    cited_numbers = set(numbers_in(cited_text))
    cited_numbers |= set(numbers_in(claim.number_context))
    for number in sorted(claim_numbers - cited_numbers):
        failures.append(f"number_not_in_evidence:{number}")

    claim_outcomes = _outcome_polarities(claim.text or "")
    evidence_outcomes = _outcome_polarities(cited_text)
    for family, claim_values in claim_outcomes.items():
        cited_values = evidence_outcomes.get(family, set())
        # Reject only a single clear claim polarity against a single clear
        # opposite evidence polarity. Mixed evidence ("failed, then passed")
        # is left for human/model interpretation rather than guessed here.
        if (len(claim_values) == 1 and len(cited_values) == 1
                and claim_values != cited_values):
            failures.append(f"outcome_contradicted_by_evidence:{family}")

    return failures


def verify_all(
    claims: Iterable[Claim], *, recording_duration: float | None = None,
) -> list[Claim]:
    """Verify each claim, then propagate failure DOWN the dependency graph.

    P2.002: a claim resting on a claim that failed verification is not itself
    trustworthy, no matter how good its own citations look. Propagating this
    is the difference between a dependency graph and decoration.
    """
    claims = list(claims)
    by_id = {claim.claim_id: claim for claim in claims}
    _reject_cycles(by_id)

    for claim in claims:
        claim.failures = verify_claim(
            claim, recording_duration=recording_duration)
        claim.verified = not claim.failures

    # Repeat until stable: an invalidation can cascade through a chain.
    changed = True
    while changed:
        changed = False
        for claim in claims:
            if not claim.verified:
                continue
            for parent_id in claim.depends_on:
                parent = by_id.get(parent_id)
                if parent is None:
                    claim.verified = False
                    claim.failures.append(f"missing_dependency:{parent_id}")
                    changed = True
                elif not parent.verified:
                    claim.verified = False
                    claim.failures.append(f"unverified_dependency:{parent_id}")
                    changed = True
    return claims


def _reject_cycles(by_id: dict[str, Claim]) -> None:
    """A dependency cycle makes 'is this verified' undecidable. Refuse it at
    the door rather than looping or picking an arbitrary answer."""
    WHITE, GREY, BLACK = 0, 1, 2
    colour = {claim_id: WHITE for claim_id in by_id}

    def visit(claim_id: str, trail: list[str]) -> None:
        colour[claim_id] = GREY
        for parent in by_id[claim_id].depends_on:
            if parent not in by_id:
                continue
            if colour[parent] == GREY:
                raise CitationError(
                    "claim dependency cycle: "
                    + " -> ".join(trail + [claim_id, parent])
                )
            if colour[parent] == WHITE:
                visit(parent, trail + [claim_id])
        colour[claim_id] = BLACK

    for claim_id in by_id:
        if colour[claim_id] == WHITE:
            visit(claim_id, [])


# --------------------------------------------------------------------------
# P2.003 — bounded candidate extraction.
# --------------------------------------------------------------------------

# An utterance is a candidate claim when it asserts something CHECKABLE: a
# number, or a decision/outcome verb. Bare copulas ("is", "are", "was") are
# deliberately excluded -- they match "hello how are you today" as readily as
# a real assertion, and a queue full of greetings is a queue nobody reviews.
# The cost is that vague prose like "the pressure was high" is not extracted;
# that is the right trade, since there is nothing in it to verify.
_ASSERTIVE_RE = re.compile(
    r"(?:\d|"
    r"(?<![A-Za-z])(?:will|must|should|shall|failed|passed|fails|passes|"
    r"increased|decreased|approved|rejected|agreed|decided|confirmed|"
    r"exceeded|met|missed)(?![A-Za-z])|"
    r"(?:했습니다|하겠습니다|였습니다|통과|실패|승인|결정|합의))",
    re.IGNORECASE,
)


def extract_candidates(
    utterances: Iterable[dict], *, max_candidates: int = MAX_CANDIDATES,
) -> list[Claim]:
    """Pull checkable assertions out of a transcript, bounded.

    Deterministic and cheap by design. The cap is not a nicety: an unbounded
    pass over a long meeting produces a queue no human will review, which
    means nothing gets reviewed at all.
    """
    if max_candidates <= 0:
        return []
    candidates: list[Claim] = []
    for utterance in utterances:
        if len(candidates) >= max_candidates:
            break
        text = str(utterance.get("text") or "").strip()
        if len(text) < MIN_CLAIM_CHARS or not _ASSERTIVE_RE.search(text):
            continue
        try:
            start = float(utterance.get("audio_start"))
            end = float(utterance.get("audio_end"))
        except (TypeError, ValueError):
            continue
        span = EvidenceSpan(
            channel=str(utterance.get("channel") or "mic"),
            audio_start=start, audio_end=end,
            utterance_id=(str(utterance["id"]) if utterance.get("id") else None),
            text=text,
        )
        candidates.append(Claim(
            claim_id=f"c{len(candidates)}", text=text, evidence=[span],
        ))
    return candidates


# --------------------------------------------------------------------------
# P2.005 — review priority.
# --------------------------------------------------------------------------

def review_priority(claim: Claim) -> float:
    """Higher means review this sooner.

    Ordered by likelihood-of-wrong times cost-of-wrong: an unverified claim
    outranks a verified one; a claim carrying a NUMBER outranks prose,
    because a wrong number in a manufacturing meeting has real consequences;
    a claim resting on many spans outranks a single-span one, since stitched
    evidence is where misattribution hides.
    """
    score = 0.0
    if not claim.verified:
        score += 100.0
    score += 10.0 * len(claim.failures)
    if _NUMBER_RE.search(claim.text or ""):
        score += 5.0
    score += 2.0 * max(0, len(claim.evidence) - 1)
    score += 1.0 * len(claim.depends_on)
    return score


def review_queue(claims: Iterable[Claim]) -> list[Claim]:
    return sorted(claims, key=lambda c: (-review_priority(c), c.claim_id))


# --------------------------------------------------------------------------
# P2.007 / P2.008 — rendering and the export gate.
# --------------------------------------------------------------------------

def exportable(claims: Iterable[Claim]) -> list[Claim]:
    """Only verified claims may leave. No override, no 'export anyway'.

    P2.008 is the whole reason the rest of this module exists: verification
    that can be bypassed is not verification.
    """
    return [claim for claim in claims if claim.verified]


def render_summary(claims: Iterable[Claim]) -> str:
    """Structured, citation-bearing summary (P2.007).

    Every line carries its timestamps, so a reader can always go listen. A
    claim without evidence cannot appear here, because it cannot be verified,
    and unverified claims never reach this function.
    """
    exported = exportable(claims)
    if not exported:
        return "# Summary\n\n_No verified claims._\n"
    lines = ["# Summary", ""]
    for claim in exported:
        labels: list[str] = []
        for span in claim.evidence:
            if span.source_type == "document":
                locator = json.dumps(span.locator or {}, ensure_ascii=False,
                                     sort_keys=True, separators=(",", ":"))
                labels.append(
                    f"{span.source_title or span.source_id or 'document'} "
                    f"{locator}")
            else:
                labels.append(
                    f"{span.channel} {span.audio_start:.1f}–"
                    f"{span.audio_end:.1f}s")
        cites = ", ".join(labels)
        lines.append(f"- {claim.text.strip()}  \n  _[{cites}]_")
    return "\n".join(lines) + "\n"
