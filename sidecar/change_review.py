"""P6 — change review: did what we just said contradict what we decided before?

The valuable version of this feature says "three weeks ago you recorded the
leak-rate limit as 5 sccm; today someone said 3 sccm — are these the same
thing?" The dangerous version says the same sentence and then quietly rewrites
the old record. This module is built entirely around not being the second one.

Two rules shape everything here:

**A detection is a CANDIDATE, never a fact.** Nothing in this file supersedes,
amends or edits a prior item. `find_candidates` returns candidates; only
`confirm_candidate`, called with a real human identity, produces an amendment
event, and only a confirmed amendment moves an item in the projection. There
is no auto-apply path to disable, because there is no auto-apply path.

**The matcher fails closed.** In a manufacturing meeting the near-misses are
the whole problem: line 3 versus line 5, leak rate versus burst pressure, the
same number restated a month later. A false "these contradict" costs an
engineer's afternoon and, worse, teaches them to stop trusting the flag. So
matching requires agreement on every axis, and any distinguishing identifier
that appears on one side and not the other blocks the match outright.

Covers:
* `P6.001` user-selected scope / prior item — `ReviewScope` is built from what
  the user picked. There is no "all sessions" value; an empty scope raises,
  and an over-wide scope raises rather than silently starting a global scan.
* `P6.002` entity/attribute/time/state matcher — four independent axes, each
  reported separately so a reviewer can see WHY something matched. The
  distractor matrix in the tests is the real specification.
* `P6.003` old/new evidence comparison — both sides carry `Claim` evidence
  (reused from `citations.py`), and the comparison renders the exact quoted
  text and timestamps of each. Nothing is paraphrased; an item whose evidence
  does not verify cannot become a candidate at all.
* `P6.004` human-confirmed relation/amendment — see above. Amendments are
  append-only events over an unchanged prior record, matching how `notes.py`
  treats state.
* `P6.005` representative precision study — proactive (unprompted) detection
  stays off until a study with enough labelled pairs AND enough distractors
  clears the precision floor. The default is off and there is no flag that
  overrides the study.

No model is called from this module. Matching is deterministic so a reviewer
who disagrees with a candidate can be shown exactly which rule produced it.
"""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, asdict
from typing import Iterable, Sequence

from citations import Claim, verify_claim

CHANGE_SCHEMA_VERSION = 1

# P6.002 — how close two entity/attribute strings must be before they are
# treated as naming the same thing. High on purpose: at 0.6 "check valve line
# 3" starts matching "check valve line 5", which is the exact failure that
# makes engineers stop trusting a change flag.
ENTITY_SIMILARITY_FLOOR = 0.8
ATTRIBUTE_SIMILARITY_FLOOR = 0.8

# P6.001 — an upper bound on how many prior items one review may consider. If
# a caller exceeds it, the answer is "narrow your selection", not "start
# scanning". A cap is what keeps "user-selected scope" from degrading into an
# automatic global scan the first time someone selects a busy project.
MAX_PRIOR_ITEMS = 200

# P6.005 — the gate proactive mode must clear. Precision, not recall: an
# unprompted interruption that is wrong is far more expensive than one that
# never fires, because the user paid attention for nothing.
PRECISION_FLOOR = 0.95
MIN_STUDY_PAIRS = 50
MIN_STUDY_DISTRACTORS = 20

CANDIDATE_STATUSES = ("candidate", "confirmed", "rejected")

AMENDMENT_KINDS = frozenset({"relation_confirmed", "relation_rejected"})

# P6.004 — identities that are not a person. Confirming a supersession is an
# act of authority over the meeting record, and these strings are what appears
# when nobody actually decided anything. (Mirrors P3.002's "no `local_user`
# authority" rule; kept as a local constant because P3 is not implemented yet
# and inventing a shared module for it here would be guessing at its shape.)
_NON_IDENTITIES = frozenset({
    "", "local_user", "localuser", "unknown", "system", "auto", "automatic",
    "malbit", "none", "null", "-",
})


class ChangeReviewError(RuntimeError):
    """Base for every refusal this module makes."""


class ScopeError(ChangeReviewError):
    """The review scope is empty, too wide, or reaches outside the selection."""


class ConfirmationError(ChangeReviewError):
    """Something tried to apply a relation no human confirmed."""


# --------------------------------------------------------------------------
# P6.001 — the scope the user actually selected.
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ReviewScope:
    """Which prior material this review is allowed to look at.

    Two selectors, both explicit. `prior_item_ids` is the narrow case — the
    user pointed at specific earlier decisions. `session_ids` is the broader
    one — the user picked particular past meetings. There is deliberately no
    third value meaning "everything": the acceptance criterion is "no
    automatic global scan", and the reliable way to guarantee that is for the
    wide option not to exist.
    """

    session_ids: tuple[str, ...] = ()
    prior_item_ids: tuple[str, ...] = ()
    label: str = ""

    def is_empty(self) -> bool:
        return not self.session_ids and not self.prior_item_ids

    def allows(self, item: "ItemFacts") -> bool:
        # An explicit item selection is the tighter statement of intent, so it
        # wins: picking three decisions must not also drag in their meetings.
        if self.prior_item_ids:
            return item.item_id in self.prior_item_ids
        return item.session_id in self.session_ids


# --------------------------------------------------------------------------
# P6.002 — the facts a change is detected between.
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ItemFacts:
    """One recorded fact: this attribute of this thing had this value, then.

    `claim` carries the exact evidence (reusing `citations.Claim` rather than
    a parallel evidence type) so the old and new side of a candidate can be
    shown against the recording they came from.
    """

    item_id: str
    session_id: str
    entity: str
    attribute: str
    value: str = ""
    state: str = "open"
    effective_time: float = 0.0
    claim: Claim | None = None

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "session_id": self.session_id,
            "entity": self.entity,
            "attribute": self.attribute,
            "value": self.value,
            "state": self.state,
            "effective_time": self.effective_time,
            "claim": self.claim.to_dict() if self.claim else None,
        }


_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace.

    `\\w` already covers Hangul in Python's `re`, so Korean entity names
    survive normalization intact rather than being stripped to nothing.
    """
    return " ".join(_PUNCT_RE.sub(" ", (text or "").lower()).split())


def _token_set(text: str) -> set[str]:
    return set(_normalize(text).split())


def _identifier_tokens(text: str) -> set[str]:
    """Tokens carrying a digit: line numbers, part numbers, revisions, stations.

    These get their own rule because in this domain they are the entire
    difference between two otherwise identical descriptions. "Line 3" and
    "line 5" share three of four words — similarity alone happily calls them
    the same valve. Requiring the identifier sets to be EQUAL is what makes
    the distractor matrix pass, and it is the conservative direction: an
    identifier on only one side means we cannot tell, and cannot-tell must
    resolve to no-match.
    """
    return {token for token in _token_set(text) if any(ch.isdigit() for ch in token)}


def _similarity(left: str, right: str) -> float:
    """Jaccard over normalized tokens; 1.0 for an exact normalized match."""
    left_normalized, right_normalized = _normalize(left), _normalize(right)
    if left_normalized and left_normalized == right_normalized:
        return 1.0
    left_tokens, right_tokens = _token_set(left), _token_set(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _same_thing(left: str, right: str, floor: float) -> bool:
    if _identifier_tokens(left) != _identifier_tokens(right):
        return False
    return _similarity(left, right) >= floor


@dataclass(frozen=True)
class MatchResult:
    """Per-axis verdict. Reported in full even when it fails.

    A reviewer being shown a candidate needs to know which axes carried it,
    and a reviewer NOT being shown one needs a debuggable reason. A bare
    boolean would make both impossible, and an opaque score would invite
    exactly the uncalibrated-confidence problem the citation work already
    rejected.
    """

    matched: bool
    entity: bool
    attribute: bool
    newer: bool
    changed: bool
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)


def match_facts(old: ItemFacts, new: ItemFacts) -> MatchResult:
    """Do these two facts describe the same thing changing?

    All four axes must hold. Any one failing means we do not know that this is
    a change, and "we do not know" is reported as no-match rather than as a
    low-confidence candidate — see MatchResult's docstring.
    """
    reasons: list[str] = []

    entity_ok = _same_thing(old.entity, new.entity, ENTITY_SIMILARITY_FLOOR)
    if not entity_ok:
        reasons.append("entity_mismatch")

    attribute_ok = _same_thing(
        old.attribute, new.attribute, ATTRIBUTE_SIMILARITY_FLOOR)
    if not attribute_ok:
        reasons.append("attribute_mismatch")

    # Strictly newer. Equal timestamps mean two records of the same moment —
    # a transcript restated, a duplicate import — not a decision being
    # revised, and calling that a change would flag every duplicate in the
    # archive.
    newer = new.effective_time > old.effective_time
    if not newer:
        reasons.append("not_newer")

    changed = (_normalize(old.value) != _normalize(new.value)
               or _normalize(old.state) != _normalize(new.state))
    if not changed:
        reasons.append("no_delta")

    matched = entity_ok and attribute_ok and newer and changed
    return MatchResult(
        matched=matched, entity=entity_ok, attribute=attribute_ok,
        newer=newer, changed=changed, reasons=tuple(reasons),
    )


# --------------------------------------------------------------------------
# P6.003 / P6.004 — candidates, and the human confirmation that gates them.
# --------------------------------------------------------------------------

@dataclass
class ChangeCandidate:
    """A PROPOSED old/new relation. Nothing has been amended.

    `status` starts at "candidate" and there is no constructor, factory or
    detection path in this module that produces any other value. The only way
    to reach "confirmed" is `confirm_candidate`, which requires a named human.
    """

    candidate_id: str
    old: ItemFacts
    new: ItemFacts
    match: MatchResult
    status: str = "candidate"
    confirmed_by: str | None = None
    confirmed_at: float | None = None
    rejection_reason: str | None = None
    schema: int = CHANGE_SCHEMA_VERSION

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "candidate_id": self.candidate_id,
            "status": self.status,
            "confirmed_by": self.confirmed_by,
            "confirmed_at": self.confirmed_at,
            "rejection_reason": self.rejection_reason,
            "old": self.old.to_dict(),
            "new": self.new.to_dict(),
            "match": self.match.to_dict(),
        }


def evidence_failures(item: ItemFacts) -> list[str]:
    """Why this item's evidence cannot be shown side by side (P6.003).

    An item with no claim, or whose citations do not check out, is not
    eligible to be either half of a comparison. Showing a reviewer "old said
    X" without being able to play them X is how a review turns into a
    rubber stamp.
    """
    if item.claim is None:
        return ["no_claim"]
    return verify_claim(item.claim)


def find_candidates(
    *,
    scope: ReviewScope,
    prior_items: Sequence[ItemFacts],
    new_facts: Sequence[ItemFacts],
) -> list[ChangeCandidate]:
    """Propose old/new relations within the user's selection. Nothing more.

    Every returned candidate has `status == "candidate"`. This function has no
    parameter, mode or flag that would let it amend anything (P6.004).
    """
    if scope.is_empty():
        raise ScopeError(
            "change review requires an explicitly selected session or prior "
            "item; there is no global scan mode")

    in_scope = [item for item in prior_items if scope.allows(item)]
    if len(in_scope) > MAX_PRIOR_ITEMS:
        raise ScopeError(
            f"{len(in_scope)} prior items in scope exceeds the "
            f"{MAX_PRIOR_ITEMS} review bound; narrow the selection")

    candidates: list[ChangeCandidate] = []
    for old in in_scope:
        if evidence_failures(old):
            continue
        for new in new_facts:
            if evidence_failures(new):
                continue
            if new.item_id == old.item_id:
                continue
            result = match_facts(old, new)
            if not result.matched:
                continue
            candidates.append(ChangeCandidate(
                candidate_id=f"{old.item_id}->{new.item_id}",
                old=old, new=new, match=result,
            ))
    # Deterministic order so the review queue does not reshuffle between runs.
    candidates.sort(key=lambda c: c.candidate_id)
    return candidates


def render_comparison(candidate: ChangeCandidate) -> str:
    """Side-by-side, with the exact evidence for each side (P6.003).

    The quoted text is verbatim from the transcript span, never a summary of
    it. A reviewer deciding whether two statements really conflict is doing
    that on the words that were actually said; a paraphrase would be the
    system quietly making the judgement it is asking the human to make.
    """
    lines = [
        f"# Possible change — {candidate.candidate_id}",
        "",
        f"_status: {candidate.status.upper()} — "
        f"{'no amendment has been applied' if candidate.status != 'confirmed' else 'confirmed by a person'}_",
        "",
    ]
    for label, item in (("BEFORE", candidate.old), ("AFTER", candidate.new)):
        lines.append(f"## {label}")
        lines.append(
            f"- {item.entity} / {item.attribute}: **{item.value or '(no value)'}** "
            f"(state: {item.state})")
        lines.append(f"- session: {item.session_id}")
        for span in (item.claim.evidence if item.claim else []):
            lines.append(
                f"- evidence: {span.channel} {span.audio_start:.2f}–"
                f"{span.audio_end:.2f}s — \"{span.text}\"")
        lines.append("")
    lines.append(
        "## Why this was proposed\n"
        f"- entity match: {candidate.match.entity}\n"
        f"- attribute match: {candidate.match.attribute}\n"
        f"- newer: {candidate.match.newer}\n"
        f"- value or state changed: {candidate.match.changed}")
    return "\n".join(lines) + "\n"


def _check_identity(identity: str | None) -> str:
    name = (identity or "").strip()
    if name.lower() in _NON_IDENTITIES:
        raise ConfirmationError(
            f"{identity!r} is not a person; a supersession needs a named "
            f"human confirmer")
    return name


def confirm_candidate(
    candidate: ChangeCandidate, *, confirmed_by: str, at: float | None = None,
) -> dict:
    """A human states that these two really are the same item changing.

    This is the ONLY function that can move a candidate to "confirmed", and it
    still does not edit the prior item — it returns an append-only amendment
    event, and `project_items` is what interprets it. The old record stays
    exactly as it was recorded, which is what makes the change history
    auditable rather than destructive.
    """
    _check_identity(confirmed_by)
    if candidate.status == "rejected":
        raise ConfirmationError(
            "a rejected candidate cannot be confirmed; re-detect it first")
    for side, item in (("old", candidate.old), ("new", candidate.new)):
        failures = evidence_failures(item)
        if failures:
            raise ConfirmationError(
                f"{side} side evidence does not verify: {', '.join(failures)}")

    candidate.status = "confirmed"
    candidate.confirmed_by = confirmed_by.strip()
    candidate.confirmed_at = float(at if at is not None else time.time())
    return {
        "schema": CHANGE_SCHEMA_VERSION,
        "event_id": uuid.uuid4().hex,
        "kind": "relation_confirmed",
        "at": candidate.confirmed_at,
        "candidate_id": candidate.candidate_id,
        "old_item_id": candidate.old.item_id,
        "new_item_id": candidate.new.item_id,
        "confirmed_by": candidate.confirmed_by,
    }


def reject_candidate(
    candidate: ChangeCandidate, *, rejected_by: str, reason: str = "",
    at: float | None = None,
) -> dict:
    """A human states these are not the same item. Also recorded, on purpose.

    Rejections are evidence about the matcher, and P6.005's precision study
    needs them; throwing them away would leave the study measuring only the
    cases somebody happened to agree with.
    """
    _check_identity(rejected_by)
    candidate.status = "rejected"
    candidate.rejection_reason = reason or "not_the_same_item"
    return {
        "schema": CHANGE_SCHEMA_VERSION,
        "event_id": uuid.uuid4().hex,
        "kind": "relation_rejected",
        "at": float(at if at is not None else time.time()),
        "candidate_id": candidate.candidate_id,
        "old_item_id": candidate.old.item_id,
        "new_item_id": candidate.new.item_id,
        "rejected_by": rejected_by.strip(),
        "reason": candidate.rejection_reason,
    }


def project_items(
    items: Iterable[ItemFacts], amendments: Iterable[dict],
) -> dict[str, dict]:
    """Current status of each item, given the amendments a human confirmed.

    Pure reduction, in the same spirit as `notes.py`'s reducer: state is
    derived from an append-only event list, never edited in place. An
    unrecognised or unconfirmed event supersedes nothing — which is the
    mechanical form of "no automatic supersession" (P6.004).
    """
    projection: dict[str, dict] = {
        item.item_id: {
            "item": item, "status": "current", "superseded_by": None,
            "confirmed_by": None,
        }
        for item in items
    }
    for event in amendments:
        if not isinstance(event, dict):
            continue
        if event.get("kind") != "relation_confirmed":
            # Includes "relation_rejected" and anything a newer build wrote.
            continue
        old_id = event.get("old_item_id")
        entry = projection.get(old_id)
        if entry is None:
            continue
        entry["status"] = "superseded"
        entry["superseded_by"] = event.get("new_item_id")
        entry["confirmed_by"] = event.get("confirmed_by")
    return projection


# --------------------------------------------------------------------------
# P6.005 — proactive mode stays off until a real study says otherwise.
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PrecisionStudy:
    """Measured behavior of the matcher on a representative labelled set.

    "Representative" is the load-bearing word, and it is why distractors are
    counted separately: a study made only of pairs that obviously match can
    show 100% precision while saying nothing about the near-misses that
    actually fire in a real archive.
    """

    labelled_pairs: int = 0
    distractor_pairs: int = 0
    detected: int = 0
    true_positives: int = 0

    def precision(self) -> float | None:
        # Undefined, not 1.0, when the matcher fired at nothing. Scoring an
        # empty result as perfect is how a broken matcher passes a gate.
        if self.detected <= 0:
            return None
        return self.true_positives / self.detected


def proactive_mode_allowed(
    study: PrecisionStudy | None,
) -> tuple[bool, str]:
    """`(allowed, reason)` — False by default, and False without a study.

    Proactive mode means the app interrupts a meeting unprompted to say "this
    contradicts something". There is no environment variable or config key
    that turns it on: the only argument is the study, so the feature cannot be
    enabled by anything other than evidence that it is right often enough.
    """
    if study is None:
        return False, "no_precision_study"
    if study.labelled_pairs < MIN_STUDY_PAIRS:
        return False, (f"study has {study.labelled_pairs} labelled pairs, "
                       f"needs {MIN_STUDY_PAIRS}")
    if study.distractor_pairs < MIN_STUDY_DISTRACTORS:
        return False, (f"study has {study.distractor_pairs} distractors, "
                       f"needs {MIN_STUDY_DISTRACTORS}")
    precision = study.precision()
    if precision is None:
        return False, "matcher detected nothing; precision undefined"
    if precision < PRECISION_FLOOR:
        return False, (f"precision {precision:.3f} is below the "
                       f"{PRECISION_FLOOR} floor")
    return True, f"precision {precision:.3f} over {study.labelled_pairs} pairs"
