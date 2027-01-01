"""Route open items to neutral internal or external roles from bilingual text.

Explicit ownership wins over topical hints. An external party owns work only
when the item is waiting on that party. Unresolved cases use the caller's
preparer label.
"""
from __future__ import annotations

import re

# Order matters only for tie-break determinism; scoring decides the winner.
DEPARTMENTS = ("Production", "Engineering", "Sales", "Customer", "Supplier")

# External mentions provide context unless the item is waiting on that party.
EXTERNAL = frozenset({"Customer", "Supplier"})

# What "waiting on them" actually sounds like.
_AWAITING = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\bwait(ing)?\s+(on|for)\b", r"\bpending\s+(their|customer)",
    r"\b(approval|decision|response|feedback|spec|drawing|data)\s+from\b",
    r"\bto\s+(approve|confirm|decide|provide|send|share|review)\b",
    r"\b(they|customer)\s+(will|to)\b",
    r"승인\s*(요청|대기)", r"회신\s*대기", r"제공\s*요청", r"확인\s*요청",
))

# Explicitly internal work overrides an external waiting cue.
_INTERNALLY_OWNED = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\binternally\b", r"\bin-?house\b", r"\bour\s+(side|team|plant)\b",
    r"내부(적으로|에서)?\s*(결정|검토|진행)", r"자체\s*(결정|검토|진행)",
))

# An explicit mention of the entity itself. Decisive: if a person named the
# team, that is not an inference, it is a statement.
_EXPLICIT = {
    "Production": (r"\bproduction(?=\s+(?:team|owns|to|will)\b)", r"생산팀"),
    "Engineering": (r"\bengineering\b", r"설계팀", r"기술팀"),
    "Sales": (r"\bsales\b", r"영업팀"),
    "Customer": (r"\bcustomer\b", r"고객사"),
    "Supplier": (r"\bsupplier\b", r"공급사", r"협력사"),
}

# What KIND of work each entity owns, when nobody named a team. Weaker than an
# explicit mention and deliberately narrow: a signal that fires on ordinary
# manufacturing talk would route everything to one place.
_TOPICAL = {
    "Engineering": (
        r"\btool(ing)?\b", r"\bmold\b", r"\bdie\s+cast", r"금형", r"사출",
        r"\bdesign\s+(change|review|spec)", r"설계", r"\bdrawing\b", r"도면",
        r"\bTQP\b", r"\bchamber\b", r"\btest\s+(equipment|bench|rig)",
        r"시험\s*장비", r"\bR&D\b", r"연구소",
    ),
    "Sales": (
        r"\bpurchase\s+order\b", r"\bPO\b", r"\bquot(e|ation)\b", r"견적",
        r"\bpricing\b", r"단가", r"\bcontract\b", r"계약",
        r"\bcustomer\s+(request|response|meeting)", r"\bsales\b", r"영업",
    ),
    "Production": (
        r"\bline\s+(transfer|side|setup)", r"\bproduction\s+line\b", r"생산\s*라인",
        r"\bshipping\b", r"출하", r"\bassembl", r"조립",
        r"\boperator", r"작업자", r"\bshift\b",
        r"\bPPAP\b", r"\bincoming\s+inspection\b", r"수입\s*검사",
    ),
    "Customer": (
        r"\bapproval\s+from\b", r"\bcustomer\s+approv", r"승인\s*요청",
        r"\bwaiting\s+on\s+(the\s+)?customer", r"\bspec\s+from\b",
    ),
    "Supplier": (
        r"\bmodule\s+integrat", r"\bmanifold\s+assembly\s+from\b",
    ),
}

# An explicit mention outweighs any number of topical hints; two topical hits
# for the same entity outweigh one. The margin is what implements ">90%
# confident": a 1-vs-1 topical tie is NOT confident and falls back.
_EXPLICIT_WEIGHT = 10
_TOPICAL_WEIGHT = 3
CONFIDENT_MARGIN = 3

_COMPILED_EXPLICIT = {
    dept: tuple(re.compile(p, re.IGNORECASE) for p in patterns)
    for dept, patterns in _EXPLICIT.items()
}
_COMPILED_TOPICAL = {
    dept: tuple(re.compile(p, re.IGNORECASE) for p in patterns)
    for dept, patterns in _TOPICAL.items()
}


def explicit_mentions(text: str) -> list[str]:
    """Departments the text NAMES outright, in taxonomy order."""
    return [dept for dept in DEPARTMENTS
            if any(p.search(text) for p in _COMPILED_EXPLICIT.get(dept, ()))]


def score(text: str) -> dict[str, int]:
    """Per-department signal score for one item's text. Exposed so a caller
    (or a test) can see WHY a routing decision came out the way it did."""
    if not text:
        return {}
    scores: dict[str, int] = {}
    for dept in DEPARTMENTS:
        total = 0
        for pattern in _COMPILED_EXPLICIT.get(dept, ()):
            if pattern.search(text):
                total += _EXPLICIT_WEIGHT
                break          # one explicit mention is the whole signal
        total += _TOPICAL_WEIGHT * sum(
            1 for pattern in _COMPILED_TOPICAL.get(dept, ())
            if pattern.search(text))
        if total:
            scores[dept] = total
    return scores


def classify(*parts: str, default: str = "") -> str:
    """The owning department for an item, or its explicit preparing entity.

    `parts` are the text fields that describe the item (its title, its notes);
    they are scored together because a team named in the notes owns the item
    just as much as one named in the title.
    """
    text = "\n".join(p for p in parts if p)
    if not text:
        return default

    # An explicit mention is a STATEMENT, not an inference, so it is decided
    # before any scoring: no accumulation of topical hints for another team can
    # outvote the team a person actually named. Two teams named outright is a
    # genuine ambiguity that only the reader can resolve -- fall back.
    named = explicit_mentions(text)
    # An external party owns an item only when the text says we are waiting on
    # them; otherwise their mention is context, and the work is ours.
    awaiting = (any(p.search(text) for p in _AWAITING)
                and not any(p.search(text) for p in _INTERNALLY_OWNED))
    named = [d for d in named if d not in EXTERNAL or awaiting]
    if len(named) == 1:
        return named[0]
    if len(named) > 1:
        # Prefer an internal owner: an item naming both us and the customer is
        # our action on their input, which is the overwhelmingly common shape.
        internal = [d for d in named if d not in EXTERNAL]
        return internal[0] if len(internal) == 1 else default

    # Nobody was named. Now the hints compete, and the margin is what makes
    # ">90% confident" mean something: a near-tie is not a decision.
    scores = score(text)
    if not awaiting:
        # Same rule as above, applied to the scoring path: without an
        # awaiting-cue an external party is context, not an owner, and its
        # explicit-mention weight must not leak back in here.
        scores = {k: v for k, v in scores.items() if k not in EXTERNAL}
    if not scores:
        return default
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], DEPARTMENTS.index(kv[0])))
    best, best_score = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0
    if best_score - runner_up < CONFIDENT_MARGIN:
        return default
    return best
