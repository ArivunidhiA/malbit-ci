"""R-16 — incremental/streaming MT commit policy (2026-08-08, QA [omitted] §6.1-6.2).

WHY THIS EXISTS
---------------
The 2026-08-08 real-pipeline run (QA_[omitted]_2026-08-08_APPENDIX.md §D, n=70
utterances of real meeting audio) measured post-utterance response at
p50 4,351 ms / p95 6,825 ms.  The compute is NOT the problem — that same run
had RTF 0.68, i.e. the machine keeps up with speech comfortably.  The problem
is SERIALIZATION: the pipeline waits for end-of-speech, then decodes the whole
utterance, then translates the whole utterance.  Nothing overlaps with the
speaking.  `mt_total_ms` alone was p50 1,666 / p95 3,920 ms of pure
after-the-fact wall clock.

Streaming MT is the single biggest *perceived*-latency lever available: if the
translation of the first half of a sentence is on screen before the speaker
finishes it, the post-utterance wait collapses to whatever is left over
([omitted] §6.2 estimates 4.4 s -> ~1.0-1.5 s once R-16/17/18 land together).
Note that this is a PERCEIVED-latency lever, not an accuracy lever; the final,
authoritative translation is unchanged and still wins (see `finalize`).

WHAT THIS MODULE IS
-------------------
Pure policy.  It holds no model, opens no socket, imports nothing from
`translate.py`/`main.py`, and calls exactly one injected callable
`translate_fn(source_prefix, direction) -> str`.  That keeps it unit-testable
under `MALBIT_EVAL_MOCK=1` (sidecar/conftest.py refuses real Ollama/whisper),
and it keeps the commit policy — the part that can put a WRONG sentence on a
customer-facing HUD — reviewable in isolation from the transport.

The policy is agreement-based, RALCP-style ([omitted] §F/A1: LLM-SimulMT IWSLT
2025 uses LocalAgreement adapted to MT).  It is the MT-side mirror of the
ASR-side `stt.LocalAgreementCommitter` this repo already ships: re-translate
the growing source prefix, and commit only the target-word prefix that stayed
identical across the last K re-translations.  Everything past that is a
revisable draft.

>>> THE ko-en ASYMMETRY — READ THIS BEFORE TUNING ANYTHING <<<
-------------------------------------------------------------
Korean is SOV.  The verb — and therefore the NEGATION, the modality, and the
prohibition — is the LAST thing a Korean speaker says.  "이 로트는 출하..." is
not partial information about a shipment; it is a coin flip between "ship this
lot" and "do NOT ship this lot", and the deciding syllables have not been
spoken yet.

That is not symmetric with the other direction, and the reason is structural,
not a matter of tuning:

  * ko-en (Korean source, English target).  Source polarity is source-FINAL;
    target polarity is target-EARLY ("we do not ship ...").  An
    agreement-committed English prefix therefore CARRIES the polarity while
    the Korean that decides it has not arrived.  This is the exact worst case:
    the app can confidently commit the inverted meaning, and on a Orchid Works-facing
    HUD "send this to the customer" vs "do not send this to the customer" is
    the difference between a product and a liability.

  * en-ko (English source, Korean target).  Source polarity is source-EARLY
    ("we will not ship ..."), and the Korean target's polarity marker is
    target-FINAL (…하지 않습니다).  A committed Korean target PREFIX
    structurally cannot carry an inverted polarity, because the morpheme that
    sets polarity is at the end of the target and is still in the draft.

So the ko-en policy is deliberately, visibly more conservative
(`KO_EN_POLICY` vs `EN_KO_POLICY`), and the conservatism is expressed three
ways, all configurable and all defaulting to safe:

  1. `agreement_k` — how many consecutive re-translations must agree
     (ko-en 3, en-ko 2).
  2. `hold_back_words` — trailing agreed words held back anyway
     (ko-en 3, en-ko 1).
  3. `exclude_last_closed_clause` — ko-en only.  A source clause that is
     merely closed by a comma/connective is STILL not safe, because Korean
     negation scopes backwards across a connective: "A하고 B하지 않았습니다"
     negates both conjuncts with one verb at the very end.  So ko-en refuses
     to commit the most recently closed clause until either another clause
     closes after it or the sentence terminates.

Plus a direction-independent guard: `freeze_on_polarity_change`.  Whenever the
negation-marker count of the source prefix changes between pushes, this step
commits nothing and the agreement history is cleared, so no hypothesis that
predates the polarity change can be counted toward a commit.

The practical consequence, and the guarantee the tests pin: for a single-clause
Korean utterance whose negation arrives last (the dangerous case),
`committed_text` stays EMPTY for the whole utterance and everything is draft.
Streaming buys nothing there — correctly.  It buys real overlap on the long
multi-clause utterances that dominate these meetings.

ACTIVATION
----------
The pipeline admits streaming only for directions listed in its startup
context. The default empty list keeps streaming off.

NOT DONE HERE (deliberately)
----------------------------
No word-level source->target alignment.  We do not have an aligner on-device
and adding one is a new model in the memory budget.  Instead the amount of
target we are willing to commit is bounded by the SOURCE-character fraction
that is provably safe (`safe_source_ratio`), which is an approximation that
errs toward committing less.  Stated rather than hidden: on a source whose
clauses translate to very unevenly sized target spans, the cap can be slightly
generous or slightly stingy; it is never a substitute for the agreement rule,
it is an additional ceiling on top of it.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

DIRECTIONS = ("ko-en", "en-ko")


# --------------------------------------------------------------------------
# Text utilities.  All comparison is done on a normalized form; all OUTPUT is
# the surface form taken from the newest hypothesis, so casing/punctuation of
# what the user sees always co[omitted] from the most recent (best-informed)
# translation even when the commit decision was made earlier.
# --------------------------------------------------------------------------

_WS = re.compile(r"\s+")
_STRIP_PUNCT = " \t\r\n.,!?;:\"'()[]<>…·⋯。、，；：！？「」『』"


def _words(text: str) -> list[str]:
    return [w for w in _WS.split((text or "").strip()) if w]


def _join(words) -> str:
    return " ".join(words)


def _norm_word(word: str) -> str:
    return unicodedata.normalize("NFC", (word or "")).strip(_STRIP_PUNCT).casefold()


def _compact(text: str) -> str:
    """Whitespace-free normalized form — the unit `safe_source_ratio` measures
    in, so that Korean (which spaces eoj[omitted] irregularly under ASR
    re-tokenization) and English are measured comparably."""
    return _WS.sub("", unicodedata.normalize("NFC", text or ""))


def _common_prefix_len(sequences) -> int:
    """Length of the longest word prefix all `sequences` agree on, compared
    normalized.  Zero-length or empty input gives 0."""
    sequences = [seq for seq in sequences]
    if not sequences:
        return 0
    shortest = min(len(seq) for seq in sequences)
    n = 0
    while n < shortest:
        head = _norm_word(sequences[0][n])
        if not head or any(_norm_word(seq[n]) != head for seq in sequences[1:]):
            break
        n += 1
    return n


# --------------------------------------------------------------------------
# Negation counting.
#
# SELF-CONTAINED ON PURPOSE.  `translate_validators._ko_negation_count` /
# `_en_negation_count` are the canonical, far more careful counters in this
# repo (they de-duplicate overlapping constructions, neutralize "not only",
# collapse "neither/nor", and skip number labels).  This module deliberately
# [omitted]s NOT import them, so the commit policy has no import edge into the
# 2,000-line validator module that the MT path is actively changing underneath
# it.  The counter is INJECTABLE (`StreamingTranslator(negation_counter=...)`)
# precisely so integration can hand it the canonical one — see the wiring
# notes.  What matters for safety is only whether the count CHANGED, so a
# coarse counter that is consistent with itself is sufficient here.
# --------------------------------------------------------------------------

_KO_NEG_PATTERNS = (
    re.compile(r"(?:^|\s)안(?=\s)"),           # standalone 안 (not 안전/안내)
    re.compile(r"(?:^|\s)못(?=\s|\S)"),        # 못 하다 / 못한다
    re.compile(r"지\s*않"),                    # …지 않다
    re.compile(r"지\s*마"),                    # …지 마세요 (prohibitive)
    re.compile(r"없"),                         # 없다 / 없이 / 없습니다
    re.compile(r"아니"),                       # 아니다 / 아닙니다
    re.compile(r"불가"),
    re.compile(r"금지"),
    re.compile(r"미달"),
)

_EN_NEG_RE = re.compile(
    r"\b(?:not|no|none|never|nor|neither|cannot|without|"
    r"lack(?:s|ed|ing)?|fail(?:s|ed|ing)?\s+to)\b|n['’]t\b",
    re.IGNORECASE,
)


def count_negations(text: str, direction: str) -> int:
    """Count polarity [omitted] on the SOURCE side of `direction`.

    Coarse by design (see the block comment above): the policy only reacts to
    a CHANGE in this number between two pushes of a growing prefix, so what it
    needs is self-consistency, not linguistic completeness.
    """
    text = text or ""
    if direction == "ko-en":
        return sum(len(pattern.findall(text)) for pattern in _KO_NEG_PATTERNS)
    return len(_EN_NEG_RE.findall(text))


# --------------------------------------------------------------------------
# Clause segmentation of the SOURCE prefix.
# --------------------------------------------------------------------------

_TERMINAL_PUNCT = ".!?…。！？"
_SOFT_BREAK_PUNCT = ",;:，、；"

# Korean clause endings, each with the minimum eoj[omitted] length at which it may
# be believed.  The minimum is the whole trick: "고" is a real connective
# ending ("확인하고") and also the tail of ordinary nouns ("보고", "사고"), and
# a FALSE clause boundary is the dangerous error here — it inflates
# `safe_source_ratio` and lets the policy commit target text whose source is
# not actually finished.  Requiring a longer eoj[omitted] trades recall (a missed
# boundary merely commits less, which is safe) for precision.  Whisper's
# Korean output normally carries punctuation anyway, so these endings are a
# fallback signal, not the primary one.
_KO_CONNECTIVE_ENDINGS = (
    ("지만", 3), ("는데", 3), ("은데", 3), ("으니까", 4), ("니까", 3),
    ("아서", 3), ("어서", 3), ("여서", 3), ("다가", 3), ("거나", 3),
    ("든지", 3), ("면서", 3), ("때문에", 4), ("라서", 3),
    ("고", 3), ("며", 3), ("면", 3),
)
# Korean sentence-final endings.  Bare "다" and "요" are deliberately ABSENT:
# they are the tail of far too many ordinary words (중요, 필요) and every false
# positive here is an over-commit.
_KO_SENTENCE_ENDINGS = (
    ("습니다", 4), ("ㅂ니다", 4), ("입니다", 4), ("합니다", 4), ("됩니다", 4),
    ("니다", 3), ("십시오", 4), ("세요", 3), ("어요", 3), ("아요", 3),
    ("예요", 3), ("에요", 3), ("군요", 3), ("네요", 3), ("죠", 2),
)

_EN_CONNECTIVES = frozenset({
    "and", "but", "so", "because", "if", "when", "while", "although",
    "though", "however", "then", "since", "unless", "or",
})


@dataclass(frozen=True)
class Clause:
    text: str
    closed: bool
    terminal: bool  # closed by sentence-final punctuation/ending, not a comma


def _ends_with_any(token: str, endings) -> str | None:
    """`endings` is a sequence of (suffix, min_eoj[omitted]_len) pairs — see the
    comment on `_KO_CONNECTIVE_ENDINGS` for why the length floor exists."""
    stripped = unicodedata.normalize("NFC", token or "").strip(_STRIP_PUNCT)
    for suffix, min_len in endings:
        if len(stripped) >= min_len and stripped.endswith(suffix):
            return suffix
    return None


def split_clauses(text: str, direction: str) -> list[Clause]:
    """Segment a growing SOURCE prefix into clauses.

    Heuristic and deliberately cheap — no parser, no model.  A boundary is
    declared after an eoj[omitted]/word that ends in terminal punctuation, in a soft
    break (comma/semicolon), or in a language-specific clause ending.  The
    trailing fragment, if the walk ends without a boundary, is returned with
    `closed=False`: it is the part of the utterance whose predicate (and, in
    Korean, whose polarity) has not arrived yet.
    """
    tokens = _words(text)
    if not tokens:
        return []
    clauses: list[Clause] = []
    buffer: list[str] = []
    korean = direction == "ko-en"
    for token in tokens:
        buffer.append(token)
        tail = token.rstrip("\"')]»」』")
        terminal = bool(tail) and tail[-1] in _TERMINAL_PUNCT
        soft = bool(tail) and tail[-1] in _SOFT_BREAK_PUNCT
        if not terminal and not soft:
            if korean:
                if _ends_with_any(token, _KO_SENTENCE_ENDINGS):
                    terminal = True
                elif _ends_with_any(token, _KO_CONNECTIVE_ENDINGS):
                    soft = True
            elif _norm_word(token) in _EN_CONNECTIVES and len(buffer) > 1:
                # English connectives open the next clause rather than closing
                # this one; cut BEFORE the connective.
                connective = buffer.pop()
                clauses.append(Clause(_join(buffer), True, False))
                buffer = [connective]
                continue
        if terminal or soft:
            clauses.append(Clause(_join(buffer), True, terminal))
            buffer = []
    if buffer:
        clauses.append(Clause(_join(buffer), False, False))
    return clauses


def safe_source_ratio(text: str, policy: "CommitPolicy") -> float:
    """Fraction of the source prefix (measured in whitespace-free characters)
    whose meaning can no longer be changed by words that have not been spoken.

    This is the ceiling on how much target text may be committed.  It is 0.0
    for a source that is still one unfinished clause, which is what makes the
    negation guarantee hold without any alignment model: if no source is safe,
    no target is committable, so a negation arriving at the end of a
    single-clause Korean utterance cannot have been committed as its opposite.
    """
    clauses = split_clauses(text, policy.direction)
    if not clauses:
        return 0.0
    safe = [clause for clause in clauses if clause.closed]
    if policy.exclude_last_closed_clause and safe and not clauses[-1].terminal:
        # SOV backwards-scoping negation guard: the most recently closed clause
        # may still be negated by a verb that has not arrived.  A terminated
        # sentence closes the scope, so the exclusion lifts there.
        safe = safe[:-1]
    total = len(_compact(text))
    if total <= 0:
        return 0.0
    return min(1.0, sum(len(_compact(c.text)) for c in safe) / total)


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CommitPolicy:
    """How aggressively target text may be frozen for a given direction.

    Every field defaults to the SAFE value; `EN_KO_POLICY` relaxes what is
    structurally safe to relax and nothing else.  See the module docstring for
    why the two directions cannot share one setting.
    """

    direction: str = "ko-en"
    agreement_k: int = 3
    hold_back_words: int = 3
    exclude_last_closed_clause: bool = True
    freeze_on_polarity_change: bool = True
    min_growth_chars: int = 0
    max_source_chars: int = 4000
    # WP-M6 step 4: a push may satisfy min_growth_chars on pure word-count
    # growth alone (mid-clause filler, hesitation) without the safe_source_ratio
    # ceiling having moved at all -- that push's translate_fn call can only ever
    # grow the DRAFT, never the commit, so it is pure GPU cost for zero display
    # benefit. When True, a push additionally requires split_clauses(source)
    # to have gained a CLOSED clause since the last push that actually
    # translated, on top of min_growth_chars. Default False so every existing
    # policy/test (including the timer/char-[omitted]ence draft-ASR consumer this
    # module originally shipped for) is byte-identical; the new main.py seam
    # opts in explicitly.
    require_new_closed_clause: bool = False

    def for_direction(self, direction: str) -> "CommitPolicy":
        return self if direction == self.direction else policy_for(direction)


KO_EN_POLICY = CommitPolicy(
    direction="ko-en",
    agreement_k=3,
    hold_back_words=3,
    exclude_last_closed_clause=True,
    freeze_on_polarity_change=True,
)

EN_KO_POLICY = CommitPolicy(
    direction="en-ko",
    agreement_k=2,
    hold_back_words=1,
    # Safe to relax: the Korean TARGET's polarity morpheme is target-final, so
    # a committed target prefix cannot carry an inverted polarity.
    exclude_last_closed_clause=False,
    freeze_on_polarity_change=True,
)


def policy_for(direction: str) -> CommitPolicy:
    return EN_KO_POLICY if direction == "en-ko" else KO_EN_POLICY


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamingUpdate:
    """One step's outcome.  `committed_text + draft_text` is what the HUD
    should render (committed solid, draft grey); `hypothesis` is the raw newest
    translation, exposed so a caller that prefers "always show the latest, even
    if it contradicts what was committed" can do that instead."""

    source_prefix: str
    hypothesis: str
    committed_text: str
    committed_delta: str
    draft_text: str
    translated: bool          # did this push actually call translate_fn?
    revised: bool             # did the draft change from the previous step?
    conflict: bool            # newest hypothesis contradicts committed text
    polarity_changed: bool    # source negation count changed this step
    safe_ratio: float
    error: str | None = None

    @property
    def display_text(self) -> str:
        return _join(_words(self.committed_text) + _words(self.draft_text))


@dataclass(frozen=True)
class FinalResult:
    """The authoritative end-of-utterance translation.

    THE FINAL ALWAYS WINS.  Streaming is a preview mechanism; the value the
    session persists and the value the HUD settles on is this one.  `replaced`
    tells the caller that what it had already shown as *committed* was not a
    prefix of the final — i.e. the HUD line must be rewritten, not appended to.
    """

    text: str
    committed_text: str
    replaced: bool
    error: str | None = None


def is_replaced(committed_text: str, final_text: str | None) -> bool:
    """True when `committed_text` (a previously-shown committed prefix) is
    NOT a word-prefix of `final_text` (the authoritative result) -- i.e. the
    caller must REWRITE the displayed line rather than append to it.

    A free function, deliberately not requiring a live `StreamingTranslator`
    instance: `_run_final_translation` runs on the MT worker thread, after
    the ASR-side utterance boundary has already reset the per-utterance
    streaming state (`_reset_draft_mt_utterance`, called synchronously at
    finalize time, well before the MT job is even dispatched). The committed
    text has to be captured earlier, while it was still live, and carried
    forward as a plain string -- this is the comparison that string is
    for. Empty/None input on either side degrades to "not replaced" (nothing
    was committed, or there is nothing to compare against), matching
    `finalize()`/`finalize_with_text()`'s existing contract.
    """
    if not committed_text:
        return False
    return not StreamingTranslator._is_prefix(
        _words(committed_text), _words(final_text or ""))


# --------------------------------------------------------------------------
# The policy engine
# --------------------------------------------------------------------------


class StreamingTranslator:
    """Agreement-based incremental MT over a growing committed source prefix.

    Usage (one instance per utterance, per direction)::

        st = StreamingTranslator(translate_fn, "ko-en")
        for prefix in growing_asr_prefixes:
            update = st.push_source(prefix)
            hud.show(update.committed_text, update.draft_text)
        final = st.finalize(full_source)
        hud.settle(final.text, replaced=final.replaced)

    Invariants this class maintains, all covered by tests:

      * `committed_text` never shrinks and never changes retroactively.
      * `committed_text` is only ever grown from a word prefix that
        `agreement_k` consecutive hypotheses agreed on.
      * No commit exceeds `safe_source_ratio` of the newest hypothesis.
      * A push whose source polarity count differs from the previous push
        commits nothing and clears the agreement history.
      * `translate_fn` raising never propagates; the step reports `error` and
        commits nothing.
    """

    def __init__(self, translate_fn, direction: str, policy: CommitPolicy | None = None,
                 *, negation_counter=None):
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
        if policy is None:
            policy = policy_for(direction)
        elif policy.direction != direction:
            raise ValueError(
                f"policy is for {policy.direction!r} but translator is {direction!r} — "
                "the ko-en/en-ko asymmetry is the whole point of the policy object"
            )
        self.translate_fn = translate_fn
        self.direction = direction
        self.policy = policy
        self._negation_counter = negation_counter or count_negations
        self._hypotheses: list[list[str]] = []
        self._committed: list[str] = []
        self._draft: list[str] = []
        self._last_source = ""
        self._last_negations: int | None = None
        self._last_closed_clause_count = 0
        self.revisions = 0
        self.translate_calls = 0

    # -- state ------------------------------------------------------------

    @property
    def committed_text(self) -> str:
        """Target text that is frozen: safe to render solid, safe to speak."""
        return _join(self._committed)

    @property
    def draft_text(self) -> str:
        """The revisable tail.  Render it visibly provisional (grey/italic).
        Everything the ko-en policy refuses to commit lands here."""
        return _join(self._draft)

    @property
    def display_text(self) -> str:
        return _join(self._committed + self._draft)

    def reset(self) -> None:
        """New utterance.  Called by the caller at utterance boundaries — this
        object holds no cross-utterance state on purpose (MT context is a
        separate, already-shipped lever, `MALBIT_MT_CONTEXT`)."""
        self._hypotheses.clear()
        self._committed.clear()
        self._draft.clear()
        self._last_source = ""
        self._last_negations = None
        self._last_closed_clause_count = 0
        self.revisions = 0
        self.translate_calls = 0

    # -- the step ---------------------------------------------------------

    def push_source(self, source_prefix: str) -> StreamingUpdate:
        """Feed the FULL committed source prefix so far (not a delta).

        Passing the full prefix, rather than an increment, is what lets the MT
        model rewrite its own earlier output when later words change the
        reading — which is the entire reason a commit policy is needed instead
        of just concatenating chunk translations.
        """
        source_prefix = (source_prefix or "").strip()
        previous_draft = list(self._draft)

        if not source_prefix:
            return self._update(source_prefix, "", translated=False,
                                revised=False, conflict=False,
                                polarity_changed=False, safe_ratio=0.0)

        if len(source_prefix) > self.policy.max_source_chars:
            # A runaway prefix means something upstream is not resetting per
            # utterance.  Refuse rather than burn MT calls on it.
            return self._update(source_prefix, "", translated=False,
                                revised=False, conflict=False,
                                polarity_changed=False, safe_ratio=0.0,
                                error="source_prefix_too_long")

        grown = len(_compact(source_prefix)) - len(_compact(self._last_source))
        if source_prefix == self._last_source or grown < self.policy.min_growth_chars:
            # Not enough new source to be worth an MT call.  Every avoided call
            # is GPU time the authoritative decode gets to keep — the arbiter
            # contention documented in the [omitted] (§C F7/F23) is real.
            return self._update(source_prefix, _join(self._hypotheses[-1])
                                if self._hypotheses else "",
                                translated=False, revised=False, conflict=False,
                                polarity_changed=False,
                                safe_ratio=safe_source_ratio(source_prefix, self.policy))

        if self.policy.require_new_closed_clause:
            # WP-M6 step 4 (clause-[omitted]ence, not timer-[omitted]ence): mid-clause
            # growth alone cannot move safe_source_ratio's ceiling, so a
            # translate_fn call here can only churn the draft, never grow the
            # commit. Skip it — same shape as the min_growth_chars branch
            # above, and likewise [omitted]s NOT advance _last_source, so growth
            # keeps accumulating against the last point that actually
            # translated rather than resetting the clock on every tick.
            closed_now = sum(
                1 for c in split_clauses(source_prefix, self.direction) if c.closed)
            if closed_now <= self._last_closed_clause_count:
                return self._update(source_prefix, _join(self._hypotheses[-1])
                                    if self._hypotheses else "",
                                    translated=False, revised=False, conflict=False,
                                    polarity_changed=False,
                                    safe_ratio=safe_source_ratio(source_prefix, self.policy))
            self._last_closed_clause_count = closed_now

        negations = self._count_negations(source_prefix)
        polarity_changed = (
            self._last_negations is not None and negations != self._last_negations
        )
        self._last_negations = negations
        self._last_source = source_prefix

        try:
            hypothesis = self.translate_fn(source_prefix, self.direction) or ""
        except Exception as exc:  # never let a preview lane break the pipeline
            return self._update(source_prefix, "", translated=False, revised=False,
                                conflict=False, polarity_changed=polarity_changed,
                                safe_ratio=safe_source_ratio(source_prefix, self.policy),
                                error=f"{type(exc).__name__}: {exc}")
        self.translate_calls += 1

        hyp_words = _words(hypothesis)
        if polarity_changed and self.policy.freeze_on_polarity_change:
            # The reading of the source just flipped (or gained/lost a
            # negation).  Every hypothesis older than this change was a
            # translation of a DIFFERENT proposition, so it may not be counted
            # toward agreement.  Commit nothing this step.
            self._hypotheses = [hyp_words]
        else:
            self._hypotheses.append(hyp_words)
            if len(self._hypotheses) > self.policy.agreement_k:
                self._hypotheses = self._hypotheses[-self.policy.agreement_k:]

        safe_ratio = safe_source_ratio(source_prefix, self.policy)
        target_len = self._commit_length(hyp_words, safe_ratio, polarity_changed)

        committed_before = len(self._committed)
        conflict = not self._reproduces_committed(hyp_words)
        if target_len > committed_before and not conflict:
            self._committed = hyp_words[:target_len]
        delta = _join(self._committed[committed_before:])

        # Draft = whatever of the newest hypothesis lies past the committed
        # region.  On a conflict the committed region is kept (monotonicity
        # beats flicker) and the draft is the newest hypothesis past the point
        # where the two still agree, so the caller can see the disagreement.
        keep = len(self._committed)
        if conflict:
            keep = _common_prefix_len([self._committed, hyp_words])
        self._draft = hyp_words[keep:]
        revised = self._draft != previous_draft

        if revised:
            self.revisions += 1
        return self._update(source_prefix, hypothesis, translated=True,
                            revised=revised, conflict=conflict,
                            polarity_changed=polarity_changed,
                            safe_ratio=safe_ratio, delta=delta)

    def finalize(self, full_source: str | None = None) -> FinalResult:
        """Produce the authoritative final translation for the utterance.

        This is a full, non-incremental translation of the whole source — the
        same call the non-streaming pipeline makes today, with the same
        validators applied downstream by the caller.  Streaming NEVER replaces
        it; the whole point of the draft tier is that it is allowed to be
        wrong, and this is the value that is persisted.

        `replaced=True` means the committed prefix the user already saw is not
        a prefix of the final, so the caller must rewrite the line rather than
        append to it.  That is not a bug — it is the honest outcome the commit
        policy is tuned to make rare.
        """
        source = (full_source if full_source is not None else self._last_source) or ""
        source = source.strip()
        if not source:
            return FinalResult("", self.committed_text, replaced=False)
        try:
            text = self.translate_fn(source, self.direction) or ""
        except Exception as exc:
            return FinalResult("", self.committed_text, replaced=False,
                               error=f"{type(exc).__name__}: {exc}")
        self.translate_calls += 1
        final_words = _words(text)
        replaced = bool(self._committed) and not self._is_prefix(self._committed, final_words)
        return FinalResult(text, self.committed_text, replaced=replaced)

    def finalize_with_text(self, final_text: str) -> FinalResult:
        """Same contract as `finalize()`, but for a caller that already HAS the
        authoritative final and must not pay a second translate_fn call to get
        one.

        WP-M6 step 2's integration seam: `_run_final_translation` already runs
        the full protect->translate->validate->retry-ladder pipeline (the
        SAME one the non-streaming product ships today) to produce its final.
        `finalize()` above calls `translate_fn` itself — which, for this
        module's production wiring, is the FAST DRAFT path (no retry ladder,
        no strict-mode repair pass; see `_streaming_for`'s `translate_draft`
        binding in main.py). Calling `finalize()` from `_run_final_translation`
        would therefore do two wrong things at once: burn a second, redundant
        Ollama call after the real one already ran, AND judge `replaced`
        against a LOWER-quality draft-tier result instead of the actual
        authoritative text the user is about to see. This method captures the
        same "is the committed prefix still a prefix of the truth" semantics
        without either problem — `full_source` is not needed because the
        caller is not translating, only comparing.

        Never raises: a malformed `final_text` (None, empty) just reports
        `replaced=False`, since there is nothing to contradict the commit.
        """
        return FinalResult(final_text or "", self.committed_text,
                           replaced=is_replaced(self.committed_text, final_text))

    # -- internals --------------------------------------------------------

    def _count_negations(self, text: str) -> int:
        try:
            return int(self._negation_counter(text, self.direction))
        except TypeError:
            # An injected counter with the repo's single-argument shape
            # (`_ko_negation_count(text)`), which is the likeliest thing to be
            # handed in at integration.
            try:
                return int(self._negation_counter(text))
            except Exception:
                return 0
        except Exception:
            return 0

    def _commit_length(self, hyp_words: list[str], safe_ratio: float,
                       polarity_changed: bool) -> int:
        floor = len(self._committed)
        if polarity_changed and self.policy.freeze_on_polarity_change:
            return floor
        if len(self._hypotheses) < self.policy.agreement_k:
            return floor
        agreed = _common_prefix_len(self._hypotheses)
        target = agreed - self.policy.hold_back_words
        ceiling = int(len(hyp_words) * safe_ratio)
        return max(floor, min(target, ceiling))

    def _reproduces_committed(self, hyp_words: list[str]) -> bool:
        return self._is_prefix(self._committed, hyp_words)

    @staticmethod
    def _is_prefix(prefix: list[str], words: list[str]) -> bool:
        if len(prefix) > len(words):
            return False
        return all(_norm_word(a) == _norm_word(b) for a, b in zip(prefix, words))

    def _update(self, source_prefix, hypothesis, *, translated, revised, conflict,
                polarity_changed, safe_ratio, delta="", error=None) -> StreamingUpdate:
        return StreamingUpdate(
            source_prefix=source_prefix,
            hypothesis=hypothesis,
            committed_text=self.committed_text,
            committed_delta=delta,
            draft_text=self.draft_text,
            translated=translated,
            revised=revised,
            conflict=conflict,
            polarity_changed=polarity_changed,
            safe_ratio=safe_ratio,
            error=error,
        )
