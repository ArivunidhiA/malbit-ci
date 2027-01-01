"""R-20 — decode-time KOREAN hotword biasing (prefix-trie shallow fusion).

WHY THIS EXISTS, AND WHY IT IS NOT THE TWO THINGS IT LOOKS LIKE
---------------------------------------------------------------
The 2026-08-08 real-pipeline run mis-heard 21 of 70 utterances (30%) of clean
studio Korean, and the mishearings were overwhelmingly DOMAIN TERMS — the
words a manufacturing counterparty will notice first
(QA_AUDIT_2026-08-08_APPENDIX.md §D):

    PPAP        -> "PAP"                Run at Rate -> "Run at Layer" / "Run & Late"
    체크밸브    -> "트벨브" -> "TV belt"  리크 테스트 -> "닉테스트" -> "Nick test"
    PFMEA       -> "메미의 예"           MSA         -> "Legend system analysis"
    밸브 시트   -> "gelb sheet"          서스펙트 랏 -> "fact lots" / "Suspect Road"
    초도가      -> 초등가 ("elementary school")
    해상 물류비 -> 해산 물류비 ("seafood freight")

Two earlier attempts at this problem are already in the repo, and this module
exists because of what each of them measured:

  1. PROMPT biasing (`terminology.get_korean_whisper_prompt`,
     `MALBIT_STT_KO_PROMPT`, still OFF).  Replaying 200 human-reviewed clips:
     targeted terms improved (misheard 13->5, correct 4->17) but accepted
     utterances fell 184->161 and the model ECHOED THE PROMPT ITSELF back as
     transcript — "이 시각은, 해상 물류비, 양산 관리도 함께 검토합니다." presented
     as something a person said.  `stt._is_prompt_echo` now guards that, but
     fabricated speech on a live HUD is a worse failure than a misheard term,
     so the lever stayed off.
  2. LOGIT biasing over the existing glossary (`asr_glossary_bias.py`,
     `MALBIT_ASR_GLOSSARY_BIAS`, still OFF).  The mechanism is right; the term
     list is not.  Replaying the same 200 clips changed 0 of 200 transcripts,
     because `collect_glossary_terms` yields protected acronyms then
     domain-glossary ENGLISH keys — all 50 collected terms are ASCII and NOT
     ONE contains Hangul.  A filter that only boosts the continuation of a
     term the decoder has already begun can never fire on Korean audio if no
     term it knows is Korean.

So this module keeps mechanism (1)'s target list and mechanism (2)'s safety
property, and fixes the thing that was actually broken: it is built from
HANGUL surfaces.

THE SAFETY PROPERTY, STATED AS AN INVARIANT
-------------------------------------------
The trie is keyed on NON-EMPTY token prefixes only.  There is no entry for the
empty prefix, which means the first token of a term is never boosted, which
means this filter can never conjure a domain term into existence out of an
unrelated context — it can only help the decoder FINISH one it has already
started.  That is the whole reason it is safe where `initial_prompt` was not,
and `test_first_token_of_a_term_is_never_boosted` pins it structurally rather
than by inspection.

The honest limit of that property, stated rather than hidden: it cannot fix a
mishearing whose FIRST token is already wrong.  "체크밸브 -> 트벨브" is only
recoverable if the decoder emits "체" (or " 체") correctly and then goes
astray.  Expect this to help the 초도가/해상 물류비/양산 관리 class (right
opening, wrong continuation) far more than the 체크밸브->트벨브 class.  That
prediction is testable on the 200-clip replay harness and must be measured
before the flag flips (`eval/replay_review_clips.py`).

KOREAN TOKENIZATION VARIANCE — WHY ONE SURFACE IS NOT ENOUGH
------------------------------------------------------------
Measured against the real whisper tokenizer this repo ships (mlx_whisper,
multilingual, ko):

    " 체크밸브"   -> [39667, 25175, 108, 1397, 21934]
    "체크밸브"    -> [16260, 25175, 108, 1397, 21934]      (differs at token 0)
    " 체크 밸브"  -> [39667, 12504,  2391, 1397, 21934]    (differs from token 1)
    " 리크 테스트" -> [28227, 12504, 30516, 29271]
    " 서스펙트 랏" -> [17397, 9605, 236, 247, 8857, 531, 252, 237]

The same term therefore has at least three distinct token paths depending on
whether it follows a space and whether the speaker's spelling includes the
internal space.  Indexing only one of them is indexing roughly a third of the
opportunities.  `surface_variants` + `build_variant_token_sequences` generate
and index all of them, and multi-byte Hangul routinely produces 4-8 tokens per
term, so there is plenty of continuation to bias.

Acronyms get one more variant class: a Korean speaker saying "PPAP" out loud
is transcribed either as the ASCII acronym or as its Hangul reading
(피피에이피), and "PFMEA -> 메미의 예" is exactly a failed Hangul reading.
`hangul_reading()` derives those letter-by-letter.

`install_hotword_bias` is an explicit evaluator opt-in. Its default logit
boost is 3.0 because Hangul terms span more tokens than the ASCII terms used
by the glossary filter. Callers can specify the weight and term limit.

The glossary is read, never written (project invariant 3/4: the terminology
engine may not be weakened, and protected terms must pass through).

WP-SC2 (item #52, plan 16 §5.6) — PER-CALL SPEAKER-CONDITIONED BIAS
---------------------------------------------------------------------
Everything above this point (`install_hotword_bias`) is a ONE-SHOT,
process-global mechanism: one fixed term list, closed over at install time,
applied to every decode in the process forever. `speaker_conditioned_bias()`
below is a SEPARATE, additive mechanism for a caller that wants a DIFFERENT
term list for exactly one decode (e.g. one speaker's own recent vocabulary,
per plan 16 §5.6 WP-SC1/WP-SC3) without disturbing `install_hotword_bias`'s
behavior for any other decode, concurrent or subsequent.

Design choice, and why (plan 16 §5.2 named two options):

  (a) Lock-guarded rebuild-and-swap of a shared global filter, serialized
      under `server.stt_gpu_lock`.
  (b) A parameterized filter whose per-call term set never lives in shared
      mutable state at all.

This module takes (b). Verified directly against the installed mlx-whisper
0.4.3 (`mlx_whisper/decoding.py`): `DecodingOptions` is a frozen dataclass
with a fixed field set (task/language/temperature/prompt/suppress_tokens/...)
and NO field for injecting a custom logit filter — `DecodingTask.__init__`
builds `self.logit_filters` purely from those options, so the only way any
code in this repo has ever gotten a filter into a decode is by wrapping
`DecodingTask.__init__` itself (see `install_hotword_bias` above). A literal
"pass logit_filters through decode_options" reading of option (b) is
therefore not available from mlx-whisper's real API. What IS available, and
what this module builds instead: the wrapper still has to be installed
once (there is no other hook), but instead of the wrapper closing over one
FIXED term list (a global), it reads a `contextvars.ContextVar` — set by the
caller for the duration of exactly one `with` block and always reset in
`finally`, including on an exception.

Why a `ContextVar` genuinely avoids the race rather than just hiding it:
`contextvars.ContextVar` values are scoped to the current `Context`, and a
`Context` is NOT shared across threads or asyncio Tasks unless explicitly
copied. This codebase's own real call path (`Pipeline._locked_stt`, wired via
`await asyncio.to_thread(self._locked_stt, fn, *args)`, `main.py`) confirms
the exact shape that matters: each capture channel (mic/system) runs its own
`_stt_loop` coroutine, i.e. its own asyncio Task with its own Context;
`asyncio.to_thread` takes a snapshot of the CALLING Task's context
(`contextvars.copy_context()`) and runs the worker-thread call inside that
copy. So if channel A's coroutine sets this ContextVar before awaiting its
`to_thread` decode, that value is visible ONLY inside that specific call's
worker thread — channel B's own Task, and worker thread, has its own
independent Context and never observes it, whether or not the two decodes
happen to overlap in wall-clock time. No lock is needed to prove that
property; it holds by construction. (Verified empirically against this
project's real Python 3.12 interpreter, not assumed — a plain `threading.
Thread` gets an unrelated empty Context the same way, which is the case a
future non-asyncio caller of this function would hit.)

The only piece of shared, one-time mutable state this module still touches
is the monkeypatch INSTALL itself (assigning `DecodingTask.__init__` once).
That is guarded by `_speaker_install_lock`, a small dedicated lock scoped
only to that one-time class-attribute write — NOT `server.stt_gpu_lock`
(which serializes actual GPU decode calls across channels for an unrelated
reason and lives in `main.py`, not this module) and not a second copy of the
per-decode swap-and-restore machinery option (a) would have needed. Once
installed, no further locking occurs on the decode path; every call after
that reads only its own Context's value.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import threading
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from platform_paths import refuse_isolated_owner_glossary

DEFAULT_BIAS = 2.0  # M-15 preregistered A/B (2026-08-15): 2.0 is the measured
# knee -- doubles correct terminology and nearly halves mishearings at zero
# cost elsewhere; 3.0/4.0 start paying in accepted utterances and degeneracy.
# See commit d999fbf. Feature itself stays OFF by default (see below).
DEFAULT_MAX_TERMS = 160
MAX_MEETING_CONTEXT_TERMS = 40
MAX_MEETING_CONTEXT_TERM_CHARS = 64
MAX_MEETING_CONTEXT_RAW_TERM_CHARS = 256
MIN_TOKENS_PER_VARIANT = 2  # a 1-token term has no continuation to boost

GLOSSARY_DIR = Path(__file__).resolve().parent.parent / "glossary"

_installed = False


def _meeting_term_has_forbidden_unicode(value: str) -> bool:
    return any(unicodedata.category(char) in {"Cc", "Cs", "Cf"}
               for char in value)


class _MeetingContextOmitted:
    """Private-type public sentinel: omission is not JSON ``null``."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "MEETING_CONTEXT_OMITTED"


MEETING_CONTEXT_OMITTED = _MeetingContextOmitted()


@dataclass(frozen=True, slots=True, repr=False)
class MeetingHotwordContext:
    """One immutable, session-bound meeting vocabulary snapshot.

    Context objects may be replaced during an active meeting, but are never
    mutated.  A decode that captured revision N therefore cannot observe terms
    from revision N+1 (or from a later meeting) while it is awaiting a worker.
    The repr deliberately exposes neither session identity nor attendee/program
    vocabulary because both may be sensitive.
    """

    session_id: str
    terms: tuple[str, ...]
    revision: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.session_id, str) or not self.session_id:
            raise ValueError("meeting ASR context requires a session id")
        if type(self.terms) is not tuple:
            raise TypeError("meeting ASR context terms must be an immutable tuple")
        if len(self.terms) > MAX_MEETING_CONTEXT_TERMS:
            raise ValueError("meeting ASR context has too many terms")
        seen: set[str] = set()
        for term in self.terms:
            if type(term) is not str:
                raise ValueError("meeting ASR context terms must be canonical text")
            if (
                not term
                or len(term) > MAX_MEETING_CONTEXT_TERM_CHARS
                or term != term.strip()
                or term != unicodedata.normalize("NFC", term)
                or _meeting_term_has_forbidden_unicode(term)
                or term in seen
            ):
                raise ValueError("meeting ASR context terms must be canonical and unique")
            seen.add(term)
        if not isinstance(self.revision, int) or isinstance(self.revision, bool) or self.revision < 0:
            raise ValueError("meeting ASR context revision must be a non-negative integer")

    def __repr__(self) -> str:
        return (
            "MeetingHotwordContext(session_id=<redacted>, "
            f"terms=<redacted:{len(self.terms)}>, revision={self.revision})"
        )


_MEETING_HOTWORD_CTX: "contextvars.ContextVar[MeetingHotwordContext | None]" = (
    contextvars.ContextVar("malbit_meeting_hotword_context", default=None)
)


def parse_meeting_hotword_terms(
    value=MEETING_CONTEXT_OMITTED,
) -> tuple[str, ...] | _MeetingContextOmitted:
    """Parse one decoded JSON-list field without conflating omission/null.

    The raw list cap is enforced before de-duplication so a large duplicate
    payload cannot evade the protocol bound.  Error messages intentionally
    describe only the violated rule and never echo a supplied term.
    """
    if value is MEETING_CONTEXT_OMITTED:
        return MEETING_CONTEXT_OMITTED
    if type(value) is not list:
        raise ValueError("meeting ASR context terms must be a JSON list")
    if len(value) > MAX_MEETING_CONTEXT_TERMS:
        raise ValueError(
            f"meeting ASR context is capped at {MAX_MEETING_CONTEXT_TERMS} terms"
        )
    normalized: list[str] = []
    seen: set[str] = set()
    for item in value:
        if type(item) is not str:
            raise ValueError("every meeting ASR context term must be text")
        if len(item) > MAX_MEETING_CONTEXT_RAW_TERM_CHARS:
            raise ValueError("meeting ASR context term input is too large")
        term = unicodedata.normalize("NFC", item.strip())
        if (
            not term
            or len(term) > MAX_MEETING_CONTEXT_TERM_CHARS
            or _meeting_term_has_forbidden_unicode(term)
        ):
            raise ValueError(
                "meeting ASR context terms must be bounded valid Unicode text"
            )
        if term not in seen:
            seen.add(term)
            normalized.append(term)
    return tuple(normalized)


def current_meeting_hotword_context() -> MeetingHotwordContext | None:
    return _MEETING_HOTWORD_CTX.get()


@contextlib.contextmanager
def activate_meeting_hotword_context(context: MeetingHotwordContext | None):
    """Activate exactly one immutable snapshot in this execution Context."""
    if context is not None and not isinstance(context, MeetingHotwordContext):
        raise TypeError("meeting ASR context must be a MeetingHotwordContext")
    token = _MEETING_HOTWORD_CTX.set(context)
    try:
        yield context
    finally:
        _MEETING_HOTWORD_CTX.reset(token)


def set_meeting_hotword_terms(terms) -> tuple[str, ...]:
    """Compatibility shim backed by this Context, never process-global state."""
    if terms is None:
        terms = []
    elif type(terms) is tuple:
        terms = list(terms)
    result = parse_meeting_hotword_terms(terms)
    prior = current_meeting_hotword_context()
    revision = 0 if prior is None else prior.revision + (prior.terms != result)
    session_id = prior.session_id if prior is not None else "legacy-context"
    _MEETING_HOTWORD_CTX.set(MeetingHotwordContext(session_id, result, revision))
    return result


def clear_meeting_hotword_context() -> None:
    """Clear only the caller's execution Context (primarily legacy/test use)."""
    _MEETING_HOTWORD_CTX.set(None)


def meeting_hotword_terms() -> tuple[str, ...]:
    context = current_meeting_hotword_context()
    return context.terms if context is not None else ()


def compose_decode_terms(base_terms, meeting_terms, *, max_terms: int) -> list[str]:
    """Measured targets first, then meeting context, then general glossary."""
    measured_count = min(len(TARGET_TERMS), max_terms)
    ordered = list(base_terms or [])
    result = ordered[:measured_count]
    seen = set(result)
    for value in list(meeting_terms or []) + ordered[measured_count:]:
        if value not in seen:
            seen.add(value)
            result.append(value)
        if len(result) >= max_terms:
            break
    return result


# --------------------------------------------------------------------------
# The measured failure list.
#
# Sourced directly from QA_AUDIT_2026-08-08_APPENDIX.md §D's per-utterance
# table — these are terms this pipeline was OBSERVED to get wrong on real
# audio, not a guess at what might be hard.  Several are not in
# glossary/domain_glossary.json at all (서스펙트 랏, 리크 테스트 as a bare
# term), which is why the list is here rather than derived: the glossary is
# owned by the terminology engine and is not this module's to edit.
# --------------------------------------------------------------------------

TARGET_TERMS: tuple[str, ...] = (
    # Korean surfaces (the class this module exists for)
    "체크밸브", "체크 밸브",
    "리크 테스트", "리크테스트", "에어 리크 테스트",
    "밸브 시트", "밸브시트",
    "서스펙트 랏", "서스펙트랏",
    "초도가", "초도품", "초도 수율",
    "해상 물류비", "원가계산서",
    "양산 관리", "양산",
    "스프링 힘", "냉각수 매니폴드", "매니폴드",
    # ASCII acronyms and English program terms
    "Run at Rate", "Run@Rate", "PPAP", "PFMEA", "MSA", "FPY", "EOL", "SOP",
    "APQP", "GR&R", "PPM", "Cpk",
)

# Surfaces that cannot be derived from a term by rule — Konglish loanword
# spellings people actually say on the floor.  Keyed by the canonical term.
EXTRA_SURFACES: dict[str, tuple[str, ...]] = {
    "Run at Rate": ("런앳레이트", "런 앳 레이트", "런 레이트"),
    "Run@Rate": ("런앳레이트",),
    "서스펙트 랏": ("서스펙트 로트",),
    "리크 테스트": ("누설 테스트",),
    "EOL": ("이오엘", "엔드 오브 라인"),
}

# Korean names of the Latin letters, as a Korean speaker reads an acronym
# aloud.  "PPAP" -> 피피에이피, "PFMEA" -> 피에프엠이에이, "MSA" -> 엠에스에이.
_LETTER_READINGS = {
    "A": "에이", "B": "비", "C": "씨", "D": "디", "E": "이", "F": "에프",
    "G": "지", "H": "에이치", "I": "아이", "J": "제이", "K": "케이", "L": "엘",
    "M": "엠", "N": "엔", "O": "오", "P": "피", "Q": "큐", "R": "알",
    "S": "에스", "T": "티", "U": "유", "V": "브이", "W": "더블유", "X": "엑스",
    "Y": "와이", "Z": "지",
}


# --------------------------------------------------------------------------
# Surfaces
# --------------------------------------------------------------------------


def is_acronym(term: str) -> bool:
    letters = [c for c in (term or "") if c.isalpha()]
    return (
        bool(letters)
        and 2 <= len(letters) <= 6
        and all(c.isascii() and c.isupper() for c in letters)
    )


def hangul_reading(term: str) -> str | None:
    """Letter-by-letter Korean reading of an ASCII acronym, or None.

    This is the variant that catches "PFMEA -> 메미의 예": whisper heard the
    Korean reading and had no reason to prefer the acronym's own syllables,
    because nothing in the decode knew 피에프엠이에이 was a word.
    """
    if not is_acronym(term):
        return None
    reading = "".join(_LETTER_READINGS.get(c.upper(), "")
                      for c in term if c.isalpha())
    return reading or None


def surface_variants(term: str) -> list[str]:
    """Every written form of `term` worth indexing, deduplicated, order-stable.

    Rule-derived only:
      * NFC-normalised original,
      * the space-collapsed form (Korean compound terms are written both ways
        and tokenize differently — measured above),
      * the Hangul reading for ASCII acronyms,
      * anything listed in `EXTRA_SURFACES` for surfaces no rule can derive.

    Space INSERTION is deliberately not attempted: there is no reliable way to
    find the morpheme boundary in "체크밸브" without a segmenter, so both
    spellings are simply listed as terms instead (see `TARGET_TERMS`).
    """
    term = unicodedata.normalize("NFC", (term or "").strip())
    if not term:
        return []
    variants = [term]
    collapsed = "".join(term.split())
    if collapsed and collapsed != term:
        variants.append(collapsed)
    reading = hangul_reading(term)
    if reading:
        variants.append(reading)
    for extra in EXTRA_SURFACES.get(term, ()):
        extra = unicodedata.normalize("NFC", extra.strip())
        if extra:
            variants.append(extra)
    seen: set[str] = set()
    ordered = []
    for variant in variants:
        if variant not in seen:
            seen.add(variant)
            ordered.append(variant)
    return ordered


def contains_hangul(text: str) -> bool:
    return any("가" <= ch <= "힣" or "ᄀ" <= ch <= "ᇿ"
               for ch in (text or ""))


# --------------------------------------------------------------------------
# Term sources
# --------------------------------------------------------------------------


def _read_json(path: Path):
    try:
        with path.open("r", encoding="utf-8") as source:
            refuse_isolated_owner_glossary(source)
            return json.load(source)
    except Exception:
        return None


def load_glossary_terms(glossary_dir: str | Path | None = None) -> dict[str, list[str]]:
    """Read-only view of the shipped glossary, split by what it is useful for.

    Returns ``{"korean": [...], "protected": [...], "english": [...]}``.  The
    Korean list is `domain_glossary.json`'s VALUES — the side the existing
    `asr_glossary_bias.collect_glossary_terms` never looks at, and the reason
    that module is structurally inert on Korean audio.
    """
    base = Path(glossary_dir) if glossary_dir else GLOSSARY_DIR
    protected = _read_json(base / "protected_terms.json")
    glossary = _read_json(base / "domain_glossary.json")
    korean: list[str] = []
    english: list[str] = []
    if isinstance(glossary, dict):
        for en_term, ko_term in glossary.items():
            if isinstance(en_term, str) and en_term:
                english.append(en_term)
            if isinstance(ko_term, str) and contains_hangul(ko_term):
                korean.append(ko_term)
    return {
        "korean": korean,
        "protected": [t for t in (protected or []) if isinstance(t, str) and t],
        "english": english,
    }


def load_source_side_ko_terms(
        glossary_dir: str | Path | None = None,
        *, glossary: dict | None = None) -> list[str]:
    """Resolve the source-only register to the Hangul surfaces ASR hears.

    The register stores English lookup keys because translation direction is
    where its restriction is enforced.  Hotwording needs the corresponding
    Korean spoken surfaces.  Resolve them explicitly instead of relying on
    their incidental presence later in the general glossary list, so a capped
    vocabulary cannot silently trim the owner-designated source terms.
    Future direct ``korean_surfaces`` entries are accepted as well.
    """
    base = Path(glossary_dir) if glossary_dir else GLOSSARY_DIR
    register = _read_json(base / "source_side_ko_only.json")
    mapping = glossary if isinstance(glossary, dict) else _read_json(
        base / "domain_glossary.json")
    mapping = mapping if isinstance(mapping, dict) else {}
    keys: list[str] = []
    direct: list[str] = []
    if isinstance(register, dict):
        keys = [value for value in register.get("english_keys", [])
                if isinstance(value, str)]
        direct = [value for value in register.get("korean_surfaces", [])
                  if isinstance(value, str)]
    elif isinstance(register, list):
        direct = [value for value in register if isinstance(value, str)]
    resolved = direct + [mapping.get(key) for key in keys]
    return [value for value in resolved
            if isinstance(value, str) and contains_hangul(value)]


def collect_hotword_terms(term_engine=None, *, glossary_dir: str | Path | None = None,
                          include_targets: bool = True,
                          max_terms: int | None = None) -> list[str]:
    """Ordered term list, highest stakes first, capped.

    Order is the policy: if the cap trims the list, the terms that survive are
    the ones the pipeline was MEASURED to get wrong.  After those come Hangul
    glossary surfaces (the whole point of R-20), and only then the ASCII
    protected terms — which `asr_glossary_bias` already covers and which
    cannot fire on Korean audio anyway.

    `term_engine` is used when supplied (so the live engine's merged/user
    glossary wins); otherwise the shipped JSON is read directly, which is what
    makes this callable from a test or a one-off eval script with no engine.
    """
    max_terms = DEFAULT_MAX_TERMS if max_terms is None else max_terms
    terms: list[str] = []
    seen: set[str] = set()

    def add(candidate) -> bool:
        if not isinstance(candidate, str):
            return True
        candidate = unicodedata.normalize("NFC", candidate.strip())
        if not candidate or candidate in seen:
            return True
        seen.add(candidate)
        terms.append(candidate)
        return len(terms) < max_terms

    if include_targets:
        for term in TARGET_TERMS:
            if not add(term):
                return terms

    # User-confirmed canonical proper names join pronunciation vocabulary,
    # while their erroneous surfaces do not. Put them directly after the
    # measured target set so the default cap cannot trim the term the owner
    # just taught. The existing gated/capped decode path never starts speech
    # or bypasses VAD, preserving the no-conjuring/first-token invariant.
    dictionary = getattr(term_engine, "user_dictionary", None) or {}
    for rule in dictionary.get("corrections", []) or []:
        if isinstance(rule, Mapping) and rule.get("proper_noun") is True:
            if not add(rule.get("to")):
                return terms

    engine_glossary = getattr(term_engine, "glossary", None)
    engine_protected = getattr(term_engine, "protected_terms", None)
    if isinstance(engine_glossary, dict) and engine_glossary:
        korean = [ko for ko in engine_glossary.values()
                  if isinstance(ko, str) and contains_hangul(ko)]
        english = [en for en in engine_glossary.keys() if isinstance(en, str)]
    else:
        loaded = load_glossary_terms(glossary_dir)
        korean, english = loaded["korean"], loaded["english"]
        engine_protected = engine_protected or loaded["protected"]

    # Source-only Korean terms are pronunciation vocabulary even though their
    # English keys are intentionally forbidden from driving EN->KO glossary
    # replacement. Keep them ahead of the general glossary under the cap.
    for term in load_source_side_ko_terms(
            glossary_dir, glossary=engine_glossary):
        if not add(term):
            return terms
    for term in korean:
        if not add(term):
            return terms
    for term in (engine_protected or []):
        if not add(term):
            return terms
    for term in english:
        if not add(term):
            return terms
    return terms


# --------------------------------------------------------------------------
# Tokenization
# --------------------------------------------------------------------------


def build_variant_token_sequences(terms, tokenizer, *,
                                  min_tokens: int = MIN_TOKENS_PER_VARIANT
                                  ) -> list[tuple[int, ...]]:
    """Token sequences for every surface variant of every term.

    Each variant is encoded BOTH with and without a leading space, because the
    two differ (measured: " 체크밸브" starts 39667, "체크밸브" starts 16260) and
    which one whisper produces depends on whether the term follows a space —
    i.e. on the rest of the sentence, which we cannot know at build time.

    Sequences shorter than `min_tokens` are dropped: a one-token term has no
    continuation, and boosting its only token would mean boosting a FIRST
    token, which is precisely the property that makes this module safe.
    """
    sequences: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for term in terms or []:
        for variant in surface_variants(term):
            for text in (" " + variant, variant):
                try:
                    ids = tuple(tokenizer.encode(text))
                except Exception:
                    continue
                if len(ids) < min_tokens or ids in seen:
                    continue
                seen.add(ids)
                sequences.append(ids)
    return sequences


# --------------------------------------------------------------------------
# The trie
# --------------------------------------------------------------------------


class HotwordTrie:
    """Prefix -> set of tokens that would CONTINUE a known term.

    Pure Python and free of any mlx/numpy dependency so the matching policy is
    testable on any machine (the array plumbing in `HotwordBiasFilter` is
    tested separately against real `mlx.core` arrays where available).

    `allow_interior_entry` is an opt-in relaxation, default OFF.  It also
    indexes term-INTERNAL prefixes, so a decoder that got a term's opening
    syllable wrong but its middle right could still be pulled back on track.
    It is off because it weakens the "can only continue what was started"
    argument: an interior fragment is likelier to occur by accident than a
    term-initial one.  `min_interior_len` keeps such entries at >= 2 tokens.
    """

    def __init__(self, sequences, *, allow_interior_entry: bool = False,
                 min_interior_len: int = 2):
        self._next_by_prefix: dict[tuple[int, ...], set[int]] = {}
        self._max_len = 0
        for seq in sequences or []:
            seq = tuple(seq)
            if len(seq) < 2:
                continue
            # range starts at 1: the empty prefix is NEVER a key, so a term's
            # first token is never boosted.  This is the module's core safety
            # invariant, expressed structurally.
            for i in range(1, len(seq)):
                self._next_by_prefix.setdefault(seq[:i], set()).add(seq[i])
                if allow_interior_entry:
                    for j in range(1, i - min_interior_len + 1):
                        self._next_by_prefix.setdefault(seq[j:i], set()).add(seq[i])
            self._max_len = max(self._max_len, len(seq) - 1)

    def __len__(self) -> int:
        return len(self._next_by_prefix)

    @property
    def max_prefix_len(self) -> int:
        return self._max_len

    def next_tokens(self, tail) -> set[int]:
        """Tokens that continue a term, given the tokens generated so far.

        LONGEST MATCH WINS: a 4-token context that matches a long term is
        preferred over the 1-token suffix that happens to also open a short
        one, and only ONE prefix length ever contributes, so no token is
        boosted twice in a step.
        """
        if not self._next_by_prefix or self._max_len == 0:
            return set()
        row = list(tail)
        for plen in range(min(self._max_len, len(row)), 0, -1):
            hit = self._next_by_prefix.get(tuple(row[len(row) - plen:]))
            if hit:
                return set(hit)
        return set()


class HotwordBiasFilter:
    """An mlx_whisper `LogitFilter` (duck-typed, not subclassed, so importing
    this module costs nothing on a machine without mlx — only
    `install_hotword_bias` touches mlx_whisper, and only when enabled).

    `apply(logits, tokens) -> logits` is mlx_whisper's stable interface
    (mlx_whisper/decoding.py:286-299); the surrounding patch strategy is the
    one `asr_glossary_bias` already validated against mlx-whisper 0.4.3.
    """

    def __init__(self, sequences, bias: float = DEFAULT_BIAS, *,
                 allow_interior_entry: bool = False):
        self.trie = HotwordTrie(sequences, allow_interior_entry=allow_interior_entry)
        self.bias = bias
        self._gpu_apply = None

    def apply(self, logits, tokens):
        if not len(self.trie):
            return logits
        import mlx.core as mx

        # Sparse prefix/continuation tensors are uploaded once. Right-padding
        # prefixes to one width allows a single comparison and scatter, while
        # keeping longest-prefix selection entirely on the GPU.
        width = self.trie.max_prefix_len
        if self._gpu_apply is None:
            entries = [(prefix, target)
                       for prefix, targets in self.trie._next_by_prefix.items()
                       for target in targets]
            prefixes = mx.array([[-1] * (width - len(p)) + list(p) for p, _ in entries])
            targets = mx.array([target for _, target in entries])
            lengths = mx.array([len(prefix) for prefix, _ in entries])
            bias = self.bias

            def apply_sparse(values, tail):
                hits = mx.all((tail[:, None, :] == prefixes[None, :, :])
                              | (prefixes[None, :, :] == -1), axis=-1)
                longest = mx.max(mx.where(hits, lengths[None, :], 0), axis=-1)
                active = hits & (lengths[None, :] == longest[:, None])
                valid = (targets >= 0) & (targets < values.shape[-1])
                safe_targets = mx.clip(targets, 0, values.shape[-1] - 1)
                rows = mx.arange(values.shape[0])[:, None]
                # Distinct prefixes of equal length cannot match the same tail;
                # each prefix's target set is deduplicated by HotwordTrie.
                return values.at[rows, safe_targets[None, :]].add(
                    mx.where(active & valid[None, :], bias, 0))

            self._gpu_apply = mx.compile(apply_sparse)
        if tokens.ndim == 1:
            tokens = tokens[None, :]
        if tokens.shape[1] < width:
            tokens = mx.pad(tokens, ((0, 0), (width - tokens.shape[1], 0)), constant_values=-2)
        return self._gpu_apply(logits, tokens[:, -width:])


# --------------------------------------------------------------------------
# Installation
# --------------------------------------------------------------------------


def install_hotword_bias(term_engine=None, *, bias: float | None = None,
                         max_terms: int | None = None, terms=None,
                         glossary_dir: str | Path | None = None,
                         allow_interior_entry: bool = False) -> bool:
    """Append a `HotwordBiasFilter` to every mlx-whisper decode.

    Wraps `mlx_whisper.decoding.DecodingTask.__init__` (calls the original,
    then appends one filter) — the smallest reversible patch, and composable
    with `asr_glossary_bias.install_glossary_bias`, which wraps the same
    method: each install wraps whatever is current, so both filters end up in
    `logit_filters` and neither loses the other's patch.

    Idempotent.  Returns False when mlx_whisper is not importable (a non-mlx
    backend such as the whisper.cpp fallback — a no-op, never an error) or
    when there is nothing to bias.

    """
    global _installed
    if _installed:
        return True
    limit = DEFAULT_MAX_TERMS if max_terms is None else max_terms
    terms = list(terms) if terms is not None else collect_hotword_terms(
        term_engine, glossary_dir=glossary_dir,
        max_terms=limit)
    if not terms:
        return False
    try:
        from mlx_whisper import decoding as _decoding
    except Exception:
        return False

    weight = DEFAULT_BIAS if bias is None else bias
    original_init = _decoding.DecodingTask.__init__

    def _patched_init(self, model, options):
        original_init(self, model, options)
        try:
            decode_terms = compose_decode_terms(
                terms,
                meeting_hotword_terms(),
                max_terms=limit,
            )
            sequences = build_variant_token_sequences(decode_terms, self.tokenizer)
            if sequences:
                self.logit_filters.append(HotwordBiasFilter(
                    sequences, bias=weight,
                    allow_interior_entry=allow_interior_entry))
        except Exception:
            # Biasing is a quality nudge and is never allowed to break a
            # decode — the same contract asr_glossary_bias holds itself to.
            pass

    _decoding.DecodingTask.__init__ = _patched_init
    _installed = True
    return True


def _uninstall_for_tests() -> None:
    """Test-only: reset the idempotency guard so a test can install again with
    different terms.  Does not unpatch `DecodingTask.__init__` — the patch
    wraps rather than replaces, and a second install is a no-op via
    `_installed`."""
    global _installed
    _installed = False


# --------------------------------------------------------------------------
# WP-SC2 (plan 16 item #52, §5.6) — per-call speaker-conditioned bias.
#
# Additive and independent of everything above: does not read, write, or
# reset `_installed`, does not touch `install_hotword_bias`'s patched
# closure, and has its own idempotency guard/lock so the two mechanisms can
# be installed in either order (or not at all) without interfering, exactly
# like `install_hotword_bias` and `asr_glossary_bias.install_glossary_bias`
# already compose with each other.  See the module docstring section above
# ("WP-SC2 ... PER-CALL SPEAKER-CONDITIONED BIAS") for the full design
# rationale.
# --------------------------------------------------------------------------


class SpeakerHotwordState:
    """Immutable-by-convention snapshot of one call's speaker-specific bias
    request.  Never mutated after construction; a new call builds a new one.
    """
    __slots__ = ("terms", "bias", "allow_interior_entry")

    def __init__(self, terms: tuple[str, ...], bias: float,
                 allow_interior_entry: bool):
        self.terms = terms
        self.bias = bias
        self.allow_interior_entry = allow_interior_entry


# default=None: any Context that never called `speaker_conditioned_bias`
# (every concurrent/subsequent decode that did not ask for speaker
# conditioning) sees exactly this, forever — there is no shared mutable
# object for such a decode to accidentally observe.
_SPEAKER_HOTWORD_CTX: "contextvars.ContextVar[SpeakerHotwordState | None]" = (
    contextvars.ContextVar("malbit_speaker_hotword_bias", default=None)
)

_speaker_installed = False
_speaker_install_lock = threading.Lock()


def _install_speaker_conditioned_bias() -> bool:
    """One-shot, idempotent: wrap `DecodingTask.__init__` (whatever is
    current — composable with `install_hotword_bias`/`install_glossary_bias`,
    same precedent as those two) so that every decode's `__init__` checks
    `_SPEAKER_HOTWORD_CTX` for a state set by ITS OWN calling context, and
    appends a `HotwordBiasFilter` built from that call's own terms if one is
    present.  A decode whose context never set the var appends nothing here
    and pays only the cost of one `ContextVar.get()`.

    Double-checked locking: the fast path (already installed) takes no lock,
    so this costs nothing on every decode once installed; the one-time
    class-attribute write is race-free even if two channels both trigger
    their first speaker-conditioned call at nearly the same moment.
    """
    global _speaker_installed
    if _speaker_installed:
        return True
    with _speaker_install_lock:
        if _speaker_installed:
            return True
        try:
            from mlx_whisper import decoding as _decoding
        except Exception:
            return False

        original_init = _decoding.DecodingTask.__init__

        def _speaker_patched_init(self, model, options):
            original_init(self, model, options)
            state = _SPEAKER_HOTWORD_CTX.get()
            if state is None or not state.terms:
                return
            try:
                sequences = build_variant_token_sequences(
                    state.terms, self.tokenizer)
                if sequences:
                    self.logit_filters.append(HotwordBiasFilter(
                        sequences, bias=state.bias,
                        allow_interior_entry=state.allow_interior_entry))
            except Exception:
                # Same contract as install_hotword_bias: a biasing failure
                # must never break the decode it was trying to help.
                pass

        _decoding.DecodingTask.__init__ = _speaker_patched_init
        _speaker_installed = True
        return True


@contextlib.contextmanager
def speaker_conditioned_bias(terms, *, bias: float | None = None,
                              allow_interior_entry: bool = False):
    """Bias exactly ONE upcoming decode toward `terms`, scoped to the calling
    thread/asyncio-Task, with no effect on any concurrent or later decode
    that did not itself enter this context manager.

    Usage (by a future caller, e.g. WP-SC3's `asr_resample` consumer arm):

        with asr_hotword_bias.speaker_conditioned_bias(speaker_terms):
            candidate = resample_stt.decode_with_forced_language(...)

    Everything inside the `with` block that reaches an mlx-whisper decode on
    THIS thread/Task (directly, or via `asyncio.to_thread` from this Task —
    see the module docstring) gets `terms` appended as a hotword bias filter.
    Nothing outside the block, and nothing on any other thread/Task, does —
    even if it runs concurrently, and even if `terms` is empty or invalid.

    Yields `True` if a filter will actually apply (mlx_whisper is importable
    and at least one usable term was supplied), `False` if this call is a
    guaranteed no-op (nothing to install, or nothing to bias) — so a caller
    can log/skip without needing a second code path.

    Uninstall/restore is trivial by construction, not by bookkeeping: the
    ContextVar is always reset to its prior value in `finally`, whether the
    code inside the block returns normally, raises, or never reaches a
    decode at all.  There is no separate global object to put back, because
    none was ever mutated — that absence is the whole point of choosing
    option (b) over the lock-guarded global-swap alternative (plan 16 §5.2).
    """
    cleaned = tuple(
        unicodedata.normalize("NFC", t.strip())
        for t in (terms or [])
        if isinstance(t, str) and t.strip()
    )
    if not cleaned or not _install_speaker_conditioned_bias():
        yield False
        return
    weight = DEFAULT_BIAS if bias is None else bias
    state = SpeakerHotwordState(
        terms=cleaned, bias=weight, allow_interior_entry=allow_interior_entry)
    token = _SPEAKER_HOTWORD_CTX.set(state)
    try:
        yield True
    finally:
        _SPEAKER_HOTWORD_CTX.reset(token)


def current_speaker_hotword_context():
    """Immutable caller snapshot; a remote worker applies its own native filter."""
    return _SPEAKER_HOTWORD_CTX.get()


def _uninstall_speaker_conditioned_bias_for_tests() -> None:
    """Test-only mirror of `_uninstall_for_tests()` for this mechanism's own
    idempotency guard.  Also clears the ContextVar back to its default so a
    test that crashed mid-`with` (deliberately, for fault injection) cannot
    leak a stale state into a later, unrelated test."""
    global _speaker_installed
    _speaker_installed = False
    _SPEAKER_HOTWORD_CTX.set(None)
