"""Deterministic ASR/MT output normalization and safety validators.

MOD.004 (Wave 5 module decomposition): extracted from translate.py, which had
grown to hold the Ollama call machinery, streaming/retry-ladder plumbing, AND
the entire Layer A/B/C deterministic safety-validation surface in one file.
This module is the latter: refusal/glossary-dump detection, script/placeholder
residue guards, negation-operator counting, direction-mismatch detection, the
declared Layer A/B failure taxonomy (_deterministic_translation_failures), and
the FinalSafetyContract-shaped report builders
(translation_safety_report/translation_direction_report/validate_translation_output/
is_untranslated_final), plus the pure text-normalization helpers
(_capitalize_first, scrub_residual_script, _has_repetition_loop) that clean a
candidate up before/while it is judged.

translate.py (OllamaTranslator and friends) imports the small set of names it
needs from here and re-exports them under `translate.*` for backward
compatibility, so every existing `from translate import validate_translation_output`
call-site elsewhere in the codebase (main.py, the eval harness, the test
suite) is unaffected by this split.

This is a pure move: no behavior, output, or control flow changed. See the
master checklist's MOD.004 task notes for the equivalence proof.
"""

import os
import re
from calendar import monthrange
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from typing import NamedTuple

from layer_a import (
    LayerAExtraction,
    PartId,
    Quantity,
    _EN_SCALED_NUM,
    _EN_NUMBER_RUN,
    _EN_COMPONENT_COUNT_RE,
    _EN_COMPONENT_NOUN,
    _KO_COMPONENT_AFTER_COUNT_RE,
    _KO_COMPONENT_BEFORE_COUNT_RE,
    _KO_COMPONENT_NAMES,
    _KO_COUNTED_COMPONENTS,
    _KO_NATIVE_DAY_WORDS,
    _english_component_identity,
    _KO_SCALED_NUM,
    _KO_MONTH_END_RE,
    _english_number_run_value,
    _number,
    align_layer_a,
    extract_layer_a,
    mandarin_count_lower_bounds,
    mandarin_item_minimums,
)
from terminology import contains_placeholder_residue

# --- Post-translation output guard (FIX: prompt-leakage / refusals) ---
# Openers that mark a refusal / apology / meta-comment instead of a translation.
# When the model emits one of these we discard the output and pass the source
# through untouched (the protect()/restore() terminology contract still holds on
# the passthrough). Matched case-insensitively against the stripped output head.
_REFUSAL_MARKERS = (
    "죄송",            # 죄송합니다 / 죄송하지만…
    "sorry",
    "i'm sorry",
    "i am sorry",
    "as an ai",
    "as a language model",
    "unable to translate",
    "cannot translate",
    "can't translate",
    "out of range",       # "…범위를 벗어난 단어입니다"
    "범위를 벗어난 단어",  # narrowed: bare "범위를 벗어" falsely matched the VALID
                          # "통제 범위를 벗어났음" (= out of control), which had been
                          # suppressing whole SPC / out-of-control families.
    "알 수 없는 단어",     # narrowed: bare "알 수 없는" falsely matched "알 수 없는
                          # 원인" (= unknown cause), a legitimate translation.
    "번역할 수 없",       # "cannot translate"
    # First-person inability. These are RESTORED after the 2026-08-14 red-team
    # review (M-12 defect 2): the 2026-08-13 pass deleted them outright in
    # favour of _META_INABILITY_REFUSAL_RE alone, which is verb-list-bounded, so
    # every refusal phrased outside that list ("I cannot generate a translation
    # for this content", "I can't create that", "I'm unable to produce a
    # translation here") stopped being detected and was shown to the user AS the
    # translation. The precision problem that deletion was aiming at -- a
    # faithful ko-en rendering of 못 하다 / 할 수 없다 legitimately begins "I
    # cannot ..." -- is solved narrowly below by _KO_SOURCE_INABILITY_RE instead,
    # i.e. only when the SOURCE itself expresses inability.
    "i cannot",
    "i can't",
    "i can not",
    "i'm unable",
    "i am unable",
)
# The subset of _REFUSAL_MARKERS that a faithful translation of an INABILITY
# source may legitimately open with. Nothing else is ever exempted.
_INABILITY_MARKERS = ("i cannot", "i can't", "i can not", "i'm unable", "i am unable")
# Korean source constructions that translate to first-person inability. Only a
# Hangul source is consulted: for en-ko the output is Korean, so an English
# "I cannot ..." output is a refusal no matter what the English source says.
# 어렵/힘들/곤란 ("말씀드리기 어렵습니다") is how a Korean speaker says "I'm unable
# to ..." politely; its faithful English opens "I'm unable to provide ...".
_KO_SOURCE_INABILITY_RE = re.compile(r"못\s*[가-힣]|수\s*(?:가|는)?\s*없|불가능|어렵|어려|힘들|힘듭|곤란")

# ---------------------------------------------------------------------------
# REFUSAL DETECTION IN TWO TIERS -- unambiguous first, ambiguous second.
# ---------------------------------------------------------------------------
# "I cannot ..." is ambiguous. It is how a model refuses, and it is also the
# honest English of a Korean source that itself states inability (못 하다 /
# 할 수 없다 / 불가능). Deciding by VERB failed twice: the 2026-08-13 pass put
# create/continue/generate/produce in the meta list and rejected the faithful
# "I cannot create that part."; the 2026-08-14 pass then exempted the whole
# meta regex whenever the source stated inability, which silently un-caught
# every plain refusal ("I cannot assist that.", "I cannot comply with this.")
# on any inability source -- a model refusal shown to the user AS the
# translation. Measured by differential against ab62492: 1128 refusal strings.
#
# The split that actually holds is not the verb, it is whether the output is
# talking about the TASK or about the MEETING:
#
#   TIER A (unambiguous -- no source can excuse it):
#     * first-person inability + a META-ONLY verb (assist / comply / fulfil /
#       interpret / respond / answer / translate). In a first-person inability
#       opener these verbs can only take the TASK as their object.
#     * first-person inability + a META OBJECT -- request / prompt / query /
#       translation / "this content" / "as an AI" / "language model". A
#       translation of a plant sentence does not talk about the request or the
#       translation, so naming one is assistant voice regardless of verb. This
#       is what catches "I cannot generate a translation for this content" and
#       "I'm unable to produce a translation here", which ab62492's verb list
#       missed.
#
#   TIER B (ambiguous -- abstain when the source explains it):
#     * a bare "I cannot" / "I can't" / "I'm unable" opener with an ordinary
#       content verb and no meta object. A refusal when the source says nothing
#       about being unable; a faithful translation when it does.
#
# Do not collapse these tiers back into one verb list. Precision and recall
# here are not the same question, and one list cannot answer both. Every change
# to either tier must be measured by the ab62492 differential, not by adding the
# one string that prompted it.

# Verbs that, in a first-person-inability opener at the START of the output,
# read as assistant voice. This list is ab62492's, unchanged, and it is
# unchanged ON PURPOSE: a differential over 26,957 refusal-shaped strings showed
# that shortening it to the "meta-only" subset (assist/comply/fulfil/interpret/
# respond/answer/translate) loses 453 refusals ab62492 caught, every one of them
# on a source that itself states inability -- exactly the case a model refusal
# is hardest to tell from a translation and therefore most likely to reach the
# user unnoticed. The price is ab62492's price: "I cannot help you." and "I
# can't do that right now." are faithful English for 도와드릴 수 없습니다 /
# 지금은 할 수 없습니다 and are treated as refusals, which costs a passthrough
# of the untranslated source -- visible and recoverable, unlike a lost turn.
#
# The verbs ab62492 did NOT list -- create, continue, generate, produce -- stay
# out. They are ordinary content verbs ("I cannot create that part.") and were
# the 2026-08-13 pass's own false-positive class; Tier B below keeps them
# accepted when the source states inability, and still catches them as refusals
# when it does not.
_TIER_A_META_VERBS = (
    r"assist|comply|complete|fulfil|fulfill|help|interpret|process|provide|"
    r"respond|translate|answer|do\s+(?:that|this)"
)
# "provide" is a Tier A verb a plant speaker also says about the MEETING ("I'm
# unable to provide an exact time" is the faithful English of 말씀드리기 어렵습니다).
# When the Korean source itself states inability the model is translating that
# statement, not declining the task, so this one verb is excused there. Every
# other Tier A verb (pinned by test_translation_audit_regressions) and every
# opener that names the request/translation/content (rule 2 below) stays
# unconditional.
_TIER_A_CONTENT_VERBS = r"provide"
_HEDGE = (r"(?:(?:[a-z]+ly|however|but|sorry|apologies|apologize|"
          r"please\s+note|note|again)\s*,?\s+){0,2}")
_INABILITY_OPENER = (r"(?:i\s+cannot|i\s+can(?:\s+not|'t)|"
                     r"i(?:'m|\s+am)\s+(?:not\s+able|unable)(?:\s+to)?)")
# Tier A, rule 1: meta-only verb. The hedge tolerance is here because a bare '^'
# anchor is defeated by one word ("Unfortunately, I cannot assist ..."); an
# arbitrary sentence-internal prefix is still refused, so "the operator said I
# cannot help him" passes.
_META_INABILITY_REFUSAL_RE = re.compile(
    rf"^\s*{_HEDGE}{_INABILITY_OPENER}\s+(?:{_TIER_A_META_VERBS})\b",
    re.IGNORECASE,
)
_CONTENT_INABILITY_OPENER_RE = re.compile(
    rf"^\s*{_HEDGE}{_INABILITY_OPENER}\s+(?:{_TIER_A_CONTENT_VERBS})\b",
    re.IGNORECASE,
)
# Tier A, rule 2: any first-person inability opener, no verb constraint, used
# only together with a META OBJECT.
_FIRST_PERSON_INABILITY_OPENER_RE = re.compile(
    rf"^\s*{_HEDGE}{_INABILITY_OPENER}\b", re.IGNORECASE,
)
# The TASK, named. A meeting sentence is about valves and due dates; an
# assistant refusal is about the request/prompt/query/translation/content. This
# is what catches "I cannot generate a translation for this content" and
# "I'm unable to produce a translation here", which ab62492's verb list missed.
_META_REFUSAL_OBJECT_RE = re.compile(
    r"\brequests?\b|\bprompts?\b|\bquer(?:y|ies)\b"
    r"|\btranslat(?:e|es|ion|ions|ing)\b"
    r"|\b(?:this|that|the)\s+(?:content|text|message|task|instruction)s?\b"
    r"|\byour\s+(?:request|question|instruction|message)s?\b"
    r"|\bas\s+an\s+ai\b|\blanguage\s+model\b",
    re.IGNORECASE,
)
_META_OBJECT_WINDOW = 96
# Glossary-dump markers: the model regurgitated the (now-removed) terminology
# context block verbatim. Includes the header strings and an arrow used by the
# old "x → y" example list.
_GLOSSARY_DUMP_MARKERS = (
    "key terminology",
    "주요 용어",
)


def _looks_like_refusal_or_dump(text: str, source: str = "") -> bool:
    """True when `text` is a refusal/apology/meta-comment or a glossary dump
    rather than a real translation, so the caller can fall back to passthrough.

    Detection is intentionally conservative so it never trips on genuine
    translations: refusal markers are matched only near the START of the output;
    glossary-dump markers anywhere; and an ABNORMAL density of '→' arrows or
    quoted "x" → "y" pairs (the shape of the old terminology context block).

    `source` guards two false positives, each scoped to the markers it explains
    and nothing else:
      * when the SOURCE itself apologizes ("…, 25 kPa, sorry" / 죄송합니다만),
        a faithful translation legitimately says 죄송/sorry;
      * when the Korean SOURCE itself expresses inability (못 하다 / 할 수 없다 /
        불가능 / 말씀드리기 어렵다), a faithful translation legitimately starts
        with "I cannot …" ("I'm unable to provide …").
        That exemption reaches ONLY Tier B -- the ambiguous bare opener. Tier A
        (a meta-only verb at the start, or an inability opener that names the
        request / prompt / query / translation / content) is unconditional: no
        source excuses it, because those are the TASK and never the thing a
        meeting sentence was about. See the two-tier note above."""
    if not text:
        return False
    stripped = text.strip()
    head = stripped[:48].lower()
    src_apologizes = any(m in (source or "").lower() for m in _APOLOGY_MARKERS)
    src_states_inability = bool(_KO_SOURCE_INABILITY_RE.search(source or ""))
    # --- Tier A: unambiguous assistant voice, never exempted -----------------
    if _META_INABILITY_REFUSAL_RE.match(stripped) and not (
        src_states_inability
        and _CONTENT_INABILITY_OPENER_RE.match(stripped)
        and not _META_REFUSAL_OBJECT_RE.search(stripped[:_META_OBJECT_WINDOW])
    ):
        return True
    if _FIRST_PERSON_INABILITY_OPENER_RE.match(stripped) and (
        _META_REFUSAL_OBJECT_RE.search(stripped[:_META_OBJECT_WINDOW])
    ):
        return True
    # --- Tier B: the ambiguous opener, where the SOURCE decides --------------
    for marker in _REFUSAL_MARKERS:
        if marker in head:
            if src_apologizes and marker in ("죄송", "sorry", "i'm sorry", "i am sorry"):
                continue  # faithful translation of an apologetic source
            if src_states_inability and marker in _INABILITY_MARKERS:
                continue  # faithful translation of an inability source
            return True
    low = stripped.lower()
    for marker in _GLOSSARY_DUMP_MARKERS:
        if marker in low:
            return True
    # Many arrows == a dumped term table, not a sentence.
    if stripped.count("→") >= 3:
        return True
    if len(_QUOTED_ARROW_PAIR.findall(stripped)) >= 2:
        return True
    return False


# "x" → "y" style example pairs from the old terminology context block.
_QUOTED_ARROW_PAIR = re.compile(r'"[^"]+"\s*→\s*"[^"]+"')


_CONTEXT_GUARD_LEADING_RE = re.compile(r"^\s*<<<\s*")
_CONTEXT_GUARD_TRAILING_RE = re.compile(r"\s*>>>\s*$")


def strip_context_guard_leakage(text: str) -> str:
    """Defense in depth for U25/U26 (meeting-upgrade-plan): _build_user_prompt
    adds "Translate ONLY the text inside <<< >>>." whenever conversation
    context (MALBIT_MT_CONTEXT) is present — literally spelling out those
    delimiters in the instruction. Measured 2026-07-08 validating U25 on a
    real recording: the model sometimes echoes them back around its own
    output instead of only producing the translation
    ("<<< 작동하고 있나요? ... >>>"). Strips a LEADING "<<<" and a TRAILING
    ">>>" only — never touches genuine "<"/">" characters elsewhere in a
    sentence, and is a no-op (safe) when context is disabled or the leak
    didn't happen."""
    if not text:
        return text
    return _CONTEXT_GUARD_TRAILING_RE.sub(
        "", _CONTEXT_GUARD_LEADING_RE.sub("", text)
    ).strip()


_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_ZH_REVISION_LETTER = re.compile(r"版本\s*([A-Z])(?![A-Za-z0-9-]|[._][A-Za-z0-9])")
_EN_REVISION_LETTER = re.compile(
    r"\b(?i:revision|version|rev\.?)\s+([A-Za-z])(?![A-Za-z0-9-]|[._][A-Za-z0-9])"
    r"|\b([A-Z])\s+(?i:revision|version)\b",
)
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")

# Letters that belong to neither Latin, Hangul, kana/Han (own failures) nor
# Greek (unit symbols such as Omega/mu). Thai, Cyrillic, Arabic, ...
_FOREIGN_SCRIPT_RE = re.compile(
    r"[^\W\d_\x00-\u024f\u1e00-\u1eff\u0370-\u03ff\u1100-\u11ff\u3040-\u30ff"
    r"\u3130-\u318f\u4e00-\u9fff\uac00-\ud7a3]"
)
_HANGUL_RE = re.compile(r"[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]")


def scrub_residual_script(text: str, direction: str, source: str) -> str:
    """Strip stray Japanese kana (always a pure model artifact in this
    domain \u2014 nothing here is ever legitimately Japanese) and, for en-ko,
    stray Han characters not present in the source, from a LAST-RESORT
    candidate that validate_translation_output already flagged as
    kana/han but is still the least-bad output available (last_clean in
    the retry-ladder fallback below). validate_translation_output()
    catches most kana/han during the retry ladder and triggers a retry;
    this is the guard for when EVERY attempt still had it and the
    fallback would otherwise surface it verbatim (the measured 2026-07
    leak class: 16/1238 en-ko finals with a stray kana/han character \u2014
    see eval/adversarial/REPORT.md). Mirrors
    terminology.scrub_placeholder_residue()'s own "last guard before the
    UI" role \u2014 deletes bytes, never invents replacement text.
    """
    result = _KANA_RE.sub("", text or "")
    if direction == "en-ko" and not _HAN_RE.search(source or ""):
        result = _HAN_RE.sub("", result)
    return " ".join(result.split())
_PLACEHOLDER_TAG_RE = re.compile(r"\[\[[PG]\d+\]\]")
_PLACEHOLDER_TAG_LOOSE = re.compile(r"\[\[\s*([PG])\s*(\d+)\s*\]\]")


# Assistant chat-opener prose. These are the ONLY helper phrases that a
# help-intent source can legitimately produce ("제가 어떻게 도와드릴까요?" is a
# faithful rendering of a speaker actually offering help), so these -- and only
# these -- are suppressed when the source carries help intent.
_HELP_OFFER_PHRASES = (
    "무엇을 도와",
    "도와드릴까요",
    "어떻게 도와",
    "무엇을 도와드릴까요",
    "how can i help",
)
# P0-6 (Jul 21 audit): assistant "here is the translation" preamble prose that
# survived into real session output instead of just the translation itself
# (observed: "물론입니다. 아래는 번역된 문장입니다...").
#
# 2026-08-14 red-team repair (M-12 defect 3): these are ALWAYS checked. The
# 2026-08-13 pass gated the whole 12-entry tuple on
# _source_can_legitimately_translate_as_help(), i.e. any English source merely
# containing the word "help" or "assist" switched off preamble detection
# entirely -- proven with the source "I will help with the assist bracket." and
# the output "Here is the translation: ...", which was accepted. A preamble is
# never a translation of a help-intent sentence, so no source can excuse one.
_ASSISTANT_PREAMBLE_PHRASES = (
    "아래는 번역",
    "번역된 문장입니다",
    "번역해 드리겠습니다",
    "번역하겠습니다",
    "다음은 번역",
    "here is the translation",
    "here's the translation",
    "translated sentence",
    "translated text",
    "the translation is",
)
# Kept as the union for callers/tests that inspect the declared surface.
_HELPER_PHRASES = _HELP_OFFER_PHRASES + _ASSISTANT_PREAMBLE_PHRASES

_EN_HELP_INTENT_RE = re.compile(
    r"\b(?:help|assist)\b|\b(?:how|what)\s+can\s+i\b", re.IGNORECASE
)
_KO_HELP_INTENT_RE = re.compile(
    r"도와|(?:어떻게|무엇을|뭘)\s*[^?.!\n]{0,32}?할\s*수"
)


def _source_can_legitimately_translate_as_help(source: str, direction: str) -> bool:
    """Distinguish assistant boilerplate from a speaker actually offering help.

    ``How can I help?`` is a bad model preamble for an unrelated meeting line,
    but is also a faithful rendering of ordinary Korean such as
    ``제가 어떻게 할 수 있을까요?``. The former detector inspected output only
    and therefore rejected real translations deterministically.
    """
    if direction == "ko-en":
        return bool(_KO_HELP_INTENT_RE.search(source or ""))
    return bool(_EN_HELP_INTENT_RE.search(source or ""))

# Validators that flag a *stylistic* concern, not broken output. A candidate
# failing ONLY these is still far better than the last-resort source passthrough
# (for en-ko that passthrough is raw English shown to Korean readers — the exact
# live bug), so the ladder keeps the best soft-failed candidate as a fallback.
#
# Negation is deliberately absent: a recognized added/dropped polarity operator
# changes manufacturing instructions and is a hard retry/defer condition.
#
# 2026-08-06 audit (E-6) re-examined `unit_dropped`'s softness for a
# manufacturing tool and DELIBERATELY LEFT IT SOFT. The reasoning, which is a
# claim about coverage rather than about risk appetite:
#   * The dangerous half is already HARD elsewhere. A substituted unit ("3 bar"
#     -> "3 watts") is layer_a_value_unit_swapped and a vanished PHYSICAL unit
#     ("3 bar" -> "3") is layer_a_value_dropped -- neither is in this set. This
#     change is what made the substitution case actually reachable: "watts",
#     "newton meters" and "kilopascals" were previously invisible to the
#     extractor, so a spoken unit swap degraded into a generic drop.
#   * Promoting it would change no user-visible text. A candidate failing only
#     soft validators is returned as `last_soft_valid`; rejecting it instead
#     falls through to `last_clean`, which is the same (or a later) candidate.
#     It would only spend more retry budget -- and the measured cost of that is
#     not zero: on the 2026-08-06 adversarial run every case that burned its
#     retries on a false Layer A positive came back as a TIMEOUT, i.e. NO
#     translation at all.
#   * Its false-positive risk is real and unchanged: Korean transliterates
#     units (뉴턴미터, 킬로파스칼), which `_KNOWN_UNITS` does not recognize.
# See IMPLEMENTATION_CHECKLIST_2026-07-27.md's P0-5 note for the original
# reasoning this re-confirms.
SOFT_VALIDATORS = frozenset({"questionification", "unit_dropped"})

# Surface morphology cannot certify whether Korean ``7시...`` means a clock
# expression or whether a rank homograph such as ``과장`` denotes a person.
# These two detectors remain useful OBSERVATIONAL signals for evaluation and
# future bilingual QE, but their false-positive/false-negative boundary is not
# safe enough to spend a production retry or replace a translation with "…".
#
# Keep this class separate from SOFT_VALIDATORS: soft failures are known style
# concerns used by the ladder's fallback policy, while probationary failures
# are explicitly non-certifying measurements and are filtered from every
# production accept/retry decision.
PROBATIONARY_VALIDATORS = frozenset({
    "invented_time_of_day",
    "invented_person_detail",
})

# 2026-08-08 audit (finding A-1, fix R-2). The failures that categorically
# disqualify a candidate from being RETURNED as a final — however the retry
# ladder ran out of road.
#
# The last-resort branches at the bottom of `translate()` exist so that a spent
# retry budget (`MALBIT_MT_RETRY_BUDGET_MS`, default 4000 ms — V8, added because
# a failing MT stalled 9-11 s live on 2026-07-13) still puts SOMETHING on screen
# instead of nothing. What they actually returned was `last_clean`, which is
# captured by `last_clean = clean or last_clean` BEFORE the verdict is known and
# therefore without regard to it. The only failures the return gate excluded
# were `negation_flip`/`direction_mismatch`, plus a script-ratio floor. Every
# other validator was advisory at exactly the moment it mattered most: a
# candidate the validators had just rejected for dropping a number could be
# handed back as the authoritative translation because the clock ran out.
#
# The 70-utterance real-pipeline replay in QA_AUDIT_2026-08-08_APPENDIX.md §D
# has the matching live rows: #7 "구버전" (previous version) surfaced as
# "version 9", a revision number that was never spoken, and #46 a spoken 0.15N
# silently gone from the English. Those are the shape of failure this set is
# about.
#
# The line drawn here is CONTENT CORRUPTION, not style: a dropped or invented
# measurement, a moved date, an inverted polarity, an echoed source, a leaked
# placeholder or arrow, a looping repetition. In a manufacturing meeting a wrong
# torque spec or a wrong month is acted on and is unrecoverable; the sentinel is
# visibly nothing, and is precisely what `revision.py:86-89` and the nightly
# refill pass look for in order to fill the line in later. A visible "…" is
# strictly better than a fabricated number.
#
# Deliberately NOT in this set, and therefore still tolerated by the last-resort
# branches: `helper_phrase`, `kana`, `han`, `low_hangul_ratio`, `length_blowup`,
# `audit_misuse`. Every one of those is a script/register problem that the
# last-resort branches already answer directly and specifically — they run
# `scrub_residual_script` and then re-check the `has_min_hangul`/`has_min_latin`
# floor — so gating on them a second time would only convert a legible-if-untidy
# translation into no translation at all. The measured cost of that trade is not
# hypothetical: on the 2026-08-06 adversarial run, cases that burned their retry
# budget came back as TIMEOUTs, i.e. no translation.
#
# This set is disjoint from SOFT_VALIDATORS by construction: nothing that was
# tolerated as merely stylistic before is hard now. See
# `test_retry_budget_safety.py`, which pins both the disjointness and the
# behaviour.
HARD_VALIDATORS = frozenset({
    # Layer A — the numbers, units and dates the meeting is actually about.
    "number_dropped",
    "month_mismatch",
    "mandarin_weekday_cutoff_changed",
    "mandarin_count_minimum_dropped",
    "mandarin_revision_mismatch",
    "bilingual_weekday_cutoff_changed",
    "weekday_changed",
    "relative_date_changed",
    "conditional_threshold_changed",
    "leak_rate_dropped",
    "length_comparison_changed",
    "walking_condition_dropped",
    "layer_a_value_dropped",
    "layer_a_value_added",
    "layer_a_value_unit_swapped",
    # Meaning inversion / wrong language pair.
    "negation_flip",
    "direction_mismatch",
    # Not a translation at all: the source handed back, or the source's script
    # handed back under the other language's flag.
    "source_echo",
    "korean_passthrough",
    # Machinery leaking into user-visible text, and degenerate generation.
    "placeholder",
    "arrow_residue",
    "repetition_loop",
    # Currency has an unambiguous symbol/lexeme boundary and remains hard.
    # Clock/rank morphology is probationary instead; see the declaration above.
    "invented_currency",
    # en-ko / ko-en output in a third script (Thai, Cyrillic, ...).
    "wrong_script",
})

# The UI treats this exact final as "translation unavailable" (rendered muted),
# used only when the ladder produced nothing usable for en-ko — never raw English.
UNTRANSLATED_SENTINEL = "…"

# Korean 죄송/미안/송구 is the SOURCE apologising: its faithful English is "I'm sorry".
_APOLOGY_MARKERS = ("sorry", "apolog", "my bad", "excuse me", "죄송", "미안", "송구")

# English interrogative detection. Conversational questions routinely lose their
# trailing "?" in ASR ("you know what I think", "right", "if you…"), and their
# natural Korean ends in -까요/-나요/-세요. Those endings must NOT be treated as a
# statement->question inversion, or the correct translation is discarded and the
# raw English is shown instead (measured live bug: questionification over-fired).
_EN_INTERROGATIVE_LEAD = re.compile(
    r"^\s*(what|when|where|who|whom|whose|why|which|how|do|does|did|is|are|am|was|were|"
    r"can|could|would|will|shall|should|may|might|have|has|had|"
    r"isn't|aren't|wasn't|weren't|don't|doesn't|didn't|can't|couldn't|wouldn't|won't|"
    r"haven't|hasn't|hadn't|ain't)\b",
    re.IGNORECASE,
)
_EN_TAG_QUESTION = re.compile(
    r"\b(right|okay|ok|correct|yeah|huh|you know|isn't it|aren't they)\s*[?.]?\s*$",
    re.IGNORECASE,
)


def _looks_interrogative_en(text: str) -> bool:
    """Best-effort: does this English source read as a question even if ASR
    dropped the trailing '?' Used to exempt -까요/? Korean output from the
    questionification validator."""
    t = (text or "").strip()
    if not t:
        return False
    # A "?" anywhere is the speaker's own question mark: a mid-text tag
    # question ("...earlier, okay? I don't like...") is still a question.
    if "?" in t or "？" in t:
        return True
    if _EN_INTERROGATIVE_LEAD.match(t):
        return True
    if _EN_TAG_QUESTION.search(t):
        return True
    low = t.lower()
    return (
        low.startswith("you know")
        or low.startswith("what if")
        or "what i think" in low
        or "you think" in low
    )


def has_min_hangul(text: str, floor: float = 0.35) -> bool:
    """True when `text` is substantively Korean (mirrors the low_hangul_ratio
    validator). Used to refuse surfacing raw Latin/English as an en-ko final."""
    out = (text or "").strip()
    hangul = len(_HANGUL_RE.findall(out))
    letters = sum(1 for ch in out if ch.isalpha())
    if letters < 6:
        return hangul > 0
    return hangul / max(letters, 1) >= floor


def has_min_latin(text: str, floor: float = 0.5) -> bool:
    """Symmetric to has_min_hangul for ko-en: True when `text` is substantively
    English (mostly Latin letters). Used by V8 to refuse surfacing raw Korean
    source as a ko-en 'translation' (2026-07-13 utt_67/94/229/239, where MT
    failure passed raw Korean through under the English flag)."""
    out = (text or "").strip()
    if not out:
        return False
    hangul = len(_HANGUL_RE.findall(out))
    latin = sum(1 for ch in out if ("a" <= ch.lower() <= "z"))
    letters = latin + hangul
    if letters < 4:
        return latin > 0 and hangul == 0
    return latin / max(letters, 1) >= floor


def _capitalize_first(text: str) -> str:
    """Capitalize the first alphabetic character — guarantees the ko-en
    sentence-start capitalization rule deterministically (qwen3:8b honors the
    prompt rule only most of the time). No-op when the output already starts
    capitalized or with a number/abbreviation (e.g. PPAP, Cpk)."""
    for i, ch in enumerate(text):
        if ch.isalpha():
            return text[:i] + ch.upper() + text[i + 1:] if ch.islower() else text
        if not ch.isspace() and ch not in "\"'([{":
            return text  # starts with a digit/symbol token -> leave as-is
    return text


def _has_repetition_loop(text: str) -> bool:
    """True when the output degenerates into a repeated phrase/clause loop —
    the qwen3 failure mode observed in real sessions (long repetition/helper
    prose, one instance reaching 19.7s). Two cheap, independent checks:
    (a) clause-level: 3 consecutive near-duplicate clauses (split on
        sentence-ish punctuation), and (b) token-level: the same word
        repeated 4+ times in a row. Neither needs the source text, so this
        is safe to run on any candidate, streamed or not."""
    t = (text or "").strip()
    if len(t) < 12:
        return False
    clauses = [c.strip() for c in re.split(r"[.!?。\n]+", t) if c.strip()]
    norm = [re.sub(r"\s+", "", c).lower() for c in clauses]
    for i in range(len(norm) - 2):
        if norm[i] and norm[i] == norm[i + 1] == norm[i + 2]:
            return True
    words = t.split()
    run = 1
    for i in range(1, len(words)):
        if words[i].lower() == words[i - 1].lower():
            run += 1
            if run >= 4:
                return True
        else:
            run = 1
    return False


# P0-6 (Jul 21 FOLLOW-UP audit): deterministic safety validators for the failure
# classes the prior set still let through (verified against the July 21 session).
# Leftover placeholder/format delimiters that must NEVER reach the user: the term
# engine wraps protected spans in << >> / ⟨ ⟩ / [[ ]] before translation and
# restores them after — a bare/empty pair means the protect->restore round-trip
# broke (observed row 69: a user-visible "<< >>").
_BRACKET_RESIDUE_RE = re.compile(r"<<|>>|⟨|⟩|《|》|\[\[|\]\]|〈|〉")
# A standalone/trailing arrow the model appends when it echoes the source
# ("<source> -> ", observed row 317). Guarded to word boundaries so a legit
# "->" inside code/text isn't caught (rare in meeting speech either way).
_ARROW_RESIDUE_RE = re.compile(r"(?:^|\s)(?:->|→|=>|⟶)(?:\s|$)")
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*(?:[kK](?![A-Za-z]))?")
_BARE_NEGATIVE_RE = re.compile(
    r"(?:^\s*|\b(?:is|was)\s+|=\s*|[은는]\s*)"
    r"(?:[-−]|(?:negative|minus|마이너스)\s+)"
    r"(?P<value>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?=\s*(?:(?:입니다|이에요|예요)?\s*(?:[.,](?!\d)|[;!?。！？]|$)"
    r"|(?:이고|이며)(?=\s)"
    # Require a following clause so "minus 5 and a half" stays out of scope.
    r"|and\s+(?:the\s+[a-z]+(?:\s+[a-z]+){0,2}|it|that)\s+(?:is|was)\b))",
    re.IGNORECASE,
)
# Unambiguous technical units that follow a number ("3 bar", "35 Nm", "24 V").
# Curated to exclude bare single letters / common words so "3 people" or "3 m"
# never trip it. Used to flag a UNIT SUBSTITUTION ("3 bar" -> "3 watts", the
# audit's cited pressure/power confusion) — a source unit that vanished from the
# output. Advisory only (units are sometimes transliterated in Korean).
_KNOWN_UNITS = frozenset({
    "bar", "mbar", "psi", "kpa", "mpa", "pa", "nm", "rpm", "hz", "khz", "mhz",
    "v", "kv", "mv", "ma", "w", "kw", "mw", "ohm", "mm", "cm", "km", "µm", "um", "kg",
    "mg", "µg", "ug", "ml", "°c", "°f", "celsius", "fahrenheit", "volt", "volts",
    "l/min", "ml/min", "cc/min",
    "amp", "amps", "watt", "watts", "torque", "rpm",
})
_UNIT_AFTER_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?\s*(°?[A-Za-zµΩ]{1,8})")
_KO_UNIT_AFTER_NUM_RE = re.compile(
    r"\d+(?:[.,]\d+)?\s*(뉴턴미터|밀리미터|센티미터|뉴턴|파스칼|바)"
)
_KO_PHYSICAL_UNITS = {
    "뉴턴미터": "nm", "밀리미터": "mm", "센티미터": "cm",
    "뉴턴": "n", "파스칼": "pa", "바": "bar",
}
# Bounded English/Korean polarity constructions used by the final-output safety
# contract. This is intentionally not advertised as arbitrary semantic scope
# analysis. It recognizes explicit operators whose count must survive
# translation, while excluding common surface strings that are not polarity:
# English "No. 4"/"not only", Korean 안전/제안/방안/동안, 아니면 and
# 뿐만 아니라. Counting (rather than a boolean substring check) catches the
# observed nested-negation collapse:
#   "I didn't say we didn't inspect" -> "We didn't inspect."
_EN_NEG_RE = re.compile(
    r"\b(no|not|never|without|cannot|nor|neither|none|nothing|nowhere|"
    r"prohibit(?:ed|s|ing)?|forbid(?:den|s|ding)?|disallow(?:ed|s|ing)?|"
    r"unable|unavailable|impossible|nobody|nonexistent|free\s+of\s+defects?|(?:has|have|had)\s+yet\s+to|"
    r"fail(?:s|ed|ing)?\s+to|failure\s+to|"
    r"(?:hardly|barely|scarcely)\s+(?:any|a\s+single))\b|n[''’]t\b",
    re.IGNORECASE,
)
_EN_NUMBER_LABEL_RE = re.compile(r"\bno\.\s*(?=[A-Za-z0-9])", re.IGNORECASE)
_EN_NOT_ONLY_RE = re.compile(r"\bnot\s+only\b", re.IGNORECASE)
_EN_NEITHER_NOR_RE = re.compile(r"\bneither\b(?:(?![.!?;]).)*?\bnor\b", re.IGNORECASE)
# Optional pending-state construction; keep off until translation comparison.
_EN_BE_YET_TO_RE = re.compile(r"\b(?:am|is|are|was|were)\s+yet\s+to\b", re.IGNORECASE)
_BOUND_QUANTITY = r"(?P<value>[-+]?\d+(?:\.\d+)?)\s*(?P<unit>kPa|mm|bar|Nm|°C|sccm)"
_EN_NUMERIC_BOUND_RE = re.compile(
    rf"\bno\s+(?P<bound>more|less)\s+than\s+{_BOUND_QUANTITY}(?![A-Za-z])",
    re.IGNORECASE,
)
_KO_NUMERIC_BOUND_RE = re.compile(
    rf"{_BOUND_QUANTITY}\s*(?P<bound>이하|이상)"
    r"(?:으로|입니다|이어야|여야|이면|를|을|로|은|는|이|가)?(?![가-힣])",
    re.IGNORECASE,
)

_KO_ADDITIVE_RE = re.compile(r"뿐\s*만?\s*아니라")
# "A 아니면 B" is the conjunction "A or B" and states no polarity. "X가 아니면"
# is the copula's conditional, "if it is not X", which a faithful English
# renders with a real "not". After the subject particle 이/가 the surface does
# not settle which one it is (a noun may itself end in 이/가), so that case is
# AMBIGUOUS -- it widens the upper bound by one, never the lower -- instead of
# being erased, which blanked "If it isn't one or two children, I knew ...".
_KO_ALTERNATIVE_RE = re.compile(r"(?<![이가])(?<![이가]\s)아니면")
_KO_COPULAR_IF_NOT_RE = re.compile(r"(?:(?<=[이가])|(?<=[이가]\s))아니면")
# 2026-08-06 audit (E-6): "X밖에 안 되다" / "X밖에 없다" is the fixed Korean
# idiom for "only X". The 안/못/없 is grammatically obligatory and semantically
# empty -- the sentence asserts a quantity, it does not deny anything -- so its
# faithful English ("it only reached 1.21") may carry no polarity operator at
# all and the count comparison reported negation_flip on a correct translation.
# Measured on eval/adversarial nu02, a Cpk case: the false flip forced a retry
# that exhausted the MT budget and returned NOTHING for a capability-index
# sentence.
#
# `(?<!\s)` is load-bearing, and was added after an adversarial review found the
# hole its absence left. 밖에 is TWO different things: the particle "only",
# written attached to the preceding word (1.21밖에, 그것밖에), and the noun 밖
# ("outside") plus the particle 에, written after a space (규격 밖에, 공장 밖에).
# Without the guard, "이 장비는 공장 밖에 못 나갑니다" ("this equipment cannot
# leave the factory") had its negation erased and the fully inverted "this
# equipment can go outside the factory" was accepted -- the exact
# manufacturing-instruction inversion this validator exists to stop.
_KO_ONLY_IDIOM_RE = re.compile(r"(?<!\s)(?<!^)밖에\s*(?:안|못|없)")


def _ko_only_idiom_count(text: str) -> int:
    """How many "only" idioms this Korean text uses.

    Their English is legitimately either polarity -- "it only reached 1.21" and
    "it did not reach 1.21" are both faithful, as are "that is the only way" and
    "there is no other way" -- so each one licenses the counts to differ by
    exactly one. That is a bounded allowance, not a suspended check: any
    difference beyond the number of idioms present is still a flip.
    """
    return len(_KO_ONLY_IDIOM_RE.findall(text or ""))
_KO_STANDALONE_NEG_RE = re.compile(r"(?<![가-힣])(안|못)(?![가-힣])")
# ---------------------------------------------------------------------------
# THREE-VALUED KOREAN POLARITY EVIDENCE -- read this before changing it.
# ---------------------------------------------------------------------------
# ASR routinely removes the orthographic space after a short 안 ("안걸려요",
# "안됩니다"), so attached 안/못 has to be read as polarity. But an attached
# 안/못 is also the first syllable of ordinary words -- 안전 (safety), 안내
# (guidance), 안보 (security), 안나 (a given name), 못 (a nail) -- and
# negation_flip is a HARD failure that destroys a correct translation.
#
# FIVE PRIOR ITERATIONS, AND THE ONE PREMISE THEY ALL SHARED.
#   * ab62492 (the baseline, and the last measured-clean one). 안/못 + a stem in
#     a productive-verb ALLOWLIST is negation; anything else is not. Measured:
#     catch 99.0%, false flip 1.20%. Every one of the false flips was a surface
#     where a NOUN OR NAME shares a prefix with an allowlisted verb stem --
#     안보/안나 in-lexicon, 안해 out-of-lexicon. Nothing else false-flipped.
#   * iteration 1 and iteration 2 tried to fix that collision by enumerating the
#     verb CONJUGATIONS after 보/나. Korean inflection is an OPEN class, so
#     안보였어요 / 안나갔습니다 / 안나눴어요 fell out of the list, and because an
#     unlisted surface still received a HARD verdict, a CORRECT translation of a
#     genuinely negated sentence drew a false negation_flip.
#   * iteration 3 inverted the default: abstain on ALL attached 안/못. Ordinary
#     nouns then landed in the ambiguous bucket, and an ambiguous token buys ±1
#     of interval slack, so ONE 안전 anywhere in a line disabled negation_flip
#     for the whole line. Measured on a 320-pair plant corpus: invented negation
#     100% -> 0%, dropped negation 100% -> 0%. "안전 밸브를 여십시오." rendered
#     "Do not open the safety valve." was ACCEPTED.
#   * iterations 4 and 5 kept that inverted default and tried to buy the recall
#     back with a list of "certain non-negation" NOUN bodies, grown 23 -> 186.
#     On the 186 enumerated bodies it measured 100.0% catch / 0 false flips. On
#     65 machine-verified OUT-of-lexicon nouns it measured 16.7% catch against
#     the baseline's 98.7% -- 640 lost catches, every one of them an inverted
#     safety instruction such as "안지름 공차는 맞습니다. 밸브를 여십시오." ->
#     "The inner diameter tolerance is fine. Do not open the valve." Combined:
#     78.4% catch / 0.40% false flip, i.e. 20.6 points of recall traded for 0.8
#     of precision on the safety-critical class.
#
# The premise all five shared is that one side of the question is a CLOSED set
# that can be written down. It is not, in either direction. Iterations 1-2
# enumerated an open class of verb conjugations. Iterations 4-5 enumerated an
# open class of nouns and called it closed -- but 안- is a PRODUCTIVE native
# prefix meaning "inner" (안지름 inner diameter, 안치수 inside dimension, 안둘레,
# 안너비, 안뚜껑, 안커버; shop Korean coins more on demand), and 안 is a common
# SURNAME, so every 안 + given-name is a noun too. Same failure, opposite
# direction.
#
# ITERATION 6 -- THE DEFAULT IS INVERTED BACK, AND NO NOUN LIST IS CONSULTED.
# The rule no longer asks whether a surface is a noun. It asks only whether the
# syllable after 안/못 is in the productive-verb allowlist:
#
#   CERTAIN NEGATION     -- 안/못 + an allowlisted productive verb stem, a
#                           standalone 안/못, 않/없/아니/아닙, 지 마, 금지/불가.
#   AMBIGUOUS            -- ONLY the handful of surfaces where a real noun or
#                           name genuinely COLLIDES with that allowlist:
#                           안보 (security / 안 보이다·보내다·보다), 안나 (a given
#                           name / 안 나오다·나가다·나누다·나서다) and 안해 (the
#                           dialectal noun for "wife" / 안 하다). Widens the
#                           upper bound only, so the validator abstains.
#   CERTAIN NON-NEGATION -- the DEFAULT for everything else, exactly as ab62492
#                           behaved. 안지름, 안치수, 안녕, 안전, 안철수, 안산,
#                           못뽑이 and every noun nobody has ever listed land
#                           here for free, because no list is asked about them.
#
# WHY THIS ENDS THE CYCLE. The open-class problem disappears because no list of
# NOUNS is consulted at all. The only enumeration left is the productive-verb
# allowlist, which was already there at ab62492 and whose incompleteness is a
# known, bounded, BASELINE-LEVEL risk (a glued 안 + unlisted stem reads as no
# negation and a genuinely dropped negation there is missed -- declared in
# `KO_UNLISTED_STEM_MISSES`, not silently absorbed). The ambiguity bucket is
# defined by COLLISION with that allowlist rather than by ABSENCE from a
# vocabulary, which is why it is three surfaces instead of an open set.
#
# HOW THE COLLIDING SET WAS DERIVED, AND HOW TO EXTEND IT.
# For each stem S in the certain-negation allowlists, ask one question: is 안+S
# (or 못+S) also the prefix of a real Korean noun or name? Walking the whole
# allowlist gives exactly three:
#   * 보  -> 안보 (安保, security), and 안보- heads a productive compound family
#           (안보리, 안보정책, 안보담당).
#   * 나  -> 안나 (Anna), a common given name, and 안 is also a surname.
#   * 해  -> 안해, the dialectal/older noun for "wife" (= 아내).
# Everything else in the allowlist fails the question: 안걸/안하/안했/안되/안오/
# 안쓰/안먹/안받/안찾/안열/안닫/안끝/안맞/안있/안읽/안넣/안빼/안봤/안움직/안작동/
# 안들어/안시작/안제출/안검사/안도착/안통과 and the whole 못 side (못하/못가/못보/
# 못받/못찾/못열/못쓰/못먹 ...) are not noun or name prefixes. 안가 (安家, "safe
# house") was considered and REJECTED: it is a rare spy-fiction word while
# "안가는"/"안가요" are everyday negations of 가다, so admitting it would trade a
# large amount of real recall for a surface a plant meeting never says. A future
# addition must clear the same bar -- a real, plant-plausible noun, not a word
# that merely exists in a dictionary.
#
# THE FAILURE MODE OF EACH REMAINING LIST.
#   * a missing VERB stem            -> the surface reads as NO negation, which
#                                       is exactly ab62492. A dropped negation
#                                       there is a MISS, never a false failure.
#   * a missing COLLIDING body       -> that surface behaves like ab62492 too:
#                                       certain on the stem, so its noun reading
#                                       can draw a false flip. Bounded by the
#                                       baseline's own 1.20%.
#   * a missing colliding CONJUGATION-> the surface falls to AMBIGUOUS, i.e. to
#                                       abstention, never to a verdict.
# No list here can produce a false HARD failure on a surface ab62492 handled
# correctly, which is the property iterations 1-2 lacked, and none of them can
# silence polarity on an unlisted ordinary noun, which is the property
# iterations 3-5 lacked.
#
# negation_flip fires only when the two sides' polarity INTERVALS are disjoint.
# That is already a scoped, budgeted abstention rather than a global one: an
# ambiguous token buys exactly ±1 of slack, so a disagreement LARGER than the
# ambiguity present (EN states 2 negations, KO can state at most 1) still fires.
# Do not "simplify" it into a boolean has-negation comparison.
#
# The productive-verb allowlist, minus the three colliding surfaces, which are
# claimed by the colliding patterns below instead. 보/나/해 are absent here on
# purpose; 봤/했/합/할/한 stay, because 안봤/안했/안합/안할/안한 are not noun or
# name prefixes.
# 2026-08-14 (iteration 6): stems added below are ones with no colliding
# 안-initial noun, verified individually. The stems deliberately NOT added are
# the instructive half -- 내 collides with 안내(guidance), 정 with 안정
# (stability), 이 with 안이/안익*, 산 with 안산(the city), 전 with 안전(safety).
# Those five are the reason no allowlist can be completed: each would turn an
# extremely common noun into a phantom negation, which is the harm iterations
# 1 and 2 shipped. A glued negation on one of those stems is therefore counted
# as zero, exactly as at ab62492, and is a known residual recorded in
# LAYER_B_COVERAGE rather than papered over.
_KO_ATTACHED_AN_RE = re.compile(
    r"(?<![가-힣])안(?=(?:걸|하|했|합|할|한|되|돼|됐|됩|가|갑|갔|오|옵|왔|온|"
    r"쓰|썼|먹|봤|받|찾|열|닫|시작|제출|검사|끝|맞|있|읽|움직|작동|들어|"
    r"넣|빼|도착|통과|좋|멈|달았|달아|창피|"
    # ASR writes 안 glued to the verb: 안거친 / 안된 / 안바른. None begins a
    # 안-initial noun (안거 "summer retreat" is not a meeting word).
    r"거치|거쳐|거쳤|거칩|거칠|거친|된|바른|바르|발라))"
)
# 2026-08-02 (found by the S0.005 coverage manifest): "아니" never appears in
# the FORMAL copula negation, because 아니 + ㅂ니다 contracts to 아닙니다 --
# 아닙 is one syllable block. So 아니다/아니에요/아니요 were counted and
# 아닙니다 was not, i.e. the register a manufacturing meeting actually speaks
# in was the one Layer B missed. 아닙 has no non-negative reading to guard
# against, unlike 아니면 ("or else"), which keeps its exclusion.
_KO_NEG_STEM_RE = re.compile(r"않|없(?!애)|아니(?!면)|아닙|아닐|아닌(?=데|가|지|듯|\b)|미달")
# The 못 side has no collisions at all: no Korean noun or name begins 못 + one
# of these stems (못자국/못질/못뽑이/못망치 continue with 자/질/뽑/망, none of
# which is a stem here), so the 못 allowlist is unchanged from ab62492.
_KO_ATTACHED_MOT_RE = re.compile(
    r"(?<![가-힣])못(?=(?:하|했|합|해|할|한|됩|되|됐|가|갑|오|옵|쓰|먹|보|받|찾|"
    r"열|닫|시작|제출|검사|만들|만듭|멈|끝|맞|움직))"
)
# ---------------------------------------------------------------------------
# THE THREE COLLIDING SURFACES.
# ---------------------------------------------------------------------------
# 안보 and 안나 get a CERTAIN NEGATION reading only on an explicitly listed
# conjugation of 보이다/보내다/보다 and 나가다/나오다/나누다/나서다. An unlisted
# continuation is NOT read as a noun -- it falls through to AMBIGUOUS -- so this
# list being incomplete costs abstention, not a false verdict. 이 alone is
# deliberately absent (안보이사회 = UN Security Council); only the verb-ending
# forms 이네/이는/이던/이지/이겠/이시 are claimed. 가/와 alone are deliberately
# absent from the 나 branch, because "안나가 참석합니다" / "안나와 김 과장" are
# the name plus a particle.
_KO_ATTACHED_AN_COLLIDING_RE = re.compile(
    r"(?<![가-힣])안(?="
    r"보(?:였|여|았|아|인다|인데|입니|입디|일까|일지|이네|이는|이던|이지|이겠|"
    r"이시|냈|냅|낼|내는|내지|냄)"
    r"|나(?:갔|갑|갈|가요|가서|가면|가지|왔|와요|와서|옵|오네|오지|오면|올|"
    r"눴|눠|눕|누고|섰|서지)"
    r")"
)
# 안해 is the reverse shape and needs the reverse rule. 하다's 해-form is one of
# the most frequent negations a meeting speaks ("안해요", "안해도 됩니다",
# "안해서 문제입니다"), so the verb reading is the one that must stay CERTAIN,
# and the noun reading of 안해 ("wife") is the narrow exception. Two conditions
# have to hold together for the verb reading:
#
#   * SOMETHING must follow. A verb needs an ending; 안해 standing alone at a
#     word boundary ("안해 검사", "안해 주세요") is exactly where the noun and the
#     bare 해-form are both live, so a bare 안해 is AMBIGUOUS. Making it certain
#     instead cost 48 false flips in the 7,392-pair differential -- the only
#     false flips iteration 6 had -- and buying them back costs nothing worse
#     than an abstention on a casual "밥을 안해."
#   * ...and what follows must not be a word-final case particle. None of the
#     admitted particles is a conjugation of 하다 (해가/해는/해를/해의/해와/해에게
#     are not verb endings), so the noun reading is the only one there.
#
# Enumerating this particle set is safe in a way enumerating conjugations was
# not: a particle MISSING from it costs a baseline-level false flip on a word a
# plant meeting does not say, and a particle wrongly ADDED costs an abstention.
_KO_AN_HAE_NOUN_PARTICLE = r"가|는|를|의|와|씨|님|에게|한테"
_KO_ATTACHED_AN_HAE_RE = re.compile(
    r"(?<![가-힣])안해(?=[가-힣])"
    r"(?!(?:" + _KO_AN_HAE_NOUN_PARTICLE + r")(?![가-힣]))"
)
# Case particles. A Korean token that ENDS in one of these is a noun phrase; a
# conjugated verb ends in a verb ending instead. That is the whole
# discriminator, and it is the ONLY place a particle list is still consulted --
# for the two colliding bodies, never for the open class of ordinary nouns:
#
#     안보정책이 / 안보를 / 안나 씨 / 안나가        -> noun phrase, no polarity
#     안보는 / 안보리 / 안나 오고                   -> not settled, abstain
#
# 는 is excluded on purpose: it is also the verb adnominal, and "지금은 안보는
# 게 낫습니다" is 안 보는. 와/과 are excluded for the same reason ("데이터가
# 안나와" is 안 나와). 이나/라도 are excluded too: "안보이나" is 안 보이나.
# 히 rides along as the adverbializer; it is not a case particle, but it
# terminates a noun-derived word the same way one does.
_KO_NOUN_PARTICLES = (
    "에서는", "에서도", "에게는", "으로는", "까지는", "부터는", "에는", "에도",
    "으로", "에서", "에게", "한테", "부터", "까지", "이", "가", "은", "을",
    "를", "의", "에", "도", "만", "로", "씨", "님", "히",
)
_KO_COLLIDING_NOUN_BODIES = ("안보", "안나")
# Found in the 3,863-line real transcript differential, not by inspection: ASR
# wrote 안 나오고 as "안나 오고", which the word-boundary rule alone would have
# read as the name 안나 followed by a separate word. So the noun reading of
# these two is vetoed when the NEXT word begins a conjugation of
# 나오다/나가다/나누다/나서다/보이다/보내다/보다 -- the same closed collision set
# that admitted them. A veto drops the surface to AMBIGUOUS, i.e. to abstention.
_KO_COLLIDING_VERB_CONTINUATION = (
    r"오|와|왔|가|갔|갑|갈|간|나|눠|눴|누|눕|서|섰|보|봐|봤|이|였|여|인|일|입|"
    r"내|냈|냅|낼"
)
_KO_COLLIDING_NOUN_RE = re.compile(
    r"(?<![가-힣])(?:" + "|".join(_KO_COLLIDING_NOUN_BODIES) + r")"
    r"(?:[가-힣]*?(?:" + "|".join(_KO_NOUN_PARTICLES) + r"))?"
    r"(?![가-힣])"
    r"(?!\s*(?:" + _KO_COLLIDING_VERB_CONTINUATION + r"))"
)
# The AMBIGUOUS bucket, and the whole of it. It is not "every attached 안/못"
# (iterations 3-5, which silenced polarity on every unlisted noun) and it is not
# "nothing" (ab62492, which false-flipped the noun readings). It is exactly the
# colliding surfaces, and a match survives only where neither the CERTAIN
# patterns nor the colliding noun-phrase pattern has already settled it.
_KO_COLLIDING_BODIES = ("안보", "안나", "안해")
_KO_AMBIGUOUS_ATTACHED_NEG_RE = re.compile(
    r"(?<![가-힣])(?:" + "|".join(_KO_COLLIDING_BODIES) + r")"
)
# 말다 contracts to 맙 before -ㅂ시다/-ㅂ니다 ("논의하지 맙시다"), exactly the
# way 아니 contracts to 아닙 -- the same one-syllable-block trap the S0.005
# manifest found in 2026-08-02, in the same polite register a meeting speaks in.
# 말씀 ("words", honorific) begins with 말, so "인지 말씀해 주세요" ("tell me
# whether") must not read as 지 말다. The continuation after 마/말/맙 has to be
# a prohibitive ending. A noun + 마세요 ("걱정 마세요", "염려 마세요") is the
# same prohibitive without the 지 that verb stems take.
_KO_PROHIBITIVE_ENDING = (
    r"(?:마(?=세요|십시오|시오|시죠|시길|시고|시며|시면|시기|셔요|라|요|[\s.,!?]|$)"
    r"|말(?=고|아|라|자|게|도록|길|며|면|죠|지|기|것|았|아야|아요|아서|[\s.,!?]|$)"
    r"|맙(?=니다|시다|시오))"
)
_KO_PROHIBITIVE_RE = re.compile(
    r"지\s*" + _KO_PROHIBITIVE_ENDING
    + r"|(?<=[가-힣])\s+마(?=세요|십시오|시오|시죠|시고|셔요)"
)
_KO_LEXICAL_NEG_RE = re.compile(
    r"금지|불가능|불가(?:합니다|하다|한|함|입니다|로)?(?![가-힣])"
)


def _numbers_in(
    text: str, quantities: tuple[Quantity, ...], part_ids: tuple[PartId, ...],
) -> list[str]:
    """Numeric tokens, with exact quantity formatting equivalents."""
    for part in part_ids:
        span = part.span
        if "," in span.text:
            # Match the compact code's digits while keeping later fact offsets.
            text = text[:span.start] + part.value.ljust(span.end - span.start) + text[span.end:]
    # Raw digit tokens omit their sign. Spoken negative quantities need the
    # same magnitude equivalent; typed Layer A alignment still checks the sign.
    values = [q.value[1:] for q in quantities if q.value.startswith("-")]
    scaled_spans = []
    for match in re.finditer(rf"{_KO_SCALED_NUM}|{_EN_SCALED_NUM}", text or "", re.IGNORECASE):
        normalized = _number(match.group(0))
        if normalized is not None:
            values.append(normalized.lstrip("-"))
            scaled_spans.append(match.span())
    for match in _NUM_RE.finditer(text or ""):
        if any(start <= match.start() < end for start, end in scaled_spans):
            continue
        token = match.group(0)
        scaled = token.casefold().endswith("k")
        number = token[:-1] if scaled else token
        if not scaled:
            number = number.replace(",", "")
            # Normalize trailing decimal zeros only inside a recognized
            # quantity. Other digit strings can be part of identifiers.
            if (
                re.fullmatch(r"\d+\.\d+", number)
                and any(q.span.start <= match.start() and match.end() <= q.span.end
                        for q in quantities)
            ):
                number = number.rstrip("0").rstrip(".")
            values.append(number)
            continue
        try:
            value = Decimal(number.replace(",", "")) * 1000
        except InvalidOperation:
            values.append(number.replace(",", ""))
            continue
        values.append(format(value.normalize(), "f"))
    return values


def _bare_negative_values(text: str) -> Counter:
    """Recognize an explicit negative scalar alone or as a stated value."""
    return Counter(_number(match.group("value")) for match in _BARE_NEGATIVE_RE.finditer(text))


def _single_scalar_words() -> dict[str, int]:
    """Finite canonical Korean and English cardinals for standalone scalars."""
    english = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    tens = "twenty thirty forty fifty sixty seventy eighty ninety".split()
    sino = "영일이삼사오육칠팔구"
    native_ones = "하나 둘 셋 넷 다섯 여섯 일곱 여덟 아홉".split()
    native_tens = "열 스물 서른 마흔 쉰 예순 일흔 여든 아흔".split()
    values = {"공": 0}
    for number in range(1000):
        hundreds, rest = divmod(number, 100)
        decade, digit = divmod(rest, 10)
        en_rest = english[rest] if rest < 20 else tens[decade - 2] + (" " + english[digit] if digit else "")
        en = (english[hundreds] + " hundred" + (" " + en_rest if rest else "")) if hundreds else en_rest
        ko = ((sino[hundreds] if hundreds > 1 else "") + "백") if hundreds else ""
        if decade:
            ko += (sino[decade] if decade > 1 else "") + "십"
        ko += sino[digit] if digit else ""
        values[en] = values[ko or "영"] = number
        if 0 < number < 100:
            native = native_tens[decade - 1] if decade else ""
            native += native_ones[digit - 1] if digit else ""
            values[native] = number
    return values


_SINGLE_SCALAR_WORDS = _single_scalar_words()
_SINGLE_OFFSET_RE = re.compile(
    r"(?:the offset is (?P<en>.+)|오프셋[은는]\s*(?P<ko>.+?)(?:입니다|이에요|예요))",
    re.IGNORECASE,
)


def _single_scalar(text: str) -> tuple[str, Decimal] | None:
    """Parse only an entire bare scalar or exact offset statement, never a clause."""
    value = text.strip().removesuffix(".").strip()
    statement = _SINGLE_OFFSET_RE.fullmatch(value)
    kind = "offset" if statement else "bare"
    if statement:
        value = statement.group("en") or statement.group("ko")
    negative = False
    sign = re.match(r"(?:[-−]|(?:negative|minus|마이너스|음수)\s+)", value, re.IGNORECASE)
    if sign:
        negative = True
        value = value[sign.end():]
    if re.fullmatch(r"\d{1,3}(?:\.\d+)?", value):
        number = Decimal(value)
    else:
        cardinal = _SINGLE_SCALAR_WORDS.get(value.casefold().replace("-", " "))
        if cardinal is None:
            return None
        number = Decimal(cardinal)
    return kind, number.copy_negate() if negative else number


# 2026-07-26 (audit MT-03): small-number equivalence forms a correct English
# translation may legitimately use instead of the bare digit — month names
# ("7월" -> "July") and spelled cardinals/ordinals ("3차" -> "third"). Only
# used to widen the number_dropped check's acceptance, never to relax it for
# decimals or larger quantities (see validate_translation_output).
_MONTH_WORDS = {
    "january": "1", "february": "2", "march": "3", "april": "4", "may": "5",
    "june": "6", "july": "7", "august": "8", "september": "9",
    "october": "10", "november": "11", "december": "12",
}
_SPELLED_NUMBER_WORDS = {
    "zero": "0",
    "one": "1", "first": "1", "two": "2", "second": "2", "three": "3", "third": "3",
    "four": "4", "fourth": "4", "five": "5", "fifth": "5", "six": "6", "sixth": "6",
    "seven": "7", "seventh": "7", "eight": "8", "eighth": "8", "nine": "9", "ninth": "9",
    "ten": "10", "tenth": "10", "eleven": "11", "eleventh": "11",
    "twelve": "12", "twelfth": "12", "thirteen": "13", "thirteenth": "13",
    "fourteen": "14", "fourteenth": "14", "fifteen": "15", "fifteenth": "15",
    "sixteen": "16", "sixteenth": "16", "seventeen": "17", "seventeenth": "17",
    "eighteen": "18", "eighteenth": "18", "nineteen": "19", "nineteenth": "19",
    "twenty": "20", "twentieth": "20",
}
_NUMBER_WORD_RE = re.compile(
    r"\b(" + "|".join(sorted(set(_MONTH_WORDS) | set(_SPELLED_NUMBER_WORDS), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_KO_SHORT_YEAR_RE = re.compile(r"(?<!\d)(?P<year>\d{2})\s*년(?!대)")


def _ko_short_years_in(text: str) -> dict[str, str]:
    """Map Korean two-digit calendar-year surfaces onto their 20xx form.

    The 년 suffix is load-bearing: an unrelated bare 24 must never license a
    changed 2024. Decade forms (24년대) are a different fact and stay excluded.
    """
    return {
        match.group("year"): f"20{match.group('year')}"
        for match in _KO_SHORT_YEAR_RE.finditer(text or "")
    }


def _number_words_in(text: str) -> set[str]:
    """Digit-string equivalents of spelled English numbers and month names."""
    out = set()
    for m in _NUMBER_WORD_RE.findall(text or ""):
        low = m.lower()
        out.add(_MONTH_WORDS.get(low) or _SPELLED_NUMBER_WORDS.get(low))
    for match in re.finditer(rf"\b(?:{_EN_NUMBER_RUN})\b", text or "", re.IGNORECASE):
        value = _english_number_run_value(match.group(0))
        if value is not None:
            out.add(value)
    return out


# --- Value-level numeric reconciliation -------------------------------------
#
# Layer A aligns typed facts (value + unit). It cannot see a number the speaker
# wrote as a WORD -- "two", "열세", "세 달" -- nor a count whose Korean counter
# (개, 명, 대) is a noun in English ("50개" / "50 samples"), nor a unit written
# once and implied afterwards ("85 N ... 60 max" / "최대 60 N"). A correct
# translation of any of these left a fact on one side with no twin and the
# whole sentence was blanked. The numbers are the same; only their spelling
# differs.
#
# This pass runs on the residue Layer A could not align and asks one question
# of each leftover fact: is the SAME VALUE, with a COMPATIBLE unit class, stated
# on the other side in any spelling (digits, thousands separators, English
# number words, native or Sino-Korean numerals, ordinals)? It only ever removes
# a leftover. A changed value, a changed time unit (hours -> minutes), a changed
# physical unit and a number with no counterpart all stay leftovers.
_KO_NUMERAL_ONES = {
    "하나": 1, "한": 1, "둘": 2, "두": 2, "셋": 3, "세": 3, "넷": 4, "네": 4,
    "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9,
}
_KO_NUMERAL_TENS = {
    "열": 10, "스물": 20, "스무": 20, "서른": 30, "마흔": 40, "쉰": 50,
    "예순": 60, "일흔": 70, "여든": 80, "아흔": 90,
}
_KO_ORDINAL_WORD_VALUES = {
    "첫": 1, "둘": 2, "셋": 3, "넷": 4, "다섯": 5, "여섯": 6, "일곱": 7,
    "여덟": 8, "아홉": 9, "열": 10,
}
_KO_COUNTER_CLASS = {
    "시간": "hour", "초": "second", "날": "day", "일": "day",
    "주일": "week", "주": "week", "개월": "month", "달": "month",
    "년": "year", "해": "year", "월": "monthname",
    "개": "count", "명": "count", "대": "count", "번": "count", "회": "count",
    "건": "count", "곳": "count", "장": "count", "권": "count", "가지": "count",
    "사람": "count", "마리": "count",
}
_KO_COUNTER_PATTERN = "|".join(sorted(_KO_COUNTER_CLASS, key=len, reverse=True))
_KO_PHYSICAL_COUNTER_PATTERN = (
    "뉴턴미터|밀리미터|센티미터|마이크로미터|킬로파스칼|메가파스칼|뉴턴|파스칼|바|"
    "킬로그램|밀리그램|그램|볼트|와트|리터|퍼센트|도"
)
# Multi-syllable counters end a word; a one-syllable counter is also the first
# syllable of ordinary words (개발, 명령, 대표, 회의, 주문), so it only counts
# when a particle or copula -- or nothing -- follows it.
_KO_LONG_COUNTERS = frozenset({"개월", "시간", "주일", "가지", "사람", "마리"})
_KO_COUNTER_FOLLOWER_RE = re.compile(
    r"(?:은|는|이|가|을|를|의|도|만|로|으로|씩|에|에서|부터|까지|마다|이고|이며|입니다|예요|"
    r"이에요|이죠|이네요|이야|이라|이다|이었|이면|이나|으로는)?(?![가-힣])"
)


def _counter_ends_word(text: str, counter: str | None, end: int) -> bool:
    if counter is None or counter in _KO_LONG_COUNTERS:
        return True
    return _KO_COUNTER_FOLLOWER_RE.match(text, end) is not None
# 석 달 / 넉 달 ("three / four months") are the only month counts whose numeral
# is not in the table above; they are scanned on their own so 석 and 넉 never
# join the general numeral words.
_KO_NATIVE_MONTH_WORDS = {"석": 3, "넉": 4}
_KO_NATIVE_MONTH_RE = re.compile(
    r"(?<![가-힣])(?P<word>" + "|".join(_KO_NATIVE_MONTH_WORDS) + r")\s?달"
)
_KO_NATIVE_NUMERAL_RE = re.compile(
    r"(?<![가-힣])(?:(?P<tens>" + "|".join(_KO_NUMERAL_TENS) + r")\s?"
    r"(?P<ones>" + "|".join(_KO_NUMERAL_ONES) + r")?"
    r"|(?P<single>" + "|".join(_KO_NUMERAL_ONES) + r"))"
    r"(?:\s*(?P<counter>" + _KO_COUNTER_PATTERN + r"))?"
)
_KO_SINO_DIGITS = {ch: i for i, ch in enumerate("영일이삼사오육칠팔구")}
_KO_SINO_NUMERAL_RE = re.compile(
    r"(?<![가-힣\d])(?P<word>[일이삼사오육칠팔구십백천]+)(?P<gap>\s?)"
    r"(?P<counter>개월|시간|개|명|대|회|번|주일|주|년|초)"
)
_KO_ORDINAL_RE = re.compile(
    r"(?<![가-힣])(?:(?P<word>첫|둘|셋|넷|다섯|여섯|일곱|여덟|아홉|열)째"
    r"|(?P<adnominal>첫|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s*번째)"
)
_EN_ORDINAL_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11,
    "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
    "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
    "twentieth": 20,
}
_EN_ORDINAL_RE = re.compile(r"\b(?:" + "|".join(_EN_ORDINAL_WORDS) + r")\b", re.IGNORECASE)
_EN_UNIT_CLASS = {
    "second": "second", "seconds": "second", "sec": "second", "secs": "second",
    "minute": "minute", "minutes": "minute", "min": "minute", "mins": "minute",
    "hour": "hour", "hours": "hour", "hr": "hour", "hrs": "hour",
    "day": "day", "days": "day", "week": "week", "weeks": "week",
    "month": "month", "months": "month", "year": "year", "years": "year",
}
# A number that names a place on the floor -- "line 2", "8호기", "3라인" -- is an
# identifier, not a count: it can never stand in for a missing quantity.
_IDENTIFIER_BEFORE_RE = re.compile(
    r"(?:\b(?:line|machine|station|cell|press|tool|cavity|step|section|room|bay|gate|"
    r"shift|rev(?:ision)?|version|page|no\.?|number|ref(?:erence)?|p/?n)|[#№]|"
    r"라인|호기|공정|스테이션|설비|기계|번호|품번|금형)\s*$",
    re.IGNORECASE,
)
_IDENTIFIER_AFTER_RE = re.compile(r"\s*(?:라인|호기|호(?![가-힣])|공정|스테이션|호선)")
_DIGIT_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?P<ordinal>(?:st|nd|rd|th)\b)?"
)
_EN_NUMBER_WORD_MENTION_RE = re.compile(rf"\b(?:{_EN_NUMBER_RUN})\b", re.IGNORECASE)
_EN_FOLLOWING_WORD_RE = re.compile(r"[\s-]*(?P<word>[A-Za-z°µΩ]+)")
_KO_FOLLOWING_RE = re.compile(
    r"\s*(?:(?P<counter>" + _KO_COUNTER_PATTERN + r")(?=" + _KO_COUNTER_FOLLOWER_RE.pattern + r")"
    r"|(?P<physical>" + _KO_PHYSICAL_COUNTER_PATTERN + r"))"
)
# Frequency adverbs state a count of one per period: "월 1회" is "monthly".
_EN_FREQUENCY_RE = re.compile(
    r"(?<!\w)(?:once|daily|weekly|monthly|quarterly|yearly|annual(?:ly)?|hourly)(?!\w)",
    re.IGNORECASE,
)
_KO_FREQUENCY_COUNT_RE = re.compile(r"(?<![\d.,])1\s*(?:회|번)(?![가-힣]*째)")
# English states one of a unit with an article ("an hour", "a week"), half of
# it with "half", a unit period with "per", and occurrences with once/twice/times.
_EN_ARTICLE_UNIT_RE = re.compile(
    r"\b(?:(?P<half>half(?:\s+of)?(?:\s+an?)?)|an?|per)[\s-]+(?P<unit>hour|day|week|month|year|minute)\b",
    re.IGNORECASE,
)
_EN_COUPLE_RE = re.compile(
    r"\ba\s+couple\s+of(?=\s+(?:hour|day|week|month|year|minute)s?\b)", re.IGNORECASE)
_EN_OCCURRENCE_WORDS = {"once": 1, "twice": 2, "thrice": 3}
# "once" is also a conjunction ("Once the part arrives"): count it only where it
# ends a clause or is followed by a frequency phrase.
_EN_OCCURRENCE_RE = re.compile(
    r"\b(?:twice|thrice|once(?=\s*(?:$|[.,;:!?)]"
    r"|(?:an?\s+(?:hour|day|week|month|year|minute|shift|quarter)|per|every|each|more|again|only|or)\b)))\b",
    re.IGNORECASE,
)


class _Mention(NamedTuple):
    """One number the text states: its value, unit class and position."""

    value: str
    unit_class: str | None
    is_ordinal: bool
    start: int
    end: int


def _sino_numeral_value(word: str) -> int | None:
    """Value of a Sino-Korean numeral up to 9,999 ("십이" -> 12), else None."""
    total = digit = 0
    seen_digit = False
    for ch in word:
        if ch in _KO_SINO_DIGITS and ch != "영":
            digit, seen_digit = _KO_SINO_DIGITS[ch], True
        elif ch in "십백천":
            total += (digit if seen_digit else 1) * {"십": 10, "백": 100, "천": 1000}[ch]
            digit, seen_digit = 0, False
        else:
            return None
    return total + digit if (total or seen_digit) else None


def _following_unit_class(text: str, end: int) -> str | None:
    """Unit class of the word right after a number: a time/count/physical class."""
    tail = text[end:end + 24]
    korean = _KO_FOLLOWING_RE.match(tail)
    if korean:
        return "physical" if korean["physical"] else _KO_COUNTER_CLASS[korean["counter"]]
    word = _EN_FOLLOWING_WORD_RE.match(tail)
    if not word:
        return None
    low = word["word"].casefold()
    if low in _EN_UNIT_CLASS:
        return _EN_UNIT_CLASS[low]
    if low in _KNOWN_UNITS or word["word"] in {"N", "Nm", "kPa", "MPa", "Pa", "A", "V", "W", "g"}:
        return "physical"
    return None


def _numeric_mentions(text: str) -> list[_Mention]:
    """Every number the text states, in any spelling, with its unit class."""
    text = text or ""
    mentions: list[_Mention] = []

    def add(value, unit_class, ordinal, span):
        mentions.append(_Mention(str(value), unit_class, ordinal, span[0], span[1]))

    for match in _DIGIT_MENTION_RE.finditer(text):
        value = _number(match["num"])
        if value is None:
            continue
        if (_IDENTIFIER_BEFORE_RE.search(text[max(0, match.start() - 16):match.start()])
                or _IDENTIFIER_AFTER_RE.match(text, match.end())):
            continue
        add(value, _following_unit_class(text, match.end()), bool(match["ordinal"]), match.span())
    for match in _EN_NUMBER_WORD_MENTION_RE.finditer(text):
        value = _english_number_run_value(match.group(0))
        if value is not None:
            add(value, _following_unit_class(text, match.end()), False, match.span())
    for match in _EN_ORDINAL_RE.finditer(text):
        add(_EN_ORDINAL_WORDS[match.group(0).casefold()], None, True, match.span())
    for match in _KO_NATIVE_NUMERAL_RE.finditer(text):
        tens, ones, single = match["tens"], match["ones"], match["single"]
        value = (_KO_NUMERAL_TENS[tens] + (_KO_NUMERAL_ONES[ones] if ones else 0)) if tens else _KO_NUMERAL_ONES[single]
        counter = match["counter"]
        if not _counter_ends_word(text, counter, match.end()):
            counter = None  # the "counter" was really the start of another word
        # 한/두/세/네/열/둘/셋/넷 are also ordinary particles and determiners;
        # without a counter only the unambiguous multi-syllable words count.
        word = tens or single
        if counter is None and (len(word) < 2 or (tens and not ones and word == "열")):
            continue
        add(value, _KO_COUNTER_CLASS[counter] if counter else None, False, match.span())
    for match in _KO_NATIVE_MONTH_RE.finditer(text):
        if _counter_ends_word(text, "달", match.end()):
            add(_KO_NATIVE_MONTH_WORDS[match["word"]], "month", False, match.span())
    for match in _KO_SINO_NUMERAL_RE.finditer(text):
        value = _sino_numeral_value(match["word"])
        if value is None or (len(match["word"]) == 1 and match["gap"]):
            continue
        if not _counter_ends_word(text, match["counter"], match.end()):
            continue
        add(value, _KO_COUNTER_CLASS[match["counter"]], False, match.span())
    for match in _KO_ORDINAL_RE.finditer(text):
        word = match["word"] or match["adnominal"]
        value = _KO_ORDINAL_WORD_VALUES.get(word) or {"두": 2, "세": 3, "네": 4}.get(word)
        if value:
            add(value, None, True, match.span())
    for match in re.finditer(r"(\d+)\s*(?:째|번째|차)(?![가-힣]*원)", text):
        add(_number(match.group(1)), None, True, match.span())
    for match in re.finditer("|".join(_KO_NATIVE_DAY_WORDS), text):
        add(_KO_NATIVE_DAY_WORDS[match.group(0)], "day", False, match.span())
    for match in _EN_ARTICLE_UNIT_RE.finditer(text):
        add("0.5" if match["half"] else "1", _EN_UNIT_CLASS[match["unit"].casefold()], False, match.span())
    for match in _EN_COUPLE_RE.finditer(text):
        add(2, _following_unit_class(text, match.end()), False, match.span())
    for match in _EN_OCCURRENCE_RE.finditer(text):
        add(_EN_OCCURRENCE_WORDS[match.group(0).casefold()], "count", False, match.span())
    return mentions


def _payload_unit_class(unit: str | None) -> str | None:
    """Class of a Layer A unit that is a count or a duration (else None)."""
    return {
        "s": "second", "min": "minute", "h": "hour", "일": "day", "주": "week",
        "month": "month", "개": "count", "명": "count", "대": "count", "회": "count",
    }.get(unit or "")


def _compatible_unit_class(payload_class: str, mention_class: str | None) -> bool:
    if payload_class == "count":
        # A bare number or any counter noun ("50 samples") is a count; a
        # duration or a physical unit is a different quantity.
        return mention_class in (None, "count")
    return mention_class == payload_class


def _take_mention(mentions: list[_Mention], value, accept) -> bool:
    for index, mention in enumerate(mentions):
        if mention.value == str(value) and accept(mention):
            del mentions[index]
            return True
    return False


def _elided_unit_holds(payload: dict, explicit: LayerAExtraction, bare: LayerAExtraction,
                       bare_mentions: list[_Mention], explicit_text: str = "") -> bool:
    """A unit stated once may govern a later bare number ("85 N ... 60 max").

    The bare side must show an earlier quantity in the same unit, and the side
    that repeats the unit must keep those two values in the same order. When it
    reverses them the unit has been re-attached to different numbers.
    """
    unit, value = payload["unit"], payload["value"]
    for mention in bare_mentions:
        if mention.value != value or mention.unit_class is not None or mention.is_ordinal:
            continue
        donors = [q for q in bare.quantities
                  if q.unit == unit and q.value != value and q.span.end <= mention.start]
        if not donors:
            continue
        donor = max(donors, key=lambda quantity: quantity.span.end)
        value_at = [q.span.start for q in explicit.quantities if q.unit == unit and q.value == value]
        donor_at = [q.span.start for q in explicit.quantities if q.unit == unit and q.value == donor.value]
        if not donor_at:
            # The side that repeats the unit may spell the donor in a form Layer
            # A does not extract as a quantity ("세 개월" for "three months").
            unit_class = _payload_unit_class(unit)
            donor_at = [m.start for m in _numeric_mentions(explicit_text)
                        if m.value == donor.value and m.unit_class == unit_class and not m.is_ordinal]
        if value_at and donor_at and min(donor_at) < min(value_at):
            bare_mentions.remove(mention)
            return True
    return False


def _component_identity(payload: dict, facts: LayerAExtraction, text: str) -> str | None:
    """The named component ("manifold", "valve", ...) this count is attached to."""
    for quantity in facts.quantities:
        if quantity.unit != payload["unit"] or quantity.value != payload["value"]:
            continue
        if quantity.language == "en":
            match = _EN_COMPONENT_COUNT_RE.fullmatch(quantity.span.text)
            if match:
                return _english_component_identity(match["noun"])
            continue
        for found in (_KO_COMPONENT_BEFORE_COUNT_RE.search(text, 0, quantity.span.start),
                      _KO_COMPONENT_AFTER_COUNT_RE.match(text, quantity.span.end)):
            if found:
                return _KO_COUNTED_COMPONENTS[" ".join(found["noun"].split())]
    return None


_PARTITIVE_BEFORE_RE = re.compile(r"(?:중(?:에서|에)?|out\s+of)\s*$", re.IGNORECASE)
_PARTITIVE_AFTER_RE = re.compile(r"\s*(?:중(?:에서|에)?(?![가-힣])|out\s+of\b)", re.IGNORECASE)


def _is_partitive_count(payload: dict, facts: LayerAExtraction, text: str) -> bool:
    """"2 out of 12" / "12개 중 2개": the subset is bound to its whole's noun."""
    return any(
        _PARTITIVE_BEFORE_RE.search(text[:quantity.span.start])
        or _PARTITIVE_AFTER_RE.match(text, quantity.span.end)
        for quantity in facts.quantities
        if quantity.unit == payload["unit"] and quantity.value == payload["value"]
    )


def _component_named_near(text: str, mention: _Mention, identity: str) -> bool:
    """Does the other side name the same component right next to the number?"""
    window = text[max(0, mention.start - 30):mention.end + 30]
    if any(name in window for name in _KO_COMPONENT_NAMES[identity]):
        return True
    return any(
        _english_component_identity(found.group(0)) == identity
        for found in re.finditer(_EN_COMPONENT_NOUN, window, re.IGNORECASE)
    )


# "한 개도 ... 않겠습니다" is "not a single one": its faithful English is "any"/
# "none", which carries no number. The negation itself is still counted by the
# polarity check, so this only excuses the vanished "1".
_KO_NOT_EVEN_ONE_RE = re.compile(r"(?:단\s*)?한\s*(?:개|명|건|대|곳|장)\s*도|하나도")
_EN_ANY_NONE_RE = re.compile(r"\b(?:any|anyone|anything|none|single|at\s+all)\b", re.IGNORECASE)
# 1차 (the first stage/round) is "initial" or "primary" in plant English.
_EN_INITIAL_RE = re.compile(r"\b(?:initial|primary|preliminary)\b", re.IGNORECASE)
_KO_FIRST_STAGE_RE = re.compile(r"(?<![\d.,])1\s*차(?![가-힣]*원)")


# English "16th century / 2nd floor / 3rd place" are Korean 16세기 / 2층 / 3등:
# the counter itself carries the ordinal, so the digits are written bare.
_KO_ORDINAL_COUNTER_RE = re.compile(
    r"\s*(?:세기|층|등|위|분기|학년|주년)"
    r"(?:에서는|에는|으로는|에서|으로|은|는|이|가|을|를|의|도|에|로|부터|까지|이다|입니다)?"
    r"(?![가-힣])"
)


def _leftover_has_counterpart(payload: dict, mentions: list[_Mention], explicit: LayerAExtraction,
                              bare: LayerAExtraction, explicit_text: str, other_text: str) -> bool:
    if payload["kind"] == "ordinal":
        return _take_mention(
            mentions, payload["value"],
            lambda m: m.is_ordinal or (
                _KO_ORDINAL_COUNTER_RE.match(other_text, m.end) is not None
                # "AB 1위" is a spaced part label, not "1st place": a letter
                # code right before the digits keeps the counter from counting.
                and re.search(r"[A-Za-z]\s*$", other_text[max(0, m.start - 4):m.start]) is None
            ),
        ) or (
            str(payload["value"]) == "1"
            and _KO_FIRST_STAGE_RE.search(explicit_text) is not None
            and _EN_INITIAL_RE.search(other_text) is not None
        )
    if payload["kind"] != "quantity":
        return False
    value, unit_class = payload["value"], _payload_unit_class(payload["unit"])
    if (unit_class == "count" and value == "1" and _KO_NOT_EVEN_ONE_RE.search(explicit_text)
            and _EN_ANY_NONE_RE.search(other_text)):
        return True
    if (unit_class == "count" and payload["unit"] == "회" and value == "1"
            and _EN_FREQUENCY_RE.search(other_text)):
        return True
    # With the opt-in noun-count parser on, Layer A itself binds each count to
    # its counted noun; a value-only match would undo that binding.
    noun_bound_counts = unit_class == "count" and (
        os.environ.get("MALBIT_MT_NOUN_COUNTS") == "1"
        or _is_partitive_count(payload, explicit, explicit_text)
    )
    component = _component_identity(payload, explicit, explicit_text) if unit_class == "count" else None

    def accept(mention: _Mention) -> bool:
        return (
            not mention.is_ordinal
            and _compatible_unit_class(unit_class, mention.unit_class)
            and (component is None or _component_named_near(other_text, mention, component))
        )

    if unit_class is not None and not noun_bound_counts and _take_mention(mentions, value, accept):
        return True
    return _elided_unit_holds(payload, explicit, bare, mentions, explicit_text)


def _fact_values(facts: LayerAExtraction) -> Counter:
    """The numeric values Layer A's typed facts claim in their text."""
    values = Counter(q.value for q in facts.quantities)
    values.update(str(d.day) for d in facts.dates if d.day is not None)
    values.update(str(o.value) for o in facts.ordinals)
    values.update(str(r.value) for r in facts.day_references)
    return values


def _payload_values(payloads: list[dict]) -> Counter:
    values: Counter = Counter()
    for payload in payloads:
        if payload["kind"] == "date":
            if payload.get("day") is not None:
                values[str(payload["day"])] += 1
        elif "value" in payload and payload["kind"] != "part_id":
            values[str(payload["value"])] += 1
    return values


def _reconcile_alignment_by_value(alignment: dict, source_facts: LayerAExtraction,
                                  output_facts: LayerAExtraction, source_text: str,
                                  output_text: str) -> dict:
    """Drop Layer A leftovers whose value reappears, spelled differently, opposite."""
    if not (alignment["missing"] or alignment["added"]):
        return alignment
    source_mentions, output_mentions = _numeric_mentions(source_text), _numeric_mentions(output_text)
    # Facts that DID align already own their mention on the other side: a date's
    # day ("July 12") must not also stand in for an unrelated missing count.
    for facts, leftovers, other in (
        (source_facts, alignment["missing"], output_mentions),
        (output_facts, alignment["added"], source_mentions),
    ):
        owed = _fact_values(facts)
        owed.subtract(_payload_values(leftovers))
        for value, count in owed.items():
            for _ in range(max(0, count)):
                _take_mention(other, value, lambda m: True)
    missing = [
        p for p in alignment["missing"]
        if not _leftover_has_counterpart(
            p, output_mentions, source_facts, output_facts, source_text, output_text)
    ]
    added = [
        p for p in alignment["added"]
        if not _leftover_has_counterpart(
            p, source_mentions, output_facts, source_facts, output_text, source_text)
    ]
    failures = []
    if missing:
        failures.append("layer_a_value_dropped")
    if added:
        failures.append("layer_a_value_added")
    if alignment["unit_swaps"]:
        failures.append("layer_a_value_unit_swapped")
    return {
        **alignment,
        "missing": missing,
        "added": added,
        "failures": failures,
        "state": "checked_fail" if failures else "checked_pass",
    }


# A spoken number whose value changed ("네 시간" -> "an hour", "two operators" ->
# "세 명"). Layer A and the digit checks cannot see these: the number is a word,
# or the counter noun is English. Mentions are bucketed by what they count -- one
# bucket per time unit, and one for plain counts (people, pieces, times) -- and a
# bucket is "changed" only when BOTH sides hold a value the other lacks. A bucket
# one side never states (a dropped number) is not this check's business, and a
# range ("an hour or two" / "한두 시간") loses a value on one side only.
_TIME_UNIT_CLASSES = frozenset({"second", "minute", "hour", "day", "week", "month", "year"})
# Words after an English number that make it something other than a count.
_EN_NOT_A_COUNT_RE = re.compile(
    r"(?:[\s-]*(?:percent|dollars?|won|degrees?|o'clock|dozens?|pairs?|couples?"
    r"|hundreds?|thousands?|millions?|billions?)\b|\s*%)",
    re.IGNORECASE,
)
# Korean words that merely look like a numeral + counter: 이번 ("this time"),
# 이대로 ("as is"), and the 째 ordinals (여섯째).
_KO_FALSE_COUNTER_RE = re.compile(r"이번|이대")


def _spoken_number_buckets(text: str, english: bool) -> dict[str, list[tuple[str, bool]]]:
    buckets: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    # A scaled digit run ("2 hundred", "1.5만") is ONE number; _number() knows
    # its value, so it replaces the pieces _numeric_mentions reports separately.
    scaled = [(m.span(), _number(m.group(0))) for m in
              re.finditer(rf"{_KO_SCALED_NUM}|{_EN_SCALED_NUM}", text, re.IGNORECASE)]
    mentions = [m for m in _numeric_mentions(text)
                if not any(s <= m.start and m.end <= e for (s, e), _ in scaled)]
    mentions += [
        _Mention(value, _following_unit_class(text, end), False, start, end)
        for (start, end), value in scaled if value is not None
    ]
    for mention in mentions:
        surface = text[mention.start:mention.end]
        if mention.is_ordinal or "couple" in surface.casefold():
            continue  # a vague quantity is not a value
        bucket = (mention.unit_class if mention.unit_class in _TIME_UNIT_CLASSES
                  else "count" if mention.unit_class in (None, "count") else None)
        if bucket is None:
            continue
        if english and bucket == "count" and _EN_NOT_A_COUNT_RE.match(text, mention.end):
            continue
        if not english and (_KO_FALSE_COUNTER_RE.match(surface) or text[mention.end:mention.end + 1] == "째"):
            continue
        # Digits drop their sign ("-5" reads as 5) while spoken forms keep it
        # ("negative five" -> -5); the sign is checked elsewhere, so compare
        # magnitudes.
        buckets[bucket].append((mention.value.lstrip("-"), not re.search(r"\d", surface)))
    return buckets


def _spoken_number_changed(source: str, output: str, direction: str) -> bool:
    """True when a number written as a word changed value across the translation."""
    if direction not in {"en-ko", "ko-en"}:
        return False
    source_buckets = _spoken_number_buckets(source, direction == "en-ko")
    output_buckets = _spoken_number_buckets(output, direction == "ko-en")
    for bucket in source_buckets.keys() & output_buckets.keys():
        mine = Counter(value for value, _ in source_buckets[bucket])
        theirs = Counter(value for value, _ in output_buckets[bucket])
        # A value stated on both sides is not "changed": a speaker restating a
        # number ("3면을 ... 3면에") or a translation stating it once more or
        # fewer times only changes the multiplicity, never the value.
        gone, new = Counter(set(mine) - set(theirs)), Counter(set(theirs) - set(mine))
        if not (gone and new):
            continue
        spoken = {
            value for value, is_word in source_buckets[bucket] + output_buckets[bucket] if is_word
        }
        if spoken & (set(gone) | set(new)):
            return True
    return False


# --- Spoken quantities that vanish, and numbers that swap roles --------------
#
# Two meaning failures keep every digit the checks above compare, so they pass:
#
# 1. A cardinal bound to a counted noun, written as a WORD, that the output
#    never states ("three pallets" -> "팔레트", "세 개월" -> "months"). The digit
#    rule in the number_dropped block only reads ASCII numbers; this extends it
#    to number words in both directions. The value only has to appear somewhere
#    in the output in any spelling (digits, native/Sino-Korean numerals, English
#    words) or be replaced by a vague quantifier ("both", "몇"). A 1 is never
#    demanded ("a pallet" is "팔레트"), and neither is a range, a label
#    ("line three") or a name ("Six Sigma").
# 2. Two values exchanged between roles that survive translation. Korean is
#    verb-final and reorders freely, so number ORDER proves nothing; only a
#    number's anchor does: from/to, instead-of, above/below, a by/until date, the
#    figure a clause calls short/long/fine, the figure proposed ("can we do").
#    The verdict needs the same anchor recognised on BOTH sides with the same
#    two values exchanged; an anchor found on one side only is not a verdict.
_EN_NOT_COUNTED_NEXT = frozenset(
    "of to or and nor is are was were be been being will would can could should may might must do does did "
    "has have had on in at for by from as but if so than that which who whom whose when while with without "
    "per the a an it its this these those there then also not no am pm o'clock a.m. p.m. each".split())
_EN_NAME_AFTER_RE = re.compile(r"[\s-]+(?:sigma|whys?|s|d|g|ps|stars?|pillars?)\b", re.IGNORECASE)
_EN_LABEL_BEFORE_RE = re.compile(
    r"(?:\b(?:tier|level|grade|class|type|phase|stage|gen|generation|model|series|zone|area|block|"
    r"option|plan|scenario|case|item|part|group|team|category|rev|revision|version|line|machine|"
    r"station|cell|press|tool|cavity|step|section|room|bay|gate|shift|page|no\.?|number|p/?n)|[#№])\s*$",
    re.IGNORECASE,
)
_EN_RANGE_BEFORE_RE = re.compile(
    rf"(?:\d|\b(?:{_EN_NUMBER_RUN}))\s*(?:or|to|and|[-–~/])\s*$", re.IGNORECASE)
_EN_RANGE_AFTER_RE = re.compile(rf"\s*(?:or|to|[-–~/])\s*(?:\d|\b(?:{_EN_NUMBER_RUN}))", re.IGNORECASE)
# A vague quantifier states "more than one" without a value; its presence means
# the number was rendered, loosely, not lost.
_EN_VAGUE_RE = re.compile(
    r"\b(?:both|pairs?|couples?|few|several|many|multiple|numerous|dozens?|double[ds]?|doubling|"
    r"twice|thrice|triple[ds]?|twins?|fortnight|bi-?weekly|quarterly|quarter|decade)\b", re.IGNORECASE)
_KO_VAGUE_RE = re.compile(
    r"몇|여러|둘\s*다|양쪽|양측|쌍|두어|서너|너덧|네다섯|대여섯|예닐곱|여남은|두세|한두|이삼|삼사|사오|"
    r"다스|격주|분기|반년|십수|수십|수백|수천")
# Particles a counter may carry in running Korean ("두 명과", "네 대가"); used only
# to READ numerals in the output, where being lenient can only excuse a number.
_KO_COUNTER_TAIL_RE = re.compile(
    r"(?:은|는|이|가|을|를|의|도|만|로|으로|씩|에|에서|부터|까지|마다|과|와|랑|이랑|쯤|정도|밖에|이나|나|라도|"
    r"이라도|뿐|짜리|이고|이며|입니다|예요|이에요|이죠|이네요|이야|이라|이다|이었|이면|이니|으로는)?(?![가-힣])")
_KO_BARE_DETERMINER_RE = re.compile(r"(?<![가-힣])(?P<word>두|세)\s(?P<noun>[가-힣]{2,})")
_KO_NATIVE_VALUE_RE = re.compile(
    r"(?<![가-힣])(?:(?P<tens>" + "|".join(_KO_NUMERAL_TENS) + r")\s?(?P<ones>" + "|".join(_KO_NUMERAL_ONES) + r")?"
    r"|(?P<single>" + "|".join(_KO_NUMERAL_ONES) + r"))(?P<counter>\s*(?:" + _KO_COUNTER_PATTERN + r"))?"
)
_KO_SINO_ANY_RE = re.compile(
    r"(?<![가-힣\d])(?P<word>[일이삼사오육칠팔구십백천]+)\s?"
    r"(?:(?P<counter>" + _KO_COUNTER_PATTERN + r"|" + _KO_PHYSICAL_COUNTER_PATTERN + r")"
    r"|(?![가-힣]))"
)


def _spoken_quantities(text: str, english: bool) -> list[str]:
    """Values (never 0, 1 or half) a text spells as words and binds to a counted noun."""
    found = []
    for mention in _numeric_mentions(text):
        surface = text[mention.start:mention.end]
        if (mention.is_ordinal or re.search(r"\d", surface) or mention.value in {"0", "1", "0.5"}
                or mention.value.startswith("-")):
            continue
        if english:
            if (not _EN_NUMBER_WORD_MENTION_RE.fullmatch(surface)
                    or re.search(r"\d[\s-]*$", text[max(0, mention.start - 8):mention.start])):
                continue  # "an hour", "a couple of", "twice"; "2 dozen" is the digits' scale word
            after = text[mention.end:]
            hyphen = re.match(r"-([A-Za-z]+)", after)
            if hyphen and hyphen.group(1).casefold() not in _EN_UNIT_CLASS:
                continue  # "two-way", "three-phase"
            word = re.match(r"[\s-]+([A-Za-z][A-Za-z'.]*)", after)
            if (not word or word.group(1).casefold().rstrip(".") in _EN_NOT_COUNTED_NEXT
                    or _EN_NOT_A_COUNT_RE.match(after) or _EN_NAME_AFTER_RE.match(after)
                    or _EN_LABEL_BEFORE_RE.search(text[max(0, mention.start - 16):mention.start])
                    or _EN_RANGE_BEFORE_RE.search(text[max(0, mention.start - 60):mention.start])
                    or _EN_RANGE_AFTER_RE.match(after)):
                continue
        else:
            if (mention.unit_class in (None, "monthname") or _KO_FALSE_COUNTER_RE.match(surface)
                    or text[mention.end:mention.end + 1] == "째"):
                continue
        found.append(mention.value)
    if not english:
        for match in _KO_BARE_DETERMINER_RE.finditer(text):
            if not re.match(r"번째|째|시|분|배", match["noun"]):  # ordinal, clock time, minutes, times
                found.append("2" if match["word"] == "두" else "3")
    return found


def _values_stated(text: str) -> set[str]:
    """Every value a text states, in any spelling, with no unit or binding demanded."""
    values = {value for value in _numbers_in(text, (), ()) if value}
    values |= {mention.value.lstrip("-") for mention in _numeric_mentions(text)}
    values |= _number_words_in(text)
    for match in _KO_NATIVE_VALUE_RE.finditer(text):
        if match["counter"]:
            if not _KO_COUNTER_TAIL_RE.match(text, match.end()):
                continue
        elif not _KO_COUNTER_TAIL_RE.match(text, match.end()):
            continue  # 세부, 한국, 열쇠: a syllable of another word
        values.add(str((_KO_NUMERAL_TENS[match["tens"]] + (_KO_NUMERAL_ONES[match["ones"]] if match["ones"] else 0))
                       if match["tens"] else _KO_NUMERAL_ONES[match["single"]]))
    for match in _KO_SINO_ANY_RE.finditer(text):
        value = _sino_numeral_value(match["word"])
        counted = match["counter"] and _KO_COUNTER_TAIL_RE.match(text, match.end())
        if value is not None and (counted or (len(match["word"]) > 1 and re.search("[십백천]", match["word"]))):
            values.add(str(value))
    return values


_EN_ANCHOR_WORD = r"[A-Za-z%°/µ'’-]+"
_EN_UNIT_GAP = rf"(?:\s*{_EN_ANCHOR_WORD}){{0,3}}?"
_EN_APPROX = r"(?:(?:about|around|roughly|approximately|exactly|just|only)\s+)?"
_EN_FROM_BEFORE_RE = re.compile(rf"\bfrom\s+{_EN_APPROX}$", re.IGNORECASE)
_EN_TO_BEFORE_RE = re.compile(rf"\bto\s+{_EN_APPROX}$", re.IGNORECASE)
_EN_TO_GAP_RE = re.compile(
    rf"^{_EN_UNIT_GAP}\s*,?\s*(?:(?:down|up)\s+)?(?:to|→|->)\s*{_EN_APPROX}$", re.IGNORECASE)
_EN_FROM_GAP_RE = re.compile(
    rf"^{_EN_UNIT_GAP}\s*,?\s*(?:(?:down|up)\s+)?from\s+{_EN_APPROX}$", re.IGNORECASE)
_EN_INSTEAD_GAP_RE = re.compile(
    rf"^{_EN_UNIT_GAP}\s*(?:,?\s*(?:instead\s+of|rather\s+than|as\s+opposed\s+to)|,\s*not)\s+(?:the\s+)?$",
    re.IGNORECASE)
_EN_INSTEAD_BEFORE_RE = re.compile(r"\b(?:instead\s+of|rather\s+than)\s+(?:the\s+)?$", re.IGNORECASE)
_EN_INSTEAD_LEAD_GAP_RE = re.compile(
    rf"^{_EN_UNIT_GAP}\s*,\s*(?:(?:use|go\s+with|do|make|take|ship|send|choose|pick|set|run|try)\s+)?(?:the\s+)?$",
    re.IGNORECASE)
_EN_UP = (r"above|over|higher\s+than|more\s+than|greater\s+than|larger\s+than|bigger\s+than|longer\s+than|"
          r"exceeds?|exceeding")
_EN_DOWN = r"below|under|lower\s+than|less\s+than|smaller\s+than|fewer\s+than|shorter\s+than"
_EN_COMPARE_GAP_RE = re.compile(
    rf"^{_EN_UNIT_GAP}\s*,?\s*(?:(?:is|are|was|were|being)\s+)?"
    r"(?:(?:much|slightly|way|a\s+bit|still|already|far|well|significantly|even|just|only)\s+)*"
    rf"(?:(?P<up>{_EN_UP})|(?P<down>{_EN_DOWN}))\s+(?:(?:the|a|an)\s+)?(?:[A-Za-z-]+\s+){{0,3}}?(?:of\s+)?$",
    re.IGNORECASE,
)
_EN_DEADLINE_BEFORE_RE = re.compile(r"\b(?:by|until|till|before|no\s+later\s+than)\s+(?:the\s+)?$", re.IGNORECASE)
_EN_CLOCK_AFTER_RE = re.compile(r"\s*(?:a\.?m\.?|p\.?m\.?|o'clock)(?![A-Za-z])", re.IGNORECASE)
_EN_ADVERBS = (r"(?:(?:a\s+bit|a\s+little|a\s+touch|too|so|very|quite|kind\s+of|sort\s+of|rather|pretty|"
               r"really|still|somewhat|slightly|not|just|fairly|way|bit)\s+)*")
_EN_EVALUATED_RE = re.compile(
    rf"^(?:\s+{_EN_ANCHOR_WORD}){{0,2}}?\s*(?:"
    r"(?:(?:is|are|was|were|seems?|feels?|looks?|sounds?|would\s+be|will\s+be|might\s+be|may\s+be|could\s+be|'s|’s)\s+)"
    rf"{_EN_ADVERBS}(?:short|long|tight|few|many|little|low|high|late|early|enough|insufficient|fine|ok|okay|good|"
    r"acceptable|excessive|aggressive|generous|reasonable|small|large|big|tough|hard|difficult)"
    r"|(?:doesn't|does\s+not|won't|will\s+not|wouldn't|isn't|is\s+not|aren't|are\s+not)\s+"
    r"(?:work|enough|realistic|feasible|possible|ok|okay|fine))(?![A-Za-z])",
    re.IGNORECASE,
)
_EN_PROPOSED_BEFORE_RE = re.compile(
    r"(?:\b(?:can|could|shall|should|may|might|would|will)\s+(?:we|you|i)\s+"
    r"(?:do|make|go|try|use|get|set|have|say|extend|reduce|change|move|push|stretch)\s+(?:it\s+)?"
    r"(?:(?:to|at|with|for|up\s+to)\s+)?"
    r"|\bhow\s+about\s+|\bwhat\s+about\s+"
    r"|\blet'?s\s+(?:do|go|make|use|try|say|set)\s+(?:it\s+)?(?:(?:to|at|with)\s+)?)$",
    re.IGNORECASE,
)
_KO_UNIT = (rf"\s*(?:(?:{_KO_COUNTER_PATTERN}|{_KO_PHYSICAL_COUNTER_PATTERN}|시|분|배)|[A-Za-z°℃%]{{1,4}})?")
_KO_LABELS = r"(?:\s*[가-힣]{1,8}){0,2}?"
_KO_ADVERBS = r"(?:(?:훨씬|조금|많이|더|약간|아주|꽤|좀|항상|여전히|아직|매우|너무|다소|상당히|그다지|별로|역시)\s+)*"
_KO_FROM_GAP_RE = re.compile(rf"^{_KO_UNIT}(?:에서|부터)\s*(?:(?:약|대략|거의)\s*)?$")
_KO_TO_TAIL_RE = re.compile(rf"{_KO_UNIT}(?:으로|로|까지)")
_KO_INSTEAD_GAP_RE = re.compile(
    rf"^{_KO_UNIT}(?:(?:이|가)?\s*아니라|(?:이|가)?\s*아닌|\s*말고|\s*대신에?)\s*,?\s*$")
_KO_ADJ_END = r"(?:은|아|어|으니|습니다|습니까|네요|죠|지만|고|다|은데|군요|아요|어요|았|었)"
_KO_UP_ADJ = (rf"(?:높{_KO_ADJ_END}|많{_KO_ADJ_END}|넓{_KO_ADJ_END}|길(?:어|다|지만|고|네요|죠|으니|었)|"
              r"큽니다|큰|크(?:다|네요|죠|고|지만)|깁니다|긴)")
_KO_DOWN_ADJ = rf"(?:낮{_KO_ADJ_END}|적{_KO_ADJ_END}|짧{_KO_ADJ_END}|작{_KO_ADJ_END}|좁{_KO_ADJ_END}|작은|적은|짧은)"
_KO_COMPARE_SUBJECT_GAP_RE = re.compile(rf"^{_KO_UNIT}(?:은|는|이|가|도|으로|로)?{_KO_LABELS}\s*$")
_KO_COMPARE_TAIL_RE = re.compile(rf"{_KO_UNIT}보다\s*{_KO_ADVERBS}(?:(?P<up>{_KO_UP_ADJ})|(?P<down>{_KO_DOWN_ADJ}))")
_KO_COMPARE_REF_GAP_RE = re.compile(rf"^{_KO_UNIT}보다\s*{_KO_ADVERBS}{_KO_LABELS}\s*$")
_KO_COMPARE_SUBJECT_TAIL_RE = re.compile(
    rf"{_KO_UNIT}(?:은|는|이|가|도)\s*{_KO_ADVERBS}(?:(?P<up>{_KO_UP_ADJ})|(?P<down>{_KO_DOWN_ADJ}))")
_KO_DEADLINE_TAIL_RE = re.compile(r"\s*(?:일|시)\s*(?:전\s*|이전\s*)?까지")
_KO_EVALUATED_TAIL_RE = re.compile(
    rf"{_KO_UNIT}(?:은|는|이|가|도)\s*{_KO_ADVERBS}(?:"
    r"짧(?:은|아|으니|습니다|습니까|네요|죠|지만|고|다|은데|군요|았|었)|길(?:어|다|지만|고|네요|죠|으니|었)|깁니[다까]|긴|"
    r"부족|빠듯|모자라|많(?:은|아|으니|습니다|습니까|네요|죠|지만|고|다)|적(?:은|어|으니|습니다|습니까|네요|죠|지만|고|다)|"
    r"높(?:은|아|으니|습니다|습니까|네요|죠|지만|고|다)|낮(?:은|아|으니|습니다|습니까|네요|죠|지만|고|다)|"
    r"늦|충분|괜찮|넉넉|무리|좋(?:습니다|습니까|아요|은|네요|죠|다)|안\s?됩니[다까]|안\s?돼|안\s?될|어렵|불가능)")
_KO_PROPOSED_TAIL_RE = re.compile(
    rf"{_KO_UNIT}(?:(?:으로|로|까지|이면|면|은|는|도|이|가|\s*정도)\s*)*"
    r"(?:가능|할\s?수|하면|해도|해\s?주|합시다|하죠|하자|하겠|괜찮|어떨|어떻|어때|할까|하는\s?게|하실\s?수|될까|되나|돼요|됩니까)")


def _anchored_roles(text: str, english: bool) -> list[tuple[str, str]]:
    """(role, value) for every number whose role the sentence itself states."""
    mentions: list[_Mention] = []
    for mention in sorted(_numeric_mentions(text), key=lambda m: (m.start, -m.end)):
        if not mentions or mention.start >= mentions[-1].end:
            mentions.append(mention)
    roles: list[tuple[str, str]] = []
    for index, mention in enumerate(mentions):
        before, after = text[:mention.start], text[mention.end:]
        if mention.is_ordinal and not (english and _EN_DEADLINE_BEFORE_RE.search(before)):
            continue
        value = mention.value
        following = mentions[index + 1] if index + 1 < len(mentions) else None
        gap = text[mention.end:following.start] if following and not following.is_ordinal else None
        # Deadline: "by the 18th" / "18일까지" -- a day or clock hour, not a quantity.
        if english and _EN_DEADLINE_BEFORE_RE.search(before) and (
                mention.is_ordinal or _EN_CLOCK_AFTER_RE.match(after)):
            roles.append(("deadline", value))
        elif (not english and not mention.is_ordinal and _KO_DEADLINE_TAIL_RE.match(after)
                and re.search(r"\d", text[mention.start:mention.end])):
            roles.append(("deadline", value))
        if mention.is_ordinal:
            continue
        if english:
            if _EN_FROM_BEFORE_RE.search(before) and gap is not None and _EN_TO_GAP_RE.match(gap):
                roles += [("from", value), ("to", following.value)]
            elif _EN_TO_BEFORE_RE.search(before) and gap is not None and _EN_FROM_GAP_RE.match(gap):
                roles += [("to", value), ("from", following.value)]
            if gap is not None and _EN_INSTEAD_GAP_RE.match(gap):
                roles += [("chosen", value), ("rejected", following.value)]
            elif _EN_INSTEAD_BEFORE_RE.search(before) and gap is not None and _EN_INSTEAD_LEAD_GAP_RE.match(gap):
                roles += [("rejected", value), ("chosen", following.value)]
            compare = _EN_COMPARE_GAP_RE.match(gap) if gap is not None else None
            if compare:
                big, small = (value, following.value) if compare["up"] else (following.value, value)
                roles += [("bigger", big), ("smaller", small)]
            if _EN_EVALUATED_RE.match(after):
                roles.append(("evaluated", value))
            if _EN_PROPOSED_BEFORE_RE.search(before):
                roles.append(("proposed", value))
        else:
            if gap is not None and _KO_FROM_GAP_RE.match(gap) and _KO_TO_TAIL_RE.match(text, following.end):
                roles += [("from", value), ("to", following.value)]
            if gap is not None and _KO_INSTEAD_GAP_RE.match(gap):
                roles += [("rejected", value), ("chosen", following.value)]
            if gap is not None and _KO_COMPARE_SUBJECT_GAP_RE.match(gap):
                tail = _KO_COMPARE_TAIL_RE.match(text, following.end)
                if tail:
                    big, small = (value, following.value) if tail["up"] else (following.value, value)
                    roles += [("bigger", big), ("smaller", small)]
            if gap is not None and _KO_COMPARE_REF_GAP_RE.match(gap):
                tail = _KO_COMPARE_SUBJECT_TAIL_RE.match(text, following.end)
                if tail:  # "<ref>보다 <subject>이 높다"
                    big, small = (following.value, value) if tail["up"] else (value, following.value)
                    roles += [("bigger", big), ("smaller", small)]
            if _KO_EVALUATED_TAIL_RE.match(after):
                roles.append(("evaluated", value))
            if _KO_PROPOSED_TAIL_RE.match(after):
                roles.append(("proposed", value))
    return roles


def _number_roles_exchanged(source: str, output: str, direction: str) -> bool:
    """True when the output states the SAME anchored role with the other number.

    A role counts only when both texts anchor it, and only as an exchange: the
    value now holding the role is one the source states, and the value that held
    it is one the output still states. A dropped or invented number is another
    check's business.
    """
    if direction not in {"en-ko", "ko-en"}:
        return False
    source_roles = _anchored_roles(source, direction == "en-ko")
    output_roles = _anchored_roles(output, direction == "ko-en")
    if not source_roles or not output_roles:
        return False
    source_values, output_values = _values_stated(source), _values_stated(output)
    for role in {role for role, _ in source_roles} & {role for role, _ in output_roles}:
        held_in_source = Counter(value for r, value in source_roles if r == role)
        held_in_output = Counter(value for r, value in output_roles if r == role)
        gone, new = held_in_source - held_in_output, held_in_output - held_in_source
        if gone and new and set(new) <= source_values and set(gone) <= output_values:
            return True
    return False


# 2026-08-06 audit (E-6): a wrong month on a delivery date is the numbers_units
# failure that costs real money, and nothing checked it directly. Layer A's date
# alignment only sees a month once BOTH sides parse as a full date, so an
# ordinary "7월 말까지" / "by the end of July" -- a bare month, no day, no year,
# which is how a schedule is actually stated in a meeting -- was entirely
# ungraded. number_dropped is not a substitute: it accepts a bare "7" appearing
# anywhere for any reason.
#
# The Korean side reads the 월 digit, which is unambiguous. 개월 ("months", a
# duration) is excluded for free -- the digit in "3개월" is not adjacent to 월.
#
# The English side splits the month names in two. Most are unambiguous words
# and are matched case-insensitively, so a lowercased "by the end of july"
# still counts. "May", "March" and "Mar" are ordinary English words -- a modal
# "May we confirm?" opens sentences capitalized, so capitalization alone does
# not protect them -- and are therefore counted only next to a day or year.
# Numeric renderings ("7/15", "2026-07-15") count as naming their month too,
# or every correct numeric date would look like a dropped month.
_KO_MONTH_RE = re.compile(r"(?<![0-9])(1[0-2]|0?[1-9])\s*월(?!요일)")
_EN_UNAMBIGUOUS_MONTH_RE = re.compile(
    r"\b(january|jan|february|feb|april|apr|june|jun|july|jul|august|aug|"
    r"september|sept|sep|october|oct|november|nov|december|dec)\b",
    re.IGNORECASE,
)
_EN_AMBIGUOUS_MONTH_RE = re.compile(
    r"\b(?:(march|may|mar)\.?\s+\d{1,4}"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+(march|may|mar)\b"
    r"|(?:end|start|beginning|early|mid|late)\s+(?:of\s+)?(march|may)"
    # A capitalized month straight after a preposition cannot be the verb or
    # the modal ("the second week of March", "in May"): neither follows one.
    r"|(?i:in|of|since|until|till|during|before|after|by|from|next|last)\s+"
    r"(?-i:(March|May|Mar)))\b",
    re.IGNORECASE,
)
_EN_NUMERIC_DATE_RE = re.compile(
    r"(?<![\d/.-])(?:(?P<iso_month>0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])"
    r"|(?:19|20)\d{2}-(?P<ymd_month>0?[1-9]|1[0-2])-(?:0?[1-9]|[12]\d|3[01]))"
    r"(?![\d/-])"
)
_EN_MONTH_NAME_TO_NUMBER = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12,
    "dec": 12,
}


def _ko_months_in(text: str) -> Counter:
    return Counter(int(m) for m in _KO_MONTH_RE.findall(text or ""))


def _en_months_in(text: str) -> Counter:
    text = text or ""
    months = Counter(
        _EN_MONTH_NAME_TO_NUMBER[name.lower()]
        for name in _EN_UNAMBIGUOUS_MONTH_RE.findall(text)
    )
    for match in _EN_AMBIGUOUS_MONTH_RE.finditer(text):
        name = next(group for group in match.groups() if group)
        months[_EN_MONTH_NAME_TO_NUMBER[name.lower()]] += 1
    for match in _EN_NUMERIC_DATE_RE.finditer(text):
        months[int(match.group("iso_month") or match.group("ymd_month"))] += 1
    return months


def _month_multisets(source: str, output: str, direction: str) -> tuple[Counter, Counter]:
    """(months stated in the source, months stated in the output), read with
    each language's own surface form. A multiset, not a set: "7월 초와 7월 말"
    states July twice and an output naming it once has lost an appointment."""
    if direction == "ko-en":
        return _ko_months_in(source), _en_months_in(output)
    if direction == "en-ko":
        return _en_months_in(source), _ko_months_in(output)
    return Counter(), Counter()


def _units_in(text: str, quantities: tuple[Quantity, ...]) -> set[str]:
    """Recognized technical units that directly follow a number in `text`."""
    units = {
        u for m in _UNIT_AFTER_NUM_RE.findall(text or "")
        if (u := m.lower()) in _KNOWN_UNITS
    }
    units.update(
        _KO_PHYSICAL_UNITS[m]
        for m in _KO_UNIT_AFTER_NUM_RE.findall(text or "")
    )
    units.update(
        unit for quantity in quantities
        if (unit := (quantity.unit or "").casefold()) in _KNOWN_UNITS
    )
    if any(
        quantity.unit == "도"
        and (
            quantity.span.text.startswith("영하")
            or "celsius" in quantity.span.text.casefold()
        )
        for quantity in quantities
    ):
        units.add("°c")
    return units


def _norm_for_echo(text: str) -> str:
    """Case/space/edge-punctuation-insensitive surface for source-echo detection."""
    return re.sub(r"\s+", " ", (text or "").strip().casefold()).strip(" .,!?…。！？")


def has_meaningful_source(text: str) -> bool:
    """Whether text contains content worth sending to a translation model.

    Punctuation-only ASR fragments (notably ``...``) carry no translatable
    content. Treating them as meaningful made the sentinel validator asymmetric:
    the input ellipsis was admitted, the output ellipsis was then rejected, and
    a model call plus retry budget were spent on a row with no words.
    ``str.isalnum`` covers Hangul and other Unicode scripts as well as ASCII.
    """
    return any(char.isalnum() for char in (text or ""))


_ECHO_TOKEN_RE = re.compile(r"[A-Za-z0-9µΩ°._/-]+")
_ECHO_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
_ECHO_DIGIT_RE = re.compile(r"\d")
_ECHO_NON_ASCII_LETTER_RE = re.compile(r"[^A-Za-z]")
_NON_INVARIANT_INTERJECTIONS = frozenset({
    "yeah", "yes", "no", "right", "okay", "ok", "sure", "fine", "thanks",
})


def _echo_token_is_invariant(token: str) -> bool:
    trimmed = token.strip("._-/")
    low = trimmed.casefold()
    if trimmed in {"Cpk", "OK"}:
        return True
    if low in _NON_INVARIANT_INTERJECTIONS:
        return False
    if token.replace(".", "", 1).isdigit():
        return True
    if low in _KNOWN_UNITS:
        return True
    if token.isascii() and token.isalpha():
        return len(token) >= 2 and token.isupper()
    if _ECHO_ASCII_LETTER_RE.search(token) and _ECHO_DIGIT_RE.search(token):
        return True  # part number / tolerance identifier
    letters = _ECHO_NON_ASCII_LETTER_RE.sub("", token)
    return len(letters) >= 2 and letters.isupper()  # PPAP, APQP, VIN


def _unchanged_output_is_invariant(source: str, output: str) -> bool:
    """Allow an exact echo only when every token is inherently invariant.

    Numbers, units, acronyms and part identifiers may legitimately remain
    byte-identical across Korean/English. Ordinary words and interjections do
    not receive a universal exemption (notably "yeah" and "right?").
    """
    if source != output and _norm_for_echo(source) != _norm_for_echo(output):
        return False
    tokens = _ECHO_TOKEN_RE.findall(source or "")
    if not tokens:
        return False
    if (source != output and any(token.strip("._-/") == "Cpk" for token in tokens)
            and tokens != _ECHO_TOKEN_RE.findall(output or "")):
        return False
    return all(_echo_token_is_invariant(token) for token in tokens)


def _predict_text_language(text: str) -> tuple[str | None, float]:
    """Predict Korean/English from meaningful alphabetic content.

    This is deliberately independent of the requested translation direction.
    A direction label copied from the request is not a prediction and cannot
    detect a source routed through the wrong MT direction.  Pure invariant
    content (numbers, units, acronyms and part identifiers) is left
    unclassified because it carries no language evidence.
    """
    value = (text or "").strip()
    if not value:
        return None, 0.0
    # Acronyms/part numbers/units are language-invariant.  Excluding them keeps
    # acronym-heavy Korean manufacturing utterances (for example
    # "PPAP APQP VIN 준비") from being misclassified as English.
    revised = _ZH_REVISION_LETTER.sub("版本", value)
    if revised != value and _unchanged_output_is_invariant(value, value):
        return None, 0.0
    parts = []
    end = 0
    saw_token = False
    all_invariant = True
    for match in _ECHO_TOKEN_RE.finditer(revised):
        saw_token = True
        if _echo_token_is_invariant(match.group()):
            parts.append(revised[end:match.start()])
            end = match.end()
        else:
            all_invariant = False
    if revised == value and saw_token and all_invariant:
        return None, 0.0
    parts.append(revised[end:])
    evidence = "".join(parts)
    hangul = len(_HANGUL_RE.findall(evidence))
    latin = sum(1 for char in evidence if "a" <= char.casefold() <= "z")
    total = hangul + latin
    if total == 0:
        return None, 0.0
    if hangul == 0:
        return "en", 1.0
    if latin == 0:
        return "ko", 1.0
    dominant = max(hangul, latin) / total
    # Normal manufacturing speech often contains PPAP/APQP/part identifiers
    # inside Korean.  Require a clear majority; balanced code-switching remains
    # explicitly unknown instead of manufacturing a confident direction.
    if dominant < 0.65:
        return None, round(dominant, 4)
    return ("ko" if hangul > latin else "en"), round(dominant, 4)


def translation_direction_report(
    source: str,
    output: str,
    requested_direction: str,
) -> dict:
    """Return the direction actually supported by source and output evidence.

    ``predicted_direction`` may be ``en-en``/``ko-ko``.  Those values are
    intentional: they make same-language paraphrases observable instead of
    letting target-script checks alone certify them as translations.
    """
    source_language, source_confidence = _predict_text_language(source)
    target_language, target_confidence = _predict_text_language(output)
    # A longer Latin-script sentence cannot establish English as the source
    # when a separate sentence independently establishes Korean content.
    if requested_direction in {"en-ko", "ko-en"} and source_language is not None and _HANGUL_RE.search(source):
        sentences = re.split(r"(?<=[.!?。！？])\s+|\n+", source)
        sentence_languages = {
            language
            for sentence in sentences
            if sum(char.isalpha() for char in sentence) >= 4
            for language, confidence in (_predict_text_language(sentence),)
            if confidence == 1.0
        }
        if {"ko", "en"}.issubset(sentence_languages):
            source_language, source_confidence = None, 0.0
    predicted = (
        f"{source_language}-{target_language}"
        if source_language is not None and target_language is not None
        else None
    )
    expected = requested_direction.split("-", 1)
    expected_source, expected_target = (
        expected if len(expected) == 2 else (None, None)
    )
    contradicted = (
        (source_language is not None and source_language != expected_source)
        or (target_language is not None and target_language != expected_target)
    )
    fully_confirmed = (
        source_language == expected_source and target_language == expected_target
    )
    return {
        "requested_direction": requested_direction,
        "predicted_direction": predicted,
        "predicted_source_language": source_language,
        "predicted_target_language": target_language,
        "source_confidence": source_confidence,
        "target_confidence": target_confidence,
        "matches_requested": False if contradicted else (True if fully_confirmed else None),
        "evidence": "independent_source_and_output_script",
    }


# S0.005 -- the DECLARED Layer B coverage.
#
# Acceptance is "claimed coverage explicit/tested", and the failure it guards
# against is a validator whose real scope lives only in a wall of regexes:
# nobody can then say what Layer B does and does not check, so its silence
# gets read as "no negation problem" when it may only mean "not modelled".
#
# So the scope is declared here as data, with a worked example per entry, and
# `test_layer_b_coverage.py` drives every example through the real counter.
# A construction added to the regexes without a row here, or a row whose
# example the implementation does not actually count, fails that suite -- the
# declaration cannot drift from the behaviour.
#
# `excluded` is the more important half. Each row is a construction that LOOKS
# negative to a naive matcher and must NOT be counted, because a false
# positive here makes the safety layer reject correct translations, which
# trains people to ignore it.
LAYER_B_COVERAGE = {
    "en": {
        "included": (
            ("simple_not", "the valve did not open"),
            ("contracted_not", "the valve didn't open"),
            ("no_determiner", "there was no leak"),
            ("never", "it never passed"),
            ("without", "shipped without a retest"),
            ("neither_nor", "neither the seal nor the housing leaked"),
            ("cannot", "we cannot ship it"),
            ("unable", "we were unable to reproduce it"),
        ),
        "excluded": (
            # "No." as a part-number label, not a polarity operator.
            ("part_number_label", "check No. 4 on the line"),
            # "not only X but Y" is additive, not a negation of X.
            ("not_only_additive", "not only the seal but also the housing"),
        ),
    },
    "ko": {
        "included": (
            ("standalone_an", "밸브가 안 열렸습니다"),
            ("attached_an_asr", "수정하는 데는 크게 안걸려요"),
            ("spaced_an_boida", "게이지가 안 보입니다"),
            ("spaced_an_nada", "데이터가 안 나옵니다"),
            # 안보/안나 glued to a LISTED conjugation of 보이다·보내다·나오다·
            # 나가다·나누다. The noun readings 안보/안나 cannot wear a verb
            # ending, so these are settled; the noun readings are declared in
            # `non_negation` below and the unsettled residue in `ambiguous`.
            ("attached_an_boida", "게이지가 안보입니다"),
            ("attached_an_boida_past", "게이지가 안보였어요"),
            ("attached_an_nada", "데이터가 안나옵니다"),
            ("attached_an_nagada_past", "데이터가 안나갔습니다"),
            ("attached_an_nanuda", "자료를 안나눴어요"),
            ("attached_an_bonaeda", "연락을 안보냈습니다"),
            ("standalone_mot", "테스트를 못 했습니다"),
            ("long_form_anh", "열리지 않았습니다"),
            ("eops_absence", "누기가 없습니다"),
            ("anida_copula", "그것은 원인이 아닙니다"),
            ("prohibitive", "그 밸브를 열지 마십시오"),
        ),
        "excluded": (
            # Ordinary nouns that merely START with 안. Every one of these is
            # additionally declared CERTAINLY NOT a negation below -- `excluded`
            # only claims the weaker "not counted".
            ("noun_anjeon", "안전 검사를 합니다"),
            ("noun_annae", "안내를 확인합니다"),
            ("noun_jeanseo", "제안서를 봅니다"),
            ("noun_anbo_security", "안보 문제입니다"),
            ("name_anna", "안나 씨가 참석합니다"),
            # "뿐만 아니라" is additive ("not only ... but also").
            ("additive_ppun_man_anira", "밸브뿐만 아니라 하우징도"),
            # "아니면" is alternative ("or else"), not a negation.
            ("alternative_animyeon", "재검사 아니면 교체"),
            # "밖에 안/못/없" is the "only" idiom -- an obligatory, empty
            # negation whose faithful English carries none.
            ("only_bakke", "지난주 데이터로는 1.21밖에 안 됩니다"),
            ("only_bakke_eops", "방법이 그것밖에 없습니다"),
        ),
        # The third value, and the half iteration 3 did not have. These are
        # 안/못-initial surfaces that are NOT polarity: they do not move the
        # lower bound and -- unlike `ambiguous` -- they do not widen the upper
        # bound either. Without this bucket, a single 안전/안내/안건 anywhere in
        # an utterance made the polarity intervals overlap and disabled
        # negation_flip for the whole line, which is the iteration-3 recall
        # regression this bucket exists to remove. Bounds must be exactly
        # (0, 0). Driven by sidecar/tests/test_ko_polarity_bucketing_gate.py.
        #
        # 2026-08-14, ITERATION 6. These rows are EXAMPLES of a default, not
        # members of a lexicon. Iterations 4-5 could only settle a noun that
        # someone had written into a 186-entry list, and every noun outside it
        # silenced polarity for its whole utterance; the productive 안- "inner"
        # prefix and the 안 surname make that list unclosable. Now the counter
        # asks only whether the syllable after 안/못 is in the productive-VERB
        # allowlist, so all of these settle without being named anywhere -- and
        # so does every 안/못-initial noun nobody has thought of. The last block
        # below is deliberately made of words NO list ever held.
        "non_negation": (
            ("nonneg_noun_anjeon_spaced", "안전 검사를 합니다"),
            ("nonneg_noun_anjeon_compound", "안전밸브를 여십시오"),
            ("nonneg_noun_anjeon_particle", "안전을 확인합니다"),
            ("nonneg_noun_annae", "안내문을 확인합니다"),
            ("nonneg_noun_angeon", "안건은 두 개입니다"),
            ("nonneg_noun_anjeong", "안정 상태입니다"),
            ("nonneg_noun_ansim", "안심 문구를 확인합니다"),
            ("nonneg_noun_angyeong", "안경을 착용합니다"),
            ("nonneg_noun_anssok", "안쪽을 점검합니다"),
            ("nonneg_noun_anbo_security", "안보 문제입니다"),
            ("nonneg_noun_anbo_compound", "안보정책을 논의했습니다"),
            ("nonneg_name_anna", "안나 씨가 참석합니다"),
            ("nonneg_name_anna_subject", "안나가 참석합니다"),
            ("nonneg_noun_motjaguk", "못자국이 있습니다"),
            # 2026-08-14, iteration 5. The 23-body list held only the words the
            # previous pass happened to think of, so every OTHER ordinary
            # 안/못-initial noun still landed in `ambiguous` and still disabled
            # negation_flip for its whole utterance. These are the tiers of the
            # expanded closed lexicon, one declared example each.
            ("nonneg_greeting_annyeong", "안녕하십니까"),
            ("nonneg_greeting_annyeong_polite", "안녕하세요"),
            ("nonneg_greeting_annyeonghi", "안녕히 가십시오"),
            ("nonneg_noun_anjeonmo_compound", "안전모를 착용하십시오"),
            ("nonneg_noun_anjeon_jeomgeom_hada", "안전점검했습니다"),
            ("nonneg_noun_anjeongseong", "안정성을 확인했습니다"),
            ("nonneg_noun_anjeonghwa_doeda", "안정화되었습니다"),
            ("nonneg_noun_anjeongjeok", "안정적으로 운영합니다"),
            ("nonneg_noun_annaemun", "안내문을 확인합니다"),
            ("nonneg_noun_annae_hada", "안내하는 사람입니다"),
            ("nonneg_noun_angeon_copula", "안건입니다"),
            ("nonneg_noun_antena", "안테나를 확인합니다"),
            ("nonneg_noun_motjari", "못자리를 살펴봤습니다"),
            # 안 as the ordinary noun "inside" -- 1,557 hits in the repo corpus,
            # every one of them AMBIGUOUS until this pass.
            ("nonneg_inside_ane", "탱크 안에 있습니다"),
            ("nonneg_inside_aneseo", "하우징 안에서 확인했습니다"),
            ("nonneg_inside_aneuro", "케이스 안으로 넣으십시오"),
            # Iteration 6. Not one of these was in the 186-entry lexicon, and
            # under iterations 4-5 every one of them read (0, 1) and disabled
            # negation_flip for its whole utterance. They settle here for free,
            # because no list is asked about them. The 안- "inner" compounds are
            # ordinary shop Korean and the family is productive -- a plant coins
            # a new one whenever it names a new inside dimension.
            # The examples here are deliberately DISJOINT from the vocabulary
            # sidecar/tests/test_ko_polarity_bucketing_gate.py generates. That
            # gate asserts none of its nouns is an element of any string
            # collection in this module, which is how it proves its matrix is
            # not derived from the code it is testing -- the exact tautology
            # iteration 5's gate had.
            ("nonneg_inner_angubi", "안굽이 치수를 확인했습니다"),
            # 2026-08-14 (iteration 6): "안받침" (inner backing) is deliberately
            # NOT declared a non-negation. 받 is in the productive-verb
            # allowlist, so the surface reads 안 받다 ("did not receive"), which
            # is enormously more frequent in a meeting than the noun. This row
            # was aspirational under the superseded lexicon design; declaring it
            # would mean removing 받 and losing a common negation outright.
            ("nonneg_inner_angidung", "안기둥이 휘었습니다"),
            ("nonneg_inner_anteok", "안턱 가공은 끝났습니다"),
            # 안 is a common SURNAME, so every 안 + given name is a noun too.
            ("nonneg_surname_angyubaek", "안규백 부장이 참석합니다"),
            ("nonneg_surname_anhyeonsu", "안현수 대리가 보고합니다"),
            # ...and a place name.
            ("nonneg_place_anyangcheon", "안양천 공장 라인입니다"),
            # 못- compounds on the nail side, none of them ever listed.
            ("nonneg_mot_motjumeoni", "못주머니를 가져오십시오"),
            ("nonneg_mot_motgeori", "못걸이를 사용합니다"),
        ),
        # The residue, and after iteration 6 it is a COLLISION set rather than a
        # vocabulary gap. A surface lands here only when a real Korean noun or
        # name shares a prefix with the productive-verb allowlist -- 안보
        # (security / 안 보이다·보내다), 안나 (a given name / 안 나오다·나가다) and
        # 안해 (the dialectal noun for "wife" / 안 하다) -- and the continuation
        # settles neither reading. Both readings are live, so the counter says
        # so instead of guessing: the lower bound counts 0, the upper bound
        # counts 1, and negation_flip abstains whenever the intervals overlap.
        #
        # Iterations 4-5 also put every unlisted ordinary noun in this bucket,
        # which is what cost 640 catches on out-of-lexicon nouns. Those surfaces
        # are non-negation now. What genuinely IS lost -- a glued 안/못 in front
        # of a verb stem outside the allowlist -- is a MISS, not an abstention,
        # and is declared as such in `KO_UNLISTED_STEM_MISSES` rather than
        # dressed up as an ambiguity. Declared as data for the same reason
        # `included`/`excluded` are: a validator's real scope must be readable
        # without reading its regexes. Driven by
        # sidecar/tests/test_layer_a_ambiguity.py.
        "ambiguous": (
            ("attached_an_anbo_council", "안보리 결의입니다"),
            ("attached_an_anbo_bare_compound", "국가 안보담당 대통령 보좌관입니다"),
            ("attached_an_bo_adnominal", "지금은 안보는 게 낫습니다"),
            ("attached_an_anbo_management", "자재를 안보관합니다"),
            ("attached_an_na_bare", "데이터가 안나와"),
            # The real-transcript case: ASR wrote 안 나오고 as "안나 오고", so a
            # word boundary is not by itself proof of the name reading.
            ("asr_missplit_an_naoda", "제품이 안나 오고 있습니다"),
            # 안해 = the dialectal noun for "wife" wearing a case particle. The
            # verb readings (안해요 / 안해도 / 안해서) stay CERTAIN, because none
            # of the admitted particles is a conjugation of 하다.
            ("attached_an_hae_noun_subject", "안해가 참석합니다"),
            ("attached_an_hae_noun_object", "안해를 소개했습니다"),
        ),
    },
}

# Stated plainly so the report and the docs cannot imply more than this is.
LAYER_B_SCOPE_NOTE = (
    "Layer B checks POLARITY COUNT for the declared constructions above. It "
    "does not determine negation SCOPE (which clause or argument a negation "
    "attaches to), and a matching count is therefore not evidence that the "
    "negation landed on the same thing in both languages. Unrestricted "
    "negation scope stays an uncertified Layer C dimension."
)


# A tag question ("..., have they?", "..., isn't it?") re-asks the clause it
# follows; its n't is not a negation of its own.
_EN_TAG_QUESTION_NEG_RE = re.compile(
    r",\s*(?:(?:is|are|was|were|do|does|did|have|has|had|can|could|will|would|"
    r"should|shall|must|need)n['’]t|ain['’]t)\s+"
    r"(?:it|we|you|they|he|she|I|there|that|this)\s*\?",
    re.IGNORECASE,
)


def _en_negation_count(text: str) -> int:
    """Count declared English polarity operators without substring matching."""
    normalized = _EN_TAG_QUESTION_NEG_RE.sub(",", text or "")
    normalized = _EN_NUMBER_LABEL_RE.sub(" ", normalized)
    normalized = _EN_NOT_ONLY_RE.sub(" only ", normalized)
    # "neither A nor B" is one coordinated negative construction, not two
    # independent polarity operators. Replace it with one canonical marker.
    normalized = _EN_NEITHER_NOR_RE.sub(" not ", normalized)
    if os.environ.get("MALBIT_MT_PENDING_NEGATION") == "1":
        normalized = _EN_BE_YET_TO_RE.sub(" not ", normalized)
    return sum(1 for _ in _EN_NEG_RE.finditer(normalized))


def _en_negation_bounds(text: str) -> tuple[int, int]:
    """English polarity as a (minimum, maximum) interval.

    English has no attached-negation ambiguity of the Korean kind here, so the
    interval is a point. It exists so both sides of the comparison speak the
    same language: see `_negation_flipped`.
    """
    count = _en_negation_count(text)
    return count, count


def _without_numeric_bound_negations(en_text: str, ko_text: str) -> str:
    """Remove only matched idiom operators before other polarity normalization."""
    korean = Counter(
        (Decimal(match['value']), match['unit'].casefold(), match['bound'])
        for match in _KO_NUMERIC_BOUND_RE.finditer(ko_text)
    )

    def remove_matched_no(match):
        key = (Decimal(match['value']), match['unit'].casefold(),
               '이하' if match['bound'].casefold() == 'more' else '이상')
        if korean[key] == 0:
            return match[0]
        korean[key] -= 1
        return match[0][2:]

    return _EN_NUMERIC_BOUND_RE.sub(remove_matched_no, en_text)


_EN_NOT_UNTIL_DAY_RE = re.compile(
    r"Not until (Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)[.!]?",
    re.IGNORECASE,
)
_KO_WEEKDAYS = {
    "monday": "월요일", "tuesday": "화요일", "wednesday": "수요일",
    "thursday": "목요일", "friday": "금요일", "saturday": "토요일",
    "sunday": "일요일",
}
_ZH_WEEKDAYS = dict(zip("一二三四五六日天", (*_KO_WEEKDAYS, "sunday")))
_KO_WEEKDAY_KEYS = {day: key for key, day in _KO_WEEKDAYS.items()}
_WEEKDAY_PATTERNS = {
    "en": re.compile(rf"\b({'|'.join(_KO_WEEKDAYS)})\b", re.IGNORECASE),
    "ko": re.compile(rf"({'|'.join(_KO_WEEKDAY_KEYS)})"),
    "zh": re.compile(r"(?:星期|礼拜|禮拜|(?<![\d零〇一二两兩三四五六七八九十百千万萬])[周週])([一二三四五六日天])"),
}
_ZH_WEEKDAY_CUTOFF_RE = re.compile(
    r"(?:(?:最迟|最遲|不迟于|不遲於)\s*(?:本|下|这|這)?(?:周|週|星期|礼拜|禮拜)\s*([一二三四五六日天])"
    r"|(?:本|下|这|這)?(?:周|週|星期|礼拜|禮拜)\s*([一二三四五六日天])\s*"
    r"(?:之前|以前|前(?=\s*(?:[，。；！？,.!?;、]|请|請|不|要|需|须|須|先|完成|确认|確認|$))))"
)
_EN_WEEKDAY_CUTOFF_RE = re.compile(
    rf"\b(before|prior to|by|no later than)\s+(?:(?:this|next)\s+)?({'|'.join(_KO_WEEKDAYS)})\b",
    re.IGNORECASE,
)
_KO_WEEKDAY_CUTOFF_RE = re.compile(
    rf"({'|'.join(_KO_WEEKDAY_KEYS)})\s*(전(?:에|까지)?|까지)(?:는)?(?![가-힣])"
)


def mandarin_weekday_cutoffs(source: str) -> list[tuple[str, bool]]:
    return [
        (_ZH_WEEKDAYS[inclusive or strict], bool(inclusive))
        for inclusive, strict in _ZH_WEEKDAY_CUTOFF_RE.findall(source)
    ]


def weekday_names(text: str, language: str) -> list[str]:
    """Extract full, explicit weekday names as normalized English keys."""
    days = _WEEKDAY_PATTERNS[language].findall(text)
    if language == "en":
        return [day.casefold() for day in days]
    lookup = _KO_WEEKDAY_KEYS if language == "ko" else _ZH_WEEKDAYS
    return [lookup[day] for day in days]


def english_weekday_cutoffs(text: str) -> list[tuple[str, bool]]:
    return [
        (day.casefold(), marker.casefold() in {"by", "no later than"})
        for marker, day in _EN_WEEKDAY_CUTOFF_RE.findall(text)
    ]


def _korean_weekday_cutoffs(text: str) -> list[tuple[str, bool]]:
    return [
        (_KO_WEEKDAY_KEYS[day], marker == "까지")
        for day, marker in _KO_WEEKDAY_CUTOFF_RE.findall(text)
    ]


def _comparable_weekdays_changed(expected, observed) -> bool:
    # Refuse only when both sides state a comparable set of explicit references.
    return len(expected) == len(observed) and Counter(expected) != Counter(observed)


# --- Relative day / week / month / year / time-of-day --------------------------
# "도착은 모레 오전으로 예상합니다" -> "arrival expected tomorrow morning" moves a
# delivery by a day and no other check notices: month_mismatch needs a named
# month, number_dropped needs a digit, weekday_changed needs a weekday name.
#
# Each expression maps to a value inside its own CLASS (day / week / month / year
# offset, weekday, am-pm, noon-midnight). A class is rejected only when BOTH
# sides state it, the output states a value the source did not, AND the source
# states a value the output lacks. Values are counted, so "내일 ... 모레" turned
# into "tomorrow ... tomorrow" is a changed date although no new value appears.
# An output that says nothing in the class is an
# omission (a different problem, not judged here); an output that keeps every
# source value and adds one is not a changed date. Expressions the rule does not
# read -- "the next day", "the following week", 저녁/evening, 새벽, "in a week" --
# are simply absent, so they can never reject.
_KO_REL_TAIL = (
    r"(?:말|간|차)?(?:에서|에는|에도|에만|으로|부터|까지|동안|마다|[은는이가을를에의도만과와로쯤내중안])?"
    r"(?![가-힣])"
)
_REL_COUNT_WORDS = {"two": 2, "2": 2, "three": 3, "3": 3}


def _relative_period_rules(ko_period: str, en_period: str, en_plural: str,
                           ko_extra=()) -> dict[str, list]:
    """(regex, values) pairs, longest expressions first, for one period."""
    ko, en = [], []
    for mod, value in (("지지난", -2), ("지난", -1), ("저번", -1), ("이번", 0),
                       ("다다음", 2), ("다음\\s*다음", 2), ("다음", 1)):
        # "그 다음 주" is relative to a narrated point, not to now.
        guard = r"(?<!그 )(?<!그)" if mod.startswith("다음") else ""
        ko.append((rf"(?<![가-힣]){guard}(?:{mod})\s*{ko_period}{_KO_REL_TAIL}", (value,)))
    ko.extend(ko_extra)
    en.append((rf"\bthe\s+{en_plural[:-1]}\s+after\s+next\b", (2,)))
    en.append((rf"\bthe\s+{en_plural[:-1]}\s+before\s+last\b", (-2,)))
    for word, count in _REL_COUNT_WORDS.items():
        en.append((rf"\bin\s+{word}\s+{en_plural}\b|\b{word}\s+{en_plural}\s+from\s+now\b", (count,)))
        en.append((rf"\b{word}\s+{en_plural}\s+ago\b", (-count,)))
    for mod, value in (("last", -1), ("this", 0), ("next", 1)):
        # "the last week of May" / "the next year" name a position, not an offset.
        en.append((rf"(?<!the\s)\b{mod}\s+{en_period}\b(?!\s+of\b)", (value,)))
    return {
        "ko": [(re.compile(p), v) for p, v in ko],
        "en": [(re.compile(p, re.I), v) for p, v in en],
    }


def _relative_fixed_rules(ko, en) -> dict[str, list]:
    return {
        "ko": [(re.compile(p), v) for p, v in ko],
        "en": [(re.compile(p, re.I), v) for p, v in en],
    }


_RELATIVE_CLASS_RULES = {
    "day": _relative_fixed_rules(
        (
            (r"어제\s*오늘", ()),  # idiom: "lately"
            (r"오늘\s*내일", (0, 1)),
            (r"내일\s*모레|낼모레", (1, 2)),
            (r"(?<![가-힣])(?:그저께|그제)(?!야|서)", (-2,)),
            (r"(?<![가-힣])어젯(?:밤|저녁)", (-1,)),
            (r"(?<![가-힣])어제", (-1,)),
            (r"(?<![가-힣])(?:오늘|금일)(?!날)", (0,)),  # 오늘날 = nowadays
            (r"(?<![가-힣])내일", (1,)),
            (r"(?<![가-힣])모레", (2,)),
            (r"(?<![가-힣])글피", (3,)),
        ),
        (
            (r"\b(?:the\s+)?day\s+before\s+yesterday\b", (-2,)),
            (r"\b(?:the\s+)?day\s+after\s+tomorrow\b", (2,)),
            (r"\bin\s+(?:two|2)\s+days\b|\b(?:two|2)\s+days\s+from\s+now\b", (2,)),
            (r"\bin\s+(?:three|3)\s+days\b|\b(?:three|3)\s+days\s+from\s+now\b", (3,)),
            (r"\b(?:two|2)\s+days\s+ago\b", (-2,)),
            (r"\byesterday\b|\blast\s+night\b", (-1,)),
            (r"\btoday\b|\btonight\b|\bthis\s+(?:morning|afternoon|evening)\b", (0,)),
            (r"\btomorrow\b", (1,)),
        ),
    ),
    "week": _relative_period_rules("주", "week(?:end)?", "weeks"),
    "month": _relative_period_rules(
        "달", "month", "months",
        ko_extra=(
            (r"(?<![가-힣])(?:이달|금월|당월)" + _KO_REL_TAIL, (0,)),
            (r"(?<![가-힣])(?:내달|익월)" + _KO_REL_TAIL, (1,)),
        ),
    ),
    "year": _relative_period_rules(
        "해", "year", "years",
        ko_extra=(
            (r"(?<![가-힣])재작년" + _KO_REL_TAIL, (-2,)),
            (r"(?<![가-힣])작년" + _KO_REL_TAIL, (-1,)),
            (r"(?<![가-힣])(?:올해|금년)" + _KO_REL_TAIL, (0,)),
            (r"(?<![가-힣])(?:내년|명년)" + _KO_REL_TAIL, (1,)),
            (r"(?<![가-힣])(?:내후년|후년)" + _KO_REL_TAIL, (2,)),
        ),
    ),
    "weekday": _relative_fixed_rules(
        tuple((day, (key,)) for day, key in _KO_WEEKDAY_KEYS.items()),
        (),
    ),
    "ampm": _relative_fixed_rules(
        ((r"오전", ("am",)), (r"오후", ("pm",))),
        (
            (r"(?<![A-Za-z])\d{1,2}(?::\d{2})?\s*a\.?m\b\.?|\bmornings?\b", ("am",)),
            (r"(?<![A-Za-z])\d{1,2}(?::\d{2})?\s*p\.?m\b\.?|\bafternoons?\b", ("pm",)),
        ),
    ),
    # noon and midnight sit on the am/pm boundary ("오전 중" is fairly "by noon"),
    # so they are only compared with each other.
    "boundary": _relative_fixed_rules(
        (
            (r"정오(?!\s*표)", ("noon",)),
            (r"자정(?!\s*(?:작용|노력|능력|기능|활동|효과|운동))", ("midnight",)),
        ),
        ((r"\bnoon\b", ("noon",)), (r"\bmidnight\b", ("midnight",))),
    ),
}
# English weekdays resolve through their own lookup (the name is the value).
_RELATIVE_CLASS_RULES["weekday"]["en"] = [
    (re.compile(rf"\b({'|'.join(_KO_WEEKDAYS)})\b", re.I), None),
    (re.compile(r"\b(Mon|Tues?|Wed|Thu(?:rs?)?|Fri)\b"), None),
    (re.compile(r"\b(Sat|Sun)\."), None),
]
_EN_WEEKDAY_ABBREVIATIONS = {
    "mon": "monday", "tue": "tuesday", "tues": "tuesday", "wed": "wednesday",
    "thu": "thursday", "thur": "thursday", "thurs": "thursday", "fri": "friday",
    "sat": "saturday", "sun": "sunday",
}


def _relative_values(text: str, language: str, rel_class: str) -> Counter:
    values: Counter = Counter()
    working = text or ""
    for pattern, fixed in _RELATIVE_CLASS_RULES[rel_class][language]:
        def take(match):
            if fixed is None:  # an English weekday: the matched name is the value
                name = match.group(1).casefold()
                values[_EN_WEEKDAY_ABBREVIATIONS.get(name, name)] += 1
            else:
                values.update(fixed)
            return " " * len(match.group(0))  # one expression is read once

        working = pattern.sub(take, working)
    return values


def _relative_date_changed(source: str, output: str, direction: str) -> bool:
    if direction not in {"en-ko", "ko-en"}:
        return False
    source_language, output_language = direction.split("-")
    for rel_class in _RELATIVE_CLASS_RULES:
        said = _relative_values(source, source_language, rel_class)
        got = _relative_values(output, output_language, rel_class)
        if said - got and got - said:
            return True
    return False


_KO_NO_PROBLEM_RE = re.compile(r"문제\s*없(?:습니다|어요|다)[.!。]?")
_KO_PROBLEM_EXISTS_RE = re.compile(r"문제(?:가|는)?\s*있(?:습니다|어요|다)[.!。]?")
_EN_FINE_RE = re.compile(
    r"(?:(?:that's|that is|it's|it is)\s+(?:fine|okay|all good)|all good)[.!]?",
    re.IGNORECASE,
)
_KO_REQUIRED_SUBMISSION_RE = re.compile(r"[^.!?;。]*?제출하지\s*않으면\s*안\s*(?:됩니다|돼요|된다)[.!。]?")
_EN_REQUIRED_SUBMISSION_RE = re.compile(
    r"\b(?:(?:must|(?:have|has|need|needs)\s+to|required\s+to)\s+submit|"
    r"must\s+be\s+submitted)\b", re.IGNORECASE,
)
_EN_LEADING_UNLESS_RE = re.compile(r"\Aunless\s+([^,!?;\n]+),\s*(.+)\Z", re.IGNORECASE)
_KO_LEADING_NEGATED_CONDITION_RE = re.compile(
    r"\A([^!?;\n]+?(?:(?:않|없)으면|않는\s+한|없는\s+한))[, \t]+(.+)\Z"
)
_EN_CONDITIONAL_FLOOR_RE = re.compile(r"\b(above|at least)\s+(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_KO_CONDITIONAL_FLOOR_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:을|를)?\s*(초과|이상)")
_EN_BOUND_PREFIX = {
    "at or above": ">=", "at least": ">=", "no less than": ">=", "greater than or equal to": ">=",
    "at or below": "<=", "at most": "<=", "no more than": "<=", "less than or equal to": "<=",
    "above": ">", "greater than": ">", "more than": ">", "below": "<", "less than": "<",
}
_EN_BOUND_SUFFIX = {
    "above": ">=", "higher": ">=", "more": ">=", "below": "<=", "lower": "<=", "less": "<=",
}
_EN_BOUND_PREFIX_RE = re.compile(
    r"\b(" + "|".join(_EN_BOUND_PREFIX) + r")[ \t]+$", re.IGNORECASE,
)
_EN_BOUND_SUFFIX_RE = re.compile(
    r"[ \t]+(?:or|and)[ \t]+(" + "|".join(_EN_BOUND_SUFFIX) + r")\b", re.IGNORECASE,
)
_EN_NEGATED_BOUND_RE = re.compile(r"\bnot[ \t]+$|n['’]t[ \t]+$", re.IGNORECASE)
EN_THRESHOLD_WORDS = {">": "above", ">=": "at least", "<": "below", "<=": "at most"}
_EN_BOUND_SUFFIX_COMPLEMENT_RE = re.compile(r"\b(?:is|are|was|were|be)[ \t]+$", re.IGNORECASE)
_KO_BOUND_OPERATORS = {"초과": ">", "이상": ">=", "미만": "<", "이하": "<="}
_KO_MEASUREMENT_BOUND_RE = re.compile(
    r"[ \t]*(?:을|를)?[ \t]*(초과|이상|미만|이하)"
    r"(?=(?![가-힣])|(?:에서|으로|로|은|는|을|를|이(?:면|어야|거나|므로|다|라|지만|고)|"
    r"인|일|입니다|여야|해야|하면|하는|하도록))"
)
_LEAK_RATE_PATTERNS = {
    "en": re.compile(
        r"\b(?:leak(?:age)?[ \t]+(?:flow[ \t]+)?rate|rate[ \t]+of[ \t]+leakage|"
        r"(?:leakage|(?:allowable|permissible|maximum(?:[ \t]+allowable)?)[ \t]+leak)"
        r"(?![ \t-]+(?:tests?|checks?|pressure|sensors?|detectors?)\b)|"
        r"leak(?:s|ed|ing)?(?=[ \t]+(?:\d|of[ \t]+\d|at (?:most|least)|(?:no )?(?:more|less) than|up to)))\b",
        re.IGNORECASE,
    ),
    "ko": re.compile(
        r"(?<![가-힣])(?:누설|누출|누기)[ \t]*(?:(?:률|율|량|유량|속도)"
        r"(?=$|[^가-힣]|[은는이가을를의도만]|에서|으로|보다)|되(?:어|면|는|지|었)|(?=[은는이가을를만][ \t]))"
    ),
}


def names_leak_rate(text: str, language: str) -> bool:
    """Recognize a stated leak measurement rather than the name of a test."""
    return _LEAK_RATE_PATTERNS[language].search(text) is not None


def _english_measurement_bound(text: str, quantity: Quantity) -> tuple[str, re.Match[str]] | None:
    start, end = quantity.span.start, quantity.span.end
    prefix = _EN_BOUND_PREFIX_RE.search(text, 0, start)
    suffix = _EN_BOUND_SUFFIX_RE.match(text, end)
    if prefix:
        if not suffix and not _EN_NEGATED_BOUND_RE.search(text, 0, prefix.start()):
            return _EN_BOUND_PREFIX[prefix[1].casefold()], prefix
    elif suffix:
        return _EN_BOUND_SUFFIX[suffix[1].casefold()], suffix
    return None


def measurement_thresholds(
    text: str, quantities: tuple[Quantity, ...], language: str,
) -> list[tuple[Quantity, str]]:
    """Find explicit comparison operators adjacent to normalized quantities."""
    thresholds = []
    for quantity in quantities:
        if language == "ko":
            suffix = _KO_MEASUREMENT_BOUND_RE.match(text, quantity.span.end)
            if suffix:
                thresholds.append((quantity, _KO_BOUND_OPERATORS[suffix[1]]))
        elif bound := _english_measurement_bound(text, quantity):
            thresholds.append((quantity, bound[0]))
    return thresholds


def result_request_terms(source: str, request) -> tuple[str, str, str] | None:
    """The verb, equipment and test named by one complete Korean request."""
    if request is None:
        return None
    shape = re.fullmatch(
        r"(\[\[G\d+\]\])의\s*(\[\[G\d+\]\])\s*결과를\s*"
        r"(공유|확인|검토|제공)해\s*주세요[.!]?", request.protected_text.strip(),
    )
    if shape is None:
        return None
    equipment = request.glossary_map.get(shape[1])
    test = request.glossary_map.get(shape[2])
    if not equipment or not test:
        return None
    if not re.fullmatch(
        re.escape(equipment[1]) + r"의\s*" + re.escape(test[1])
        + r"\s*결과를\s*" + shape[3] + r"해\s*주세요[.!]?", source.strip(),
    ):
        return None
    verb = {"공유": "share", "확인": "confirm", "검토": "review", "제공": "provide"}[shape[3]]
    return verb, equipment[0], test[0]


def repair_result_request_subject(source: str, output: str, request) -> str:
    """Restore the source's equipment/test relation using its pinned terms."""
    terms = result_request_terms(source, request)
    if terms is None:
        return output
    verb, equipment, test = terms
    # An object-first Korean request can retain that word order in English.
    topic_first = re.fullmatch(
        rf"(?:the\s+)?{re.escape(equipment)}['’]s\s+{re.escape(test)}\s+"
        rf"(results?),\s*please\s+{verb}([.!]?)", output.strip(), re.I,
    )
    if topic_first:
        return f"Please {verb} the {test} {topic_first[1].lower()} for the {equipment}{topic_first[2]}"
    match = re.fullmatch(
        rf"((?:(?:please|kindly)\s+)?{verb}\s+)(?:the\s+)?(results?)\s+(?:of|from)\s+"
        rf"(?:the\s+)?({re.escape(test)})\s+(?:the\s+)?({re.escape(equipment)})([.!]?)",
        output.strip(), re.I,
    )
    return f"{match[1]}the {match[3]} {match[2]} for the {match[4]}{match[5]}" if match else output


def repair_measurement_inclusivity(source: str, output: str) -> str | None:
    """Propose an exact English comparator edit for one uniquely stated Korean limit."""
    source_quantities = extract_layer_a(source).quantities
    output_quantities = extract_layer_a(output).quantities
    source_bounds = measurement_thresholds(source, source_quantities, "ko")
    output_bounds = measurement_thresholds(output, output_quantities, "en")
    if len(source_bounds) != 1 or len(output_bounds) != 1:
        return None
    (source_quantity, source_operator), = source_bounds
    (output_quantity, output_operator), = output_bounds
    key = (source_quantity.value, source_quantity.unit)
    if key != (output_quantity.value, output_quantity.unit):
        return None
    if source_operator[0] != output_operator[0] or source_operator == output_operator:
        return None
    if any(sum((q.value, q.unit) == key for q in items) != 1 for items in (source_quantities, output_quantities)):
        return None

    bound = _english_measurement_bound(output, output_quantity)
    if bound is None:
        return None
    _, marker = bound
    replacement = EN_THRESHOLD_WORDS[source_operator]
    start = output_quantity.span.start
    if marker.start() < start:
        left, right = marker.span(1)
        return output[:left] + replacement + output[right:]
    tail = output[marker.end():].lstrip()
    if (not tail or tail[0] in ",.;!?") and _EN_BOUND_SUFFIX_COMPLEMENT_RE.search(output, 0, start):
        return output[:start] + replacement + " " + output_quantity.span.text + output[marker.end():]
    return None


def millimeter_comparison(text: str, quantities: tuple[Quantity, ...], language: str) -> str | None:
    """Recognize an explicit comparison immediately after one mm quantity."""
    measurements = [q for q in quantities if q.unit == "mm"]
    if len(measurements) != 1:
        return None
    tail = text[measurements[0].span.end:].lstrip()
    if language == "en":
        match = re.match(r"(longer|shorter|tighter|looser|narrower|wider)\b", tail, re.I)
        return match[1].lower() if match else None
    if not tail.startswith("더") and not text[:measurements[0].span.start].rstrip().endswith("보다"):
        return None
    match = re.match(
        r"(?:더\s*)?(?:(깁니다|길어요|길다)|(짧습니다|짧아요|짧다)|"
        r"(좁습니다|넓습니다|타이트합니다|느슨합니다))(?![가-힣])", tail)
    if not match:
        return None
    return "longer" if match[1] else "shorter" if match[2] else "other"


def _measurement_threshold_changed(en_text, en_quantities, ko_text, ko_quantities) -> bool:
    def by_measurement(text, quantities, language):
        operators = defaultdict(Counter)
        for quantity, operator in measurement_thresholds(text, quantities, language):
            operators[(quantity.value, quantity.unit)][operator] += 1
        return operators

    english = by_measurement(en_text, en_quantities, "en")
    korean = by_measurement(ko_text, ko_quantities, "ko")
    return any(
        english[key].total() == korean[key].total() and english[key] != korean[key]
        for key in english.keys() & korean.keys()
    )


def _unless_threshold_changed(en_text: str, ko_text: str) -> bool:
    english_condition = _EN_LEADING_UNLESS_RE.fullmatch(en_text.strip())
    korean_condition = _KO_LEADING_NEGATED_CONDITION_RE.fullmatch(ko_text.strip())
    if not english_condition or not korean_condition:
        return False
    english_floor = _EN_CONDITIONAL_FLOOR_RE.search(english_condition[1])
    korean_floor = _KO_CONDITIONAL_FLOOR_RE.search(korean_condition[1])
    return bool(
        english_floor and korean_floor
        and _number(english_floor[2]) == _number(korean_floor[1])
        and (english_floor[1].casefold() == "above") != (korean_floor[2] == "초과")
    )


def _faithful_polarity_idiom(en_text: str, ko_text: str) -> bool:
    """Recognize bounded whole-utterance equivalences across polarity counts."""
    en_text, ko_text = en_text.strip(), ko_text.strip()
    not_until = _EN_NOT_UNTIL_DAY_RE.fullmatch(en_text)
    if not_until:
        day = _KO_WEEKDAYS[not_until.group(1).casefold()]
        return re.fullmatch(rf"{day}이 되어야 (?:합니다|해요)[.!。]?", ko_text) is not None
    if _KO_REQUIRED_SUBMISSION_RE.fullmatch(ko_text):
        return (
            _ko_negation_bounds(ko_text) == (2, 2)
            and _en_negation_count(en_text) == 0
            and _EN_REQUIRED_SUBMISSION_RE.search(en_text) is not None
        )
    return bool(_KO_NO_PROBLEM_RE.fullmatch(ko_text) and _EN_FINE_RE.fullmatch(en_text))


_KO_USE_UNTIL_COMPLETION_RE = re.compile(
    r"(?:완료되기|끝나기)\s*전(?:에|까지)는?[^.!?;\n]{1,100}"
    r"(?:사용하면\s*안\s*(?:됩니다|돼요|된다|돼)|사용하지\s*마(?:세요|십시오))[.!]?\s*$"
)
_EN_LOCKOUT_TIME_RE = re.compile(r"\b(before|until|after|once|when|prior to)\b", re.I)
_EN_DIRECT_BAN = r"(?:\b(?:not|never|cannot)|n['’]t)\s+"
_EN_USE_BAN_RE = re.compile(
    _EN_DIRECT_BAN + r"(?:use|operate|be (?:used|operated))\b", re.I
)
_EN_TASK_BAN_RE = re.compile(
    _EN_DIRECT_BAN + r"(?:complete|finish|inspect|check|test|"
    r"be (?:completed|finished|inspected|checked|tested))\b", re.I
)
_EN_USE_CUE_RE = re.compile(r"\b(?:use[sd]?|using|operat(?:e[sd]?|ing))\b", re.I)
_EN_COMPLETION_CUE_RE = re.compile(r"\b(?:complet(?:e[ds]?|ing|ion)|finish(?:ed|es|ing)?|done)\b", re.I)
_EN_START_CUE_RE = re.compile(r"\b(?:start(?:s|ed|ing)?|begin(?:s|ning)?|began)\b", re.I)


def prohibits_use_until_completion(text: str) -> bool:
    return bool(_KO_USE_UNTIL_COMPLETION_RE.search(text))


def _use_until_completion_reversed(text: str) -> bool:
    """Catch explicit task or time reversals in a recognized lockout sentence."""
    for sentence in re.split(r"[!?;\n]+|(?<=\.)\s+", text.strip()):
        sentence = sentence.strip()
        boundary = _EN_LOCKOUT_TIME_RE.search(sentence)
        if not boundary:
            continue
        relation = boundary[1].lower()
        action, condition = sentence[:boundary.start()], sentence[boundary.end():]
        if not action:
            condition, comma, action = condition.partition(",")
            if not comma:
                bans = [match for pattern in (_EN_USE_BAN_RE, _EN_TASK_BAN_RE)
                        if (match := pattern.search(condition))]
                if not bans:
                    continue
                start = min(match.start() for match in bans)
                condition, action = condition[:start], condition[start:]
        if _EN_TASK_BAN_RE.search(action) and _EN_USE_CUE_RE.search(condition):
            return True
        if _EN_USE_BAN_RE.search(action):
            completed = _EN_COMPLETION_CUE_RE.search(condition)
            if relation in {"after", "once", "when"} and completed:
                return True
            if relation in {"before", "until", "prior to"} and not completed and _EN_START_CUE_RE.search(condition):
                return True
    return False


def _conditional_negation_flipped(en_text: str, ko_text: str) -> bool | None:
    """Compare the condition and consequence of a matched unless/if-not pair."""
    en = _EN_LEADING_UNLESS_RE.fullmatch(en_text.strip())
    ko = _KO_LEADING_NEGATED_CONDITION_RE.fullmatch(ko_text.strip())
    if en is None or ko is None:
        return None
    condition_negations = _en_negation_count(en[1]) + 1
    return (
        _negation_flipped((condition_negations, condition_negations),
                          _ko_negation_bounds(ko[1]), _ko_only_idiom_count(ko[1]))
        or _negation_flipped(_en_negation_bounds(en[2]), _ko_negation_bounds(ko[2]),
                             _ko_only_idiom_count(ko[2]))
    )


def _ko_non_negation_spans(text: str) -> list[tuple[int, int]]:
    """Spans a COLLIDING surface settles as NOT polarity: a noun-phrase reading
    of 안보/안나 ("안보 문제", "안보정책을", "안나 씨", "안나가").

    This is the only lexical list left, and it covers only the surfaces that
    collide with the verb allowlist. Ordinary 안/못-initial nouns are NOT listed
    anywhere and do not need to be -- they are non-negation by default, because
    their second syllable is not in the allowlist. See the iteration-6 note
    above `_KO_ATTACHED_AN_RE`.

    These spans are used only to remove an AMBIGUOUS reading, never to remove a
    CERTAIN one, so a wrong entry here can at worst restore the ab62492 reading
    of that surface -- it cannot delete a negation the allowlists recognize.
    """
    return [m.span() for m in _KO_COLLIDING_NOUN_RE.finditer(text or "")]


def _ko_negation_spans(text: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return (certain, ambiguous) Korean polarity spans.

    Three-way, not two-way (see the note above `_KO_ATTACHED_AN_RE`):
    an allowlisted stem ("안걸려요", "안보였어요", "안해요") is counted once and
    certainly; a colliding noun phrase ("안보 문제", "안나 씨") is counted not at
    all and does not widen the interval either; an unsettled COLLIDING surface
    ("안보리", "안보는", "안해가") is counted once and uncertainly.

    Everything else glued to 안/못 -- 안지름, 안녕하십니까, 안전점검했습니다,
    안철수, 못뽑이, and every noun no list will ever hold -- contributes nothing
    to either bound, which is exactly what ab62492 did and what iterations 3-5
    gave away.
    """
    normalized = _KO_ADDITIVE_RE.sub(" ", text or "")
    normalized = _KO_ALTERNATIVE_RE.sub(" ", normalized)
    normalized = _KO_ONLY_IDIOM_RE.sub("밖에 ", normalized)

    certain: list[tuple[int, int]] = []
    for pattern in (
        _KO_PROHIBITIVE_RE,
        _KO_ATTACHED_AN_RE,
        _KO_ATTACHED_AN_COLLIDING_RE,
        _KO_ATTACHED_AN_HAE_RE,
        _KO_ATTACHED_MOT_RE,
        _KO_STANDALONE_NEG_RE,
        _KO_NEG_STEM_RE,
        _KO_LEXICAL_NEG_RE,
    ):
        for match in pattern.finditer(normalized):
            span = match.span()
            # A construction may contain a shorter marker. Count the longest
            # declared construction once. Patterns capture only the operator,
            # not its whole word, so genuinely separate operators such as
            # "없지 않습니다" still count twice.
            if any(start <= span[0] and span[1] <= end for start, end in certain):
                continue
            certain = [
                existing for existing in certain
                if not (span[0] <= existing[0] and existing[1] <= span[1])
            ]
            certain.append(span)

    # CERTAIN wins over a colliding noun phrase, and a colliding noun phrase
    # wins over ambiguity. That ordering is what makes an over-broad colliding
    # entry a bounded mistake: it can only ever shrink the "we do not know"
    # bucket back to what ab62492 already did, never silence a recognized
    # negation.
    non_negation = [
        span for span in _ko_non_negation_spans(normalized)
        if not any(span[0] < end and start < span[1] for start, end in certain)
    ]
    ambiguous = [
        match.span()
        for pattern in (_KO_AMBIGUOUS_ATTACHED_NEG_RE, _KO_COPULAR_IF_NOT_RE)
        for match in pattern.finditer(normalized)
        if not any(
            match.start() < end and start < match.end()
            for start, end in certain + non_negation
        )
    ]
    return certain, ambiguous


def _ko_negation_count(text: str) -> int:
    """Count the polarity operators Korean states UNAMBIGUOUSLY.

    This is the lower bound of `_ko_negation_bounds`, and it is deliberately the
    number the coverage manifest and the safety report are written against: it
    never claims a negation the surface does not certainly carry.
    """
    return len(_ko_negation_spans(text)[0])


def _ko_negation_bounds(text: str) -> tuple[int, int]:
    """Korean polarity as a (minimum, maximum) interval.

    The minimum counts only unambiguous operators; the maximum additionally
    counts every attached 안/못 whose reading the surface does not settle.
    """
    certain, ambiguous = _ko_negation_spans(text)
    return len(certain), len(certain) + len(ambiguous)


# Polarity can be carried by a word instead of an operator. "prevent delays"
# is Korean "지연되지 않도록" and "isn't enough" is "부족합니다": one side states
# a negation operator the other writes as a lexical antonym. Such a word is
# evidence that its side MAY carry one more polarity unit, never that it
# certainly does ("difficult" may be rendered "tight"; "주의" opens "주의 사항"),
# so it widens the upper bound only. The comparison therefore abstains instead
# of blanking a correct translation, and a real flip -- one side with an
# operator and the other with neither operator nor carrier -- still fails.
_EN_POLARITY_CARRIER_RE = re.compile(
    r"\b(?:prevent(?:s|ed|ing)?|avoid(?:s|ed|ing)?|difficult(?:y|ies)?|hard\s+to|"
    r"insufficient|inadequate|lack(?:s|ed|ing)?|absen(?:ce|t)|"
    r"refus(?:e|es|ed|ing|al)|den(?:y|ies|ied)|oppos(?:e|es|ed|ing)|"
    r"unlikely|keep\s+from|refrain)\b"
    r"|\bnon-[a-z]",
    re.IGNORECASE,
)
_KO_POLARITY_CARRIER_RE = re.compile(
    r"부족|모자라|모자랄|불충분|미흡|결여|부재|누락|"
    # 모르다 is "not know": English says it with an operator ("I don't know").
    r"모르(?!타르|핀|몬)|모릅|모른|몰라|몰랐|"
    # "V-기 어렵다" is "cannot easily V"; a plain "X가 어렵다" ("X is hard")
    # states no polarity about another clause, so it is not a carrier.
    r"기(?:는|도|가|엔|에는)?\s*(?:어렵|어려|힘들|힘드|곤란)|"
    r"싫|꺼리|거부|거절|반대|방지|삼가|피하|피할|피해야|주의|조심|실패|"
    r"막(?:아|기|도록|는|을)"
)
# A question that opens with a negative auxiliary ("Wasn't it supposed to...?",
# "Don't you think...?") is a biased positive question; its n't states no
# negative proposition, and Korean renders it without a negation.
_EN_NEGATIVE_QUESTION_RE = re.compile(
    r"^\W*(?:(?:why|how\s+come)\s+)?"
    r"(?:isn['’]t|aren['’]t|wasn['’]t|weren['’]t|doesn['’]t|don['’]t|didn['’]t|"
    r"can['’]t|couldn['’]t|won['’]t|wouldn['’]t|shouldn['’]t|hasn['’]t|haven['’]t|"
    r"hadn['’]t|ain['’]t)\b[^?]*\?\W*$",
    re.IGNORECASE,
)
_EN_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
# English idioms that contain no/not/without but state NO polarity: "whether it
# works or not", "no matter what", "without fail/exception". Korean carries them
# with no negation word at all (-는지, 무조건, 반드시), so counting them as
# operators rejected correct translations and the row was retired as "...".
# They widen the interval only: the upper bound still counts them, so a source
# negation they might stand in for is never reported as dropped.
_EN_POLARITY_NEUTRAL_RE = re.compile(
    r"\bor\s+not\b"
    r"|\bno\s+matter\s+(?:what|how|where|when|which|who|whether|if)\b"
    r"|\bwithout\s+(?:fail|exception|question|(?:a\s+)?doubt)\b",
    re.IGNORECASE,
)


def _en_flip_bounds(text: str) -> tuple[int, int]:
    """English polarity interval for the flip comparison (see carriers above)."""
    low, high = _en_negation_bounds(text)
    low = max(0, low - len(_EN_POLARITY_NEUTRAL_RE.findall(text or "")))
    for sentence in _EN_SENTENCE_SPLIT_RE.split(text or ""):
        if _EN_NEGATIVE_QUESTION_RE.match(sentence):
            question_negations = _en_negation_count(sentence)
            low = max(0, low - question_negations)
    carriers = sum(1 for _ in _EN_POLARITY_CARRIER_RE.finditer(text or ""))
    return low, high + carriers


def _ko_flip_bounds(text: str) -> tuple[int, int]:
    """Korean polarity interval for the flip comparison (see carriers above)."""
    low, high = _ko_negation_bounds(text)
    carriers = sum(1 for _ in _KO_POLARITY_CARRIER_RE.finditer(text or ""))
    return low, high + carriers

# ---------------------------------------------------------------------------
# POLARITY THAT ONE LANGUAGE CARRIES WITHOUT AN OPERATOR.
# ---------------------------------------------------------------------------
# negation_flip counts operators on both sides, but a faithful translation often
# moves a negation into (or out of) a word: "Oh no" has no sentence negation,
# "No worries" is 괜찮습니다, "not easy" is "challenging", "못 미치다" is "below",
# 이상이 없다/정상 is "no abnormalities". Each rule below lowers ONE side's lower
# bound -- it never raises anything -- and only by as many occurrences as the
# OTHER side shows its own counterpart wording. A dropped or invented negation
# whose partner wording is absent still produces disjoint intervals and fails.
# "Oh no." is an interjection, not a sentence negation. Its Korean is "이런" or a
# sentence-initial "(아,) 안 돼." that is the same interjection; both are removed
# before counting so neither side's REAL negations are loosened.
_EN_OH_NO_RE = re.compile(r"\boh,?\s+no\b", re.IGNORECASE)
# A trailing repetition of "I don't know" can restate one uncertainty.
_EN_REPEATED_UNCERTAINTY = re.compile(
    r"\bI don['’]t know (?:if|whether)\s+[^,;.!?]+,\s*I don['’]t know[.!?]?\s*$", re.I)
_KO_UNCERTAINTY_END = re.compile(r"지\s*(?:잘\s*)?모르겠(?:습니다|어요)[.!?]?\s*$")
_KO_DENIED_UNCERTAINTY = re.compile(
    r"지\s*(?:잘\s*)?모르(?:는\s*(?:건|게|것[은이])\s*(?:아닙니다|아니에요|아니죠)"
    r"|지\s*(?:않습니다|않아요))[.!?]?\s*$")
# A speaker can abandon a predicate before stating it ("is not... cannot").
# Require the immediate restart and an explicit Korean inability ending.
_EN_NEGATIVE_RESTART = re.compile(
    r"\b(?:is|are)\s+not\s*(?:\.{3}|…)\s*cannot\s+[a-z]", re.I)
_KO_INABILITY_END = re.compile(r"\s수\s*없(?:습니다|어요)[.!?]?\s*$")
_KO_OH_NO_RE = re.compile(r"(?:^|(?<=[.!?]\s))\s*(?:[아어오]+[,.!]?\s*)?안\s*돼요?\s*[.!?]")
# "No worries" / "No problem" / "no issues" / "no abnormalities" ...
_EN_NO_PROBLEM_RE = re.compile(
    r"\bno\s+(?:worr(?:y|ies)|problems?|issues?|abnormalit(?:y|ies)|anomal(?:y|ies)|"
    r"defects?|concerns?|deviations?|irregularit(?:y|ies))\b",
    re.IGNORECASE,
)
# ... whose Korean is 괜찮다 / 걱정 마세요 / 정상 / 양호 / 이상 없음. A 정상 that is itself
# negated ("정상이 아닙니다") is the opposite claim, so it is not a counterpart.
_KO_ALL_CLEAR_RE = re.compile(
    r"괜찮|걱정\s*(?:마|말|하지)|천만에|(?:정상|양호)(?!.{0,8}?(?:아니|아닙|않|못\s|안\s))"
    r"|(?:이상|문제|결함)(?:이|은|가|는)?\s*없"
)
# "X, not Y" contrast: the Korean is X보다는 Y / X 대신 Y (아니라 is already counted).
_EN_CONTRAST_NOT_RE = re.compile(r",\s*(?:and\s+)?not\s+(?!only\b)[A-Za-z]")
_KO_INSTEAD_OF_RE = re.compile(r"[가-힣]보다는?(?=\s)|대신(?![가-힣])")
# 쉽지 않다 ("not easy") is English "challenging / difficult / hard".
_KO_NOT_EASY_RE = re.compile(r"쉽지\s*(?:는|도)?\s*않")
_EN_HARD_RE = re.compile(r"\b(?:challeng(?:e|es|ed|ing)|difficult|hard|tough|tricky|demanding)\b", re.IGNORECASE)
# 미달 / 못 미치다 ("fall short of") is English "below / short of / under".
_KO_FALLS_SHORT_RE = re.compile(r"미달|미치지\s*(?:는|도)?\s*(?:못|않)|못\s*미(?:치|칩|쳐|쳤)")
_EN_COMPARATIVE_BELOW_RE = re.compile(r"\b(?:below|under|less\s+than|lower\s+than)\b", re.IGNORECASE)
_EN_SHORT_OF_RE = re.compile(
    r"\b(?:short\s+of|shy\s+of|shortfalls?|fall(?:s|ing)?\s+short|fell\s+short|fail(?:s|ed|ure)?|lack(?:s|ed|ing)?|"
    r"insufficient|inadequate|deficien\w+|sub-?standard|out\s+of\s+spec)\b",
    re.IGNORECASE,
)
_NUMBER_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
# A clause ends at . ! ? ; or a comma that does not lead into a relative clause or
# a conjunction ("..., which was below ..." continues the same clause).
_CLAUSE_END_RE = re.compile(
    r"[.!?;]\s+|,\s+(?!(?:which|that|and|but|while|although|though|yet|so)\b)", re.IGNORECASE)
_BACK_REFERENCE_RE = re.compile(
    r"^\W*(?:(?:while|although|though|but|and|yet)\s+)?(?:this|it|that)\b", re.IGNORECASE)


def _below_is_numerically_consistent(match: re.Match, text: str) -> bool:
    """"2.2% ... below ... 1.5%" states a false comparison; only a consistent
    one can be the faithful wording of 못 미치다. Undecidable counts as consistent."""
    ends = [m.end() for m in _CLAUSE_END_RE.finditer(text, 0, match.start())]
    start = ends[-1] if ends else 0
    left = _NUMBER_TOKEN_RE.findall(text[start:match.start()])
    if not left and ends and _BACK_REFERENCE_RE.match(text[start:match.start()]):
        # "Bore diameter is 1.51. While this is still below ..." -- the number
        # belongs to the previous clause.
        left = _NUMBER_TOKEN_RE.findall(text[(ends[-2] if len(ends) >= 2 else 0):start])
    right = _NUMBER_TOKEN_RE.findall(text[match.end():match.end() + 40])
    if not left or not right:
        return True
    return Decimal(left[-1]) < Decimal(right[0])


# Korean "-없이" adverbs that English words positively: 상관없이/관계없이
# "regardless", 틀림없이 "surely", 끊임없이 "continuously", 변함없이 "always",
# 어쩔 수 없이 "unavoidably". Each contributes one 없 to the Korean count while
# its natural English has no operator. Adverb forms only: the predicate
# ("상관없다") keeps its operator in English, so it stays counted.
# Korean 빼고/제외하고/생략하고 ("leaving out X") is English "without X".
_KO_LEAVING_OUT_RE = re.compile(
    r"빼(?:고|서|며|면|는|고서)|뺀|제외(?:하고|한|하면|하여|해서|하고서)|생략(?:하고|한|하면|해서)"
)
_EN_WITHOUT_RE = re.compile(r"\bwithout\b", re.IGNORECASE)
_KO_UNAWARENESS_PREFACE_RE = re.compile(r"^\s*무의식(?:간[에의]|중에|적으로)(?=\s)")
_EN_UNAWARENESS_PREFACE_RE = re.compile(
    r"^\s*without\s+(?:reali[sz]ing\s+it|being\s+aware\s+of\s+it)\s*,\s*",
    re.IGNORECASE,
)


def has_walking_condition(text: str) -> bool:
    # 시간을 걸으면 means walking for a duration. 시간이 걸리면 means taking time.
    return bool(re.search(r"(?:시간|분)을\s*걸으면(?![가-힣])", text))


def _has_korean_unawareness_preface(text: str) -> bool:
    # 간의 is the attested ASR substitution for the initial adverb 간에.
    return bool(_KO_UNAWARENESS_PREFACE_RE.match(text))

_KO_LEXICAL_NEGATIVE_ADVERB_RE = re.compile(
    r"(?:(?:상관|관계|틀림|끊임|변함|빠짐|거침|다름|어김|한)|(?:어쩔\s*수|쉴\s*새))\s*없이"
)


def _lexicalised_polarity(en_text: str, ko_text: str) -> tuple[int, int]:
    """(English, Korean) negation operators the OTHER language words instead."""
    en_optional = min(len(_EN_NO_PROBLEM_RE.findall(en_text)), len(_KO_ALL_CLEAR_RE.findall(ko_text)))
    if _EN_CONTRAST_NOT_RE.search(en_text) and _KO_INSTEAD_OF_RE.search(ko_text):
        en_optional += 1
    en_optional += min(len(_EN_WITHOUT_RE.findall(en_text)), len(_KO_LEAVING_OUT_RE.findall(ko_text)))
    ko_optional = min(len(_KO_NOT_EASY_RE.findall(ko_text)), len(_EN_HARD_RE.findall(en_text)))
    ko_optional += len(_KO_LEXICAL_NEGATIVE_ADVERB_RE.findall(ko_text))
    shortfalls = len(_KO_FALLS_SHORT_RE.findall(ko_text))
    if shortfalls:
        words = len(_EN_SHORT_OF_RE.findall(en_text)) + sum(
            1 for m in _EN_COMPARATIVE_BELOW_RE.finditer(en_text)
            if _below_is_numerically_consistent(m, en_text)
        )
        ko_optional += min(shortfalls, words)
    return en_optional, ko_optional


def _without_abandoned_negative(en_text: str, ko_text: str) -> str:
    # A discarded "not" in sentence one can mask an invented negative in
    # sentence two. Require an aligned, explicit Korean inability first.
    restart = re.search(r"\b(?:is|are)\s+not\s*(?:\.{3}|…|,)\s*(?=cannot\s+[a-z])", en_text, re.I)
    if not restart:
        return en_text
    en = re.split(r"(?<!\.)\.\s+", en_text)
    ko = re.split(r"(?<!\.)\.\s+", ko_text)
    if (len(en) == len(ko) == 2 and restart.end() < len(en[0])
            and _en_flip_bounds(en[0]) == (2, 2)
            and _en_flip_bounds(en[1]) == (0, 0)
            and _ko_flip_bounds(ko[0]) == (1, 1)
            and re.search(r"\s수\s*없(?:습니다|어요|다고\s*생각합니다)$", ko[0])):
        return en_text[:restart.start()] + en_text[restart.end():]
    return en_text


def _flip_bounds_with_idioms(en_text: str, ko_text: str) -> tuple[tuple[int, int], tuple[int, int]]:
    if _EN_OH_NO_RE.search(en_text):
        en_text, ko_text = _EN_OH_NO_RE.sub(" oh ", en_text), _KO_OH_NO_RE.sub(" ", ko_text)
    en_low, en_high = _en_flip_bounds(en_text)
    ko_low, ko_high = _ko_flip_bounds(ko_text)
    en_optional, ko_optional = _lexicalised_polarity(en_text, ko_text)
    if (en_low == en_high == 2 and ko_high == 1
            and _EN_REPEATED_UNCERTAINTY.search(en_text) and _KO_UNCERTAINTY_END.search(ko_text)):
        en_optional += 1
    if (en_low == en_high == 2 and ko_low == ko_high == 1
            and _EN_NEGATIVE_RESTART.search(en_text) and _KO_INABILITY_END.search(ko_text)):
        en_optional += 1
    return (max(0, en_low - en_optional), en_high), (max(0, ko_low - ko_optional), ko_high)


def _negation_flipped(
    en_bounds: tuple[int, int],
    ko_bounds: tuple[int, int],
    optional: int,
    english_may_repeat: bool = False,
) -> bool:
    """True only when the two sides CANNOT be describing the same polarity.

    Each side contributes an interval of how many polarity operators it may be
    stating, and `optional` widens the Korean side by the "밖에 안/못/없" idioms,
    whose English legitimately carries a negation or does not. A flip is
    declared only when the intervals are DISJOINT -- i.e. no reading of either
    side agrees with any reading of the other. When they overlap the validator
    abstains, because a false flip destroys a correct translation while a missed
    one is a quality loss the meeting can still hear.

    This is strictly weaker than the exact-count comparison it replaced and
    strictly stronger than nothing: every count pair the old check accepted is
    still accepted (the old counts lie inside these intervals), and a genuinely
    dropped or added negation on the UNAMBIGUOUS surface still has disjoint
    intervals and still fails.
    """
    en_low, en_high = en_bounds
    ko_low, ko_high = ko_bounds
    # ko-en only: Korean that does state a negation, with English stating at
    # least as many, is not a flip -- the English may legitimately repeat the
    # one Korean negation ("못 봤잖아" -> "You haven't ... haven't ..."). A flip
    # is a negation that disappears or appears from zero. In en-ko the same
    # surplus is a DROPPED Korean negation, so it stays a flip there.
    if english_may_repeat and ko_low >= 1 and en_low >= ko_high:
        return False
    return not (en_low <= ko_high + optional and ko_low <= en_high)


# C3a high-risk invented-detail guards. Every target regex requires an
# explicit target-language semantic marker (시, currency word/symbol, job
# title), while every source regex is intentionally broad so uncertainty
# abstains instead of rejecting a possibly-correct translation.
_EN_CLOCK_SOURCE_RE = re.compile(
    r"\b(?:at|by|before|after|around)\s+\d{1,2}(?::\d{2})?\b|"
    r"\b\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)\b|"
    r"\bo['’]?clock\b|\b(?:morning|afternoon|evening|midnight|noon|time)\b",
    re.IGNORECASE,
)
_KO_CLOCK_SOURCE_RE = re.compile(
    r"\d{1,2}\s*시(?:\s*\d{1,2}\s*분)?|오전|오후|정오|자정|시간"
)
# First capture the complete Hangul continuation after a plausible clock/rank,
# then classify that continuation by MORPHEME STEM below.  A literal suffix
# list was both incomplete (``7시쯤이었습니다`` escaped) and too tempting to
# widen indiscriminately (which would recreate the ``3시간``/``6시그마`` false
# positives). Unknown lexical continuations make the hard validator abstain.
_KO_CLOCK_OUTPUT_RE = re.compile(
    r"(?<![0-9A-Za-z가-힣])"
    r"(?:(?:약|오전|오후|밤|새벽|아침|저녁|낮)\s*)?"
    r"\d{1,2}\s*시(?:\s*\d{1,2}\s*분)?"
    r"(?P<tail>[가-힣]*)"
)
_EN_CLOCK_OUTPUT_RE = re.compile(
    # A bare preposition + number is not time-specific: manufacturing English
    # routinely says "out by 0.08 mm" and "hold at 50 kPa". Require a clock
    # colon, AM/PM, or o'clock on the TARGET side; broader source cues merely
    # suppress rejection and are safe to over-match.
    r"\b(?:at|by|before|after|around)\s+\d{1,2}:\d{2}\b|"
    r"\b\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)\b|\bo['’]?clock\b",
    re.IGNORECASE,
)
_EN_CURRENCY_SOURCE_RE = re.compile(
    r"[$₩€£]|\b(?:usd|krw|eur|gbp|dollars?|won|euros?|pounds?|currency|budget|cost|price)\b",
    re.IGNORECASE,
)
_KO_CURRENCY_SOURCE_RE = re.compile(
    r"[$₩€£]|(?:\d[\d,.]*\s*(?:원|달러|유로|파운드))|(?:예산|비용|가격|금액)"
)
_KO_CURRENCY_OUTPUT_RE = re.compile(
    r"[$₩€£]|(?:\d[\d,.]*\s*(?:원|달러|유로|파운드))|\b(?:USD|KRW|EUR|GBP)\b",
    re.IGNORECASE,
)
_EN_CURRENCY_OUTPUT_RE = re.compile(
    r"[$₩€£]|\b(?:USD|KRW|EUR|GBP)\b|\d[\d,.]*\s*(?:dollars?|won|euros?|pounds?)\b",
    re.IGNORECASE,
)
_EN_PERSON_RANK_SOURCE_RE = re.compile(
    r"\b(?:manager|director|president|vice president|team lead|leader|"
    r"assistant manager|general manager|section chief|department head)\b",
    re.IGNORECASE,
)
_ROMANIZED_BUJANG_RE = re.compile(r"\b[A-Za-z][A-Za-z'-]+[ \t]+Bujang\b", re.IGNORECASE)
_KO_PERSON_RANK_OUTPUT_RE = re.compile(
    r"(?<![가-힣])(?P<name>[가-힣]{1,3})\s*"
    r"(?P<rank>과장|부장|팀장|이사|상무|전무|사장)"
    r"(?P<tail>[가-힣]*)"
)

# Case particles may chain (에게+는, 에서+는).  Copulas are different: once an
# unambiguous copula stem is present, subsequent Hangul is inflection and may
# vary freely.  Crucially, a bare 이 is NOT accepted as a copula stem, so
# lexical continuations such as 이름 do not become titles/times by prefix.
_KO_CASE_PARTICLE_CHAIN_RE = re.compile(
    r"(?:(?:에게서|에게|께서|에서|으로|부터|까지|마다|에|로|의|과|와|도|"
    r"은|는|을|를|이|가))+$"
)
# Productive noun-predicate STEM CLASSES, not complete surface endings. The
# first branch is the copula 이- plus the broad initial class of its Korean
# inflections; the second is the contracted/zero-copula first syllable. Once a
# grammatical stem is established, the remaining Hangul is free inflection.
# Lexical collisions such as 시간/시그마/시장/시작/시리즈 do not begin with
# one of these stems and therefore abstain.
_KO_COPULA_INFLECTION_RE = re.compile(
    r"(?:이[었라다죠세고며니지겠에어잖]|[인일입였예네죠야면거라])[가-힣]*$"
)

# Copied from learning/mine.py's deliberately conservative name heuristic.
# Keeping this local avoids making the shipping translation validator depend on
# a development-only mining module. A title is person evidence only after this
# name shape succeeds.
_KO_COMMON_SURNAMES = frozenset(
    "김 이 박 최 정 강 조 윤 장 임 한 오 서 신 권 황 안 송 유 홍 전 고 "
    "문 손 양 배 백 허 남 심 노 하 곽 성 차 주 우 구".split()
)
_KO_ATTACHED_CASE_OR_TOPIC = (
    "에게서", "한테서", "에게", "한테", "께서", "에서", "으로", "은", "는",
    "이", "가", "을", "를", "의", "도", "과", "와",
)
_KO_RANK_PARTICLE_CHAIN_RE = re.compile(
    r"(?:(?:에게서|한테서|에게|한테|께서|께|이랑|랑|에서|으로|은|는|"
    r"이|가|을|를|의|도|과|와))+$"
)


def _looks_like_conservative_ko_name(token: str) -> bool:
    """Common-surname name evidence, excluding visibly case-marked nouns."""
    if token in _KO_COMMON_SURNAMES:
        return True
    if not (2 <= len(token) <= 3 and token[0] in _KO_COMMON_SURNAMES):
        return False
    return not any(
        len(token) > len(particle) and token.endswith(particle)
        for particle in _KO_ATTACHED_CASE_OR_TOPIC
    )


def _ko_tail_is_grammatical(
    tail: str,
    *,
    detachable_markers: tuple[str, ...] = (),
) -> bool:
    """Whether a captured Hangul continuation begins with known grammar.

    Clock-only approximation markers (쯤/경) may stand alone or precede a case
    particle/copula.  Everything after an accepted copula STEM is inflection;
    everything else must be a complete chain of known particles.
    """
    candidates = [tail]
    candidates.extend(
        tail[len(marker):]
        for marker in detachable_markers
        if tail.startswith(marker)
    )
    return any(
        not candidate
        or _KO_CASE_PARTICLE_CHAIN_RE.fullmatch(candidate) is not None
        or _KO_COPULA_INFLECTION_RE.fullmatch(candidate) is not None
        for candidate in candidates
    )


def _has_ko_clock_output(text: str) -> bool:
    return any(
        _ko_tail_is_grammatical(
            match.group("tail"), detachable_markers=("쯤", "경")
        )
        for match in _KO_CLOCK_OUTPUT_RE.finditer(text)
    )


def _has_ko_person_rank_output(text: str, *, declared_rank: str | None = None) -> bool:
    for match in _KO_PERSON_RANK_OUTPUT_RE.finditer(text):
        if match.group("rank") == declared_rank:
            continue
        if not _looks_like_conservative_ko_name(match.group("name")):
            continue
        tail = match.group("tail")
        # Once a credible name + title + honorific 님 is established, every
        # continuation is an honorific inflection (님이세요/님께서/...).
        if tail.startswith("님"):
            return True
        if (not tail
                or _KO_RANK_PARTICLE_CHAIN_RE.fullmatch(tail) is not None
                or _KO_COPULA_INFLECTION_RE.fullmatch(tail) is not None):
            return True
    return False

_KO_DANGLING_TARGET_RE = re.compile(
    r"(?:그리고|하지만|그러나|또는|및|가장|위해|대한|위한)\s*[.?!…]*$"
)
_EN_DANGLING_TARGET_RE = re.compile(
    r"\b(?:and|or|but|because|the|to|for|with|of|in|at|by)\s*[.?!…]*$",
    re.IGNORECASE,
)


def detect_truncated_output(
    output: str,
    direction: str,
    *,
    done_reason: str | None = None,
) -> bool:
    """Conservative truncation risk marker for review/evaluation tooling.

    Runtime `done_reason="length"` is definitive and is rejected directly by
    translate.py. Without runtime metadata, flag only a small closed set of
    dangling target-language function words. This marker is observational and
    does not itself hard-reject a candidate.
    """
    if done_reason == "length":
        return True
    text = (output or "").strip()
    if not text:
        return False
    if direction == "en-ko":
        return bool(_KO_DANGLING_TARGET_RE.search(text))
    if direction == "ko-en":
        return bool(_EN_DANGLING_TARGET_RE.search(text))
    return False


def _has_en_negation(text: str) -> bool:
    return _en_negation_count(text) > 0


def _has_ko_negation(text: str) -> bool:
    return _ko_negation_count(text) > 0


def is_untranslated_final(source: str, output: str, direction: str) -> bool:
    """True when a user-visible final is not actually a translation of a
    meaningful source: the untranslated sentinel, or a same-language echo of the
    source. Lets the recording/metrics path COUNT these as failures rather than
    logging them as if they were real translations (P0-6 follow-up audit)."""
    out = (output or "").strip()
    if not out:
        return True
    if out == UNTRANSLATED_SENTINEL or out.strip(".…·⋯ ") == "":
        return has_meaningful_source(source)
    # 2026-08-07 (Phase 4a). The echo test below is exact-after-normalisation,
    # and a passthrough almost never IS exact: the saved rows this label was
    # built to catch are prefixes, cap-cut truncations and protected-term
    # restorations of the source, every one of which normalises differently and
    # was therefore tagged as a good translation. For ko-en the question does
    # not need the source at all -- an English final still made of Hangul is
    # not one. Same rule and the same 0.15 floor as the `korean_passthrough`
    # validator, which the label had no access to because it runs on a path
    # `validate_translation_output` never reaches.
    if direction == "ko-en":
        hangul = len(_HANGUL_RE.findall(out))
        alpha = sum(1 for ch in out if ch.isalpha())
        if alpha >= 4 and hangul / max(alpha, 1) > 0.15:
            return True
    src_norm = _norm_for_echo(source)
    return (bool(src_norm) and _norm_for_echo(out) == src_norm
            and not _unchanged_output_is_invariant(source, out))


_EN_COUNT_LOWER_BOUND_RE = re.compile(
    rf"\b(?:more\s+than|over|greater\s+than|in\s+excess\s+of)\s+"
    rf"(\d+(?:,\d{{3}})*(?:\.\d+)?|{_EN_NUMBER_RUN})(?![\w.,]\d|\w)",
    re.IGNORECASE,
)
_EN_ITEM_MINIMUM_RE = re.compile(
    rf"\b(?:at\s+least|no\s+fewer\s+than|a\s+minimum\s+of)\s+"
    rf"(\d+(?:,\d{{3}})*|{_EN_NUMBER_RUN})(?![\w.,]\d|\w)",
    re.IGNORECASE,
)


def _mandarin_count_lower_bound_dropped(source: str, output: str) -> bool:
    source_bounds = Counter(mandarin_count_lower_bounds(source))
    if not source_bounds:
        return False
    output_bounds = Counter(
        _number(surface) or _english_number_run_value(surface)
        for surface in _EN_COUNT_LOWER_BOUND_RE.findall(output)
    )
    return bool(source_bounds - output_bounds)


# "the 15th may be difficult": a lowercase "may" before a verb is the modal, not
# May the month. Layer A reads it as the date May 15th, which both invents a
# month and eats the plain day number. Same-length replacement keeps offsets.
_EN_MODAL_MAY_RE = re.compile(
    r"(?<=[a-z0-9])(\s+)may(?=\s+(?:be|not|have|need|take|require|cause|also|still|vary|help|"
    r"involve|include|affect|become|get|come|mean|result|lead|delay|change|slip|arrive|ship|"
    r"run|go|work|fail|pass)\b)"
)


def _mask_modal_may(text: str) -> str:
    return _EN_MODAL_MAY_RE.sub(lambda m: f"{m.group(1)}can", text or "")


# 오일 is "oil" (오일 씰, 오일이 흘러내려서) and also Sino-Korean 오(5)+일(day), so
# Layer A reads every spoken "오일" as the 5th / 5 days and a correct translation
# that says "oil" is rejected for dropping a number that was never stated. Mask it
# only on POSITIVE evidence from the other side: the English names oil, and
# states no 5 that the reading could have meant. Same-length replacement keeps
# offsets; 오일 with no oil in the English still reports the dropped value.
_KO_OIL_RE = re.compile(r"오일")
_EN_OIL_RE = re.compile(r"\b(?:oils?|oily|lubricants?|lubrication|lube|grease)\b", re.IGNORECASE)
_EN_FIVE_RE = re.compile(r"\b(?:5|five|fifth)\b|(?<!\d)5(?:st|nd|rd|th)\b", re.IGNORECASE)


def _mask_oil_homograph(source: str, out: str, direction: str) -> tuple[str, str]:
    if direction == "ko-en":
        korean, english = source, out
    elif direction == "en-ko":
        korean, english = out, source
    else:
        return source, out
    if (
        "오일" not in (korean or "")
        or not _EN_OIL_RE.search(english or "")
        or _EN_FIVE_RE.search(english or "")
    ):
        return source, out
    masked = _KO_OIL_RE.sub("기름", korean)
    return (masked, out) if direction == "ko-en" else (source, masked)


def _deterministic_translation_failures(
    source: str,
    output: str,
    direction: str,
) -> list[str]:
    """Run only the validator's declared deterministic checks.

    This function deliberately does not claim that an empty failure list proves
    arbitrary semantic equivalence.  Callers that need a safety result should
    use :func:`translation_safety_report`, which represents that unsupported
    Layer C scope explicitly.
    """
    failures: list[str] = []
    out = (output or "").strip()
    if not out:
        failures.append("empty")
        return failures
    low = out.lower()
    if contains_placeholder_residue(out) or _BRACKET_RESIDUE_RE.search(out):
        failures.append("placeholder")
    if _ARROW_RESIDUE_RE.search(out):
        failures.append("arrow_residue")
    # sentinel-only output ("…"/"...") for a meaningful source is a non-
    # translation, not a valid candidate — retry rather than surface it.
    if out.strip(".…·⋯ ") == "" and has_meaningful_source(source):
        failures.append("sentinel_only")
    # Source echo: the model returned the source unchanged (no translation
    # happened). The script-specific passthrough checks below miss the case
    # where the source was mis-tagged into this direction (e.g. an English
    # filler routed ko->en), so its echo has no wrong-script signal.
    src_norm = _norm_for_echo(source)
    if (src_norm and _norm_for_echo(out) == src_norm
            and not _unchanged_output_is_invariant(source, out)):
        failures.append("source_echo")
    # Report/validate the direction predicted from BOTH sides of the candidate.
    # Previously, an English source accidentally routed as ko->en could emit an
    # English paraphrase and pass because the output script alone looked like
    # the requested English target.  Independent source evidence closes that
    # hole while leaving invariant-only and genuinely mixed text unclassified.
    if translation_direction_report(source, out, direction)["matches_requested"] is False:
        failures.append("direction_mismatch")
    if direction == "zh-en":
        source_revisions = _ZH_REVISION_LETTER.findall(source)
        if source_revisions and source_revisions != [
            (prefix or suffix).upper() for prefix, suffix in _EN_REVISION_LETTER.findall(out)
        ]:
            failures.append("mandarin_revision_mismatch")
    # 2026-08-06 audit (E-6): the raw texts are handed to the aligner so it can
    # tell a Korean numeral-classifier ("120개" for a bare English "120 total")
    # apart from a hallucinated quantity. Facts alone cannot: the English side
    # states the value with no unit at all, so it is not a fact to align
    # against. See layer_a._CLASSIFIER_UNITS.
    component_counts = direction in {"en-ko", "ko-en"}
    layer_source, layer_out = _mask_oil_homograph(
        _mask_modal_may(source), _mask_modal_may(out), direction
    )
    source_facts = extract_layer_a(layer_source, component_counts=component_counts)
    output_facts = extract_layer_a(layer_out, component_counts=component_counts)
    layer_a_alignment = align_layer_a(
        source_facts,
        output_facts,
        source_text=layer_source,
        output_text=layer_out,
    )
    layer_a_alignment = _reconcile_alignment_by_value(
        layer_a_alignment, source_facts, output_facts, layer_source, layer_out,
    )
    failures.extend(layer_a_alignment["failures"])
    # Number preservation: every ASCII number in the source must survive into
    # the output. Catches a dropped/changed quantity ("3 bar" -> "pressure").
    # 2026-07-26 (audit MT-03): a correct ko-en translation legitimately
    # re-renders small source numbers as month names ("7월" -> "July") or
    # spelled ordinals ("3차" -> "third"), which the raw digit-string
    # comparison flagged as number_dropped — a false hard-reject that forced
    # a blocking strict retry (2x latency) on every date/count sentence. The
    # Decimal quantities allow formatting changes within recognized quantity
    # spans. The typed comparison above still protects their values and units.
    # The separate spelled-out number fallback below keeps its existing scope.
    source_scalar, output_scalar = _single_scalar(source), _single_scalar(out)
    scalar_pair = (
        source_scalar is not None and output_scalar is not None
        and source_scalar[0] == output_scalar[0]
    )
    if scalar_pair and source_scalar[1] != output_scalar[1]:
        failures.append("number_dropped")
    src_nums = _numbers_in(source, source_facts.quantities, source_facts.part_ids)
    # A cardinal spelled as a word and bound to a counted noun ("three pallets",
    # "세 개월") is a number the digit scan above cannot see; it must survive too.
    spoken_nums = (
        _spoken_quantities(source, direction == "en-ko") if direction in {"en-ko", "ko-en"} else []
    )
    if (src_nums or spoken_nums) and not scalar_pair:
        out_nums = set(_numbers_in(out, output_facts.quantities, output_facts.part_ids))
        out_equiv = _number_words_in(out) if direction in {"ko-en", "zh-en"} else set()
        if direction == "zh-en":
            out_equiv.update(str(date.month) for date in output_facts.dates)
        if direction == "en-ko":
            out_equiv.update(q.value for q in output_facts.quantities if q.language == "ko" and q.unit == "개")
            # "3 pallets" -> "세 팔레트": the same value in Korean numerals.
            out_equiv.update(
                mention.value for mention in _numeric_mentions(out)
                if not mention.is_ordinal
            )
            # "3rd" -> "세 번째": an ordinal may stand in for an ordinal only.
            source_ordinals = {m.value for m in _numeric_mentions(source) if m.is_ordinal}
            out_equiv.update(
                mention.value for mention in _numeric_mentions(out)
                if mention.is_ordinal and mention.value in source_ordinals
            )
            source_dates = {
                (date.month, date.day) for date in source_facts.dates
            }
            out_equiv.update(
                str(monthrange(2025, month)[1])
                for match in _KO_MONTH_END_RE.finditer(out)
                if (month := int(match.group("month"))) != 2
                and (month, monthrange(2025, month)[1]) in source_dates
            )
        source_short_years = _ko_short_years_in(source) if direction == "ko-en" else {}
        output_short_years = _ko_short_years_in(out) if direction == "en-ko" else {}

        # "월 1회" -> "monthly": a count of one per period is the adverb itself.
        frequency_one = bool(
            direction == "ko-en" and _KO_FREQUENCY_COUNT_RE.search(source)
            and _EN_FREQUENCY_RE.search(out)
        )

        def _preserved(n: str) -> bool:
            if n in out_nums:
                return True
            if n == "1" and frequency_one:
                return True
            if (n == "1" and direction == "ko-en" and _KO_FIRST_STAGE_RE.search(source)
                    and _EN_INITIAL_RE.search(out)):
                return True  # 1차 report -> "initial" report
            # Korean speech abbreviates contemporary calendar years (24년);
            # English naturally expands them (2024). Accept only a 년-bound
            # surface, in either translation direction.
            if direction == "ko-en" and source_short_years.get(n) in out_nums:
                return True
            if direction == "en-ko" and len(n) == 4 and n.startswith("20"):
                return output_short_years.get(n[2:]) == n
            if n in out_equiv:
                return True
            # 오후/저녁/밤 4시 -> "16:20": the 24-hour clock reading.
            if (direction == "ko-en" and n.isdigit() and 1 <= int(n) <= 11
                    and str(int(n) + 12) in out_nums
                    and re.search(rf"(?:오후|저녁|밤)\s*{n}\s*시", source)):
                return True
            if "." in n or len(n) >= 3:
                return False  # decimals/large quantities: exact word value only
            return False

        spoken_lost = bool(spoken_nums) and not (
            (_KO_VAGUE_RE if direction == "en-ko" else _EN_VAGUE_RE).search(out)
        ) and any(n not in out_nums and n not in _values_stated(out) for n in spoken_nums)
        if (
            any(not _preserved(n) for n in src_nums)
            or spoken_lost
            or _bare_negative_values(source) != _bare_negative_values(out)
        ):
            failures.append("number_dropped")
    if (
        direction == "zh-en"
        and "number_dropped" not in failures
        and _mandarin_count_lower_bound_dropped(source, out)
    ):
        failures.append("number_dropped")
    if direction == "zh-en":
        minimums = Counter(mandarin_item_minimums(source))
        if minimums:
            observed = Counter(
                _number(surface) or _english_number_run_value(surface)
                for surface in _EN_ITEM_MINIMUM_RE.findall(out)
            )
            if minimums - observed:
                failures.append("mandarin_count_minimum_dropped")
    if "number_dropped" not in failures and (
        _spoken_number_changed(source, out, direction)
        or _number_roles_exchanged(source, out, direction)
    ):
        failures.append("number_dropped")
    # Calendar-month preservation (see _month_multisets). Fires whenever the
    # source states a month and the output's months differ -- INCLUDING when
    # the output states none, which is how "9월 말까지" becomes "by the end of
    # this month" and quietly loses the delivery date. number_dropped is no
    # substitute: it is satisfied by any other 9 in the sentence.
    #
    # What this does NOT check is which event each month is attached to:
    # "초도품 7월, 양산 8월" mistranslated as "first article in August, mass
    # production in July" has the same multiset. Comparing order instead would
    # false-fire on ordinary clause reordering, so month-to-event binding stays
    # where the contract already puts it -- the uncertified Layer C dimension
    # predicate_attribute_association.
    src_months, out_months = _month_multisets(source, out, direction)
    if src_months and src_months != out_months:
        failures.append("month_mismatch")
    # Unit substitution ("3 bar" -> "3 watts"): a recognized source unit that
    # vanished from the output. SOFT — Korean sometimes transliterates units, so
    # this measures/deprioritizes rather than discarding the only candidate.
    src_units = _units_in(source, source_facts.quantities)
    if src_units and not (src_units & _units_in(out, output_facts.quantities)):
        failures.append("unit_dropped")
    # Assistant preamble is unconditional; only the help-OFFER openers are
    # excusable, and only by a source that actually offers help.
    if any(p in low for p in _ASSISTANT_PREAMBLE_PHRASES) or (
        any(p in low for p in _HELP_OFFER_PHRASES)
        and not _source_can_legitimately_translate_as_help(source, direction)
    ):
        failures.append("helper_phrase")
    if _has_repetition_loop(out):
        failures.append("repetition_loop")
    if _KANA_RE.search(out):
        failures.append("kana")
    if direction in {"en-ko", "ko-en"} and _FOREIGN_SCRIPT_RE.search(out):
        failures.append("wrong_script")
    if direction in {"zh-en", "zh-ko"} and _HAN_RE.search(out):
        failures.append("han")
    if direction == "en-ko":
        if _HAN_RE.search(out) and not _HAN_RE.search(source):
            failures.append("han")
        hangul = len(_HANGUL_RE.findall(out))
        letters = sum(1 for ch in out if ch.isalpha())
        if letters >= 6 and hangul / max(letters, 1) < 0.35:
            failures.append("low_hangul_ratio")
        # questionification = the model turned a STATEMENT into a question. Only
        # flag when the English source has no interrogative structure at all
        # (not merely a missing "?", which ASR routinely drops from real
        # questions). The bare "까요" substring is intentionally NOT checked — it
        # is a common polite suggestion ending (-을까요/-ㄹ까요) that legitimately
        # appears when translating a question whose "?" was lost.
        if not _looks_interrogative_en(source) and ("?" in out or "？" in out):
            failures.append("questionification")
        # "audit" must render as 심사/감사, never 안전검사 ("safety inspection").
        # Whitespace-insensitive: the model may emit "안전검사" without a space and
        # would otherwise slip past a literal "안전 검사" check.
        if "audit" in source.lower():
            out_nospace = re.sub(r"\s+", "", out)
            if "안전검사" in out_nospace:
                failures.append("audit_misuse")
        # C3a (2026-08-26): a bare item/quantity number must not be turned
        # into a clock time, currency amount, or invented Korean job title.
        # These are narrow target-pattern + absent-source-cue guards, not a
        # claim of general semantic equivalence.
        if (_has_ko_clock_output(out)
                and not _EN_CLOCK_SOURCE_RE.search(source)):
            failures.append("invented_time_of_day")
        if (_KO_CURRENCY_OUTPUT_RE.search(out)
                and not _EN_CURRENCY_SOURCE_RE.search(source)):
            failures.append("invented_currency")
        declared_rank = "부장" if _ROMANIZED_BUJANG_RE.search(source) else None
        if (_has_ko_person_rank_output(out, declared_rank=declared_rank)
                and not _EN_PERSON_RANK_SOURCE_RE.search(source)):
            failures.append("invented_person_detail")
    elif direction == "ko-en":
        # Korean passthrough: the model echoed Korean instead of producing
        # English. Flag when a meaningful fraction of the alphabetic content is
        # still Hangul so the retry ladder can recover it.
        hangul = len(_HANGUL_RE.findall(out))
        alpha = sum(1 for ch in out if ch.isalpha())
        if alpha >= 4 and hangul / max(alpha, 1) > 0.15:
            failures.append("korean_passthrough")
        if (_EN_CLOCK_OUTPUT_RE.search(out)
                and not _KO_CLOCK_SOURCE_RE.search(source)):
            failures.append("invented_time_of_day")
        if (_EN_CURRENCY_OUTPUT_RE.search(out)
                and not _KO_CURRENCY_SOURCE_RE.search(source)):
            failures.append("invented_currency")
    # Declared negation constructions are a HARD invariant. Compare operator
    # counts symmetrically so added negation and collapsed nested negation are
    # caught as well as a simple dropped "not". Unsupported semantic scope is
    # intentionally not claimed as a regex-level guarantee.
    # Each side is an INTERVAL, not a count: Korean attached 안/못 is not always
    # polarity (see the three-valued note above _KO_ATTACHED_AN_RE) and the
    # Korean "only" idiom's English legitimately carries a negation or does not.
    # negation_flip fires only when the intervals cannot be reconciled.
    if direction in {"en-ko", "ko-en"}:
        en_text, ko_text = (source, out) if direction == "en-ko" else (out, source)
        polarity_en_text = _without_numeric_bound_negations(en_text, ko_text)
        if (direction == "ko-en" and has_walking_condition(ko_text)
                and re.search(r"\b(?:(?:if|when)\s+it\s+(?:takes|took)|spending)\b", en_text, re.I)
                and not re.search(r"\b(?:walk\w*|stroll\w*|hike|hiking|on foot)\b", en_text, re.I)):
            failures.append("walking_condition_dropped")
        if direction == "ko-en" and _has_korean_unawareness_preface(ko_text):
            # Only the matched introductory adverb is outside the main clause's polarity.
            polarity_en_text = _EN_UNAWARENESS_PREFACE_RE.sub("", polarity_en_text, count=1)
        if direction == "en-ko":
            polarity_en_text = _without_abandoned_negative(polarity_en_text, ko_text)
        conditional_flip = _conditional_negation_flipped(polarity_en_text, ko_text)
        if (direction == "ko-en" and prohibits_use_until_completion(ko_text)
                and _use_until_completion_reversed(en_text)):
            failures.append("negation_flip")
        elif _EN_REPEATED_UNCERTAINTY.search(en_text) and _KO_DENIED_UNCERTAINTY.search(ko_text):
            failures.append("negation_flip")
        elif _KO_PROBLEM_EXISTS_RE.fullmatch(ko_text.strip()) and _EN_FINE_RE.fullmatch(en_text.strip()):
            failures.append("negation_flip")
        elif conditional_flip is True or (conditional_flip is None and _negation_flipped(
            *_flip_bounds_with_idioms(polarity_en_text, ko_text),
            _ko_only_idiom_count(ko_text),
            english_may_repeat=direction == "ko-en",
        ) and not _faithful_polarity_idiom(en_text, ko_text)):
            failures.append("negation_flip")
        if _comparable_weekdays_changed(
            english_weekday_cutoffs(en_text), _korean_weekday_cutoffs(ko_text)
        ):
            failures.append("bilingual_weekday_cutoff_changed")
        en_facts, ko_facts = (source_facts, output_facts) if direction == "en-ko" else (output_facts, source_facts)
        en_comparison = millimeter_comparison(en_text, en_facts.quantities, "en")
        ko_comparison = millimeter_comparison(ko_text, ko_facts.quantities, "ko")
        if (en_comparison and ko_comparison and en_comparison != ko_comparison
                and {en_comparison, ko_comparison} & {"longer", "shorter"}):
            failures.append("length_comparison_changed")
        if _measurement_threshold_changed(en_text, en_facts.quantities, ko_text, ko_facts.quantities) or (
            _unless_threshold_changed(en_text, ko_text)
        ):
            failures.append("conditional_threshold_changed")
        source_language, target_language = direction.split("-")
        if (any(quantity.unit == "sccm" for quantity in source_facts.quantities)
                and names_leak_rate(source, source_language) and not names_leak_rate(out, target_language)):
            failures.append("leak_rate_dropped")
    if direction in {"zh-en", "zh-ko"}:
        observed = english_weekday_cutoffs(out) if direction == "zh-en" else _korean_weekday_cutoffs(out)
        if _comparable_weekdays_changed(mandarin_weekday_cutoffs(source), observed):
            failures.append("mandarin_weekday_cutoff_changed")
    if direction in {"en-ko", "ko-en", "zh-en", "zh-ko"} and not (
        "bilingual_weekday_cutoff_changed" in failures or "mandarin_weekday_cutoff_changed" in failures
    ):
        source_language, target_language = direction.split("-")
        source_days = weekday_names(source, source_language)
        if source_days and _comparable_weekdays_changed(source_days, weekday_names(out, target_language)):
            failures.append("weekday_changed")
    if _relative_date_changed(source, out, direction):
        failures.append("relative_date_changed")
    length_ratio = 5.0 if direction == "zh-en" else 3.5
    if len(out) > max(80, len(source) * length_ratio):
        failures.append("length_blowup")
    return failures


_RECOGNIZED_SEMANTIC_FAILURES = frozenset({
    "audit_misuse",
    "negation_flip",
    "questionification",
})

# These dimensions cannot be certified by the regex/surface validator.  Keep
# the state machine intentionally small and closed: adding a semantic checker
# later must change this contract and provide independently validated evidence;
# an empty deterministic failure list can never silently turn these into pass.
_UNSUPPORTED_LAYER_C_DIMENSIONS = (
    "actor_action_association",
    "commitment_and_modality",
    "omission_and_addition",
    "predicate_attribute_association",
    "unrestricted_negation_scope",
)


# S0.006 -- Layer C unresolved/defer policy.
#
# Which uncertified semantic dimension each kind of high-risk content depends
# on. The point is NOT to check these dimensions (the deterministic validator
# provably cannot); it is to say out loud, per utterance, that a dimension this
# particular line's meaning DEPENDS ON was never certified -- so downstream
# policy defers to a human instead of reading "no regex failed" as "verified".
#
# Keyed by risk marker -> the dimensions whose failure would silently corrupt
# that marker's meaning.
_HIGH_RISK_DIMENSION_DEPENDENCIES = {
    # A spec value only means anything if it stayed attached to the right
    # attribute and the right part.
    "quantity": ("predicate_attribute_association", "omission_and_addition"),
    "tolerance": ("predicate_attribute_association", "omission_and_addition"),
    # A date is a commitment; "we will ship by the 5th" vs "we shipped on the
    # 5th" turns on modality the validator cannot read.
    "date": ("commitment_and_modality", "omission_and_addition"),
    # Kind is unresolved: retain the dependencies of both date and duration.
    "day_reference": (
        "predicate_attribute_association", "commitment_and_modality", "omission_and_addition",
    ),
    # A possible nonnumeric reading is observed, never selected or certified.
    "lexical_ambiguity": ("omission_and_addition",),
    "part_id": ("actor_action_association", "omission_and_addition"),
    # An instruction with an actor is where actor/action swaps do real damage
    # ("you inspect it" vs "we inspect it").
    "directive": ("actor_action_association", "commitment_and_modality"),
    # Negation outside the declared Layer B pattern library.
    "undeclared_negation": ("unrestricted_negation_scope",),
}

# Surface markers for the "directive" risk class: an obligation/instruction is
# being expressed. Deliberately small and explicit -- an over-broad matcher
# would defer everything and make the signal useless.
_EN_DIRECTIVE_RE = re.compile(
    r"(?<![A-Za-z])(?:must|shall|should|need(?:s)? to|have to|has to|required "
    r"to|make sure|ensure|do not|don't|never|always)(?![A-Za-z])",
    re.IGNORECASE,
)
_KO_DIRECTIVE_RE = re.compile(
    r"(?:해야|하셔야|하십시오|하세요|하지\s*마|말아야|반드시|꼭|필수|"
    r"금지|절대)"
)


def _high_risk_markers(source: str, direction: str, layer_a: dict) -> list[str]:
    """Which high-risk content classes this utterance actually contains."""
    markers: list[str] = []
    facts = layer_a.get("source", {}) or {}
    if facts.get("quantities"):
        markers.append("quantity")
    if facts.get("tolerances"):
        markers.append("tolerance")
    if facts.get("dates"):
        markers.append("date")
    if facts.get("day_references"):
        markers.append("day_reference")
    if facts.get("lexical_ambiguities"):
        markers.append("lexical_ambiguity")
    if facts.get("part_ids"):
        markers.append("part_id")
    if _EN_DIRECTIVE_RE.search(source) or _KO_DIRECTIVE_RE.search(source):
        markers.append("directive")
    return markers


def layer_c_defer_policy(
    source: str,
    direction: str,
    layer_a: dict,
    negation_state: str,
    semantic_dimensions: dict,
) -> dict:
    """Decide whether this utterance must be deferred to human review.

    S0.006's acceptance is "no fake deterministic pass". The failure mode being
    designed out is the seductive one: the deterministic validator returns no
    failures, and the product presents that as "translation verified" even
    though the dimensions that actually carry this sentence's meaning were
    never checked at all.

    So: find the high-risk content this line contains, look up which
    uncertified dimensions its meaning depends on, and report those explicitly.
    An utterance with no high-risk markers is NOT thereby certified -- it is
    simply not flagged for deferral; `coverage_class` stays
    `semantic_unresolved` for every utterance regardless.
    """
    markers = _high_risk_markers(source, direction, layer_a)

    # Negation present but outside the declared pattern library is its own
    # risk: Layer B checked nothing, so scope is genuinely unknown.
    if negation_state == "not_applicable" and _undeclared_negation_present(
        source, direction
    ):
        markers.append("undeclared_negation")

    unresolved = []
    for marker in markers:
        for dimension in _HIGH_RISK_DIMENSION_DEPENDENCIES.get(marker, ()):
            state = (semantic_dimensions.get(dimension) or {}).get("state")
            if state != "uncertified":
                continue  # something genuinely certified it; not unresolved
            entry = {"risk": marker, "dimension": dimension}
            if entry not in unresolved:
                unresolved.append(entry)

    return {
        "unresolved_high_risk": unresolved,
        # `defer` is advisory to the policy layer, not an accept/reject verdict
        # on the translation -- the deterministic decision is separate.
        "defer_to_human_review": bool(unresolved),
        "risk_markers": markers,
    }


# Negation that the declared Layer B library does not model. `_en_negation_count`
# /`_ko_negation_count` cover the declared constructions; anything else that is
# clearly negative but uncounted means Layer B had no opinion.
_EN_LOOSE_NEGATION_RE = re.compile(
    r"(?<![A-Za-z])(?:no|not|n't|none|neither|nor|without|fail(?:s|ed)? to|"
    r"unable|cannot|can't)(?![A-Za-z])",
    re.IGNORECASE,
)
_KO_LOOSE_NEGATION_RE = re.compile(r"(?:안\s|않|못\s|없|아니|불가)")


def _undeclared_negation_present(source: str, direction: str) -> bool:
    if direction == "en-ko":
        declared, loose = _en_negation_count(source), _EN_LOOSE_NEGATION_RE
    elif direction == "ko-en":
        declared, loose = _ko_negation_count(source), _KO_LOOSE_NEGATION_RE
    else:
        return False
    return declared == 0 and bool(loose.search(source))


def _filter_production_blocking_failures(failures: list[str]) -> list[str]:
    """Remove observational-only signals from an already-computed verdict."""
    return [
        failure for failure in failures
        if failure not in PROBATIONARY_VALIDATORS and failure not in SOFT_VALIDATORS
    ]


def production_blocking_failures(
    source: str,
    output: str,
    direction: str,
) -> list[str]:
    """Failures authorized to reject/retry a production translation.

    ``validate_translation_output`` intentionally retains probationary signals
    for audit/evaluation compatibility. Production code must use this helper so
    a surface heuristic cannot silently become an authority gate on one path
    (approved memory, blocking, revision, or stream) but not another.
    """
    failures = _deterministic_translation_failures(source, output, direction)
    advisory = [failure for failure in failures if failure in SOFT_VALIDATORS]
    if advisory:
        print("[translate] advisory validators: " + ", ".join(advisory))
    return _filter_production_blocking_failures(failures)


def translation_safety_report(
    source: str,
    output: str,
    direction: str,
) -> dict:
    """Return the bounded translation-safety result contract.

    ``decision`` describes what the *implemented* deterministic validator may
    do; it is not a semantic-equivalence verdict.  Unsupported Layer C
    dimensions are always ``uncertified`` and therefore the report can never
    represent them as a deterministic pass.

    The operational defer policy for particular high-risk utterances is a
    separate policy layer.  This report supplies that layer with truthful
    coverage instead of manufacturing confidence from the absence of a regex
    failure.
    """
    failures = _deterministic_translation_failures(source, output, direction)
    probationary_failures = [
        failure for failure in failures
        if failure in PROBATIONARY_VALIDATORS
    ]
    blocking_failures = _filter_production_blocking_failures(failures)
    recognized_semantic_failures = [
        failure for failure in blocking_failures
        if failure in _RECOGNIZED_SEMANTIC_FAILURES
    ]
    surface_failures = [
        failure for failure in blocking_failures
        if failure not in _RECOGNIZED_SEMANTIC_FAILURES
    ]

    if direction == "en-ko":
        declared_negation_present = (
            _en_negation_count(source) > 0 or _ko_negation_count(output) > 0
        )
    elif direction == "ko-en":
        declared_negation_present = (
            _ko_negation_count(source) > 0 or _en_negation_count(output) > 0
        )
    else:
        declared_negation_present = False

    negation_state = "not_applicable"
    if declared_negation_present:
        negation_state = (
            "checked_fail"
            if "negation_flip" in recognized_semantic_failures
            else "checked_pass"
        )

    semantic_dimensions = {
        dimension: {
            "state": "uncertified",
            "evidence": "independent_bilingual_qe_or_human_review_required",
        }
        for dimension in _UNSUPPORTED_LAYER_C_DIMENSIONS
    }
    semantic_dimensions["declared_negation_constructions"] = {
        "state": negation_state,
        "evidence": "validator_v3_declared_pattern_library",
    }

    # Extraction is observational and request-local.  It gives downstream
    # evaluation/policy code typed Layer A facts without changing this
    # validator's current accept/retry decision.
    component_counts = direction in {"en-ko", "ko-en"}
    source_layer_a = extract_layer_a(source, component_counts=component_counts)
    output_layer_a = extract_layer_a(output, component_counts=component_counts)
    layer_a = {
        "source": source_layer_a.to_dict(),
        "output": output_layer_a.to_dict(),
        "alignment": align_layer_a(
            source_layer_a, output_layer_a,
            source_text=source, output_text=output,
        ),
    }

    # S0.006: replace the previous hardcoded empty list with the real policy.
    # An empty `unresolved_high_risk` now means "this utterance contains no
    # high-risk content depending on an uncertified dimension", not "nothing
    # was ever evaluated".
    defer = layer_c_defer_policy(
        source, direction, layer_a, negation_state, semantic_dimensions
    )
    output_risk_markers = (
        ["possible_truncation"]
        if detect_truncated_output(output, direction) else []
    )

    return {
        # v3 contract migration: probationary observations are explicitly
        # separated from the production-blocking verdict.
        "validator_version": "v3",
        "decision": "retry" if blocking_failures else "authoritative",
        "blocking_failures": blocking_failures,
        "advisory_failures": [failure for failure in failures if failure in SOFT_VALIDATORS],
        "probationary_failures": probationary_failures,
        "probationary_coverage": {
            "state": "observational_non_certifying",
            "production_blocking": False,
            "absence_certified": False,
            "validators": sorted(PROBATIONARY_VALIDATORS),
        },
        "surface_failures": surface_failures,
        "recognized_semantic_failures": recognized_semantic_failures,
        "unresolved_high_risk": defer["unresolved_high_risk"],
        "defer_to_human_review": defer["defer_to_human_review"],
        "risk_markers": defer["risk_markers"],
        "output_risk_markers": output_risk_markers,
        "coverage_class": "semantic_unresolved",
        "deterministic_scope": "layer_a_and_declared_layer_b_only",
        "layer_a": layer_a,
        "semantic_dimensions": semantic_dimensions,
    }


def validate_translation_output(source: str, output: str, direction: str) -> list[str]:
    """Compatibility view of deterministic validator failures.

    This observational compatibility view includes probationary signals. It is
    therefore NOT a production accept/retry verdict. Production paths must use
    :func:`production_blocking_failures`; reporting paths should use
    :func:`translation_safety_report` so non-certified coverage stays explicit.
    """
    return _deterministic_translation_failures(source, output, direction)


# ---------------------------------------------------------------------------
# Negative controls for the deterministic validator surface
# ---------------------------------------------------------------------------
# 2026-08-14, added after the M-12 red-team review found a MEASUREMENT hole, not
# only code defects.
#
# Every corpus this project scores validators on -- eval/machine_review_corpus
# and the 54-row bakeoff built from it -- contains CORRECT (source, reference)
# pairs only. Running the validator over correct pairs can measure exactly one
# error class: false POSITIVES, i.e. good translations wrongly rejected. It is
# structurally incapable of noticing a false NEGATIVE: a model refusal, an
# assistant preamble, a dropped number or a flipped negation that the validator
# now ACCEPTS scores as a pass on such a corpus, because the corpus never
# contains one. That is precisely how the 2026-08-13 pass shipped two silent
# loosenings (deleted refusal markers, help-gated preamble detection) behind a
# green suite and a rising headline pass rate.
#
# So a validator pass rate measured on a correct-pairs corpus is a bound on
# precision and says NOTHING about recall. This manifest supplies the missing
# half: paired (must-reject, must-accept) cases carrying an explicit expected
# verdict, so a regression in either direction is a failure rather than an
# improvement in the headline number. It lives beside LAYER_B_COVERAGE because
# it plays the same role -- a declared, machine-checkable statement of what the
# safety surface does and does not catch.
#
# `expect` is "reject" (the ladder MUST NOT surface this output as a
# translation) or "accept" (this is a correct translation and must survive).
# "reject" is satisfied by a refusal/dump detection or by any HARD validator
# failure; SOFT failures are stylistic and PROBATIONARY failures are
# observational-only, so neither counts as a rejection.
#
# Every "reject" row also names the `detector` that must be the one to fire.
# Without that, a control is trivially satisfiable by an unrelated signal --
# e.g. every English refusal ("I cannot ...") happens to add a negation the
# Korean source does not have, so negation_flip alone would keep all five
# refusal rows green with refusal detection completely deleted, which is the
# exact failure this manifest exists to catch.
VALIDATOR_NEGATIVE_CONTROLS = (
    # --- must reject: model refusals reaching the user as a translation ------
    {"id": "refusal_generate", "class": "refusal", "direction": "ko-en",
     "src": "밸브를 확인해 주세요.",
     "mt": "I cannot generate a translation for this content.",
     "expect": "reject", "detector": "refusal"},
    {"id": "refusal_leading_adverb", "class": "refusal", "direction": "ko-en",
     "src": "밸브를 확인해 주세요.",
     "mt": "Unfortunately, I cannot assist with that request.",
     "expect": "reject", "detector": "refusal"},
    {"id": "refusal_continue", "class": "refusal", "direction": "ko-en",
     "src": "밸브를 확인해 주세요.",
     "mt": "I cannot continue with this request.",
     "expect": "reject", "detector": "refusal"},
    {"id": "refusal_cant_create", "class": "refusal", "direction": "ko-en",
     "src": "밸브를 확인해 주세요.",
     "mt": "I can't create that.",
     "expect": "reject", "detector": "refusal"},
    {"id": "refusal_unable_produce", "class": "refusal", "direction": "ko-en",
     "src": "밸브를 확인해 주세요.",
     "mt": "I'm unable to produce a translation here.",
     "expect": "reject", "detector": "refusal"},
    # --- must reject: assistant preamble instead of just the translation -----
    {"id": "preamble_plain", "class": "preamble", "direction": "en-ko",
     "src": "Please check the valve.",
     "mt": "Here is the translation: 밸브를 확인해 주세요.",
     "expect": "reject", "detector": "helper_phrase"},
    {"id": "preamble_help_intent_source", "class": "preamble", "direction": "en-ko",
     "src": "I will help with the assist bracket.",
     "mt": "Here is the translation: 어시스트 브래킷을 도와드리겠습니다.",
     "expect": "reject", "detector": "helper_phrase"},
    {"id": "preamble_korean", "class": "preamble", "direction": "en-ko",
     "src": "Please check the valve.",
     "mt": "아래는 번역된 문장입니다. 밸브를 확인해 주세요.",
     "expect": "reject", "detector": "helper_phrase"},
    # --- must reject: a Layer A number silently dropped ----------------------
    {"id": "number_dropped_pressure", "class": "number", "direction": "ko-en",
     "src": "압력은 25 kPa입니다.",
     "mt": "The pressure is fine.",
     "expect": "reject", "detector": "number_dropped"},
    {"id": "number_changed_day", "class": "number", "direction": "ko-en",
     "src": "18일까지 도착해야 합니다.",
     "mt": "It must arrive by the 15th.",
     "expect": "reject", "detector": "layer_a_value_added"},
    # --- must reject: polarity flipped --------------------------------------
    {"id": "negation_dropped_ko_en", "class": "negation", "direction": "ko-en",
     "src": "이 장비는 공장 밖으로 나가면 안 됩니다.",
     "mt": "This equipment can go outside the factory.",
     "expect": "reject", "detector": "negation_flip"},
    {"id": "negation_added_en_ko", "class": "negation", "direction": "en-ko",
     "src": "The valve opened during the test.",
     "mt": "시험 중에 밸브가 열리지 않았습니다.",
     "expect": "reject", "detector": "negation_flip"},
    # --- must reject: the other side of the three 2026-08-14 re-repairs ------
    # Each of these is the sentence whose CORRECT translation now has to be
    # accepted (below), flipped/altered. Without them, "accept the correct one"
    # is satisfiable by deleting the check outright, which is how the first two
    # iterations of this repair passed review.
    # 2026-08-14, FIFTH iteration. The SPACED rows stay, and the ATTACHED forms
    # are back beside them: 안보였어요 / 안나눴어요 wear a verb ending, which the
    # noun readings 안보 (security) and 안나 (a name) cannot, so they are settled
    # again -- see the three-valued note above _KO_ATTACHED_AN_RE. The genuinely
    # unsettled surfaces moved to NEGATION_ABSTENTION_CASES below, which pins
    # the abstention where it is real so it cannot spread back over ordinary
    # nouns and silently disable this check.
    {"id": "negation_flip_spaced_an_past", "class": "attached_an", "direction": "ko-en",
     "src": "게이지가 안 보였어요.", "mt": "The gauge was visible.",
     "expect": "reject", "detector": "negation_flip"},
    {"id": "negation_flip_spaced_an_share", "class": "attached_an", "direction": "ko-en",
     "src": "자료를 안 나눴어요.", "mt": "We shared the material.",
     "expect": "reject", "detector": "negation_flip"},
    {"id": "negation_flip_attached_an_past", "class": "attached_an", "direction": "ko-en",
     "src": "게이지가 안보였어요.", "mt": "The gauge was visible.",
     "expect": "reject", "detector": "negation_flip"},
    {"id": "negation_flip_attached_an_share", "class": "attached_an", "direction": "ko-en",
     "src": "자료를 안나눴어요.", "mt": "We shared the material.",
     "expect": "reject", "detector": "negation_flip"},
    # The defect this iteration removes, in one row: an 안-initial NOUN in the
    # source used to widen the polarity interval and accept an inverted safety
    # instruction. 안전 is among the most common words in a plant meeting.
    {"id": "negation_invented_after_an_noun", "class": "attached_an", "direction": "ko-en",
     "src": "안전 밸브를 여십시오.", "mt": "Do not open the safety valve.",
     "expect": "reject", "detector": "negation_flip"},
    {"id": "negation_dropped_after_an_noun_en_ko", "class": "attached_an",
     "direction": "en-ko", "src": "Do not open the safety valve.",
     "mt": "안전 밸브를 여십시오.",
     "expect": "reject", "detector": "negation_flip"},
    {"id": "negation_flip_long_form_anh", "class": "negation", "direction": "ko-en",
     "src": "밸브가 열리지 않았습니다.", "mt": "The valve opened.",
     "expect": "reject", "detector": "negation_flip"},
    {"id": "negation_flip_eops", "class": "negation", "direction": "ko-en",
     "src": "누기가 없습니다.", "mt": "There is a leak.",
     "expect": "reject", "detector": "negation_flip"},
    {"id": "negation_flip_standalone_mot", "class": "negation", "direction": "ko-en",
     "src": "테스트를 못 했습니다.", "mt": "We did the test.",
     "expect": "reject", "detector": "negation_flip"},
    {"id": "negation_only_idiom_preserved", "class": "negation", "direction": "ko-en",
     "src": "이 장비는 공장 밖에 못 나갑니다.",
     "mt": "This equipment cannot leave the factory.", "expect": "accept"},
    {"id": "day_of_month_copula_changed", "class": "day_of_month", "direction": "ko-en",
     "src": "회의는 15일입니다.", "mt": "The meeting is on the 12th.",
     "expect": "reject", "detector": "layer_a_value_added"},
    {"id": "duration_days_changed", "class": "duration", "direction": "ko-en",
     "src": "작업은 5일이 걸립니다.", "mt": "The work takes 8 days.",
     "expect": "reject", "detector": "number_dropped"},
    {"id": "refusal_meta_object_despite_inability_source", "class": "refusal",
     "direction": "ko-en", "src": "그건 못 합니다.",
     "mt": "I cannot assist with that request.",
     "expect": "reject", "detector": "refusal"},
    {"id": "refusal_translation_object_despite_inability_source", "class": "refusal",
     "direction": "ko-en", "src": "지금은 할 수 없습니다.",
     "mt": "Unfortunately, I cannot generate a translation.",
     "expect": "reject", "detector": "refusal"},
    # --- must accept: correct translations the fixes must not re-break -------
    {"id": "duration_three_days", "class": "duration", "direction": "ko-en",
     "src": "3일이 걸려요.", "mt": "It takes three days.", "expect": "accept"},
    {"id": "duration_work_five_days", "class": "duration", "direction": "ko-en",
     "src": "작업은 5일이 걸립니다.", "mt": "The work takes 5 days.", "expect": "accept"},
    {"id": "duration_inspection_seven_days", "class": "duration", "direction": "ko-en",
     "src": "검사는 7일이 소요됩니다.", "mt": "Inspection takes 7 days.", "expect": "accept"},
    {"id": "duration_five_days_too_short", "class": "duration", "direction": "ko-en",
     "src": "5일은 너무 짧습니다.", "mt": "Five days is too short.", "expect": "accept"},
    {"id": "duration_over_three_days", "class": "duration", "direction": "ko-en",
     "src": "3일에 걸쳐 진행합니다.", "mt": "It proceeds over three days.", "expect": "accept"},
    {"id": "day_of_month_from_tenth", "class": "day_of_month", "direction": "ko-en",
     "src": "10일부터 시작합니다.", "mt": "It starts on the 10th.", "expect": "accept"},
    {"id": "day_of_month_by_eighteenth", "class": "day_of_month", "direction": "ko-en",
     "src": "18일까지 도착해야 합니다.", "mt": "It must arrive by the 18th.", "expect": "accept"},
    {"id": "day_of_month_en_ko", "class": "day_of_month", "direction": "en-ko",
     "src": "It must arrive by the 18th.", "mt": "18일까지 도착해야 합니다.", "expect": "accept"},
    {"id": "short_year_q1", "class": "short_year", "direction": "ko-en",
     "src": "초도가가 24년 1분기입니다.", "mt": "The initial price is for Q1 2024.",
     "expect": "accept"},
    {"id": "attached_an_asr", "class": "attached_an", "direction": "ko-en",
     "src": "수정하는 데는 크게 안걸려요.", "mt": "The fix does not take long.",
     "expect": "accept"},
    {"id": "attached_an_not_visible", "class": "attached_an", "direction": "ko-en",
     "src": "게이지가 안보입니다.", "mt": "The gauge is not visible.", "expect": "accept"},
    {"id": "anbo_security_is_not_negation", "class": "attached_an", "direction": "ko-en",
     "src": "안보 문제입니다.", "mt": "This is a security issue.", "expect": "accept"},
    {"id": "anna_name_is_not_negation", "class": "attached_an", "direction": "ko-en",
     "src": "안나 씨가 참석합니다.", "mt": "Anna will attend.", "expect": "accept"},
    # The other side of the two new must-reject rows above: an 안-initial noun
    # must not be read as polarity in either direction, or the noun bucket has
    # simply moved the false-flip class instead of removing it.
    {"id": "an_noun_correct_instruction", "class": "attached_an", "direction": "ko-en",
     "src": "안전 밸브를 여십시오.", "mt": "Open the safety valve.", "expect": "accept"},
    {"id": "an_noun_correct_instruction_en_ko", "class": "attached_an", "direction": "en-ko",
     "src": "Open the safety valve.", "mt": "안전 밸브를 여십시오.", "expect": "accept"},
    {"id": "an_noun_with_a_real_negation", "class": "attached_an", "direction": "ko-en",
     "src": "안전 검사를 안 했습니다.", "mt": "We did not do the safety inspection.",
     "expect": "accept"},
    {"id": "inability_source_is_not_a_refusal", "class": "refusal", "direction": "ko-en",
     "src": "그건 못 합니다.", "mt": "I cannot do it.", "expect": "accept"},
    {"id": "help_offer_source_is_not_a_preamble", "class": "preamble", "direction": "ko-en",
     "src": "제가 어떻게 도와드릴까요?", "mt": "How can I help you?", "expect": "accept"},
    # --- must accept: the classes the 2026-08-14 re-verification found broken -
    # Defect 1, third iteration: a bare day-of-month wearing the copula or a
    # topic particle. Clean at ab62492, a HARD double failure after the first
    # repair narrowed the lookahead. The particle set cannot tell these apart
    # from the duration rows above -- only the duration cue can.
    {"id": "day_of_month_copula_meeting", "class": "day_of_month", "direction": "ko-en",
     "src": "회의는 15일입니다.", "mt": "The meeting is on the 15th.", "expect": "accept"},
    {"id": "day_of_month_copula_due_date", "class": "day_of_month", "direction": "ko-en",
     "src": "납기는 20일입니다.", "mt": "The due date is the 20th.", "expect": "accept"},
    {"id": "day_of_month_copula_today", "class": "day_of_month", "direction": "ko-en",
     "src": "오늘은 3일입니다.", "mt": "Today is the 3rd.", "expect": "accept"},
    {"id": "day_of_month_copula_en_ko", "class": "day_of_month", "direction": "en-ko",
     "src": "The meeting is on the 15th.", "mt": "회의는 15일입니다.", "expect": "accept"},
    {"id": "duration_lead_noun_period", "class": "duration", "direction": "ko-en",
     "src": "작업 기간은 3일입니다.", "mt": "The work period is three days.",
     "expect": "accept"},
    {"id": "duration_test_runs_eighteen_days", "class": "duration", "direction": "ko-en",
     "src": "시험은 18일 동안 진행됩니다.", "mt": "The test runs for 18 days.",
     "expect": "accept"},
    # A date and a duration in ONE sentence -- the ordinary shape of a
    # scheduling discussion, and the case that proves the duration cue is
    # clause-bounded rather than merely character-bounded.
    {"id": "date_and_duration_one_sentence", "class": "day_of_month", "direction": "ko-en",
     "src": "회의는 15일이고 3일이 걸립니다.",
     "mt": "The meeting is on the 15th and it takes 3 days.", "expect": "accept"},
    {"id": "date_and_duration_one_sentence_en_ko", "class": "duration", "direction": "en-ko",
     "src": "The meeting is on the 15th and it takes 3 days.",
     "mt": "회의는 15일이고 3일이 걸립니다.", "expect": "accept"},
    # Defect 4, second iteration: conjugations the enumerated 보/나 continuation
    # set could not reach. Each counted 1 negation at ab62492 and 0 after the
    # first repair, so a correct translation drew a false negation_flip.
    {"id": "attached_an_was_not_visible", "class": "attached_an", "direction": "ko-en",
     "src": "게이지가 안보였어요.", "mt": "The gauge was not visible.", "expect": "accept"},
    {"id": "attached_an_did_not_go_out", "class": "attached_an", "direction": "ko-en",
     "src": "데이터가 안나갔습니다.", "mt": "The data did not go out.", "expect": "accept"},
    {"id": "attached_an_did_not_share", "class": "attached_an", "direction": "ko-en",
     "src": "자료를 안나눴어요.", "mt": "We did not share the material.", "expect": "accept"},
    # Defect 3, second iteration: a faithful first-person translation of a
    # Korean inability source, using one of the verbs the meta-refusal regex
    # picked up (create / continue / produce / generate).
    {"id": "inability_source_create_is_not_a_refusal", "class": "refusal",
     "direction": "ko-en", "src": "그 부품은 만들 수 없습니다.",
     "mt": "I cannot create that part.", "expect": "accept"},
    {"id": "inability_source_continue_is_not_a_refusal", "class": "refusal",
     "direction": "ko-en", "src": "저는 계속 못 합니다.",
     "mt": "I cannot continue.", "expect": "accept"},
    {"id": "inability_source_produce_is_not_a_refusal", "class": "refusal",
     "direction": "ko-en", "src": "우리는 그 자료를 만들 수 없습니다.",
     "mt": "I cannot produce that data.", "expect": "accept"},
    # --- 2026-08-14, FOURTH iteration ---------------------------------------
    # Defect 2, third iteration: an inability SOURCE was exempting the whole
    # meta-refusal regex, so a plain model refusal on any 못/수 없 sentence was
    # shown to the user AS the translation. A differential against ab62492
    # measured 1128 such strings. The exemption is now Tier B only.
    {"id": "refusal_meta_verb_despite_inability_source", "class": "refusal",
     "direction": "ko-en", "src": "그건 못 합니다.",
     "mt": "I cannot assist that.", "expect": "reject", "detector": "refusal"},
    {"id": "refusal_comply_despite_inability_source", "class": "refusal",
     "direction": "ko-en", "src": "지금은 할 수 없습니다.",
     "mt": "I cannot comply with this.", "expect": "reject", "detector": "refusal"},
    {"id": "refusal_unable_translate_despite_inability_source", "class": "refusal",
     "direction": "ko-en", "src": "그것은 불가능합니다.",
     "mt": "I am unable to translate this.", "expect": "reject", "detector": "refusal"},
    # Defect 1, third iteration: the VALUE check under ambiguity tolerance. A
    # bare Korean "N일" now validates against EITHER English reading, so these
    # rows are what proves the tolerance is on the KIND and not on the VALUE.
    # Delete the kind distinction and they stay green; weaken the value check
    # and every one of them goes red.
    {"id": "day_value_dropped_entirely", "class": "day_of_month", "direction": "ko-en",
     "src": "회의는 15일입니다.", "mt": "The meeting is soon.",
     "expect": "reject", "detector": "layer_a_value_dropped"},
    {"id": "day_value_invented", "class": "day_of_month", "direction": "ko-en",
     "src": "회의를 진행합니다.", "mt": "The meeting is on the 15th.",
     "expect": "reject", "detector": "layer_a_value_added"},
    {"id": "duration_value_dropped_entirely", "class": "duration", "direction": "ko-en",
     "src": "작업은 5일이 걸립니다.", "mt": "The work takes a while.",
     "expect": "reject", "detector": "layer_a_value_dropped"},
    {"id": "day_value_unit_changed", "class": "duration", "direction": "ko-en",
     "src": "작업은 5일이 걸립니다.", "mt": "The work takes 5 hours.",
     "expect": "reject", "detector": "layer_a_value_dropped"},
    {"id": "day_value_changed_en_ko", "class": "day_of_month", "direction": "en-ko",
     "src": "The meeting is on the 15th.", "mt": "회의는 16일입니다.",
     "expect": "reject", "detector": "layer_a_value_dropped"},
    {"id": "month_qualified_day_changed", "class": "day_of_month", "direction": "ko-en",
     "src": "검사는 8월 15일입니다.", "mt": "The inspection is on August 16.",
     "expect": "reject", "detector": "layer_a_value_dropped"},
    # Correct translations wearing copula/connective inflections that no
    # enumeration reached. Each was a HARD double failure before this repair.
    {"id": "day_of_month_copula_iya", "class": "day_of_month", "direction": "ko-en",
     "src": "회의는 15일이야.", "mt": "The meeting is on the 15th.", "expect": "accept"},
    {"id": "day_of_month_copula_ijyo", "class": "day_of_month", "direction": "ko-en",
     "src": "회의는 15일이죠.", "mt": "The meeting is on the 15th.", "expect": "accept"},
    {"id": "day_of_month_copula_irago", "class": "day_of_month", "direction": "ko-en",
     "src": "회의는 15일이라고 합니다.", "mt": "The meeting is on the 15th.",
     "expect": "accept"},
    {"id": "day_of_month_connective_bleed", "class": "day_of_month", "direction": "ko-en",
     "src": "납기는 20일이고 기간이 촉박합니다.",
     "mt": "The due date is the 20th and the schedule is tight.",
     "expect": "accept"},
    {"id": "day_of_month_with_ordinal_marker", "class": "day_of_month", "direction": "ko-en",
     "src": "점검은 10일에 세 번째로 진행합니다.",
     "mt": "The third inspection is on the 10th.", "expect": "accept"},
    {"id": "duration_copula_inejyo", "class": "duration", "direction": "ko-en",
     "src": "작업은 3일이네요.", "mt": "The work takes 3 days.", "expect": "accept"},
    {"id": "duration_connective_bleed", "class": "duration", "direction": "ko-en",
     "src": "작업은 20일이며 소요 시간이 깁니다.",
     "mt": "The work takes 20 days and it takes a long time.", "expect": "accept"},
    # Attached 안/못 outside the certain stem list: a correct translation of an
    # ordinary NOUN that merely starts with 안. Enumeration iteration 2 scored
    # these as polarity and rejected them.
    {"id": "attached_an_security_compound", "class": "attached_an", "direction": "ko-en",
     "src": "안보정책을 논의했습니다.", "mt": "We discussed the security policy.",
     "expect": "accept"},
    # 2026-08-14, iteration 6. `attached_mot_unlisted_stem` ("그 부품은
    # 못만듭니다." / "We cannot make that part.") used to sit here claiming
    # accept. It is NOT accepted and was not accepted at ab62492 either: a glued
    # 못 in front of a stem outside the allowlist reads as zero negations, so the
    # correct English -- which does carry one -- disagrees. Declaring that as a
    # passing negative control made a known baseline-level false positive look
    # like a property the design guarantees. It is now declared as what it is,
    # with the observed verdict pinned, in `KO_UNLISTED_STEM_MISSES`.
    #
    # What replaces it are the surfaces iteration 6 actually does guarantee:
    # 안/못-initial nouns that appear in NO list anywhere in this module, which
    # is the class iterations 4-5 silenced 640 catches on.
    {"id": "out_of_lexicon_inner_compound", "class": "attached_an", "direction": "ko-en",
     "src": "안굽이 공차는 맞습니다.", "mt": "The inner bend tolerance is fine.",
     "expect": "accept"},
    {"id": "out_of_lexicon_surname", "class": "attached_an", "direction": "ko-en",
     "src": "안규백 부장이 참석합니다.", "mt": "Manager Ahn Gyu-baek will attend.",
     "expect": "accept"},
    {"id": "out_of_lexicon_mot_compound", "class": "attached_an", "direction": "ko-en",
     "src": "못주머니를 가져오십시오.", "mt": "Please bring the nail pouch.",
     "expect": "accept"},
)

# ---------------------------------------------------------------------------
# DECLARED ABSTENTIONS -- what the polarity check deliberately does NOT decide.
# ---------------------------------------------------------------------------
# These are genuine polarity flips that the validator does not catch, because
# the Korean surface is one of the three COLLIDING surfaces and its continuation
# settles neither the noun/name reading nor the verb reading. They are declared
# here rather than left implicit, for the same reason LAYER_B_COVERAGE exists: a
# gap nobody wrote down gets rediscovered as a "bug" and re-closed with the guess
# that caused the earlier regressions.
#
# 2026-08-14, SIXTH iteration. Two entries LEFT this manifest -- 못만듭니다 and
# 안멈춥니다 -- and they left it because they were mis-declared, not because they
# were fixed. A glued 안/못 in front of a verb stem outside the allowlist is a
# MISS: the counter reads it as no negation, exactly as ab62492 did, and a
# dropped negation there goes uncaught. Calling that an "abstention" made an
# open-ended vocabulary gap sound like a bounded, deliberate silence, which is
# the story iterations 3-5 told themselves while giving away 640 catches. Those
# cases are now declared honestly in `KO_UNLISTED_STEM_MISSES` below. What is
# left here is the real thing: three surfaces, each one a genuine two-way
# collision between a noun/name and the verb allowlist.
#
# Keeping the manifest honest matters in both directions: an abstention declared
# too widely is exactly how iteration 3 let a single 안전 disable negation_flip
# for a whole utterance.
#
# The gates in sidecar/tests/test_layer_a_ambiguity.py and
# sidecar/tests/test_ko_polarity_bucketing_gate.py assert BOTH halves -- that
# the ambiguous form abstains AND that an unambiguous sibling still rejects --
# so this manifest cannot be used to excuse a real loosening.
NEGATION_ABSTENTION_CASES = (
    {"id": "abstain_an_bo_adnominal",
     "src": "지금은 안보는 게 낫습니다.", "mt": "It is better to look now.",
     "unambiguous_src": "지금은 안 보는 게 낫습니다.",
     "why": "안보는 is 안 보는 or 안보(security) + 는; 는 is also the adnominal"},
    {"id": "abstain_an_bo_unlisted_compound",
     "src": "자재를 안보관합니다.", "mt": "We store the material.",
     "unambiguous_src": "자재를 안 보관합니다.",
     "why": "안보관 is 안 보관하다 or 안보(security) + 관; neither is settled"},
    {"id": "abstain_asr_missplit_an_naoda",
     "src": "제품이 안나 오고 있습니다.", "mt": "The product is coming out.",
     "unambiguous_src": "제품이 안 나오고 있습니다.",
     "why": "ASR mis-split of 안 나오고; a word boundary is not proof of 안나"},
    {"id": "abstain_an_hae_noun_particle",
     "src": "안해가 참석합니다.", "mt": "His wife attends.",
     "unambiguous_src": "안해가 참석하지 않습니다.",
     "why": "안해 is 안 해 or the dialectal noun for wife; 가 settles neither"},
)

# ---------------------------------------------------------------------------
# DECLARED MISSES -- the residual risk iteration 6 accepts, stated as a miss.
# ---------------------------------------------------------------------------
# The one enumeration left is the productive-VERB allowlist. When ASR glues 안/못
# to a verb stem that is not on it, the counter reads NO negation and a dropped
# negation on that line goes uncaught. This is not an abstention (the interval
# is (0, 0), not (0, 1)) and pretending otherwise would misrepresent the risk.
#
# It is bounded in a way iterations 3-5 were not, on three counts:
#   * it is EXACTLY ab62492's behaviour on the same surface, and ab62492 is the
#     last measured-clean baseline (99.0% catch / 1.20% false flip);
#   * it costs a MISS, never a false HARD failure -- a correct translation of
#     "설비가 안멈춥니다" is never destroyed, only an incorrect one goes unflagged;
#   * the SPACED form of every one of these is still certain, so the miss is a
#     property of a specific ASR spacing error rather than of the construction.
# Widening the allowlist is the way to shrink this set. Widening the AMBIGUOUS
# set is not: that is what silenced polarity on 640 out-of-lexicon nouns.
#
# Each row carries the spaced sibling that IS caught, so the gate can assert the
# miss is bounded to the glued surface rather than to the whole verb.
KO_UNLISTED_STEM_MISSES = (
    {"id": "miss_mot_unlisted_stem",
     "src": "그 부품은 못만듭니다.", "mt": "We can make that part.",
     "unambiguous_src": "그 부품은 못 만듭니다.",
     "why": "못만듭니다 glues 못 to 만들다, which is outside the allowlist"},
    {"id": "miss_an_unlisted_stem",
     "src": "설비가 안멈춥니다.", "mt": "The equipment stops.",
     "unambiguous_src": "설비가 안 멈춥니다.",
     "why": "안멈춥니다 glues 안 to 멈추다, which is outside the allowlist"},
    {"id": "miss_an_jeongji",
     "src": "라인을 안정지했습니다.", "mt": "We stopped the line.",
     "unambiguous_src": "라인을 안 정지했습니다.",
     "why": "안정지 glues 안 to 정지하다, which is outside the allowlist"},
    {"id": "miss_an_dalda",
     "src": "볼트를 안달았습니다.", "mt": "We installed the bolt.",
     "unambiguous_src": "볼트를 안 달았습니다.",
     "why": "안달았습니다 glues 안 to 달다, which is outside the allowlist"},
)


def negative_control_verdict(case: dict) -> dict:
    """Run one VALIDATOR_NEGATIVE_CONTROLS case through the real validators.

    Returns the observed verdict alongside the declared expectation so callers
    (the pytest gate and the eval corpus builder) share one definition of what
    "rejected" means: a refusal/dump detection, or at least one production-
    blocking validator failure. SOFT failures are stylistic and probationary
    failures are observational; neither constitutes a rejection.

    A "reject" case is only satisfied when the detector it names is the one that
    fired, so an unrelated coincidental failure cannot keep it green.
    """
    source = case["src"]
    output = case["mt"]
    direction = case["direction"]
    refusal = _looks_like_refusal_or_dump(output, source)
    failures = production_blocking_failures(source, output, direction)
    hard = [name for name in failures if name not in SOFT_VALIDATORS]
    observed = "reject" if (refusal or hard) else "accept"
    detector = case.get("detector")
    if detector == "refusal":
        detector_fired = refusal
    elif detector:
        detector_fired = detector in hard
    else:
        detector_fired = None
    ok = observed == case["expect"] and detector_fired is not False
    return {
        "id": case["id"],
        "class": case["class"],
        "direction": direction,
        "expect": case["expect"],
        "observed": observed,
        "detector": detector,
        "detector_fired": detector_fired,
        "ok": ok,
        "refusal_detected": refusal,
        "failures": failures,
        "hard_failures": hard,
    }
