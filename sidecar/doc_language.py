"""Render an AUTHORED document in the configured document language.

Why this module exists (2026-08-07).

`config.document_langs()` shipped on 2026-08-06 with a Settings row that
promises, in the user's own words on screen:

    "Minutes, [omitted] and summaries are written in this language. EN+KO
     puts Korean under each English line. The transcript always keeps what
     was actually said."

Exactly ONE artifact read the setting -- the open-items workbook. A Korean PM
who chose KO got a Korean tracker, English minutes and an English summary,
with the UI telling them otherwise. A promise the code [omitted]s not keep is worse
than not offering the choice, so the two remaining AUTHORED artifacts now read
it too, and the machinery they share lives here rather than being copied into
each writer.

Two things live here, and both are decisions rather than utilities:

  * `render_korean` -- the en->ko pass, shared by all three authored
    artifacts (`minutes.py`, `meeting_export.py`, `open_items.py`; the last
    of those held the original copy and now delegates here). Every extraction
    path in this tree is
    English-only BY CONSTRUCTION (minutes' prompt hard-requires "zero Korean
    characters"; open-items' schema annotates every text field `EN`), so
    Korean is produced by TRANSLATING the extracted English rather than by
    asking an extractor for a second language. That split is deliberate, for
    the reasons open_items.py already wrote down at length: the extractor's
    job is deciding WHAT belongs in the document, translation already owns the
    terminology engine that keeps part numbers and domain [omitted] intact, and it
    degrades honestly -- a failed translation leaves the English line standing
    alone, never an invented Korean sentence beside a real English one.

  * `label` -- the inline form, "Summary · 요약", for a heading or a fixed
    piece of chrome. CONTENT stacks (English, Korean underneath) and is
    deliberately NOT implemented here: a stacked line means a rich-text run
    pair in `.xlsx`, a second paragraph in `.docx`, and a two-space Markdown
    hard break in `.md`, so the three writers each own that mechanic and only
    the RULE is shared, in prose. A label is different -- it is one string in
    every medium -- and it joins inline because a heading that stacks beco[omitted]
    two headings, which changes a document's structure rather than
    translating it. The HUD's own Settings panel labels itself the same way
    ("Document language · 문서 언어"), so this is the product's existing
    vocabulary, not a new one.

Deliberately NOT applied to the transcript, by the same help text: it is a
record of what was actually said, not an editorial choice.

100% local: the only thing this module can reach is the resident translator,
which is the same loopback-only Ollama path the live pipeline uses.
"""
from __future__ import annotations

import re
from time import monotonic

from malbit_config import translation_engine

import config

# The separator for the inline LABEL form. A middle dot rather than a slash or
# a dash: both of those already appear inside real meeting titles and part
# numbers ("Q3/Q4 review", "A431-2"), and a separator that can occur in the
# thing it separates is not a separator.
LABEL_SEPARATOR = " · "

# Hangul syllables, plus the Jamo blocks. Used to recognise text that is
# ALREADY Korean -- see `render_korean`.
_HANGUL = re.compile(r"[가-힣ᄀ-ᇿ㄰-㆏]")


def is_korean(text: str) -> bool:
    """True when this string already contains Korean.

    2026-08-07, from review. Not every string a document hands the en->ko pass
    is English: `summarize.py`'s v1 prompt REQUIRES a `주요 내용 (한국어)`
    section with Korean bullets, and v1 is the live fallback whenever v2
    fails. Sending those to `translate(..., "en-ko")` asks the model to
    translate Korean into Korean, and under en+ko it printed a line beneath
    itself. A source-language check is cheaper and more honest than a prompt
    instruction, and it is the same "already in the target language" guard the
    live pipeline applies for the same reason.
    """
    return bool(_HANGUL.search(text or ""))


def render_korean(strings: list[str], translator=None, *, budget_seconds: float | None = None) -> list[str]:
    """Translate extracted English into Korean, positionally aligned.

    An entry that could not be translated -- or that was never English to
    begin with -- co[omitted] back "" so the caller renders the source alone. NEVER
    raises: a bilingual document is a rendering choice, and losing the whole
    minutes because Ollama was busy would be a bad trade.

    One warmed translator per batch. Successful exact repeats reuse that
    batch's result, so repeated cells do not translate the same sentence again.
    """
    from translate_validators import UNTRANSLATED_SENTINEL

    deadline = monotonic() + budget_seconds if budget_seconds is not None else None
    translatable = [s for s in strings if s and s.strip() and not is_korean(s)]
    if not translatable:
        return ["" for _ in strings]
    try:
        if translator is None:
            from terminology import TerminologyEngine
            from translate import build_translator
            translator = build_translator(
                TerminologyEngine(),
                translation_engine())
    except Exception as exc:
        print(f"[doc-language] no translator for ko rendering: {exc}",
              flush=True)
        return ["" for _ in strings]

    out: list[str] = []
    rendered_sources: dict[str, str] = {}
    for source in strings:
        if deadline is not None and monotonic() >= deadline:
            out.extend([""] * (len(strings) - len(out)))
            break
        if not source or not source.strip() or is_korean(source):
            out.append("")
            continue
        if source in rendered_sources:
            out.append(rendered_sources[source])
            continue
        try:
            # 2026-08-07, from review: the strip and the scrub used to sit
            # OUTSIDE this try, so a translator returning anything that is not
            # a string raised on `.strip()` past the docstring's "NEVER
            # raises" and past `minutes.generate_minutes`, which has no net of
            # its own and would have failed the whole post-job with no
            # document at all. Inside, that is one English line instead.
            options = {"deadline": deadline} if deadline is not None else {}
            rendered = config.scrub_counterparty_name(
                (translator.translate(source, "en-ko", **options) or "").strip())
        except Exception as exc:
            print(f"[doc-language] ko rendering failed: {exc}", flush=True)
            rendered = ""
        accepted = "" if rendered == UNTRANSLATED_SENTINEL else rendered
        out.append(accepted)
        if accepted:
            # Item and Notes can repeat an exact sentence in one workbook.
            # Failed attempts stay retryable; nothing survives this export.
            rendered_sources[source] = accepted
    return out


def label(en: str, ko: str, langs: str) -> str:
    """One CHROME label -- a heading, a section name, a placeholder.

    Joined inline in en+ko because a heading that is stacked stops being one
    heading. `ko` empty means we have no Korean for this label and the English
    stands alone, which is the same honest degradation `render_korean` gives
    content.
    """
    if not ko:
        return en
    if langs == "ko":
        return ko
    if langs == "en":
        return en
    return f"{en}{LABEL_SEPARATOR}{ko}"
