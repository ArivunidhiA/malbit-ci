"""Repair misheard Korean industry terms in finished Korean text.

Speech recognition writes look-alikes for manufacturing vocabulary: "5링" for
"오링", "인간검사" for "육안검사", "고운" for "고온". This module replaces such a
form with the term that was actually said, and nothing else.

Pure Python, no model, no network, no per-row I/O: the public seed table is the plain
Python module ``ko_term_confusions`` (a module under sidecar/ ships in the packaged app;
the glossary directory is a fixed signed set), so repair works with no glossary files at
all. Only the optional ``protected_terms.json`` is read, once, when it is present. Two steps:

1. Exact confusion forms (whole word, optional Korean particle after it).
2. A conservative near-miss match against 3+ syllable terms: same length, exactly
   one syllable differs, and only by a vowel pair Whisper really swaps (ㅗ/ㅜ,
   ㅐ/ㅔ, ㅓ/ㅗ) or by ㄴ/ㄹ or ㅈ/ㅊ initials, with the final consonant identical.

Safety: a form is rewritten only when it is a whole word. A digit is never split
off a number, so "5링" is fixed but "15링", "5개", "5시 30분", "250 kPa", "2025년"
and "5L-123" are untouched. No negation or particle is ever rewritten, nothing
inside a [[P0]]/[[G0]] placeholder or a protected term is touched, and any doubt
or error returns the input unchanged. ``MALBIT_TERM_REPAIR=0`` turns it off.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache

_HANGUL = re.compile(r"[가-힣]")
# A word may not start inside a number, part number, path, placeholder or Latin word.
_LEFT = r"(?<![0-9A-Za-z가-힣_.\-/#\]\[])"
_PARTICLES = (
    "입니다", "이에요", "이라고", "이라는", "이죠", "으로", "에서", "에는", "에도",
    "이나", "이랑", "이고", "이다", "예요", "이", "가", "은", "는", "을", "를", "의",
    "에", "도", "와", "과", "로", "만", "들",
)
_PARTICLE_RE = "(?:" + "|".join(_PARTICLES) + ")?"
_RIGHT = _PARTICLE_RE + r"(?![0-9A-Za-z가-힣_])"
_RUN = re.compile(_LEFT + r"[가-힣]{3,}(?![0-9A-Za-z_])")
_PLACEHOLDER = re.compile(r"\[\[[A-Z]\d+\]\]")
# ㄴ↔ㄹ and ㅈ↔ㅊ initials; ㅐ↔ㅔ, ㅗ↔ㅜ, ㅓ↔ㅗ vowels. Other aspirated/fortis pairs are left out on
# purpose: they separate real words (게이지/케이지).
_INITIAL_SWAP = {frozenset((2, 5)), frozenset((12, 14))}
_VOWEL_SWAP = {frozenset((1, 5)), frozenset((8, 13)), frozenset((4, 8))}
_NEGATION_SYLLABLES = frozenset("안않못없")


def _parts(syllable: str) -> tuple[int, int, int]:
    code = ord(syllable) - 0xAC00
    return code // 588, (code % 588) // 28, code % 28


def _one_swap_apart(a: str, b: str) -> bool:
    """True when two equal-length Hangul words differ by one allowed swap."""
    if len(a) != len(b):
        return False
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    if len(diff) != 1:
        return False
    x, y = diff[0]
    if x in _NEGATION_SYLLABLES or y in _NEGATION_SYLLABLES:
        return False
    (xi, xv, xf), (yi, yv, yf) = _parts(x), _parts(y)
    if xf != yf:
        return False
    if xi == yi:
        return frozenset((xv, yv)) in _VOWEL_SWAP
    return xv == yv and frozenset((xi, yi)) in _INITIAL_SWAP


class TermRepairer:
    def __init__(self, terms: dict, protected=()):
        protected_cf = {str(p).casefold() for p in protected}
        hangul_protected = [str(p) for p in protected if _HANGUL.search(str(p))]
        self._protected = (re.compile("|".join(re.escape(p) for p in sorted(
            hangul_protected, key=len, reverse=True))) if hangul_protected else None)
        self._exact: dict[str, str] = {}
        canonical = set()
        for term, forms in terms.items():
            if not isinstance(term, str) or not term or term.casefold() in protected_cf:
                continue
            canonical.add(term)
            for form in forms if isinstance(forms, list) else ():
                if (isinstance(form, str) and form and form != term
                        and form.casefold() not in protected_cf):
                    self._exact[form] = term
        # A form that is itself a wanted term is never rewritten.
        for term in canonical:
            self._exact.pop(term, None)
        self._exact_re = None
        if self._exact:
            alternatives = "|".join(re.escape(f) for f in sorted(self._exact, key=len, reverse=True))
            self._exact_re = re.compile(_LEFT + "(" + alternatives + ")(?=" + _RIGHT + ")")
        self._canonical = frozenset(t for t in canonical if re.fullmatch(r"[가-힣]{3,}", t))
        self._by_first: dict[tuple[int, str], list[str]] = {}
        self._by_last: dict[tuple[int, str], list[str]] = {}
        for term in self._canonical:
            self._by_first.setdefault((len(term), term[0]), []).append(term)
            self._by_last.setdefault((len(term), term[-1]), []).append(term)
        self._near = lru_cache(maxsize=8192)(self._near_uncached)

    def _near_uncached(self, token: str) -> str | None:
        splits = [("", token)] + [(p, token[:-len(p)]) for p in _PARTICLES
                                  if token.endswith(p) and len(token) - len(p) >= 3]
        if any(stem in self._canonical for _, stem in splits):
            return None
        for particle, stem in splits:
            n = len(stem)
            found = {t for t in self._by_first.get((n, stem[0]), ()) if _one_swap_apart(stem, t)}
            found |= {t for t in self._by_last.get((n, stem[-1]), ()) if _one_swap_apart(stem, t)}
            if len(found) == 1:
                return next(iter(found)) + particle
        return None

    def repair(self, text: str) -> str:
        if not text or not _HANGUL.search(text):
            return text
        skip = self._skip_spans(text)
        if self._exact_re is not None:
            text = self._exact_re.sub(
                lambda m: self._exact[m.group(1)] if not _inside(m.start(), skip) else m.group(0),
                text)
            if skip:
                skip = self._skip_spans(text)
        if self._canonical:
            out, last = [], 0
            for m in _RUN.finditer(text):
                fixed = self._near(m.group(0))
                if fixed is not None and not _inside(m.start(), skip):
                    out.append(text[last:m.start()])
                    out.append(fixed)
                    last = m.end()
            if out:
                out.append(text[last:])
                text = "".join(out)
        return text

    def _skip_spans(self, text: str):
        spans = [m.span() for m in _PLACEHOLDER.finditer(text)] if "[[" in text else []
        if self._protected is not None:
            spans += [m.span() for m in self._protected.finditer(text)]
        return spans


def _inside(position: int, spans) -> bool:
    return any(start <= position < end for start, end in spans)


def _glossary_dirs():
    try:
        from startup_context import get_startup_context

        startup = get_startup_context()
        if startup.base_glossary_dir:
            yield startup.base_glossary_dir
        if startup.resource_dir:
            yield os.path.join(startup.resource_dir, "glossary")
    except Exception:
        pass
    yield os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "glossary")


def _read_json(directory: str, name: str):
    try:
        with open(os.path.join(directory, name), encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=1)
def _default() -> TermRepairer | None:
    from ko_term_confusions import TERMS

    protected = ()
    for directory in _glossary_dirs():
        data = _read_json(directory, "protected_terms.json")
        if isinstance(data, list):
            protected = data
            break
    return TermRepairer(TERMS, protected)


def enabled() -> bool:
    return os.environ.get("MALBIT_TERM_REPAIR", "1").strip().lower() not in ("0", "false", "off", "")


def repair(text: str) -> str:
    """Return ``text`` with known misheard Korean terms corrected; otherwise unchanged."""
    if not text or not enabled():
        return text
    try:
        repairer = _default()
        return repairer.repair(text) if repairer is not None else text
    except Exception:
        return text
