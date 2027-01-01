"""Request-local bilingual extraction of bounded translation Layer A facts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from collections import Counter
from collections.abc import Mapping
from calendar import monthrange
from decimal import Decimal
import os
import re
from typing import Literal

Language = Literal["en", "ko", "zh", "und"]


@dataclass(frozen=True, slots=True)
class SourceSpan:
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class Quantity:
    span: SourceSpan
    language: Language
    value: str
    unit: str | None


@dataclass(frozen=True, slots=True)
class CalendarDate:
    span: SourceSpan
    language: Language
    year: int | None
    month: int
    day: int | None


@dataclass(frozen=True, slots=True)
class Ordinal:
    span: SourceSpan
    language: Language
    value: int


@dataclass(frozen=True, slots=True)
class DayReference:
    """A Korean bare "N일" whose reading (day-of-month vs span-of-days) the
    surface form does not determine. See the long note above _KO_BARE_DAY_RE:
    the VALUE is certified, the KIND is deliberately not claimed."""

    span: SourceSpan
    language: Language
    value: int


@dataclass(frozen=True, slots=True)
class Tolerance:
    span: SourceSpan
    language: Language
    nominal: str | None
    plus: str
    minus: str
    unit: str | None
    lower: str | None
    upper: str | None


@dataclass(frozen=True, slots=True)
class PartId:
    span: SourceSpan
    language: Language
    value: str


@dataclass(frozen=True, slots=True)
class LexicalAmbiguity:
    """Observational possible readings, never an authority to waive a fact.

    This bounded diagnostic is not a complete lexical ambiguity detector;
    its absence does not certify a reading.
    """

    span: SourceSpan
    language: Language
    readings: tuple[str, ...]
    state: Literal["unresolved"] = "unresolved"


@dataclass(frozen=True, slots=True)
class LayerAExtraction:
    version: str
    quantities: tuple[Quantity, ...]
    dates: tuple[CalendarDate, ...]
    ordinals: tuple[Ordinal, ...]
    tolerances: tuple[Tolerance, ...]
    part_ids: tuple[PartId, ...]
    # Appended LAST so every positional construction and every consumer that
    # reads the four mapped fields (eval/harness/layer_a_certification.py) is
    # unaffected.
    day_references: tuple[DayReference, ...] = ()
    # Appended for positional compatibility; excluded from fact alignment.
    lexical_ambiguities: tuple[LexicalAmbiguity, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)


_INTEGER = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
_NUM = rf"{_INTEGER}(?:\.\d+)?"
_SIGNED_NUM = rf"[+−-]?{_NUM}"
_KO_NEGATIVE_CELSIUS_NUM = rf"(?<![가-힣])영하\s*{_NUM}(?=\s*(?:도|°C|℃|degC))"
# 零件 is the parts noun. An explicit count such as 0件 or 零 件 is a quantity.
_MANDARIN_UNIT = r"牛顿米|牛頓米|牛米|兆帕|毫米|公厘|厘米|釐米|公分|米(?![粉饭飯粥粒糕])|分钟|分鐘|(?<!零)件"
# 2026-08-06 audit (E-6, numbers_units): the unit vocabulary was SYMBOL-only on
# the English side (Nm, kPa, mm) and symbol-or-counter on the Korean side. A
# meeting is SPOKEN, so ASR delivers exactly the form a person says out loud --
# "12.5 newton meters", "350 kilopascals" -- which extracted NOTHING, while the
# correct Korean translation writes "12.5 Nm" / "350 kPa" and extracts two
# facts. align_layer_a then reported layer_a_value_added on a perfectly correct
# translation and the retry ladder burned its whole budget re-asking for it.
# Measured on eval/adversarial: this single asymmetry was half of the
# numbers_units failures (nu07, nu08) plus ro03. The alternation is ordered
# LONGEST-FIRST -- Python's `|` takes the first alternative that matches, so
# "newton meters" must precede "newton"/"N" or the unit would canonicalize to
# the wrong physical quantity.
_FLOW_VOLUME = r"millilit(?:er|re)s?|lit(?:er|re)s?|밀리리터|리터|mL|L|cc"
_PER_MINUTE = (
    r"(?:[ \t]+per[ \t]+minute|[ \t]*/[ \t]*(?:min(?:ute)?|"
    r"분(?=(?:입니다|이다|으로|에서|[은는이가을를로에의])?(?![가-힣]))))"
)
_FLOW_RATE_RE = re.compile(rf"(?P<volume>{_FLOW_VOLUME}){_PER_MINUTE}", re.IGNORECASE)
_UNIT = (
    rf"(?:(?:{_FLOW_VOLUME}){_PER_MINUTE}|"
    r"sccm|standard cubic centimet(?:er|re)s? per minute|"
    r"뉴턴미터|밀리미터|센티미터|마이크로미터|미크론|킬로파스칼|메가파스칼|뉴턴|파스칼|바|"
    rf"{_MANDARIN_UNIT}|"
    r"킬로그램|밀리그램|그램|밀리암페어|암페어|킬로볼트|밀리볼트|볼트|킬로와트|와트|메가헤르츠|킬로헤르츠|헤르츠|밀리리터|리터|"
    r"newton\s*-?\s*met(?:er|re)s?|newton\s*-?\s*m|newtons?|"
    r"kilopascals?|megapascals?|pascals?|millimet(?:er|re)s?|centimet(?:er|re)s?|"
    r"kilomet(?:er|re)s?|micromet(?:er|re)s?|microns?|met(?:er|re)s?|"
    r"kilograms?|milligrams?|grams?|"
    r"pounds?|millivolts?|kilovolts?|volts?|milliamp(?:ere)?s?|amp(?:ere)?s?|"
    r"kilowatts?|watts?|ohms?|kilohertz|megahertz|hertz|"
    r"millilit(?:er|re)s?|lit(?:er|re)s?|cc|"
    r"degrees?\s+celsius|degrees?\s+centigrade|degrees?\s+fahrenheit|"
    # 2026-08-06 audit (E-6): bare "in" (inches) is gone -- IGNORECASE made it
    # swallow the English preposition, so "120 in total" extracted a phantom
    # 120-inch quantity that no Korean translation could ever match. This
    # domain is metric and spells it out anyway; inch/inches still parse. "A"
    # (amperes) likewise must not eat the "a" of "3 a.m.".
    r"mm|cm|km|µm|um|m|inch(?:es)?|ft|kg|mg|g|lbs|lb|N·m|Nm|N|"
    r"kPa|MPa|Pa|bar|psi|kV|mV|V|A(?!\.?\s*m\b)|mA|kW|W|kHz|MHz|Hz|Ω|rpm|"
    # Keep original offsets while admitting equivalent engineering glyphs.
    r"㎜|㎪|㎫|℃|°C|°F|degC|degF|"
    r"mL|ml|L|s|ms|sec|seconds?|min|minutes?|h|hours?|months?|"
    r"%|percent|people|persons?|items?|pieces?|parts|units?|vehicles?|cars?|times?|"
    # The Korean counters need an exclusion list because each is also the first
    # syllable of ordinary words. 분기 ("quarter", as in 3분기 = Q3) and 분의
    # (the "one tenth" fraction frame) are the two that actually recur in these
    # meetings -- both were extracting a phantom "minutes" quantity.
    r"weeks?|days?|degrees?|퍼센트|시간|개월|"
    r"초(?![과기음반점대청안급상장록미침])|"
    r"분(?![기의석류리포해산자할야담진명수위전배])|"
    r"도|개(?!월|선|발|별|요|정|방|입(?!니다\b)|성)|명(?!령|시|확|세|칭)|"
    r"대(?!리|표|응|상|신|기|비|략|부)|회(?!의|사|수|장|계|복|신|피)|"
    r"주(?!임|의|간|차|말|문|소|기|파|요|주)|일)"
)
_UNIT_ALIASES = {
    "㎜": "mm", "㎪": "kPa", "㎫": "MPa", "℃": "도",
    "牛顿米": "Nm", "牛頓米": "Nm", "牛米": "Nm", "兆帕": "MPa", "米": "m",
    "毫米": "mm", "公厘": "mm", "厘米": "cm", "釐米": "cm", "公分": "cm",
    "分钟": "min", "分鐘": "min",
    "件": "개",
    "뉴턴미터": "Nm", "뉴턴": "N", "파스칼": "Pa", "바": "bar",
    "킬로파스칼": "kPa", "메가파스칼": "MPa",
    "밀리미터": "mm", "센티미터": "cm", "마이크로미터": "µm", "미크론": "µm",
    "킬로그램": "kg", "밀리그램": "mg", "그램": "g",
    "밀리암페어": "mA", "암페어": "A",
    "킬로볼트": "kV", "밀리볼트": "mV", "볼트": "V",
    "킬로와트": "kW", "와트": "W",
    "메가헤르츠": "MHz", "킬로헤르츠": "kHz", "헤르츠": "Hz",
    "um": "µm", "inch": "in", "inches": "in", "lbs": "lb",
    "n·m": "Nm", "l": "L", "ml": "mL", "cc": "cc", "second": "s",
    "sccm": "sccm", "standard cubic centimeter per minute": "sccm",
    "standard cubic centimeters per minute": "sccm", "standard cubic centimetre per minute": "sccm",
    "standard cubic centimetres per minute": "sccm",
    "seconds": "s", "sec": "s", "minute": "min", "minutes": "min",
    "hour": "h", "hours": "h", "percent": "%", "퍼센트": "%",
    "people": "명", "person": "명", "persons": "명",
    "item": "개", "items": "개", "piece": "개", "pieces": "개",
    "part": "개", "parts": "개",
    "unit": "개", "units": "개", "vehicle": "대", "vehicles": "대",
    "car": "대", "cars": "대", "time": "회", "times": "회",
    "week": "주", "weeks": "주", "day": "일", "days": "일",
    "degree": "도", "degrees": "도",
    # 2026-08-06 audit (E-6): the spelled-out surfaces a speaker actually
    # utters, folded onto the SAME canonical unit as their symbol. Anything
    # that canonicalizes differently from its symbol would turn a correct
    # translation into a layer_a_value_unit_swapped, which is worse than the
    # gap it closes.
    "newton meter": "Nm", "newton meters": "Nm", "newton metre": "Nm",
    "newton metres": "Nm", "newton-meter": "Nm", "newton-meters": "Nm",
    "newton-metre": "Nm", "newton-metres": "Nm", "newton m": "Nm",
    "newton-m": "Nm", "newton": "N", "newtons": "N",
    "kilopascal": "kPa", "kilopascals": "kPa",
    "megapascal": "MPa", "megapascals": "MPa", "pascal": "Pa", "pascals": "Pa",
    "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "micrometer": "µm", "micrometers": "µm", "micrometre": "µm", "micrometres": "µm",
    "micron": "µm", "microns": "µm",
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "kilogram": "kg", "kilograms": "kg", "milligram": "mg", "milligrams": "mg",
    "gram": "g", "grams": "g", "pound": "lb", "pounds": "lb",
    "volt": "V", "volts": "V", "millivolt": "mV", "millivolts": "mV",
    "kilovolt": "kV", "kilovolts": "kV",
    "amp": "A", "amps": "A", "ampere": "A", "amperes": "A",
    "milliamp": "mA", "milliamps": "mA", "milliampere": "mA", "milliamperes": "mA",
    "watt": "W", "watts": "W", "kilowatt": "kW", "kilowatts": "kW",
    "ohm": "Ω", "ohms": "Ω", "hertz": "Hz", "kilohertz": "kHz", "megahertz": "MHz",
    "밀리리터": "mL", "리터": "L", "milliliter": "mL", "milliliters": "mL",
    "millilitre": "mL", "millilitres": "mL",
    "liter": "L", "liters": "L", "litre": "L", "litres": "L",
    # Celsius folds onto 도, NOT onto "°C": bare "degrees" and Korean 도 were
    # already canonical 도, so canonicalizing the spelled form differently made
    # the ordinary "65도" <-> "65 degrees Celsius" pair look like a unit swap
    # (found by the 2026-08-06 adversarial review, and exactly what the comment
    # above warns against). °C joins them for the same reason. Fahrenheit stays
    # distinct so a real C/F swap is still a swap.
    "degree celsius": "도", "degrees celsius": "도",
    "degree centigrade": "도", "degrees centigrade": "도",
    "degc": "도", "°c": "도", "celsius": "도",
    "degree fahrenheit": "°F", "degrees fahrenheit": "°F", "degf": "°F",
    # Korean time/duration counters. English s/min/h were already declared,
    # Korean 초/분/시간 were not, so "42초" extracted nothing while its correct
    # "42 seconds" extracted a quantity (measured: nu10).
    "초": "s", "분": "min", "시간": "h", "개월": "month", "month": "month",
    "months": "month",
}

_ISO_DATE_RE = re.compile(
    r"(?<!\d)(?P<year>20\d{2}|19\d{2})[-/.](?P<month>0?[1-9]|1[0-2])"
    r"[-/.](?P<day>0?[1-9]|[12]\d|3[01])(?!\d)"
)
_KO_DATE_RE = re.compile(
    r"(?:(?P<year>20\d{2}|19\d{2})\s*년\s*)?"
    r"(?P<month>0?[1-9]|1[0-2])\s*월"
    r"(?:\s*(?P<day>0?[1-9]|[12]\d|3[01])\s*일)?"
    # An OUT-OF-RANGE day must reject the whole date, not silently degrade to
    # year+month. Without this, "7월 51일" matched as month=7/day=None because
    # the day group is optional and simply gave up on "51일" -- while English
    # "July 51" extracts nothing at all, its day group being required. That
    # asymmetry made a CORRECT translation look like a Layer A value_added /
    # value_dropped mismatch (25 of the 200 frozen safety-corpus rows), i.e. a
    # false safety hard-fail, which is the failure most likely to train people
    # to ignore the validator. Genuine day-less dates ("2026년 7월") still
    # match: the lookahead only fires when a day-like token is actually there.
    r"(?!\s*\d+\s*일)"
)
_ZH_DATE_RE = re.compile(
    r"(?<!\d)(?P<year>20\d{2}|19\d{2})\s*年\s*"
    r"(?P<month>0?[1-9]|1[0-2])\s*月"
    r"(?:\s*(?P<day>0?[1-9]|[12]\d|3[01])\s*[日号號])?"
    r"(?!\s*\d+\s*[日号號])"
)
_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6,
    "july": 7, "jul": 7, "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9, "october": 10, "oct": 10,
    "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_MONTH_PATTERN = "|".join(sorted(_MONTHS, key=len, reverse=True))
_EN_MONTH_TOKEN_RE = re.compile(rf"\b(?:{_MONTH_PATTERN})\b", re.IGNORECASE)
_EN_MONTH_FIRST_RE = re.compile(
    rf"\b(?P<month>{_MONTH_PATTERN})\.?\s+(?P<day>[12]?\d|3[01])"
    r"(?:st|nd|rd|th)?(?:,\s*|\s+)?(?P<year>20\d{2}|19\d{2})?\b",
    re.IGNORECASE,
)
_EN_DAY_FIRST_RE = re.compile(
    rf"\b(?P<day>[12]?\d|3[01])(?:st|nd|rd|th)?\s+"
    rf"(?P<month>{_MONTH_PATTERN})\.?(?:\s+(?P<year>20\d{{2}}|19\d{{2}}))?\b",
    re.IGNORECASE,
)
# Day-less "Month Year" (e.g. "planned for July 2026"). Deliberately requires
# an explicit 4-digit year as the numeric anchor rather than making the day
# optional on _EN_MONTH_FIRST_RE itself: several _MONTHS keys ("may", "mar",
# "jun", ...) are common English words, so a bare month with no day AND no
# year (e.g. "you may proceed") must never match. The Korean date regex
# already accepts month-only/year+month with no day (its day group is
# optional), so English previously extracted zero date facts for a
# perfectly ordinary "day omitted" sentence while Korean extracted one --
# a real layer_a_value_added false positive on a safe en-ko translation
# (see sidecar/tests/test_layer_a.py's bare-month-year case). This closes
# that one narrow, safe case without touching the mandatory-day pattern.
_EN_MONTH_YEAR_RE = re.compile(
    rf"\b(?P<month>{_MONTH_PATTERN})\.?(?:,\s*|\s+)(?P<year>20\d{{2}}|19\d{{2}})\b",
    re.IGNORECASE,
)

# The trailing `(?![A-Za-z])` sits INSIDE the optional unit group in both
# tolerance patterns: without it the short alternatives win outright (no
# backtracking pressure, unlike _QUANTITY_RE) and "10 plus or minus 5 minutes"
# canonicalizes to metres.
_ASYMMETRIC_TOL_RE = re.compile(
    rf"(?P<nominal>{_NUM})\s*\+(?P<plus>{_NUM})\s*/\s*-(?P<minus>{_NUM})"
    rf"\s*(?:(?P<unit>{_UNIT})(?![A-Za-z]))?", re.IGNORECASE,
)
# 2026-08-06 audit (E-6): "plus or minus 0.3" is how a tolerance is SPOKEN, and
# ASR hands it over verbatim; only the "±" / "+/-" glyphs were declared, so an
# English source stated a tolerance the extractor could not see while its
# correct Korean translation wrote "±0.3" and could -- layer_a_value_added on a
# correct translation (measured: nu07).
_SYMMETRIC_TOL_MARKER = r"(?:±|\+/-|plus\s+or\s+minus|plus/minus|正负|正負)"
_TOL_MARKER_RE = re.compile(rf"\+|{_SYMMETRIC_TOL_MARKER}", re.IGNORECASE)
_SYMMETRIC_TOL_RE = re.compile(
    rf"(?:(?P<nominal>{_NUM})\s*)?{_SYMMETRIC_TOL_MARKER}\s*"
    rf"(?P<delta>{_NUM})\s*(?:(?P<unit>{_UNIT})(?![A-Za-z]))?", re.IGNORECASE,
)
_TOLERANCE_JOIN_RE = re.compile(r"[ \t]*(?:[,，][ \t]*)?")
_KOREAN_TORQUE_TOLERANCE_JOIN_RE = re.compile(
    r"(?:으)?로[ \t]+(?:토크를[ \t]+)?조이(?:세요|고)[ \t]*[,，][ \t]*"
)

_EN_ORDINAL_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
    "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19, "twentieth": 20,
}
_EN_ORDINAL_RE = re.compile(
    r"\b(?:(?P<digit>\d+)(?:st|nd|rd|th)|(?P<word>"
    + "|".join(_EN_ORDINAL_WORDS) + r")|week\s+(?P<weekno>\d{1,2}))\b", re.IGNORECASE,
)
# 2026-08-06 audit (E-6): English "first"/"second" are also ADVERBS and
# discourse markers ("at first", "let's first look", "First, ..."), and Korean
# says those with 처음/먼저/우선 -- words that carry no ordinal at all. Counting
# the English adverb as an ordinal fact therefore reported layer_a_value_added
# on correct ko-en translations of perfectly ordinary meeting speech; measured
# on eval/adversarial it was the single largest false-positive source in the
# whole suite (ro04, df03, and part of sl05), not just a numbers_units problem.
#
# The last alternative is a different reason for the same conclusion: "first
    # Recognize fixed quality-control phrases independently of separator cleanup.
# Korean equivalents -- 초도품, 직행률 -- are plain nouns containing no ordinal
# to align against. Found by the 2026-08-06 after-run on hp08, whose source
    # Keep the target phrase intact when applying punctuation normalization.
#
# Matches here mark spans that are NOT ordinal facts; a determiner-led noun
# phrase ("the first shot", "from the third lot") is untouched and still counts.
# "and" is deliberately NOT in the pronoun list: it would swallow the ordinal
# in "the first and second cavities", an everyday enumeration. The discourse
# "And first, ..." is already covered by the comma alternative, which also
# accepts a preceding comma so the "and second, ..." half of a two-step
# enumeration is suppressed together with its "First, ..." half.
_EN_NON_ORDINAL_WORD_RE = re.compile(
    r"\bat\s+first\b"
    r"|\bfirst\s+(?:of\s+all|off|and\s+foremost)\b"
    r"|\b(?:to|let'?s|lets|we|they|you|i|he|she|it|please|will|would|should|"
    r"must|shall|can|could|may|might|then|now)\s+(?:first|second)\b"
    r"|(?:^|[.;:!?,]\s*)(?:and\s+)?(?:first|second|third|fourth|fifth)\s*,"
    r"|(?:^|[.;!?]\s*)first\s+(?=confirm\b|verify\b|ensure\b)"
    # Clause-final / pre-punctuation first/second is usually the adverbial
    # ordering of an action ("we should inspect it first"), not an ordinal
    # fact. The determiner-led noun phrase remains an ordinal ("the first").
    r"|(?<!the )\b(?:first|second)(?=\s*(?:[,.;:!?]|$))"
    r"|\bfirst\s+(?:article|pass)\b"
    r"|\bfirst-piece\s+check\b"
    # A cardinal in front turns the ordinal word into a FRACTION: "10분의 1"
    # is "one tenth", a ratio, not the tenth item. Korean writes it as a
    # division and extracts no ordinal, so counting one here guaranteed a
    # mismatch on every scrap-rate sentence.
    r"|\b(?:a|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|twelfth)s?\b",
    re.IGNORECASE,
)
# ---------------------------------------------------------------------------
# AMBIGUITY-TOLERANT DAY REFERENCES -- read this before changing anything below.
# ---------------------------------------------------------------------------
# Korean bare "N일" is genuinely AMBIGUOUS. It is a day of the month
# ("회의는 15일입니다" = the meeting is on the 15th) and it is a span of days
# ("3일이 걸려요" = it takes three days), and the SURFACE FORM does not
# distinguish them: both readings take 은/는/이/까지/부터/에/입니다/이고/이야/
# 이죠/이라고/EOS, and both accept a duration noun in a neighbouring clause.
#
# Three consecutive repairs tried to DECIDE the reading from morphology, and
# each one relocated the same defect instead of removing it:
#
#   * ab62492 keyed the ordinal reading on a broad particle lookahead. Ordinary
#     lead-time speech ("3일이 걸려요") was reclassified from Quantity(3, 일) to
#     Ordinal(3); the English side still extracted a cardinal, so a CORRECT
#     translation reported BOTH layer_a_value_dropped AND layer_a_value_added.
#     Two HARD failures exhaust the retry ladder and leave the user a "…".
#   * Iteration 1 narrowed the lookahead to calendar-only particles. Durations
#     were fixed and the identical double failure moved onto DATES
#     ("회의는 15일입니다" / "The meeting is on the 15th").
#   * Iteration 2 restored the broad lookahead and added a duration-cue veto
#     with clause windows. A differential against ab62492 found 16 NEW hard
#     double failures: copula inflections the enumeration missed (이야/이죠/
#     이지요/이네요/이라고/이라서/이잖아요/이겠죠/이든 ...) and duration cues
#     bleeding across Korean connectives (-고/-며/-는데), plus 째 taken out of
#     the ordinal marker 번째 itself.
#
# THE METHOD WAS THE BUG. Korean morphology is open-class: no particle list, no
# conjugation table and no cue window can ever be complete, so every version of
# "decide the reading" ships a fresh false-positive class, and every false
# positive DESTROYS a correct translation.
#
# So layer_a stops deciding. It is a VALIDATOR, not a parser: its job is to
# catch a number that was dropped, added or changed, NOT to classify Korean
# grammar. A bare "N일" is therefore emitted as a DayReference -- a fact that
# carries the VALUE (which is unambiguous) and abstains from the KIND (which is
# not). align_layer_a then accepts EITHER English realization of it: the
# ordinal "the 15th" or the cardinal "15 days".
#
# What is NOT given up, and must never be:
#   * the VALUE check. "15일" vs "the 16th" is still a hard failure, "15일" vs a
#     translation with no number at all is still layer_a_value_dropped, and a
#     number the source never stated is still layer_a_value_added.
#   * month-qualified dates. "8월 15일" is claimed by _extract_dates first and
#     stays a full, unambiguous CalendarDate.
#   * anything above 31, or any non-integer, which cannot be a day of the month
#     and stays an ordinary Quantity.
#
# What IS given up is the ability to report "you translated a duration as a
# date". That distinction was never reliably computable from the Korean
# surface, and its only measured effect was destroying correct translations.
# A wrong NUMBER reaching a manufacturing meeting is the harm this validator
# exists to prevent, and it still cannot get through.
#
# ITERATION 4: do not "improve" this by inferring the reading again. If you
# believe you have found the particle/cue set that finally works, the three
# entries above are what that belief produced. Run the differential in
# sidecar/tests/test_layer_a_ambiguity.py first.
_KO_BARE_DAY_RE = re.compile(
    # (?<![\d.,]) keeps the decimal "1.5일" out: its "5" must not be read as a
    # day and steal the span from the 1.5-day quantity.
    r"(?<![\d.,])(?P<digit>0?[1-9]|[12]\d|3[01])\s*일(?!\d)"
)

# The same VALUE can be written with Sino-Korean digits.  Keep it in the same
# ambiguity-preserving model as digit N일: 십오일 may be the 15th or a span of
# fifteen days, but either way the value is exactly 15.  The vocabulary is
# generated only for the valid day range. The left boundary and the bounded
# continuation after the day counter prevent numeral-looking substrings in
# ordinary Korean compounds from becoming facts. As with digit N일, no nearby
# clause is used to guess which reading was intended.
_KO_SINO_DIGITS = ("", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구")


def _sino_korean_number_word(value: int) -> str:
    tens, ones = divmod(value, 10)
    return (("" if tens == 1 else _KO_SINO_DIGITS[tens]) + "십" if tens else "") + (
        _KO_SINO_DIGITS[ones] if ones else ""
    )


_KO_SINO_DAY_WORDS = {
    _sino_korean_number_word(value): value for value in range(1, 32)
}
_KO_DAY_TOKEN_END = r"(?:$|[\s.,!?;:)\]}'\"…])"
_KO_DAY_PARTICLE = r"(?:부터|까지|동안|째|에|은|는|이|가|간|후|전)"
_KO_DAY_SUFFIX = (
    r"(?:" + _KO_DAY_TOKEN_END
    + r"|입니다" + _KO_DAY_TOKEN_END
    + r"|" + _KO_DAY_PARTICLE + r"(?=" + _KO_DAY_TOKEN_END + r"))"
)
_KO_SPELLED_SINO_DAY_RE = re.compile(
    r"(?<![A-Za-z0-9가-힣])(?P<word>"
    + "|".join(sorted(_KO_SINO_DAY_WORDS, key=len, reverse=True))
    + r")\s*일(?=" + _KO_DAY_SUFFIX + r")"
)

# Native day words are not calendar ordinals: they lexically denote elapsed
# days.  This deliberately small, closed vocabulary is bounded on both sides;
# in particular it does not scan arbitrary Hangul compounds for numeral
# syllables.  More forms should be added only with paired safety tests.
_KO_NATIVE_DAY_WORDS = {
    "하루": 1, "이틀": 2, "사흘": 3, "나흘": 4, "닷새": 5,
    "엿새": 6, "이레": 7, "여드레": 8, "아흐레": 9, "열흘": 10,
    "보름": 15,
}
_KO_NATIVE_DAY_RE = re.compile(
    r"(?<![A-Za-z0-9가-힣])(?P<word>"
    + "|".join(sorted(_KO_NATIVE_DAY_WORDS, key=len, reverse=True))
    + r")(?=" + _KO_DAY_SUFFIX + r")"
)


# 첫 is the bare adnominal "first" (첫 샷 = "the first shot"), the counterpart
# of a determiner-led English ordinal. The Korean discourse markers 첫째/둘째/셋째
# are excluded, as are their English counterparts ("First, ... second, ...").
_KO_ORDINAL_WORDS = {"첫번째": 1, "두번째": 2, "세번째": 3, "네번째": 4, "첫": 1}
_KO_SINO_ROUND_WORDS = {_sino_korean_number_word(value): value for value in range(1, 100)}
_KO_ORDINAL_RE = re.compile(
    # N주차 is "week N" (8월 2주차 = the second week of August): the same
    # ordinal as English "the second week" / "week 2".
    # N주주 is the same week ordinal with an ASR stutter on the 주.
    r"(?:(?:제\s*)?(?P<digit>\d+)\s*(?:주\s*차|주주|차|번째)|"
    r"(?P<word>첫\s*번째|두\s*번째|세\s*번째|네\s*번째|첫(?!째))|"
    # Attach 차 to a spelled numeral only before a round-bearing work noun.
    # A separated 이 차 and compounds like 이차 전지 have other meanings.
    r"(?<!\w)(?:제[ \t]*)?(?P<round>" + "|".join(_KO_SINO_ROUND_WORDS)
    + r")차(?=[ \t]*(?:검사|검토|점검|시험)))"
)
_KO_CLOCK_TIME_RE = re.compile(r"(?<!\d)\d{1,2}\s*시\s*\d{1,2}\s*분")
_EN_NAMED_ROUND_VALUES = {"primary": 1, "secondary": 2, "tertiary": 3}
_EN_NAMED_ROUND_RE = re.compile(
    r"\b(primary|secondary|tertiary)\s+(?:inspection|examination|review|check|test)s?\b",
    re.IGNORECASE,
)

_PART_SEPARATOR_RE = re.compile(r"[._/-]")
_PART_ID_NORMALIZE_RE = re.compile(r"[._/]+")
_PART_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<id>(?=[A-Za-z0-9._/-]*[A-Za-z])"
    r"(?=[A-Za-z0-9._/-]*\d)[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)+)"
    r"(?![A-Za-z0-9])"
)
# 2026-08-06 audit (E-6): two shapes _PART_ID_RE matched that are not part
# numbers, both measured on eval/adversarial.
#   * "0.05mm" (nu01) -- a decimal + unit, which the '.' made look like a
#     segmented identifier. It was being counted as a part_id AND stealing the
#     span from the quantity extractor, so a real mm->in unit swap on that
#     value could never be reported as layer_a_value_unit_swapped.
#   * "4-cavity" (nu09) -- the English hyphenated numeric ADJECTIVE ("4-cavity
#     tool", "3-phase", "24-hour"). Korean has no counterpart shape, so every
#     correct translation of one reported layer_a_value_dropped.
# Both rejections are shape-based and deliberately narrow: an uppercase or
# mixed-case identifier (INZ-45021-C, AB-1234/X) is untouched, and the
# adjective rule needs 3+ lowercase letters, so a short lowercase revision
# suffix ("45021-c") is still read as a part number while an English word
# ("cavity", "phase", "hour") is not.
_NUMBER_WITH_UNIT_RE = re.compile(
    rf"{_SIGNED_NUM}(?:[kK](?![A-Za-z]))?\s*{_UNIT}", re.IGNORECASE
)
_NUMERIC_ADJECTIVE_RE = re.compile(r"\d+-[a-z]{3,}")


DIGIT_VALUE = re.compile(r"\d+(?:[.,]\d+)*")
_NAME_QUANTITY = re.compile(
    rf"[+−-]?{DIGIT_VALUE.pattern}(?:\s*{_UNIT}(?![A-Za-z]))?", re.IGNORECASE
)
EN_NEGATION = re.compile(
    r"\b(?:not|never|cannot|unable|without|none)\b|n't\b|\bno longer\b|"
    r"\bno\b(?!\.?\s*\d)(?!\s+(?:later|more|less|fewer|earlier|greater|higher|lower)\b)", re.I)
KO_NEGATION = re.compile(
    r"않|(?<![가-힣])안\s|못|없|아니|불가|불합|미흡|미달|미완|금지|거부|부적합|말 것|\bNG\b|중단|취소")


def preserves_name_facts(before: str, after: str) -> bool:
    """A name substitution must preserve explicit numbers, measurements and negations."""
    return all(pattern.findall(before) == pattern.findall(after)
               for pattern in (_NAME_QUANTITY, EN_NEGATION, KO_NEGATION))


def _is_part_id_shaped(raw: str) -> bool:
    return not (
        _NUMBER_WITH_UNIT_RE.fullmatch(raw) or _NUMERIC_ADJECTIVE_RE.fullmatch(raw)
        or re.fullmatch(rf"{_SIGNED_NUM}[kK]", raw, re.IGNORECASE)
    )


_LABELED_NUMERIC_PART_RE = re.compile(
    r"(?:\bP/N\b|\bpart(?:\s+number)?\b|품번|부품\s*번호)\s*[:#]?\s*"
    r"(?P<id>\d{4,}(?:[-/.]\d+)*)", re.IGNORECASE,
)
# Compact codes need an explicit label to distinguish them from tokens such as
# CO2. Use ASCII boundaries so Korean particles can attach directly to a code.
_COMPACT_PART = r"[A-Za-z]+[0-9][A-Za-z0-9]*(?![A-Za-z0-9_/-]|\.[A-Za-z0-9])"
_COMPACT_PART_RE = re.compile(rf"(?<![A-Za-z0-9_/-])(?<![A-Za-z0-9]\.){_COMPACT_PART}")
_LABELED_COMPACT_PART_RE = re.compile(
    rf"(?i:\bP/N\b|\bpart\s+number\b|품번|부품\s*번호)\s*[:#]?\s*(?P<id>{_COMPACT_PART})"
)
# Korean ASR can render a spoken code as individual comma-delimited symbols.
# Require a part label and a particle on the complete run. Exclude explicit lists.
_LABELED_SPELLED_PART_RE = re.compile(
    r"(?:품번|부품[ \t]*번호)[ \t]*[:#]?[ \t]*"
    r"(?P<id>[A-Z](?:[ \t]*,[ \t]*[A-Z])+(?:[ \t]*,[ \t]*[0-9]){2,})"
    r"(?=[은는을를](?=[ \t.!?]|$))"
    r"(?![은는을를][ \t]+(?:모두|각각|전부)(?=[ \t.!?]|$))"
)
_SPELLED_PART_SEPARATOR_RE = re.compile(r"[, \t]")
# 2026-08-06 audit (E-6): spoken counts are words, not digits -- "forty parts",
# "three weeks" -- and both languages do it, so the digit-only value pattern
# made a correct translation look like an added/dropped quantity (measured:
# nu05, ro03). Korean native numerals are guarded by a Hangul lookbehind
# because they are also ordinary word endings: without it "중요한 개선"
# ("important improvement") contains the substring "한 개" and would extract a
# phantom "1 piece".
_EN_CARDINAL_WORDS = {
    "zero": "0",
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40",
    "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
    "ninety": "90",
}
_KO_CARDINAL_WORDS = {
    "한": "1", "하나": "1", "두": "2", "둘": "2", "세": "3", "셋": "3",
    "네": "4", "넷": "4", "다섯": "5", "여섯": "6", "일곱": "7", "여덟": "8",
    "아홉": "9", "열": "10", "열한": "11", "열두": "12", "스무": "20",
    "스물": "20", "서른": "30", "마흔": "40", "쉰": "50",
}
_EN_SCALE_WORDS = {"dozen": 12, "hundred": 100, "thousand": 1000, "million": 1000000, "billion": 1000000000}
_KO_DECIMAL_SCALE = {"천": 1000, "만": 10000, "억": 100000000}
_EN_DECIMAL_SCALE = {"dozen": 12, "hundred": 100, "thousand": 1000, "million": 1000000, "billion": 1000000000}
# Read a descending 만 + 천 count as a single value (1만 5천 = 15,000).
_KO_MAN_CHEON = rf"(?P<man>{_INTEGER})\s*만\s*(?P<cheon>[1-9])\s*천"
_KO_SCALED_NUM = rf"(?:{_KO_MAN_CHEON}(?!\s*[천만억\d])|{_NUM}\s*[천만억])"
_EN_SCALED_NUM = rf"{_SIGNED_NUM}\s+(?:dozen|hundred|thousand|million|billion)\b"
_EN_NUMBER_WORD_PATTERN = "|".join(sorted(
    set(_EN_CARDINAL_WORDS) | set(_EN_SCALE_WORDS), key=len, reverse=True))
_EN_CARDINAL_TOKEN = rf"(?:(?:hundred|thousand|million|billion)\s+and|{_EN_NUMBER_WORD_PATTERN})"
_EN_DECIMAL_DIGITS = {word: value for word, value in _EN_CARDINAL_WORDS.items() if int(value) < 10} | {"oh": "0"}
_EN_DECIMAL_DIGIT = "|".join(_EN_DECIMAL_DIGITS)
# A spoken count above twenty is almost always COMPOUND ("twenty-five parts",
# "two hundred fifty"). Matching only the trailing word would produce a WRONG
# value (5, 50) rather than none -- worse, because a wrong value can align with
# a corrupted translation and certify it. Found by the 2026-08-06 adversarial
# review; the run is parsed as a whole instead.
_EN_CARDINAL_RUN = rf"(?:{_EN_CARDINAL_TOKEN})(?:[\s\u2010\u2011-]+(?:{_EN_CARDINAL_TOKEN}))*"
_EN_FRACTION_RUN = rf"(?:{_EN_DECIMAL_DIGIT})(?:[\s\u2010\u2011-]+(?:{_EN_DECIMAL_DIGIT}))*"
_EN_NUMBER_RUN = (
    rf"(?:(?:minus|negative)[\s\u2010\u2011-]+)?"
    rf"(?:{_EN_CARDINAL_RUN}(?:[\s\u2010\u2011-]+(?:point|decimal)[\s\u2010\u2011-]+{_EN_FRACTION_RUN})?"
    rf"|(?:point|decimal)[\s\u2010\u2011-]+{_EN_FRACTION_RUN})"
    rf"(?:[\s\u2010\u2011-]+(?:thousand|million|billion))?"
)
_KO_CARDINAL_PATTERN = "|".join(sorted(_KO_CARDINAL_WORDS, key=len, reverse=True))
_KO_ITEM_ONES = "한|두|세|네|다섯|여섯|일곱|여덟|아홉"
_KO_ITEM_TENS = dict(zip("열 스물 서른 마흔 쉰 예순 일흔 여든 아흔".split(), range(10, 100, 10)))
_KO_NATIVE_ITEM_RE = re.compile(
    rf"(?<!\w)(?:(?P<tens>{'|'.join(_KO_ITEM_TENS)})(?:\s*(?P<ones>{_KO_ITEM_ONES}))?"
    rf"|(?P<single>스무|{_KO_ITEM_ONES}))\s*개"
    r"(?=(?:[은는이가을를만도씩와과로의]|으로|까지|부터|입니다|이고|이며|예요)?(?!\w))"
)
_KO_FLOW_DURATION = (
    rf"\d+|(?:{'|'.join(_KO_ITEM_TENS)})(?:[ \t]*(?:{_KO_ITEM_ONES}))?"
    rf"|{_KO_CARDINAL_PATTERN}|[일이삼사오육칠팔구십백천만]+"
)
_KO_PER_MINUTE_RE = re.compile(rf"(?<![가-힣\d])(?:(?P<duration>{_KO_FLOW_DURATION})[ \t]*)?분당[ \t]*$")


def _english_number_run_value(run: str) -> str | None:
    """Value of a spoken English number run ("twenty-five" -> 25). None when
    the run is not a well-formed number."""
    words = re.split(r"[\s\u2010\u2011-]+", run.strip().casefold())
    negative = words[0] in {"minus", "negative"}
    if negative:
        words = words[1:]
    if "point" in words or "decimal" in words:
        scale = _EN_DECIMAL_SCALE.get(words[-1], 1)
        if words[-1] in _EN_DECIMAL_SCALE:
            words = words[:-1]
        point = next(i for i, word in enumerate(words) if word in {"point", "decimal"})
        whole = _english_number_run_value(" ".join(words[:point])) if point else "0"
        fraction = words[point + 1:]
        if whole is None or not fraction or any(
            word not in _EN_DECIMAL_DIGITS
            for word in fraction
        ):
            return None
        digits = "".join(_EN_DECIMAL_DIGITS[word] for word in fraction).rstrip("0")
        value = whole + ("." + digits if digits else "")
        return _number(Decimal(("-" if negative else "") + value) * scale)
    if "and" in words:
        if any(i == 0 or words[i - 1] not in _EN_SCALE_WORDS
               or i == len(words) - 1 for i, word in enumerate(words) if word == "and"):
            return None
        words = [word for word in words if word != "and"]
    if "zero" in words:
        return "0" if words == ["zero"] else None
    groups: list[tuple[int, int]] = []
    current = 0
    previous_cardinal: int | None = None
    previous_scale: int | None = None
    for word in words:
        scale = _EN_SCALE_WORDS.get(word)
        if scale is not None and scale == previous_scale:
            return None
        previous_scale = scale
        if scale in {12, 100}:
            current = (current or 1) * scale
            previous_cardinal = None
        elif scale is not None:
            while groups and groups[-1][1] < scale:
                current += groups.pop()[0]
            groups.append(((current or 1) * scale, scale))
            current = 0
            previous_cardinal = None
        elif word in _EN_CARDINAL_WORDS:
            cardinal = int(_EN_CARDINAL_WORDS[word])
            if previous_cardinal is not None and not (
                previous_cardinal >= 20 and previous_cardinal % 10 == 0
                and 1 <= cardinal <= 9
            ):
                return None
            current += cardinal
            previous_cardinal = cardinal
        else:
            return None
    value = sum(amount for amount, _ in groups) + current
    return str(-value if negative else value) if value else None


# Native Korean numerals also occur as ordinary syllables ("한 대리님" is
    # Unrelated proper nouns must never use the item-count pattern.
# as a quantity. Keep other numeral words out of the general unit pattern.
_QUANTITY_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?P<value>{_KO_NEGATIVE_CELSIUS_NUM}|{_KO_SCALED_NUM}|{_EN_SCALED_NUM}|{_SIGNED_NUM}(?:[kK](?![A-Za-z]))?|(?:{_EN_NUMBER_RUN})(?![A-Za-z]))"
    rf"\s*(?P<unit>{_UNIT})(?![A-Za-z])",
    re.IGNORECASE,
)
_MANDARIN_DIGITS = dict(zip("零一二三四五六七八九", range(10)))
_MANDARIN_DIGITS.update({"〇": 0, "两": 2, "兩": 2})
_MANDARIN_COUNT_LOWER_BOUND_RE = re.compile(
    rf"(?<![\d.,+−零〇一二两兩三四五六七八九十百千万萬亿億几幾数數点點负負-])"
    rf"(?:(?P<digits>{_INTEGER})|(?P<tens>[一二三四五六七八九]?)十"
    rf"(?P<ones>[一二三四五六七八九]?))\s*多\s*[个個颗顆件]"
)
_MANDARIN_QUANTITY_RE = re.compile(
    rf"(?<![\d零〇一二两兩三四五六七八九十百千万萬亿億点點正负負])"
    rf"(?P<sign>[负負])?"
    rf"(?:(?P<tens>[一二三四五六七八九]?)十(?P<ones>[一二三四五六七八九]?)"
    rf"|(?P<single>[零〇一二两兩三四五六七八九]))"
    rf"(?:[点點](?P<decimal>[零〇一二三四五六七八九]+))?"
    rf"\s*(?P<unit>{_MANDARIN_UNIT})"
)
# Every numeric VALUE stated anywhere in a text, whether or not a unit is
# attached to it. Used only to decide whether a numeral-classifier mismatch is
# a real value change (see _CLASSIFIER_UNITS below), never to create a fact.
_BARE_VALUE_RE = re.compile(
    rf"{_KO_SCALED_NUM}|{_EN_SCALED_NUM}|{_NUM}|\b(?:{_EN_NUMBER_RUN})\b"
    rf"|(?<![가-힣])(?:{_KO_CARDINAL_PATTERN})(?![가-힣])",
    re.IGNORECASE,
)
_OUT_OF_COUNT_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?P<numerator>{_NUM}|(?:{_EN_NUMBER_RUN}))"
    rf"\s+out\s+of\s+(?:a\s+)?"
    rf"(?P<denominator>{_NUM}|(?:{_EN_NUMBER_RUN}))(?![A-Za-z])",
    re.IGNORECASE,
)
# 2026-08-06 audit (E-6): Korean grammar REQUIRES a numeral classifier after a
# count ("120개"); English routinely omits the noun entirely ("120 total",
# "twelve more"). So a correct translation legitimately gains or loses one of
# these words while the number itself is untouched, and the multiset alignment
# read that as a hallucinated / dropped fact (measured: nu09, nu10). When the
# same VALUE is stated on the other side, a classifier-only difference is a
# grammar difference, not a safety event, and is excused.
#
# Deliberately limited to pure classifiers. A PHYSICAL unit (Nm, kPa, mm, °C,
# %) carries meaning that a bare number does not, so "3 bar" -> "3" stays a
# hard layer_a_value_dropped -- that is the pressure/power confusion class this
# validator exists for.
_CLASSIFIER_UNITS = frozenset({"개", "명", "대", "회"})

# Count nouns are explicit item counts, not bare digits that can alibi a
# dropped classifier with an unrelated line number or date.
_EN_ITEM_COUNT_RE = re.compile(
    rf"(?<![\w.,+−-])(?P<value>{_NUM}|(?:{_EN_NUMBER_RUN}))(?![A-Za-z])"
    r"\s+(?P<noun>(?:(?:defective|finished)\s+)?"
    r"(?:bolts?|brackets?|covers?|samples?|products?|items?|pieces?|parts|units?))\b",
    re.IGNORECASE,
)
_EN_COMPONENT_COUNT_VALUE = rf"(?:{_EN_SCALED_NUM}|{_SIGNED_NUM}|{_EN_NUMBER_RUN})"
_EN_COMPONENT_NOUN = (
    r"(?:coolant\s+)?manifolds?|(?:check\s+)?valves?|"
    r"bracket[ \t]+box(?:es)?|(?:mounting\s+)?brackets?|bolts?|nuts?|covers?|housings?"
)
_EN_COMPONENT_COUNT_RE = re.compile(
    rf"(?<![\w.,+−–—‐‑-])(?P<value>{_EN_COMPONENT_COUNT_VALUE})[ \t]+"
    rf"(?P<noun>{_EN_COMPONENT_NOUN})"
    r"(?:\b|(?=(?:[은는이가을를와과도만에로의]|으로|에서|부터|까지)(?!\w)))",
    re.IGNORECASE,
)
_EN_DETACHED_COMPONENT_HEAD_RE = re.compile(
    rf"^\s*(?P<noun>{_EN_COMPONENT_NOUN})[ \t]+(?=(?:we|they|it|i|the)\b|\d)", re.IGNORECASE,
)
_EN_TORQUE_COMMAND_RE = re.compile(r"^\s*(?:please[ \t]+)?(?:apply|torque|tighten)\b", re.IGNORECASE)
_EN_COMPONENT_REFERENCE_RE = re.compile(
    r"\b(?:line|station|fixture|cavity|drawing|model|part|number|no\.?|iso|din|astm)[ \t]*[:#]?[ \t]*$"
    rf"|(?<!\w){_EN_COMPONENT_COUNT_VALUE}[ \t]*(?:to\b|[-–—])[ \t]*$"
    rf"|\bbetween[ \t]+{_EN_COMPONENT_COUNT_VALUE}[ \t]+and[ \t]*$",
    re.IGNORECASE,
)
_COUNT_NOUN_TRANSLATIONS = {
    "브래킷": r"brackets?", "브라켓": r"brackets?",
    "덮개": r"covers?", "커버": r"covers?", "볼트": r"bolts?",
    "불량품": r"defective\s+(?:products?|items?|pieces?|parts|units?)",
    "완제품": r"finished\s+(?:products?|items?|pieces?|parts|units?)",
    "부품": r"parts", "제품": r"products?", "샘플": r"samples?",
}
_KO_COUNT_NOUN = "|".join(_COUNT_NOUN_TRANSLATIONS)
_KO_COUNT_NOUN_BEFORE_RE = re.compile(rf"(?<![가-힣])(?P<noun>{_KO_COUNT_NOUN})\s*$")
_KO_COUNT_NOUN_AFTER_RE = re.compile(
    rf"의[ \t]+(?P<noun>{_KO_COUNT_NOUN})"
    r"(?=(?:[은는이가을를와과도만에로의]|으로|에서|부터|까지)?(?!\w))"
)
_KO_COMPONENT_NAMES = {
    "manifold": ("매니폴드", "냉각수 매니폴드"),
    "valve": ("밸브", "체크 밸브"),
    "bracket": ("브래킷", "브라켓"),
    "bracket box": ("브래킷 박스", "브래킷박스", "브라켓 박스", "브라켓박스"),
    "bolt": ("볼트",),
    "nut": ("너트",),
    "cover": ("커버", "덮개"),
    "housing": ("하우징",),
}
COUNTED_COMPONENT_KOREAN = {component: names[0] for component, names in _KO_COMPONENT_NAMES.items()}
_KO_COUNTED_COMPONENTS = {
    name: component for component, names in _KO_COMPONENT_NAMES.items() for name in names
}
_KO_COUNTED_COMPONENT = "|".join(
    re.escape(name).replace(r"\ ", "[ \t]+")
    for name in sorted(_KO_COUNTED_COMPONENTS, key=len, reverse=True)
)
_KO_COMPONENT_BEFORE_COUNT_RE = re.compile(
    rf"(?<![가-힣])(?P<noun>{_KO_COUNTED_COMPONENT})(?:[은는이가을를])?[ \t]*$"
)
_KO_COMPONENT_AFTER_COUNT_RE = re.compile(
    rf"의[ \t]+(?P<noun>{_KO_COUNTED_COMPONENT})"
    r"(?=(?:[은는이가을를와과도만에로의]|으로|에서|부터|까지)?(?!\w))"
)
_GLOSSARY_BEFORE_KO_COUNT_RE = re.compile(r"(\[\[G\d+\]\])[ \t]+$")
_GLOSSARY_AFTER_KO_COUNT_RE = re.compile(r"의[ \t]+(\[\[G\d+\]\])")
_KO_PARTITIVE_AFTER_COUNT_RE = re.compile(r"[ \t]+중(?:에서|에)?(?=[ \t]|$)")
_KO_PARTITIVE_COUNT_GAP_RE = re.compile(r"[ \t]+중(?:에서|에)?[ \t]+")
_KO_UNRESOLVED_COMPONENT_COUNT_RE = re.compile(r"(?<![가-힣])열도[ \t,]+(?=개를(?![가-힣]))")


def korean_unresolved_component_counts(text: str) -> list[re.Match[str]]:
    """Find the invalid native-tens reading in the position of a component count."""
    return [match for match in _KO_UNRESOLVED_COMPONENT_COUNT_RE.finditer(text)
            if _KO_COMPONENT_BEFORE_COUNT_RE.search(text, 0, match.start())]


def _language(surface: str) -> Language:
    if re.search(r"[가-힣]", surface):
        return "ko"
    if re.search(r"[A-Za-z]", surface):
        return "en"
    return "und"


def _number(value: str | Decimal) -> str | None:
    if isinstance(value, str):
        if value.startswith("−"):
            value = "-" + value[1:]
        elif value.startswith("영하"):
            value = "-" + value[2:].lstrip()
        compound = re.fullmatch(_KO_MAN_CHEON, value.strip())
        if compound:
            value = str(
                Decimal(compound["man"].replace(",", "")) * _KO_DECIMAL_SCALE["만"]
                + Decimal(compound["cheon"]) * _KO_DECIMAL_SCALE["천"]
            )
        scaled = re.fullmatch(rf"\s*({_NUM})\s*([천만억])\s*", value)
        if scaled:
            value = str(Decimal(scaled.group(1).replace(",", "")) * _KO_DECIMAL_SCALE[scaled.group(2)])
        else:
            scaled = re.fullmatch(rf"\s*({_SIGNED_NUM})\s+(dozen|hundred|thousand|million|billion)\s*", value, re.IGNORECASE)
            if scaled:
                value = str(Decimal(scaled.group(1).replace(",", "")) * _EN_DECIMAL_SCALE[scaled.group(2).casefold()])
    if isinstance(value, str) and value.casefold().endswith("k"):
        value = str(Decimal(value[:-1].replace(",", "")) * 1000)
    if isinstance(value, str) and not value.strip().lstrip("+-")[:1].isdigit():
        # A spoken count arrives as a word ("forty parts", "twenty-five",
        # "열두 개"); normalize it onto the same digit string its numeral form
        # would produce so the two languages compare as the same fact.
        spelled = (
            _KO_CARDINAL_WORDS.get(value.strip())
            or _english_number_run_value(value)
        )
        if spelled is None:
            return None
        value = spelled
    number = value if isinstance(value, Decimal) else Decimal(value.replace(",", "").lstrip("+"))
    if number == 0:
        return "0"
    rendered = format(number.normalize(), "f")
    return rendered.rstrip("0").rstrip(".") if "." in rendered else rendered


def _unit(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip()
    if rate := _FLOW_RATE_RE.fullmatch(value):
        volume = rate["volume"]
        return f"{_UNIT_ALIASES.get(volume.casefold(), volume)}/min"
    return _UNIT_ALIASES.get(value.casefold(), value)


def _span(match: re.Match[str], group: str | None = None) -> SourceSpan:
    start, end = match.span(group) if group else match.span()
    return SourceSpan(start, end, match.string[start:end])


def _overlaps(span: tuple[int, int], occupied: list[tuple[int, int]]) -> bool:
    span_start, span_end = span
    for start, end in occupied:
        if span_start < end and start < span_end:
            return True
    return False


def _extract_dates(text: str) -> list[CalendarDate]:
    result: list[CalendarDate] = []
    occupied: list[tuple[int, int]] = []
    has_year_prefix = "19" in text or "20" in text
    has_english_month = _EN_MONTH_TOKEN_RE.search(text) is not None
    for pattern, language in (
        (_ISO_DATE_RE, "und"), (_KO_DATE_RE, "ko"), (_ZH_DATE_RE, "zh"),
        (_EN_MONTH_FIRST_RE, "en"), (_EN_DAY_FIRST_RE, "en"),
        (_EN_MONTH_YEAR_RE, "en"),
    ):
        if (language == "ko" and "월" not in text) or (language == "zh" and "年" not in text):
            continue
        if language in {"und", "zh"} and not has_year_prefix:
            continue
        if language == "en" and not has_english_month:
            continue
        for match in pattern.finditer(text):
            if _overlaps(match.span(), occupied):
                continue
            groups = match.groupdict()
            raw_month = groups["month"]
            month = int(raw_month) if raw_month.isdigit() else _MONTHS[raw_month.casefold()]
            raw_day = groups.get("day")
            raw_year = groups.get("year")
            # 2026-08-06 audit (E-6): a month with neither a day nor a year is
            # not a date fact on EITHER side. English already refused it
            # (_EN_MONTH_YEAR_RE requires the year, because "may"/"march" are
            # ordinary words); Korean's optional day/year groups accepted a
            # bare "7월", so "7월 출하" and its correct "shipping in July"
            # disagreed and every such translation hard-failed with
            # layer_a_value_dropped. The bare month is still checked -- by
            # translate_validators' month_mismatch, which reads the Korean 월
            # digit against the English month NAME and needs no date parse.
            if raw_day is None and raw_year is None:
                continue
            result.append(CalendarDate(
                _span(match), language,
                int(raw_year) if raw_year else None,
                month,
                int(raw_day) if raw_day else None,
            ))
            occupied.append(match.span())
    return sorted(result, key=lambda item: item.span.start)


def _extract_tolerances(text: str) -> list[Tolerance]:
    if not _TOL_MARKER_RE.search(text):
        return []
    result: list[Tolerance] = []
    occupied: list[tuple[int, int]] = []
    for pattern, asymmetric in ((_ASYMMETRIC_TOL_RE, True), (_SYMMETRIC_TOL_RE, False)):
        for match in pattern.finditer(text):
            if _overlaps(match.span(), occupied):
                continue
            nominal = _number(match.group("nominal")) if match.group("nominal") else None
            plus = _number(match.group("plus") if asymmetric else match.group("delta"))
            minus = _number(match.group("minus") if asymmetric else match.group("delta"))
            lower = upper = None
            if nominal is not None:
                lower = _number(Decimal(nominal) - Decimal(minus))
                upper = _number(Decimal(nominal) + Decimal(plus))
            result.append(Tolerance(
                _span(match), _language(match.group(0)), nominal, plus, minus,
                _unit(match.group("unit")), lower, upper,
            ))
            occupied.append(match.span())
    return sorted(result, key=lambda item: item.span.start)


def spelled_part_ids(text: str) -> list[PartId]:
    """Recognize explicitly labeled codes written as individual symbols."""
    return [
        PartId(_span(match, "id"), "ko", _SPELLED_PART_SEPARATOR_RE.sub("", match["id"]))
        for match in _LABELED_SPELLED_PART_RE.finditer(text)
    ]


def _extract_part_ids(text: str) -> list[PartId]:
    result = spelled_part_ids(text)
    occupied = {(part.span.start, part.span.end) for part in result}
    for pattern in (_PART_ID_RE, _LABELED_NUMERIC_PART_RE, _LABELED_COMPACT_PART_RE):
        if pattern is _PART_ID_RE and not _PART_SEPARATOR_RE.search(text):
            continue
        for match in pattern.finditer(text):
            span = match.span("id")
            if span in occupied:
                continue
            raw_id = match.group("id")
            if pattern is _PART_ID_RE and not _is_part_id_shaped(raw_id):
                continue
            result.append(PartId(
                _span(match, "id"), _language(match.group(0)),
                raw_id if pattern is _LABELED_COMPACT_PART_RE
                else _PART_ID_NORMALIZE_RE.sub("-", raw_id).upper(),
            ))
            occupied.add(span)
    return sorted(result, key=lambda item: item.span.start)


def _extract_component_counts(text: str, occupied: list[tuple[int, int]]) -> list[Quantity]:
    counts = []
    for match in _EN_COMPONENT_COUNT_RE.finditer(text):
        if _overlaps(match.span(), occupied) or _EN_COMPONENT_REFERENCE_RE.search(text, 0, match.start()):
            continue
        raw_value = match["value"]
        value = _number(raw_value)
        # Bare year-shaped digits can label a model. Keep their original
        # numeral protection without turning the label into an item count.
        if value is None or "." in value or re.fullmatch(r"(?:19|20)\d{2}", raw_value):
            continue
        if abs(int(value)) != 1 and not match["noun"].casefold().endswith("s"):
            continue
        counts.append(Quantity(_span(match), "en", value, "개"))
    return counts


def extract_layer_a(text: str, *, component_counts: bool = True) -> LayerAExtraction:
    """Extract quantities, dates, ordinals, tolerances, and part IDs."""
    text = text or ""
    ascii_only = text.isascii()
    dates = _extract_dates(text)
    tolerances = _extract_tolerances(text)
    part_ids = _extract_part_ids(text)
    occupied = [(item.span.start, item.span.end) for item in (*dates, *tolerances, *part_ids)]
    # "4시 20분" is a clock time ("4:20"), not twenty minutes of duration. The
    # digits are still compared as plain numbers by the number-preservation
    # check, so a changed hour or minute is still caught there.
    occupied.extend(m.span() for m in _KO_CLOCK_TIME_RE.finditer(text))

    # Spans where an English ordinal WORD is not a counted position -- an
    # adverb, a discourse marker, or a fixed QMS term (see
    # _EN_NON_ORDINAL_WORD_RE). Those are not Layer A facts.
    non_ordinal = [m.span() for m in _EN_NON_ORDINAL_WORD_RE.finditer(text)]

    ordinals: list[Ordinal] = []
    for pattern, language in (
        (_EN_ORDINAL_RE, "en"),
        (_KO_ORDINAL_RE, "ko"),
    ):
        if language == "ko" and ascii_only:
            continue
        for match in pattern.finditer(text):
            if _overlaps(match.span(), occupied):
                continue
            if language == "en" and match.group("word") and _overlaps(match.span(), non_ordinal):
                continue
            if match.group("digit"):
                value = int(match.group("digit"))
            elif language == "en" and match.groupdict().get("weekno"):
                value = int(match.group("weekno"))
            elif language == "en":
                value = _EN_ORDINAL_WORDS[match.group("word").casefold()]
            elif match.group("round") is not None:
                value = _KO_SINO_ROUND_WORDS[match.group("round")]
            else:
                value = _KO_ORDINAL_WORDS["".join(match.group("word").split())]
            ordinals.append(Ordinal(_span(match), language, value))
            occupied.append(match.span())

    # A bare Korean "N일" (digit or Sino-Korean spelling) that no CalendarDate
    # / tolerance / part-id / ordinal already claimed. It is emitted WITHOUT a
    # kind decision -- see the note above _KO_BARE_DAY_RE -- and takes the span
    # so the quantity extractor does not additionally emit Quantity(N, 일) for
    # the same characters.
    day_references: list[DayReference] = []
    lexical_ambiguities: list[LexicalAmbiguity] = []
    day_patterns = (_KO_BARE_DAY_RE, _KO_SPELLED_SINO_DAY_RE) if "일" in text else ()
    for pattern in day_patterns:
        for match in pattern.finditer(text):
            if _overlaps(match.span(), occupied):
                continue
            if (
                pattern is _KO_SPELLED_SINO_DAY_RE
                and match.group("word") == "일"
                and re.match(r"(?:\s+|이\s+)[가-힣]", text[match.end():])
            ):
                # 일일 + noun is the productive adjective "daily" (일일
                # 점검/보고/업무), not a value-1 calendar/duration claim.
                # Particle/copula forms such as 일일에/일일입니다 remain
                # representable because they do not enter this branch.
                continue
            if (
                pattern is _KO_SPELLED_SINO_DAY_RE
                and match.group("word") == "이"
                and text.startswith("은", match.end())
            ):
                # "이 일은 ..." / "이일은 ..." is the topic "this work/job", not
                # a value-2 day claim (owner decision). 이 일이 stays ambiguous.
                continue
            value = (
                int(match.group("digit"))
                if pattern is _KO_BARE_DAY_RE
                else _KO_SINO_DAY_WORDS[match.group("word")]
            )
            day_references.append(DayReference(_span(match), "ko", value))
            if (
                pattern is _KO_SPELLED_SINO_DAY_RE
                and match.group("word") == "이"
                and match.end() - match.end("word") > 1
            ):
                # Spaced 이 일 also admits demonstrative + work-noun reading.
                # Do not choose from nearby predicates or the translation;
                # retain the existing numeric protection unchanged.
                lexical_ambiguities.append(LexicalAmbiguity(
                    _span(match), "ko", ("sino_day", "demonstrative_work")
                ))
            occupied.append(match.span())

    # Unlike ambiguous Sino-Korean N일, these native words have a definite
    # duration reading and align as ordinary day quantities.
    native_day_quantities: list[Quantity] = []
    native_matches = () if ascii_only else _KO_NATIVE_DAY_RE.finditer(text)
    for match in native_matches:
        if _overlaps(match.span(), occupied):
            continue
        native_day_quantities.append(Quantity(
            _span(match), "ko", str(_KO_NATIVE_DAY_WORDS[match.group("word")]), "일"
        ))
        occupied.append(match.span())

    quantities = native_day_quantities
    native_item_matches = () if ascii_only else _KO_NATIVE_ITEM_RE.finditer(text)
    for match in native_item_matches:
        if _overlaps(match.span(), occupied):
            continue
        value = _KO_ITEM_TENS.get(match["tens"], 0) + int(
            _KO_CARDINAL_WORDS.get(match["ones"] or match["single"], "0")
        )
        quantities.append(Quantity(_span(match), "ko", str(value), "개"))
        occupied.append(match.span())
    for match in _QUANTITY_RE.finditer(text):
        if _overlaps(match.span(), occupied):
            continue
        unit = _unit(match.group("unit"))
        # 도 is also the additive particle "also". In "티어4도" it
        # attaches to a word, whereas 65도 and 샘플3개 remain quantities.
        if unit == "도" and (value_start := match.start("value")) > 0 and text[value_start - 1].isalnum():
            continue
        # An unvalued spoken run is not a fact.
        value = _number(match.group("value"))
        if value is None:
            continue
        span = _span(match)
        if unit in {"L", "mL", "cc"}:
            prefix = _KO_PER_MINUTE_RE.search(text, 0, span.start)
            if prefix is not None and prefix["duration"] is None:
                span = SourceSpan(prefix.start(), span.end, text[prefix.start():span.end])
                unit = f"{unit}/min"
        quantities.append(Quantity(span, _language(span.text), value, unit))
    mandarin_matches = () if ascii_only else _MANDARIN_QUANTITY_RE.finditer(text)
    for match in mandarin_matches:
        if _overlaps(match.span(), occupied):
            continue
        if match["single"] is not None:
            integer = _MANDARIN_DIGITS[match["single"]]
        else:
            integer = 10 * _MANDARIN_DIGITS.get(match["tens"], 1)
            integer += _MANDARIN_DIGITS.get(match["ones"], 0)
        decimal = "".join(str(_MANDARIN_DIGITS[digit]) for digit in match["decimal"] or "")
        sign = "-" if match["sign"] else ""
        value = _number(f"{sign}{integer}" + (f".{decimal}" if decimal else ""))
        quantities.append(Quantity(_span(match), "und", value, _unit(match["unit"])))
    if component_counts:
        quantities.extend(_extract_component_counts(
            text, occupied + [(item.span.start, item.span.end) for item in quantities],
        ))
    if tolerances:
        # A directly attached tolerance can omit the same measurement unit.
        adjacent_units = {}
        for item in quantities:
            if item.unit is None:
                continue
            end = _TOLERANCE_JOIN_RE.match(text, item.span.end).end()
            adjacent_units[end] = item.unit
            if item.unit == "Nm":
                torque_instruction = _KOREAN_TORQUE_TOLERANCE_JOIN_RE.match(text, end)
                if torque_instruction:
                    adjacent_units[torque_instruction.end()] = item.unit
        tolerances = [
            replace(item, unit=adjacent_units[item.span.start])
            if item.unit is None and item.nominal is None and item.span.start in adjacent_units
            else item
            for item in tolerances
        ]
    return LayerAExtraction(
        "layer-a-v1",
        tuple(sorted(quantities, key=lambda item: item.span.start)),
        tuple(dates),
        tuple(sorted(ordinals, key=lambda item: item.span.start)),
        tuple(tolerances),
        tuple(part_ids),
        tuple(sorted(day_references, key=lambda item: item.span.start)),
        tuple(lexical_ambiguities),
    )


_PRESSURE_TERM = r"pressure(?:\s+(?:limit|setting|setpoint))?"
_PRESSURE_ASSIGNMENT = re.compile(
    rf"\b{_PRESSURE_TERM}\s+(?:is|was|reads|(?:should|must|shall) be)"
    r"(?:\s+(?:set|held|maintained)\s+(?:at|to))?\s+$"
    r"|\b(?:set|keep|hold|maintain|adjust|raise|lower|reduce|increase)\s+"
    r"(?:(?!(?:and|or|then|while|before|after|not|measuring|checking|monitoring|recording|testing)\b)"
    rf"[\w-]+\s+){{0,5}}{_PRESSURE_TERM}\s+(?:at|to)\s+$",
    re.IGNORECASE,
)
_KOREAN_PRESSURE_ASSIGNMENT = re.compile(r"\b압력(?:\s*(?:값|제한|한계|설정값))?(?:은|는|이|가|:)\s*$")
_KOREAN_PRESSURE_VALUE_END = re.compile(r"\s*(?:$|[.!?](?:\s|$)|(?:입니다|이다|이었습니다|이었다|이에요)\b)")


def pressure_has_incompatible_unit(text: str, quantities: tuple[Quantity, ...] | None = None) -> bool:
    """Match direct pressure assignments with an incompatible unit."""
    if "압력" not in text and "pressure" not in text.casefold():
        return False
    if quantities is None:
        quantities = extract_layer_a(text).quantities
    for quantity in quantities:
        before = text[:quantity.span.start]
        after = text[quantity.span.end:]
        unit = quantity.unit
        if _PRESSURE_ASSIGNMENT.search(before) and (
            unit in {"도", "°F", "W", "kW"}
            or (unit in {"kg", "g", "mg", "lb"} and re.match(r"\s*(?:[.!?](?:\s|$)|$)", after))
        ):
            return True
        if _KOREAN_PRESSURE_ASSIGNMENT.search(before) and (
            (unit in {"W", "kW"} and _KOREAN_PRESSURE_VALUE_END.match(after))
            or (unit in {"kg", "g", "mg"} and not after.lstrip().startswith(("-", "·", "⋅", "/", "×", "*")))
        ):
            return True
    return False


_DAY_REFERENCE_KIND = "day_reference"


def _fact_payloads(extraction: LayerAExtraction) -> list[dict]:
    """Return normalized facts without request-specific source spans."""
    payloads: list[dict] = []
    for item in extraction.quantities:
        payloads.append({
            "kind": "quantity",
            "value": item.value,
            "unit": item.unit,
        })
    for item in extraction.dates:
        payloads.append({
            "kind": "date",
            "year": item.year,
            "month": item.month,
            "day": item.day,
        })
    for item in extraction.ordinals:
        payloads.append({
            "kind": "ordinal",
            "value": item.value,
        })
    for item in extraction.tolerances:
        payloads.append({
            "kind": "tolerance",
            "nominal": item.nominal,
            "plus": item.plus,
            "minus": item.minus,
            "unit": item.unit,
            "lower": item.lower,
            "upper": item.upper,
        })
    for item in extraction.part_ids:
        payloads.append({
            "kind": "part_id",
            "value": item.value,
        })
    for item in extraction.day_references:
        payloads.append({
            "kind": _DAY_REFERENCE_KIND,
            "value": item.value,
        })
    return payloads


# An ambiguous Korean day fact and the two DEFINITE English facts it is allowed
# to be realized as. Both alternatives carry the SAME value, which is what makes
# this tolerance safe: it relaxes the KIND and never the VALUE.
def _day_reference_readings(value: int) -> tuple[tuple, ...]:
    return (
        _payload_key({"kind": "ordinal", "value": value}),
        _payload_key({"kind": "quantity", "value": str(value), "unit": "일"}),
    )


def _reconcile_day_references(missing: Counter, added: Counter) -> None:
    """Cancel an ambiguous DayReference against a definite reading of it.

    Runs in BOTH directions, because the ambiguous side is whichever side is
    Korean: ko-en puts it in `missing` (source fact with no output twin), en-ko
    puts it in `added` (output fact with no source twin).

    Only a reading with the IDENTICAL value can cancel, so "15일" -> "the 16th"
    still reports both layer_a_value_dropped and layer_a_value_added, and
    "15일" -> a translation with no number at all still reports
    layer_a_value_dropped. Mutates both counters in place.
    """
    for ambiguous, definite in ((missing, added), (added, missing)):
        for key in [
            key for key in list(ambiguous)
            if dict(key).get("kind") == _DAY_REFERENCE_KIND
        ]:
            for reading in _day_reference_readings(dict(key)["value"]):
                if ambiguous[key] <= 0:
                    break
                take = min(ambiguous[key], definite.get(reading, 0))
                if not take:
                    continue
                definite[reading] -= take
                if definite[reading] <= 0:
                    del definite[reading]
                ambiguous[key] -= take
            if ambiguous[key] <= 0:
                del ambiguous[key]


_KO_MONTH_END_RE = re.compile(
    r"(?<!\d)(?P<month>0?[1-9]|1[0-2])\s*월\s*말(?=까지|[\s.,!?。]|$)"
)


def _reconcile_month_end_dates(
    missing: Counter, added: Counter, source_text: str, output_text: str
) -> None:
    """Match a Korean month-end phrase to the exact last day in English.

    Yearless February is uncertain (28 or 29), so it receives no allowance.
    The ordinary date and month mismatch checks still guard other dates.
    """
    for korean, english_dates in ((source_text, added), (output_text, missing)):
        for match in _KO_MONTH_END_RE.finditer(korean):
            month = int(match.group("month"))
            if month == 2:
                continue
            key = _payload_key({
                "kind": "date", "year": None, "month": month,
                "day": monthrange(2025, month)[1],
            })
            if english_dates.get(key, 0):
                english_dates[key] -= 1
                if not english_dates[key]:
                    del english_dates[key]


# Korean 처음/우선/먼저/일단 ("at first", "first of all", "for now") are rendered
# with the English word "first", which is then an adverb, not the ordinal fact
# "1st". Each such Korean word licenses at most one English "first" with no
# Korean counterpart, in either direction; "second", "third" and every other
# value stay exact, as does "first" when the Korean states 첫/1차 itself.
_KO_FIRST_ADVERB_RE = re.compile(r"처음|우선|먼저|일단")


def _reconcile_adverbial_first(missing: Counter, added: Counter, source_text: str, output_text: str) -> None:
    key = _payload_key({"kind": "ordinal", "value": 1})
    for counter, text in ((added, source_text), (missing, output_text)):
        if counter.get(key, 0) > 0:
            counter[key] -= min(counter[key], len(_KO_FIRST_ADVERB_RE.findall(text or "")))
            if counter[key] <= 0:
                del counter[key]


def _payload_key(payload: dict) -> tuple:
    return tuple(sorted(payload.items()))


def _without_unit(payload: dict) -> tuple:
    return tuple(sorted(
        (key, value) for key, value in payload.items() if key != "unit"
    ))


def _stated_values(text: str) -> set[str]:
    """Every numeric value stated in `text`, normalized like a fact value."""
    values = set(mandarin_count_lower_bounds(text))
    for match in _BARE_VALUE_RE.finditer(text or ""):
        value = _number(match.group(0))
        if value is not None:
            values.add(value)
    return values


def mandarin_count_lower_bounds(text: str) -> list[str]:
    """Recognize explicit counts such as 七十多个, excluding vague 几十个."""
    bounds = []
    for match in _MANDARIN_COUNT_LOWER_BOUND_RE.finditer(text or ""):
        if match["digits"]:
            bounds.append(match["digits"].replace(",", "").lstrip("0") or "0")
            continue
        tens = _MANDARIN_DIGITS.get(match["tens"], 1)
        ones = _MANDARIN_DIGITS.get(match["ones"], 0)
        bounds.append(str(10 * tens + ones))
    return bounds


_MANDARIN_ITEM_MINIMUM_RE = re.compile(
    rf"至少\s*(?:(?:检查|檢查|检验|檢驗|测量|測量|抽检|抽檢)\s*)?"
    rf"({_INTEGER}\s*件|[一二两兩三四五六七八九]件|[一二三四五六七八九]?十[一二三四五六七八九]?件)"
)


def mandarin_item_minimums(text: str) -> list[str]:
    """Read bounded inclusive item counts, such as 至少检查三件."""
    return [
        item.value
        for surface in _MANDARIN_ITEM_MINIMUM_RE.findall(text)
        for item in extract_layer_a(surface).quantities
    ]


def _attached_values(extraction: LayerAExtraction) -> set[str]:
    """Values that already belong to an extracted fact on this side."""
    values: set[str] = set()
    for item in extraction.quantities:
        values.add(item.value)
    for item in extraction.tolerances:
        if item.nominal is not None:
            values.add(item.nominal)
        values.update((item.plus, item.minus))
    for item in extraction.dates:
        values.add(str(item.month))
        if item.year is not None:
            values.add(str(item.year))
        if item.day is not None:
            values.add(str(item.day))
    for item in extraction.ordinals:
        values.add(str(item.value))
    for item in extraction.day_references:
        values.add(str(item.value))
    for item in extraction.part_ids:
        values.update(re.findall(r"\d+", item.value))
    return values


def _unattached_values(text: str, extraction: LayerAExtraction) -> set[str]:
    """Values this side states WITHOUT attaching them to any fact.

    2026-08-06 audit (E-6), tightened after an adversarial review: the excusal
    below must key off a value the other language left bare, not off any
    coincidental reoccurrence of the same digit. Small numbers repeat
    constantly in meeting speech ("샘플 12개를 12시간 동안"), and matching the
    whole text let a corrupted count borrow the alibi of an unrelated duration,
    date or part number and be accepted.
    """
    return _stated_values(text) - _attached_values(extraction)


def _out_of_count_pairs(text: str) -> list[tuple[str, str]]:
    """Read exact integer pairs from the narrow English "X out of Y" form."""
    pairs = []
    for match in _OUT_OF_COUNT_RE.finditer(text or ""):
        values = []
        for group in ("numerator", "denominator"):
            surface = match.group(group)
            value = _number(surface)
            if value is None:
                value = _english_number_run_value(surface)
            values.append(value)
        if all(value is not None and "." not in value for value in values):
            pairs.append((values[0], values[1]))
    return pairs


def _reconcile_spoken_out_of_classifier_counts(
    missing: Counter, output_text: str,
) -> None:
    """Match Korean classifier counts to an exact English "X out of Y" pair.

    This exception requires BOTH values to match the missing classifier facts;
    a shared denominator cannot excuse a changed numerator, or vice versa.
    """
    for numerator, denominator in _out_of_count_pairs(output_text):
        keys = [
            _payload_key({"kind": "quantity", "value": value, "unit": unit})
            for value in (numerator, denominator)
            for unit in _CLASSIFIER_UNITS
        ]
        selected: list[tuple] = []
        for value in (numerator, denominator):
            key = next((candidate for candidate in keys
                        if dict(candidate).get("value") == value
                        and missing.get(candidate, 0) > 0), None)
            if key is None:
                break
            selected.append(key)
            # Reserve each occurrence so equal numerator/denominator requires
            # two independently stated classifier facts.
            keys.remove(key)
            missing[key] -= 1
            if missing[key] == 0:
                del missing[key]
        if len(selected) != 2:
            # A partial match is not an excuse. Restore any occurrence taken.
            for key in selected:
                missing[key] += 1


def _classifier_only_difference(payload: dict, other_bare_values: set[str]) -> bool:
    """True when this quantity differs from the other side ONLY by carrying a
    Korean numeral classifier the other language left off, its VALUE being
    stated bare there. See _CLASSIFIER_UNITS."""
    return (
        payload.get("kind") == "quantity"
        and payload.get("unit") in _CLASSIFIER_UNITS
        and payload.get("value") in other_bare_values
    )


def _reconcile_native_item_counts(
    korean: LayerAExtraction, korean_text: str,
    other: LayerAExtraction, other_text: str, unmatched: Counter,
    strict: Counter,
) -> set[tuple]:
    native_keys = Counter(
        _payload_key({"kind": "quantity", "value": item.value, "unit": "개"})
        for item in korean.quantities
        if item.unit == "개"
        and _KO_NATIVE_ITEM_RE.fullmatch(korean_text[item.span.start:item.span.end])
    )
    if native_keys.keys() & unmatched.keys():
        occupied = [
            (item.span.start, item.span.end)
            for item in (*other.quantities, *other.dates, *other.ordinals,
                         *other.part_ids, *other.tolerances, *other.day_references)
        ]
        occurrences = Counter(
            _number(match.group(0))
            for match in _BARE_VALUE_RE.finditer(other_text)
            if not _overlaps(match.span(), occupied)
        )
        for key, count in native_keys.items():
            value = dict(key)["value"]
            if occurrences[value] and key not in strict:
                unmatched[key] -= min(count, unmatched[key], occurrences[value])
    return set(native_keys)


def _reconcile_named_rounds(korean: LayerAExtraction, english: str, unmatched: Counter) -> None:
    # A named English round can account for a corresponding spelled Korean
    # round. It does not introduce a standalone count in other translations.
    named = Counter(_EN_NAMED_ROUND_VALUES[match[1].casefold()]
                    for match in _EN_NAMED_ROUND_RE.finditer(english))
    for ordinal in korean.ordinals:
        word = ordinal.span.text.removeprefix("제").strip().removesuffix("차")
        if ordinal.language == "ko" and _KO_SINO_ROUND_WORDS.get(word) == ordinal.value:
            key = _payload_key({"kind": "ordinal", "value": ordinal.value})
            if named[ordinal.value] and unmatched[key]:
                named[ordinal.value] -= 1
                unmatched[key] -= 1


def compact_part_id_counts(
    source: LayerAExtraction,
    output: LayerAExtraction,
    *,
    source_text: str,
    output_text: str,
) -> tuple[Counter[str], Counter[str]]:
    """Count exact compact tokens once either side declares them as IDs."""
    ids = {
        part.value for part in (*source.part_ids, *output.part_ids)
        if _COMPACT_PART_RE.fullmatch(part.value)
    }
    if not ids:
        return Counter(), Counter()

    def count(text: str, extraction: LayerAExtraction) -> Counter[str]:
        records = Counter(code for code in _COMPACT_PART_RE.findall(text) if code in ids)
        records.update(
            part.value for part in extraction.part_ids
            if part.value in ids and "," in part.span.text
        )
        return records

    return count(source_text, source), count(output_text, output)


def _english_component_identity(noun: str) -> str:
    terminal = noun.casefold().split()[-1]
    return "bracket box" if terminal in {"box", "boxes"} else terminal.removesuffix("s")


def _counted_components(extraction: LayerAExtraction, text: str) -> Counter:
    """Read a complete set of explicitly named counts or abstain."""
    counts = Counter()
    for item in extraction.quantities:
        if item.unit != "개":
            continue
        if item.language == "en":
            match = _EN_COMPONENT_COUNT_RE.fullmatch(item.span.text)
            if match is None:
                return Counter()
            name = _english_component_identity(match["noun"])
        else:
            before = _KO_COMPONENT_BEFORE_COUNT_RE.search(text, 0, item.span.start)
            after = _KO_COMPONENT_AFTER_COUNT_RE.match(text, item.span.end)
            names = {
                _KO_COUNTED_COMPONENTS[" ".join(match["noun"].split())]
                for match in (before, after) if match is not None
            }
            if len(names) != 1:
                return Counter()
            name, = names
        counts[_payload_key({"kind": "component_count", "component": name, "value": item.value})] += 1
    return counts


def inline_korean_glossary_counts(text: str, glossary: Mapping[str, tuple[str, str]]) -> str:
    """Keep exact Korean component counts together in the English model prompt."""
    if "[[G" not in text or "개" not in text:
        return text
    edits = []
    counts = [item for item in extract_layer_a(text).quantities if item.unit == "개"]
    for item in counts:
        if item.language != "ko" or not item.value.isdecimal():
            continue
        before = _GLOSSARY_BEFORE_KO_COUNT_RE.search(text, 0, item.span.start)
        after = _GLOSSARY_AFTER_KO_COUNT_RE.match(text, item.span.end)
        if (before is None) == (after is None):
            continue
        tag = (before or after)[1]
        if tag not in glossary:
            continue
        english, korean = glossary[tag]
        noun = " ".join(english.split())
        component = _KO_COUNTED_COMPONENTS.get(" ".join(korean.split()))
        if not component or not _EN_COMPONENT_COUNT_RE.fullmatch("1 " + noun):
            continue
        terminal = noun.casefold().split()[-1]
        if terminal != component.split()[-1] or component != _english_component_identity(noun):
            continue
        start = before.start() if before else item.span.start
        end = after.end() if after else item.span.end
        if item.value != "1":
            noun += "es" if terminal == "box" else "s"
        phrase = f"{item.value} {noun}"
        if _KO_PARTITIVE_AFTER_COUNT_RE.match(text, end):
            if not before or len(counts) != 2 or item != counts[0]:
                continue
            subset = counts[1]
            if (not _KO_PARTITIVE_COUNT_GAP_RE.fullmatch(text[end:subset.span.start])
                    or subset.language != "ko" or not subset.value.isdecimal()
                    or int(subset.value) > int(item.value)):
                continue
            phrase = f"{subset.value} out of {phrase}"
            end = subset.span.end
        if edits and start < edits[-1][1]:
            return text
        edits.append((start, end, phrase))
    for start, end, phrase in reversed(edits):
        text = text[:start] + phrase + text[end:]
    return text


def _reconcile_named_partitive_count(source, output, source_text, output_text, missing):
    """A typed English denominator already matched; verify the bare subset separately."""
    source_counts = [item for item in source.quantities if item.unit == "개"]
    output_counts = [item for item in output.quantities if item.unit == "개"]
    if len(source_counts) != 2 or len(output_counts) != 1:
        return
    total, subset = source_counts
    quantity, = output_counts
    if total.value != quantity.value or not _KO_PARTITIVE_COUNT_GAP_RE.fullmatch(
        source_text[total.span.end:subset.span.start],
    ):
        return
    source_name = _KO_COMPONENT_BEFORE_COUNT_RE.search(source_text, 0, total.span.start)
    output_name = _EN_COMPONENT_COUNT_RE.fullmatch(quantity.span.text)
    if not source_name or not output_name:
        return
    if (_KO_COUNTED_COMPONENTS[" ".join(source_name["noun"].split())]
            != _english_component_identity(output_name["noun"])):
        return
    for match in _OUT_OF_COUNT_RE.finditer(output_text):
        if match.start("denominator") != quantity.span.start:
            continue
        if _number(match["numerator"]) == subset.value:
            key = _payload_key({"kind": "quantity", "value": subset.value, "unit": "개"})
            if missing.get(key, 0):
                missing[key] -= 1
                if not missing[key]:
                    del missing[key]
        return


def _detached_english_count(source_components: Counter, output: LayerAExtraction, text: str) -> bool:
    if source_components.total() != 1:
        return False
    head = _EN_DETACHED_COMPONENT_HEAD_RE.match(text)
    counts = [item for item in output.quantities if item.unit == "개"]
    if not head or len(counts) != 1:
        return False
    source_item = dict(next(iter(source_components)))
    item = counts[0]
    return (item.language == "en" and item.span.start >= head.end()
            and item.value == source_item["value"]
            and source_item["component"] == _english_component_identity(head["noun"]))


def korean_torque_fastener_hint(text: str) -> str:
    """Render one untagged English fastener count in an explicit torque instruction."""
    if not _EN_TORQUE_COMMAND_RE.match(text) or not _EN_COMPONENT_COUNT_RE.search(text):
        return ""
    extraction = extract_layer_a(text)
    if not any(quantity.unit == "Nm" for quantity in extraction.quantities):
        return ""
    counts = _counted_components(extraction, text)
    if counts.total() != 1:
        return ""
    item = dict(next(iter(counts)))
    component = item["component"]
    if component not in {"bolt", "nut"}:
        return ""
    return f"{COUNTED_COMPONENT_KOREAN[component]} {item['value']}개"


def align_layer_a(
    source: LayerAExtraction,
    output: LayerAExtraction,
    *,
    source_text: str = "",
    output_text: str = "",
) -> dict:
    """Compare request-local Layer A facts as unordered normalized multisets.

    Quantity and tolerance values are coupled to their adjacent declared unit;
    independently preserving the values and units is insufficient. Translation
    may reorder clauses, so source offsets are deliberately excluded.

    Raw texts support classifier-only differences, exact English "X out of Y"
    pairs, compact part IDs with a label on either side, and the opt-in
    explicit English item-count matching.
    Omitting them keeps the strictly-stricter behaviour, so an existing
    two-argument caller is unaffected.

    Predicate/attribute association is outside this bounded alignment. Its
    state stays explicitly nullable and uncertified rather than being inferred
    from proximity or word order.
    """
    source_payloads = _fact_payloads(source)
    output_payloads = _fact_payloads(output)
    source_by_key = Counter(_payload_key(item) for item in source_payloads)
    output_by_key = Counter(_payload_key(item) for item in output_payloads)

    missing_counter = source_by_key - output_by_key
    added_counter = output_by_key - source_by_key
    if source_text and output_text:
        _reconcile_named_rounds(source, output_text, missing_counter)
        _reconcile_named_rounds(output, source_text, added_counter)
        source_codes, output_codes = compact_part_id_counts(
            source, output, source_text=source_text, output_text=output_text,
        )
        for value in source_codes.keys() | output_codes.keys():
            key = _payload_key({"kind": "part_id", "value": value})
            missing_counter[key] = max(0, source_codes[value] - output_codes[value])
            added_counter[key] = max(0, output_codes[value] - source_codes[value])
    # A Korean bare "N일" is emitted as an ambiguous DayReference, so it never
    # matches an English fact by exact key. Cancel it here against whichever
    # DEFINITE reading of the SAME VALUE the other side chose -- the ordinal
    # "the 15th" or the cardinal "15 days". This is the whole ambiguity
    # tolerance; everything else about the comparison stays exact.
    _reconcile_day_references(missing_counter, added_counter)
    _reconcile_adverbial_first(missing_counter, added_counter, source_text, output_text)
    _reconcile_month_end_dates(missing_counter, added_counter, source_text, output_text)
    source_units: dict[tuple, Counter] = {}
    output_units: dict[tuple, Counter] = {}
    for payload, destination in (
        *((item, source_units) for item in source_payloads),
        *((item, output_units) for item in output_payloads),
    ):
        if payload["kind"] not in {"quantity", "tolerance"}:
            continue
        destination.setdefault(_without_unit(payload), Counter())[payload["unit"]] += 1

    swapped_cores = {
        core for core in source_units.keys() & output_units.keys()
        if source_units[core] != output_units[core]
        and sum(source_units[core].values()) == sum(output_units[core].values())
    }

    def _expand(counter: Counter, *, omit_swaps: bool) -> list[dict]:
        result: list[dict] = []
        for key, count in sorted(counter.items(), key=repr):
            payload = dict(key)
            if omit_swaps and _without_unit(payload) in swapped_cores:
                continue
            result.extend(payload.copy() for _ in range(count))
        return result

    # Ordinary source-side classifier facts remain strict. A Korean
    # decimal-scaled or native-word item count can match the same bare
    # English number ("열두 개" -> "twelve more").
    if missing_counter and source_text and output_text:
        _reconcile_named_partitive_count(source, output, source_text, output_text, missing_counter)
    _reconcile_spoken_out_of_classifier_counts(missing_counter, output_text)
    unbound_counts: Counter = Counter()
    extra_counts: Counter = Counter()
    if os.environ.get("MALBIT_MT_NOUN_COUNTS") == "1":
        # Match the noun and value together, including counts already extracted
        # as generic units: those must not hide a changed source item name.
        candidates = list(_EN_ITEM_COUNT_RE.finditer(output_text))
        source_counts = [item for item in source.quantities if item.unit == "개"]
        all_counts_bound = bool(source_counts)
        for item in source_counts:
            noun = (_KO_COUNT_NOUN_AFTER_RE.match(source_text, item.span.end)
                    or _KO_COUNT_NOUN_BEFORE_RE.search(source_text, 0, item.span.start))
            if noun is None:
                all_counts_bound = False
                continue
            matched = next((match for match in candidates
                            if _number(match["value"]) == item.value
                            and re.fullmatch(_COUNT_NOUN_TRANSLATIONS[noun["noun"]],
                                             match["noun"], re.IGNORECASE)), None)
            key = _payload_key({"kind": "quantity", "value": item.value, "unit": "개"})
            if matched is None:
                unbound_counts[key] += 1
            else:
                candidates.remove(matched)
                if missing_counter.get(key, 0):
                    missing_counter[key] -= 1
                    if missing_counter[key] == 0:
                        del missing_counter[key]
        missing_counter |= unbound_counts
        # Unknown/elliptical or mixed-language source counts are not a closed
        # inventory, so unmatched target nouns alone cannot prove an addition.
        if (all_counts_bound and not _unattached_values(source_text, source)
                and not _EN_ITEM_COUNT_RE.search(source_text)):
            extra_counts.update(
                _payload_key({"kind": "quantity", "value": _number(match["value"]), "unit": "개"})
                for match in candidates
            )
            added_counter |= extra_counts
    source_scaled_values = {
        value for match in re.finditer(_KO_SCALED_NUM, source_text)
        if (value := _number(match.group(0))) is not None
    }
    strict_missing = set(unbound_counts) | _reconcile_native_item_counts(
        source, source_text, output, output_text, missing_counter, unbound_counts,
    )
    strict_added = set(extra_counts) | _reconcile_native_item_counts(
        output, output_text, source, source_text, added_counter, extra_counts,
    )
    missing = [
        payload for payload in _expand(missing_counter, omit_swaps=True)
        if _payload_key(payload) in strict_missing or not (
            payload.get("value") in source_scaled_values
            and _classifier_only_difference(payload, _unattached_values(output_text, output))
        )
    ]
    added = [
        payload for payload in _expand(added_counter, omit_swaps=True)
        if _payload_key(payload) in strict_added or not _classifier_only_difference(
            payload, _unattached_values(source_text, source)
        )
    ]
    unit_swaps = [
        {
            **dict(core),
            "source_units": sorted(source_units[core].elements(), key=lambda value: value or ""),
            "output_units": sorted(output_units[core].elements(), key=lambda value: value or ""),
        }
        for core in sorted(swapped_cores, key=repr)
    ]
    if source_text and output_text and not (missing or added or unit_swaps):
        source_components = _counted_components(source, source_text)
        output_components = _counted_components(output, output_text)
        if source_components and output_components:
            missing = [dict(key) for key in (source_components - output_components).elements()]
            added = [dict(key) for key in (output_components - source_components).elements()]
        elif _detached_english_count(source_components, output, output_text):
            missing = [dict(key) for key in source_components]

    failures: list[str] = []
    if missing:
        failures.append("layer_a_value_dropped")
    if added:
        failures.append("layer_a_value_added")
    if unit_swaps:
        failures.append("layer_a_value_unit_swapped")
    return {
        "version": "layer-a-alignment-v1",
        "state": "checked_fail" if failures else "checked_pass",
        "failures": failures,
        "missing": missing,
        "added": added,
        "unit_swaps": unit_swaps,
        "predicate_association": None,
        "predicate_association_state": "uncertified",
    }
