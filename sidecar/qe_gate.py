"""R-23 — referenceless quality-estimation gating (interface + heuristic scorer).

WHY A GATE, RATHER THAN "REFINE EVERYTHING"
-------------------------------------------
The 2026-08-08 audit's two-pass-refine finding (appendix §F/B7) is blunt: TEaR
-style refinement works, but the 2026 systematic study finds the gains are
fluency and style with limited ADEQUACY improvement — at 2x the latency.  On a
pipeline already measured at p50 4,351 ms / p95 6,825 ms post-utterance,
doubling MT on every segment to polish the ones that were already fine is the
wrong trade.  A per-segment confidence score turns that into a targeted spend:

  1. HUD confidence marking — the user can see which line to distrust, which
     is the difference between a translation aid and a liability when the
     model says "Nick test" (audit §D, utterance #23).
  2. Selective refinement — re-run only the worst segments.
  3. TM harvesting — nominate the highest-confidence pairs as R-19 candidates.
     Note "nominate": see the provenance rule below.

WHY THE SCORER IS A HEURISTIC, AND WHAT WOULD REPLACE IT
--------------------------------------------------------
The obvious learned QE model is CometKiwi (Unbabel/wmt22-cometkiwi-da, ~0.55B
encoder-regressor, ~1.2 GB, estimated 50-200 ms on MPS fp16 — unmeasured on
Apple silicon publicly).  It is NOT shipped here and its weights are NOT
vendored or auto-downloaded, for two independent reasons:

  * LICENSE.  The CometKiwi weights carry an Unbabel license with
    non-commercial-leaning terms.  The audit flags it as "needs a license
    check before shipping" (§6.5), and this product ships to a manufacturing
    counterparty.  Shipping an unresolved license is not a QE problem, it is
    a legal one, and the correct default is to not ship it.
  * DEPENDENCY.  `sidecar/qe.py`'s docstring already records the measured
    consequence of the adjacent attempt: installing `unbabel-comet` pulls
    torch and DOWNGRADES numpy 2.x -> 1.26, which breaks the mlx-whisper STT
    stack.  A QE model that breaks ASR is a net loss at any accuracy.

So this module ships the INTERFACE plus a deterministic heuristic scorer built
only from signals the pipeline already computes locally, at zero marginal cost
and zero license risk.  `MODEL_SWAP_REQUIREMENTS` states exactly what a
licensed swap would need; a real scorer drops in by implementing `.score()`
and `.name`, with no change at any call site.

Note also what this is NOT: `sidecar/qe.py` already implements ROUND-TRIP QE
(back-translate the candidate, chrF++ it against the source).  That is a
genuinely different and stronger signal — and it costs a whole extra
translation per candidate, which is why it is reserved for the background
revision path (`MALBIT_REVISION_QE_GATE`).  This module is the cheap one that
can run on every final without adding a single model call, and the two
compose: use this gate to decide WHICH segments are worth paying `qe.py`'s
round-trip price for.

PROVENANCE
----------
`harvest_ok` means "this pair is worth a human's time to review", and nothing
more.  `translation_memory.harvest_candidate()` is the only sanctioned way to
write one, and it hard-codes ``human_verified: False`` /
``status: "pending_review"`` so the memory loader refuses it.  The audit
finding is explicit that nothing may be relabelled human-verified without real
human review; a confidence score is not review.

FLAG
----
The action gate defaults to off.  When off the gate still computes a score (it
is pure string arithmetic — no model, no allocation worth measuring) so it can
be logged and correlated against the scoreboard, but `needs_refine` and
`harvest_ok` are forced False, so no behaviour changes until it is A/B'd.

NEVER RAISES
------------
`QEGate.evaluate` is called on the final-translation path.  A scorer bug there
would drop a user's translation, which is worse than any confidence estimate
is worth.  Every scorer call is wrapped; a failure degrades to a neutral score
with a reason string, and `test_the_gate_never_raises_on_anything` fuzzes it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import unicodedata

from translate_validators import PROBATIONARY_VALIDATORS


# Bands.  Chosen to be defensible rather than tuned — there is no labelled QE
# set on this corpus yet, and inventing one by fiat is how a threshold becomes
# folklore.  Both are constructor arguments; the scoreboard picks the real
# values (see `eval/scoreboard.py`).
DEFAULT_REFINE_BELOW = 0.55
DEFAULT_HARVEST_ABOVE = 0.85

BAND_HIGH = "high"
BAND_MEDIUM = "medium"
BAND_LOW = "low"

MODEL_SWAP_REQUIREMENTS = (
    "License review of Unbabel/wmt22-cometkiwi-da (non-commercial-leaning "
    "terms) signed off by the owner before any weight is fetched.",
    "Weights installed through the existing signed model-installer path — the "
    "only permitted egress (docs/NETWORK.md) — never auto-downloaded at "
    "import or first use.",
    "No torch/numpy downgrade: `unbabel-comet` pulls torch and downgrades "
    "numpy 2.x -> 1.26, which breaks mlx-whisper (measured; see qe.py).",
    "Memory budget re-checked on 18 GB: whisper-large-v3-turbo + qwen3:8b are "
    "already resident; ~1.2 GB more is not free.",
    "Latency measured on-device, not assumed — the 50-200 ms MPS estimate is "
    "unpublished for Apple silicon.",
    "Implement `.score(QESignals) -> QEScore` and `.name`; no call site "
    "changes.",
)

_HANGUL_RE = re.compile(r"[가-힣ᄀ-ᇿ㄰-㆏]")
_WS = re.compile(r"\s+")

# Length bands, target characters per source character, whitespace removed.
# Derived from the direction's ordinary behaviour rather than a fitted
# constant: Korean packs more meaning per character than English, so a
# faithful ko-en translation is normally longer and a faithful en-ko one
# shorter.  Outside the band usually means a truncation, a dropped clause, or
# a run-on hallucination — the three failures §D actually observed.
_LENGTH_BANDS = {
    "ko-en": (0.9, 3.2),
    "en-ko": (0.28, 1.15),
}

# Validator names that `translate_validators` treats as stylistic.  The
# probationary taxonomy is imported from its single source of truth: even a
# legacy caller that accidentally passes the compatibility/diagnostic failure
# list cannot turn observational morphology into a QE penalty, refinement, or
# harvest veto.
_KNOWN_SOFT_FAILURES = frozenset({
    "helper_phrase", "audit_misuse", "unit_dropped", "length_blowup",
})


def _text(value) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        try:
            value = str(value)
        except Exception:
            return ""
    return unicodedata.normalize("NFC", value)


def _compact(value) -> str:
    return _WS.sub("", _text(value))


def _finite(value, default=None):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(number) or math.isinf(number):
        return default
    return number


def hangul_ratio(text) -> float:
    """Hangul characters as a fraction of alphabetic characters.  Mirrors the
    measure `translate_validators.has_min_hangul` / the `korean_passthrough`
    validator use, so the score agrees with the validators instead of arguing
    with them."""
    text = _text(text)
    alpha = sum(1 for ch in text if ch.isalpha())
    if alpha <= 0:
        return 0.0
    return len(_HANGUL_RE.findall(text)) / alpha


@dataclass(frozen=True)
class QESignals:
    """Everything the heuristic scorer needs, all of it already computed.

    Nothing here requires a new model or a new pass.  `validator_failures` is
    the production-blocking validator list (the scorer also filters the shared
    probationary taxonomy defensively), `glossary_*` come from the translator's
    per-request term accounting, `asr_*` from the decode result,
    and `mt_done_reason` is the translator's `last_done_reason` (``"length"``
    means the generation was truncated at `num_predict` — the MT-07 failure
    that can otherwise pass every other validator).
    """

    source: str = ""
    target: str = ""
    direction: str = "ko-en"
    validator_failures: tuple[str, ...] = ()
    soft_failures: tuple[str, ...] = ()
    glossary_expected: int = 0
    glossary_hits: int = 0
    asr_avg_logprob: float | None = None
    asr_no_speech_prob: float | None = None
    mt_done_reason: str | None = None
    retry_count: int = 0
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class QEScore:
    score: float
    band: str
    reasons: tuple[str, ...] = ()
    scorer: str = "heuristic"


@dataclass(frozen=True)
class QEDecision:
    """What the caller acts on.  `needs_refine` and `harvest_ok` are False
    whenever the gate is disabled, so a caller can wire this in unconditionally
    and still ship no behaviour change until the flag is flipped."""

    score: float
    band: str
    reasons: tuple[str, ...]
    scorer: str
    enabled: bool
    needs_refine: bool
    harvest_ok: bool


class HeuristicQEScorer:
    """Deterministic, dependency-free, zero-license-risk confidence estimate.

    Every penalty below is a signal this pipeline ALREADY produces, and each
    one is attached to a failure the 2026-08-08 run actually exhibited:

      empty / sentinel target   5 of 70 utterances delivered "…" (§D)
      hard validator failure    the retry-budget fallback can ship a candidate
                                that failed placeholder/number/echo validators
                                when the 4 s budget expires (§A, finding A-1)
      wrong-script target       ko-en finals still made of Hangul, and the
                                `korean_passthrough` circuit-breaker path
      length far out of band    truncation at `num_predict`, dropped clauses,
                                and the repetition hallucination that tripled
                                utterance #49
      dropped glossary term     misses are counted and then never surfaced
                                anywhere (§C F14)
      weak ASR confidence       the mishearings upstream of every bad
                                translation — 21 of 70 utterances

    The output is a 0..1 confidence, not a probability, and it is deliberately
    NOT calibrated: there is no labelled QE set for this corpus yet, so a
    calibration curve would be invented rather than measured.  Use it to RANK
    and to threshold, not as an accuracy estimate to quote at anyone.
    """

    name = "heuristic"

    def __init__(self, *, refine_below: float = DEFAULT_REFINE_BELOW,
                 harvest_above: float = DEFAULT_HARVEST_ABOVE):
        self.refine_below = refine_below
        self.harvest_above = harvest_above

    def score(self, signals: QESignals) -> QEScore:
        source = _text(getattr(signals, "source", ""))
        target = _text(getattr(signals, "target", ""))
        direction = _text(getattr(signals, "direction", "")) or "ko-en"
        reasons: list[str] = []

        stripped = target.strip().strip(".…·⋯ ")
        if not stripped:
            return QEScore(0.0, BAND_LOW, ("empty_target",), self.name)

        penalty = 0.0

        hard, soft = self._split_failures(signals)
        if hard:
            penalty += min(0.9, 0.30 * len(hard))
            reasons.append("validator:" + ",".join(sorted(hard)))
        if soft:
            penalty += min(0.15, 0.05 * len(soft))
            reasons.append("soft:" + ",".join(sorted(soft)))

        penalty += self._script_penalty(target, direction, reasons)
        penalty += self._length_penalty(source, target, direction, reasons)
        penalty += self._glossary_penalty(signals, reasons)
        penalty += self._asr_penalty(signals, reasons)

        if _text(getattr(signals, "mt_done_reason", "")) == "length":
            penalty += 0.20
            reasons.append("truncated_generation")

        retries = _finite(getattr(signals, "retry_count", 0), 0.0) or 0.0
        if retries > 0:
            penalty += min(0.15, 0.05 * retries)
            reasons.append(f"retries:{int(retries)}")

        value = max(0.0, min(1.0, 1.0 - penalty))
        return QEScore(value, self._band(value), tuple(reasons), self.name)

    # -- components -------------------------------------------------------

    def _split_failures(self, signals) -> tuple[list[str], list[str]]:
        declared_soft = {str(name) for name in
                         (getattr(signals, "soft_failures", ()) or ())}
        hard, soft = [], []
        for name in (getattr(signals, "validator_failures", ()) or ()):
            name = str(name)
            if name in PROBATIONARY_VALIDATORS:
                continue
            if name in declared_soft or name in _KNOWN_SOFT_FAILURES:
                soft.append(name)
            else:
                hard.append(name)
        for name in declared_soft:
            if name not in soft:
                soft.append(name)
        return hard, soft

    def _script_penalty(self, target: str, direction: str, reasons) -> float:
        ratio = hangul_ratio(target)
        if direction in {"ko-en", "zh-en"}:
            # An English final still made of Hangul is a passthrough, not a
            # translation — same 0.15 floor `is_untranslated_final` uses.
            if ratio > 0.15:
                reasons.append(f"hangul_in_english_target:{ratio:.2f}")
                return 0.45
            return 0.0
        # Korean targets: `has_min_hangul`'s 0.35 floor, penalised proportionally so a
        # Korean sentence dense with protected Latin terms is not condemned.
        if ratio >= 0.35:
            return 0.0
        reasons.append(f"low_hangul_in_korean_target:{ratio:.2f}")
        return 0.45 * (0.35 - ratio) / 0.35

    def _length_penalty(self, source: str, target: str, direction: str,
                        reasons) -> float:
        # Mandarin uses fewer characters for the same content. The existing
        # Korean/English length bands do not apply to Mandarin source text.
        if direction in {"zh-en", "zh-ko"}:
            return 0.0
        source_len = len(_compact(source))
        target_len = len(_compact(target))
        if source_len <= 0 or target_len <= 0:
            return 0.0
        low, high = _LENGTH_BANDS.get(direction, (0.5, 2.5))
        ratio = target_len / source_len
        if low <= ratio <= high:
            return 0.0
        if ratio < low:
            excess = (low - ratio) / low
            reasons.append(f"target_too_short:{ratio:.2f}")
        else:
            excess = (ratio - high) / high
            reasons.append(f"target_too_long:{ratio:.2f}")
        return min(0.25, 0.25 * excess)

    def _glossary_penalty(self, signals, reasons) -> float:
        expected = _finite(getattr(signals, "glossary_expected", 0), 0.0) or 0.0
        if expected <= 0:
            return 0.0
        hits = _finite(getattr(signals, "glossary_hits", 0), 0.0) or 0.0
        coverage = max(0.0, min(1.0, hits / expected))
        if coverage >= 1.0:
            return 0.0
        reasons.append(f"glossary_coverage:{coverage:.2f}")
        return 0.20 * (1.0 - coverage)

    def _asr_penalty(self, signals, reasons) -> float:
        penalty = 0.0
        logprob = _finite(getattr(signals, "asr_avg_logprob", None))
        if logprob is not None:
            if logprob <= -1.0:
                penalty += 0.20
                reasons.append(f"weak_asr_logprob:{logprob:.2f}")
            elif logprob < -0.3:
                scaled = 0.20 * (-0.3 - logprob) / 0.7
                penalty += scaled
                reasons.append(f"soft_asr_logprob:{logprob:.2f}")
        no_speech = _finite(getattr(signals, "asr_no_speech_prob", None))
        if no_speech is not None and no_speech > 0.6:
            penalty += 0.10
            reasons.append(f"high_no_speech_prob:{no_speech:.2f}")
        return penalty

    def _band(self, value: float) -> str:
        if value >= self.harvest_above:
            return BAND_HIGH
        if value >= self.refine_below:
            return BAND_MEDIUM
        return BAND_LOW


class QEGate:
    """The stable surface.  Callers depend on this, never on a scorer.

    Swapping in a licensed learned model later means constructing
    ``QEGate(scorer=CometKiwiScorer(...))`` — see `MODEL_SWAP_REQUIREMENTS` —
    and changing nothing else.
    """

    def __init__(self, scorer=None, *, refine_below: float = DEFAULT_REFINE_BELOW,
                 harvest_above: float = DEFAULT_HARVEST_ABOVE,
                 enabled: bool = False):
        self.refine_below = refine_below
        self.harvest_above = harvest_above
        self.scorer = scorer or HeuristicQEScorer(
            refine_below=refine_below, harvest_above=harvest_above)
        self._enabled = enabled

    @property
    def enabled(self) -> bool:
        return bool(self._enabled)

    def score(self, signals: QESignals) -> QEScore:
        """Score only.  Never raises: a scorer failure degrades to a neutral
        0.5 with the exception recorded as a reason, because a confidence
        estimate is never worth losing a translation over."""
        try:
            result = self.scorer.score(signals)
        except Exception as exc:
            return QEScore(0.5, BAND_MEDIUM,
                           (f"scorer_error:{type(exc).__name__}",),
                           getattr(self.scorer, "name", "unknown"))
        try:
            value = max(0.0, min(1.0, float(result.score)))
            return QEScore(value, str(result.band), tuple(result.reasons),
                           str(result.scorer))
        except Exception as exc:
            return QEScore(0.5, BAND_MEDIUM,
                           (f"scorer_shape_error:{type(exc).__name__}",),
                           getattr(self.scorer, "name", "unknown"))

    def evaluate(self, signals: QESignals) -> QEDecision:
        result = self.score(signals)
        enabled = self.enabled
        hard = bool([name for name in (getattr(signals, "validator_failures", ()) or ())
                     if str(name) not in _KNOWN_SOFT_FAILURES
                     and str(name) not in PROBATIONARY_VALIDATORS
                     and str(name) not in set(getattr(signals, "soft_failures", ()) or ())])
        needs_refine = enabled and result.score < self.refine_below
        # A hard validator failure disqualifies a pair from harvesting even if
        # the arithmetic still lands above the threshold: a pair nobody would
        # sign off on must not reach a human reviewer's queue labelled
        # "high confidence".
        harvest_ok = (enabled and result.score >= self.harvest_above and not hard)
        return QEDecision(
            score=result.score,
            band=result.band,
            reasons=result.reasons,
            scorer=result.scorer,
            enabled=enabled,
            needs_refine=needs_refine,
            harvest_ok=bool(harvest_ok),
        )


def default_gate() -> QEGate:
    """A gate wired to the shipped heuristic scorer and the env flag."""
    return QEGate()
