"""Portable LANG_PRIOR_CLAMP policy; no model or platform imports."""
from __future__ import annotations

import math
from collections.abc import Mapping

SUPPORTED_LANGUAGES = frozenset({"ko", "en", "zh"})


class LanguageHeadUnavailable(RuntimeError):
    """No usable LID evidence; caller may use its existing fallback policy."""


def clamp_language_probabilities(probabilities, allowed_langs):
    allowed = frozenset(allowed_langs)
    if not allowed or not allowed <= SUPPORTED_LANGUAGES:
        raise ValueError("allowed_langs must be a nonempty subset of ko/en/zh")
    scores = {}
    for language in sorted(allowed):
        value = probabilities.get(language, 0.0)
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = 0.0
        scores[language] = value if math.isfinite(value) and 0 <= value <= 1 else 0.0
    total = sum(scores.values())
    if not total:
        raise ValueError("language head returned no allowed probability mass")
    return {language: value / total for language, value in scores.items()}


def choose_language(probabilities, allowed_langs, prior=None, *, duration_sec):
    scores = clamp_language_probabilities(probabilities, allowed_langs)
    winner = max(scores, key=scores.get)
    # Only short, acoustically ambiguous interjections use speaker hysteresis.
    # Clear evidence always overrides yesterday's/previous speaker's language.
    if duration_sec < 1.2 and isinstance(prior, Mapping):
        previous = max(scores, key=lambda language: prior.get(language, 0.0))
        if prior.get(previous, 0.0) > 0 and scores[winner] - scores[previous] <= .15:
            return previous
    return winner
