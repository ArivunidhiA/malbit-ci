from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


_ASR_PHASE_TIMINGS = ContextVar("asr_phase_timings", default=None)


@contextmanager
def asr_phase_timings():
    """Collect content-free timings for one admitted decoder call."""
    phases = {}
    token = _ASR_PHASE_TIMINGS.set(phases)
    try:
        yield phases
    finally:
        _ASR_PHASE_TIMINGS.reset(token)


def time_asr_phase(key, operation, *args, **kwargs):
    phases = _ASR_PHASE_TIMINGS.get()
    if phases is None:
        return operation(*args, **kwargs)
    started = time.monotonic()
    previous = phases.get("_active_phase")
    phases["_active_phase"] = (key, started)
    try:
        return operation(*args, **kwargs)
    finally:
        phases[key] = phases.get(key, 0.0) + (time.monotonic() - started) * 1000
        if previous is None:
            phases.pop("_active_phase", None)
        else:
            phases["_active_phase"] = previous


@dataclass(frozen=True)
class LanguageEvidence:
    """Content-free language-ID evidence shared by every ASR backend.

    Keeping this as a small, fixed record is deliberate: production telemetry
    needs to know whether a third-language label beat Korean and English, but it
    must never persist the utterance, decoder tokens, or the full 100-language
    vector.  Probabilities are the backend's raw values, not renormalized over
    ``{ko, en}``, so ``ko_en_probability_mass`` remains meaningful.
    """

    top_language: str | None
    top_probability: float | None
    ko_probability: float | None
    en_probability: float | None
    ko_en_probability_mass: float | None
    mechanism: str = "probabilities"
    zh_probability: float | None = None

    def as_dict(self, *, include_zh: bool = False) -> dict[str, Any]:
        evidence = {
            "mechanism": self.mechanism,
            "top_language": self.top_language,
            "top_probability": self.top_probability,
            "ko_probability": self.ko_probability,
            "en_probability": self.en_probability,
            "ko_en_probability_mass": self.ko_en_probability_mass,
        }
        # Owned protocol validators require an exact key set.
        if include_zh:
            evidence["zh_probability"] = self.zh_probability
        return evidence


def language_evidence_from_probabilities(
    probabilities: object,
    *,
    normalize_language=None,
) -> LanguageEvidence | None:
    """Reduce a backend distribution to the fixed production telemetry shape.

    Invalid/non-finite/negative values are ignored rather than allowed to arm a
    quarantine decision.  Duplicate normalized labels (for example ``english``
    and ``en``) are summed.  The full distribution is intentionally discarded.
    """
    if not isinstance(probabilities, dict) or not probabilities:
        return None
    normalized: dict[str, float] = {}
    for raw_language, raw_probability in probabilities.items():
        language = str(raw_language or "").strip().lower()
        if normalize_language is not None:
            language = str(normalize_language(language) or "").strip().lower()
        if not language:
            continue
        try:
            probability = float(raw_probability)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            continue
        normalized[language] = normalized.get(language, 0.0) + probability
    if not normalized:
        return None
    top_language, top_probability = max(
        normalized.items(), key=lambda item: (item[1], item[0])
    )
    ko = normalized.get("ko", 0.0)
    en = normalized.get("en", 0.0)
    return LanguageEvidence(
        top_language=top_language,
        top_probability=top_probability,
        ko_probability=ko,
        en_probability=en,
        ko_en_probability_mass=ko + en,
        zh_probability=normalized.get("zh", 0.0),
    )


def language_evidence_from_label(label: object) -> LanguageEvidence | None:
    """Represent an honest single-label fallback without inventing confidence."""
    language = str(label or "").strip().lower()
    if not language:
        return None
    return LanguageEvidence(
        top_language=language,
        top_probability=None,
        ko_probability=None,
        en_probability=None,
        ko_en_probability_mass=None,
        mechanism="single_label",
    )


@dataclass(frozen=True)
class ASRCapabilities:
    """Machine-readable backend contract; absence is represented as False.

    ``streaming`` means native stateful streaming, not Malbit's repeated
    batch-decode emulation. ``context_bias`` means a decoder prefix/history;
    ``terminology_bias`` means prompt/logit/hotword conditioning.
    """
    languages: frozenset[str]
    auto_language_id: bool
    language_probabilities: bool
    word_timestamps: bool
    segment_confidence: bool
    streaming: bool
    terminology_bias: bool
    context_bias: bool
    translation: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "languages": sorted(self.languages),
            "auto_language_id": self.auto_language_id,
            "language_probabilities": self.language_probabilities,
            "word_timestamps": self.word_timestamps,
            "segment_confidence": self.segment_confidence,
            "streaming": self.streaming,
            "terminology_bias": self.terminology_bias,
            "context_bias": self.context_bias,
            "translation": self.translation,
        }


MLX_WHISPER_CAPABILITIES = ASRCapabilities(
    frozenset({"ko", "en"}), True, True, True, True, False, True, True, False,
)
WHISPER_CPP_CAPABILITIES = ASRCapabilities(
    frozenset({"ko", "en"}), True, True, False, True, False, True, False, False,
)
TRANSCRIBE_CPP_QWEN_CAPABILITIES = ASRCapabilities(
    frozenset({"ko", "en"}), True, False, False, False, False, False, False, False,
)


class ASRBackend(Protocol):
    """The language-ID half of this protocol is deliberately two-tiered
    (2026-08-06 audit, P-2; extended by M-27). The backend mechanism exposes a
    reduced full-distribution record through `detect_language_evidence` and a
    backward-compatible `{ko,en}` view through `detect_language_probs`; the
    policy that turns those scores into an answer (constrained argmax, channel
    prior, tiebreak margin, session primary-language toggle) lives once in
    `stt.py`. A backend that cannot produce probabilities returns None and gets
    the single-label `detect_language` fallback without invented confidence.
    """

    name: str
    capabilities: ASRCapabilities

    def transcribe(self, audio: np.ndarray, **options: Any) -> dict[str, Any]: ...

    def warmup(self, model: str) -> None: ...

    def detect_language_probs(
        self, audio: np.ndarray
    ) -> dict[str, float] | None: ...

    def detect_language_evidence(
        self, audio: np.ndarray
    ) -> LanguageEvidence | None: ...

    def detect_language(self, audio: np.ndarray) -> str | None: ...


def build_backend(engine: str, model: str) -> ASRBackend:
    normalized = engine.strip().lower()
    if normalized == "mlx-whisper":
        from .mlx_backend import MlxWhisperBackend

        return MlxWhisperBackend(model)
    if normalized in {"whisper.cpp", "whisper-cpp"}:
        from .whisper_cpp_backend import WhisperCppBackend

        return WhisperCppBackend(
            model=model,
            endpoint=os.environ.get(
                "MALBIT_WHISPER_CPP_ENDPOINT", "http://127.0.0.1:8178/inference"
            ),
            token=os.environ.get("MALBIT_WHISPER_CPP_TOKEN"),
        )
    if normalized in {"transcribe.cpp-qwen3-asr", "transcribe-cpp-qwen3-asr"}:
        if os.environ.get("MALBIT_TRANSCRIBE_CPP_QWEN", "0") != "1":
            raise ValueError(
                "transcribe.cpp Qwen3-ASR is staged only; set "
                "MALBIT_TRANSCRIBE_CPP_QWEN=1 for an explicit experiment"
            )
        from .transcribe_cpp_qwen_backend import TranscribeCppQwenBackend

        return TranscribeCppQwenBackend(
            model=model,
            binary=os.environ.get("MALBIT_TRANSCRIBE_CPP_BINARY", ""),
            manifest=os.environ.get("MALBIT_TRANSCRIBE_CPP_QWEN_MANIFEST"),
        )
    raise ValueError(f"ASR backend {engine!r} is not implemented in this build")


def capabilities_for_engine(engine: str) -> ASRCapabilities:
    normalized = engine.strip().lower()
    if normalized == "mlx-whisper":
        return MLX_WHISPER_CAPABILITIES
    if normalized in {"whisper.cpp", "whisper-cpp"}:
        return WHISPER_CPP_CAPABILITIES
    if normalized in {"transcribe.cpp-qwen3-asr", "transcribe-cpp-qwen3-asr"}:
        return TRANSCRIBE_CPP_QWEN_CAPABILITIES
    raise ValueError(f"ASR backend {engine!r} has no capability declaration")
