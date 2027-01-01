"""Reference-free QE reranking for translation — 100% on-device, zero new deps.

We avoid a learned QE model (CometKiwi/xCOMET-lite) on purpose: installing
`unbabel-comet` pulls torch and DOWNGRADES numpy 2.x -> 1.26, which breaks the
mlx-whisper STT stack. Instead we use ROUND-TRIP (back-translation) QE: a
candidate is scored by translating it back to the source language and measuring
chrF++ against the original source. Higher round-trip overlap = more faithful.
The whole thing reuses the existing Ollama translator (no extra models).

Cost: k forward + k back translations per sentence, so reserve it for the
FINAL committed line (never live previews). Tunable via MALBIT_QE_K.
"""
import os

def _reverse(direction: str) -> str:
    return "ko-en" if direction == "en-ko" else "en-ko"


def _chrf(hyp: str, ref: str) -> float:
    if not hyp or not ref:
        return 0.0
    import sacrebleu

    return sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score


def round_trip_score(translator, candidate: str, src: str, direction: str) -> float:
    """chrF++ of (candidate back-translated to the source language) vs the source.
    Deterministic (temperature forced to 0 for the back-translation)."""
    if not candidate.strip():
        return 0.0
    prev = getattr(translator, "sample_temperature", 0.0)
    translator.sample_temperature = 0.0
    try:
        back = translator.translate(candidate, _reverse(direction))
    except Exception:
        return 0.0
    finally:
        translator.sample_temperature = prev
    return _chrf(back, src)


def rerank(translator, src: str, direction: str, k: int | None = None,
           temperature: float = 0.7, context=None):
    """Generate k candidates (1 greedy + k-1 sampled), pick the one with the best
    round-trip QE score. Falls back to the greedy candidate on any problem.
    Returns the chosen translation string."""
    if k is None:
        k = 4
    if not src.strip() or k <= 1:
        return translator.translate(src, direction, context=context)

    # 1 deterministic + (k-1) sampled candidates.
    candidates = []
    try:
        greedy = translator.translate(src, direction, context=context)
    except Exception:
        greedy = ""
    if greedy:
        candidates.append(greedy)

    prev = getattr(translator, "sample_temperature", 0.0)
    translator.sample_temperature = temperature
    try:
        for _ in range(k - 1):
            try:
                c = translator.translate(src, direction, context=context)
            except Exception:
                continue
            if c:
                candidates.append(c)
    finally:
        translator.sample_temperature = prev

    # Dedup (identical candidates need scoring only once).
    uniq = list(dict.fromkeys(candidates))
    if not uniq:
        return greedy
    if len(uniq) == 1:
        return uniq[0]

    best, best_score = greedy or uniq[0], -1.0
    for c in uniq:
        score = round_trip_score(translator, c, src, direction)
        if score > best_score:
            best, best_score = c, score
    return best
