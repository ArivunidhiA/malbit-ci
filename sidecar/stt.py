"""
Speech-to-text using mlx-whisper (Apple Silicon GPU) with whisper-large-v3-turbo.

Why MLX: faster-whisper / CTranslate2 has no Metal backend, so on Apple Silicon
it runs CPU-only and falls far behind real time. MLX runs Whisper on the GPU,
giving large-v3-turbo well under 1x real-time on an M-series chip.

Design (utterance-oriented, VAD-gated by the caller):
- Audio is appended incrementally to a per-utterance buffer.
- Partial decodes produce live "hypothesis" text while the speaker talks.
- The caller (main.py) decides when to finalize based on VAD end-of-speech,
  then calls decode(final=True) and resets the utterance.
- Language is detected on the first partial and used only to STABILIZE later
  partial decodes. The final decode (final=True) RE-DETECTS language on the
  full utterance buffer and returns the authoritative language, so a mis-detect
  on a tiny opening fragment can no longer flip the whole utterance + its
  translation direction (FIX 7).
"""

import collections
from copy import copy
from types import SimpleNamespace
import difflib
import json
import math
import os
import re
import sys
import time
from startup_context import get_startup_context
from malbit_config import get_config
from layer_a import extract_layer_a, korean_unresolved_component_counts, pressure_has_incompatible_unit

import numpy as np
from asr.backend import time_asr_phase

MODEL_REPO = "mlx-community/whisper-large-v3-turbo"
SUPPORTED_STT_ENGINES = {"mlx-whisper", "whisper.cpp", "whisper-cpp"}
RESEARCH_STT_ENGINES = {
    "whisperkit", "coreml-whisper", "qwen3-asr",
    "transcribe.cpp-qwen3-asr", "transcribe-cpp-qwen3-asr",
}
SAMPLE_RATE = 16000
# Silero normally cuts at sentence boundaries before this safety cap.
MAX_UTTERANCE_SEC = 8.0
MIN_DECODE_SEC = 0.35
# Do not LOCK a per-utterance language/direction from a tiny opening fragment
# (FIX 3). Whisper mis-detects language on the first ~0.35-0.8s, which would
# stream wrong-direction previews until EOS. We defer the lock until the buffer
# is long enough to detect reliably; this must stay <= main.MT_DEFER_SEC so the
# direction is settled before the first incremental preview is enqueued.
LANG_LOCK_MIN_SEC = 1.0


ALIGNATT_FRONTIER_FRAMES = 8

# Characters stripped when normalizing a word for agreement / term matching.
_WORD_PUNCT = " \t\n\r.,;:!?…\"'`~()[]{}\u3002\uff01\uff1f"


def _norm_word(w: str) -> str:
    """Normalize a word surface for agreement comparison and term matching:
    strip surrounding punctuation/whitespace and lowercase."""
    return w.strip(_WORD_PUNCT).lower()


def _is_cjk(ch: str) -> bool:
    """True for Korean/CJK/Kana syllables — scripts that do NOT use inter-token
    spaces, so adjacent sub-word pieces must be joined WITHOUT a space."""
    o = ord(ch)
    return (
        0xAC00 <= o <= 0xD7A3   # Hangul syllables
        or 0x1100 <= o <= 0x11FF  # Hangul Jamo
        or 0x3130 <= o <= 0x318F  # Hangul compatibility Jamo
        or 0x4E00 <= o <= 0x9FFF  # CJK unified ideographs
        or 0x3040 <= o <= 0x30FF  # Hiragana / Katakana
    )


def _is_hangul(ch: str) -> bool:
    """True only for Korean Hangul (syllables/Jamo), excluding CJK ideographs and
    kana — used by the LID Hangul-script override so Japanese/Chinese never force
    a Korean result."""
    o = ord(ch)
    return (
        0xAC00 <= o <= 0xD7A3
        or 0x1100 <= o <= 0x11FF
        or 0x3130 <= o <= 0x318F
    )


def _contains_hangul(text: str) -> bool:
    return any(_is_hangul(ch) for ch in text)


# --- Item 59: Korean sentence-ending endpointing --------------------------
# A curated, precision-first detector for Korean sentence-FINAL morphemes
# (the "-습니다"/"-요" families). Used only as an ADDITIONAL, opt-in signal
# (main.py's MALBIT_KO_ENDPOINT_BIAS) that lets endpointing trigger sooner
# once a real VAD-confirmed pause has begun -- never to gate what gets
# decoded, and never sufficient by itself to end an utterance (the caller
# always requires actual confirmed silence too; see
# Pipeline._ko_sentence_endpoint_signal in main.py). False negatives here
# just mean the normal VAD hangover fires as it does today; false positives
# are bounded the same way. Both directions are acceptable for a heuristic
# that is default OFF and exists to be A/B measured, not to be a parser.
_KO_SENTENCE_FINAL_MIN_CHARS = 3
_KO_TRAILING_PUNCT = " \t\r\n.,!?…~\"'’”)]」』〉》、。！？～"
# 해요체 and other endings that already appear as a clean literal substring
# in composed Hangul (unlike the -(스)ㅂ니다 family below, these do not fuse a
# consonant into the previous syllable's batchim, so a plain suffix match is
# correct). Longest/most specific listed first for readability only --
# str.endswith(tuple) does not require any particular order.
_KO_SENTENCE_FINAL_LITERAL_SUFFIXES = (
    "데요", "거든요", "잖아요", "라고요", "다고요",
    "이에요", "예요", "해요", "어요", "아요", "여요", "려요",
    "네요", "군요", "구요", "게요", "까요", "세요",
)


def _hangul_final_index(ch: str) -> int | None:
    """The batchim (final-consonant) slot of one composed Hangul syllable --
    0 (no batchim) through 27 -- or None when `ch` is not a single composed
    Hangul syllable (U+AC00-U+D7A3).

    Only used by `_ends_with_bieup_fusion` below: Korean vowel-stem verbs
    (하다 -> 합니다, 되다 -> 됩니다) fuse the "-ㅂ-" morpheme INTO the
    preceding syllable's batchim rather than writing it as a separate
    character, so a literal "ㅂ니다" substring never appears in normal
    composed text -- it has to be detected via decomposition instead.
    """
    if len(ch) != 1:
        return None
    code = ord(ch) - 0xAC00
    if not (0 <= code <= 11171):
        return None
    return code % 28


_KO_BIEUP_FINAL = 17  # final-consonant slot index for a ㅂ batchim


def _ends_with_bieup_fusion(stripped: str) -> bool:
    """-습니다/-ㅂ니다/-습니까/-ㅂ니까/-읍시다/-ㅂ시다 (격식체 formal endings):
    true when `stripped` ends in 니다/니까/시다 and the syllable immediately
    before that carries a ㅂ batchim (합니다, 있습니다, 됩니까, 갑시다, ...).

    One rule covers both the consonant-stem (-습-/-읍-) and vowel-stem (-ㅂ-)
    surface forms, since both place a ㅂ batchim on the syllable directly
    before 니다/니까/시다.
    """
    for tail in ("니다", "니까", "시다"):
        if stripped.endswith(tail) and len(stripped) > len(tail):
            prev = stripped[-(len(tail) + 1)]
            if _hangul_final_index(prev) == _KO_BIEUP_FINAL:
                return True
    return False


def ends_with_korean_sentence_final(text: str) -> bool:
    """True when `text` (an STT committed/partial hypothesis) already ends in
    a recognized Korean sentence-final form (item 59: the "-습니다"/"-요"
    families, plus the propositive "-읍시다"/"-ㅂ시다" and imperative
    "-십시오").

    Trailing whitespace/punctuation is stripped first so "...습니다." and
    "...습니다" match identically. Requires at least
    `_KO_SENTENCE_FINAL_MIN_CHARS` of stripped text so a bare "-요"/"-죠"
    fragment can never match alone.
    """
    stripped = (text or "").strip().rstrip(_KO_TRAILING_PUNCT).strip()
    if len(stripped) < _KO_SENTENCE_FINAL_MIN_CHARS:
        return False
    if stripped.endswith("십시오"):
        return True
    if stripped.endswith(_KO_SENTENCE_FINAL_LITERAL_SUFFIXES):
        return True
    return _ends_with_bieup_fusion(stripped)


def _is_unsupported_cjk(ch: str, *, allow_han: bool = False) -> bool:
    """True for Han ideographs or Kana — scripts this ko/en-only product must
    never silently accept as either language's final output. Hangul is
    handled separately (_is_hangul/_contains_hangul): it is always a valid,
    expected result, never "unsupported"."""
    o = ord(ch)
    return (
        (not allow_han and 0x4E00 <= o <= 0x9FFF)
        or 0x3040 <= o <= 0x30FF  # Hiragana / Katakana
    )


def _is_unsupported_cyrillic(ch: str) -> bool:
    """True for Cyrillic — the same third-language leak as Kana/Han, but in an
    alphabetic script the CJK check cannot see.

    2026-08-07 (review Phase 2): the 200-segment human review found a Russian
    filler in the audio decoded as the Cyrillic name "Али..." and shipped as a
    ko-tagged final. Enumerating Russian phrases the way _STRONG_PHANTOM
    enumerates YouTube outros cannot work — the leak is a whole writing system,
    not a stock caption — so it is gated on script, exactly like Kana/Han.

    Greek is deliberately NOT included even though Whisper leaks it too: μm, Ω
    and σ are ordinary, legitimate characters in engineering speech, so a Greek
    ban would drop real manufacturing content. Cyrillic has no such legitimate
    use in a Korean/English meeting transcript.
    """
    o = ord(ch)
    return (
        0x0400 <= o <= 0x04FF     # Cyrillic
        or 0x0500 <= o <= 0x052F  # Cyrillic Supplement
    )


def _is_unsupported_script_char(ch: str) -> bool:
    """True for any script this ko/en-only product must never emit."""
    return _is_unsupported_cjk(ch) or _is_unsupported_cyrillic(ch)


def _contains_unsupported_script(text: str, *, allow_han: bool = False) -> bool:
    return any(
        _is_unsupported_cjk(ch, allow_han=allow_han) or _is_unsupported_cyrillic(ch)
        for ch in text
    )


def _looks_latin_only(text: str) -> bool:
    """True if `text` has enough alphabetic content to judge confidently and
    NONE of it is Hangul or other CJK — i.e. it reads as plain Latin-script
    (English) output. Digits/punctuation don't count toward the tally (a
    short numeric fragment like "8 second to 9 second" still has 3+ real
    letters: "second"/"to"/"second")."""
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 4:
        return False  # too short to judge confidently either way
    return not any(
        _is_hangul(ch) or _is_unsupported_script_char(ch) for ch in letters
    )


def _looks_latin_sentence(text: str) -> bool:
    """Stronger form of `_looks_latin_only`: the text is Latin-script AND a
    MULTI-WORD phrase (>= 2 space-separated alphabetic tokens). Used for the
    ko->en relabel so a lone English proper noun sitting inside an otherwise-
    Korean utterance — e.g. a Korean turn that decoded to just the loanword
    "모델" — is not flipped to English on the strength of one token. A
    genuine English fragment like "good morning" or
    "8 second to 9 second" still has 2+ Latin words and is flipped."""
    if not _looks_latin_only(text):
        return False
    latin_words = [w for w in text.split() if any(ch.isalpha() for ch in w)]
    return len(latin_words) >= 2


def _norm_stream(words: list[str]) -> str:
    """Normalized, space-insensitive character stream for a word list. This is
    the Korean-aware comparison surface (re-tokenization preserves it even when
    word boundaries shift, e.g. ["체크","밸브"] and ["체크밸브"] both map to
    "체크밸브")."""
    return "".join(_norm_word(w) for w in words)


def _cum_char_lengths(words: list[str]) -> list[int]:
    """Cumulative normalized-character length after each word."""
    cum = []
    total = 0
    for w in words:
        total += len(_norm_word(w))
        cum.append(total)
    return cum


def _word_index_covering(cum: list[int], char_count: int) -> int:
    """Smallest number of leading words whose cumulative normalized characters
    reach `char_count`. Used to re-express a committed CHARACTER boundary as a
    whole-word boundary in a (possibly re-tokenized) hypothesis."""
    if char_count <= 0:
        return 0
    for i, c in enumerate(cum):
        if c >= char_count:
            return i + 1
    return len(cum)


# Minimum character similarity for a new decode to be accepted as still
# reproducing the committed text. Re-tokenization keeps the chars identical
# (similarity 1.0); the tolerance only absorbs minor punctuation/normalization
# drift, never a genuine prefix rewrite.
_COMMIT_REPRO_SIM = 0.9


def _join_words(words: list[str], term_words: set | None = None) -> str:
    """Reconstruct readable text from word surfaces, Korean-aware (FIX 6).

    Whisper's Korean word_timestamps frequently split a single eojeol into
    sub-pieces (["체크","밸브"]) or merge them (["체크밸브"]). The old
    `" ".join(...)` inserted spurious spaces inside eojeols, inflating CER
    (~0.357 on sub-eojeol granularity) and corrupting multiword glossary terms
    fed to `term_engine.protect()`. We therefore:

    - join adjacent CJK tokens WITHOUT a space (they never carry one), while
      keeping spaces around Latin / eojeol tokens, and
    - restore the canonical spacing of known multiword glossary/protected terms
      so they survive `protect()` regardless of how Whisper tokenized them.

    (Word-timestamp gaps would let us place real eojeol spaces precisely; they
    are not threaded into the committer today, so we fall back to the CJK rule.)
    """
    cleaned = [w.strip() for w in words if w and w.strip()]
    if not cleaned:
        return ""
    out = cleaned[0]
    for w in cleaned[1:]:
        if _is_cjk(out[-1]) and _is_cjk(w[0]):
            out += w
        else:
            out += " " + w
    if term_words:
        out = _restore_term_spacing(out, term_words)
    return out


def _restore_term_spacing(text: str, term_words: set) -> str:
    """Re-insert the canonical (spaced) form of multiword glossary/protected
    terms whose pieces were joined spacelessly by the CJK rule, so spaced terms
    like "체크 밸브" survive into `protect()`."""
    for term in term_words:
        if len(term) < 2:
            continue
        canonical = " ".join(term)
        stripped = "".join(term)
        if stripped == canonical or not stripped:
            continue
        if stripped in text and canonical not in text:
            text = text.replace(stripped, canonical)
    return text


def _common_prefix_len(a: list[str], b: list[str]) -> int:
    n = 0
    for x, y in zip(a, b):
        if _norm_word(x) == _norm_word(y) and _norm_word(x) != "":
            n += 1
        else:
            break
    return n


def _safe_commit_boundary(words: list[str], target: int, term_words: set, floor: int = 0) -> int:
    """Pull `target` back so we never commit a boundary that lands INSIDE — or
    on an unfinished PREFIX of — a multi-word protected/glossary term.

    `term_words` is a set of lowercased word-tuples (length >= 2). If the words
    just before the boundary equal the first `j` words of some term (1 <= j < L),
    the committed region ends mid-term (its tail is still in the unstable
    pending region), so we pull the boundary back before that partial term.
    Committing a term in full (boundary at its end) is allowed. Never goes below
    `floor` — already-committed words can't be un-committed.
    """
    if target <= floor or not term_words:
        return max(target, floor)
    norm = [_norm_word(w) for w in words]
    boundary = target
    changed = True
    while changed and boundary > floor:
        changed = False
        for term in term_words:
            L = len(term)
            if L < 2:
                continue
            # Does the committed tail match an unfinished prefix of this term?
            for j in range(1, min(L - 1, boundary) + 1):
                if tuple(norm[boundary - j:boundary]) == term[:j]:
                    boundary -= j
                    changed = True
                    break
            if changed:
                break
    return max(boundary, floor)


class LocalAgreementCommitter:
    """Stateful LocalAgreement-2 committer.

    Commits the longest word-prefix of the running hypothesis that AGREED across
    the last two consecutive decodes. Already-committed words are frozen and are
    re-emitted by Whisper (we feed them back as a decode `prefix=`), so the
    common prefix only ever grows. Commit boundaries are forced onto whole-word
    gaps and are never allowed to split a multi-word protected/glossary term.
    """

    def __init__(self, term_words: set | None = None):
        self.term_words = term_words or set()
        self._committed: list[str] = []
        self._prev: list[str] = []
        self._pending: list[str] = []

    def reset(self):
        self._committed = []
        self._prev = []
        self._pending = []

    @property
    def committed_text(self) -> str:
        return _join_words(self._committed, self.term_words)

    @property
    def pending_text(self) -> str:
        return _join_words(self._pending, self.term_words)

    def add_hypothesis(self, words: list[str]):
        """Feed a new full-utterance hypothesis (list of word surfaces).

        Returns (delta_words, pending_words): words newly committed this step
        and the still-unstable tail. Committed text never shrinks.

        The committed boundary is tracked at the normalized CHARACTER level, not
        by token identity (FIX 1). Whisper's Korean word_timestamps re-tokenize
        between decodes (["체크","밸브"] -> ["체크밸브"]); gating commit growth on
        exact token identity made the agreement permanently False and stalled the
        committer for the rest of the utterance. Instead we (a) require the new
        decode to reproduce the committed text at the character level and (b)
        re-express the committed boundary as a whole-word boundary in the new
        tokenization, so a re-tokenized prefix still allows forward progress.
        """
        words = [w for w in words if w and w.strip()]
        cum = _cum_char_lengths(words)
        committed_chars = len(_norm_stream(self._committed))
        # The committed region expressed in the CURRENT tokenization. We never
        # commit (or pull a term boundary) below this — already-committed text
        # can't be un-committed even across a re-tokenization.
        floor_word = _word_index_covering(cum, committed_chars)

        if not self._reproduces_committed(words):
            # The new decode no longer reproduces the committed character prefix
            # (it diverged or got shorter). Hold: emit nothing new, keep the
            # committed text frozen, and stream whatever lies past it.
            self._prev = words
            self._pending = words[floor_word:]
            return [], list(self._pending)

        agreed = _common_prefix_len(self._prev, words)
        agreed_chars = cum[agreed - 1] if agreed > 0 else 0

        # Only advance when two consecutive decodes agree on MORE characters than
        # are already committed; then snap the boundary to a whole word and keep
        # it clear of multiword protected/glossary terms.
        target = floor_word
        if agreed_chars > committed_chars:
            target = _safe_commit_boundary(words, agreed, self.term_words, floor=floor_word)

        if target > floor_word:
            delta = words[floor_word:target]
            self._committed = words[:target]
        else:
            delta = []
        self._prev = words
        self._pending = words[target:]
        return delta, list(self._pending)

    def _reproduces_committed(self, words: list[str]) -> bool:
        """True when `words` still reproduces the committed text at the character
        level (Korean-aware, space-insensitive). Tolerant of re-tokenization but
        not of a genuine rewrite of the committed prefix."""
        committed_stream = _norm_stream(self._committed)
        if not committed_stream:
            return True
        new_stream = _norm_stream(words)
        if len(new_stream) < len(committed_stream):
            return False
        prefix = new_stream[: len(committed_stream)]
        if prefix == committed_stream:
            return True
        return _char_similarity(prefix, committed_stream) >= _COMMIT_REPRO_SIM


class AttentionFrontierCommitter(LocalAgreementCommitter):
    """Monotonic one-observation committer for MLX attention evidence.

    ``safe_word_count`` is produced from Whisper decoder cross-attention by the
    backend.  Unlike LocalAgreement-2, a safe prefix can therefore commit after
    one growing-buffer decode.  All Malbit-specific safety remains: committed
    characters must be reproduced, protected multiword terms cannot be split,
    and committed text never shrinks.

    This class is an isolated challenger, not the shipping default.  EOS still
    runs the existing authoritative decode and reconciliation path.
    """

    def add_attention_hypothesis(
        self,
        words: list[str],
        safe_word_count: int,
        *,
        frontier_withheld: bool = False,
    ):
        words = [w for w in words if w and w.strip()]
        cum = _cum_char_lengths(words)
        committed_chars = len(_norm_stream(self._committed))
        floor_word = _word_index_covering(cum, committed_chars)

        if not self._reproduces_committed(words):
            self._prev = words
            self._pending = words[floor_word:]
            return [], list(self._pending)

        requested = min(len(words), max(0, int(safe_word_count)))
        # Attention says where audio support ends; it does not prove that an
        # entire short hypothesis is not a fluent silence hallucination.  Two
        # guards preserve the useful half of LocalAgreement without forcing a
        # second full decode for every genuine in-progress sentence:
        #
        # * never freeze a lone aligned word from one observation (the real
        #   failure cases are "you", "!", and "감사합니다");
        # * when attention marks the WHOLE hypothesis safe, corroborate it with
        #   the previous decode.  Immediate one-decode commitment is reserved
        #   for the intended AlignAtt shape: a safe prefix plus an explicitly
        #   withheld frontier tail.
        if requested < 2:
            requested = floor_word
        elif requested == len(words) and not frontier_withheld:
            requested = min(requested, _common_prefix_len(self._prev, words))
        target = max(floor_word, requested)
        target = _safe_commit_boundary(
            words, target, self.term_words, floor=floor_word)
        if target > floor_word:
            delta = words[floor_word:target]
            self._committed = words[:target]
        else:
            delta = []
        self._prev = words
        self._pending = words[target:]
        return delta, list(self._pending)

# Whisper emits stock "non-speech" phrases when fed silence/noise/music. These
# are dropped when they are the ENTIRE output of a short or low-confidence
# utterance (FIX 8b). Stored normalized (lowercased, punctuation-stripped).
_HALLUCINATION_ANY = {
    "you",
    "bye",
    "bye bye",
    ".",
    "...",
}
_HALLUCINATION_PHRASES = {
    "en": {
        "thank you",
        "thank you very much",
        "thank you so much",
        "thanks",
        "thanks for watching",
        "thank you for watching",
        "thanks for watching!",
        "please subscribe",
        "subscribe",
        "like and subscribe",
        "please subscribe to my channel",
        "see you next time",
        "i'll see you next time",
        "the end",
        "okay",
        "okay okay",
    },
    "ko": {
        "감사합니다",
        "시청해 주셔서 감사합니다",
        "시청해주셔서 감사합니다",
        "오늘도 시청해 주셔서 감사합니다",
        "구독",
        "구독과 좋아요",
        "구독과 좋아요 부탁드립니다",
        "좋아요와 구독 부탁드립니다",
        "구독 좋아요 부탁드립니다",
        "mbc 뉴스",
        "다음 영상에서 만나요",
        "한국어 자막",
    },
}

# Strong phantoms: stock broadcast / YouTube-outro phrases with NO legitimate use
# in a manufacturing meeting. Unlike the general blocklist (dropped only on short
# OR low-confidence utterances), these are dropped on an EXACT full-utterance
# match REGARDLESS of duration/confidence — they ride out on long, high-confidence
# mic buffers and slipped the duration-gated blocklist (e.g. the observed
# "다음 영상에서 만나요" / "See you in the next video"). Exact-match (against the
# normalized full text) guarantees real content is never collaterally dropped, so
# ambiguous-but-sometimes-real phrases ("감사합니다", "okay", "the end") are
# intentionally EXCLUDED here and remain in the duration-gated blocklist below.
_STRONG_PHANTOM = frozenset({
    # English broadcast outros
    "please subscribe",
    "please subscribe to my channel",
    "like and subscribe",
    "don't forget to like and subscribe",
    "see you next time",
    "i'll see you next time",
    "see you in the next video",
    "see you in the next episode",
    "thanks for watching",
    "thank you for watching",
    # Korean broadcast outros
    "다음 영상에서 만나요",
    "다음 영상에서 봬요",
    "시청해 주셔서 감사합니다",
    "시청해주셔서 감사합니다",
    "오늘도 시청해 주셔서 감사합니다",
    "구독과 좋아요",
    "구독과 좋아요 부탁드립니다",
    "좋아요와 구독 부탁드립니다",
    "구독 좋아요 부탁드립니다",
    "mbc 뉴스",
    "한국어 자막",
    # Japanese broadcast outros (observed live: "ご視聴ありがとうございました" leaked
    # through as a confident phantom on a system-audio-only capture)
    "ご視聴ありがとうございました",
    "チャンネル登録をお願いします",
    "チャンネル登録よろしくお願いします",
    "次の動画でお会いしましょう",
    # Common silence-hallucinations Whisper emits on a quiet/listening mic. As a
    # WHOLE-utterance exact match these are never legitimate meeting content, so
    # dropping them regardless of confidence is safe (a real sentence that merely
    # CONTAINS "you" is unaffected — only an utterance that IS exactly this). Added
    # after a live case where an amplified quiet mic produced "you" and
    # "So what about it?" as confident phantoms.
    "you",
    "so what about it",
    "what about it",
    "so what about that",
    # Reproduced 2026-07-10 across TWO independent system-audio recordings at a
    # lowered Silero threshold (MALBIT_VAD_SILERO_THRESHOLD=0.3) — a nonsensical,
    # stock non-sequitur ("At this moment, it was the world") with no legitimate
    # meaning in a business meeting.
    "이 시각 세계였습니다",
    # --- 2026-08-07, from the 200-segment human review (review Phase 2) ---
    # The reviewer listened to every clip, so each phrase below is confirmed to
    # have been emitted over audio that did NOT contain it. All are broadcast /
    # caption boilerplate with no legitimate use in a manufacturing meeting, and
    # all are matched as the WHOLE normalized utterance, so a real sentence that
    # merely contains one of these words is untouched.
    #
    # The Korean broadcast sign-off, the remaining conjugations of the one
    # already listed above. It arrived three separate times in the reviewed
    # batch, twice rendered "This has been World at This Hour".
    "지금까지 이 시각 세계였습니다",
    "이 시각 세계입니다",
    "이 시각 세계",
    # Polish copyright boilerplate ("All rights reserved"), observed as the full
    # output over a stretch the reviewer heard as a Polish "Dzień dobry".
    # "dzień dobry" itself is deliberately NOT listed: it is an ordinary
    # greeting, and this list is for boilerplate that is never really said.
    "wszystkie prawa zastrzeżone",
    # Spanish sign-offs, observed as "Muchas gracias. Chao." over English
    # meeting audio. Bare "gracias" is NOT listed — one stray word is exactly
    # the case where an exact-match drop is most likely to hit real speech
    # (someone thanking a Spanish-speaking colleague), and the confidence layer
    # already covers a lone word on near-silence.
    # Measured on the reviewed clips themselves, 2026-08-07: replaying
    # recordings/2026-07-17_20-53-45/clips/utt_241.wav through today's pipeline
    # decodes "I'm going to go to the next video." four times over; the
    # repetition-loop collapser trims it to ONE clean sentence, which then
    # clears every gate (8.6s, avg_logprob −0.85) and ships. It is the same
    # YouTube-outro family as "see you in the next video" already listed above.
    # Residual risk acknowledged: a presenter who literally says this and
    # nothing else would be dropped. It stays in the exact-match list anyway —
    # these meetings share slides, not videos, and the phrase only appeared
    # here as loop residue over audio the reviewer heard as "I'm going to press
    # the button".
    "i'm going to go to the next video",
    "im going to go to the next video",
    "let's go to the next video",
    "muchas gracias",
    "muchas gracias chao",
    "muchas gracias por ver el video",
    "gracias por ver el video",
    "suscríbete al canal",
})

# Below this duration a stock phrase is almost certainly a phantom.
SHORT_UTTERANCE_SEC = 2.0
# Whisper confidence gates (used only when mlx exposes per-segment stats).
# NO_SPEECH_GATE: moderate no-speech evidence; only rejects when combined with
#   weak audio support or a known phantom phrase.
# NO_SPEECH_STRONG: Whisper is itself near-certain the clip is non-speech. The
#   deep-research root cause is that Whisper's own no_speech suppression is
#   BYPASSED when avg_logprob is high, so a fluent NOVEL phrase ("I'm not sure
#   what I'm doing.") survives on near-silence. We therefore reject ANY text
#   (blocklisted or not) at this confidence on a non-long utterance, regardless
#   of avg_logprob — this is the confidence layer the blocklist cannot provide.
# LOGPROB_GATE: mean-token logprob this low means the decode itself is unsure;
#   used as corroborating (not sole) evidence so we never drop a crisp short
#   "Okay." (which decodes with avg_logprob near 0 and low no_speech_prob).
NO_SPEECH_GATE = 0.5
NO_SPEECH_STRONG = 0.8
# Korean LID probability at which a low-logprob Hangul line is kept (as unclear).
KO_LID_RESCUE_MIN = 0.8
LOGPROB_GATE = -1.0
# A Korean-tagged segment that decoded to PURE ASCII English below this mean
# logprob is almost certainly an LID flip on a short/degraded fragment, not a
# genuine English code-switch (those decode with high confidence). Used by A5.
LOGPROB_GATE_NO_HANGUL_KO = -0.85
# A genuinely short real utterance ("Okay.", "Yes.", "네.") decodes with high
# confidence: low no_speech_prob AND a healthy (near-zero) avg_logprob. We only
# treat a SHORT clip as confidently-real (and thus immune to the novel-text
# confidence drop) when BOTH hold, so a short phantom on near-silence is still
# rejected but a short crisp word is preserved.
CONFIDENT_NO_SPEECH_MAX = 0.4
CONFIDENT_LOGPROB_MIN = -0.7


# --- 2026-07-25 (idea 8 modified, "confidence-gated N-best final rescoring"):
# live/blocking N-best is not viable — Ollama returns no logprobs (the
# original "qwen3 perplexity" scoring leg), and k-way generation would cost
# the already-saturated shared GPU on the critical EOS path. This is the
# resample+rescore half only: is_low_confidence() reuses the SAME thresholds
# the primary decode's own confidence gate already trusts, and
# glossary_coverage_score() is a cheap, deterministic proxy (count of
# protected/domain-glossary terms present) standing in for the missing LLM
# judge. StreamingSTT.resample_low_confidence() below does ONE alternate-
# temperature re-decode and keeps it only if it scores strictly better.
# Wired by M-53 as an OPTIONAL, strict-idle job in main.py. Adoption always
# runs a fresh translation and emits an ``asr_revision`` pair; the feature is
# default-off and signed-profile-only until replay and human evidence promote
# it. See docs/CONTRACTS.md for that evidence contract. ---

def is_low_confidence(avg_logprob: float | None, no_speech_prob: float | None) -> bool:
    """True when a final decode's own confidence signals are weak enough to be
    worth a resample attempt. Deliberately reuses CONFIDENT_LOGPROB_MIN /
    CONFIDENT_NO_SPEECH_MAX rather than inventing new thresholds, so "low
    confidence" means exactly what it already means everywhere else in this
    file's hallucination/degeneracy filtering."""
    if avg_logprob is None:
        return False
    if avg_logprob < CONFIDENT_LOGPROB_MIN:
        return True
    if no_speech_prob is not None and no_speech_prob > CONFIDENT_NO_SPEECH_MAX:
        return True
    return False


def is_unclear_asr(avg_logprob: float | None, no_speech_prob: float | None) -> bool:
    """K5: True when a final decode's own confidence is CLEARLY low -- the point
    where the decode itself reports it is unsure (LOGPROB_GATE, NO_SPEECH_GATE),
    not merely the weaker resample trigger of is_low_confidence() (-0.7 / 0.4,
    which a large share of ordinary Korean speech crosses). Rows flagged here
    are shown muted and are never stated as fact in the summary/minutes. Missing
    or non-finite statistics are not evidence of anything: False."""
    logprob = finite_confidence(avg_logprob)
    no_speech = finite_confidence(no_speech_prob)
    return (logprob is not None and logprob < LOGPROB_GATE) or (
        no_speech is not None and no_speech > NO_SPEECH_GATE
    )


# Local, not imported from terminology.py: this module already keeps its own
# text-matching helpers self-contained (e.g. ends_with_korean_sentence_final
# above) rather than reaching into other subsystems for a one-line check.
_HANGUL_RE = re.compile(r"[가-힣ᄀ-ᇿ㄰-㆏]")


def _term_present(term: str, text: str) -> bool:
    """Word-boundary-aware containment for a single glossary/protected term.

    Plain `term in text` false-positives on short Latin terms that are
    substrings of unrelated words. That includes short ordinary words and
    short acronyms, which can occur inside longer unrelated words.
    Match complete words instead of matching arbitrary substrings.
    `\\b` fixes that for Latin/ASCII terms.

    Hangul terms deliberately stay substring-matched: Korean particles
    attach directly to a noun with no whitespace ("체크밸브를", "체크밸브가"),
    so `\\b` (a `\\w`/non-`\\w` transition) would FAIL to match a term
    immediately followed by a particle -- a real, common pattern in natural
    speech, not an edge case. Substring matching is the correct choice
    there, and the collision risk it re-introduces is much lower than for
    short Latin acronyms: multi-syllable Hangul terms are longer and the
    syllable space is denser, so an accidental substring match inside an
    unrelated word is far less likely.
    """
    if not term:
        return False
    if _HANGUL_RE.search(term):
        return term in text
    return re.search(r"\b" + re.escape(term) + r"\b", text) is not None


def glossary_coverage_score(text: str, term_engine) -> int:
    """Count of distinct protected-terms/domain-glossary entries present in
    `text`. A cheap, deterministic, on-device proxy for "did this candidate
    preserve the technical vocabulary a manufacturing meeting cares about" —
    used to pick between two ASR candidates without an LLM judge. Never
    raises: an unusable term_engine (None, or missing the expected
    attributes) simply scores 0 for every candidate."""
    if not text:
        return 0
    hits = 0
    for term in getattr(term_engine, "protected_terms", None) or []:
        if _term_present(term, text):
            hits += 1
    glossary = getattr(term_engine, "glossary", None) or {}
    for en_term, ko_term in glossary.items():
        if _term_present(en_term, text) or _term_present(ko_term, text):
            hits += 1
    return hits

# Decode-time guards passed to mlx_whisper.transcribe (verified supported by the
# installed mlx-whisper 0.4.3 signature). logprob_threshold triggers the
# temperature-fallback ladder when the mean token logprob is too low (a strong
# repetition-loop signal); hallucination_silence_threshold (final only, needs
# word_timestamps) skips long silent spans where Whisper tends to hallucinate.
LOGPROB_THRESHOLD = -0.8
HALLUCINATION_SILENCE_THRESHOLD = 2.0
# FINAL-decode quality guards, env-tunable for far-field experiments without a
# rebuild (Tier-2 P6/P7). Defaults preserve the verified clean-clip behavior:
#   - MALBIT_STT_COMPRESSION_RATIO (default 2.0): raise toward 2.4 to stop false
#     compression-ratio fallback triggers on DENSE Korean technical speech
#     (long compound noun runs look "repetitive" to the ratio heuristic).
#   - MALBIT_STT_NO_SPEECH_THRESHOLD (default 0.6): lower toward 0.5 to keep quiet
#     far-field tails the 0.6 gate drops.
# These apply ONLY to the final decode; partials keep their fixed fast-path
# values. Test on the target audio before changing a default.
FINAL_COMPRESSION_RATIO_THRESHOLD = 2.0
FINAL_NO_SPEECH_THRESHOLD = 0.6
# When the {ko,en} language probabilities are within this margin the detection
# is "low confidence" and the session primary-language prior breaks the tie.
LID_TIEBREAK_MARGIN = 0.15
# R-12 (QA audit 2026-08-08 N-5): the same margin for a SHORT utterance, where
# the language head is measurably less trustworthy.
#
# Whisper's language head always reads a 30-second window. A 2-second opener is
# therefore ~93% padding, and Whisper's language head on padding leans English.
# That is not a tie the acoustic evidence lost; it is a tie the padding created,
# and it is why the first Korean sentence of a session — spoken before any
# adaptive prior has warmed — comes back "en" and gets DECODED as English,
# corrupting the text itself rather than merely mislabelling it.
#
# The wider margin only ever pulls a borderline "en" toward "ko", and only when
# the session direction has been explicitly set to Korean; it can never flip a
# Korean-leaning score, and it never touches a channel the operator has not
# declared Korean. See `_lid_decide`.
LID_TIEBREAK_MARGIN_SHORT = 0.35
# Utterances shorter than this are treated as dilution-affected (see above).
LID_SHORT_UTTERANCE_SEC = 5.0
# R-12: how fast the per-channel adaptive prior (`_lang_prior_ko`) leaves its
# 0.5 seed. At the original 0.2 it took ~4-5 finals to say anything useful, so
# it contributed nothing during exactly the cold-start window where the LID is
# weakest. The first few finals now move it decisively; the rate decays to the
# original once there is real history to protect.
LANG_PRIOR_ALPHA = 0.2
LANG_PRIOR_ALPHA_COLD = 0.6
LANG_PRIOR_COLD_FINALS = 3
# WP-L2 (2026-08-17 plan 02, items 76(2)/9a): clamp the prior so a bad
# cold-start run can never dig a hole a single good utterance cannot climb
# back out of. Unclamped, three "en" finals decay the 0.5 seed to 0.032 (see
# the trace above), and _lid_decide's blend (0.8*acoustic + 0.2*prior) then
# needs p_acoustic_ko ~= 0.617 to recover "ko" on a borderline call, vs
# ~= 0.59 at the [0.15, 0.85] floor below -- a real, measured, one-way
# ratchet. [0.15, 0.85] bounds the worst-case pull on p_blend_ko to +/-0.03
# (0.2*0.15), small enough that a confident acoustic call is never overridden
# either way, while guaranteeing recovery within a few utterances. This never
# collides with the exact-0.5 sentinel checks in `_lid_from_label` below
# (`> 0.5` / `< 0.5`): the seed itself is exactly 0.5 (unclamped, since the
# clamp only applies to an UPDATED value), and every clamped update lands
# strictly inside (0.15, 0.85), never back on 0.5 itself.
# Default OFF: byte-identical to shipped behavior until the plan's replay +
# one real-meeting no-regression check promotes it (CLAUDE.md convention).
LANG_PRIOR_CLAMP = False
LANG_PRIOR_CLAMP_MIN = 0.15
LANG_PRIOR_CLAMP_MAX = 0.85
# R-12: Whisper language labels whose most likely true source, in a KO/EN
# meeting, is Korean. Used only as the last-resort constraint in
# `_lid_from_label`, where the alternative is an unconstrained decode.
_CJK_ADJACENT_LABELS = frozenset({"ja", "zh", "yu", "ko"})


def _third_language_gate_config(env: dict | None = None) -> tuple[bool, float | None]:
    """Parse the evidence-gated M-27 third-language quarantine controls.

    There is intentionally no built-in probability threshold.  The gate ships
    off, and arming it requires an explicit replay-derived threshold from the
    signed runtime profile.  This prevents an arbitrary tuning guess from
    silently deleting real Korean/English speech in production.
    """
    values = env if env is not None else {}
    enabled = values.get("MALBIT_ASR_THIRD_LANGUAGE_QUARANTINE", "0") == "1"
    raw = values.get("MALBIT_ASR_THIRD_LANGUAGE_KO_EN_MASS_THRESHOLD")
    if not enabled:
        return False, None
    if raw is None or not str(raw).strip():
        raise ValueError(
            "MALBIT_ASR_THIRD_LANGUAGE_QUARANTINE=1 requires an explicit "
            "MALBIT_ASR_THIRD_LANGUAGE_KO_EN_MASS_THRESHOLD derived from replay evidence"
        )
    try:
        threshold = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "MALBIT_ASR_THIRD_LANGUAGE_KO_EN_MASS_THRESHOLD must be a number in [0, 1]"
        ) from exc
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(
            "MALBIT_ASR_THIRD_LANGUAGE_KO_EN_MASS_THRESHOLD must be a number in [0, 1]"
        )
    return True, threshold


def third_language_gate_decision(
    text: str,
    evidence: dict | None,
    *,
    enabled: bool,
    ko_en_mass_threshold: float | None,
) -> dict:
    """Return a content-free decision record for the probability quarantine.

    Hangul is decisive first-party evidence for Korean and therefore always
    exempts the utterance.  A single hard label cannot safely drive the gate:
    only a measured probability distribution with an explicit KO+EN mass can.
    """
    decision = {
        "enabled": bool(enabled),
        "ko_en_mass_threshold": ko_en_mass_threshold,
        "outcome": "disabled",
        "quarantined": False,
    }
    if not enabled:
        return decision
    if text and _contains_hangul(text):
        return {**decision, "outcome": "hangul_exempt"}
    if not isinstance(evidence, dict):
        return {**decision, "outcome": "evidence_unavailable"}
    if evidence.get("mechanism") != "probabilities":
        return {**decision, "outcome": "evidence_insufficient"}
    top = str(evidence.get("top_language") or "").lower()
    mass = evidence.get("ko_en_probability_mass")
    if top in {"ko", "en"}:
        return {**decision, "outcome": "product_language_top"}
    if not top or mass is None or ko_en_mass_threshold is None:
        return {**decision, "outcome": "evidence_insufficient"}
    try:
        measured_mass = float(mass)
    except (TypeError, ValueError):
        return {**decision, "outcome": "evidence_invalid"}
    if not math.isfinite(measured_mass) or not 0.0 <= measured_mass <= 1.0:
        return {**decision, "outcome": "evidence_invalid"}
    if measured_mass <= ko_en_mass_threshold:
        return {
            **decision,
            "outcome": "third_language_quarantined",
            "quarantined": True,
        }
    return {**decision, "outcome": "ko_en_mass_above_threshold"}


def _normalize_primary_lang(value: str | None) -> str:
    """R-12: coerce a session language setting to the {auto, ko, en} vocabulary
    the LID policy understands. Anything unrecognised is "auto" — an unknown
    value must never be able to force a decode language."""
    norm = (value or "").strip().lower()
    return norm if norm in ("ko", "en") else "auto"


def load_stt_config(env: dict | None = None) -> dict:
    """Parse local STT A/B configuration.

    MLX is the Apple Silicon backend. whisper.cpp is the portable backend and
    is reached only through an app-owned authenticated loopback runtime.
    """
    e = env if env is not None else os.environ
    preferences = get_config() if e.get("MALBIT_PRODUCTION") != "1" else None
    default_engine = preferences.compute_backend if preferences else "auto"
    if default_engine == "auto":
        default_engine = "mlx-whisper" if sys.platform == "darwin" else "whisper.cpp"
    models = get_startup_context().models if env is None else None
    launched_backend = models.asr_backend if models else None
    development_backend = e.get("MALBIT_STT_ENGINE") if preferences else None
    engine = (launched_backend or development_backend or default_engine).strip().lower()
    if env is None:
        locator = models.asr_model
    else:
        locator = e.get("MALBIT_STT_MODEL") or e.get("MALBIT_WHISPER_MODEL")
        locator = locator.strip() if locator else None
    model = locator or (preferences.asr_model if preferences else None) or MODEL_REPO
    if engine not in SUPPORTED_STT_ENGINES | RESEARCH_STT_ENGINES:
        raise ValueError(
            f"Unsupported MALBIT_STT_ENGINE={engine!r}. Supported now: mlx-whisper, "
            "whisper.cpp; "
            "research scaffolding: whisperkit, coreml-whisper, qwen3-asr, "
            "transcribe.cpp-qwen3-asr."
        )
    return {"engine": engine, "model": model}


def constrained_ko_en_decision(ko, en, *, prior_ko, primary_lang, duration_sec=None):
    """Existing numeric KO/EN policy, without backend calls or state mutation."""
    if ko >= en:
        return "ko"
    total = ko + en
    p_acoustic_ko = ko / total if total > 0 else 0.5
    p_blend_ko = 0.8 * p_acoustic_ko + 0.2 * prior_ko
    if p_blend_ko >= 0.5:
        return "ko"
    margin = LID_TIEBREAK_MARGIN
    if duration_sec is not None and duration_sec < LID_SHORT_UTTERANCE_SEC:
        margin = max(margin, LID_TIEBREAK_MARGIN_SHORT)
    if (en - ko) < margin and primary_lang == "ko":
        return "ko"
    return "en"


class StreamingSTT:
    def __init__(self, whisper_prompt: str = "", model_repo: str = None, debug: bool = False,
                 term_engine=None, backend=None, *, warm_model=True, backend_engine: str | None = None):
        if backend_engine is not None and backend is None:
            raise ValueError("An explicit backend identity requires an injected backend")
        config = load_stt_config()
        self.engine = backend_engine or config["engine"]
        # The startup locator may point to a local offline bundle.
        self.model_repo = model_repo or config["model"]
        self.whisper_prompt = whisper_prompt
        self.debug = debug
        self.term_engine = term_engine
        self.utterance = np.zeros(0, dtype=np.float32)
        self.language = ""
        # Session-level primary-language prior ("auto"|"ko"|"en"). Used only as a
        # tiebreak when the constrained {ko,en} detection is low-confidence. Set
        # via the WS `set_primary_lang` command; survives per-utterance reset().
        # R-12: seeded from the typed source-language preference rather
        # than hardcoded to "auto". With the partial tier off there is no
        # committed Hangul and no language lock on the first utterance, and the
        # adaptive prior is still at its exact 0.5 seed — so `primary_lang` is
        # the ONLY tiebreak evidence available at that moment, and leaving it
        # "auto" made `LID_TIEBREAK_MARGIN` structurally unreachable. The WS
        # `set_primary_lang` command still overrides this at any time.
        self.primary_lang = _normalize_primary_lang(get_config().source_lang)
        # U20 (meeting-upgrade-plan): a per-CHANNEL adaptive language prior —
        # since U3 gives each capture channel (mic vs system) its own
        # StreamingSTT instance, this EMA naturally tracks "how Korean has
        # THIS channel's speech been so far" independently per channel,
        # instead of only the single manually-set session-wide primary_lang.
        # Updated after every FINAL decode (_resolve_language); deliberately
        # NOT cleared by reset() (called after every utterance) — it is
        # meant to persist and adapt across a whole session (and reasonably
        # across sessions, since the same channel/person tends to keep
        # speaking the same dominant language meeting to meeting).
        self._lang_prior_ko = 0.5
        # R-12: how many FINAL decodes have moved the prior above. Used only to
        # let the first few move it faster (see _resolve_language).
        self._lang_prior_updates = 0
        self._last_lid_evidence: dict | None = None
        self._last_third_language_gate: dict | None = None
        # WP-L3 (2026-08-17 plan 02, item 9b): set only on a FINAL decode
        # where the Hangul-script override / Latin-sentence relabel below
        # actually FLIPPED the language (never on the common case where the
        # override merely confirms what LID already said). Content-free (a
        # two-letter code or None) -- the revisable-tail caller in main.py
        # uses this as the sole trigger signal for retroactively re-checking
        # already-held utterances; see decode()'s override block.
        self._last_script_override: str | None = None
        (
            self._third_language_quarantine_on,
            self._third_language_ko_en_mass_threshold,
        ) = _third_language_gate_config()
        self._last_text = ""
        self._mlx = None
        self._backend = backend
        self._commit_policy = "local_agreement"
        term_words = _term_words_from_engine(term_engine)
        self._committer = LocalAgreementCommitter(term_words)
        self._load(warm_model=warm_model)

    def _load(self, *, warm_model=True):
        print(f"[stt] Loading {self.model_repo} ({self.engine})...")
        if os.path.isdir(self.model_repo):
            from integrity import verify_dir

            verify_dir(self.model_repo)
        if self._backend is None:
            from asr import build_backend

            self._backend = build_backend(self.engine, self.model_repo)
        self.capabilities = getattr(self._backend, "capabilities", None)
        if self.capabilities is not None:
            print("[stt] capabilities=" + json.dumps(
                self.capabilities.as_dict(), sort_keys=True, separators=(",", ":")
            ))
        if self.engine == "mlx-whisper":
            self._mlx = getattr(self._backend, "_runtime", None)
            if not warm_model:
                # The isolated recovery worker has real audio ready to decode.
                # MLX loads weights on demand for its first inference.
                return
        # Warmup: forces model download/compile so the first real utterance is fast.
        try:
            self._backend.warmup(self.model_repo)
        except Exception as e:  # pragma: no cover - download/runtime issues surfaced by caller
            print(f"[stt] Warmup failed: {e}")
            raise
        print("[stt] Model ready")

    def _transcribe(self, audio: np.ndarray, **options):
        backend = getattr(self, "_backend", None)
        if backend is not None:
            prepare = getattr(backend, "prepare_options", None)
            if callable(prepare):
                options = prepare(dict(options))
            return time_asr_phase("transcribe_ms", backend.transcribe, audio, **options)
        options.setdefault("path_or_hf_repo", self.model_repo)
        return time_asr_phase("transcribe_ms", self._mlx.transcribe, audio, **options)

    def reset(self):
        # Item 32 (17 Aug speed catalog: "keep KV cache alive between
        # utterances") -- investigated, NOT implemented. Nothing decoder-level
        # is deliberately withheld from this reset; there is no safe decoder
        # state to keep warm across the utterance boundary this method marks.
        #
        # mlx_whisper 0.4.3 (pinned, sidecar/requirements-macos-arm64.txt)
        # constructs a fresh `Inference` per decode with `self.kv_cache = None`
        # (mlx_whisper/decoding.py) and grows it from two utterance-specific
        # inputs: cross-attention over THIS call's own encoder output (a
        # direct function of the audio just passed in) and self-attention
        # over THIS call's own generated token sequence (starting at a fresh
        # SOT token, not continuing anyone else's). Carrying a prior
        # utterance's kv_cache into a new decode would not be a latency
        # optimization -- it would make the decoder cross-attend to the
        # WRONG audio while generating text nominally about the NEW audio, a
        # correctness break, not a speedup. There is also no public hook to
        # inject one: `mlx_whisper.transcribe()` exposes no kv_cache
        # parameter; its own sanctioned cross-window continuity mechanism is
        # exclusively text-level (`initial_prompt`/`condition_on_previous_text`),
        # and every real decode call site in this file already sets
        # `condition_on_previous_text=False` on purpose, deliberately keeping
        # each utterance's decode independent of the previous one's text --
        # a raw KV-cache carryover would be a strictly more invasive, less
        # auditable version of exactly the cross-utterance leakage this file
        # already declines at the safer text layer.
        #
        # The one cross-call reuse mlx-whisper's internals genuinely support
        # -- replaying an already-computed ENCODER pass instead of recomputing
        # it -- is already shipped (`sidecar/asr/mlx_backend.py`'s R-11
        # `_EncoderFeatureHandoff`), content-hash-gated so a mismatch always
        # falls through to a real encoder pass. It is intentionally scoped to
        # the LID pass and the decode pass sharing the SAME utterance's SAME
        # audio, verified bit-identical before ever reusing -- it cannot
        # extend across utterances because different utterances have
        # different audio by definition, so there is no equivalent safe hit
        # available at this boundary. What already legitimately stays warm
        # across utterances: loaded model weights (`ModelHolder.get_model`'s
        # in-process cache) and compiled Metal kernels -- both already paid
        # for once per session, not per utterance.
        self.utterance = np.zeros(0, dtype=np.float32)
        self.language = ""
        self._last_text = ""
        self._last_lid_evidence = None
        self._last_third_language_gate = None
        self._last_script_override = None
        self._committer.reset()

    @property
    def committed_text(self) -> str:
        """Full LocalAgreement-committed text for the current utterance."""
        return self._committer.committed_text

    def snapshot_final_decode(self, audio: np.ndarray) -> "StreamingSTT":
        """Isolate utterance state while retaining the serialized model backend."""
        snapshot = copy(self)
        snapshot.utterance = audio
        snapshot._committer = SimpleNamespace(committed_text=self.committed_text)
        return snapshot

    def accept_final_decode_prior(self, snapshot: "StreamingSTT") -> None:
        self._lang_prior_ko = snapshot._lang_prior_ko
        self._lang_prior_updates = snapshot._lang_prior_updates

    @property
    def pending_text(self) -> str:
        """The still-unstable tail past `committed_text` -- whatever the
        committer's last decode saw but has not agreed across two decodes
        yet. Only meaningful while a partial-decode tier is actually
        running (`_commit_tick`); otherwise empty, exactly like
        `committed_text`. Added for item 59 (Korean sentence-ending
        endpointing): main.py's early-endpoint signal falls back to this
        when nothing has committed yet."""
        return self._committer.pending_text

    def commit_step(self):
        """Advance the LocalAgreement-2 committer one decode and return
        (committed_delta_text, pending_tail_text).

        Decodes the growing buffer with word timestamps, reusing the committed
        text as a stabilizing `prefix=`. Runs NO hallucination / degeneracy
        filtering — those run on the EOS reconcile in decode(final=True), so a
        short phantom is dropped there rather than committed mid-stream.
        """
        decoded = self.decode_partial()
        if decoded is None:
            return "", self._committer.pending_text
        return self.apply_partial(decoded)

    def decode_partial(self):
        """Decode a growing buffer without mutating LocalAgreement state.

        The caller may perform an evidence-generation check after the slow model
        call and before :meth:`apply_partial`.  Keeping that gate outside the
        decoder prevents a completion from an old utterance/session (or a replay
        over identical audio coverage) from becoming one of LocalAgreement's two
        observations.
        """
        if not self.has_min_audio():
            return None
        decoded = self._decode_words()
        if len(decoded) == 4:
            words, raw_lang, safe_word_count, frontier_withheld = decoded
        elif len(decoded) == 3:
            words, raw_lang, safe_word_count = decoded
            frontier_withheld = False
        else:
            words, raw_lang = decoded
            safe_word_count = None
            frontier_withheld = False
        if words is None:
            return None
        # Repetition guard ON THE STREAMING PATH (FIX 1e): never let a loop
        # of identical words get committed or broadcast. The EOS reconcile keeps its
        # own degeneracy/hallucination filtering; here we just hold this step.
        if _is_degenerate(_join_words(words, self._committer.term_words)):
            if self.debug:
                print("[stt] dropped degenerate partial")
            return None
        if safe_word_count is not None:
            # Known whole-utterance Whisper phantoms never become authoritative
            # from attention alone.  Leave them as a volatile hypothesis; EOS
            # already owns the richer confidence/audio-gate decision.
            text = _join_words(words, self._committer.term_words)
            norm = _normalize_phrase(text)
            if _is_strong_phantom(text) or _is_blocklisted(norm, raw_lang):
                safe_word_count = 0
                frontier_withheld = False
            return words, raw_lang, safe_word_count, frontier_withheld
        return words, raw_lang

    def apply_partial(self, decoded):
        """Apply one already-validated partial decode to the selected policy."""
        if len(decoded) == 4:
            words, raw_lang, safe_word_count, frontier_withheld = decoded
        elif len(decoded) == 3:
            words, raw_lang, safe_word_count = decoded
            frontier_withheld = False
        else:
            words, raw_lang = decoded
            safe_word_count = None
            frontier_withheld = False
        # Lock the language only once the buffer is confident (FIX 3 / FIX 7).
        self._resolve_language(raw_lang, final=False)
        if getattr(self, "_commit_policy", "local_agreement") == "alignatt":
            if safe_word_count is None:
                return "", _join_words(words, self._committer.term_words)
            delta, pending = self._committer.add_attention_hypothesis(
                words,
                safe_word_count,
                frontier_withheld=frontier_withheld,
            )
        else:
            delta, pending = self._committer.add_hypothesis(words)
        tw = self._committer.term_words
        return _join_words(delta, tw), _join_words(pending, tw)

    def _decode_words(self):
        """Decode the buffer and return policy-specific partial evidence.

        LocalAgreement returns ``(words, language)`` and deliberately skips
        word timestamps.  The AlignAtt challenger returns
        ``(words, language, safe_word_count)`` from MLX cross-attention-derived
        timing.  On error both fail closed and no prefix advances.
        """
        audio = self.utterance.astype(np.float32, copy=False)
        prefix = self._committer.committed_text or None
        try:
            hint = self._decode_language_hint(final=False)
            options = dict(
                path_or_hf_repo=self.model_repo,
                language=hint,
                initial_prompt=self._prompt_for(hint),
                prefix=prefix,
                # Greedy on partials (was a (0.0,0.2,0.4) ladder): the ladder fired
                # 2-3x decodes on short uncertain clips, saturating the single GPU
                # queue. The committer's LocalAgreement-2 + _is_degenerate guard
                # already suppress degenerate partials, so the logprob_threshold
                # escalation is unnecessary here.
                temperature=0.0,
                compression_ratio_threshold=2.0,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
            )
            if getattr(self, "_commit_policy", "local_agreement") == "alignatt":
                attention_decode = getattr(
                    getattr(self, "_backend", None),
                    "transcribe_attention_frontier",
                    None,
                )
                if not callable(attention_decode):
                    raise RuntimeError(
                        "selected AlignAtt policy has no MLX attention backend"
                    )
                result = attention_decode(
                    audio,
                    frontier_frames=ALIGNATT_FRONTIER_FRAMES,
                    **options,
                )
            else:
                result = self._transcribe(
                    audio,
                    word_timestamps=False,
                    **options,
                )
        except Exception as e:
            print(f"[stt] commit decode error: {e}")
            return None, self.language
        words = _extract_words(result)
        raw_lang = str(result.get("language", ""))
        if getattr(self, "_commit_policy", "local_agreement") == "alignatt":
            evidence = result.get("_malbit_alignatt") or {}
            return (
                words,
                raw_lang,
                int(evidence.get("safe_word_count", 0)),
                bool(evidence.get("frontier_withheld", False)),
            )
        return words, raw_lang

    def add_audio(self, chunk: np.ndarray):
        value = np.asarray(chunk, dtype=np.float32).reshape(-1).copy()
        if value.size:
            self._utterance_chunks.append(value)
            self._utterance_samples += len(value)
        # U15 (meeting-upgrade-plan): do NOT truncate at MAX_UTTERANCE_SEC here
        # — the caller (main.py's _stt_loop) checks `utterance_sec >=
        # MAX_UTTERANCE_SEC` immediately after every add_audio() call and
        # finalizes (decodes, then resets) the FULL buffer within one chunk
        # (~256ms) of crossing the cap. Truncating here instead silently
        # dropped the FRONT of the utterance — whatever was said in the brief
        # window before the loop noticed — before it was ever decoded (the
        # reported "words dropped at the 8s boundary" bug: finalize ran on an
        # already-clipped buffer). A hard ceiling well past the normal cap
        # remains as a last-resort guard against unbounded growth if a caller
        # ever stops finalizing (e.g. a stuck decode) — not expected in
        # normal operation, where the buffer never grows past one chunk over
        # MAX_UTTERANCE_SEC before being finalized and reset.
        hard_ceiling = int(MAX_UTTERANCE_SEC * 4 * SAMPLE_RATE)
        excess = self._utterance_samples - hard_ceiling
        while excess > 0 and self._utterance_chunks:
            first = self._utterance_chunks[0]
            if len(first) <= excess:
                self._utterance_chunks.popleft()
                self._utterance_samples -= len(first)
                excess -= len(first)
            else:
                self._utterance_chunks[0] = first[excess:].copy()
                self._utterance_samples -= excess
                excess = 0

    @property
    def utterance(self) -> np.ndarray:
        """Materialize accumulated chunks once at a decode/read boundary."""
        if not getattr(self, "_utterance_chunks", None):
            return np.zeros(0, dtype=np.float32)
        if len(self._utterance_chunks) == 1:
            return self._utterance_chunks[0]
        return np.concatenate(tuple(self._utterance_chunks))

    @utterance.setter
    def utterance(self, value: np.ndarray):
        array = np.asarray(value, dtype=np.float32).reshape(-1)
        self._utterance_chunks = collections.deque(
            [array.copy()] if array.size else []
        )
        self._utterance_samples = len(array)

    @property
    def utterance_sec(self) -> float:
        return self._utterance_samples / SAMPLE_RATE

    def has_min_audio(self) -> bool:
        return self._utterance_samples >= int(MIN_DECODE_SEC * SAMPLE_RATE)

    def _lang_fallback(self) -> str:
        """Best fallback language when detection is unusable: the per-utterance
        lock, then the session primary-language prior, then English."""
        if self.language in ("ko", "en"):
            return self.language
        if self.primary_lang in ("ko", "en"):
            return self.primary_lang
        return "en"

    def _normalize_lang(self, lang: str) -> str:
        return lang if lang in ("ko", "en", "zh") else self._lang_fallback()

    def _prompt_for(self, lang: str | None) -> str | None:
        """Keep the glossary prompt on English decodes, avoiding Korean prompt echo."""
        return (self.whisper_prompt or None) if lang == "en" else None

    def _decode_language_hint(self, final: bool):
        """Language passed to Whisper. None on final => force re-detection on the
        full buffer; partials reuse the locked language for stability (FIX 7)."""
        if final:
            return None
        return self.language or None

    def _final_decode_language(self, audio: np.ndarray):
        """P0-2 (Jul 21 FOLLOW-UP audit): choose the language Whisper DECODES the
        final buffer with — decided authoritatively on the FULL audio, not
        forced from whatever the partials happened to lock.

        The prior build reused self.language (the partial lock) as the fixed
        final decode language to save a ~650ms LID round-trip. But a
        confident-but-WRONG opening lock (a Korean-leaning first frame on
        genuinely English audio) then forced Whisper to decode the whole
        utterance in the wrong language, corrupting the transcript itself. The
        post-decode relabel could fix the language TAG but never the already-
        corrupted TEXT (observed: "Please check the valve" decoded language=ko,
        then relabeled en). Deciding the decode language on the full buffer is
        the only thing that prevents the corruption.

        Evidence order, strongest first:
          1. Committed Hangul => Korean. Script is decisive and free (no mel LID).
          2. Otherwise the constrained {ko,en} LID on the FULL buffer. It can
             never pick a third language and already blends the session
             primary-language prior + this channel's adaptive prior in
             _lid_decide, so a chosen meeting direction is honored on close
             calls without hard-overriding clear acoustic evidence.
          3. Only if that direct LID is unavailable do we fall back to the
             partial lock (still better than an unconstrained decode a third
             language could win), then to None.

        The constrained LID (~650ms) runs only where the cheap evidence is
        INSUFFICIENT or CONTRADICTORY — so an ordinary English or Korean final
        keeps its fast path and this does not add heat/latency to every turn:
          - Hangul committed        -> "ko" (free, script-decisive).
          - "en" lock + no Hangul   -> trust it (English audio yields no Hangul,
            so the lock AGREES with the evidence) UNLESS the session direction
            is Korean (primary_lang=="ko"), where we verify instead.
          - "ko" lock + no Hangul   -> CONTRADICTION (the observed corruption:
            English decoded as Korean). Decide authoritatively on the buffer.
          - no lock                 -> decide authoritatively on the buffer.

        """
        if _contains_hangul(self.committed_text):
            return "ko"
        if not getattr(self, "_third_language_quarantine_on", False):
            if self.language == "en" and self.primary_lang != "ko":
                return "en"
        lid = self._detect_language_constrained(audio)
        if lid in ("ko", "en"):
            return lid
        if self.language in ("ko", "en"):
            return self.language
        return None

    def _resolve_language(self, raw_lang: str, final: bool) -> str:
        """Pick the language to return and update the per-utterance lock.

        - Final: the full-buffer detection is authoritative; overwrite the lock.
        - Partial: lock the first confident detection only to stabilize later
          partials AND to fix the direction for previews — but DEFER that lock
          until the buffer is long enough (>= LANG_LOCK_MIN_SEC) to detect
          reliably (FIX 3). A short opening fragment returns a best-effort
          language for display but does NOT lock, so the fuller buffer (and the
          EOS reconcile) can still pick the correct direction.
        """
        norm = self._normalize_lang(raw_lang)
        if final:
            self.language = norm
            # U20: nudge this channel's adaptive language prior toward
            # whatever this utterance's authoritative language actually was.
            # R-12: the first few finals move it faster. At the flat 0.2 rate
            # the prior needed ~4-5 finals to say anything, so it was still
            # sitting on its 0.5 seed throughout the cold-start window where
            # the LID is weakest and the prior is the only correction available.
            if norm in ("ko", "en"):
                target = 1.0 if norm == "ko" else 0.0
                # getattr: several suites build a StreamingSTT via __new__ and
                # set only the fields under test, so a new piece of state must
                # never be able to turn an unrelated test into an AttributeError.
                updates = getattr(self, "_lang_prior_updates", 0)
                alpha = (LANG_PRIOR_ALPHA_COLD
                         if updates < LANG_PRIOR_COLD_FINALS
                         else LANG_PRIOR_ALPHA)
                new_prior = (1.0 - alpha) * self._lang_prior_ko + alpha * target
                if LANG_PRIOR_CLAMP:                    # WP-L2, default OFF
                    new_prior = min(LANG_PRIOR_CLAMP_MAX,
                                     max(LANG_PRIOR_CLAMP_MIN, new_prior))
                self._lang_prior_ko = new_prior
                self._lang_prior_updates = updates + 1
        elif (
            not self.language
            and raw_lang in ("ko", "en")
            and self.utterance_sec >= LANG_LOCK_MIN_SEC
        ):
            # Only lock on a REAL ko/en detection. A third-language result
            # (e.g. Whisper returns "ja" on Korean audio) normalizes to "en" via
            # the fallback; locking that "en" would silence the rest of a Korean
            # utterance for the whole session-utterance (FIX: ko-en dead path).
            self.language = norm
        return norm

    def _detect_language_constrained(self, audio: np.ndarray) -> str:
        """Constrained {ko, en} language ID on the FULL buffer (FIX 9 / Phase 2).

        Reads the raw language-token distribution, then takes argmax over ONLY
        {ko, en} so a third language can never win. When the two are within
        LID_TIEBREAK_MARGIN the session primary-language prior breaks the tie.
        Returns "" only when no mechanism could say anything at all (caller then
        falls back to Whisper's own detection).

        2026-08-06 audit (P-2): this used to route every non-mlx backend
        straight out to `backend.detect_language()` and return, so the
        constrained argmax, the per-channel prior, LID_TIEBREAK_MARGIN and the
        primary_lang tiebreak — a shipped bug-fix for bilingual KO/EN meetings
        being mis-LID'd into a third language — were unreachable on whisper.cpp.
        The split is now MECHANISM vs POLICY: the distribution (and the coarser
        single-label fallback) come from the backend; every decision below is
        shared by all of them.
        """
        # Fast-path: if Hangul was already committed this utterance, it is
        # Korean. Skip the mel LID, which a leading-silence / English-filler
        # frame can otherwise skew toward English and silence real Korean.
        if _contains_hangul(self.committed_text):
            return "ko"
        try:
            evidence = self._language_evidence(audio)
        except Exception as e:
            # The mechanism itself failed (model won't load, server is sick).
            # Do NOT then try the coarser mechanism against the same broken
            # backend — that just doubles the round-trips on a bad decode.
            if self.debug:
                print(f"[stt] constrained LID skipped: {e}")
            return ""
        if evidence is not None:
            self._last_lid_evidence = evidence
            ko = float(evidence.get("ko_probability") or 0.0)
            en = float(evidence.get("en_probability") or 0.0)
            if ko > 0.0 or en > 0.0:
                # R-12: the decision needs to know how much real speech the
                # language head actually saw — see LID_TIEBREAK_MARGIN_SHORT.
                return self._lid_decide(
                    ko, en, duration_sec=len(audio) / SAMPLE_RATE)
            if evidence.get("mechanism") == "single_label":
                return self._lid_from_label(evidence.get("top_language"))
        try:
            label = self._language_label(audio)
            if label is not None and getattr(self, "_last_lid_evidence", None) is None:
                from asr.backend import language_evidence_from_label

                label_evidence = language_evidence_from_label(label)
                self._last_lid_evidence = (
                    label_evidence.as_dict() if label_evidence is not None else None
                )
            return self._lid_from_label(label)
        except Exception as e:
            if self.debug:
                print(f"[stt] backend LID skipped: {e}")
            return ""

    def _language_evidence(self, audio: np.ndarray) -> dict | None:
        """MECHANISM: content-free top-language and KO/EN probability evidence."""
        backend = getattr(self, "_backend", None)
        if backend is not None:
            probe_evidence = getattr(backend, "detect_language_evidence", None)
            if callable(probe_evidence):
                evidence = probe_evidence(audio)
                if evidence is None:
                    return None
                if hasattr(evidence, "as_dict"):
                    return evidence.as_dict()
                if isinstance(evidence, dict):
                    return dict(evidence)
                return None
            probe = getattr(backend, "detect_language_probs", None)
            if probe is None:
                return None
            from asr.backend import language_evidence_from_probabilities

            evidence = language_evidence_from_probabilities(probe(audio))
            return evidence.as_dict() if evidence is not None else None
        # No backend object at all (in-process mlx / bare test construction):
        # reach the same mlx implementation the mlx backend wraps.
        from asr.mlx_backend import language_evidence

        evidence = language_evidence(self.model_repo, audio)
        return evidence.as_dict() if evidence is not None else None

    def _language_probs(self, audio: np.ndarray) -> dict[str, float] | None:
        """Backward-compatible ``{ko, en}`` view of :meth:`_language_evidence`."""
        evidence = self._language_evidence(audio)
        if evidence is None or evidence.get("mechanism") == "single_label":
            return None
        return {
            "ko": float(evidence.get("ko_probability") or 0.0),
            "en": float(evidence.get("en_probability") or 0.0),
        }

    def _language_label(self, audio: np.ndarray) -> str | None:
        """MECHANISM (coarse): the backend's single-language label, or None if
        it has no label mechanism at all — a different statement from "it
        looked and could not tell", which the policy below distinguishes."""
        backend = getattr(self, "_backend", None)
        if backend is None:
            return None
        probe = getattr(backend, "detect_language", None)
        return probe(audio) if probe is not None else None

    def _lid_from_label(self, label: str | None) -> str:
        """POLICY for a backend that can only report a single language LABEL
        rather than a {ko,en} distribution (2026-08-06 audit, P-2).

        There is no margin to apply to a hard label, so a confident ko/en label
        stands. The case this exists for is the one whisper.cpp used to lose
        outright: the label is a THIRD language (or nothing) on audio that this
        product knows is either Korean or English. Returning "" there let the
        final decode run unconstrained, where a third language can win — the
        exact mis-LID the constrained path was built to prevent. Instead we
        fall through the same evidence this class already trusts, strongest
        first, and never emit a third language.
        """
        if label is None:
            return ""                       # no label mechanism ran at all
        if label in ("ko", "en"):
            return label
        if self.language in ("ko", "en"):
            # This utterance's own partial lock — more specific than any
            # session-level prior. (The caller falls back here too when we
            # return ""; deciding it here keeps this method's own contract —
            # "a constrained ko/en answer, or nothing" — true on its own.)
            return self.language
        # Then U20's per-CHANNEL adaptive prior, which is MEASURED evidence
        # about this channel, ahead of the session-wide toggle, which is not.
        # The ordering matters in exactly the bilingual case this product is
        # for: primary_lang is one session-wide setting while each capture
        # channel gets its own StreamingSTT, so a Korean-direction meeting
        # would otherwise force "ko" onto the English speaker's channel — and
        # decoding English audio under a forced Korean hint corrupts the TEXT,
        # not just its label (the P0-2 failure _final_decode_language exists
        # to prevent). A channel that has actually been English decides for
        # itself; the toggle only speaks when this channel has no history yet
        # (_lang_prior_ko still at its exact 0.5 seed).
        if self._lang_prior_ko > 0.5:
            return "ko"
        if self._lang_prior_ko < 0.5:
            return "en"
        if self.primary_lang in ("ko", "en"):
            return self.primary_lang
        # R-12 (QA audit 2026-08-08, F11): this used to return "" here, which is
        # the exact hole the method was written to close. "" means "no
        # constrained answer", the caller then falls through to
        # `language=None`, and the decode runs UNCONSTRAINED — where the third
        # language that produced this label in the first place is free to win
        # and corrupt the text, not merely the tag. And it is reachable on a
        # whisper.cpp first utterance with the shipped defaults: no partial
        # lock (the tier is off), the adaptive prior at its exact 0.5 seed, and
        # `primary_lang` "auto".
        #
        # A constrained decode must name a language, so this names one on the
        # only evidence left — the label itself. A Korean utterance misheard as
        # another CJK language is a routine confusion (ja/zh share phonotactics
        # and Whisper's own label space); an English one misheard as CJK is
        # not. Everything else lands on "en", which is also where an
        # unconstrained decode would have gone on Latin-script audio.
        return "ko" if (label or "")[:2].lower() in _CJK_ADJACENT_LABELS else "en"

    def _lid_decide(self, ko: float, en: float,
                    duration_sec: float | None = None) -> str:
        """Pure {ko,en} decision given the acoustic logit pair — split out from
        _detect_language_constrained so this logic is unit-testable without
        mocking mlx_whisper's internal import chain (FIX 9 / U20).

        A Korean-leaning score is ALWAYS Korean: no prior may EVER flip
        ko->en (that flip, when the toggle read "EN", decoded Korean audio as
        English -> empty -> dropped, the original ko-en dead path). Only a
        borderline "en" result can be pulled back to "ko" — first by U20's
        per-CHANNEL adaptive prior (_lang_prior_ko, updated after every final
        decode — a channel that has been mostly Korean this session is more
        likely to have another Korean utterance on a genuinely close call),
        then by the static session-wide toggle for the case where this
        channel's own history hasn't leaned Korean yet (e.g. its very first
        Korean utterance of the session).

        R-12: `duration_sec` widens the toggle's margin for SHORT utterances,
        where the 30-second language window is mostly padding and the head is
        English-biased for that reason rather than an acoustic one. Still
        one-directional (en -> ko only) and still gated on an explicit Korean
        session direction, so it cannot corrupt an English channel."""
        return constrained_ko_en_decision(ko, en, prior_ko=self._lang_prior_ko,
                                          primary_lang=self.primary_lang, duration_sec=duration_sec)

    def _trim_trailing_silence(self, frame_ms: int = 30, keep_ms: int = 200):
        """Drop trailing near-silence from the utterance buffer before the final
        decode so Whisper doesn't hallucinate into the dead air (FIX 1e). Uses a
        simple energy gate relative to the utterance peak; never trims below the
        minimum-decode length."""
        audio = self.utterance
        n = len(audio)
        if n < int(MIN_DECODE_SEC * SAMPLE_RATE):
            return
        frame = max(1, int(SAMPLE_RATE * frame_ms / 1000))
        nf = n // frame
        if nf < 2:
            return
        frames = audio[: nf * frame].reshape(nf, frame)
        rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1) + 1e-12)
        peak = float(rms.max())
        thresh = max(0.0010, 0.15 * peak)
        voiced = np.where(rms > thresh)[0]
        if len(voiced) == 0:
            return
        last_voiced = int(voiced[-1])
        keep = (last_voiced + 1) * frame + int(keep_ms / 1000 * SAMPLE_RATE)
        keep = min(n, max(keep, int(MIN_DECODE_SEC * SAMPLE_RATE)))
        if keep < n:
            self.utterance = audio[:keep]

    def _mixed_language_cut(self, segments, audio) -> int | None:
        """Confirm a language change at a decoder boundary or quiet gap."""
        if type(segments) is not list or len(segments) not in (1, 2):
            return None
        if not all(isinstance(segment, dict) for segment in segments):
            return None
        first_text = segments[0].get("text")
        if not isinstance(first_text, str) or not _contains_hangul(first_text):
            return None
        leading_missing = len(segments) == 1
        alternate = None
        if leading_missing:
            # A short caption over a long voiced buffer can hide a complete
            # opening turn. Look for a real pause before probing either side.
            if len(audio) < 5 * SAMPLE_RATE or len(first_text.split()) > 6:
                return None
            frame = SAMPLE_RATE // 50
            window = 6
            blocks = audio[:len(audio) // frame * frame].reshape(-1, frame)
            power = np.mean(blocks ** 2, axis=1)
            running = np.convolve(power, np.ones(window) / window, mode="valid")
            low, high = int(len(running) * .30), int(len(running) * .70)
            valley = low + int(np.argmin(running[low:high]))
            if running[valley] > min(.002 ** 2, .01 * power.max()):
                return None
            cut = (valley + window // 2) * frame
        else:
            second = segments[1]
            second_text, score = second.get("text"), second.get("avg_logprob")
            low_confidence = type(score) in (int, float) and -10 <= score < CONFIDENT_LOGPROB_MIN
            if not isinstance(second_text, str) or not (
                _looks_latin_sentence(second_text) or (_contains_hangul(second_text) and low_confidence)
            ):
                return None
            boundary = second.get("start")
            if type(boundary) not in (float, int) or not math.isfinite(boundary):
                return None
            cut = round(boundary * SAMPLE_RATE)
            first_end = segments[0].get("end")
            # A timestamp can include extra silence on the preceding side.
            # Retry once inside an explicit inter-segment pause.
            if (
                _looks_latin_sentence(second_text)
                and type(first_end) in (float, int)
                and math.isfinite(first_end)
                and 0 <= first_end < boundary - .20
            ):
                alternate = cut - round(.16 * SAMPLE_RATE)
        for candidate in (cut, alternate):
            if candidate is None or min(candidate, len(audio) - candidate) < SAMPLE_RATE:
                continue
            other_audio, korean_audio = (
                (audio[:candidate], audio[candidate:]) if leading_missing
                else (audio[candidate:], audio[:candidate])
            )
            try:
                other = self._language_evidence(other_audio) or {}
                if (
                    other.get("top_language") in (None, "ko")
                    or other.get("mechanism") != "probabilities"
                    or not (other.get("top_probability") or 0) >= 0.995
                ):
                    continue
                korean = self._language_evidence(korean_audio) or {}
            except Exception:
                return None
            if (
                korean.get("top_language") == "ko"
                and korean.get("mechanism") == "probabilities"
                and (korean.get("top_probability") or 0) >= 0.995
            ):
                return candidate
        return None

    def decode(self, final: bool = False, audio_gate: dict | None = None) -> dict:
        scope = getattr(getattr(self, "_backend", None), "final_decode_scope", None)
        if final and callable(scope):
            with scope():
                return self._decode(final, audio_gate)
        return self._decode(final, audio_gate)

    def _decode(self, final: bool, audio_gate: dict | None) -> dict:
        """Transcribe the current utterance buffer. Returns {text, language}.

        On the FINAL decode we (1) trim trailing silence, (2) resolve the
        language constrained to {ko, en} on the full buffer ONCE and decode with
        that fixed language — replacing the old unconstrained `language=None`
        re-detection so a third language can never win and the redundant
        in-decode LID is skipped (Phase 2 + Phase 4) — and (3) fall back to the
        already-stable committed text only if a completed final decode is
        rejected as degenerate.

        A transcription exception is different: partial text is useful as a
        live draft, but it has not passed the authoritative final decode.  It
        must therefore never be returned in ``text`` where the finalize caller
        would persist and translate it as confirmed source text.

        When self.debug is set, the FINAL result carries an extra `diag` dict
        (raw_text/avg_logprob/no_speech_prob/dropped/reason) so the caller can
        emit one explanatory [stt] line per utterance. `diag` is advisory only —
        the WS protocol consumers read just `text`/`language`.
        """
        if final:
            # Per-utterance evidence only. A fast path may intentionally leave
            # this unavailable; stale probabilities from the previous final
            # must never arm a quarantine on the next one.
            self._last_lid_evidence = None
            self._last_third_language_gate = None
            self._last_script_override = None
        if final and audio_gate is not None and not audio_gate.get("accepted", False):
            if self.debug:
                print(f"[stt] final decode skipped by audio gate: {audio_gate.get('reason')}")
            return self._decode_result(
                "", self._lang_fallback(), final,
                dropped=True, reason=f"audio_gate:{audio_gate.get('reason')}",
            )
        untrimmed_audio = self.utterance
        if final:
            self._trim_trailing_silence()
        if not self.has_min_audio():
            committed = self.committed_text if final else ""
            if korean_unresolved_component_counts(committed):
                return self._decode_result("", self._lang_fallback(), final, dropped=True,
                                           reason="speech_measurement_uncertain")
            return self._decode_result(
                committed, self._lang_fallback(), final,
                dropped=(not committed), reason="below_min_audio",
            )

        audio = self.utterance.astype(np.float32, copy=False)
        t0 = time.time()

        auto_decode = getattr(getattr(self, "_backend", None), "transcribe_auto", None)
        # Development MLX can keep LID and decode in one atomic backend call.
        fused_final = (final and callable(auto_decode)
                       and not getattr(self, "_third_language_quarantine_on", False))
        if fused_final:
            decode_lang = None
        elif final:
            decode_lang = time_asr_phase("language_id_ms", self._final_decode_language, audio)
            evidence = self._last_lid_evidence or {}
            if (
                getattr(self, "_third_language_quarantine_on", False)
                and evidence.get("top_language") not in {"ko", "en", "zh"}
                and (evidence.get("top_probability") or 0.0) >= 0.995
            ):
                # Near-certain unsupported speech already has a review path.
                # Forcing a bilingual decode here risks inventing a caption.
                decision = third_language_gate_decision(
                    "", evidence, enabled=True,
                    ko_en_mass_threshold=self._third_language_ko_en_mass_threshold,
                )
                if decision["quarantined"]:
                    self._last_third_language_gate = decision
                    return self._decode_result(
                        "", self._lang_fallback(), final,
                        dropped=True, reason="third_language_probability",
                    )
        else:
            decode_lang = self._decode_language_hint(final=False)

        # Held in a local (not re-derived later): the echo gate below must test
        # against the prompt THIS decode actually received, and _prompt_for()
        # reads env flags that a caller could flip between the two calls.
        decode_prompt = self._prompt_for(decode_lang)

        try:
            decode_options = dict(
                path_or_hf_repo=self.model_repo,
                language=decode_lang,
                # Greedy on final (T=0.0). Do NOT pass beam_size — mlx-whisper
                # 0.4.3 raises "Beam search decoder is not yet implemented" and
                # drops the decode. The "coolant"/"coulomb" class of semantic
                # mishearings is suggestion-only (audit_asr_rewrites) pending
                # review, NOT auto-applied -- only exact-match proper nouns
                # (e.g. "DemoSupplier Controls") are, via
                # term_engine.apply_proper_noun_corrections below, because a
                # proper noun has no valid alternate meaning to lose.
                temperature=0.0 if final else (0.0, 0.2, 0.4),
                compression_ratio_threshold=FINAL_COMPRESSION_RATIO_THRESHOLD,
                logprob_threshold=LOGPROB_THRESHOLD,
                condition_on_previous_text=False,
                no_speech_threshold=FINAL_NO_SPEECH_THRESHOLD,
                # word_timestamps=False even on final: the DTW alignment pass adds
                # 0.7-2.3s/utterance for word times the committer doesn't need
                # (_extract_words falls back to whitespace tokens). Dropping it
                # also drops hallucination_silence_threshold (which needs it);
                # _trim_trailing_silence() already handles silent tails.
                word_timestamps=False,
            )
            if fused_final:
                from asr.lang_id import LanguageHeadUnavailable
                prior_ko = getattr(self, "_lang_prior_ko", .5)
                try:
                    result = auto_decode(
                        audio, {"ko", "en", "zh"},
                        {"ko": prior_ko, "en": 1.0 - prior_ko},
                        prompts={language: self._prompt_for(language) for language in ("ko", "en", "zh")},
                        **decode_options,
                    )
                except LanguageHeadUnavailable:
                    decode_lang = time_asr_phase("language_id_ms", self._final_decode_language, audio)
                    decode_prompt = self._prompt_for(decode_lang)
                    decode_options["language"] = decode_lang
                    result = self._transcribe(audio, initial_prompt=decode_prompt, **decode_options)
                else:
                    decode_lang = result.pop("_malbit_decode_language")
                    decode_options["language"] = decode_lang
                    self._last_lid_evidence = result.pop("_malbit_language_evidence", None)
                    decode_prompt = self._prompt_for(decode_lang)
            else:
                result = self._transcribe(audio, initial_prompt=decode_prompt, **decode_options)
        except Exception as e:
            print(f"[stt] Transcription error: {e}")
            failed = self._decode_result(
                "", self.language or self._lang_fallback(), final,
                dropped=True, reason="transcribe_error",
                decode_error=True,
            )
            return failed

        no_speech_prob, avg_logprob = _segment_confidence(result)
        detected = (
            self._normalize_lang(str(result.get("language", "")))
            if final else self._resolve_language(str(result.get("language", "")), final=False)
        )
        if decode_lang == "zh":
            detected = "zh"

        # Preserve the decoder's exact string before any boundary trimming or
        # deterministic cleanup.  Accuracy audits need to distinguish a model
        # miss from a normalization/proper-noun/repetition transformation.
        # This stays internal; main.py deliberately does not put it on the
        # websocket's confirmed message.
        decoder_text = result.get("text") or ""
        if final and decode_lang == "ko" and getattr(self, "_third_language_quarantine_on", False):
            cut = self._mixed_language_cut(result.get("segments"), audio)
            if cut is not None:
                split = self._decode_result(
                    "", detected, final, raw_text=decoder_text,
                    no_speech_prob=no_speech_prob, avg_logprob=avg_logprob,
                    dropped=True, reason="speech_language_uncertain",
                )
                split["_mixed_language_cut_sample"] = cut
                return split
        raw_text = decoder_text.strip()
        text = raw_text
        # WP-L3 (2026-08-17 plan 02, item 9b): snapshot the language BEFORE
        # the script override below so a change can be detected. This is the
        # sole trigger signal the revisable tail (main.py) acts on -- set
        # only when the override actually FLIPS something, never on the
        # ordinary case where it just confirms the existing detection.
        _pre_override_lang = detected
        # Hangul-script override (Phase 2): any Hangul in the output forces ko,
        # regardless of what LID returned (fixes short Korean read as English).
        if final and text and _contains_hangul(text):
            detected = "ko"
        # P0-2 (Jul 21 audit): the symmetric case the Hangul override above
        # doesn't cover. `decode()` above can reuse a locked partial language
        # on the final call to skip the constrained-LID round-trip — but
        # if that lock was wrong (a low-confidence opening frame misread as
        # Korean), forcing language="ko" onto genuinely English audio doesn't
        # stop Whisper from emitting clean Latin/ASCII text; it just leaves
        # the WRONG language tag on it (observed 2026-07-21: "8 second to 9
        # second" tagged ko). Confident all-Latin content with no Hangul/CJK
        # anywhere is never Korean, regardless of what the lock said.
        elif final and text and detected == "ko" and _looks_latin_sentence(text):
            detected = "en"
        if final:
            self._last_script_override = (
                detected if detected != _pre_override_lang else None
            )

        # Match saved names to the final script, before a spelling change
        # can influence the caption language or the next utterance's prior.
        if final and text and self.term_engine is not None:
            try:
                text = self.term_engine.normalize_asr_text(text, detected)
            except Exception as e:
                if self.debug:
                    print(f"[stt] ASR dictionary normalization skipped: {e}")
            try:
                text = self.term_engine.apply_proper_noun_corrections(text, detected)
            except Exception as e:
                if self.debug:
                    print(f"[stt] proper-noun auto-correction skipped: {e}")

        if final and text and detected != "zh":
            self._last_third_language_gate = third_language_gate_decision(
                text,
                getattr(self, "_last_lid_evidence", None),
                enabled=getattr(self, "_third_language_quarantine_on", False),
                ko_en_mass_threshold=getattr(
                    self, "_third_language_ko_en_mass_threshold", None
                ),
            )
            if self._last_third_language_gate["quarantined"]:
                return self._decode_result(
                    "", detected, final, raw_text=decoder_text,
                    no_speech_prob=no_speech_prob, avg_logprob=avg_logprob,
                    dropped=True, reason="third_language_probability",
                )

        # Unsupported script (Kana/Han): this product only ever produces
        # ko/en. Final text that contains Han ideographs or Kana — whether
        # alone or mixed into an otherwise-ko/en result — is a third-language
        # ASR leak/hallucination (observed: "んですけど", "おやすみなさい",
        # "那就是 everything", "만약的话"), never a real ko/en utterance.
        # Quarantine it (drop, same shape as the other reject reasons below)
        # rather than let a fabricated ko/en label carry it to translation.
        if final and text and _contains_unsupported_script(text, allow_han=detected == "zh"):
            return self._decode_result(
                "", detected, final, raw_text=decoder_text,
                no_speech_prob=no_speech_prob, avg_logprob=avg_logprob,
                dropped=True, reason="unsupported_script",
            )

        # 2026-08-07: does the text below owe its cleanliness to a collapsed
        # loop? Set where the collapse happens, read by the hallucination gate,
        # because by then the loop is gone and unrecoverable from the text.
        loop_residue = False
        # V9: drop bare-punctuation commits ('.', '!') that were reaching MT as
        # junk lines, and collapse phrase-level repetition loops that
        # _is_degenerate (single-word/spaceless only) does not catch.
        if final and text:
            if _is_content_empty(text):
                return self._decode_result(
                    "", detected, final, raw_text=decoder_text,
                    no_speech_prob=no_speech_prob, avg_logprob=avg_logprob,
                    dropped=True, reason="empty_content",
                )
            collapsed, loop_trimmed = _collapse_repeated_clauses(text)
            if loop_trimmed:
                text = collapsed
                # A mutation pass is why this is a plain flag and not the
                # "single surviving clause" test it started as: that test could
                # not be killed. `_is_blocklisted` is exact whole-phrase set
                # membership, so a survivor made of several clauses can never
                # be blocklisted and never reaches the override either way.
                # The narrower condition was unobservable, so it is not claimed.
                loop_residue = True
                if self.debug:
                    print(f"[stt] collapsed phrase loop -> {text!r}"
                          f"{' (single-clause residue)' if loop_residue else ''}")

            # WP-V4 (item 61e): run immediately after the clause collapse so
            # an unpunctuated period-1/2/3 word loop that survived it (or was
            # never punctuated to begin with -- the 이 담만 x30 family) is
            # collapsed too, sharing the SAME loop_residue flag so the
            # hallucination gate below keeps its loop-contamination signal
            # regardless of which collapse actually fired.
            periodic_words, periodic_trimmed = _collapse_periodic_words(text.split())
            if periodic_trimmed:
                text = " ".join(periodic_words)
                loop_residue = True
                if self.debug:
                    print(f"[stt] collapsed periodic word loop -> {text!r}")

        # Prompt echo: the decoder continued its own initial_prompt instead of
        # transcribing. Placed AFTER the loop collapse above so a looped echo is
        # normalized to one clause first (an echo repeated three times would
        # otherwise dilute its own ratio and slip through), and BEFORE the
        # degeneracy/hallucination gates because neither can see it: an echo is
        # fluent, non-repeating, domain-appropriate text that the model is very
        # confident about — it predicts its own context easily, so avg_logprob
        # looks healthy. Dropped rather than salvaged to committed_text, since
        # partial decodes carry the same prompt and can carry the same echo.
        suspected_echo = final and text and _is_prompt_echo(text, decode_prompt)
        if (
            suspected_echo
            and decode_lang == detected == "en"
            and audio_gate is not None
            and audio_gate.get("accepted") is True
            and not loop_residue
            and raw_text.casefold().rstrip(".!?") not in decode_prompt.casefold()
        ):
            # Glossary words alone can trigger the overlap test on genuine speech.
            # Require the same sentence from an independent prompt-free pass.
            try:
                # The initial trim can lose a quiet final consonant. Use the
                # complete captured buffer for independent corroboration.
                confirmation = self._transcribe(
                    untrimmed_audio.astype(np.float32, copy=False), initial_prompt=None, **decode_options,
                )
                confirmed_nsp, confirmed_alp = _segment_confidence(confirmation)
                confirmed_text = (confirmation.get("text") or "").strip()
                if (
                    confirmation.get("language") == detected
                    and _echo_confirmation_words(confirmed_text) == _echo_confirmation_words(raw_text)
                    and confirmed_nsp is not None
                    and 0 <= confirmed_nsp < FINAL_NO_SPEECH_THRESHOLD
                    and confirmed_alp is not None
                    and LOGPROB_THRESHOLD <= confirmed_alp <= 0
                ):
                    suspected_echo = False
            except Exception as exc:
                if self.debug:
                    print(f"[stt] prompt-free confirmation failed: {exc}")
        if suspected_echo:
            if self.debug:
                shared, ratio = _prompt_echo_stats(text, decode_prompt)
                print(f"[stt] dropped prompt echo: {text!r} "
                      f"({shared} chars, {ratio:.0%} of output)")
            return self._decode_result(
                "", detected, final, raw_text=decoder_text,
                no_speech_prob=no_speech_prob, avg_logprob=avg_logprob,
                dropped=True, reason="prompt_echo",
                loop_collapsed=loop_residue,
            )

        # WP-V4: "collapse and keep" is the default outcome of the periodic
        # collapse above -- a full drop stays reserved for the "nothing
        # meaningful survives" case, now including a POST-collapse residue
        # that is still overwhelmingly repetitive (ratio > 0.7) even though
        # it didn't match a clean p<=3 cycle (e.g. a longer or messier loop).
        if _is_degenerate(text) or _repetition_ratio(text.split()) > 0.7:
            # Whisper occasionally loops ("X X X X..."). On final, fall back to
            # the committed text (which already passed the streaming guard)
            # rather than dropping the whole utterance.
            fallback = self.committed_text if final else ""
            if fallback and not _is_degenerate(fallback):
                measurement_uncertain = (pressure_has_incompatible_unit(fallback)
                                         or bool(korean_unresolved_component_counts(fallback)))
                return self._decode_result(
                    "" if measurement_uncertain else fallback, detected, final, raw_text=decoder_text,
                    no_speech_prob=no_speech_prob, avg_logprob=avg_logprob,
                    dropped=measurement_uncertain,
                    reason="speech_measurement_uncertain" if measurement_uncertain else "degenerate_fallback_to_committed",
                    loop_collapsed=loop_residue,
                )
            return self._decode_result(
                "", detected, final, raw_text=decoder_text,
                no_speech_prob=no_speech_prob, avg_logprob=avg_logprob,
                dropped=True, reason="degenerate",
                loop_collapsed=loop_residue,
            )

        if final and text:
            if _is_prompt_fragment(text, decode_prompt, no_speech_prob, avg_logprob):
                drop = "prompt_echo"
            elif is_ko_session_english_fragment(
                text, detected, self.utterance_sec,
                primary_lang=self.primary_lang,
                lang_prior_ko=getattr(self, "_lang_prior_ko", 0.5),
                prior_updates=getattr(self, "_lang_prior_updates", 0),
            ):
                drop = "hallucination"
            else:
                drop = None
            if drop:
                return self._decode_result(
                    "", detected, final, raw_text=decoder_text,
                    no_speech_prob=no_speech_prob, avg_logprob=avg_logprob,
                    dropped=True, reason=drop, loop_collapsed=loop_residue,
                )

        if _is_hallucination(
            text,
            detected,
            _confidence_duration(audio),
            no_speech_prob,
            avg_logprob,
            audio_gate=audio_gate,
            loop_contaminated=loop_residue,
            ko_lid_prob=_ko_lid_prob(getattr(self, "_last_lid_evidence", None)),
        ):
            # Stock non-speech phantom ("Thank you.", "감사합니다"...) or a NOVEL
            # silence-hallucination rejected on confidence. Drop, don't translate.
            if self.debug:
                print(f"[stt] dropped hallucination: {text!r} ({detected})")
            return self._decode_result(
                "", detected, final, raw_text=decoder_text,
                no_speech_prob=no_speech_prob, avg_logprob=avg_logprob,
                dropped=True, reason="hallucination",
                loop_collapsed=loop_residue,
            )
        torque_comparison = _mandarin_torque_comparison(text) if final and detected == "zh" else None
        measurement_uncertain = (
            (torque_comparison is not None and torque_comparison[2] != "Nm")
            or (final and detected == "ko" and _korean_torque_unit_conflict(text))
            or (final and pressure_has_incompatible_unit(text))
        )
        if final and decode_lang == detected == "ko" and not measurement_uncertain:
            expected = _KOREAN_KILOPASCAL_NEAR_MISS.sub(r"\1킬로파스칼", text)
            if expected != text:
                measurement_uncertain = True
                try:
                    # Real captured samples stay identical. Silence padding
                    # gives a clipped unit ending another decoding alignment.
                    padded = np.pad(untrimmed_audio.astype(np.float32, copy=False),
                                    (SAMPLE_RATE // 5, 3 * SAMPLE_RATE // 20))
                    confirmation = self._transcribe(padded, initial_prompt=None, **decode_options)
                    confirmed = (confirmation.get("text") or "").strip()
                    if confirmation.get("language") == "ko" and confirmed.split() == expected.split():
                        text = confirmed
                        measurement_uncertain = False
                except Exception as exc:
                    if self.debug:
                        print(f"[stt] pressure unit confirmation failed: {exc}")
        if final and detected == "ko" and not measurement_uncertain:
            if decode_lang == "ko":
                text = self._confirm_korean_part_id(audio, text)
                text = self._confirm_korean_part_id_clause(
                    untrimmed_audio, text, result.get("segments"), decode_options,
                )
            unresolved_counts = korean_unresolved_component_counts(text)
            if unresolved_counts:
                measurement_uncertain = True
                if decode_lang == "ko" and len(unresolved_counts) == 1:
                    count = unresolved_counts[0]
                    prefix = text[:count.start()].rstrip()
                    confirmed_count = self._score_korean_component_count(audio, prefix)
                    if confirmed_count is not None:
                        text = f"{prefix} {confirmed_count}{text[count.end():]}"
                        measurement_uncertain = False
        if torque_comparison is not None and not measurement_uncertain and decode_lang == "zh" and decode_prompt:
            # The domain prompt helps ordinary terms. Confirm the exact
            # values of a torque contrast without those vocabulary priors.
            try:
                confirmation = self._transcribe(audio, initial_prompt=None, **decode_options)
                measurement_uncertain = (
                    confirmation.get("language") != "zh"
                    or _mandarin_torque_comparison(confirmation.get("text") or "") != torque_comparison
                )
            except Exception as exc:
                measurement_uncertain = True
                if self.debug:
                    print(f"[stt] torque contrast confirmation failed: {exc}")
        if measurement_uncertain:
            return self._decode_result(
                "", detected, final, raw_text=decoder_text,
                no_speech_prob=no_speech_prob, avg_logprob=avg_logprob,
                dropped=True, reason="speech_measurement_uncertain",
                loop_collapsed=loop_residue,
            )
        # Learn once from the accepted final language. A tentative hint or
        # rejected decode must not influence language selection on the next turn.
        if final and text and detected in ("ko", "en"):
            self._resolve_language(detected, final=True)
        self._last_text = text

        if self.debug:
            tag = "FINAL" if final else "part"
            print(f"[stt] {time.time() - t0:.2f}s | {self.utterance_sec:.1f}s | {detected} | {tag} | {len(text)} chars")

        return self._decode_result(
            text, detected, final, raw_text=decoder_text,
            no_speech_prob=no_speech_prob, avg_logprob=avg_logprob,
            dropped=False, reason="accepted",
            loop_collapsed=loop_residue,
        )

    def _confirm_korean_part_id(self, audio: np.ndarray, text: str) -> str:
        matches = list(_KOREAN_PART_ID_ORDINAL.finditer(text))
        score = getattr(getattr(self, "_backend", None), "score_korean_transcript_alternatives", None)
        if len(matches) != 1 or not callable(score):
            return text

        match = matches[0]
        start, end = match.span("id")
        letters, first, last = match["letters"], match["first"], match["last"]
        suffix = " ".join(text[end:].split(maxsplit=4)[:4])[:48]
        # Score both common ways Whisper writes an ID. Keep readings of
        # the original syllable and of the two audible digits as competitors.
        compact = [letters + first + str(digit) + last for digit in range(10)]
        spelled = [", ".join(candidate) for candidate in compact]
        competitors = [letters + first + last, ", ".join(letters + first + last)]
        original = [match["id"], f"{', '.join(letters)}, {first}이 {last}"]
        alternatives = [f" {code}{suffix}" for code in compact + spelled + competitors + original]
        try:
            scores = time_asr_phase("transcribe_ms", score, audio, text[:start].rstrip(), alternatives)
            if not scores or len(scores) != len(alternatives) or not all(map(math.isfinite, scores)):
                return text
        except Exception:
            return text

        digit_scores = [max(scores[digit], scores[digit + 10]) for digit in range(10)]
        best, runner_up = sorted(range(10), key=digit_scores.__getitem__, reverse=True)[:2]
        winner = digit_scores[best]
        if winner < -5.0 or winner - max(digit_scores[runner_up], *scores[20:22]) < 3.0:
            return text
        if winner - max(scores[22:]) < 1.0:
            return text
        return text[:start] + compact[best] + text[end:]

    def _confirm_korean_part_id_clause(self, audio: np.ndarray, text: str, segments, decode_options: dict) -> str:
        if not isinstance(segments, list) or len(segments) < 2:
            return text
        previous, last = segments[-2:]
        if not isinstance(previous, dict) or not isinstance(last, dict):
            return text
        clause = (last.get("text") or "").strip()
        match = _KOREAN_PART_ID_DAMAGED.match(clause)
        if not match or not text.endswith(clause) or len(_KOREAN_PART_ID_LABEL.findall(text)) != 1:
            return text
        before, after = previous.get("end"), last.get("start")
        if not (isinstance(before, (int, float)) and isinstance(after, (int, float))
                and 0 < before < after < len(audio) / SAMPLE_RATE):
            return text

        # Keep some audio before the clause timestamp, without carrying in the
        # previous sentence. The two timestamps bracket that separation.
        start = round((after - (after - before) / 8) * SAMPLE_RATE)
        try:
            confirmation = self._transcribe(audio[start:].astype(np.float32, copy=False),
                                            initial_prompt=None, **decode_options)
        except Exception as exc:
            if self.debug:
                print(f"[stt] part ID clause confirmation failed: {exc}")
            return text
        if confirmation.get("language") != "ko":
            return text
        confirmed = (confirmation.get("text") or "").strip()
        parts = extract_layer_a(confirmed).part_ids
        if len(parts) != 1:
            return text
        part = parts[0]
        prefix = re.sub(r"[, \t]", "", match["letters"]) + match["first"]
        if not re.fullmatch(re.escape(prefix) + r"[0-9]{2}", part.value):
            return text
        particle = confirmed[part.span.end:part.span.end + 1]
        if particle not in ("은", "는"):
            return text
        recovered = clause[:match.start("id")] + part.value + particle + clause[match.end():]
        normalized = confirmed[:part.span.start] + part.value + confirmed[part.span.end:]
        if normalized.split() != recovered.split():
            return text
        return text[:-len(clause)] + recovered

    def _score_korean_component_count(self, audio: np.ndarray, prefix: str) -> int | None:
        score = getattr(getattr(self, "_backend", None), "score_korean_component_counts", None)
        if not callable(score):
            return None
        try:
            candidates = time_asr_phase("transcribe_ms", score, audio, prefix)
            if not candidates or len(candidates) != 31 or not all(map(math.isfinite, candidates)):
                return None
        except Exception:
            return None
        best, next_best = sorted(range(len(candidates)), key=candidates.__getitem__, reverse=True)[:2]
        if 10 <= best <= 19 and candidates[best] >= -7.0 and candidates[best] - candidates[next_best] >= 3.0:
            return best
        return None

    def _sanitize_final_candidate(
        self,
        raw_candidate: str,
        decode_lang: str,
        audio: np.ndarray,
        result: dict,
        *,
        term_engine=None,
        compare_text: str | None = None,
    ) -> tuple[str, float | None, float | None] | None:
        """Shared safety ladder for a final-decode candidate that did not come
        from the primary decode() path (WP-L3, 2026-08-17 plan 02, item 9b —
        factored out of `resample_low_confidence` so `decode_with_forced_
        language` below applies the IDENTICAL rejections, not a second
        hand-maintained copy).

        Runs the same deterministic transforms/rejections `decode()` applies
        to an ordinary final: terminology normalization, unsupported-script
        and empty-content rejection, repeated-clause collapse, degeneracy/
        prompt-echo/hallucination rejection, and (if `compare_text` is given)
        a no-op guard so a "correction" identical to the text it would
        replace is never adopted. Returns (text, avg_logprob, no_speech_prob)
        on success, else None. Never raises."""
        candidate = (raw_candidate or "").strip()
        if not candidate:
            return None
        if term_engine is not None:
            try:
                candidate = term_engine.normalize_asr_text(candidate, decode_lang)
            except Exception:
                pass
            try:
                candidate = term_engine.apply_proper_noun_corrections(
                    candidate, decode_lang)
            except Exception:
                pass
        if (_contains_unsupported_script(candidate)
                or _is_content_empty(candidate)):
            return None
        candidate, _ = _collapse_repeated_clauses(candidate)
        if (not candidate or candidate == compare_text
                or _is_degenerate(candidate)
                or pressure_has_incompatible_unit(candidate)
                or (decode_lang == "ko" and korean_unresolved_component_counts(candidate))
                or _is_prompt_echo(candidate, self._prompt_for(decode_lang))):
            return None
        no_speech_prob, avg_logprob = _segment_confidence(result)
        if _is_prompt_fragment(
            candidate, self._prompt_for(decode_lang), no_speech_prob, avg_logprob,
        ):
            return None
        if _is_hallucination(
            candidate,
            decode_lang,
            _confidence_duration(audio),
            no_speech_prob,
            avg_logprob,
        ):
            return None
        return candidate, avg_logprob, no_speech_prob

    def resample_low_confidence(self, audio: np.ndarray, decode_lang: str, prev_text: str,
                                 prev_avg_logprob: float | None, prev_no_speech_prob: float | None,
                                 term_engine=None) -> str | None:
        """Idea 8 modified (2026-07-25): if `prev_*` indicates a low-confidence
        final, re-decode `audio` ONCE more at an alternate temperature and keep
        the new candidate only if it is (a) not degenerate and (b) scores
        strictly higher on glossary_coverage_score() than the original. Returns
        the improved text, or None (no correction — the original stands).

        A candidate passes the same deterministic safety transformations that
        matter for final text (terminology normalization, unsupported-script,
        prompt-echo, repetition and hallucination rejection) before it can be
        scored. Never raises: any failure returns None and leaves the original
        authoritative pair untouched."""
        if not is_low_confidence(prev_avg_logprob, prev_no_speech_prob):
            return None
        try:
            result = self._transcribe(
                audio.astype(np.float32, copy=False),
                path_or_hf_repo=self.model_repo,
                language=decode_lang,
                initial_prompt=self._prompt_for(decode_lang),
                # A single alternate sample — NOT whisper's own (0.0, 0.2, 0.4)
                # fallback ladder, which would make this call as slow as up to
                # 3 full decodes; that ladder is fine for the ALREADY-async
                # partial-tick path but wrong for something meant to stay cheap
                # even when it does run at GPU-idle.
                temperature=0.4,
                compression_ratio_threshold=FINAL_COMPRESSION_RATIO_THRESHOLD,
                logprob_threshold=LOGPROB_THRESHOLD,
                condition_on_previous_text=False,
                no_speech_threshold=FINAL_NO_SPEECH_THRESHOLD,
                word_timestamps=False,
            )
        except Exception as e:
            if self.debug:
                print(f"[stt] resample_low_confidence transcribe failed: {e}")
            return None
        sanitized = self._sanitize_final_candidate(
            result.get("text") or "", decode_lang, audio, result,
            term_engine=term_engine, compare_text=prev_text,
        )
        if sanitized is None:
            return None
        candidate, _avg_logprob, _no_speech_prob = sanitized
        prev_score = glossary_coverage_score(prev_text, term_engine)
        new_score = glossary_coverage_score(candidate, term_engine)
        if new_score > prev_score:
            return candidate
        return None

    def decode_with_forced_language(
        self, audio: np.ndarray, lang: str, term_engine=None,
    ) -> tuple[str, float | None, float | None] | None:
        """WP-L3 (2026-08-17 plan 02, item 9b): re-decode `audio` forcing
        `language=lang`, bypassing `_final_decode_language`'s own evidence-
        based choice entirely. The caller (main.py's revisable-tail check)
        has ALREADY decided -- from THIS session's acoustic/script evidence
        on a later utterance, never from text carry-over (C4; this method
        takes no `prev_text`/context argument at all) -- that `lang` is more
        likely correct than whatever language this held utterance was
        originally emitted under.

        Mirrors decode()'s own final-decode settings exactly: greedy
        temperature=0.0 (not resample_low_confidence's alternate 0.4 --
        this is a corrective RE-decode, not a diversity sample),
        condition_on_previous_text=False, and the same static per-language
        prompt (_prompt_for), then applies the identical candidate-safety
        ladder via `_sanitize_final_candidate`.

        Adoption additionally requires the candidate's own SCRIPT to confirm
        the forced language -- Hangul present for a "ko" correction, a
        confident multi-word Latin sentence for "en" -- the same script
        evidence decode() itself already trusts as decisive (Hangul-script
        override / Latin-sentence relabel). This is deliberately stricter
        than glossary-coverage scoring: a forced-language decode that still
        doesn't LOOK like that language is not a correction, it is the
        decoder complying with a hint it had no acoustic basis for, and
        adopting it would be exactly the text-carry-over failure mode C4
        forbids applied to audio instead of text. Returns (text,
        avg_logprob, no_speech_prob) on success, else None (fail-closed).
        Never raises."""
        lang = self._normalize_lang(lang)
        try:
            result = self._transcribe(
                audio.astype(np.float32, copy=False),
                path_or_hf_repo=self.model_repo,
                language=lang,
                initial_prompt=self._prompt_for(lang),
                temperature=0.0,
                compression_ratio_threshold=FINAL_COMPRESSION_RATIO_THRESHOLD,
                logprob_threshold=LOGPROB_THRESHOLD,
                condition_on_previous_text=False,
                no_speech_threshold=FINAL_NO_SPEECH_THRESHOLD,
                word_timestamps=False,
            )
        except Exception as e:
            if self.debug:
                print(f"[stt] decode_with_forced_language transcribe failed: {e}")
            return None
        sanitized = self._sanitize_final_candidate(
            result.get("text") or "", lang, audio, result, term_engine=term_engine,
        )
        if sanitized is None:
            return None
        candidate, avg_logprob, no_speech_prob = sanitized
        if lang == "ko" and not _contains_hangul(candidate):
            return None
        if lang == "en" and not _looks_latin_sentence(candidate):
            return None
        return candidate, avg_logprob, no_speech_prob

    def _decode_result(
        self,
        text: str,
        language: str,
        final: bool,
        raw_text: str | None = None,
        no_speech_prob: float | None = None,
        avg_logprob: float | None = None,
        dropped: bool = False,
        reason: str = "",
        decode_error: bool = False,
        loop_collapsed: bool = False,
    ) -> dict:
        """Build the decode return dict. Attaches a `diag` block (FINAL + debug
        only) so the caller can log one explanatory [stt] line; WS consumers read
        only text/language.

        `decode_error` (top-level, not just in `diag`) is True only when the
        underlying transcribe() call itself raised — i.e. a genuine decode
        failure, not a benign skip (audio gate / below-min-audio / normal
        empty result). It is always present (not debug-gated) so main.py's
        consecutive-error streak (STT self-healing surface) can see real
        transcription failures even when MALBIT_DEBUG is off.

        `avg_logprob`/`no_speech_prob` (2026-07-25) are ALSO always present
        (not debug-gated, unlike the rest of `diag`) for the same reason:
        idea 15's confidence-gated resample and idea 16's room-profile
        scoring both need real per-utterance confidence data from ordinary
        production sessions, not just sessions that happened to be recorded
        with MALBIT_DEBUG=1.

        `loop_collapsed` (WP-V4, 2026-08-17): True when either the clause- or
        the word-periodic collapse fired on THIS final (collapsed-and-kept or
        collapsed-then-still-dropped alike) -- final-only, like the two
        fields above, so main.py's telemetry line can measure the salvage
        rate without this ever reaching the durable drop journal (a
        collapsed-and-kept final is never a drop; asr_diagnostics.note_final
        keeps this field out of build_drop_record's schema on purpose).
        """
        out = {
            "text": text, "language": language, "decode_error": decode_error,
            "avg_logprob": avg_logprob, "no_speech_prob": no_speech_prob,
            # M-52: always expose the content-free final disposition. The
            # raw_text debug block below remains debug-only and is never passed
            # to the durable diagnostics writer.
            "dropped": bool(dropped),
            "drop_reason": reason if dropped else None,
        }
        if final:
            # Always expose exact decoder provenance to the in-process
            # durability layer, even when MALBIT_DEBUG=0.  The legacy
            # ``diag.raw_text`` surface remains debug-only and the live wire
            # payload still carries accepted ``text`` only.
            out["decoder_text"] = raw_text if raw_text is not None else ""
            out["asr_decision"] = reason or (
                "dropped" if dropped else "accepted"
            )
            out["lid_evidence"] = getattr(self, "_last_lid_evidence", None)
            out["third_language_gate"] = getattr(
                self, "_last_third_language_gate", None
            )
            out["loop_collapsed"] = bool(loop_collapsed)
            # WP-L3 (item 9b): "ko"/"en" only when the Hangul override /
            # Latin relabel above just flipped this utterance's language,
            # else None. The revisable-tail trigger in main.py (flag-gated,
            # default off) is the only consumer.
            out["script_override"] = getattr(self, "_last_script_override", None)
        if final and self.debug:
            out["diag"] = {
                "raw_text": raw_text if raw_text is not None else text,
                "no_speech_prob": no_speech_prob,
                "avg_logprob": avg_logprob,
                "dropped": dropped,
                "reason": reason,
                "utterance_sec": round(self.utterance_sec, 2),
            }
        return out


def _extract_words(result: dict) -> list[str]:
    """Flatten mlx-whisper word_timestamps output into an ordered list of word
    surfaces. Falls back to whitespace-splitting the text when word-level data
    is unavailable (so the committer still degrades gracefully)."""
    out = []
    for seg in result.get("segments") or []:
        if not isinstance(seg, dict):
            seg = getattr(seg, "__dict__", {})
        for w in seg.get("words") or []:
            if not isinstance(w, dict):
                w = getattr(w, "__dict__", {})
            surf = (w.get("word") or "").strip()
            if surf:
                out.append(surf)
    if not out:
        text = (result.get("text") or "").strip()
        if text:
            out = text.split()
    return out


def _term_words_from_engine(term_engine) -> set:
    """Collect multi-word protected/glossary terms as lowercased word-tuples so
    the committer can avoid splitting them. Single-word terms can't straddle a
    word boundary, so only multi-word terms matter here."""
    terms: set = set()
    if term_engine is None:
        return terms
    try:
        candidates = list(getattr(term_engine, "protected_terms", []) or [])
        for en, ko in (getattr(term_engine, "glossary", {}) or {}).items():
            candidates.append(en)
            candidates.append(ko)
        for t in candidates:
            toks = tuple(_norm_word(p) for p in str(t).split() if _norm_word(p))
            if len(toks) >= 2:
                terms.add(toks)
    except Exception:
        pass
    return terms


def _max_consecutive_repeat(words: list[str]) -> int:
    """Longest run of the SAME normalized word repeated back-to-back."""
    best = 0
    run = 0
    prev = None
    for w in words:
        nw = _norm_word(w)
        if not nw:
            continue
        if nw == prev:
            run += 1
        else:
            run = 1
            prev = nw
        best = max(best, run)
    return best


def _has_repeated_unit(text: str, min_repeats: int = 3) -> bool:
    """True when a SHORT spaceless token is just one unit repeated (e.g.
    "PPMPPMPPM" / "네네네네") — the no-space form of a repetition loop that the
    word-diversity check misses."""
    t = "".join(text.split())
    n = len(t)
    if n < 6:
        return False
    for unit in range(1, n // min_repeats + 1):
        if n % unit != 0:
            continue
        if t == t[:unit] * (n // unit) and (n // unit) >= min_repeats:
            return True
    return False


def _is_degenerate(text: str) -> bool:
    """Detect Whisper repetition loops (low token/char diversity).

    Catches both LONG loops (many low-diversity words/chars) and SHORT loops: a
    single token/word repeated >=3 times consecutively, or a tiny spaceless
    string that consists only of one repeated unit."""
    t = text.strip()
    words = t.split()
    if _max_consecutive_repeat(words) >= 3:
        return True
    if _has_repeated_unit(t, min_repeats=3):
        return True
    if len(words) >= 12 and len(set(words)) / len(words) < 0.35:
        return True
    if len(t) >= 48:
        seg = t[-60:]
        if len(set(seg)) / len(seg) < 0.20:
            return True
    return False


_KOREAN_TORQUE_PREFIX = re.compile(r"\b토크(?:\s*값)?(?:은|는|이|가|:)\s*(?:\d+,)?$")
_KOREAN_KILOPASCAL_NEAR_MISS = re.compile(r"(?<=\d)(\s*)킬로파스탈(?=\s|입니다|이다|[.?!,]|$)")
_KOREAN_PART_ID_LABEL = re.compile(r"품번|부품[ \t]*번호")
_KOREAN_PART_ID_ORDINAL = re.compile(
    rf"(?:{_KOREAN_PART_ID_LABEL.pattern})[ \t]*[:#]?[ \t]*"
    r"(?P<id>(?P<letters>[A-Z]{2,4})[ \t]+(?P<first>[0-9])위[ \t]+(?P<last>[0-9]))"
    r"(?=[은는을를와과](?:\s|[.!?]|$))"
)
_KOREAN_PART_ID_DAMAGED = re.compile(
    rf"(?:{_KOREAN_PART_ID_LABEL.pattern})[ \t]*[:#]?[ \t]*"
    r"(?P<id>(?P<letters>[A-Z]{2,4}|[A-Z](?:[ \t]*,[ \t]*[A-Z]){1,3})"
    r"[ \t]*,?[ \t]*(?P<first>[0-9])[이위][ \t]+[가-힣])[은는](?=[ \t])"
)


def _korean_torque_unit_conflict(text: str) -> bool:
    if "토크" not in text:
        return False
    from layer_a import extract_layer_a

    return any(
        quantity.unit in {"m", "mm", "cm", "km", "in", "ft", "mL", "L", "kPa", "MPa", "psi"}
        and _KOREAN_TORQUE_PREFIX.search(text[:quantity.span.start])
        and not text[quantity.span.end:].lstrip().startswith(("-", "·", "⋅", "/", "×", "*"))
        for quantity in extract_layer_a(text).quantities
    )


def _mandarin_torque_comparison(text: str) -> tuple[str, str, str] | None:
    if "不是" not in text or "米" not in text:
        return None
    from layer_a import extract_layer_a

    quantities = extract_layer_a(text).quantities
    if quantities:
        last = quantities[-1]
        if (last.unit == "m"
                and not text[last.span.end:].strip("。.!？? ")
                and re.search(r"谁的\s*牛米[，,\s]*(?:而)?不是\s*$", text[:last.span.start])):
            return "", last.value, "m"
    for torque, alternative in zip(quantities, quantities[1:]):
        if (
            torque.unit == "Nm" and alternative.unit in {"Nm", "m"}
            and re.fullmatch(r"[，,\s]*(?:而)?不是\s*", text[torque.span.end:alternative.span.start])
            and not text[alternative.span.end:].strip("。.!？? ")
        ):
            return torque.value, alternative.value, alternative.unit
    return None


def _normalize_phrase(text: str) -> str:
    """Lowercase + strip surrounding punctuation/whitespace for blocklist match.

    Note: strips only at the ENDS. `_normalize_utterance` below is the variant
    used for the strong-phantom exact match, which also ignores INTERNAL
    sentence punctuation.
    """
    t = text.strip().lower()
    t = t.strip(" \t\n\r.!?…\u3002\uff01\uff1f\"'`~-")
    return " ".join(t.split())


_SENTENCE_PUNCT_RE = re.compile("[.!?…。！？]+")


def _normalize_utterance(text: str) -> str:
    """`_normalize_phrase` plus INTERNAL sentence punctuation collapsed to a
    space. Used only for the _STRONG_PHANTOM exact-match test.

    2026-08-07 (review Phase 2): the reviewed batch shows these phantoms arrive
    as more than one sentence — the observed Spanish leak was
    "Muchas gracias. Chao.", which `_normalize_phrase` leaves as
    "muchas gracias. chao" because it only strips punctuation at the ENDS.
    Listing every punctuated spelling of every outro would be unmaintainable
    and would silently miss the next one, so the comparison ignores sentence
    punctuation instead. This is still a WHOLE-utterance exact match against a
    fixed list, so it cannot drop real content that merely CONTAINS a listed
    phrase; the duration-gated blocklist keeps using `_normalize_phrase`
    unchanged.
    """
    return " ".join(_SENTENCE_PUNCT_RE.sub(" ", _normalize_phrase(text)).split())


# Korean subscribe/like outro family ("구독도 시작했습니다", "구독 버튼 눌러 주세요"),
# matched as the WHOLE normalized utterance and nothing else, so a sentence that
# merely mentions a 구독 (subscription) contract is never touched. Two shapes:
#   * ask:   구독 [particle] [좋아요/알림 설정/버튼 ...] + 부탁/눌러 ...
#   * start: 시작했습니다 only with an additive particle (도/과/와/하고/이랑) or a
#            like/alert/button word, so bare "구독 시작했습니다" and the topic
#            form "구독은 시작했습니다" (a real subscription sentence) stay.
_KO_SUB_EXTRA = r"(?:좋아요|알림\s?설정|알림|버튼)(?:도|과|와|을|를)?"
_KO_SUBSCRIBE_ASK_RE = re.compile(
    r"구독(?:도|과|와|하고|이랑)?(?:\s*" + _KO_SUB_EXTRA + r")*\s*"
    r"(?:부탁\s?(?:드립니다|드려요|드릴게요|합니다|해요|해\s?주세요)"
    r"|눌러\s?(?:주세요|주시면\s?감사하겠습니다|주시기\s?바랍니다))"
)
_KO_SUBSCRIBE_START_RE = re.compile(
    r"구독(?:(?:도|과|와|하고|이랑)(?:\s*" + _KO_SUB_EXTRA + r")*"
    r"|(?:\s*" + _KO_SUB_EXTRA + r")+)\s*시작\s?(?:했습니다|했어요|합니다)"
)


def _is_strong_phantom(text: str) -> bool:
    """Whole-utterance broadcast phantom: the fixed list plus the anchored
    Korean subscribe family. Exact/anchored by construction, so real content
    that merely contains one of these words is never dropped."""
    norm = _normalize_phrase(text)
    utterance = _normalize_utterance(text)
    if norm in _STRONG_PHANTOM or utterance in _STRONG_PHANTOM:
        return True
    if "구독" not in utterance:
        return False
    flat = " ".join(utterance.replace(",", " ").split())
    return bool(
        _KO_SUBSCRIBE_ASK_RE.fullmatch(flat)
        or _KO_SUBSCRIBE_START_RE.fullmatch(flat)
    )


# V9 (Meeting Plan V2): guards for two real 2026-07-13 failure classes that the
# single-word / spaceless _is_degenerate check misses.
_CLAUSE_SPLIT_RE = re.compile("[^.?!…。！？]+[.?!…。！？]*")


def _is_content_empty(text: str) -> bool:
    """True for commits with no real linguistic content: bare punctuation like
    '.', '!', '…' that Whisper emits on silence and that were being committed
    and translated as junk lines (2026-07-13 morning utt_161 '.', utt_165 '!').
    Conservative: anything with a letter or Hangul is kept; a purely numeric
    fragment is kept once it exceeds 2 chars (so real references like '53,60'
    survive)."""
    content = "".join(ch for ch in text if ch.isalnum())
    if not content:
        return True
    if any(ch.isalpha() for ch in content):  # isalpha() is True for Hangul too
        return False
    return len(content) <= 2


# --- prompt echo -----------------------------------------------------------
# Whisper's `initial_prompt` is prepended as DECODER CONTEXT, and
# `condition_on_previous_text=False` does not stop the model from simply
# CONTINUING it when the audio carries little information. The result is that
# the prompt's own sentences come back as transcript — fabricated speech,
# attributed to a person, on a live HUD. That is a worse failure than the
# misheard term the prompt existed to fix, and it is what disqualified
# MALBIT_STT_KO_PROMPT (see terminology.get_korean_whisper_prompt()).
#
# Thresholds measured 2026-08-08 over the 200 human-reviewed clips via
# eval/replay_review_clips.py. Both axes are needed; neither separates alone:
#
#   RATIO alone fails on short utterances — "More increase." (14 chars) shares
#   just 7 characters with the 260-char English prompt in incidental 3-char
#   runs, and scores 0.50.
#   ABSOLUTE overlap alone fails on long real speech. A real engineering
#   sentence can genuinely share 27 characters with the prompt vocabulary,
#   MORE than either known Korean echo, because the prompt
#   deliberately lists words people actually say.
#
# Measured separation (accepted utterances, prompt on):
#   echoes         ratio 1.00 / 0.84 / 0.63   shared 36 / 26 / 22
#   real speech    ratio <= 0.50              shared <= 27 (at ratio 0.49)
# The gate sits between those bands with margin on both axes. At the shipped
# defaults (Korean prompt OFF, English prompt on) it fires ZERO times across
# 170 accepted utterances — it is a safety net, not a behavior change.
PROMPT_ECHO_RATIO = 0.55
PROMPT_ECHO_MIN_SHARED = 15
# Runs shorter than this are the coincidental overlap any two sentences in the
# same language share (조사, "니다", ", ") rather than reproduced prompt content.
PROMPT_ECHO_MIN_BLOCK = 3


def _echo_confirmation_words(text: str) -> list[str]:
    """Compare complete words, allowing a final period and pascal unit spelling."""
    text = text.removesuffix(".")
    for quantity in reversed(extract_layer_a(text).quantities):
        if quantity.unit in {"Pa", "kPa", "MPa"}:
            span = quantity.span
            text = text[:span.start] + f"{quantity.value} {quantity.unit}" + text[span.end:]
    return text.casefold().split()


def _prompt_echo_stats(text: str, prompt: str) -> tuple[int, float]:
    """(shared_chars, shared_fraction_of_text) between a decode and the
    initial_prompt it was given. Shared runs shorter than
    PROMPT_ECHO_MIN_BLOCK are ignored."""
    if not text or not prompt:
        return 0, 0.0
    sm = difflib.SequenceMatcher(None, text, prompt, autojunk=False)
    shared = sum(b.size for b in sm.get_matching_blocks()
                 if b.size >= PROMPT_ECHO_MIN_BLOCK)
    return shared, shared / len(text)


def _is_prompt_echo(text: str, prompt: str) -> bool:
    """True when a decode is substantially the initial_prompt handed back.

    Deliberately NOT Korean-specific: English decodes always carry
    `whisper_prompt`, so the same mechanism can fire there and nothing guarded
    it before. The prompt compared against is whichever one this decode
    actually received."""
    shared, ratio = _prompt_echo_stats(text, prompt)
    return ratio >= PROMPT_ECHO_RATIO and shared >= PROMPT_ECHO_MIN_SHARED


_NON_ALNUM_RE = re.compile(r"[^0-9a-z\uac00-\ud7a3]+")


def _squash(text: str) -> str:
    return " ".join(_NON_ALNUM_RE.sub(" ", (text or "").casefold()).split())


def _is_prompt_fragment(text: str, prompt: str | None, no_speech_prob, avg_logprob) -> bool:
    """A decode that is just a contiguous piece of the initial_prompt ("Cool."
    out of "coolant"). `_is_prompt_echo` needs >=15 shared chars, so a short
    prompt copy slipped through. A crisp, confident short decode is exempt (a
    real "Read." is inside "readings"); missing stats are not confidence."""
    norm = _squash(text)
    if not prompt or len(norm) < 4 or norm not in _squash(prompt):
        return False
    return not _is_confidently_real_short(no_speech_prob, avg_logprob)


# Korean-dominant session + a SHORT segment that decoded as English: the known
# Whisper phantoms ("Thank you.") and truncated fragments ending on a function
# word ("the key to the") are an LID flip on Korean audio. The confident-short
# exemption does not apply: an LID flip decodes confidently too.
KO_SESSION_PRIOR = 0.7
KO_SESSION_MIN_FINALS = 2
KO_SESSION_FRAGMENT_MAX_SEC = 2.5
_KO_SESSION_EN_PHANTOMS = frozenset({
    "you", "bye", "bye bye", "thank you", "thank you very much",
    "thank you so much", "thanks",
})
_DANGLING_WORDS = frozenset({
    "the", "a", "an", "to", "of", "and", "in", "on", "for", "with", "that",
    "is", "at", "by",
})


def is_korean_dominant_session(primary_lang, lang_prior_ko, prior_updates) -> bool:
    return primary_lang == "ko" or (
        prior_updates >= KO_SESSION_MIN_FINALS and lang_prior_ko >= KO_SESSION_PRIOR
    )


def is_ko_session_english_fragment(
    text: str, language: str, utterance_sec: float, *,
    primary_lang, lang_prior_ko, prior_updates,
) -> bool:
    if language != "en" or utterance_sec >= KO_SESSION_FRAGMENT_MAX_SEC:
        return False
    if not is_korean_dominant_session(primary_lang, lang_prior_ko, prior_updates):
        return False
    words = _squash(text).split()
    if not words:
        return False
    return " ".join(words) in _KO_SESSION_EN_PHANTOMS or (
        len(words) <= 4 and words[-1] in _DANGLING_WORDS
    )


def _collapse_repeated_clauses(text: str):
    """Collapse Whisper PHRASE loops that _is_degenerate (single-word / spaceless)
    misses: the same clause repeated >=3 times within one utterance (2026-07-13
    morning utt_209 tail: the same short clause committed three-plus times).
    Order-preserving: keeps the FIRST occurrence of each looped clause and drops
    the later exact repeats, but ONLY when some clause repeats >=3 times (a loop
    signature) so a legitimate 'Yes. Yes.' emphasis (<=2 repeats) is never
    touched. Returns (text, trimmed)."""
    clauses = _CLAUSE_SPLIT_RE.findall(text)
    if len(clauses) < 3:
        return text, False
    norms = [_normalize_phrase(c) for c in clauses]
    counts: dict[str, int] = {}
    for n in norms:
        if len(n) >= 3:
            counts[n] = counts.get(n, 0) + 1
    if not counts or max(counts.values()) < 3:
        return text, False
    seen: set[str] = set()
    kept = []
    for clause, n in zip(clauses, norms):
        if len(n) >= 3 and counts.get(n, 0) >= 3:
            if n in seen:
                continue
            seen.add(n)
        kept.append(clause)
    out = "".join(kept).strip()
    return (out, True) if out != text.strip() else (text, False)


# --- WP-V4 (plan 03, item 61e): period-1/2/3 word-loop collapse ----------
# `_is_degenerate` (single-word/spaceless) and `_collapse_repeated_clauses`
# (punctuation-delimited) miss unpunctuated period-2/3 word loops -- the
# "이 담만 이 담만 이 담만 ..." x30 family, self-documented as a gap above
# (both helpers predate this). A confident repetition loop (avg_logprob as
# good as -0.07, well inside LOGPROB_THRESHOLD) is not catchable by any
# confidence gate -- WhisperX ships those gates and never reads them. The
# working fix is text-domain: NeMo's default-on period-1/2/3 token-loop
# detector and Meetily's repetition-ratio filter, both mechanism references
# only (never executed, `sample code/` is untrusted reference data).


def _collapse_periodic_words(words: list[str]) -> tuple[list[str], bool]:
    """Collapse a maximal run of >=3 identical consecutive cycles of a
    p-word unit, p in {1, 2, 3} (NeMo's exact periodicities), to a single
    cycle. Word-domain (not Whisper-token), because Malbit's post-decode
    surface is text -- the same reason Meetily implements its filter in
    text. Order-preserving, leftmost-first, larger periods preferred at each
    position (a genuine period-3 cycle must not be mistaken for 3 unrelated
    period-1 coincidences). O(n*p) with p<=3, trivial cost on an
    utterance-length word list. Returns (words, trimmed)."""
    n = len(words)
    if n < 3:
        return words, False
    norm = [_norm_word(w) for w in words]
    out: list[str] = []
    i = 0
    trimmed = False
    while i < n:
        collapsed_here = False
        for p in (3, 2, 1):
            if i + p > n:
                continue
            unit = norm[i:i + p]
            if not all(unit):  # a unit must be real word tokens, not punct-only
                continue
            cycles = 1
            j = i + p
            while j + p <= n and norm[j:j + p] == unit:
                cycles += 1
                j += p
            if cycles >= 3:
                out.extend(words[i:i + p])
                i = j
                trimmed = True
                collapsed_here = True
                break
        if not collapsed_here:
            out.append(words[i])
            i += 1
    return out, trimmed


def _repetition_ratio(words: list[str]) -> float:
    """Meetily's repetition-ratio formula: sum(count-1)/total over normalized
    word tokens -- equivalently 1 - unique/total. Used as the backstop for
    "nothing meaningful survives" AFTER collapse (ratio > 0.7): mathematically
    a strict subset of `_is_degenerate`'s own len>=12 diversity<0.35 check for
    long texts (0.7 ratio == diversity 0.3 < 0.35), so it only ever adds new
    detection power on SHORT texts (<12 words) with extreme, non-cyclic
    repetition that neither `_is_degenerate` nor the collapse above already
    caught."""
    norm = [w for w in (_norm_word(x) for x in words) if w]
    if not norm:
        return 0.0
    counts: dict[str, int] = {}
    for w in norm:
        counts[w] = counts.get(w, 0) + 1
    repeated = sum(c - 1 for c in counts.values())
    return repeated / len(norm)


def finite_confidence(value: float | None) -> float | None:
    """Represent unavailable decoder scores as missing telemetry."""
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def _segment_confidence(result: dict):
    """Extract (max no_speech_prob, mean avg_logprob) from a transcribe result.

    Returns (None, None) when mlx-whisper does not expose per-segment stats.
    """
    segments = result.get("segments") or []
    no_speech = None
    logprobs = []
    for seg in segments:
        if not isinstance(seg, dict):
            seg = getattr(seg, "__dict__", {})
        nsp = finite_confidence(seg.get("no_speech_prob"))
        if nsp is not None:
            no_speech = nsp if no_speech is None else max(no_speech, nsp)
        alp = finite_confidence(seg.get("avg_logprob"))
        if alp is not None:
            logprobs.append(alp)
    avg_logprob = sum(logprobs) / len(logprobs) if logprobs else None
    return no_speech, avg_logprob


def _is_blocklisted(norm: str, language: str) -> bool:
    """True when the normalized phrase is a known Whisper non-speech phantom."""
    return norm in _HALLUCINATION_ANY or norm in _HALLUCINATION_PHRASES.get(language, set())


def _is_confidently_real_short(no_speech_prob, avg_logprob) -> bool:
    """A short clip that Whisper decoded with HIGH confidence is almost certainly
    a genuine short utterance ("Okay.", "Yes.", "네.") — low no_speech_prob AND a
    healthy avg_logprob. Such clips are exempt from the novel-text confidence
    drop so we never silence a real one-word answer.

    Conservative: if a stat is missing we do NOT claim confidence from it.
    """
    if no_speech_prob is not None and no_speech_prob > CONFIDENT_NO_SPEECH_MAX:
        return False
    if avg_logprob is not None and avg_logprob < CONFIDENT_LOGPROB_MIN:
        return False
    # Require at least one POSITIVE confidence signal; all-missing stats are not
    # evidence of confidence (fall through to the normal gates instead).
    return (no_speech_prob is not None) or (avg_logprob is not None)


def _ko_lid_prob(evidence) -> float | None:
    """ko probability when the clip's top LID language is Korean, else None."""
    if not isinstance(evidence, dict) or evidence.get("top_language") != "ko":
        return None
    try:
        return float(evidence.get("ko_probability"))
    except (TypeError, ValueError):
        return None


def _confidence_duration(audio: np.ndarray) -> float:
    """Exclude digital padding from confidence checks without altering decoder input."""
    if len(audio) < SHORT_UTTERANCE_SEC * SAMPLE_RATE or (audio[0] and audio[-1]):
        return len(audio) / SAMPLE_RATE
    active = audio != 0
    if not active.any():
        return 0.0
    return (len(audio) - int(active.argmax()) - int(active[::-1].argmax())) / SAMPLE_RATE


def _is_hallucination(
    text: str,
    language: str,
    utterance_sec: float,
    no_speech_prob: float | None = None,
    avg_logprob: float | None = None,
    audio_gate: dict | None = None,
    loop_contaminated: bool = False,
    ko_lid_prob: float | None = None,
) -> bool:
    """True when Whisper output lacks enough audio/CONFIDENCE support.

    `ko_lid_prob`: Korean language-ID probability for this clip. A low-logprob
    Hangul line with confident ko LID and no no-speech evidence is real speech
    on noisy audio, so A3/A4 keep it (it surfaces as `unclear`, not dropped).

    Design (deep-research root cause): Whisper's own no_speech suppression is
    bypassed when avg_logprob is high, so a fluent NOVEL hallucination survives
    on near-silence even though it is NOT on any blocklist. We therefore reject
    primarily on CONFIDENCE (no_speech_prob / avg_logprob) + the pre-decode
    voiced-energy gate, and treat the blocklist as a secondary, stricter layer.

    Two layers, evaluated in order:
      (A) Confidence layer — applies to ANY text (novel or blocklisted). Catches
          silence-hallucinations the blocklist cannot. Carefully exempts short
          clips that Whisper decoded with high confidence (real one-word turns).
      (B) Blocklist layer — known stock phantoms, dropped on a short OR
          low-confidence utterance.
    """
    norm = _normalize_phrase(text)
    if not norm:
        return False

    # Strong phantom: an exact full-utterance broadcast/outro phrase. Drop it
    # regardless of duration/confidence (these survive the duration-gated
    # blocklist on long, confident mic buffers). Exact-match => no real content
    # is ever dropped collaterally. Compared with _normalize_utterance so a
    # two-sentence phantom ("Muchas gracias. Chao.") matches its listed form.
    if _is_strong_phantom(text):
        return True

    voiced_ratio = float(audio_gate.get("voiced_ratio") or 0.0) if audio_gate else None
    rms = float(audio_gate.get("rms") or 0.0) if audio_gate else None
    is_long = utterance_sec >= SHORT_UTTERANCE_SEC
    confident_short = _is_confidently_real_short(no_speech_prob, avg_logprob)
    ko_rescue = (
        ko_lid_prob is not None
        and ko_lid_prob >= KO_LID_RESCUE_MIN
        and _contains_hangul(text)
        and (no_speech_prob is None or no_speech_prob < NO_SPEECH_GATE)
        and not _is_blocklisted(norm, language)
        and not _is_degenerate(text)
    )

    # --- (A) CONFIDENCE LAYER (blocklist-independent) ---
    # A1: Whisper is itself near-certain this is non-speech. This is the case the
    # blocklist misses, because a NOVEL fluent phrase can ride out on a high
    # avg_logprob. Reject regardless of avg_logprob unless the clip is long
    # (sustained speech is unlikely to be a phantom) or a confident short turn.
    if (
        no_speech_prob is not None
        and no_speech_prob >= NO_SPEECH_STRONG
        and not is_long
        and not confident_short
    ):
        return True

    # A2: Moderate no-speech evidence corroborated by weak audio support.
    if (
        no_speech_prob is not None
        and no_speech_prob > NO_SPEECH_GATE
        and voiced_ratio is not None
        and (voiced_ratio < 0.35 or (rms is not None and rms < 0.0045))
        and not confident_short
    ):
        return True

    # A3: The decode itself is unsure (very low mean logprob) on a short clip or
    # one with weak voiced support — a classic silence/noise completion.
    if (
        avg_logprob is not None
        and avg_logprob < LOGPROB_GATE
        and (not is_long or (voiced_ratio is not None and voiced_ratio < 0.35))
        and not ko_rescue
    ):
        return True

    # A4: Pre-decode voiced-energy gate says the audio was barely voiced; any
    # short text over it is more likely a Whisper completion than real speech.
    if (
        audio_gate is not None
        and not is_long
        and (voiced_ratio < 0.20 or (rms is not None and rms < 0.0032))
        and not confident_short
        and not (ko_rescue and is_unclear_asr(avg_logprob, no_speech_prob))
    ):
        return True

    # A5: a Korean-tagged segment decoded as pure ASCII English with low
    # confidence is almost certainly an LID flip — Korean audio read as English
    # when only a short, mic-degraded fragment reached the decoder. Exempt
    # high-confidence English-term code-switching (a Korean speaker listing
    # technical terms in English can decode with a healthy avg_logprob).
    if (
        language == "ko"
        and not _contains_hangul(text)
        and avg_logprob is not None
        and avg_logprob < LOGPROB_GATE_NO_HANGUL_KO
    ):
        return True

    # --- (B) BLOCKLIST LAYER (known stock phantoms) ---
    if not _is_blocklisted(norm, language):
        return False
    # 2026-08-07: a blocklisted phrase that is all that SURVIVED a repetition
    # loop is a phantom no matter how confident the decode looked.
    #
    # `_collapse_repeated_clauses` exists to salvage a looped utterance, and it
    # works — but it also launders the evidence. Once "Thank you." x5 has been
    # trimmed to "Thank you.", the two signals this layer relies on are both
    # useless: the clip is long (so `is_long` exempts it from the short-phrase
    # rule) and the decode is confident (a loop is trivially easy to predict,
    # so avg_logprob looks healthy). Measured on a real reviewed clip,
    # 2026-07-15_18-34-38/utt_283: 5.50s, no_speech_prob 2.4e-10, avg_logprob
    # -0.723 against a -1.0 gate — every gate cleared, and the audio is
    # actually Spanish "Muchas gracias. Chao."
    #
    # The loop itself is the missing evidence, so it is spent here rather than
    # thrown away. Deliberately scoped to the BLOCKLIST: a looped phrase that
    # is not a known phantom is still kept, because the collapse frequently
    # recovers real speech — the sibling clip 2026-07-17_20-53-45/utt_241
    # loops "I'm going to press the button." x5, and that is genuinely what the
    # speaker said. Dropping every single-clause survivor would have deleted it.
    #
    # Known cost, accepted: a real triple backchannel ("Yes. Yes. Yes.")
    # collapses to a blocklisted "Yes." and is now dropped. That loses a
    # backchannel carrying no meeting content, which is the cheaper of the two
    # errors — the other one puts caption artifacts into the transcript, the
    # minutes, and the training corpus.
    if loop_contaminated:
        return True
    # A short blocklisted phrase is almost always a phantom — UNLESS Whisper
    # decoded it with high confidence (a real "Okay." / "네." answer). Absent any
    # stats we stay conservative and drop it (the historical contract).
    if not is_long:
        return not confident_short
    # Long + blocklisted: only drop on an explicit low-confidence signal.
    if no_speech_prob is not None and no_speech_prob > NO_SPEECH_GATE:
        return True
    if avg_logprob is not None and avg_logprob < LOGPROB_GATE:
        return True
    return False


def text_changed(prev: str, curr: str, threshold: float = 0.85) -> bool:
    """Language-agnostic change detector (handles Korean, which has no word spaces).

    Returns True when curr differs meaningfully from prev, using a normalized
    character-level similarity. Used to avoid re-emitting identical hypotheses.
    """
    a = "".join(prev.split())
    b = "".join(curr.split())
    if a == b:
        return False
    if not a or not b:
        return True
    sim = _char_similarity(a, b)
    return sim < threshold


def _char_similarity(a: str, b: str) -> float:
    """1 - normalized Levenshtein distance (CER-style)."""
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 1.0
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    dist = prev[lb]
    return 1.0 - dist / max(la, lb)
