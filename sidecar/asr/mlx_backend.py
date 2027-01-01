from __future__ import annotations

import contextlib
import contextvars
import hashlib
import sys
import threading
from functools import lru_cache
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np

from .backend import (
    LanguageEvidence,
    MLX_WHISPER_CAPABILITIES,
    language_evidence_from_probabilities,
    time_asr_phase,
)
from model_access_policy import refuse_real_model


class _EncoderFeatureHandoff:
    """One-shot hand-off of a Whisper ENCODER result from the language-ID pass
    to the decode that immediately follows it (R-11, QA audit 2026-08-08 N-7).

    THE PROBLEM. `_final_decode_language` -> `_detect_language_constrained` ->
    `language_probs` ran the FULL 30-second encoder purely to read the language
    token distribution, then threw the encoder output away. `StreamingSTT.decode`
    then called `mlx_whisper.transcribe` on the SAME audio, which recomputed the
    identical mel and re-ran the identical encoder. Two encoder passes per
    utterance, ~650-850 ms of the second one pure waste, on 100% of utterances —
    and the two documented cheap exits that were supposed to skip the LID are
    unreachable under the shipped draft policy (see main.py's PARTIAL_TIER_ACTIVE),
    so the waste is paid every single time.

    WHY A HAND-OFF AND NOT A PARAMETER. `mlx_whisper.transcribe` computes the
    mel from raw audio itself and exposes no way to pass precomputed features.
    But two layers below it, both `mlx_whisper.decoding.detect_language` and
    `DecodingTask._get_audio_features` already skip the encoder when handed
    something already shaped `(n_audio_ctx, n_audio_state)` — the reuse path
    exists inside the library, there is just no way to reach it from the top.
    So the LID pass publishes its features here, and `MlxWhisperBackend.transcribe`
    installs `_get_audio_features` interception for the duration of exactly one
    call to collect them.

    WHY IT CANNOT SILENTLY RETURN THE WRONG AUDIO'S FEATURES. The key is a
    content hash of the exact mel array the encoder consumed. A miss falls
    through to the real encoder; a hit means the input is bit-identical, so the
    cached output is precisely what the encoder would have recomputed. The entry
    is consumed on the first `transcribe` after it is stored and dropped
    otherwise, so a skipped/failed decode cannot leave it lying around for a
    later utterance.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._key: bytes | None = None
        self._model: Any = None
        self._features: Any = None

    def publish(self, model: Any, key: bytes, features: Any) -> None:
        with self._lock:
            self._model, self._key, self._features = model, key, features

    def take(self):
        """Remove and return the model-bound features, or None."""
        with self._lock:
            if self._key is None:
                return None
            entry = (self._model, self._key, self._features)
            self._model, self._key, self._features = None, None, None
            return entry

    def clear(self) -> None:
        with self._lock:
            self._model, self._key, self._features = None, None, None


_HANDOFF = _EncoderFeatureHandoff()
_FINAL_DECODE_FEATURES = contextvars.ContextVar("mlx_final_decode_features", default=None)
# Serializes the `_get_audio_features` patch/restore below. mlx decodes are
# already serialized by main.py's `stt_gpu_lock`; this only guarantees the
# class attribute is never restored by one caller while another is using it.
_PATCH_LOCK = threading.RLock()


@contextlib.contextmanager
def _attention_frontier_decode(*, content_frames: int, frontier_frames: int):
    """Temporarily add an AlignAtt stop rule to MLX Whisper's greedy decode.

    This is deliberately a narrow runtime adapter rather than a fork of
    mlx-whisper.  The model already returns every decoder layer's cross-QK
    tensor; upstream ``Inference.logits`` discards it.  We retain that tensor,
    average the model's own alignment heads, and withhold the candidate token
    when its strongest attended audio frame enters the configured frontier.

    The patch is serialized and restored in ``finally``.  A library-shape
    mismatch raises before decoding rather than silently claiming AlignAtt.
    """
    import mlx.core as mx
    from mlx_whisper.decoding import DecodingTask, Inference

    original_logits = Inference.logits
    original_loop = DecodingTask._main_loop
    state = {
        "frontier_withheld": False,
        "last_attended_frame": None,
        "content_frames": int(content_frames),
    }

    def _logits(inference_self, tokens, audio_features):
        logits, inference_self.kv_cache, cross_qk = inference_self.model.decoder(
            tokens, audio_features, kv_cache=inference_self.kv_cache
        )
        inference_self._malbit_cross_qk = cross_qk
        return logits.astype(mx.float32)

    def _attended_frame(task_self):
        cross_qk = getattr(task_self.inference, "_malbit_cross_qk", None)
        heads = getattr(task_self.model, "alignment_heads", None)
        if not cross_qk or heads is None:
            return None
        selected = []
        for layer, head in heads.tolist():
            qk = cross_qk[int(layer)]
            if qk is None:
                continue
            selected.append(mx.softmax(
                qk[0, int(head), -1, :content_frames],
                axis=-1,
                precise=True,
            ))
        if not selected:
            return None
        mean_attention = mx.mean(mx.stack(selected), axis=0)
        return int(mx.argmax(mean_attention).item())

    def _main_loop(task_self, audio_features, tokens):
        n_batch = tokens.shape[0]
        sum_logprobs = mx.zeros(n_batch)

        def _step(inputs, current_tokens, current_logprobs):
            pre_logits = task_self.inference.logits(inputs, audio_features)
            logits = pre_logits[:, -1]
            for logit_filter in task_self.logit_filters:
                logits = logit_filter.apply(logits, current_tokens)
            next_tokens, completed, next_logprobs = task_self.decoder.update(
                current_tokens, logits, current_logprobs
            )
            return next_tokens, completed, next_logprobs, pre_logits

        tokens, completed, sum_logprobs, pre_logits = _step(
            tokens, tokens, sum_logprobs
        )
        if task_self.tokenizer.no_speech is not None:
            probs_at_sot = mx.softmax(pre_logits[:, task_self.sot_index], axis=-1)
            no_speech_probs = probs_at_sot[:, task_self.tokenizer.no_speech]
        else:
            no_speech_probs = mx.full(n_batch, mx.nan)
        mx.async_eval(completed, tokens, sum_logprobs, no_speech_probs)

        attended = _attended_frame(task_self)
        if not bool(completed) and attended is not None:
            state["last_attended_frame"] = attended
            if content_frames - attended <= frontier_frames:
                tokens = tokens[:, :-1]
                state["frontier_withheld"] = True
                return tokens, sum_logprobs, no_speech_probs

        for _ in range(1, task_self.sample_len):
            inputs = tokens[:, -1:]
            if tokens.shape[-1] > task_self.n_ctx:
                break
            next_tokens, next_completed, next_logprobs, _ = _step(
                inputs, tokens, sum_logprobs
            )
            mx.async_eval(next_completed, next_tokens, next_logprobs)
            if bool(completed):
                break
            attended = _attended_frame(task_self)
            if not bool(next_completed) and attended is not None:
                state["last_attended_frame"] = attended
                if content_frames - attended <= frontier_frames:
                    tokens = next_tokens[:, :-1]
                    sum_logprobs = next_logprobs
                    state["frontier_withheld"] = True
                    break
            tokens = next_tokens
            completed = next_completed
            sum_logprobs = next_logprobs
        return tokens, sum_logprobs, no_speech_probs

    with _PATCH_LOCK:
        if not hasattr(Inference, "logits") or not hasattr(DecodingTask, "_main_loop"):
            raise RuntimeError("mlx-whisper decoding API does not expose AlignAtt seam")
        Inference.logits = _logits
        DecodingTask._main_loop = _main_loop
        try:
            yield state
        finally:
            Inference.logits = original_logits
            DecodingTask._main_loop = original_loop


def _fingerprint(mel) -> bytes | None:
    """Content hash of a mel array. ~0.3 ms for the 1500x128 fp16 window this
    is used on — four orders of magnitude cheaper than the encoder pass it
    avoids. Returns None if the array cannot be materialised, which degrades to
    "no reuse" rather than to a wrong answer."""
    try:
        arr = np.array(mel, copy=False)
    except Exception:
        return None
    digest = hashlib.blake2b(arr.tobytes(), digest_size=16)
    digest.update(str(arr.shape).encode())
    digest.update(str(arr.dtype).encode())
    return digest.digest()


def _decode_mel_segment(model, audio: np.ndarray, dtype):
    """The EXACT array `mlx_whisper.transcribe` will hand its encoder for a
    single-window (<=30 s) utterance.

    Reproduced here rather than approximated, because the whole reuse scheme
    rests on the two inputs being bit-identical:
        mel = log_mel_spectrogram(audio, padding=N_SAMPLES)
        segment = pad_or_trim(mel[0 : content_frames], N_FRAMES).astype(dtype)
    (transcribe.py, the `while seek < seek_clip_end` loop, with seek=0.)

    R-12 note: the previous LID built its mel differently — `pad_or_trim(mel,
    N_FRAMES)` over the SILENCE-padded spectrogram — so a short utterance was
    presented to the language head as speech followed by ~27 s of *room-tone
    mel*, which is what the audit means by the LID mel being padded to 30 s.
    Whisper's language head is strongly English-biased on silence, and the
    decoder never sees that tail (it gets literal mel zeros). Aligning the two
    removes an input the decoder does not share and is a precondition for reuse.
    """
    from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim

    mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels, padding=N_SAMPLES)
    content_frames = mel.shape[-2] - N_FRAMES
    segment_size = max(1, min(N_FRAMES, content_frames))
    segment = mel[0:segment_size]
    return pad_or_trim(segment, N_FRAMES, axis=-2).astype(dtype)


@contextlib.contextmanager
def _reuse_log_mel(target_audio: np.ndarray):
    """Share the full spectrogram across the two calls under the patch lock."""
    audio_module = sys.modules.get("mlx_whisper.audio")
    transcribe_module = sys.modules.get("mlx_whisper.transcribe")
    original = getattr(audio_module, "log_mel_spectrogram", None)
    if original is None or getattr(transcribe_module, "log_mel_spectrogram", None) is not original:
        yield
        return

    owner = threading.get_ident()
    cached_args = None
    cached_mel = None

    def log_mel(audio, n_mels=80, padding=0):
        nonlocal cached_args, cached_mel
        if audio is target_audio and threading.get_ident() == owner:
            args = n_mels, padding
            if cached_args is None:
                cached_mel = original(audio, n_mels=n_mels, padding=padding)
                cached_args = args
            if args == cached_args:
                return cached_mel
        return original(audio, n_mels=n_mels, padding=padding)

    audio_module.log_mel_spectrogram = transcribe_module.log_mel_spectrogram = log_mel
    try:
        yield
    finally:
        audio_module.log_mel_spectrogram = transcribe_module.log_mel_spectrogram = original


@contextlib.contextmanager
def _fused_audio_attention(encoder):
    """Use fused self-attention where Whisper discards the attention matrix."""
    try:
        import mlx.core as mx
        from mlx_whisper.whisper import AudioEncoder
    except ImportError:
        yield
        return
    dot_product = getattr(getattr(mx, "fast", None), "scaled_dot_product_attention", None)
    if type(encoder) is not AudioEncoder or not callable(dot_product):
        yield
        return

    def fused(attention, q, k, v, mask=None):
        batch, steps, width = q.shape
        depth = width // attention.n_head
        shape = (batch, steps, attention.n_head, depth)
        # Keep the vendor's separate scaling and rounding of Q and K.
        scale = depth ** -0.25
        q = q.reshape(shape).transpose(0, 2, 1, 3) * scale
        k = k.reshape(shape).transpose(0, 2, 1, 3) * scale
        v = v.reshape(shape).transpose(0, 2, 1, 3)
        combined = dot_product(q, k, v, scale=1.0, mask=mask)
        return combined.transpose(0, 2, 1, 3).reshape(batch, steps, width), None

    with _PATCH_LOCK:
        originals = []
        try:
            for block in encoder.blocks:
                attention = block.attn
                originals.append((attention, vars(attention).get("qkv_attention")))
                attention.qkv_attention = MethodType(fused, attention)
            yield
        finally:
            for attention, original in originals:
                if original is None:
                    del attention.qkv_attention
                else:
                    attention.qkv_attention = original


def _language_distribution(
    model_repo: str, audio: np.ndarray
) -> dict[str, object] | None:
    """Raw full language-token distribution from mlx-whisper.

    2026-08-06 audit (P-2): this is the MECHANISM half of the constrained LID
    and it lived inside stt.py, which is what made the whole constrained-{ko,en}
    tiebreak mlx-only — every other backend was routed past it. It belongs
    here, behind the backend seam, so stt.py holds only the (backend-agnostic)
    POLICY. Kept as a module function, not just a method, so the in-process
    mlx path can reach it even when no backend object was constructed.

    Returns None when direct logit access is unavailable (mlx not importable,
    model won't load); the caller then falls back to a coarser mechanism rather
    than to invented numbers. An English-only model reports a certain "en" —
    it genuinely cannot be Korean — which the shared policy resolves to "en"
    under any prior.

    R-11: the encoder forward pass this performs is now PUBLISHED for the
    decode that follows (see `_EncoderFeatureHandoff`) instead of discarded.
    """
    try:
        import mlx_whisper
        import mlx.core as mx
        from mlx_whisper.decoding import detect_language
        from mlx_whisper.transcribe import ModelHolder
    except Exception:
        return None
    refuse_real_model(
        "MLX Whisper", model_repo,
        real=bool(getattr(mlx_whisper, "__file__", None)),
    )
    dtype = mx.float16
    model = ModelHolder.get_model(model_repo, dtype)
    if not getattr(model, "is_multilingual", True):
        return {"en": 1.0}
    mel_segment = _decode_mel_segment(model, audio, dtype)
    # `decoding.decode()` adds the batch axis before the encoder sees the mel
    # (`if single := mel.ndim == 2: mel = mel[None]`), so the array whose
    # features we cache has to carry it too or the fingerprint can never match.
    batched = mel_segment[None]
    with _fused_audio_attention(model.encoder):
        features = model.encoder(batched)
    key = _fingerprint(batched)
    if key is not None:
        _HANDOFF.publish(model, key, features)
    # Already-encoded features: detect_language's own shape check skips the
    # encoder rather than running a third pass.
    _, probs = detect_language(model, features)
    if isinstance(probs, list):
        probs = probs[0] if probs else {}
    if not isinstance(probs, dict):
        return None
    return {str(key): value for key, value in probs.items()}


def language_evidence(
    model_repo: str, audio: np.ndarray
) -> LanguageEvidence | None:
    """Top language plus absolute KO/EN probability mass from one LID pass."""
    return language_evidence_from_probabilities(
        _language_distribution(model_repo, audio)
    )


def language_probs(model_repo: str, audio: np.ndarray) -> dict[str, float] | None:
    """Backward-compatible raw ``{ko, en}`` pair for the shared policy.

    M-27 adds :func:`language_evidence` so telemetry retains the actual top
    language and absolute KO/EN mass.  This wrapper deliberately preserves the
    original return contract for callers that only decide between ko and en.
    """
    evidence = language_evidence(model_repo, audio)
    if evidence is None:
        return None
    return {
        "ko": float(evidence.ko_probability or 0.0),
        "en": float(evidence.en_probability or 0.0),
    }


@contextlib.contextmanager
def _reuse_published_features():
    """Let ONE `mlx_whisper.transcribe` call collect the encoder output the
    language-ID pass just published (R-11). A no-op when nothing was published,
    or when the library shape has drifted."""
    entry = _HANDOFF.take()
    scope = _FINAL_DECODE_FEATURES.get()
    if scope is not None:
        if entry is not None:
            scope[:] = [entry]
        elif scope:
            entry = scope[0]
    if entry is None:
        yield
        return
    model, key, features = entry
    try:
        from mlx_whisper.decoding import DecodingTask
    except Exception:
        yield
        return
    original = getattr(DecodingTask, "_get_audio_features", None)
    if original is None:  # pragma: no cover - upstream API drift
        yield
        return

    def _patched(task_self, mel):
        # A fingerprint match and the identical model instance bind the
        # features to the current encoder's input and weights.
        if getattr(task_self, "model", None) is model:
            if _fingerprint(mel) == key:
                return features
            with _fused_audio_attention(model.encoder):
                return original(task_self, mel)
        return original(task_self, mel)

    with _PATCH_LOCK:
        DecodingTask._get_audio_features = _patched
        try:
            yield
        finally:
            DecodingTask._get_audio_features = original


@lru_cache(maxsize=8)
def _mlx_model_source(model: str) -> str:
    # Cached MLX community checkpoints can start without contacting the Hub
    # for metadata. Local paths and owned model keys retain their identity.
    if not model.startswith("mlx-community/") or Path(model).exists():
        return model
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError

    try:
        snapshot = Path(snapshot_download(repo_id=model, local_files_only=True))
    except (HFValidationError, LocalEntryNotFoundError, OSError):
        return model
    if (snapshot / "config.json").is_file() and any(
        (snapshot / filename).is_file() for filename in ("weights.safetensors", "weights.npz")
    ):
        return str(snapshot)
    return model


class _GapLoop(Exception):
    """A forced decode is repeating itself on a detector-negative gap."""


class MlxWhisperBackend:
    capabilities = MLX_WHISPER_CAPABILITIES

    @contextlib.contextmanager
    def quiet_gap_scope(self):
        """Check generated tokens once, excluding the language and glossary prompt."""
        from mlx_whisper import decoding

        with _PATCH_LOCK:
            original = decoding.GreedyDecoder
            owner = threading.get_ident()

            class GapDecoder(original):
                start = None

                def update(self, tokens, logits, sum_logprobs):
                    if self.start is None:
                        self.start = tokens.shape[-1]
                    if (tokens.shape == (1, self.start + 64)
                            and threading.get_ident() == owner):
                        tail = tokens[0, -48:].tolist()
                        if any(tail[:-n] == tail[n:] for n in range(1, 11)):
                            raise _GapLoop
                    return super().update(tokens, logits, sum_logprobs)

            decoding.GreedyDecoder = GapDecoder
            try:
                yield
            finally:
                decoding.GreedyDecoder = original

    @contextlib.contextmanager
    def final_decode_scope(self):
        """Keep matching encoder features for this utterance's confirmation."""
        token = _FINAL_DECODE_FEATURES.set([])
        try:
            yield
        finally:
            _FINAL_DECODE_FEATURES.reset(token)
    name = "mlx-whisper"

    def __init__(self, model: str):
        self.model = model
        self._model_source = _mlx_model_source(model)
        import mlx.core as mx
        import mlx_whisper

        # MLX and the translation model share unified memory. Bound cached
        # allocations on smaller Macs to reduce pressure during encoder work.
        memory_size = mx.device_info().get("memory_size")
        if isinstance(memory_size, int) and 0 < memory_size <= 18 * 1024**3:
            mx.set_cache_limit(256 * 1024**2)
        self._runtime = mlx_whisper
        self._completed_chunks = 0

    def transcribe(self, audio: np.ndarray, **options: Any) -> dict[str, Any]:
        refuse_real_model(
            "MLX Whisper", self.model,
            real=bool(getattr(self._runtime, "__file__", None)),
        )
        if options.get("path_or_hf_repo", self.model) == self.model:
            options["path_or_hf_repo"] = self._model_source
        # Every decode participates in the same re-entrant patch lock.  Main's
        # GPU lock already serializes production inference, but this also makes
        # the temporary AlignAtt/feature-reuse adapters invisible to any direct
        # backend caller that does not go through main.py.
        with _PATCH_LOCK:
            with _reuse_published_features():
                try:
                    result = self._runtime.transcribe(audio, **options)
                except _GapLoop:
                    # Never publish a prefix. The gap remains reviewable.
                    result = {"text": "", "segments": [], "language": options.get("language")}
            self._completed_chunks += 1
            if self._completed_chunks % 20 == 0:
                # Release only unused allocations; ModelHolder retains weights.
                import gc
                import mlx.core as mx
                gc.collect()
                mx.clear_cache()
            return result

    def score_korean_component_counts(self, audio: np.ndarray, prefix: str) -> list[float] | None:
        return self.score_korean_transcript_alternatives(
            audio, prefix, [f" {value}개를" for value in range(31)]
        )

    def score_korean_transcript_alternatives(
        self, audio: np.ndarray, prefix: str, alternatives: list[str]
    ) -> list[float] | None:
        """Score alternative continuations on the matching final encoder output."""
        import mlx.core as mx
        from mlx_whisper.tokenizer import get_tokenizer
        from mlx_whisper.transcribe import ModelHolder

        scoped = _FINAL_DECODE_FEATURES.get()
        if not scoped:
            return None
        model, key, features = scoped[0]
        with _PATCH_LOCK:
            refuse_real_model("MLX Whisper", self.model, real=bool(getattr(self._runtime, "__file__", None)))
            if ModelHolder.model is not model or ModelHolder.model_path != self._model_source:
                return None
            mel = _decode_mel_segment(model, audio, mx.float16)[None]
            if _fingerprint(mel) != key:
                return None
            tokenizer = get_tokenizer(model.is_multilingual, num_languages=model.num_languages,
                                      language="ko", task="transcribe")
            text_prefix = " " + prefix
            prefix_tokens = tokenizer.encode(text_prefix)
            if not 0 < len(prefix_tokens) <= 32:
                return None
            start_tokens = list(tokenizer.sot_sequence_including_notimestamps)
            candidates = [tokenizer.encode(text_prefix + alternative) for alternative in alternatives]
            if any(tokens[:len(prefix_tokens)] != prefix_tokens for tokens in candidates):
                return None
            lengths = [len(tokens) for tokens in candidates]
            padded = mx.array([start_tokens + tokens + [tokenizer.eot] * (max(lengths) - len(tokens))
                               for tokens in candidates], dtype=mx.int32)
            edge = len(start_tokens) + len(prefix_tokens)
            # Decoder cross-attention broadcasts one audio entry across the token batch.
            logits = model.logits(padded[:, :-1], features)
            logits = logits[:, edge - 1:].astype(mx.float32)
            targets = padded[:, edge:, None]
            selected = mx.take_along_axis(logits, targets, axis=-1)[..., 0]
            logprobs = selected - mx.logsumexp(logits, axis=-1)
            used = mx.arange(logprobs.shape[-1])[None] < (mx.array(lengths) - len(prefix_tokens))[:, None]
            return mx.sum(mx.where(used, logprobs, 0.0), axis=-1).tolist()

    def transcribe_attention_frontier(
        self,
        audio: np.ndarray,
        *,
        frontier_frames: int,
        **options: Any,
    ) -> dict[str, Any]:
        """One-pass direct MLX AlignAtt evidence for the challenger."""
        frames = int(frontier_frames)
        if not 2 <= frames <= 50:
            raise ValueError("AlignAtt frontier_frames must be between 2 and 50")
        value = np.asarray(audio, dtype=np.float32).reshape(-1)
        audio_sec = len(value) / 16_000.0
        content_frames = max(1, min(1500, int(np.ceil(len(value) / 320.0))))
        options["word_timestamps"] = False
        if options.get("length_penalty") is None:
            # The frontier can withhold every token. MLX's default ranker
            # divides by token count, which is zero for that valid empty draft.
            options["length_penalty"] = 0.0
        with _attention_frontier_decode(
            content_frames=content_frames, frontier_frames=frames
        ) as state:
            result = self.transcribe(value, **options)
        safe_words = sum(
            len(segment.get("text", "").split())
            for segment in result.get("segments") or []
        )
        if not safe_words:
            safe_words = len(str(result.get("text", "")).split())

        # Namespaced internal metadata: stt.py consumes it before anything is
        # persisted or broadcast.  Keeping it in the ordinary result makes the
        # backend seam testable without exposing MLX model internals upstream.
        result["_malbit_alignatt"] = {
            "policy": "mlx_direct_cross_attention_v2",
            "safe_word_count": safe_words,
            "frontier_withheld": bool(state["frontier_withheld"]),
            "frontier_frames": frames,
            "last_attended_frame": state["last_attended_frame"],
            "content_frames": content_frames,
            "audio_sec": audio_sec,
        }
        return result

    def warmup(self, model: str) -> None:
        # Never let a warmup decode consume a real utterance's published
        # features (it cannot match the fingerprint, but the entry is one-shot
        # and would be dropped).
        with _PATCH_LOCK:
            _HANDOFF.clear()
            audio = np.zeros(8_000, dtype=np.float32)
            try:
                self.transcribe(audio, language="en", temperature=0.0)
                # Live finals use the fused encoder and language head too.
                _language_distribution(self._model_source, audio)
            finally:
                _HANDOFF.clear()

    def transcribe_auto(self, audio, allowed_langs, prior=None, *, prompts=None, **options):
        """Constrain LID then decode with the same utterance's encoder features.

        Keeping both operations under the patch lock prevents another channel
        from consuming the one-shot feature handoff between LID and decode.
        """
        from .lang_id import choose_language, LanguageHeadUnavailable

        with _PATCH_LOCK, _reuse_log_mel(audio):
            try:
                probabilities = time_asr_phase("language_id_ms", _language_distribution, self._model_source, audio)
                if probabilities is None:
                    raise LanguageHeadUnavailable("MLX language head is unavailable")
                if not any(probabilities.get(language, 0) for language in allowed_langs):
                    raise LanguageHeadUnavailable("MLX language head has no allowed mass")
                language = choose_language(
                    probabilities, allowed_langs, prior,
                    duration_sec=len(audio) / 16_000.0,
                )
                options["language"] = language
                if prompts is not None:
                    options["initial_prompt"] = prompts.get(language)
                result = time_asr_phase("transcribe_ms", self.transcribe, audio, **options)
                result["_malbit_language_evidence"] = language_evidence_from_probabilities(
                    probabilities
                ).as_dict(include_zh=True)
                result["_malbit_decode_language"] = language
                return result
            finally:
                _HANDOFF.clear()

    def detect_language_probs(self, audio: np.ndarray) -> dict[str, float] | None:
        return language_probs(self._model_source, audio)

    def detect_language_evidence(
        self, audio: np.ndarray
    ) -> LanguageEvidence | None:
        return language_evidence(self._model_source, audio)

    def detect_language(self, audio: np.ndarray) -> str | None:
        # None, not "": this backend has no single-label LID mechanism at all,
        # which is a different statement from "I looked and could not tell".
        # The shared policy in stt.py uses that distinction — a backend that
        # LOOKED and answered something outside {ko, en} gets the prior-based
        # tiebreak, one that never looked falls through to the utterance lock.
        # mlx's real mechanism is detect_language_probs() above.
        return None
