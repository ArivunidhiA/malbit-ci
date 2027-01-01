"""Model-based speech gate (Silero VAD via sherpa-onnx).

The energy/confidence gate in vad.py fundamentally cannot separate "quiet real
speech" from "quiet non-speech": tighten it and far-field meetings transcribe
empty; relax it and a listening mic hallucinates ("you", "So what about it?").
Silero is a small neural VAD that classifies speech vs non-speech directly, so
it accepts quiet real speech AND rejects silence — resolving that tension.

Silero is the shipped finalize gate. When its model is present, the finalize
path uses its verdict. 100% local (sherpa-onnx runs the ~0.6 MB ONNX model on CPU);
if the model or sherpa is unavailable it degrades to the energy gate.

The model file (sidecar/models/silero_vad.onnx) is vendored at install time from
the k2-fsa/sherpa-onnx release assets; HF_HUB_OFFLINE stays forced at runtime.
"""
import os
import collections
from threading import Lock

import numpy as np

from vad import VadConfig, current_config

SAMPLE_RATE = 16000
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "silero_vad.onnx")
_MODEL_V6_PATH = os.path.join(os.path.dirname(__file__), "models", "silero_vad_v6.onnx")
_WINDOW = 512  # Silero's required window at 16 kHz

# WP-V2 (plan 03, item 61g): sherpa silently escalates its OWN internal VAD
# threshold to 0.90 once its buffer holds more than max_speech_duration of
# unbroken "speech" (sherpa's voice-activity-detector.cc:51-53, :228-229) --
# a safety valve against its own buffer growing unbounded. Malbit never set
# this, so on continuous meeting speech the segmenter could be silently
# converted to a threshold-0.90 VAD mid-utterance with no log line anywhere.
# Malbit drains segments every update() and decodes from its own STT buffer
# (sherpa's internal queue is never the source of truth), and separately caps
# utterances with MAX_UTTERANCE_SEC, so this escalation protects nothing on
# the decode/content side. It is NOT fully inert, though (2026-08-19,
# measured): main.py's cap-cut path [omitted]s not reset the stream VAD's own
# state (`_finalize_at_cap` resets the STT decode buffer only), so on a
# genuinely long, pause-free stretch of speech sherpa's internal buffer keeps
# growing across consecutive cap cuts, and used to hit this escalation for
# real -- see the dated note on test_default_vad_cuts_on_speech_not_on_the_
# blind_cap in test_default_profile.py for the measured before/after
# (cap_fraction 0.46 -> 0.505 on recordings/2026-07-13_09-02-21). Disarming
# it is still correct: an undocumented, content-blind threshold jump with no
# relationship to real speech is a landmine regardless of which direction it
# happens to push a given recording's segmentation on any given day, and the
# proper fix for the interaction above is resetting the segmenter's own
# state at a cap cut (main.py, out of this pass's scope/ownership) rather
# than leaning on this escalation to do that job by accident.
MAX_SPEECH_DURATION_SEC = 600.0

# WP-V2 (item 61g): sherpa backdates a segment's START by ~172ms of onset
# lead-in but truncates its END at exactly `min_silence_duration`, with no
# symmetric trailing pad (sherpa's voice-activity-detector.cc:97-99, :112) --
# Silero's own reference implementation pads BOTH sides
# (silero-vad's utils_vad.py:428-441). Measured 7-9% total undercount per
# 300s of shipped-settings audio, and that undercount is exactly what gets
# compared against `min_speech_sec` -- a pure-accounting push toward
# wrongly REJECTING real speech, worst for verb-final Korean where the
# predicate lands in the truncated tail. 0.18s is chosen symmetric to the
# ~172ms onset lead-in (2*576+1600 samples / 16000). The decoded buffer is
# unaffected by this constant -- Malbit already decodes the whole utterance
# including the trailing hangover audio; this only credits the GATE's
# accounting back to what was actually spoken.
TRAIL_PAD_SEC = 0.18

# 2026-12-18: how quiet a confirmed pause frame must be, relative to the
# utterance's own speech, for a long turn to end there before the hard cap.
# Silero's 120 ms silence detector is the evidence of the pause; this only
# guards against a frame that is still nearly as loud as the speech. The old
# test, "no sample above 0.001", is met by digital silence only: room noise
# (peaks of 0.005-0.03) never passed, so every long turn waited for the 8 s cap
# and was cut at an older pause, 4-7 s after the words before it were spoken.
QUIET_PAUSE_RMS_RATIO = 0.25
QUIET_PAUSE_MIN_SPEECH_SAMPLES = SAMPLE_RATE // 2


def enabled() -> bool:
    return True


def silero_threshold() -> float:
    return current_config().prob_threshold


def vad_profile() -> str:
    return "baseline"


def eos_hangover_default_ms() -> float:
    return 400.0


def adaptive_eos_enabled() -> bool:
    return False


class SileroPolicyRefused(RuntimeError):
    """The processing owner must retire a revoked detector generation."""


class SileroSpeechGate:
    """Detects how much of an utterance is real speech. `detector_factory` is
    injectable so tests can run without the ONNX model."""

    def __init__(self, model_path: str = _MODEL_PATH, threshold: float = 0.5,
                 min_speech_sec: float = 0.20, detector_factory=None):
        self.threshold = threshold
        self.min_speech_sec = float(min_speech_sec)
        self._available = False
        self._policy_revoked = False
        self._detector_lock = Lock()
        self._detector_factory = detector_factory
        self._make = detector_factory or (lambda: _build_detector(model_path, threshold))
        try:
            if detector_factory is None and not os.path.exists(model_path):
                raise FileNotFoundError(model_path)
            self._detector = self._make()
            self._available = True
        except Exception as e:  # missing model / sherpa / API drift
            print(f"[vad] silero unavailable ({e}) — using energy gate", flush=True)
            self._detector = None

    @property
    def available(self) -> bool:
        if self._policy_revoked:
            return False
        from model_access_policy import refuse_real_model
        try:
            refuse_real_model("cached Silero VAD", _MODEL_PATH,
                              real=self._make is not self._detector_factory)
        except RuntimeError:
            self._policy_revoked = True
            return False
        return self._available

    def speech_seconds(self, audio: np.ndarray) -> float | None:
        """Total detected speech duration (seconds) in `audio` (float32, 16 kHz).
        Returns None when inference fails (caller decides fallback).

        WP-V2 (item 61g): credits `TRAIL_PAD_SEC` per emitted segment to
        offset sherpa's truncated-tail accounting (see the constant's
        docstring above) -- restores the onset/tail symmetry Silero's own
        reference implementation has. Clamped so the credited total can never
        exceed the buffer's own duration.
        """
        if not self.available or audio is None or len(audio) == 0:
            return None if self._policy_revoked else 0.0
        try:
            # Mic and system workers share this mutable native detector.
            with self._detector_lock:
                det = self._detector
                det.reset()
                samples = np.ascontiguousarray(audio, dtype=np.float32)
                total = 0.0
                n_segments = 0
                for i in range(0, len(samples) - _WINDOW + 1, _WINDOW):
                    det.accept_waveform(samples[i:i + _WINDOW])
                    while not det.empty():
                        seg = det.front
                        total += len(seg.samples) / SAMPLE_RATE
                        n_segments += 1
                        det.pop()
                det.flush()
                while not det.empty():
                    seg = det.front
                    total += len(seg.samples) / SAMPLE_RATE
                    n_segments += 1
                    det.pop()
                if n_segments:
                    total += n_segments * TRAIL_PAD_SEC
                return min(total, len(samples) / SAMPLE_RATE)
        except Exception as e:
            print(f"[vad] silero error ({e}) — treating as no verdict", flush=True)
            return None

    def is_speech(self, audio: np.ndarray) -> bool | None:
        """True when the utterance contains at least `min_speech_sec` of speech."""
        seconds = self.speech_seconds(audio)
        return None if seconds is None else seconds >= self.min_speech_sec


def _build_detector(model_path: str, threshold: float,
                    # WP-V2: 0.25 -> 0.40. The finalize gate used to fragment
                    # MORE than the streaming segmenter (its own min_silence
                    # default never moved off sherpa's stock value), which
                    # inflated the trailing-pad undercount above. 0.40 aligns
                    # it with the segmenter's own accounting. This detector
                    # builder backs the finalize gate, the stream segmenter,
                    # the adaptive detector and the split detector alike --
                    # only the finalize gate (never on the live latency path)
                    # actually uses this default; the other three always pass
                    # their own explicit value.
                    min_silence_duration: float = 0.40):
    from model_access_policy import refuse_real_model
    refuse_real_model("Silero VAD", model_path)
    # P0-9/integrity (Jul 21 follow-up [omitted]): fail closed on a tampered bundled
    # model before sherpa loads it (no-op for a user-supplied path not in
    # KNOWN_MODELS). Raises -> the caller's try/except degrades to the energy gate.
    from integrity import verify_known_model
    verify_known_model(model_path)
    # Staged locally until the real Korean quiet-unit/SOV corpus admits the
    # model. Missing optional weights/runtime preserve the existing detector.
    if model_path == _MODEL_V6_PATH or (
        model_path == _MODEL_PATH and os.environ.get("MALBIT_VAD_V6") == "1"
        and os.path.isfile(_MODEL_V6_PATH)
    ):
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            if model_path == _MODEL_V6_PATH:
                raise
        else:
            from vad_silero_v6 import SileroV6Detector
            return SileroV6Detector(
                _MODEL_V6_PATH, min_silence_duration=min_silence_duration,
            )
    import sherpa_onnx  # imported lazily so a missing dep never breaks startup
    config = sherpa_onnx.VadModelConfig(
        silero_vad=sherpa_onnx.SileroVadModelConfig(
            model=model_path,
            threshold=threshold,
            min_silence_duration=min_silence_duration,
            min_speech_duration=0.10,
            max_speech_duration=MAX_SPEECH_DURATION_SEC,
            window_size=_WINDOW,
        ),
        sample_rate=SAMPLE_RATE,
    )
    return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=30)


def stream_enabled(mode: str = "silero") -> bool:
    """Select an explicit evaluator mode while keeping the shipped default."""
    if mode not in {"silero", "energy"}:
        raise ValueError("VAD mode must be silero or energy")
    return mode == "silero"


class SileroStreamVAD:
    """Streaming speech segmenter, duck-typed to EnergyVAD.update() so the STT
    loop can swap it 1:1. Unlike EnergyVAD (energy thresholds — which in
    continuous meeting audio almost never fire end-of-speech, so 99% of 2026-07-13
    utterances were cut by the blind 8 s cap), Silero classifies speech vs
    non-speech directly, so real sentence boundaries become the utterance cut →
    sentence-sized utterances instead of 8 s blocks.

    The end-of-speech HANGOVER (trailing silence before finalize) is Silero's own
    `min_silence_duration`, supplied through VadConfig (default 400 ms).

    `detector_factory` is injectable so tests run without the ONNX model. Degrades
    to unavailable (caller keeps EnergyVAD) if the model/sherpa is missing.
    """

    def __init__(self, model_path: str = _MODEL_PATH, threshold: float | None = None,
                 hangover_ms: int | None = None, detector_factory=None,
                 split_detector_factory=None, split_silence_ms: int = 120,
                 adaptive_enabled: bool | None = None,
                 adaptive_detector_factory=None,
                 adaptive_after_sec: float | None = None,
                 adaptive_hangover_ms: int | None = None,
                 config: VadConfig | None = None):
        self._live_config = config is None and threshold is None
        self.config = config or current_config()
        self._construction = dict(
            model_path=model_path, hangover_ms=hangover_ms,
            detector_factory=detector_factory, split_detector_factory=split_detector_factory,
            split_silence_ms=split_silence_ms, adaptive_enabled=adaptive_enabled,
            adaptive_detector_factory=adaptive_detector_factory,
            adaptive_after_sec=adaptive_after_sec,
            adaptive_hangover_ms=adaptive_hangover_ms,
        )
        if threshold is None:
            threshold = self.config.prob_threshold
        if hangover_ms is None:
            hangover_ms = self.config.stream_silence_ms
        if adaptive_enabled is None:
            adaptive_enabled = False
        if adaptive_after_sec is None:
            adaptive_after_sec = 1.5
        if adaptive_hangover_ms is None:
            adaptive_hangover_ms = min(300, hangover_ms)
        self._hangover_ms = hangover_ms
        self._min_silence = max(0.05, hangover_ms / 1000.0)
        self._adaptive_enabled = bool(adaptive_enabled)
        self._adaptive_after_samples = max(
            _WINDOW, int(float(adaptive_after_sec) * SAMPLE_RATE))
        self._adaptive_hangover_ms = int(adaptive_hangover_ms)
        self._adaptive_min_silence = max(
            0.05, self._adaptive_hangover_ms / 1000.0)
        self._adaptive_det = None
        self._adaptive_switched = False
        self._adaptive_eos_latched = False
        self._speech_samples = 0
        self._eos_min_silence = self._min_silence
        self._threshold = threshold
        self._available = False
        self._policy_revoked = False
        self._detector_factory = detector_factory
        self.in_speech = False
        self.noise = None  # no energy noise estimate; finalize gate is Silero itself
        self._prev = False
        self._tail = np.zeros(0, dtype=np.float32)
        self._silence_windows = 0
        self._make = detector_factory or (
            lambda: _build_detector(model_path, threshold, self._min_silence))
        self._split_min_samples = max(
            int(0.10 * SAMPLE_RATE),
            min(int(0.15 * SAMPLE_RATE), int(split_silence_ms * SAMPLE_RATE / 1000)),
        )
        self._split_det = None
        self._split_prev = False
        self._split_armed = False
        self._split_samples_seen = 0
        self._split_silence_start = None
        self._split_valleys = collections.deque(maxlen=24)
        self._speech_energy = 0.0
        self._speech_samples_seen = 0
        try:
            if detector_factory is None and not os.path.exists(model_path):
                raise FileNotFoundError(model_path)
            self._det = self._make()
            # M-29: sherpa bakes min_silence_duration into a detector, so the
            # long-utterance path needs a second detector constructed up front.
            # Both consume identical raw windows; authority swaps only after the
            # duration threshold.  If this optional detector cannot be built,
            # the measured 400 ms primary remains authoritative.
            # Native v6 already owns text-aware silence grace. The legacy
            # short detector must never override its incomplete-clause hold.
            if self._adaptive_enabled and not self.uses_adaptive_endpoint:
                try:
                    if adaptive_detector_factory is not None:
                        self._adaptive_det = adaptive_detector_factory()
                    elif detector_factory is None:
                        self._adaptive_det = _build_detector(
                            model_path, threshold, self._adaptive_min_silence)
                except Exception as e:
                    print(f"[vad] adaptive EOS detector unavailable ({e}) — "
                          "keeping fixed hangover", flush=True)
                    self._adaptive_det = None
            # A second instance of the same local Silero/sherpa detector uses a
            # short 100-150 ms silence criterion.  It never drives EOS; it only
            # marks safe valleys for the long-utterance soft splitter.  Tests
            # that inject the primary detector remain byte-for-byte compatible
            # unless they explicitly inject a separate split detector too.
            try:
                if split_detector_factory is not None:
                    self._split_det = split_detector_factory()
                elif detector_factory is None:
                    self._split_det = _build_detector(
                        model_path, threshold, self._split_min_samples / SAMPLE_RATE)
            except Exception as e:
                # Segmentation remains authoritative; a missing auxiliary
                # detector merely restores the existing hard-cap fallback.
                print(f"[vad] micro-silence splitter unavailable ({e}) — "
                      "keeping hard-cap fallback", flush=True)
                self._split_det = None
            self._available = True
        except Exception as e:
            print(f"[vad] silero-stream unavailable ({e}) — using energy VAD", flush=True)
            self._det = None

    @property
    def available(self) -> bool:
        if self._policy_revoked:
            return False
        from model_access_policy import refuse_real_model
        try:
            refuse_real_model("cached Silero streaming VAD", _MODEL_PATH,
                              real=self._make is not self._detector_factory)
        except RuntimeError:
            self._policy_revoked = True
            return False
        return self._available

    @property
    def trailing_silence_ms(self) -> float:
        return self._silence_windows * (_WINDOW / SAMPLE_RATE) * 1000.0

    @property
    def eos_lag_ms(self) -> float:
        """How long ago the speaker ACTUALLY stopped, as of the last chunk fed
        (2026-08-06 [omitted], L-7).

        NOT the same as trailing_silence_ms here. Silero's detector only drops
        `is_speech_detected()` after its own `min_silence_duration` of silence
        has already gone by, and update() resets the window counter to 0 on
        exactly that transition — so at the moment `speech_ended` fires,
        trailing_silence_ms reads 0 while a full hangover has really elapsed.
        The honest lag is that hangover plus whatever has been counted since.
        Zero while speech is still in progress (a blind MAX_UTTERANCE_SEC cap
        cuts mid-sentence, where no pause has been waited out at all).
        """
        if self.in_speech:
            return 0.0
        return (self._eos_min_silence * 1000.0 + self.trailing_silence_ms
                + self._tail.size / SAMPLE_RATE * 1000.0)

    def reset(self):
        if not self.available:
            return
        self.in_speech = False
        self._prev = False
        self._tail = np.zeros(0, dtype=np.float32)
        self._silence_windows = 0
        self._adaptive_switched = False
        self._adaptive_eos_latched = False
        self._speech_samples = 0
        self._eos_min_silence = self._min_silence
        self._split_prev = False
        self._split_armed = False
        self._split_samples_seen = 0
        self._split_silence_start = None
        self._split_valleys.clear()
        self._speech_energy = 0.0
        self._speech_samples_seen = 0
        if not self.available:
            return
        if self._det is not None:
            try:
                self._det.reset()
            except Exception:
                pass
        if self._adaptive_det is not None:
            try:
                self._adaptive_det.reset()
            except Exception:
                pass
        if self._split_det is not None:
            try:
                self._split_det.reset()
            except Exception:
                pass

    def recent_micro_silences(self, max_age_samples: int) -> list[dict]:
        """Return recent short Silero-confirmed silence valleys.

        Ages are relative to the latest complete 512-sample Silero window, so
        callers can map them onto their own lossless audio/chunk timeline.  A
        currently-open valley is included once it satisfies the configured
        100-150 ms floor.
        """
        if not self.available or self._split_det is None:
            return []
        intervals = list(self._split_valleys)
        if self._split_silence_start is not None:
            duration = self._split_samples_seen - self._split_silence_start
            if duration >= self._split_min_samples:
                intervals.append((self._split_silence_start,
                                  self._split_samples_seen))
        cutoff = self._split_samples_seen - max(0, int(max_age_samples))
        result = []
        unprocessed_tail = len(self._tail)
        for start, end in intervals:
            if end < cutoff:
                continue
            result.append({
                "start_ago_samples": self._split_samples_seen - start + unprocessed_tail,
                "end_ago_samples": self._split_samples_seen - end + unprocessed_tail,
                "duration_samples": end - start,
            })
        return result

    def confirmed_quiet_pause_ms(self, frame: np.ndarray, competing_lookback: int) -> float | None:
        """An open pause in the split detector with a quiet newest frame."""
        if (self._split_det is None or self._split_silence_start is None
                or self.uses_adaptive_endpoint):
            return None
        samples = self._split_samples_seen - self._split_silence_start
        if samples < self._split_min_samples or not self._frame_is_quiet(frame):
            return None
        cutoff = self._split_samples_seen + len(self._tail) - competing_lookback
        if any(end >= cutoff and end - start >= samples for start, end in self._split_valleys):
            return None
        return (samples + len(self._tail)) * 1000.0 / SAMPLE_RATE

    def _frame_is_quiet(self, frame: np.ndarray) -> bool:
        """Digital silence, or clearly below this utterance's own speech level."""
        frame = np.asarray(frame, dtype=np.float32)
        if np.all(np.abs(frame) <= self.config.floor):
            return True
        if self._speech_samples_seen < QUIET_PAUSE_MIN_SPEECH_SAMPLES or frame.size == 0:
            return False
        speech_rms = (self._speech_energy / self._speech_samples_seen) ** 0.5
        frame_rms = float(np.dot(frame, frame) / frame.size) ** 0.5
        return frame_rms <= QUIET_PAUSE_RMS_RATIO * speech_rms

    def reconfigure(self, config: VadConfig | None = None):
        options = self._construction
        self.__init__(**options, config=config)

    @property
    def uses_adaptive_endpoint(self):
        return callable(getattr(self._det, "set_endpoint_context", None))

    def set_endpoint_context(self, language, committed_text, pending_text=""):
        """Only the direct v6 detector supports changing its silence grace."""
        setter = getattr(self._det, "set_endpoint_context", None)
        if callable(setter):
            self._min_silence = setter(language, committed_text, pending_text) / 1000.0

    def update(self, audio: np.ndarray) -> dict:
        """Feed a chunk; return the same event dict shape as EnergyVAD.update."""
        if self._live_config and current_config() != self.config:
            self.reconfigure()

        speech_started = False
        speech_ended = False
        if not self.available and self._policy_revoked:
            raise SileroPolicyRefused("Silero generation revoked by model-use policy")
        if not self.available or audio is None or len(audio) == 0:
            return {"in_speech": self.in_speech, "speech_started": False,
                    "speech_ended": False, "trailing_silence_ms": self.trailing_silence_ms,
                    "eos_lag_ms": self.eos_lag_ms}
        try:
            buf = np.concatenate([self._tail, audio]) if self._tail.size else audio
            n = len(buf) // _WINDOW
            self._tail = buf[n * _WINDOW:].copy()
            samples = np.ascontiguousarray(buf, dtype=np.float32)
            for i in range(n):
                window = samples[i * _WINDOW:(i + 1) * _WINDOW]
                self._det.accept_waveform(window)
                primary_now = bool(self._det.is_speech_detected())
                adaptive_now = primary_now
                if self._adaptive_det is not None:
                    try:
                        self._adaptive_det.accept_waveform(window)
                        adaptive_now = bool(
                            self._adaptive_det.is_speech_detected())
                        while not self._adaptive_det.empty():
                            self._adaptive_det.pop()
                    except Exception as e:
                        print(f"[vad] adaptive EOS detector failed ({e}) — "
                              "keeping fixed hangover", flush=True)
                        self._adaptive_det = None
                        self._adaptive_switched = False
                        adaptive_now = primary_now
                if (not self._adaptive_eos_latched and (
                        primary_now or (
                            self._adaptive_switched and adaptive_now))):
                    self._speech_samples += _WINDOW
                if (self._adaptive_det is not None
                        and self._speech_samples >= self._adaptive_after_samples):
                    self._adaptive_switched = True
                active_min_silence = (
                    self._adaptive_min_silence
                    if self._adaptive_switched else self._min_silence
                )
                now = adaptive_now if self._adaptive_switched else primary_now
                if self._adaptive_eos_latched:
                    # After the short detector closes a long utterance, the
                    # conservative detector may remain true for ~100 ms.  That
                    # tail is not a new utterance. A NEW positive edge from the
                    # short detector is real new speech, however, and must be
                    # allowed through even if the conservative detector never
                    # went false between rapid turns.
                    now = False
                    if adaptive_now:
                        self._adaptive_eos_latched = False
                        now = True
                    elif not primary_now:
                        self._adaptive_eos_latched = False
                if now and not self._prev:
                    speech_started = True
                    self._silence_windows = 0
                    self._eos_min_silence = active_min_silence
                elif not now and self._prev:
                    speech_ended = True
                    self._silence_windows = 0
                    self._eos_min_silence = active_min_silence
                    if self._adaptive_switched:
                        self._adaptive_eos_latched = True
                    # The next utterance always starts on the conservative
                    # detector; detector state itself continues streaming.
                    self._adaptive_switched = False
                    self._speech_samples = 0
                elif not now:
                    self._silence_windows += 1
                else:
                    self._silence_windows = 0
                self._prev = now
                if self._split_det is not None:
                    try:
                        self._split_det.accept_waveform(window)
                        split_now = bool(self._split_det.is_speech_detected())
                        window_start = self._split_samples_seen
                        self._split_samples_seen += _WINDOW
                        if split_now:
                            self._split_armed = True
                        if self._split_armed and self._split_prev and not split_now:
                            self._split_silence_start = max(
                                0, self._split_samples_seen - self._split_min_samples)
                        elif split_now and not self._split_prev:
                            if self._split_silence_start is not None:
                                end = window_start
                                if end - self._split_silence_start >= self._split_min_samples:
                                    self._split_valleys.append(
                                        (self._split_silence_start, end))
                            self._split_silence_start = None
                        self._split_prev = split_now
                        while not self._split_det.empty():
                            self._split_det.pop()
                    except Exception as e:
                        print(f"[vad] micro-silence splitter failed ({e}) — "
                              "keeping hard-cap fallback", flush=True)
                        self._split_det = None
            # Drain any completed segments so the internal queue never grows
            # unbounded across a long session (we don't consume the segment audio;
            # the STT buffer is the source of truth).
            while not self._det.empty():
                self._det.pop()
            self.in_speech = self._prev
            # Speech level of the current utterance, for _frame_is_quiet. Fra[omitted]
            # inside a confirmed pause are not speech and stay out of it.
            if speech_started:
                self._speech_energy = 0.0
                self._speech_samples_seen = 0
            if self._prev and self._split_silence_start is None:
                chunk = np.asarray(audio, dtype=np.float32)
                self._speech_energy += float(np.dot(chunk, chunk))
                self._speech_samples_seen += chunk.size
        except Exception as e:
            print(f"[vad] silero-stream error ({e}) — treating as no event", flush=True)
        return {"in_speech": self.in_speech, "speech_started": speech_started,
                "speech_ended": speech_ended, "trailing_silence_ms": self.trailing_silence_ms,
                # Additive (L-7); see eos_lag_ms above for why it is not the
                # same number as trailing_silence_ms on this VAD.
                "eos_lag_ms": self.eos_lag_ms}


# Lazy module singleton (the model loads once, reused for every utterance).
_GATE: SileroSpeechGate | None = None


def get_gate() -> SileroSpeechGate:
    global _GATE
    threshold = silero_threshold()
    if _GATE is None or _GATE.threshold != threshold:
        _GATE = SileroSpeechGate(threshold=threshold)
    return _GATE


# --- WP-V1 (plan 03, items 61a + 0i): rejection observability -------------
# sherpa-onnx 1.13.3 exposes no per-window speech probability (no Compute(),
# no neg_threshold accessor -- verified against the installed wheel), so "how
# close was this rejected utterance to passing" is answered with a THRESHOLD
# LADDER instead: two extra diagnostics-only gates built at 0.15 and 0.05
# (same model, same min_silence as the production gate). A rejected utterance
# crediting >=0.20s at 0.15 but not at 0.30 was a near-miss; one that credits
# nothing even at 0.05 is genuine non-speech -- or a capture hole, which
# `zero_ratio` below distinguishes (item 0's zero-stuffing fingerprint).
#
# Lazily built, once, and reused (mirrors get_gate()'s singleton immediately
# above) -- each is a ~0.6 MB ONNX model, so building three total (0.30
# production + these two) stays cheap, and this only ever runs on the
# rejection path, off the live decode/latency path (called from a worker
# thread by main.py's finalize gate; see rejection_evidence()'s caller).
_LADDER_THRESHOLDS = (0.15, 0.05)
_LADDER_GATES: dict[float, SileroSpeechGate] = {}


def _ladder_gate(threshold: float) -> SileroSpeechGate:
    gate = _LADDER_GATES.get(threshold)
    if gate is None:
        gate = SileroSpeechGate(threshold=threshold)
        _LADDER_GATES[threshold] = gate
    return gate


def rejection_evidence(audio: np.ndarray) -> dict:
    """Best-effort VAD/audio evidence for a REJECTED utterance (WP-V1).

    Returns ``{vad_speech_sec_t015, vad_speech_sec_t005, dbfs, zero_ratio,
    peak}``. Never raises -- every sub-computation is independently guarded
    so a diagnostics failure can never block or fail the finalize/drop path;
    any field that could not be computed is left None (fail-open -- the
    caller journals the drop either way, per M-52's existing posture).

    `dbfs` is full-scale RMS in dB (0 dBFS = a sine at |x|=1), floored at
    -120 for near-zero buffers so log10(0) can never escape as -inf.
    `zero_ratio` is the fraction of EXACTLY-zero samples -- the direct
    fingerprint of item 0's capture holes, letting a reader distinguish "the
    gate correctly rejected a digital-silence hole" from "the gate wrongly
    rejected real speech" using the same row.
    """
    evidence: dict = {
        "vad_speech_sec_t015": None, "vad_speech_sec_t005": None,
        "dbfs": None, "zero_ratio": None, "peak": None,
    }
    try:
        if audio is None or len(audio) == 0:
            return evidence
        samples = np.ascontiguousarray(audio, dtype=np.float32)
    except Exception:
        return evidence
    for threshold, key in zip(
        _LADDER_THRESHOLDS, ("vad_speech_sec_t015", "vad_speech_sec_t005")
    ):
        try:
            gate = _ladder_gate(threshold)
            if gate.available:
                evidence[key] = gate.speech_seconds(samples)
        except Exception as e:
            print(f"[vad] rejection ladder t={threshold} failed ({e})", flush=True)
    try:
        evidence["peak"] = float(np.max(np.abs(samples))) if samples.size else 0.0
    except Exception as e:
        print(f"[vad] rejection peak failed ({e})", flush=True)
    try:
        rms = (
            float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
            if samples.size else 0.0
        )
        evidence["dbfs"] = float(20.0 * np.log10(rms)) if rms > 1e-12 else -120.0
    except Exception as e:
        print(f"[vad] rejection dbfs failed ({e})", flush=True)
    try:
        evidence["zero_ratio"] = (
            float(np.count_nonzero(samples == 0.0)) / samples.size
            if samples.size else 0.0
        )
    except Exception as e:
        print(f"[vad] rejection zero_ratio failed ({e})", flush=True)
    return evidence
