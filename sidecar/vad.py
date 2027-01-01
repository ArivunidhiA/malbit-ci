"""
Lightweight voice-activity detection for utterance segmentation.

Pure-numpy, zero dependencies, zero network. Operates on 16 kHz mono float32
audio fed incrementally. Tracks an adaptive noise floor so it works across
quiet offices and noisy factory floors, and reports end-of-speech once a
configurable trailing-silence window has elapsed.

This is intentionally simple and fast (runs in microseconds per chunk) so it
can gate the expensive Whisper decode and keep perceived latency low.
"""

from dataclasses import dataclass, replace

import numpy as np

SAMPLE_RATE = 16000

@dataclass(frozen=True)
class VadConfig:
    silence_ms: int = 650
    stream_silence_ms: int = 400
    min_speech_ms: int = 180
    prob_threshold: float = 0.3
    floor: float = 0.0010
    min_duration_ms: int = 450
    min_voiced_ms: int = 220
    min_voiced_ratio: float = 0.18
    voiced_threshold_mult: float = 2.8
    noise_floor_cap: float = 0.45
    max_spectral_flatness: float | None = None

    @classmethod
    def from_sensitivity(cls, sensitivity: float):
        sensitivity = min(1.0, max(0.0, float(sensitivity)))
        quiet = max(0.0, (sensitivity - 0.5) * 2.0)
        return cls(
            prob_threshold=0.6 * (1.0 - sensitivity),
            floor=0.0010 - quiet * 0.0004,
            min_voiced_ratio=0.18 - quiet * 0.08,
            voiced_threshold_mult=2.8 - quiet * 0.6,
            noise_floor_cap=0.45 - quiet * 0.10,
            max_spectral_flatness=0.15 if quiet else None,
        )


def current_config() -> VadConfig:
    from malbit_config import get_config

    return VadConfig.from_sensitivity(get_config().vad_sensitivity)


def _spectral_flatness(frames: np.ndarray) -> float:
    """Median per-frame spectral flatness (geometric-mean / arithmetic-mean of
    the power spectrum). ~0 for tonal/structured audio (speech formants), ~1 for
    flat spectra (white/broadband noise). Median over frames is robust to the
    handful of noise-like frames in fricatives. Only called when a ceiling is
    set (quiet mode), so the default path pays zero FFT cost."""
    if frames.shape[0] == 0:
        return 0.0
    window = np.hanning(frames.shape[1])
    ps = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2 + 1e-12
    flatness = np.exp(np.mean(np.log(ps), axis=1)) / np.mean(ps, axis=1)
    return float(np.median(flatness))


def analyze_voiced_audio(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    frame_ms: int = 30,
    noise_floor_hint: float | None = None,
    # V28 fast-turns: 450->350 / 220->180 so short Korean turns clear the floor.
    min_duration_ms: int | None = None,
    min_voiced_ms: int | None = None,
    # 0.18 (was 0.22): acoustic / played-back speech sits at voiced_ratio 0.18-0.22
    # (room reverb fills inter-word gaps), so 0.22 rejected ~half of real speech
    # (53% -> 86% captured on the live clip). Stationary noise stays ~0.00, so it
    # is still rejected by this floor + the dynamic_ratio clause.
    # Quiet mode 0.10: far-field low-dynamic-range speech sits at ~0.11-0.14
    # (measured), which 0.18 rejects; the spectral-flatness ceiling handles the
    # noise that this lower ratio would otherwise admit.
    min_voiced_ratio: float | None = None,
    min_rms: float = 0.0032,
    # 2.0 (was 2.6): the noise_floor cap (rms_total*0.45 below) mathematically
    # pins LOUD continuous speech at rms_over_noise ~= 1/0.45 = 2.22, so a 2.6
    # bar rejected most real speech in played-back / continuous audio (29/77 ->
    # 73/77 on the live test clip). Stationary noise and silence are still
    # rejected by min_rms + the dynamic_ratio/voiced_ratio clause below.
    min_rms_over_noise: float = 2.0,
    # Voiced-frame threshold = noise_floor * this. Quiet mode 2.2 lowers the bar
    # so low-dynamic-range frames register as voiced.
    voiced_threshold_mult: float | None = None,
    # noise_floor is capped at unpadded RMS * this. Quiet mode 0.35 lowers the cap so
    # the floor tracks quiet audio better without over-estimating.
    noise_floor_cap: float | None = None,
    # Reject audio whose median spectral flatness exceeds this (None disables the
    # check and skips the FFT entirely). Set only in quiet mode, where the relaxed
    # energy thresholds would otherwise admit stationary noise.
    max_spectral_flatness: float | None = None,
    config: VadConfig | None = None,
) -> dict:
    """Return hard acceptance metrics for a final utterance candidate.

    This gate runs before final ASR decode. It is deliberately based on audio
    evidence, not Whisper text, so quiet rooms and short transients never get a
    chance to become fluent hallucinations.
    """
    config = config or current_config()
    min_duration_ms = config.min_duration_ms if min_duration_ms is None else min_duration_ms
    min_voiced_ms = config.min_voiced_ms if min_voiced_ms is None else min_voiced_ms
    min_voiced_ratio = config.min_voiced_ratio if min_voiced_ratio is None else min_voiced_ratio
    voiced_threshold_mult = config.voiced_threshold_mult if voiced_threshold_mult is None else voiced_threshold_mult
    noise_floor_cap = config.noise_floor_cap if noise_floor_cap is None else noise_floor_cap
    max_spectral_flatness = config.max_spectral_flatness if max_spectral_flatness is None else max_spectral_flatness

    if audio is None or len(audio) == 0:
        return _gate_result(False, 0.0, 0.0, 0.0, 0.0, 0.0, "empty")

    samples = audio.astype(np.float32, copy=False)
    duration_ms = len(samples) / sample_rate * 1000.0
    rms_total = float(np.sqrt(np.mean(samples * samples) + 1e-12))
    if duration_ms < min_duration_ms:
        return _gate_result(False, duration_ms, 0.0, 0.0, rms_total, 0.0, "too_short")

    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    n_frames = len(samples) // frame_len
    if n_frames == 0:
        return _gate_result(False, duration_ms, 0.0, 0.0, rms_total, 0.0, "too_short")

    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    # Digital padding is not room noise. Keep interior pauses and the full
    # duration, but estimate the noise floor from the unpadded frames.
    levels = frame_rms
    floor_rms = rms_total
    if not frames[0].any() or not frames[-1].any():
        active = np.flatnonzero(frames.any(axis=1))
        # Short transients do not supply a full noise estimate. Preserve
        # their voiced-frame evidence for the recovery decoder.
        if len(active) and (active[-1] - active[0] + 1) * frame_ms >= min_duration_ms:
            levels = frame_rms[active[0]:active[-1] + 1]
            floor_rms = float(np.sqrt(np.mean(levels * levels)))
    p20 = float(np.percentile(levels, 20))
    p95 = float(np.percentile(levels, 95))
    hinted = float(noise_floor_hint) if noise_floor_hint is not None else p20
    # If an utterance is mostly voiced, percentile noise overestimates the floor.
    # Cap it relative to the global RMS while still respecting the live VAD hint.
    noise_floor = max(0.0008, min(max(hinted, p20), max(0.0010, floor_rms * noise_floor_cap)))
    threshold = max(min_rms, noise_floor * voiced_threshold_mult)
    voiced = frame_rms > threshold
    voiced_frames = int(np.count_nonzero(voiced))
    voiced_ms = voiced_frames * frame_ms
    voiced_ratio = voiced_frames / max(1, n_frames)
    rms_over_noise = rms_total / max(noise_floor, 1e-9)
    dynamic_ratio = p95 / max(p20, 1e-9)

    # Spectral-flatness guard (quiet mode only): the relaxed energy thresholds
    # above admit stationary noise, so require a structured (speech-like)
    # spectrum. Skipped entirely when the ceiling is None (default path).
    flatness = _spectral_flatness(frames) if max_spectral_flatness is not None else 0.0
    spectrum_ok = max_spectral_flatness is None or flatness <= max_spectral_flatness

    accepted = (
        voiced_ms >= min_voiced_ms
        and voiced_ratio >= min_voiced_ratio
        and rms_total >= min_rms
        and rms_over_noise >= min_rms_over_noise
        and (dynamic_ratio >= 1.35 or voiced_ratio >= 0.55)
        and spectrum_ok
    )
    if accepted:
        reason = "accepted"
    elif not spectrum_ok:
        reason = "noise_like_spectrum"
    else:
        reason = "low_voiced_energy"
    return _gate_result(
        accepted,
        duration_ms,
        float(voiced_ms),
        float(voiced_ratio),
        rms_total,
        noise_floor,
        reason,
        rms_over_noise=rms_over_noise,
        peak_rms=p95,
        dynamic_ratio=dynamic_ratio,
        spectral_flatness=flatness,
    )


def _gate_result(
    accepted: bool,
    duration_ms: float,
    voiced_ms: float,
    voiced_ratio: float,
    rms: float,
    noise_floor: float,
    reason: str,
    **extra,
) -> dict:
    out = {
        "accepted": accepted,
        "duration_ms": duration_ms,
        "voiced_ms": voiced_ms,
        "voiced_ratio": voiced_ratio,
        "rms": rms,
        "noise_floor": noise_floor,
        "reason": reason,
    }
    out.update(extra)
    return out


class EnergyVAD:
    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        frame_ms: int = 30,
        start_ms: int | None = None,
        # A longer trailing-silence window avoids fragmenting one spoken thought
        # into many rows while still feeling responsive in live captions.
        # V28 fast-turns: 650->450 so rapid A/B exchanges stop merging into one
        # utterance (which poisons speaker attribution — two voices, one label).
        end_ms: int | None = None,
        # Quiet mode lowers the absolute VAD floor so quiet far-field speech
        # still crosses the start threshold (relative ratio logic unchanged).
        floor: float | None = None,
        ratio: float = 3.2,
        speech_adapt: float = 0.005,
        stuck_ms: int = 6000,  # was 8000: 6s of unbroken energy is an acoustic-
                               # coupling artifact, not natural speech; cut sooner
                               # so buffers stay short (long buffers hallucinate).
        config: VadConfig | None = None,
    ):
        live_config = config is None
        config = config or current_config()
        overrides = {key: value for key, value in {
            "silence_ms": end_ms, "min_speech_ms": start_ms, "floor": floor,
        }.items() if value is not None}
        self._live_config = live_config and not overrides
        self.config = replace(config, **overrides)
        self.sr = sample_rate
        self.frame_len = max(1, int(sample_rate * frame_ms / 1000))
        self.frame_ms = frame_ms
        self.start_frames = max(1, int(self.config.min_speech_ms / frame_ms))
        self.end_frames = max(1, int(self.config.silence_ms / frame_ms))
        self.floor = self.config.floor
        self.ratio = ratio
        # Slow upward noise-floor adaptation WHILE in speech, so a stationary
        # noisy factory floor eventually rises above threshold instead of
        # latching speech forever (FIX 8a).
        self.speech_adapt = speech_adapt
        # Hard backstop: an unbroken voiced run this long has no natural-speech
        # cadence (real speech has micro-pauses) => treat as stationary noise,
        # bump the floor and force end-of-speech.
        self.stuck_ms = stuck_ms
        self.stuck_frames = max(self.end_frames + 1, int(stuck_ms / frame_ms))
        self._tail = np.zeros(0, dtype=np.float32)
        self.reset()

    def reconfigure(self, config: VadConfig | None = None):
        self._live_config = config is None
        self.config = config or current_config()
        self.start_frames = max(1, int(self.config.min_speech_ms / self.frame_ms))
        self.end_frames = max(1, int(self.config.silence_ms / self.frame_ms))
        self.floor = self.config.floor
        self.stuck_frames = max(self.end_frames + 1, int(self.stuck_ms / self.frame_ms))
        self.reset()

    def reset(self):
        self.in_speech = False
        self.noise = self.floor
        self._speech_run = 0
        self._silence_run = 0
        # 2026-08-06 audit (L-7): counted separately from _silence_run because
        # the stuck backstop below FABRICATES a full end_frames silence run to
        # force a cut on unbroken energy. That is the right state for
        # segmentation and a lie for latency — no pause was ever waited out.
        self._eos_lag_frames = 0
        self._tail = np.zeros(0, dtype=np.float32)

    @property
    def trailing_silence_ms(self) -> float:
        return self._silence_run * self.frame_ms

    @property
    def eos_lag_ms(self) -> float:
        """How long ago the speaker ACTUALLY stopped, as of the end of the last
        chunk fed (2026-08-06 audit, L-7).

        `_finalize` only runs once this whole end_ms window has already elapsed,
        so `response_ms` — which starts its clock there — under-reports perceived
        latency by exactly this much. Real silence only; see reset() above.
        """
        if self._eos_lag_frames == 0:
            return 0.0
        return self._eos_lag_frames * self.frame_ms + self._tail.size / self.sr * 1000.0

    def update(self, audio: np.ndarray) -> dict:
        """Feed a chunk of float32 audio. Returns segmentation events for this chunk."""
        if self._live_config:
            config = current_config()
            if config != self.config:
                self.reconfigure()
        speech_started = False
        speech_ended = False

        buf = np.concatenate([self._tail, audio]) if self._tail.size else audio
        n_frames = len(buf) // self.frame_len
        usable = n_frames * self.frame_len
        self._tail = buf[usable:].copy()

        for i in range(n_frames):
            frame = buf[i * self.frame_len : (i + 1) * self.frame_len]
            rms = float(np.sqrt(np.mean(frame * frame)) + 1e-9)
            threshold = max(self.floor, self.noise * self.ratio)
            voiced = rms > threshold

            if voiced:
                self._speech_run += 1
                self._silence_run = 0
                self._eos_lag_frames = 0
                if not self.in_speech and self._speech_run >= self.start_frames:
                    self.in_speech = True
                    speech_started = True
                if self.in_speech:
                    # Creep the floor up toward the in-speech level. For real
                    # (modulated) speech this is negligible; for stationary
                    # noise it lifts the threshold until frames read as silence.
                    self.noise = (1.0 - self.speech_adapt) * self.noise + self.speech_adapt * rms
                    if self._speech_run >= self.stuck_frames:
                        # Latched on sustained noise: re-evaluate the floor to
                        # the current level and force end-of-speech.
                        self.noise = max(self.noise, rms)
                        self.in_speech = False
                        speech_ended = True
                        self._speech_run = 0
                        self._silence_run = self.end_frames
                        # ...but no silence was actually observed (L-7).
                        self._eos_lag_frames = 0
            else:
                # Update noise floor only while not actively in speech.
                if not self.in_speech:
                    self.noise = 0.95 * self.noise + 0.05 * rms
                self._silence_run += 1
                self._eos_lag_frames += 1
                self._speech_run = 0
                if self.in_speech and self._silence_run >= self.end_frames:
                    self.in_speech = False
                    speech_ended = True

        return {
            "in_speech": self.in_speech,
            "speech_started": speech_started,
            "speech_ended": speech_ended,
            "trailing_silence_ms": self.trailing_silence_ms,
            # Additive (L-7): existing readers ignore it; the finalize path uses
            # it to date the utterance's true end-of-speech.
            "eos_lag_ms": self.eos_lag_ms,
        }
