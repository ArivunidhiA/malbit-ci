"""Software automatic gain control (AGC) for the STT/VAD path.

MALBIT_AGC (default off): quiet / far-field capture reaches the pipeline at a low
level (measured 2026-07-09: a real presentation at −36 dBFS RMS), which starves
Whisper's acoustic front-end even once the utterance passes the voiced-energy
gate. This AGC normalizes each chunk toward a healthy target RMS BEFORE VAD/STT,
while the SessionRecorder keeps the RAW capture on disk (AGC is inserted in
Pipeline.ingest() AFTER _RECORDER.add_audio()) — the recording stays a bit-exact
evidence copy; AGC is only a processing view the re-runnable batch pipeline can
re-derive.

It is an AMPLIFIER, never an attenuator (gain >= 1.0), so already-healthy audio
passes through byte-identical. Gain is HELD during silence/noise (never chases
the noise floor up), smoothed asymmetrically (slow to raise, fast to lower), and
peak-limited so amplification never clips. Pure numpy, microseconds per chunk,
no network. NOTE: the pre-decode gate (sidecar/vad.py) is scale-invariant, so
AGC does NOT by itself rescue an empty transcript — that is MALBIT_QUIET_MODE's
job; AGC is the complementary QUALITY lever (do not combine AGC with quiet mode:
AGC lifts the noise floor the quiet thresholds assume is low).
"""
import math

import numpy as np


class AGC:
    def __init__(
        self,
        target_rms: float = 0.05,      # ~ −26 dBFS; MALBIT_AGC_TARGET_RMS
        max_gain_db: float = 24.0,     # gain ceiling; MALBIT_AGC_MAX_GAIN_DB
        release_sec: float = 1.5,      # time constant for gain INCREASE (slow)
        attack_sec: float = 0.15,      # time constant for gain DECREASE (fast)
        gate_floor: float = 0.0010,    # below this a chunk is silence/noise → hold gain
                                       # (well under real far-field speech ~0.015 / −36 dB,
                                       # above digital-silence noise, so quiet speech is
                                       # still amplified but pure hiss is not)
        sample_rate: int = 16000,
        limit_peak: float = 0.98,      # never let gain*peak exceed this
    ):
        self.target_rms = float(target_rms)
        self.max_gain = 10.0 ** (float(max_gain_db) / 20.0)
        self.release_sec = float(release_sec)
        self.attack_sec = float(attack_sec)
        self.gate_floor = float(gate_floor)
        self.sr = int(sample_rate)
        self.limit_peak = float(limit_peak)
        self.reset()

    def reset(self):
        self._gain = 1.0
        self._noise = self.gate_floor

    @property
    def gain_db(self) -> float:
        return 20.0 * math.log10(max(self._gain, 1e-9))

    def process(self, chunk: np.ndarray) -> np.ndarray:
        if chunk is None or len(chunk) == 0:
            return chunk
        chunk = np.asarray(chunk, dtype=np.float32)
        rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
        dur = len(chunk) / self.sr

        if rms < max(self.gate_floor, self._noise * 3.0):
            # Silence / stationary noise: track the noise floor, HOLD the gain
            # (never amplify a noise-only chunk up to target — that destroys SNR
            # and lifts hiss between utterances).
            self._noise = 0.95 * self._noise + 0.05 * rms
            desired = self._gain
        else:
            # Speech-ish chunk: gain >= 1.0 always (amplifier, never attenuator).
            desired = min(self.max_gain, max(1.0, self.target_rms / max(rms, 1e-6)))

        # Asymmetric exponential smoothing toward the desired gain.
        tc = self.release_sec if desired > self._gain else self.attack_sec
        alpha = 1.0 - math.exp(-dur / tc) if tc > 0 else 1.0
        self._gain += alpha * (desired - self._gain)

        # Pre-emptive limiter: instant attack so amplification never clips.
        peak = float(np.max(np.abs(chunk))) if chunk.size else 0.0
        if self._gain * peak > self.limit_peak:
            self._gain = self.limit_peak / max(peak, 1e-6)
        self._gain = max(1.0, self._gain)  # keep it an amplifier after limiting

        out = (chunk * self._gain).astype(np.float32)
        return np.clip(out, -self.limit_peak, self.limit_peak)
