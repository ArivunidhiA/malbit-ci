"""Cross-stream echo gate (docs/MEETING_UPGRADE_PLAN_2026-07-08.md U11).

When Meeting mode captures BOTH the physical mic and the system/speaker
audio (U1/U3) and the user is on physical speakers (not headphones), the
meeting audio playing out of the speakers re-enters the mic a few to a few
hundred milliseconds later. Without this gate that acoustic echo gets
transcribed a SECOND time under "You" (mic channel) right after the system
channel already transcribed it under the real remote speaker — a duplicated,
garbled line, and the exact quality problem the project's "must not affect
mic/speaker audio quality" goal calls out.

The gate filters likely echo from the microphone's ASR view. With a confirmed
capture-clock-aligned speaker path it subtracts a direct tap and at most one
reflection. Otherwise it uses short-frame echo rejection. Neither operation
changes the PCM saved to the recording or sent to the audio devices.
"""
import asyncio
from functools import cache
import time

import numpy as np

SAMPLE_RATE = 16000
SHORT_FRAME_SEC = 0.08
SHORT_FRAME_CORRELATION_FLOOR = 0.85


class EchoGate:
    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        buffer_sec: float = 2.5,
        ds_factor: int = 4,
        min_lag_ms: float = 0.0,
        max_lag_ms: float = 450.0,
        corr_threshold: float = 0.5,
        energy_floor: float = 0.003,
    ):
        self.sample_rate = sample_rate
        self.ds_factor = max(1, int(ds_factor))
        self.ds_rate = sample_rate / self.ds_factor
        self.min_lag = max(0, int(min_lag_ms / 1000.0 * self.ds_rate))
        self.max_lag = max(self.min_lag + 1, int(max_lag_ms / 1000.0 * self.ds_rate))
        self.corr_threshold = corr_threshold
        self.energy_floor = energy_floor
        self._max_samples = int(buffer_sec * sample_rate)
        self._buf = np.zeros(0, dtype=np.float32)
        self._system_end: int | None = None
        self._system_update: asyncio.Event | None = None
        self._fit_samples = round(0.4 * sample_rate)
        self._fit_interval = round(0.2 * sample_rate)
        self._fit_max_age = 4 * sample_rate
        self._reset_fit()

    @staticmethod
    @cache
    def prepare():
        """Load the tap fitter ahead of live capture."""
        from scipy.signal import correlate

        return correlate

    def reset(self):
        """Clear the rolling system-audio buffer — call at session start so a
        new meeting never correlates against the previous one's tail."""
        self._buf = np.zeros(0, dtype=np.float32)
        self._system_end = None
        self._reset_fit()
        self._notify_system_update()

    def _notify_system_update(self) -> None:
        if self._system_update is not None:
            self._system_update.set()
            self._system_update = None

    async def wait_for_system_through(self, end_sample: int, *, deadline_ns: int) -> None:
        """Let the active system reference catch up within the caller's existing budget."""
        if self._system_end is None or self._system_end >= end_sample:
            return
        remaining = (deadline_ns - time.monotonic_ns()) / 1e9
        if remaining <= 0:
            return
        try:
            async with asyncio.timeout(remaining):
                while self._system_end is not None and self._system_end < end_sample:
                    if self._system_update is None:
                        self._system_update = asyncio.Event()
                    await self._system_update.wait()
        except TimeoutError:
            pass

    def _reset_fit(self):
        self._mic_end: int | None = None
        self._mic_history = np.empty(0, dtype=np.float32)
        self._echo_taps: tuple[tuple[int, float], ...] = ()
        self._fit_attempt_at = 0
        self._fit_at = 0

    def note_system_audio(self, chunk: np.ndarray, *, start_sample: int | None = None):
        """Feed a chunk of SYSTEM (speaker) channel audio into the rolling
        buffer this gate correlates mic chunks against."""
        if chunk is None or chunk.size == 0:
            return
        if start_sample != self._system_end:
            self._buf = np.zeros(0, dtype=np.float32)
            self._reset_fit()
        self._system_end = None if start_sample is None else start_sample + chunk.size
        self._buf = np.concatenate([self._buf, chunk.astype(np.float32, copy=False)])
        if len(self._buf) > self._max_samples:
            self._buf = self._buf[-self._max_samples:]
        self._notify_system_update()

    def _estimate_taps(self, end: int, system_start: int) -> tuple[tuple[int, float], ...]:
        from scipy import fft

        # Fit against the available prefix during startup rather than
        # waiting for the entire 450 ms lag horizon to fill.
        max_lag = min(self.max_lag * self.ds_factor, end - self._fit_samples - system_start)
        min_lag = self.min_lag * self.ds_factor
        if max_lag < min_lag:
            return ()
        left = end - self._fit_samples - max_lag - system_start
        right = min(self._buf.size, end - min_lag - system_start)
        if left < 0 or right - left < self._fit_samples:
            return ()
        system = self._buf[left:right]
        residual = self._mic_history.copy()
        squared = np.concatenate(([0.0], np.cumsum(system.astype(np.float64) ** 2)))
        powers = squared[self._fit_samples:] - squared[:-self._fit_samples]
        taps = []
        n_fft = fft.next_fast_len(system.size + residual.size - 1, real=True)
        system_spectrum = fft.rfft(system, n_fft)
        # Update from remote-dominated audio. During double-talk keep the
        # most recent confirmed fit instead of adapting to the local voice.
        for tap_index, floor in enumerate((0.9, 0.75)):
            spectrum = system_spectrum * np.conj(fft.rfft(residual, n_fft))
            dots = fft.irfft(spectrum, n_fft)[:powers.size]
            norm = np.sqrt(powers * np.dot(residual, residual))
            scores = np.divide(dots, norm, out=np.zeros_like(dots), where=norm > 0.015)
            if tap_index == 0:
                # GCC-PHAT proposes delay independent of spectral coloration.
                # Correlation below still confirms coupling; phase alone must
                # never authorize suppression of independent near-end speech.
                spectrum /= np.maximum(np.abs(spectrum), 1e-12)
                phat = fft.irfft(spectrum, n_fft)[:scores.size]
                index = int(np.argmax(np.abs(phat)))
                # Reflections and a reference window longer than the probe
                # can smear PHAT. A separately confirmed high-correlation tap
                # remains admissible; neither estimator lowers the safeguard.
                if abs(scores[index]) < floor:
                    index = int(np.argmax(np.abs(scores)))
            else:
                index = int(np.argmax(np.abs(scores)))
            if abs(scores[index]) < floor:
                break
            gain = float(dots[index] / powers[index])
            if abs(gain) > 1.0:
                break
            taps.append((max_lag - index, gain))
            residual -= gain * system[index:index + self._fit_samples]
        return tuple(taps)

    def clean_microphone_audio(
        self, chunk: np.ndarray, *, start_sample: int | None
    ) -> np.ndarray | None:
        """Return a same-length ASR view only while a matched reference is available."""
        if start_sample is None or self._system_end is None:
            return None
        if start_sample != self._mic_end:
            self._reset_fit()
        end = start_sample + chunk.size
        system_start = self._system_end - self._buf.size
        cleaned = None
        if self._echo_taps and end - self._fit_at < self._fit_max_age:
            references = [
                (start_sample - lag - system_start, gain) for lag, gain in self._echo_taps
            ]
            if all(0 <= begin and begin + chunk.size <= self._buf.size for begin, _ in references):
                cleaned = chunk.copy()
                for begin, gain in references:
                    cleaned -= gain * self._buf[begin:begin + chunk.size]
                # A changed speaker path can make a previous fit add echo.
                # Keep the raw frame when subtraction has no useful effect;
                # the caller still receives a continuous microphone view.
                if np.dot(cleaned, cleaned) > 0.98 * np.dot(chunk, chunk):
                    cleaned = chunk
                else:
                    np.clip(cleaned, -1, 1, out=cleaned)
        self._mic_end = end
        self._mic_history = np.concatenate((self._mic_history, chunk))[-self._fit_samples:]
        if self._mic_history.size == self._fit_samples and end - self._fit_attempt_at >= self._fit_interval:
            self._fit_attempt_at = end
            taps = self._estimate_taps(end, system_start)
            if taps:
                self._echo_taps = taps
                self._fit_at = end
        return cleaned

    @staticmethod
    def _rms(x: np.ndarray) -> float:
        if x.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))

    def is_echo(self, mic_chunk: np.ndarray, *, start_sample: int | None = None) -> bool:
        """True if `mic_chunk` looks like an acoustic copy of recent system
        audio rather than the user's own speech."""
        if mic_chunk is None or mic_chunk.size == 0 or self._buf.size == 0:
            return False
        if self._rms(mic_chunk) < self.energy_floor:
            return False  # mic itself is near-silent — nothing to gate
        ds = self.ds_factor
        mic_ds = mic_chunk[::ds].astype(np.float32, copy=False)
        if mic_ds.size < 4:
            return False
        needed_raw = (mic_ds.size + self.max_lag) * ds
        lag_offset = 0
        if start_sample is None:
            window = self._buf[-needed_raw:]
        elif self._system_end is None:
            return False
        else:
            # A transport burst can put either channel ahead on receipt. Search
            # only the reference samples on the microphone's capture clock.
            mic_end = start_sample + mic_chunk.size
            system_start = self._system_end - self._buf.size
            left = min(needed_raw, (mic_end - system_start) // ds * ds)
            right = max(0, (mic_end - self._system_end + ds - 1) // ds * ds)
            if right >= left:
                return False
            window = self._buf[mic_end - left - system_start:mic_end - right - system_start]
            lag_offset = right // ds
        if self._rms(window) < self.energy_floor:
            return False
        sys_ds = window[::ds].astype(np.float32, copy=False)
        if sys_ds.size < mic_ds.size:
            return False  # not enough system history yet to test the full lag range

        mic_c = mic_ds - mic_ds.mean()
        sys_c = sys_ds - sys_ds.mean()
        mic_norm = float(np.linalg.norm(mic_c))
        if mic_norm < 1e-6:
            return False

        # corr[k] = dot(sys_c[k : k+len(mic_c)], mic_c). k near the END of
        # sys_c is "now" (lag ~0); k near the START is the oldest, largest-lag
        # part of the window — so lag (in downsampled samples) = (len(corr)-1-k).
        corr = self.prepare()(sys_c, mic_c, mode="valid", method="fft")
        if corr.size == 0:
            return False
        lags = lag_offset + (corr.size - 1) - np.arange(corr.size)
        in_range = (lags >= self.min_lag) & (lags <= self.max_lag)
        if not np.any(in_range):
            return False

        win_len = mic_c.size
        sq = sys_c.astype(np.float64) ** 2
        cumsum = np.concatenate([[0.0], np.cumsum(sq)])
        sys_energy = cumsum[win_len:] - cumsum[: cumsum.size - win_len]
        sys_norm = np.sqrt(np.maximum(sys_energy, 1e-12))
        normalized = corr / (sys_norm * mic_norm + 1e-9)

        # A capture path can invert polarity while retaining the same speech.
        best = float(np.max(np.abs(normalized[in_range])))
        threshold = self.corr_threshold
        # Short voiced frames can share a pitch even during independent speech.
        # Require a close acoustic match before discarding any of that audio.
        if mic_chunk.size < SHORT_FRAME_SEC * self.sample_rate:
            threshold = max(threshold, SHORT_FRAME_CORRELATION_FLOOR)
        return best >= threshold
