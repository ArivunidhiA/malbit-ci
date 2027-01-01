"""Real signal-detection for a dual (mic+system) meeting session's system
channel.

RE_[omitted]_2026-07-27 ("automatic mode detection is not signal detection"):
Meeting mode is, and must remain, a user declaration (see the frontend's
src/lib/captureMode.ts) — a helper launch/connection proves availability,
never speech content, and must never be fed back into mode selection. That
invariant is unchanged by this module.

What was missing is any LIVE check of whether the declared dual session's
system channel ever actually carries audio. Without one, a genuinely quiet
in-room "Meeting" session ran a full second Whisper/VAD/Ollama pipeline for
its entire duration on a channel that never had anything on it — real
double resource usage with no benefit.

This module measures system audio in bounded windows. The acoustic verdict
describes speech evidence. A separate exact-zero observation lets transport
skip extended digital silence while forwarding a new nonzero frame immediately.
"""

from __future__ import annotations

import numpy as np

from vad import SAMPLE_RATE, analyze_voiced_audio


class SystemSignalMonitor:
    """Sample-count-driven (not wall-clock) bounded-window signal detector.

    Accumulates raw system-channel audio into fixed-size windows and runs
    `analyze_voiced_audio` — the same acceptance gate used to admit a real
    utterance for final ASR — over each completed window. Sample-count
    driven so behavior is deterministic under test and immune to scheduling
    [omitted]ter: it produces exactly one verdict per `window_sec` seconds of
    ACTUAL audio received, never per wall-clock timer tick.

    Deliberately keeps running for the whole session, not just once at
    startup: a later window that [omitted]S show real signal flips the verdict
    back to "signal", so a system channel that starts quiet and later
    carries real speech is never permanently discarded.
    """

    def __init__(self, window_sec: float = 8.0, sample_rate: int = SAMPLE_RATE):
        self.window_samples = max(1, int(window_sec * sample_rate))
        self.sample_rate = sample_rate
        self._buf: list[np.ndarray] = []
        self._buf_len = 0
        self.windows_checked = 0
        self.last_gate: dict | None = None
        self.last_window_is_digital_silence = False

    def feed(self, audio: np.ndarray) -> str | None:
        """Feed newly-arrived raw system-channel audio (float32, any length).

        Returns "signal" the instant a completed window is accepted as real
        voiced audio, "silence" the instant a completed window is rejected,
        or None while a window is still accumulating (no verdict yet, so the
        caller's previous verdict — if any — should keep applying).
        """
        if audio is None or len(audio) == 0:
            return None
        self._buf.append(np.asarray(audio, dtype=np.float32))
        self._buf_len += len(audio)
        if self._buf_len < self.window_samples:
            return None
        joined = np.concatenate(self._buf) if len(self._buf) > 1 else self._buf[0]
        window = joined[: self.window_samples]
        leftover = joined[self.window_samples:]
        self._buf = [leftover] if leftover.size else []
        self._buf_len = int(leftover.size)
        self.windows_checked += 1
        self.last_window_is_digital_silence = not window.any()
        gate = analyze_voiced_audio(window)
        self.last_gate = gate
        return "signal" if gate.get("accepted") else "silence"
