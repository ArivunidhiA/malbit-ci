"""Silero v6.2.3, direct single-thread CPU ONNX; never imports torch.

Model interface follows the pinned upstream OnnxWrapper at
snakers4/silero-vad@5cd7945676eb32225748052e2e6a0580e4686a08.
Only 16 kHz mono 512-sample windows are admitted by this app adapter.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from utterance_chunker import endpoint_silence_ms

SAMPLE_RATE = 16000
WINDOW = 512


@dataclass(frozen=True)
class _CountedSegment:
    # Existing gate consumers read len(segment.samples), never segment audio.
    # Store a range rather than retaining another copy of private PCM.
    samples: range


class SileroV6Detector:
    def __init__(self, model_path=None, *, threshold=.42, keep_threshold=.22,
                 min_silence_duration=.4, session=None):
        if session is None:
            from model_access_policy import refuse_real_model
            from integrity import verify_known_model
            refuse_real_model("Silero VAD v6.2.3", str(model_path))
            verify_known_model(str(model_path))
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.inter_op_num_threads = 1
            options.intra_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(model_path), sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        else:
            self.session = session
        self.threshold = float(threshold)
        self.keep_threshold = min(float(keep_threshold), self.threshold)
        self.min_silence_duration = float(min_silence_duration)
        self.reset()

    def reset(self):
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._segments = deque()
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0
        self._endpoint_ms = None

    def set_endpoint_context(self, language, committed_text, pending_text=""):
        self._endpoint_ms = endpoint_silence_ms(language, committed_text, pending_text)
        return self._endpoint_ms

    def accept_waveform(self, window):
        samples = np.asarray(window, dtype=np.float32)
        if samples.shape != (WINDOW,) or not np.isfinite(samples).all():
            raise ValueError("Silero v6 expects 512 finite float32 mono samples")
        inputs = np.concatenate((self._context, samples[None]), axis=1)
        probability, state = self.session.run(None, {
            "input": inputs, "state": self._state,
            "sr": np.array(SAMPLE_RATE, dtype=np.int64),
        })
        self._state = state
        self._context = inputs[:, -64:].copy()
        score = float(np.asarray(probability).reshape(-1)[0])
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Silero returned an invalid probability")
        threshold = self.keep_threshold if self._in_speech else self.threshold
        if score >= threshold:
            self._in_speech = True
            self._speech_samples += self._silence_samples + WINDOW
            self._silence_samples = 0
        elif self._in_speech:
            self._silence_samples += WINDOW
            grace_ms = (self._endpoint_ms if self._endpoint_ms is not None
                        else self.min_silence_duration * 1000)
            if self._silence_samples * 1000 >= grace_ms * SAMPLE_RATE:
                self.flush()

    def flush(self):
        if self._in_speech and self._speech_samples >= .1 * SAMPLE_RATE:
            self._segments.append(_CountedSegment(range(self._speech_samples)))
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0

    def is_speech_detected(self):
        return self._in_speech

    def empty(self):
        return not self._segments

    @property
    def front(self):
        return self._segments[0]

    def pop(self):
        self._segments.popleft()
