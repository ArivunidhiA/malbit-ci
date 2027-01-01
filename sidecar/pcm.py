"""Canonical mono 16 kHz signed-16 PCM carried through the live audio path.

Native helpers already produce s16le.  Keeping those bytes authoritative until
the ASR boundary avoids the former s16 -> float32 -> s16 requantization in the
recorder and Apple-draft paths.  ``float32`` is computed lazily once and cached;
it deliberately uses the historical ``/ 32768.0`` conversion so Whisper/VAD
receive exactly the same values as before this container was introduced.
"""
from __future__ import annotations

import numpy as np


class CanonicalPCM16:
    """Immutable-by-contract s16le samples with one cached ASR float view."""

    __slots__ = ("_samples", "_bytes", "_float32")

    def __init__(self, pcm: bytes | bytearray | memoryview | np.ndarray):
        if isinstance(pcm, np.ndarray):
            samples = np.asarray(pcm)
            if samples.dtype.kind != "i" or samples.dtype.itemsize != 2:
                raise TypeError("canonical PCM array must contain signed 16-bit samples")
            samples = np.ascontiguousarray(samples, dtype="<i2")
            raw = samples.tobytes()
            # Back the public sample view with the same immutable bytes returned
            # to disk/draft consumers, preventing accidental in-place mutation.
            self._bytes = raw
            self._samples = np.frombuffer(raw, dtype="<i2")
        else:
            raw = bytes(pcm)
            if len(raw) % 2:
                raise ValueError("canonical s16le PCM has an odd byte count")
            self._bytes = raw
            self._samples = np.frombuffer(raw, dtype="<i2")
        self._float32: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self._samples.size)

    @property
    def samples(self) -> np.ndarray:
        """Read-only signed-16 sample view."""
        return self._samples

    @property
    def bytes(self) -> bytes:
        """Byte-identical native s16le payload."""
        return self._bytes

    @property
    def float32(self) -> np.ndarray:
        """Historical ASR representation, allocated no more than once."""
        if self._float32 is None:
            self._float32 = self._samples.astype(np.float32) / 32768.0
        return self._float32

    def copy(self) -> np.ndarray:
        """Compatibility with pre-container Pipeline doubles.

        Production consumers use the explicit int16/bytes/float32 properties;
        returning a float copy here preserves the old ndarray ``copy`` contract
        for external development adapters without affecting the live path.
        """
        return self.float32.copy()

    def aligned(self, *, drop_samples: int = 0,
                prepend_samples: int = 0) -> "CanonicalPCM16":
        """Apply timeline repair without crossing the float boundary."""
        drop = max(0, int(drop_samples))
        prepend = max(0, int(prepend_samples))
        kept = self._samples[min(drop, len(self)):]
        if not prepend:
            return CanonicalPCM16(kept)
        output = np.empty(prepend + len(kept), dtype="<i2")
        output[:prepend] = 0
        output[prepend:] = kept
        return CanonicalPCM16(output)

    def clipped_count(self, threshold: float = 0.98) -> int:
        """Match the raw clipping monitor without creating a float array."""
        # With the exact /32768 conversion, ceil(threshold * 32768) is the
        # first signed sample counted by the historical float monitor.
        boundary = int(np.ceil(float(threshold) * 32768.0))
        return int(np.count_nonzero(
            (self._samples >= boundary) | (self._samples <= -boundary)
        ))
