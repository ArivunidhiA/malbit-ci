"""Local-only Rust AEC3 projection bridge; canonical receipts precede this API.

Candidate harnesses may load a sibling library with a matching staged digest.
The digest checks transfer integrity, not authenticity. Production activation
stays disabled until quality, package integrity and signing are admitted.
"""
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

FRAME = 160


class _Telemetry(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in
                ("erle_db", "estimated_delay_ms", "clock_drift_ppm")] + [
        (name, ctypes.c_uint64) for name in ("aec_active", "overruns", "underruns")]


class AudioDsp:
    def __init__(self, library):
        self._library = ctypes.CDLL(str(library))
        self._library.malbit_dsp_new.restype = ctypes.c_void_p
        self._library.malbit_dsp_free.argtypes = [ctypes.c_void_p]
        self._library.malbit_dsp_frame.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_Telemetry)]
        self._library.malbit_dsp_frame.restype = ctypes.c_int32
        self._pointer = None
        self.telemetry = _Telemetry()
        self.reset()

    @classmethod
    def staged(cls, *, candidate=False):
        if not candidate:
            print("[audio-dsp] AEC3 candidate has no release admission; Stage-1 echo gate active", file=sys.stderr)
            return None
        root = Path(__file__).resolve().parent
        try:
            manifest = json.loads((root / "audio-dsp.json").read_text())
            name = {"darwin": "libaudio_dsp.dylib", "win32": "audio_dsp.dll"}.get(
                sys.platform, "libaudio_dsp.so")
            if manifest["library"] != name:
                raise ValueError("staged DSP platform mismatch")
            library = root / name
            if hashlib.sha256(library.read_bytes()).hexdigest() != manifest["sha256"]:
                raise ValueError("staged DSP digest mismatch")
            return cls(library)
        except (OSError, ValueError, KeyError) as exc:
            print(f"[audio-dsp] AEC3 unavailable ({type(exc).__name__}); Stage-1 echo gate active", file=sys.stderr)
            return None

    def reset(self):
        self.close()
        self._pointer = self._library.malbit_dsp_new()
        if not self._pointer:
            raise ValueError("AEC3 initialization failed")
        self.telemetry = _Telemetry()

    def close(self):
        if self._pointer:
            self._library.malbit_dsp_free(self._pointer)
            self._pointer = None

    def process(self, channel, audio, capture_meta):
        if (capture_meta.get("clock") != "wasapi-qpc-100ns"
                or capture_meta.get("capture_time") is None
                or len(audio) % FRAME):
            self.reset()
            return None
        if capture_meta.get("flags", 0) & 2:
            self.reset()
        raw = np.ascontiguousarray(audio, dtype=np.float32)
        if not np.isfinite(raw).all():
            self.reset()
            return None
        output = np.empty_like(raw)
        for offset in range(0, raw.size, FRAME):
            ns = int(capture_meta["capture_time"]) * 100 + offset * 62500
            result = self._library.malbit_dsp_frame(self._pointer,
                1 if channel == "system" else 0, ns,
                raw[offset:].ctypes.data, output[offset:].ctypes.data,
                ctypes.byref(self.telemetry))
            if result:
                print(f"[audio-dsp] AEC3 frame rejected ({result}); resetting to Stage-1", file=sys.stderr)
                self.reset()
                return None
        return output if channel == "mic" else None
