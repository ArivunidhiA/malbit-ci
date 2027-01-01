"""Streaming speech enhancement (denoise) for the STT/VAD path (V27, Meeting
Plan V2 — see docs/research/2026-07-14/06-capture-screen-ui.md §A2).

MALBIT_ENHANCE (default off): far-field reverberant capture reaches the pipeline
noisy, which both starves Whisper and makes the Silero gate's per-frame
probabilities dip into its blind spot. GTCRN (23.7 K params, native 16 kHz, <2%
of one core) strips room noise/hiss so the gate can go BACK UP toward 0.5 and
Whisper's front-end sees cleaner speech — a strictly better operating point than
the threshold-lowering that shipped. GTCRN's own real A/B (2026-07-17,
re-confirmed far-field 2026-08-19) measured net HARM and stays off; see
`MALBIT_ENHANCE=dpdfnet` below for the second, independently-measured backend
(catalog item 49) added alongside it behind the same flag family.

Runs via sherpa-onnx's speech-denoiser (already a dependency). GTCRN is a
registered bundled model; DPDFNet remains a locally opted-in experiment outside
the production model catalog while its NO-GO stands. Inserted in Pipeline.ingest() AFTER _RECORDER.add_audio() and
BEFORE the AGC view, so recordings stay bit-exact raw and every gate/decoder
sees the enhanced view. Degrades to IDENTITY (never raises) when the model or
sherpa is unavailable.

CRITICAL SAFETY PROPERTY: a denoiser REMOVES energy from silence (unlike AGC,
which amplifies it), so enhanced silence is quieter, not louder — it cannot
resurrect the 2026-07-09 silence-hallucination class. The enhanced-silence
regression tests (test_enhance.py) lock this in before any default flip.

BACKEND 2: MALBIT_ENHANCE=dpdfnet (catalog item 49, added 2026-08-19). DPDFNet
("Boosting DeepFilterNet2 via Dual-Path RNN", Ceva-IP, arXiv:2512.16420,
Apache-2.0 code+weights) is the named successor to DeepFilterNet2 the plan
pointed at. The upstream `deepfilternet` PyPI package needs a separate,
undeclared PyTorch runtime for inference (its own README: "Install cpu/cuda
pytorch ... dependency" before `pip install deepfilternet`) — this project has
no torch dependency anywhere in sidecar/requirements-*.txt, so that path was
rejected on dependency-footprint grounds alone without needing a quality
measurement. DPDFNet ships official ONNX weights AND first-class support in
sherpa-onnx==1.13.3 (this project's already-pinned, already-admitted denoiser
runtime — `sherpa_onnx.OfflineSpeechDenoiserDpdfNetModelConfig`, verified
present in the pinned wheel), so it reuses the exact same runtime/process/
integrity story as GTCRN with zero new pip dependencies. One pinned-version
caveat found by direct introspection (not assumed from upstream docs, which
describe a newer sherpa-onnx): the `attenuation_limit_db` constructor kwarg
shown in upstream examples raises TypeError against 1.13.3's actual binding —
omitted here; only `model=` is supported at our pinned version, so the model's
built-in default attenuation is used, unconfigurable, until a future
sherpa-onnx bump.

`dfn` is kept as a value alias for `dpdfnet` (both normalize to the same
backend) — previously `dfn` satisfied `enabled()` but `_build_denoiser()`
ignored the value and always built the GTCRN backend regardless, a latent
mismap nothing could have been relying on (MALBIT_ENHANCE defaults off and no
docs/CONTRACTS.md row ever documented "dfn"; fixed in passing as a strict
correctness fix, not a behavior change to any shipped default).
"""
import os

import numpy as np

SAMPLE_RATE = 16000
_MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
_MODEL_PATH = os.path.join(_MODELS_DIR, "gtcrn_simple.onnx")
_DPDFNET_MODEL_PATH = os.path.join(_MODELS_DIR, "dpdfnet2.onnx")

# MALBIT_ENHANCE value -> backend name. Every value here makes enabled() True;
# _MODEL_PATHS below supplies each backend's default vendored model file.
_BACKEND_ALIASES = {
    "gtcrn": "gtcrn",
    "dpdfnet": "dpdfnet",
    "dfn": "dpdfnet",  # alias — see module docstring "BACKEND 2"
}
_MODEL_PATHS = {
    "gtcrn": _MODEL_PATH,
    "dpdfnet": _DPDFNET_MODEL_PATH,
}


def enabled(backend: str = "off") -> bool:
    return backend in _BACKEND_ALIASES


def _resolve_backend(raw: str = "off") -> str | None:
    """Resolve an explicitly selected backend; enhancement defaults off."""
    return _BACKEND_ALIASES.get(raw)


class Enhancer:
    """Per-channel streaming denoiser. `factory` is injectable so tests run
    without the ONNX model. `process(chunk)` returns a float32 array of the SAME
    length as its input (dry/wet mixed); `reset()` clears streaming state.

    `backend` explicitly selects "gtcrn" or "dpdfnet" ("dfn" is an alias).
    Direct construction defaults to "gtcrn". `model_path` overrides its model
    path for offline tooling and injected tests."""

    def __init__(self, model_path: str | None = None, dry_wet: float = 1.0,
                 factory=None, backend: str | None = None):
        self.dry_wet = float(np.clip(dry_wet, 0.0, 1.0))
        self.available = False
        self._den = None
        self.backend = _resolve_backend(backend) or "gtcrn"
        resolved_path = model_path if model_path is not None else _MODEL_PATHS.get(
            self.backend, _MODEL_PATH)
        self.model_path = resolved_path
        self._make = factory or (lambda: _build_denoiser(resolved_path, self.backend))
        try:
            if factory is None and not os.path.isfile(resolved_path):
                raise FileNotFoundError(resolved_path)
            self._den = self._make()
            self.available = True
        except Exception as e:
            print(f"[enhance] unavailable ({e}) — passthrough (raw audio to STT)", flush=True)
            self._den = None

    def reset(self):
        if self._den is not None:
            try:
                self._den.reset()
            except Exception:
                pass

    def process(self, chunk: np.ndarray) -> np.ndarray:
        if not self.available or chunk is None or len(chunk) == 0:
            return chunk
        try:
            wet = self._run(np.ascontiguousarray(chunk, dtype=np.float32))
            if wet is None or len(wet) == 0:
                return chunk
            # Length-align (a frame-based denoiser may return a slightly
            # different count): pad/truncate to the input length so sample
            # offsets / clip alignment downstream are exactly preserved.
            if len(wet) < len(chunk):
                wet = np.concatenate([wet, chunk[len(wet):]])
            elif len(wet) > len(chunk):
                wet = wet[: len(chunk)]
            if self.dry_wet >= 1.0:
                return wet.astype(np.float32)
            return (self.dry_wet * wet + (1.0 - self.dry_wet) * chunk).astype(np.float32)
        except Exception as e:
            print(f"[enhance] error ({e}) — passthrough this chunk", flush=True)
            return chunk

    def _run(self, chunk: np.ndarray) -> np.ndarray | None:
        """Call the underlying denoiser. Supports the injected-fake shapes
        (.process / plain callable) and sherpa's real OnlineSpeechDenoiser —
        which is ITSELF callable as `den(samples, sample_rate) -> DenoisedAudio`
        (measured against the shipped model; a bare `callable()` check would
        shadow it, which is exactly the bug the first real-model run caught)."""
        den = self._den
        # Duck-typed fakes used in tests.
        if hasattr(den, "process"):
            return np.asarray(den.process(chunk), dtype=np.float32)
        try:
            out = den(chunk, SAMPLE_RATE)
        except TypeError:
            # Single-argument callable (test fakes / other backends).
            return np.asarray(den(chunk), dtype=np.float32)
        samples = getattr(out, "samples", out)
        return np.asarray(samples, dtype=np.float32)


def _build_denoiser(model_path: str, backend: str = "gtcrn"):
    from model_access_policy import refuse_real_model
    refuse_real_model("speech enhancement", model_path)
    # P0-9/integrity (Jul 21 follow-up [omitted]): fail closed on a tampered bundled
    # model before sherpa loads it. Raises -> caller degrades to raw passthrough.
    from integrity import verify_known_model
    verify_known_model(model_path)
    import sherpa_onnx  # lazy so a missing dep never breaks startup
    if backend == "dpdfnet":
        # sherpa_onnx==1.13.3 (pinned): OfflineSpeechDenoiserDpdfNetModelConfig
        # accepts ONLY `model=` at this version — verified by direct
        # introspection against the installed wheel. Upstream examples on a
        # newer sherpa-onnx also pass `attenuation_limit_db`; doing so here
        # raises TypeError (confirmed), so it is deliberately omitted rather
        # than guessed at.
        model_cfg = sherpa_onnx.OfflineSpeechDenoiserModelConfig(
            dpdfnet=sherpa_onnx.OfflineSpeechDenoiserDpdfNetModelConfig(model=model_path),
            num_threads=1,
            provider="cpu",
        )
    else:
        model_cfg = sherpa_onnx.OfflineSpeechDenoiserModelConfig(
            gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=model_path),
            num_threads=1,
            provider="cpu",
        )
    config = sherpa_onnx.OnlineSpeechDenoiserConfig(model=model_cfg)
    return sherpa_onnx.OnlineSpeechDenoiser(config)


_ENHANCER: dict = {}


def get_enhancer(channel: str = "mic") -> Enhancer:
    """One enhancer per channel (streaming state must not cross channels)."""
    if channel not in _ENHANCER:
        dry_wet = 1.0
        _ENHANCER[channel] = Enhancer(dry_wet=dry_wet)
    return _ENHANCER[channel]
