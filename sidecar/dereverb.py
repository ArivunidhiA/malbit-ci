"""WPE (Weighted Prediction Error) dereverberation for the STT/VAD path
(catalog item 51, MASTER_CHECKLIST_2026-08-06.md "C — Accuracy" #51).

MALBIT_DEREVERB (default off): decision 48 pins this product's ONLY supported
capture condition as the built-in laptop mic in a real meeting room ("No one
is going to have an $80 mic in meetings ... the laptop mic and how much we
heard is what the real-life scenario is"). A real room adds reverberant
reflections on top of whatever additive noise it also adds; GTCRN and DPDFNet
(sidecar/enhance.py) both target the additive-noise half of that problem.
WPE targets the OTHER half: it models captured speech as a clean signal
convolved with a room's late reverberant tail, estimates a per-frequency-bin
linear-prediction filter from the signal's own recent history, and subtracts
the *predictable* (late-reverb) component — a fundamentally different
mechanism from a denoiser, so this is evaluated as an independent candidate
rather than folded into MALBIT_ENHANCE.

RUNTIME: `nara_wpe` (MIT license, github.com/fgnt/nara_wpe, PyPI verified
2026-08-19) — pure numpy/scipy/bottleneck (BSD), no new heavyweight runtime,
CPU-only, fully offline (no network access, no model weights: WPE is a
classical DSP/statistical algorithm, not a neural net — nothing to vendor or
license-check beyond the nara_wpe package itself). Imported lazily so a
missing dependency never breaks startup, matching enhance.py's convention.

STREAMING DESIGN (read before changing): WPE needs several hundred ms to
~1-2s of signal history to estimate a stable per-frequency-bin prediction
filter — a bare 40ms chunk carries no usable statistics. A block-buffered
design (accumulate N seconds, run WPE once, hand back the result on LATER
calls) was considered and rejected: this pipeline's decode-view contract is
"process(chunk) returns exactly len(chunk) samples, in order, every call"
(see enhance.py; Pipeline.ingest() relies on it to keep audio_q and the raw
gate view sample-aligned). Given that contract, the total samples emitted
after any N calls is mathematically forced to equal the total samples
received after those N calls — there is no room for a standing delay buffer
to open up without either dropping, stalling, or re-emitting audio, all of
which are unacceptable to this project's audio-loss discipline. So this
implementation instead keeps a bounded ROLLING window of trailing dry
history and re-estimates the WPE filter fresh on every `process()` call, each
time returning only the newly-available tail (the portion aligned with the
chunk just appended). This is CAUSAL (no lookahead), trivially loss-free and
duplication-free (nothing is ever queued for later; every call is
self-contained), and real-time-capable in isolation (see the CPU cost note
below) — its cost is CPU (recomputing over the whole rolling window on every
call), not correctness. Measured directly against a real chunk-by-chunk
40ms-cadence replay (2026-08-19, this machine): ~12ms mean per call against a
1.0 s rolling window, comfortably under the 40ms/chunk real-time budget per
call, but a genuine ~30% of one CPU core CONTINUOUSLY while the flag is on —
report this honestly in any promotion decision; it is materially heavier than
GTCRN's "<2% of one core" or DPDFNet's ~12% (see enhance.py).

Inserted in Pipeline.ingest() BEFORE MALBIT_ENHANCE (denoise) and BEFORE
MALBIT_AGC, decode-view-only, exactly like enhance.py: recordings and every
acoustic gate stay on native raw capture regardless of this flag
(MALBIT_ACOUSTIC_GATE_VIEW=raw — see docs/CONTRACTS.md). WPE-before-denoise
matches the standard dereverberation-then-enhancement ordering in the
literature: WPE's linear-prediction model is estimated from the captured
signal's own statistics, and running a nonlinear denoiser first would distort
those statistics before WPE ever sees them.

CRITICAL SAFETY PROPERTY (mirrors enhance.py): during the cold-start window
(less than min_context_sec of rolling history collected — true at the start
of every session, since Dereverber.reset() runs once per Pipeline.start(),
not per utterance) `process()` returns the input UNCHANGED — identity, never
raises, never fabricates content it has no basis for.
"""
import numpy as np

SAMPLE_RATE = 16000
_STFT_SIZE = 512     # 32 ms window @ 16 kHz
_STFT_SHIFT = 128     # 8 ms hop
_DEFAULT_TAPS = 10
_DEFAULT_DELAY = 3
_DEFAULT_ITERATIONS = 3
_DEFAULT_CONTEXT_SEC = 1.0
_DEFAULT_MIN_CONTEXT_SEC = 0.5


def enabled(mode: str = "off") -> bool:
    return mode == "wpe"


class Dereverber:
    """Per-channel WPE dereverberation. `factory` is injectable so tests run
    without nara_wpe (pass a callable `history_f64_array -> same-length
    processed_f64_array`). `process(chunk)` returns a float32 array of the
    SAME length as its input (dry/wet mixed); `reset()` clears the rolling
    history (call once per session, matching enhance.Enhancer's own
    per-session — not per-utterance — reset cadence)."""

    def __init__(self, taps: int = _DEFAULT_TAPS, delay: int = _DEFAULT_DELAY,
                 iterations: int = _DEFAULT_ITERATIONS,
                 context_sec: float = _DEFAULT_CONTEXT_SEC,
                 min_context_sec: float = _DEFAULT_MIN_CONTEXT_SEC,
                 dry_wet: float = 1.0, factory=None):
        self.dry_wet = float(np.clip(dry_wet, 0.0, 1.0))
        self.taps = taps
        self.delay = delay
        self.iterations = iterations
        self.context_samples = max(1, int(context_sec * SAMPLE_RATE))
        self.min_context_samples = max(1, int(min_context_sec * SAMPLE_RATE))
        self.available = False
        self._history = np.zeros(0, dtype=np.float64)
        self._run = factory
        if factory is None:
            try:
                self._run = _make_wpe_runner(taps, delay, iterations)
                self.available = True
            except Exception as e:
                print(f"[dereverb] unavailable ({e}) — passthrough (raw audio to STT)", flush=True)
                self._run = None
        else:
            self.available = True

    def reset(self):
        self._history = np.zeros(0, dtype=np.float64)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        if not self.available or chunk is None or len(chunk) == 0:
            return chunk
        try:
            chunk32 = np.ascontiguousarray(chunk, dtype=np.float32)
            n = len(chunk32)
            self._history = np.concatenate([self._history, chunk32.astype(np.float64)])
            if len(self._history) > self.context_samples:
                self._history = self._history[-self.context_samples:]
            if len(self._history) < self.min_context_samples:
                return chunk32  # cold start: not enough context to fit a filter yet
            processed = np.asarray(self._run(self._history), dtype=np.float32)
            # Length-align (STFT/ISTFT framing can return a slightly
            # different sample count than the input window): pad/truncate to
            # the history length first, exactly like enhance.py's own chunk
            # alignment, THEN take the tail matching this call's chunk.
            hist_len = len(self._history)
            if len(processed) < hist_len:
                processed = np.concatenate(
                    [processed, np.zeros(hist_len - len(processed), dtype=np.float32)])
            elif len(processed) > hist_len:
                processed = processed[:hist_len]
            wet = processed[-n:]
            if self.dry_wet >= 1.0:
                return wet.astype(np.float32)
            return (self.dry_wet * wet + (1.0 - self.dry_wet) * chunk32).astype(np.float32)
        except Exception as e:
            print(f"[dereverb] error ({e}) — passthrough this chunk", flush=True)
            return chunk


def _make_wpe_runner(taps: int, delay: int, iterations: int):
    """Build the real nara_wpe-backed runner. Raises if nara_wpe is not
    installed -> caller degrades to passthrough. Lazy import so a missing
    dependency never breaks sidecar startup (matches enhance.py's sherpa_onnx
    import convention)."""
    from nara_wpe.utils import istft, stft
    from nara_wpe.wpe import wpe as _wpe

    def _run(history: np.ndarray) -> np.ndarray:
        # Shape convention verified directly against nara_wpe's own offline
        # example (fgnt/nara_wpe examples/WPE_Numpy_offline.ipynb, 2026-08-19):
        # stft(y) -> (D, T, F); .transpose(2, 0, 1) -> (F, D, T) for wpe();
        # wpe() output .transpose(1, 2, 0) -> (D, T, F) for istft().
        y = history[None, :]  # (D=1, T) single channel — this product has one mic
        Y = stft(y, size=_STFT_SIZE, shift=_STFT_SHIFT).transpose(2, 0, 1)
        Z = _wpe(Y, taps=taps, delay=delay, iterations=iterations,
                  statistics_mode="full").transpose(1, 2, 0)
        z = istft(Z, size=_STFT_SIZE, shift=_STFT_SHIFT)
        return np.asarray(z[0], dtype=np.float32)

    # Fail fast here (not at first process() call) if the import is broken,
    # e.g. a partial install — run a 1-frame smoke call so `available` is
    # trustworthy the moment the constructor returns.
    _probe = np.zeros(_STFT_SIZE * 4, dtype=np.float64)
    _run(_probe)
    return _run


_DEREVERBER: dict = {}


def get_dereverber(channel: str = "mic") -> Dereverber:
    """One dereverber per channel (rolling history must not cross channels)."""
    if channel not in _DEREVERBER:
        dry_wet = 1.0
        _DEREVERBER[channel] = Dereverber(dry_wet=dry_wet)
    return _DEREVERBER[channel]
