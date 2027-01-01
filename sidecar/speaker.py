"""
On-device speaker tracking with persistent identity.

Uses a CAM++ bilingual (zh/en) speaker-embedding ONNX model via sherpa-onnx to
produce an L2-normalized embedding per utterance, then assigns speakers online
with COSINE similarity. 100% local, zero network at runtime — the ONNX file is
bundled under sidecar/models/ and integrity-verified on load.

Why this replaces the old numpy spectral fingerprint: the hand-rolled pitch/MFCC
fingerprint (plus a language feature folded into identity) was unstable, so one
real speaker was repeatedly minted as 7-8 different speakers. A learned speaker
embedding + cosine similarity with hysteresis/debounce is far more stable and
re-recognizes a returning voice as the same Speaker N.

Public API is unchanged so main.py needs no edits:
  - SpeakerTracker().identify(audio, detected_lang="") -> dict
  - SpeakerTracker().reset()
  - SPEAKER_COLORS

WP-SC1 (2026-08-19 plan 16 §5.6) added two new, additive, opt-in methods that
no existing caller has to touch: SpeakerTracker().add_recent_text(sid, text)
and .get_recent_text(sid) -> list[str], a bounded per-speaker session-local
text buffer for a future speaker-conditioned re-decode (a separate,
not-yet-built work package). See RECENT_TEXT_MAXLEN's comment for its scope.
"""

import collections
import os
import threading
import time as _time

import numpy as np


# 2026-07-26 (design pass): grayscale-only palette (black/grey/white, no hue).
# A linear white-opacity-over-black ramp reserving pure white for the user's
# own mic channel (see main.py's MIC_SPEAKER_COLOR) — speaker NAME is the
# primary identifier in the transcript UI (this color is a secondary cue), so
# 8 legible steps in a narrow, high-contrast band is enough.
SPEAKER_COLORS = [
    # 2026-07-26 (audit UI-04): same 8 grays, reordered into a max-separation
    # interleave so sequentially-minted speakers land on visibly distant
    # shades instead of adjacent (near-indistinguishable at 12px) steps.
    "#F0F0F0",
    "#949494",
    "#D1D1D1",
    "#858585",
    "#E0E0E0",
    "#A3A3A3",
    "#C2C2C2",
    "#B3B3B3",
]

SAMPLE_RATE = 16000

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
SPEAKER_MODEL_FILE = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
# Allow dropping in a stronger embedding model (e.g. wespeaker ResNet34-LM, which
# separates voices better than CAM++ — Phase C) via env, with no code change.
SPEAKER_MODEL_PATH = os.path.join(MODEL_DIR, SPEAKER_MODEL_FILE)

# --- Online manager thresholds (cosine similarity, range [-1, 1]) ---
# Two-threshold hysteresis: assign confidently at/above ASSIGN; only consider a
# brand-new speaker below NEW; in the sticky band between, keep the current
# speaker. Debounce requires consecutive sub-NEW utterances before minting, and
# centroids that drift within MERGE of each other are folded together.
ASSIGN_THRESHOLD = 0.62
NEW_THRESHOLD = 0.45
MERGE_THRESHOLD = 0.90  # was 0.80: 0.80 merged DISTINCT speakers (measured
                        # inter-speaker cosine reached 0.88); 0.90 only folds
                        # genuine duplicates (intra-speaker max ~0.93).
# A match THIS far below NEW is a clearly-different voice (near-orthogonal
# embedding), not a borderline/odd sample. Such an utterance bypasses the
# consecutive-miss debounce and mints immediately. WITHOUT this, two well-
# separated speakers who ALTERNATE never split: each switch resets the
# consecutive-miss counter (the other voice scores >= ASSIGN in between), so the
# 2-in-a-row debounce is never satisfied and both collapse onto one label.
# Set just under NEW so confident strangers bypass debounce. Real meeting
# speakers (far-field, same mic) sit at cosine ~0.25-0.45 to each other, so the
# old 0.25 left the bulk of that range in a dead zone that never split; 0.40
# covers it (Monte-Carlo: ~100% split to 0.40, ~0% same-speaker false splits).
STRONG_NEW_THRESHOLD = 0.40
# Minimum VOICED audio (not raw length) before we trust an utterance enough to
# make/alter an identity decision; shorter clips inherit the last speaker. 0.5s
# (was 1.0): in real meetings 50-70% of turns are sub-1s, so 1.0 silently
# inherited most speech onto Speaker 1; CAM++ is usable down to ~0.5s voiced.
MIN_VOICED_SEC = 0.5
# Consecutive below-NEW utterances required before a new speaker is minted. 2
# (was briefly 1): a single short fragment (e.g. "on") gets a noisy CAM++
# embedding that can dip below NEW even for the CURRENT speaker; 1 minted a
# phantom speaker from it, which then forced a ThoughtAccumulator speaker_change
# flush and fragmented the sentence ("from now" / "on"). A confident DIFFERENT
# voice still splits immediately via STRONG_NEW_THRESHOLD, so 2 only debounces
# the ambiguous band — fixing real 2-person over-counting without hurting splits.
NEW_DEBOUNCE = 2
# Number of shifted cues (RMS ratio, F0 delta, speaking-rate ratio, gap) required
# to mint a new speaker immediately without satisfying the cosine debounce.
# DEFAULT 0 = DISABLED: on REAL distinct voices CAM++ cosine is the reliable cue
# (a new voice mints via strong_new), while these DSP cues also shift within ONE
# person's natural speech across short fragments — which over-split a real
# 2-person meeting into 3. Set MALBIT_EVIDENCE_THRESHOLD=2 to re-enable it for the
# single-synthetic-voice case where timbre cannot separate the speakers.
EVIDENCE_THRESHOLD = 0
# Running-mean centroid window (last N CONFIDENT embeddings only).
CENTROID_WINDOW = 20
# U18 (meeting-upgrade-plan): minting a brand-new speaker is a much more
# consequential decision than assigning to an existing one (it's how "one
# real voice split into 7-8 speakers" over-counting happens), so it gets its
# own, slightly higher voiced-audio floor than the general MIN_VOICED_SEC
# gate above — a marginal 0.5-0.6s clip may inherit the last speaker but
# should not be trusted to START a brand-new identity.
MIN_VOICED_FOR_MINT_SEC = 0.6
# A mint immediately after a genuine speaker switch requires the STRONG
# signal specifically (not the debounce/evidence paths) — guards against
# churn from acoustic settling right after speakers alternate.
MINT_COOLDOWN_SEC = 1.0
# Energy gate for the voiced-duration estimate.
_VOICED_FLOOR = 0.0010

# WP-SC1 (docs/plans/2026-08-19/16-decode-and-speaker-conditioning.md §5.6,
# item #52): cap for each speaker's `recent_text` buffer (see `_handle_miss`
# below). This buffer exists ONLY so a later, speaker-conditioned re-decode
# (WP-SC3, a separate, not-yet-built work package) can bias toward how THIS
# speaker in THIS meeting tends to phrase things — never to identify who the
# speaker is, and never persisted past this SpeakerTracker instance (wiped by
# reset()/_reset_locked() along with the rest of `profiles`; see also Plan
# 13, docs/plans/2026-08-19/13-cross-meeting-memory.md, which this is
# explicitly NOT: no biometric identity, no cross-session persistence).
# 10 matches this same class's existing rms_hist/f0_hist/rate_hist per-speaker
# deques (both created alongside this field in `_handle_miss`) rather than
# inventing a new magnitude — the plan itself only specifies "bounded...
# small" with no measured floor (§5.3: "an unmeasured, provisional floor").
RECENT_TEXT_MAXLEN = 10

# --- WP-D6 (2026-08-17 plan, items 62c/63, Stage 4 live half): cannot-link +
# update-gating in the LIVE tracker. ALL THREE near-diffs (cross-channel/
# crosstalk cannot-link, dual ASSIGN/UPDATE thresholds, mint-on-voiced-share)
# share ONE flag so a replay A/B is clean, matching the plan's explicit
# choice ("one flag for the trio"). Default OFF is BYTE-IDENTICAL to today —
# see _identify_locked's `SPEAKER_V2` branches below. Mechanism-complete,
# flag-off, pending validation on the (not-yet-existing) gold set — same
# posture as every other unpromoted flag in this file. ---
SPEAKER_V2 = False
# Item 2: an utterance ASSIGNS at >= ASSIGN_THRESHOLD (0.62, unchanged) but
# only REFINES the centroid at this higher bar — *chosen 0.72*: midway
# between ASSIGN and the measured intra-speaker max ~0.93 ("clearly this
# voice"), per the plan's cited FluidAudio match-vs-update split. Prevents a
# borderline-but-still-confident assignment from dragging a centroid toward
# a neighboring speaker. MERGE_THRESHOLD stays absolute (untouched by V2 or
# WP-D7 below) — an intra-speaker geometry fact, not a channel fact, per the
# plan's explicit note.
UPDATE_THRESHOLD = 0.72
# Item 3: raise the mint bar to ALSO require the utterance be this fraction
# voiced (not just >= MIN_VOICED_FOR_MINT_SEC of absolute voiced audio) — a
# clip that's mostly silence/noise around one brief fragment should not
# start a brand-new identity even if the fragment alone clears the absolute
# floor. *Chosen 0.60* per the plan's own stated value.
MINT_VOICED_SHARE_THRESHOLD = float(
    '0.60')
# Item 1(a): span-intersection floor (seconds) for the cross-channel
# cannot-link guard — no env name given by the plan (unlike the two
# constants above), so this stays a plain module constant, matching how
# cluster_refine._cannot_link_matrix's own `min_overlap` default is a plain
# constant rather than an env var.
CANNOT_LINK_OVERLAP_SEC = 0.3

# --- WP-D7 (2026-08-17 plan, item 62c, Stage 5): per-session score
# normalization in the live tracker. Its OWN flag (lands after WP-D6 so
# their effects stay separable in scoring, per the plan's explicit
# dependency note) — default OFF is byte-identical. ---
SPEAKER_NORM = False
# Warm-up floor: below this many prior assignment decisions THIS session,
# per-session mean/std are too noisy to trust, so raw absolute thresholds
# apply unchanged regardless of the flag — *n>=8* is the plan's own stated
# value.
NORM_WARMUP_N = 8
# Calibration anchor (plan: "solve z-thresholds from the gold session's
# measured mu,sigma and the shipped constants" so that "flag-on and flag-off
# decisions coincide" on in-distribution audio). NO gold session exists yet
# (eval/diar/gold/ holds only .gitkeep — WP-D1 is unbuilt), so
# MALBIT_SPEAKER_NORM_REF_MU/_REF_SIGMA below are a NEUTRAL PLACEHOLDER
# (mu=0, sigma=1), NOT a real measurement: under that placeholder,
# Z_NEW_THRESHOLD/Z_ASSIGN_THRESHOLD equal NEW_THRESHOLD/ASSIGN_THRESHOLD
# numerically, so a session whose own running (mean, std) of best-match
# scores happens to ALSO be (0, 1) gets IDENTICAL decisions flag-on vs
# flag-off — the calibration PROPERTY the plan asks for, but not yet
# grounded in a real recorded session's distribution. WP-D1/WP-D10 MUST
# replace these two env defaults with the gold session's actual measured
# values before MALBIT_SPEAKER_NORM is ever considered for promotion — do
# not treat the defaults below as validated.
_NORM_REF_MU = 0.0
_NORM_REF_SIGMA = 1.0 or 1.0
Z_NEW_THRESHOLD = (NEW_THRESHOLD - _NORM_REF_MU) / _NORM_REF_SIGMA
Z_ASSIGN_THRESHOLD = (ASSIGN_THRESHOLD - _NORM_REF_MU) / _NORM_REF_SIGMA
# Item 3 (optional, its own env — "same flag" family, independently
# toggleable so WP-D10 can sweep it separately from the z-threshold
# machinery above): subtract the session's running mean embedding before
# cosine comparison — the direct counter to the measured ~61%-shared-
# channel-direction finding. Applies ONLY to the tracker's internal
# matching/centroid decisions (see `_apply_centering`'s docstring) — never
# to the externally-exposed `embedding` result field or `last_embedding`.
SPEAKER_CENTER = False


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two ALREADY L2-normalized vectors."""
    return float(np.dot(a, b))


def _l2_normalize(vec: np.ndarray) -> "np.ndarray | None":
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return None
    return v / n


def _voiced_samples(audio: np.ndarray, frame_ms: int = 30) -> int:
    """Approximate count of voiced samples via a simple energy gate, so the
    min-duration check ignores leading/trailing silence (uses voiced sample
    count, not raw buffer length)."""
    if audio is None or len(audio) == 0:
        return 0
    frame = max(1, int(SAMPLE_RATE * frame_ms / 1000))
    nf = len(audio) // frame
    if nf == 0:
        return 0
    frames = audio[: nf * frame].astype(np.float32).reshape(nf, frame)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    return int(np.count_nonzero(rms > _VOICED_FLOOR) * frame)


def _estimate_f0(
    audio: np.ndarray, sr: int = 16000, *, rms: float | None = None
) -> "float | None":
    """Estimate fundamental frequency (Hz) via autocorrelation in 80-400 Hz.

    Returns None if the clip is too short (<0.1 s), silent, or unvoiced.
    Purely defensive — never raises.
    """
    if audio is None or len(audio) < int(0.1 * sr):
        return None
    try:
        a = np.asarray(audio, dtype=np.float32)
        if rms is None:
            rms = float(np.sqrt(np.mean(a ** 2)))
        if rms < _VOICED_FLOOR:
            return None
        # Lag range for 80-400 Hz
        lag_min = int(sr / 400)
        lag_max = int(sr / 80)
        if lag_min < 0 or lag_max >= len(a):
            return None
        zero_lag = np.correlate(a, a, mode="valid")[0]
        if zero_lag <= 0:
            return None
        # Preserve the direct correlation and its rounding, but calculate
        # only the lags that can contribute to the pitch decision.
        slice_ = np.array([
            np.correlate(a[lag:], a[:len(a) - lag], mode="valid")[0]
            for lag in range(lag_min, lag_max + 1)
        ]) / zero_lag
        peak_index = int(np.argmax(slice_))
        peak_lag = peak_index + lag_min
        if peak_lag <= 0:
            return None
        f0 = float(sr) / float(peak_lag)
        # Sanity: must fall in voiced range; also require a reasonably clear peak
        if f0 < 80 or f0 > 400:
            return None
        if slice_[peak_index] < 0.3:
            return None  # too noisy / unvoiced
        return f0
    except Exception:
        return None


def _relative_maxima(values: np.ndarray, order: int = 2) -> np.ndarray:
    """Return strict relative maxima with SciPy ``argrelmax(mode="clip")`` semantics.

    Speaker tracking used to import the whole SciPy signal package at process
    startup for this one comparison.  The operation is only a conjunction of
    strict comparisons against ``order`` clipped neighbours, so NumPy can
    express it directly without changing edge, plateau, NaN, or dtype
    behaviour.  Keeping this helper separate makes the equivalence contract
    property-testable.
    """
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError("relative-maxima input must be one-dimensional")
    if type(order) is not int or order < 1:
        raise ValueError("relative-maxima order must be a positive integer")
    if values.size == 0:
        return np.empty(0, dtype=np.intp)
    maxima = np.ones(values.size, dtype=bool)
    # Beyond this distance both neighbours are already clipped to an edge.
    max_distance = min(order, max(1, values.size - 1))
    for distance in range(1, max_distance + 1):
        left, right = values[:-distance], values[distance:]
        maxima[:-distance] &= left > right
        maxima[distance:] &= right > left
        maxima[-distance:] &= values[-distance:] > values[-1]
        maxima[:distance] &= values[:distance] > values[0]
        if not maxima.any():
            break
    return np.flatnonzero(maxima)


def _speaking_rate(audio: np.ndarray, sr: int = 16000, frame_ms: int = 30) -> float:
    """Estimate speaking rate as envelope-peak count per second.

    Uses strict relative maxima on a smoothed RMS envelope. Returns 0.0 on edge
    / too-short input. Purely defensive — never raises.
    """
    if audio is None or len(audio) == 0:
        return 0.0
    try:
        a = np.asarray(audio, dtype=np.float32)
        frame = max(1, int(sr * frame_ms / 1000))
        nf = len(a) // frame
        if nf < 3:
            return 0.0
        frames = a[: nf * frame].reshape(nf, frame)
        env = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        # Smooth with a 5-frame Hann window (order=2 neighbour peak on top)
        win_size = min(5, nf)
        if win_size >= 3:
            win = np.hanning(win_size)
            win /= win.sum()
            env = np.convolve(env, win, mode="same")
        peaks = _relative_maxima(env, order=2)
        duration_sec = len(a) / float(sr)
        if duration_sec <= 0:
            return 0.0
        return float(len(peaks)) / duration_sec
    except Exception:
        return 0.0


class _SherpaEmbedder:
    """Lazily-loaded sherpa-onnx speaker-embedding extractor. Returns raw
    (un-normalized) embeddings; SpeakerTracker L2-normalizes them."""

    def __init__(self):
        self._extractor = None
        self._tried = False

    def _ensure(self):
        from model_access_policy import refuse_real_model
        try:
            refuse_real_model("speaker embedding", SPEAKER_MODEL_PATH)
        except RuntimeError as error:
            print(f"[speaker] model use refused; speaker ID degraded: {error}")
            return None

        if self._tried:
            return self._extractor
        self._tried = True
        try:
            import sherpa_onnx
        except Exception as e:
            print(f"[speaker] sherpa-onnx unavailable; speaker ID degraded: {e}")
            return None
        if not os.path.isfile(SPEAKER_MODEL_PATH):
            print(f"[speaker] model missing: {SPEAKER_MODEL_PATH}; speaker ID degraded")
            return None
        try:
            from integrity import verify_dir

            verify_dir(MODEL_DIR)
        except Exception as e:
            print(f"[speaker] model integrity check failed: {e}")
            return None
        try:
            config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=SPEAKER_MODEL_PATH,
                # 2026-07-26 (audit LAT-01): identify() sits on the finalize
                # critical path, single-threaded, fed the full utterance —
                # measured as a duration-linear ~674ms p50 gap. 2 threads
                # roughly halves the CPU CAM++ embed's wall time for free.
                num_threads=2,
                debug=False,
                provider="cpu",
            )
            self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
            print(f"[speaker] embedding extractor ready (dim={self._extractor.dim})")
        except Exception as e:
            print(f"[speaker] failed to load embedding extractor: {e}")
            self._extractor = None
        return self._extractor

    def __call__(self, audio: np.ndarray):
        ext = self._ensure()
        if ext is None or audio is None or len(audio) == 0:
            return None
        try:
            stream = ext.create_stream()
            stream.accept_waveform(SAMPLE_RATE, audio.astype(np.float32))
            stream.input_finished()
            if not ext.is_ready(stream):
                return None
            return np.array(ext.compute(stream), dtype=np.float32)
        except Exception as e:
            print(f"[speaker] embedding compute failed: {e}")
            return None


class SpeakerTracker:
    """Online speaker manager with persistent identity.

    Centroids are running means over the last CENTROID_WINDOW *confident*
    embeddings; ambiguous/short utterances never pollute a centroid. Hysteresis
    + debounce keep one real voice on one label, and near-duplicate centroids
    are periodically merged so accidental splits re-fold into a single speaker.
    """

    def __init__(self, max_speakers: int = 8, embed_fn=None):
        self.max_speakers = max_speakers
        # embed_fn(audio) -> raw embedding (np.ndarray) | None. Injectable so
        # tests can run the full identity logic without the ONNX model.
        self._embed_fn = embed_fn if embed_fn is not None else _SherpaEmbedder()
        # R-15 (QA audit 2026-08-08 N-10): ONE SpeakerTracker instance is shared
        # by BOTH capture pipelines (main.py hands every Pipeline
        # `server.speaker_tracker`), and identify() is a read-modify-write over
        # `profiles` / `last_speaker` / `last_embedding` / the miss-streak and
        # switch-time state machine. It ran with no lock at all, from
        # `asyncio.to_thread` worker threads — so in dual-capture meeting mode
        # two channels could interleave inside the same state machine and
        # corrupt each other's centroids and labels. Reentrant because the
        # internal helpers call each other freely.
        self._lock = threading.RLock()
        self.reset()

    def reset(self):
        with self._lock:
            self._reset_locked()

    def _reset_locked(self):
        # sid -> {"centroid": np.ndarray (L2-normed), "history": list[np.ndarray],
        #         "rms_hist": deque, "f0_hist": deque, "rate_hist": deque}
        self.profiles: dict[str, dict] = {}
        self.count = 0
        self.last_speaker: str = ""
        # V19 (Meeting Plan V2): the L2-normalized embedding of the most recent
        # identify() (or None when no embedding could be computed), so the
        # incremental refiner can re-cluster utterance embeddings without
        # recomputing them. Single-writer (identify runs serially per channel).
        self.last_embedding = None
        self._miss_streak = 0
        self._last_end_t: float = 0.0  # wall-clock seconds; updated after each assign
        self._last_switch_t: float = 0.0  # U18: wall-clock time of the last actual speaker CHANGE

        # --- WP-D6 (MALBIT_SPEAKER_V2) state ---
        # A staged-but-not-yet-applied centroid update: {"sid","emb","weight",
        # "f0","rate","crosstalk"} or None. Resolved (applied or discarded) at
        # the START of the NEXT identify() call, or by mark_last_crosstalk()
        # in between — see _resolve_pending_update_locked / _stage_centroid_update.
        self._pending_update: "dict | None" = None
        # Bounded recent-assignment history for the cross-channel cannot-link
        # guard: [{"channel","sid","start","end"}, ...], newest last. 32 is
        # generously larger than any plausible cross-channel overlap window
        # (a handful of utterances' worth) while staying O(1)-ish to scan.
        self._channel_history: collections.deque = collections.deque(maxlen=32)

        # --- WP-D7 (MALBIT_SPEAKER_NORM) state ---
        # Welford running mean/variance of this session's best-match cosine
        # scores (only ever updated when SPEAKER_NORM is on — see
        # _update_score_stats), consulted once NORM_WARMUP_N decisions exist.
        self._score_n = 0
        self._score_mean = 0.0
        self._score_m2 = 0.0
        # Welford running MEAN EMBEDDING for optional MALBIT_SPEAKER_CENTER
        # centering (its own independent flag — see _apply_centering).
        self._center_mean: "np.ndarray | None" = None
        self._center_n = 0

    # --- embedding ---

    def _embed(self, audio: np.ndarray):
        raw = self._embed_fn(audio)
        if raw is None:
            return None
        return _l2_normalize(raw)

    # --- identity ---

    def identify(self, audio: np.ndarray, detected_lang: str = "", *,
                 channel: str = "", span: "tuple[float, float] | None" = None,
                 crosstalk: bool = False) -> dict:
        """Identify the speaker of an utterance. `detected_lang` is accepted for
        API compatibility but is NOT used for identity (dropping the language
        feature was part of the fix).

        R-15: serialized on `self._lock` (this object is shared across capture
        channels) and the returned dict now carries THIS call's `embedding`.
        Callers used to read `tracker.last_embedding` afterwards, which in dual
        mode could already have been overwritten by the other channel — the
        refiner then clustered channel A's voice under channel B's utterance id
        and broadcast the wrong label for it.

        WP-D6 (2026-08-17 plan, MALBIT_SPEAKER_V2, default off): three
        additional keyword-only args, all optional and safe to never pass —
        no existing caller does, and every one is a no-op whenever the flag
        is off, regardless of what a future caller passes:
          channel/span — this utterance's physical capture channel and
            [start, end] on a shared timebase, for the cross-channel
            cannot-link guard (item 1a: an utterance on one channel cannot
            be assigned a speaker already active on a DIFFERENT channel at
            an overlapping time). Nothing in this repo passes these today;
            wiring a real caller (main.py) is out of THIS change's scope —
            the mechanism is unit-testable in isolation ahead of that.
          crosstalk — True when the caller already knows (synchronously)
            that this utterance overlaps another speaker's speech — gates
            it to assign-only (item 1b): may inherit a label, never mints,
            merges, or updates a centroid. Most real overlap detection
            (MALBIT_OVERLAP_LIVE) resolves ASYNCHRONOUSLY, after the label
            already went out — for that path, use `mark_last_crosstalk()`
            instead (see its docstring), which this method always
            consults first, on every call, independent of THIS call's own
            `crosstalk` value.
        """
        with self._lock:
            self._resolve_pending_update_locked()
            return self._identify_locked(
                audio, channel=channel, span=span,
                crosstalk=bool(crosstalk) and SPEAKER_V2,
            )

    def _identify_locked(self, audio: np.ndarray, channel: str = "",
                         span: "tuple[float, float] | None" = None,
                         crosstalk: bool = False) -> dict:
        now = _time.monotonic()

        # WP-D6 item 1(a): cross-channel cannot-link — an utterance on
        # `channel` that temporally overlaps (span intersection >
        # CANNOT_LINK_OVERLAP_SEC) an utterance already assigned to speaker
        # k on a DIFFERENT channel cannot itself be assigned k. Channel
        # namespaces are already disjoint by WP-D3's design; this is a hard
        # guard rather than a trusted invariant, matching the offline
        # cannot-link's own "assertion more than a decision change" framing.
        #
        # Computed FIRST, ahead of everything below — including the
        # no-embedding and too-little-voiced early returns a few lines down.
        # Regression found 2026-08-20: those two used to hand back
        # `self.last_speaker` completely unconditionally, before this guard
        # was ever computed, so a short/quiet cross-channel bleed clip could
        # still get labeled with a speaker cannot-linked on this
        # channel/span — exactly what this mechanism exists to prevent.
        # Neither early return needs an embedding to consult
        # `_channel_history`, so there's no reason this has to wait.
        cannot_link_ids: set = set()
        if SPEAKER_V2 and channel and span is not None:
            s0, s1 = span
            for entry in self._channel_history:
                if entry["channel"] and entry["channel"] != channel and entry["sid"]:
                    overlap = min(s1, entry["end"]) - max(s0, entry["start"])
                    if overlap > CANNOT_LINK_OVERLAP_SEC:
                        cannot_link_ids.add(entry["sid"])
        safe_last_speaker = (
            self.last_speaker if self.last_speaker not in cannot_link_ids else ""
        )
        # A generic placeholder that is guaranteed to never collide with any
        # REAL (ever-assigned) speaker id, cannot-linked or not: `self.count`
        # only advances when `_handle_miss` actually mints a profile (see
        # below), so "Speaker {count+1}" has never been handed out yet and
        # therefore can never appear in `cannot_link_ids` (which only ever
        # contains ids pulled from `_channel_history`, itself only ever
        # populated with real, previously-assigned sids). Used instead of a
        # hardcoded "Speaker 1" — that literal can itself be the very id
        # this call is cannot-linked against.
        fresh_placeholder = f"Speaker {self.count + 1}"

        def _record_channel_history(sid: str) -> None:
            # See the tail of this method for the normal-path equivalent —
            # kept in sync so a later cannot-link decision has evidence of
            # this channel's activity during this window even when THIS
            # call took an early-return path below.
            if SPEAKER_V2 and channel:
                self._channel_history.append({
                    "channel": channel, "sid": sid,
                    "start": span[0] if span else now, "end": span[1] if span else now,
                })

        emb = self._embed(audio)
        # V19: exposed for the incremental refiner — ALWAYS the raw,
        # uncentered embedding (see _apply_centering's docstring: WP-D7
        # centering must never leak into this externally-visible contract).
        self.last_embedding = emb
        if emb is None:
            # No embedding (silence / model unavailable): inherit last
            # speaker — unless that speaker is cannot-linked on this
            # channel/span, in which case there is nothing safe to inherit.
            sid = safe_last_speaker or fresh_placeholder
            _record_channel_history(sid)
            return self._result(sid, 0.0, is_new=False,
                                provisional=True, embedding=None)

        voiced = _voiced_samples(audio)
        if voiced < int(MIN_VOICED_SEC * SAMPLE_RATE) and self.last_speaker:
            # Too little voiced audio to decide: inherit (same cannot-link
            # exception as above), and DO NOT update the centroid with this
            # ambiguous embedding.
            sid = safe_last_speaker or fresh_placeholder
            _record_channel_history(sid)
            return self._result(sid, 0.0, is_new=False, provisional=True,
                                embedding=emb)

        # Weight this embedding's centroid contribution by utterance RMS: close-mic
        # (loud) samples are reliable; far-field (quiet) samples make the same
        # speaker look different and must not drag the centroid (diarization Cause 2).
        samples = audio.astype(np.float32, copy=False)
        rms = np.sqrt(np.mean(samples ** 2))
        weight = float(rms + 1e-9)

        # Multi-factor DSP features for evidence voting
        f0 = _estimate_f0(samples, rms=float(rms))
        rate = _speaking_rate(samples)
        gap_sec = now - self._last_end_t if self._last_end_t > 0.0 else 0.0
        voiced_sec = voiced / SAMPLE_RATE
        # WP-D6 item 3: fraction of the CLIP (not just its voiced count)
        # that is voiced — 1.0 (never gates anything) unless V2 is on.
        total_sec = len(audio) / float(SAMPLE_RATE) if len(audio) else 0.0
        voiced_share = (voiced_sec / total_sec) if total_sec > 0 else 1.0
        prev_speaker = self.last_speaker  # U18: captured BEFORE mutation, to detect a real switch

        # WP-D7 item 3: optionally compare/store in a per-session mean-
        # centered embedding space (see _apply_centering's docstring — a
        # no-op unless MALBIT_SPEAKER_CENTER=1).
        match_emb = self._apply_centering(emb)

        # WP-D7 items 1-2: z-relative ASSIGN/NEW thresholds once this
        # session's running best-match-score stats have warmed up (n >=
        # NORM_WARMUP_N); raw thresholds (byte-identical to pre-WP-D7
        # behavior) otherwise, and always when the flag is off.
        norm_active = (SPEAKER_NORM and self._score_n >= NORM_WARMUP_N
                       and self._score_std > 1e-9)
        if norm_active:
            new_thr, assign_thr = Z_NEW_THRESHOLD, Z_ASSIGN_THRESHOLD
        else:
            new_thr, assign_thr = NEW_THRESHOLD, ASSIGN_THRESHOLD

        best_id, best_sim = self._best_match(match_emb, exclude=cannot_link_ids or None)
        decision_sim = (
            (best_sim - self._score_mean) / self._score_std if norm_active else best_sim
        )
        if SPEAKER_NORM and best_id is not None:
            self._update_score_stats(best_sim)  # causal: never includes THIS decision
        # WP-D6 item 1(a): every OTHER fallback path below that would
        # otherwise inherit `self.last_speaker` unconditionally (sticky
        # band, crosstalk-assign-only, _handle_miss's own inherit-on-miss)
        # must ALSO honor cannot-link — `_best_match`'s `exclude` only
        # protects the CONFIDENT-match search above it. A cannot-linked
        # last_speaker is treated as "nothing to fall back on", the same
        # state as the very first utterance of a session. `safe_last_speaker`
        # was already computed at the top of this method (ahead of the
        # early returns above) — reused here as-is; nothing between there
        # and here mutates `self.last_speaker`.

        # V18 (Meeting Plan V2): a label is only NON-provisional when it came
        # from a confident direct match (>= ASSIGN_THRESHOLD). The sticky-band
        # (ambiguous, inherits without updating the centroid) and miss/mint
        # paths are all best-effort guesses that the offline diarization pass
        # (or the eventual registry) may correct — the HUD renders provisional
        # labels dimmed so the room knows not to fully trust them yet.
        if best_id is not None and decision_sim >= assign_thr:
            self._miss_streak = 0
            if SPEAKER_V2:
                # WP-D6 item 2: dual thresholds — assigns confidently at
                # ASSIGN, but only REFINES the centroid at the higher
                # UPDATE_THRESHOLD, and never at all when this utterance is
                # itself crosstalk (item 1b). Compared against the RAW
                # best_sim, not the (possibly z-relative) decision_sim —
                # UPDATE_THRESHOLD is an intra-speaker geometry bar, same
                # spirit as MERGE_THRESHOLD staying absolute.
                if not crosstalk and best_sim >= UPDATE_THRESHOLD:
                    self._stage_centroid_update(best_id, match_emb, weight, f0, rate)
            else:
                self._update_centroid(best_id, match_emb, weight, f0, rate)
            self._last_end_t = now
            sid, is_new, conf = best_id, False, best_sim
            provisional = False
        elif best_id is not None and decision_sim >= new_thr:
            # Sticky band: ambiguous match — keep the current/last speaker and do
            # not update the centroid (avoid drift from a borderline sample).
            self._miss_streak = 0
            self._last_end_t = now
            sid = safe_last_speaker or best_id
            is_new, conf = False, best_sim
            provisional = True
        elif crosstalk and safe_last_speaker:
            # WP-D6 item 1(b): assign-only — a crosstalk-flagged utterance
            # that does not clear NEW_THRESHOLD against any existing
            # profile inherits the current speaker rather than being handed
            # to _handle_miss, which could mint a brand-new identity from
            # what may well be someone else's overlapping speech.
            self._last_end_t = now
            sid, is_new, conf = safe_last_speaker, False, max(best_sim, 0.0)
            provisional = True
        else:
            sid, is_new, conf = self._handle_miss(
                match_emb, best_id, best_sim, weight, f0, rate, gap_sec, voiced_sec,
                voiced_share=voiced_share, last_speaker_override=safe_last_speaker,
            )
            self._last_end_t = now
            provisional = True

        # Push DSP features into the assigned profile's history on every assignment
        if sid in self.profiles:
            prof = self.profiles[sid]
            prof["rms_hist"].append(weight)
            if f0 is not None:
                prof["f0_hist"].append(f0)
            prof["rate_hist"].append(rate)

        if not crosstalk:
            # WP-D6 item 1(b): a crosstalk utterance may not trigger MERGE.
            self._maybe_merge()
        # U18: only a genuine switch (not merely re-confirming the same
        # speaker) starts the mint cooldown clock.
        if prev_speaker and sid != prev_speaker:
            self._last_switch_t = now
        self.last_speaker = sid
        if SPEAKER_V2 and channel:
            self._channel_history.append({
                "channel": channel, "sid": sid,
                "start": span[0] if span else now, "end": span[1] if span else now,
            })
        return self._result(sid, conf, is_new, provisional=provisional, embedding=emb)

    def peek_last(self) -> dict:
        """Read-only: the last assigned speaker (label + color) WITHOUT touching
        the embedding model or the identity state machine. Used for the live
        commit-time preview label; the authoritative assignment happens at EOS in
        identify(). Calling identify() at commit time instead would mutate
        last_speaker / miss_streak on a short, unreliable buffer and bias the
        real EOS decision (cause of the '1 speaker' collapse). Always
        provisional — it's a peek at a decision made about a PRIOR utterance,
        never a confirmation of this one."""
        with self._lock:
            return self._result(self.last_speaker or "Speaker 1", 0.0, is_new=False,
                                provisional=True)

    def _best_match(self, emb: np.ndarray, exclude: "set | None" = None):
        """WP-D6 item 1(a): `exclude` (a set of speaker ids) is consulted
        only by the cross-channel cannot-link guard; every existing caller
        passes nothing, in which case this is byte-identical to before."""
        best_id, best_sim = None, -1.0
        for sid, prof in self.profiles.items():
            if exclude and sid in exclude:
                continue
            sim = _cosine(emb, prof["centroid"])
            if sim > best_sim:
                best_sim, best_id = sim, sid
        return best_id, best_sim

    # --- WP-D6 (MALBIT_SPEAKER_V2): deferred centroid updates ---

    def _stage_centroid_update(self, sid: str, emb: np.ndarray, weight: float,
                               f0: "float | None", rate: float):
        """Defer this centroid update by one utterance instead of applying
        it immediately. `MALBIT_OVERLAP_LIVE`'s crosstalk verdict for THIS
        SAME utterance is computed off-path and can arrive slightly after
        identify() already returned its label, so at the moment a confident
        match is decided we cannot yet know whether it is safe to fold into
        the centroid. Applying immediately and rolling back later would
        need to reverse an average that may already have influenced a
        SUBSEQUENT decision; staging it instead means the only choice ever
        made is "apply" or "discard", never "undo". Overwrites any
        still-unresolved PRIOR pending update (should not normally happen —
        `identify()` always resolves the previous one first — but a direct
        `_identify_locked` call in tests could otherwise leak one)."""
        self._pending_update = {
            "sid": sid, "emb": emb, "weight": weight, "f0": f0, "rate": rate,
            "crosstalk": False,
        }

    def mark_last_crosstalk(self):
        """WP-D6: called from the ASYNCHRONOUS MALBIT_OVERLAP_LIVE
        overlap_ratio computation once it resolves for the utterance this
        tracker most recently staged a centroid update for. Marks that
        pending update to be DISCARDED (never applied) on the next
        identify() call instead of folded in. A no-op if V2 never staged
        anything (nothing pending), or if an intervening identify() call
        already resolved it — callers need not track exact timing
        themselves; a call that arrives "too late" simply does nothing."""
        with self._lock:
            if self._pending_update is not None:
                self._pending_update["crosstalk"] = True

    # --- WP-SC1 (plan 16 §5.6, item #52): per-speaker session-local text
    # buffer accessors. Text only, no acoustic data — see RECENT_TEXT_MAXLEN's
    # comment above for the scope boundary against Plan 13 (cross-meeting
    # memory), which this deliberately is not. `speaker.py` does not decide
    # WHEN to call add_recent_text() (that requires pairing a non-provisional
    # identify() result with that same utterance's own final ASR text, which
    # only a caller like main.py has both halves of — a later, separate work
    # package); it only owns the bounded storage and its accessors, exactly
    # like every other per-speaker profile field in this class.

    def add_recent_text(self, sid: str, text: str) -> None:
        """Append a confirmed utterance's final text to speaker `sid`'s
        bounded, session-local text history. No-op (never raises, never
        mints a profile) for an unknown `sid` or empty/blank `text` — the
        caller is expected to only pass NON-PROVISIONAL identifications, but
        this method does not itself check provisionality, matching how the
        DSP history fields (rms_hist/f0_hist/rate_hist) are pushed only by
        their caller's own gating, not by a check inside the mutator."""
        if not text or not text.strip():
            return
        with self._lock:
            prof = self.profiles.get(sid)
            if prof is None:
                return
            prof.setdefault(
                "recent_text", collections.deque(maxlen=RECENT_TEXT_MAXLEN)
            ).append(text)

    def get_recent_text(self, sid: str) -> list:
        """Read-only: a COPY (oldest first) of speaker `sid`'s recent
        confirmed text, or `[]` if the speaker is unknown or has none yet.
        Returns a plain list, never the internal deque, so a caller can never
        mutate this tracker's state through the return value (same
        read-only-copy discipline as `peek_last()`/`_result()` elsewhere in
        this class)."""
        with self._lock:
            prof = self.profiles.get(sid)
            if prof is None:
                return []
            return list(prof.get("recent_text", ()))

    def _resolve_pending_update_locked(self):
        pending = self._pending_update
        self._pending_update = None
        if pending is None or pending.get("crosstalk"):
            return
        sid = pending["sid"]
        if sid in self.profiles:
            self._update_centroid(sid, pending["emb"], pending["weight"],
                                  pending["f0"], pending["rate"])

    # --- WP-D7 (MALBIT_SPEAKER_NORM): per-session score/embedding stats ---

    def _update_score_stats(self, score: float):
        """Welford online mean/variance of best-match cosine scores."""
        self._score_n += 1
        delta = score - self._score_mean
        self._score_mean += delta / self._score_n
        delta2 = score - self._score_mean
        self._score_m2 += delta * delta2

    @property
    def _score_std(self) -> float:
        if self._score_n < 2:
            return 0.0
        return float(np.sqrt(max(0.0, self._score_m2 / (self._score_n - 1))))

    def _apply_centering(self, emb: np.ndarray) -> np.ndarray:
        """WP-D7 item 3 (MALBIT_SPEAKER_CENTER, default off): subtract this
        session's running mean embedding (Welford, updated CAUSALLY — after
        this call, never including the point it just centered) before
        cosine comparison. Direct counter to the measured ~61%-shared-
        channel-direction finding: a session-wide shift in embedding space
        is, almost by definition, close to the session's own mean
        direction, so removing it should retarget comparisons back onto
        genuine inter-speaker structure. Renormalizes after subtracting
        (cosine similarity needs unit vectors); falls back to `emb`
        unchanged if centering would degenerate (near-zero result) or on
        any failure — never raises.

        Deliberately scoped to the TRACKER'S OWN internal matching/centroid
        decisions only. `self.last_embedding` and the `"embedding"` result
        field stay the RAW L2-normalized embedding regardless of this flag
        — an external consumer (V19's incremental refiner) expects an
        embedding comparable to the OFFLINE diarization pipeline's own
        space, not a value this tracker has locally recentered for its own
        internal bookkeeping.
        """
        if not SPEAKER_CENTER:
            return emb
        try:
            if self._center_mean is None:
                self._center_mean = np.zeros_like(emb)
            if self._center_n > 0:
                centered = emb - self._center_mean
                normed = _l2_normalize(centered)
                result = normed if normed is not None else emb
            else:
                result = emb
            self._center_n += 1
            self._center_mean = self._center_mean + (emb - self._center_mean) / self._center_n
            return result
        except Exception:
            return emb

    def _handle_miss(
        self,
        emb: np.ndarray,
        best_id,
        best_sim: float,
        weight: float = 1.0,
        f0: "float | None" = None,
        rate: float = 0.0,
        gap_sec: float = 0.0,
        voiced_sec: float = 0.0,
        voiced_share: float = 1.0,
        last_speaker_override: "str | None" = None,
    ):
        """Below NEW_THRESHOLD: candidate new speaker, with evidence-augmented debounce.

        `last_speaker_override`: WP-D6 item 1(a) — when given (even as ""),
        used INSTEAD of `self.last_speaker` for the inherit-on-miss return
        below, so a cross-channel cannot-linked last_speaker is never
        handed back out through this path either (only `_best_match`'s
        `exclude` is not enough — this function has its own independent
        fallback to `self.last_speaker`). None (the default — no existing
        caller passes anything else) means "use `self.last_speaker`
        as-is", so omitting it is byte-identical to before. The temporal-
        continuity guards below (cooldown, "is there a real last speaker at
        all") intentionally keep reading the REAL `self.last_speaker` —
        cross-channel blocking is about WHO gets returned, not whether the
        tracker's own recent-history state exists.
        """
        self._miss_streak += 1
        # A confidently-distinct voice (best match far below NEW) bypasses the
        # debounce and mints at once. This is what lets two well-separated
        # speakers who ALTERNATE split correctly: alternation keeps resetting the
        # consecutive-miss counter, so a pure 2-in-a-row debounce would otherwise
        # never fire and both would collapse onto one label. The debounce still
        # applies to the ambiguous band just below NEW (odd/transient samples).
        strong_new = best_id is not None and best_sim < STRONG_NEW_THRESHOLD
        # Multi-factor evidence vote: mint immediately when enough cues agree.
        # OFF unless explicitly enabled (EVIDENCE_THRESHOLD > 0) — see the constant.
        evidence = self._evidence_is_new(weight, f0, rate, gap_sec, best_id)
        evidence_bypass = EVIDENCE_THRESHOLD > 0 and evidence >= EVIDENCE_THRESHOLD
        # Require NEW_DEBOUNCE consecutive misses before minting; until then
        # stick with the last speaker so a single odd utterance can't split it.
        should_mint = strong_new or evidence_bypass or self._miss_streak >= NEW_DEBOUNCE

        # U18 (meeting-upgrade-plan) temporal continuity guards. Both only
        # apply when there IS a last_speaker to fall back to — the very first
        # utterance of a session must still mint unconditionally.
        if should_mint and self.last_speaker:
            if voiced_sec < MIN_VOICED_FOR_MINT_SEC:
                # A short blip (breath, "mm", cough) must not spawn a new
                # identity — inherit instead.
                should_mint = False
            elif SPEAKER_V2 and voiced_share < MINT_VOICED_SHARE_THRESHOLD:
                # WP-D6 item 3: a clip that's mostly silence/noise around a
                # brief voiced fragment must not mint even if that fragment
                # alone clears MIN_VOICED_FOR_MINT_SEC — e.g. a 3s utterance
                # with 0.65s voiced (share ~22%) is far likelier a noisy/
                # far-field capture artifact than a genuine new speaker's
                # turn. Gated on SPEAKER_V2 for clarity even though the
                # default voiced_share=1.0 already makes this a no-op when
                # no caller passes a real share (V1 / flag off).
                should_mint = False
            elif not strong_new and (_time.monotonic() - self._last_switch_t) < MINT_COOLDOWN_SEC:
                # Right after a genuine switch, only a STRONG (near-orthogonal)
                # match may mint — the debounce/evidence paths alone are too
                # easy to trigger on the acoustic settling of alternating
                # speakers and were a measured source of speaker churn.
                should_mint = False

        fallback_speaker = (
            self.last_speaker if last_speaker_override is None else last_speaker_override
        )
        if fallback_speaker and not should_mint:
            return fallback_speaker, False, max(best_sim, 0.0)
        if self.count >= self.max_speakers and best_id is not None:
            # At capacity: fold into the nearest existing speaker rather than
            # spuriously capping at "Speaker 1".
            return best_id, False, max(best_sim, 0.0)
        self.count += 1
        sid = f"Speaker {self.count}"
        self.profiles[sid] = {
            "centroid": emb.copy(),
            "history": [(emb.copy(), float(weight))],
            "rms_hist": collections.deque(maxlen=10),
            "f0_hist": collections.deque(maxlen=10),
            "rate_hist": collections.deque(maxlen=10),
            # WP-SC1: bounded session-local text history, see RECENT_TEXT_MAXLEN
            # above and add_recent_text()/get_recent_text() below. Text only,
            # never acoustic features — populated by a caller (main.py, a
            # separate future work package), not by anything in this file.
            "recent_text": collections.deque(maxlen=RECENT_TEXT_MAXLEN),
        }
        self._miss_streak = 0
        return sid, True, 1.0

    def _update_centroid(
        self,
        sid: str,
        emb: np.ndarray,
        weight: float = 1.0,
        f0: "float | None" = None,
        rate: float = 0.0,
    ):
        prof = self.profiles[sid]
        hist = prof["history"]
        hist.append((emb.copy(), float(weight)))
        if len(hist) > CENTROID_WINDOW:
            del hist[: len(hist) - CENTROID_WINDOW]
        prof["centroid"] = self._centroid_from(hist)
        # Ensure feature deques exist (profiles created before this change won't have them)
        if "rms_hist" not in prof:
            prof["rms_hist"] = collections.deque(maxlen=10)
            prof["f0_hist"] = collections.deque(maxlen=10)
            prof["rate_hist"] = collections.deque(maxlen=10)

    def _evidence_is_new(
        self,
        rms: float,
        f0: "float | None",
        rate: float,
        gap_sec: float,
        candidate_sid: "str | None",
    ) -> int:
        """Return 0-4: count of acoustic cues that suggest a speaker change.

        Each shifted cue contributes +1. Guards against empty history (no
        evidence from an empty dimension — only counts when we have data).
        """
        score = 0
        # Use the last-assigned speaker's profile as the reference
        ref_sid = self.last_speaker if self.last_speaker in self.profiles else candidate_sid
        if ref_sid and ref_sid in self.profiles:
            prof = self.profiles[ref_sid]

            # --- RMS ratio ---
            rms_hist = prof.get("rms_hist")
            if rms_hist and len(rms_hist) > 0:
                med_rms = float(np.median(list(rms_hist)))
                if med_rms > 1e-9:
                    ratio = rms / med_rms
                    if ratio > 1.8 or ratio < 0.55:
                        score += 1

            # --- F0 delta ---
            if f0 is not None:
                f0_hist = prof.get("f0_hist")
                if f0_hist and len(f0_hist) > 0:
                    med_f0 = float(np.median(list(f0_hist)))
                    if abs(f0 - med_f0) > 30.0:
                        score += 1

            # --- Speaking rate ratio ---
            rate_hist = prof.get("rate_hist")
            if rate_hist and len(rate_hist) > 0:
                med_rate = float(np.median(list(rate_hist)))
                if med_rate > 1e-9 and rate > 1e-9:
                    ratio = rate / med_rate
                    if ratio > 1.5 or ratio < 0.67:
                        score += 1

        # --- Turn gap ---
        if gap_sec > 1.5:
            score += 1

        return score

    @staticmethod
    def _centroid_from(hist):
        """RMS-weighted, L2-normalized mean of a history of (embedding, weight)
        tuples — anchors the centroid to reliable close-mic samples and ignores
        far-field drift (the same speaker looks different far from the mic)."""
        embs = np.stack([e for e, _ in hist], axis=0)
        w = np.array([max(float(wt), 1e-4) for _, wt in hist], dtype=np.float32)
        mean = np.average(embs, axis=0, weights=w)
        normed = _l2_normalize(mean)
        return normed if normed is not None else embs[-1].copy()

    def _maybe_merge(self):
        """Fold centroids that have drifted within MERGE_THRESHOLD of each other
        into a single speaker (the lower-numbered id wins), so an accidental
        duplicate of one voice collapses back to one label."""
        ids = list(self.profiles.keys())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                if a not in self.profiles or b not in self.profiles:
                    continue
                sim = _cosine(self.profiles[a]["centroid"], self.profiles[b]["centroid"])
                if sim >= MERGE_THRESHOLD:
                    keep, drop = self._merge_order(a, b)
                    self._merge_into(keep, drop)
                    return  # one merge per call keeps this cheap and stable

    @staticmethod
    def _merge_order(a: str, b: str):
        """Keep the lower Speaker number, drop the higher one."""
        try:
            na = int(a.split()[-1])
            nb = int(b.split()[-1])
        except (ValueError, IndexError):
            return a, b
        return (a, b) if na <= nb else (b, a)

    def _merge_into(self, keep: str, drop: str):
        kp = self.profiles[keep]
        dp = self.profiles.pop(drop)
        hist = (kp["history"] + dp["history"])[-CENTROID_WINDOW:]
        kp["history"] = hist
        kp["centroid"] = self._centroid_from(hist)
        if self.last_speaker == drop:
            self.last_speaker = keep

    def _result(self, speaker_id: str, confidence: float, is_new: bool,
                provisional: bool = True, embedding=None) -> dict:
        num = int(speaker_id.split()[-1]) if speaker_id.startswith("Speaker") else 1
        color = SPEAKER_COLORS[(num - 1) % len(SPEAKER_COLORS)]
        return {
            "speaker": speaker_id,
            "color": color,
            "confidence": max(0.0, float(confidence)),
            "is_new": bool(is_new),
            # R-15: the embedding THIS call computed, so a caller that needs it
            # (the incremental refiner) never has to re-read the shared
            # `last_embedding` attribute after an await, where the other capture
            # channel may already have replaced it. None when no embedding could
            # be produced, or on the read-only peek_last() path.
            "embedding": embedding,
            # V18 (Meeting Plan V2): True unless this came from a confident
            # direct match. The live tracker's job is now a stable PROVISIONAL
            # label; the offline diarization pass (or a future registry match)
            # is authoritative — see docs/research/2026-07-14/02-diarization.md §4.2.
            "provisional": bool(provisional),
        }
