"""Offline speaker diarization (sherpa-onnx OfflineSpeakerDiarization).

Segments a full session's audio into who-spoke-when using pyannote segmentation
(overlap-aware) + speaker embeddings + FULL-CONTEXT clustering. This is far more
accurate than the live greedy online tracker for the real target case — a
multi-speaker far-field conference room — because the clustering sees every
segment at once instead of committing speaker IDs one utterance at a time.

Runs post-session (on stop / in batch mode) over the recorded audio. The live HUD
still labels in real time via SpeakerTracker; this produces the authoritative
speaker count + timeline once the session ends. 100% local; no network.
"""
import contextlib
import json
import os
import subprocess
import sys
import threading

import numpy as np

import cluster_refine

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
SEG_MODEL = os.path.join(MODEL_DIR, "sherpa-onnx-pyannote-segmentation-3-0", "model.onnx")
# Reuse the bundled, pinned CAM++ embedding.
EMB_MODEL = os.path.join(
    MODEL_DIR, "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
)
SAMPLE_RATE = 16000
# None -> MALBIT_DIARIZE_THREADS, else min(4, cpu_count-4): the pass is CPU-only and
# otherwise ran ~1000 s on a 20-minute meeting; the rest of the cores stay free
# for live captions and the LLM. An int here (tests) wins over the env.
NUM_THREADS = None
# 'recluster' re-embeds every segment and clusters with a mass floor, cannot-link
# and a hard speaker cap. 'sherpa' (bare complete-linkage clustering, no cap)
# split echoey room audio of a ~4-person meeting into 17-22 "speakers".
BACKEND = 'recluster'
MAX_SPEAKERS = 8
NUM_SPEAKERS = -1
EMB_MIN_SEC = 1.0
MIN_CLUSTER_SEC = 15.0
ADAPTIVE_FLOOR = False
FLOOR_MIN_SEC = 3.0
MIN_CLUSTER_PCT = None
COUNT_MODE = 'off'
PRUNE_PVAL = 0.05


_THREAD_LIMIT = threading.local()


@contextlib.contextmanager
def thread_limit(threads: int):
    """Cap the ONNX threads of diarization run by THIS thread (in-meeting windows)."""
    previous = getattr(_THREAD_LIMIT, "value", None)
    _THREAD_LIMIT.value = max(1, int(threads))
    try:
        yield
    finally:
        _THREAD_LIMIT.value = previous


def diarize_threads() -> int:
    """ONNX thread count for the offline diarization pass, clamped to 1..cpu_count."""
    limit = getattr(_THREAD_LIMIT, "value", None)
    if limit is not None:
        return limit
    if isinstance(NUM_THREADS, int):
        return max(1, NUM_THREADS)
    cores = os.cpu_count() or 1
    try:
        return max(1, min(int(os.environ["MALBIT_DIARIZE_THREADS"]), cores))
    except (KeyError, ValueError):
        return min(4, max(1, cores - 4))


def available() -> bool:
    """True when both models needed for diarization are present on disk."""
    return os.path.isfile(SEG_MODEL) and os.path.isfile(EMB_MODEL)


def _build(num_speakers: int, threshold: float):
    import sherpa_onnx

    # P0-9/integrity (Jul 21 follow-up [omitted]): fail closed on a tampered bundled
    # segmentation and CAM++ embedding models before they load (no-op for an
    # unpinned user-supplied MALBIT_SPEAKER_MODEL). Raises -> the caller's
    # try/except reports diarization unavailable rather than running a modified model.
    from integrity import verify_known_model
    verify_known_model(SEG_MODEL)
    verify_known_model(EMB_MODEL)

    # V16: MALBIT_DIARIZE_THREADS (see diarize_threads) — speedup of the offline
    # pass on more cores; applies to the segmentation model here regardless of
    # which clustering path consu[omitted] its output.
    threads = diarize_threads()
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=SEG_MODEL),
            num_threads=threads,
            provider="cpu",
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=EMB_MODEL,
            num_threads=threads,
            provider="cpu",
        ),
        clustering=sherpa_onnx.FastClusteringConfig(
            # num_clusters>0 fixes the speaker count; -1 lets `threshold` decide
            # the count automatically (the conference-room default).
            num_clusters=num_speakers if num_speakers and num_speakers > 0 else -1,
            threshold=threshold,
        ),
        min_duration_on=0.3,   # ignore speech bursts shorter than 300ms
        min_duration_off=0.5,  # bridge gaps shorter than 500ms within a turn
    )
    return sherpa_onnx.OfflineSpeakerDiarization(config)


def live_window(samples: np.ndarray):
    """Sherpa holds the Mac interpreter lock during inference. Keep captions runnable."""
    if sys.platform != "darwin":
        return diarize(samples)
    env = {k: os.environ[k] for k in ("HOME", "TMPDIR", "OMP_NUM_THREADS",
                                     "MALBIT_FORBID_REAL_MODELS") if k in os.environ}
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); import diarize; diarize._window_worker()",
         os.path.dirname(os.path.abspath(__file__)), str(diarize_threads())],
        input=samples.tobytes(), stdout=subprocess.PIPE, env=env, check=True, timeout=20,
    )
    return json.loads(result.stdout)


def _window_worker():
    from model_access_policy import refuse_real_model

    refuse_real_model("live diarization", SEG_MODEL)
    samples = np.frombuffer(sys.stdin.buffer.read(), dtype=np.float32)
    with contextlib.redirect_stdout(sys.stderr), thread_limit(int(sys.argv[2])):
        segments = diarize(samples)
    json.dump(segments, sys.stdout)


def diarize(samples: np.ndarray, num_speakers: int = None, threshold: float = None):
    """Diarize 16 kHz mono float32 audio.

    Returns [(start_sec, end_sec, speaker_index), ...] sorted by start time, or
    [] if diarization is unavailable / fails (never raises — it is best-effort).

    Conference-room tuning via env: MALBIT_DIARIZE_SPEAKERS to fix a known head
    count (most accurate when you know it), or MALBIT_DIARIZE_THRESHOLD to bias the
    auto count (raise it toward ~0.7 for noisy far-field audio that over-splits).

    Dispatches on the module-level BACKEND. Default `recluster` runs
    `diarize_v2`; `sherpa` is the bare sherpa path (below). Measured on 2026-07-13 real meeting audio: sherpa's bare
    FastClustering (complete-linkage, no minimum cluster size, no speaker-count
    cap) produced 48 "speakers" for ~7 real p[omitted]le; see
    docs/research/2026-07-14/02-diarization.md for the full diagnosis.
    """
    global LAST_CENTROIDS
    if BACKEND == "recluster":
        segs, _stats = diarize_v2(samples, num_speakers=num_speakers)
        # V20 (2026-07-18 [omitted] fix): expose per-cluster centroids so the
        # recorder can match them against the voiceprint registry
        # (MALBIT_SPEAKER_REGISTRY). Module-level because diarize() runs in
        # the recorder's single background diarization thread.
        try:
            LAST_CENTROIDS = {
                int(i): np.asarray(v["centroid"], dtype=np.float32)
                for i, v in (_stats or {}).items()
                if v.get("centroid") is not None
            }
        except Exception:
            LAST_CENTROIDS = {}
        return segs
    LAST_CENTROIDS = {}
    if num_speakers is None:
        num_speakers = NUM_SPEAKERS
    if threshold is None:
        # Default 0.7 (was 0.5): the agent threshold sweep showed 0.5 badly
        # over-counts far-field audio (a ~3-speaker degraded clip -> 9; 0.7 -> 6),
        # while short clips already land on the correct count at 0.7. Raising the
        # merge threshold trades the rare under-count for far fewer phantom
        # speakers in the real conference-room target. Set MALBIT_DIARIZE_SPEAKERS
        # when the head count is known (it wins outright).
        threshold = 0.7
    if not available() or samples is None or len(samples) == 0:
        return []
    try:
        sd = _build(num_speakers, threshold)
        result = sd.process(samples.astype(np.float32, copy=False)).sort_by_start_time()
        segs = [(float(s.start), float(s.end), int(s.speaker)) for s in result]
        # In AUTO mode, fold away phantom speakers: FastClustering occasionally
        # spawns an extra cluster from one brief (~0.5s) segment, so a real
        # 2-person chat reports 3-4. Reassign any "speaker" with less than
        # MIN_SPEAKER_SEC of TOTAL speech to the temporally-nearest real speaker.
        if num_speakers <= 0:
            min_total = 1.5
            segs = _filter_phantom_speakers(segs, min_total)
        return segs
    except Exception as e:
        print(f"[diarize] failed: {e}", flush=True)
        return []


# --- V16: offline diarization v2 (constrained re-cluster backend) ---

def _segment_oversplit(samples: np.ndarray, threshold: float):
    """Step 1: run sherpa's full pipeline at a LOW threshold with auto speaker
    count so it deliberately OVER-splits (many small clusters). The resulting
    labels are used ONLY as a temporary grouping key for `_unitize` — they are
    discarded as ground truth once we re-embed and re-cluster ourselves."""
    sd = _build(-1, threshold)
    result = sd.process(samples.astype(np.float32, copy=False)).sort_by_start_time()
    return [(float(s.start), float(s.end), int(s.speaker)) for s in result]


def _unitize(segments, gap_sec: float = 0.3):
    """Step 2: merge consecutive same-tmp_label segments separated by less
    than `gap_sec` into one unit. Returns
    [(start, end, tmp_label, [member (s, e, tmp_label), ...]), ...]."""
    if not segments:
        return []
    segments = sorted(segments, key=lambda t: t[0])
    units = []
    cur_s, cur_e, cur_lab, members = segments[0][0], segments[0][1], segments[0][2], [segments[0]]
    for s, e, lab in segments[1:]:
        if lab == cur_lab and (s - cur_e) < gap_sec:
            cur_e = max(cur_e, e)
            members.append((s, e, lab))
        else:
            units.append((cur_s, cur_e, cur_lab, members))
            cur_s, cur_e, cur_lab, members = s, e, lab, [(s, e, lab)]
    units.append((cur_s, cur_e, cur_lab, members))
    return units


def _subtract_intervals(intervals, others):
    """Return `intervals` with any time covered by `others` removed (both are
    lists of (start, end)). Used to get each unit's non-overlapped ("clean",
    single-speaker) audio before embedding — mixed-voice audio corrupts a
    speaker embedding."""
    if not others:
        return list(intervals)
    others = sorted(others)
    out = []
    for s, e in intervals:
        cur = [(s, e)]
        for os_, oe in others:
            nxt = []
            for cs, ce in cur:
                if oe <= cs or os_ >= ce:
                    nxt.append((cs, ce))
                    continue
                if os_ > cs:
                    nxt.append((cs, os_))
                if oe < ce:
                    nxt.append((oe, ce))
            cur = nxt
        out.extend(cur)
    return out


def _other_member_intervals(units, skip_idx: int):
    out = []
    for j, (_s, _e, _lab, members) in enumerate(units):
        if j == skip_idx:
            continue
        out.extend((s, e) for s, e, _ in members)
    return out


def _interval_energy(samples: np.ndarray, interval, sample_rate: int) -> float:
    s, e = interval
    seg = samples[int(s * sample_rate):int(e * sample_rate)]
    return float(np.mean(seg * seg)) if len(seg) else 0.0


def _loudest_window(samples: np.ndarray, start: float, end: float, cap_sec: float,
                     sample_rate: int) -> np.ndarray:
    n_cap = int(cap_sec * sample_rate)
    seg = samples[int(start * sample_rate):int(end * sample_rate)]
    if len(seg) <= n_cap:
        return seg
    hop = max(1, int(0.5 * sample_rate))
    best_i, best_e = 0, -1.0
    for i in range(0, len(seg) - n_cap + 1, hop):
        w = seg[i:i + n_cap]
        e_ = float(np.mean(w * w))
        if e_ > best_e:
            best_e, best_i = e_, i
    return seg[best_i:best_i + n_cap]


def _extract_clean_audio(samples: np.ndarray, clean_intervals, cap_sec: float = 12.0,
                          sample_rate: int = SAMPLE_RATE):
    """Step 3 support: build the embedding INPUT audio for one unit from its
    non-overlapped intervals. If the total exceeds `cap_sec`, keep only the
    single loudest interval (capped, centered on its loudest window) — a long
    monologue unit still embeds from its clearest material, and the embedder
    call stays bounded regardless of how long the unit is."""
    if not clean_intervals:
        return None
    total = sum(e - s for s, e in clean_intervals)
    if total <= cap_sec:
        chunks = [samples[int(s * sample_rate):int(e * sample_rate)] for s, e in clean_intervals]
        chunks = [c for c in chunks if len(c) > 0]
        return np.concatenate(chunks) if chunks else None
    best = max(clean_intervals, key=lambda iv: _interval_energy(samples, iv, sample_rate))
    s, e = best
    if (e - s) <= cap_sec:
        return samples[int(s * sample_rate):int(e * sample_rate)]
    return _loudest_window(samples, s, e, cap_sec, sample_rate)


def _assign_orphan(idx: int, units, unit_label: dict):
    """Step 5c: a unit with no embedding (too little clean audio) adopts the
    label of the temporally nearest EMBEDDED unit, preferring one that shares
    its original over-split tmp_label (same acoustic neighborhood) first."""
    u_start, u_end, tmp_label, _ = units[idx]
    mid = (u_start + u_end) / 2.0
    best_same, best_same_d = None, float("inf")
    best_any, best_any_d = None, float("inf")
    for j, (s2, e2, lab2, _) in enumerate(units):
        if j == idx or j not in unit_label:
            continue
        d = 0.0 if (s2 <= mid <= e2) else min(abs(mid - s2), abs(mid - e2))
        if lab2 == tmp_label and d < best_same_d:
            best_same_d, best_same = d, unit_label[j]
        if d < best_any_d:
            best_any_d, best_any = d, unit_label[j]
    if best_same is not None:
        return best_same
    if best_any is not None:
        return best_any
    return 0  # degenerate: no embedded units at all in the session


_EMBEDDER = None


def _get_embedder(embed_fn=None):
    """Lazy module-level embedder singleton (reuses speaker.py's CAM++
    extractor — same MALBIT_SPEAKER_MODEL override, loaded once per process).
    `embed_fn` is injectable so tests never need the real ONNX model."""
    global _EMBEDDER
    if embed_fn is not None:
        return embed_fn
    if _EMBEDDER is None:
        from speaker import _SherpaEmbedder
        _EMBEDDER = _SherpaEmbedder()
    return _EMBEDDER


def diarize_v2(samples: np.ndarray, num_speakers: int = None, embed_fn=None, segment_fn=None):
    """V16: offline diarization v2 — constrained re-cluster backend.

    Keeps sherpa's pyannote-seg-3.0 segmentation but discards its cluster
    labels (sherpa's FastClustering is complete-linkage with no minimum
    cluster size and no speaker-count cap — measured 2026-07-13: 48 clusters
    for ~7 real speakers in a far-field reverberant room). Re-embeds each
    segment-run with >= MALBIT_DIARIZE_EMB_MIN_SEC of clean (non-cross-talk)
    audio and re-clusters in `cluster_refine` with average-linkage AHC + a
    repair loop (mass floor by centroid similarity, cannot-link on temporal
    overlap, a hard speaker-count cap) — the parts sherpa's bare clustering
    lacks. See docs/research/2026-07-14/02-diarization.md §4.1.

    `embed_fn`/`segment_fn` are injectable so tests exercise the whole pipeline
    (unitize -> clean-audio extraction -> cluster -> orphan assignment) without
    the real ONNX models (mirrors speaker.py's `embed_fn` injection pattern).

    WP-D4b: MALBIT_DIARIZE_ADAPTIVE_FLOOR=1 (default 0) scales the mass floor
    down for short meetings instead of the fixed 15.0s/1.0% shipped formula
    — see the env-read block below and cluster_refine._floor_seconds.

    WP-D5 (item 62c, 2026-08-17 plan): MALBIT_DIARIZE_COUNT=eigengap
    (default "off") estimates the speaker count via spectral_count instead
    of relying on the cut_dist-based dendrogram cut, when no explicit
    MALBIT_DIARIZE_SPEAKERS pin exists — see the env-read block and
    cluster_refine's `count_hint` parameter.

    Returns (segments, cluster_stats): segments is
    [(start, end, speaker_index), ...] — SAME SHAPE as diarize()'s sherpa path
    (format_timeline/relabel_transcript work unchanged) — and cluster_stats is
    {speaker_index: {"sec", "centroid", "n_units"}}. Best-effort: ([], {}) on
    any failure, missing models, or empty input (never raises).
    """
    if samples is None or len(samples) == 0:
        return [], {}
    if segment_fn is None and not available():
        return [], {}
    try:
        seg_threshold = 0.5
        emb_min_sec = EMB_MIN_SEC
        cut_dist = 0.55
        min_cluster_sec = MIN_CLUSTER_SEC
        # WP-D4b (item 17c/62b, 2026-08-17 plan): MALBIT_DIARIZE_MIN_CLUSTER_SEC's
        # absolute 15.0s floor alone erases a quiet participant in any meeting
        # under ~25 min. MALBIT_DIARIZE_ADAPTIVE_FLOOR=1 switches
        # cluster_refine's mass floor to a formula that scales down toward
        # MALBIT_DIARIZE_FLOOR_MIN_SEC for a short session while still capping
        # at MALBIT_DIARIZE_MIN_CLUSTER_SEC for a long one (see
        # cluster_refine._floor_seconds). Default OFF = today's
        # max(min_cluster_sec, pct-of-session) formula, byte-identical.
        # MALBIT_DIARIZE_MIN_CLUSTER_PCT's own default only moves from the
        # shipped 1.0 to 0.55 while adaptive is on (0.55% of a ~45-minute
        # session's speech mass lands back within a second of the original
        # hand-tuned 15.0s value, so the reference session sees no
        # regression) — an explicit override always wins either way, same as
        # every other env read here.
        adaptive_floor = ADAPTIVE_FLOOR
        floor_min_sec = FLOOR_MIN_SEC
        min_cluster_pct = MIN_CLUSTER_PCT if MIN_CLUSTER_PCT is not None else (0.55 if adaptive_floor else 1.0)
        max_speakers = MAX_SPEAKERS
        min_speakers = 1
        if num_speakers is None:
            num_speakers = NUM_SPEAKERS
        # WP-D5 (item 62c, 2026-08-17 plan): MALBIT_DIARIZE_COUNT=eigengap
        # (default "off" = shipped baseline, byte-identical) feeds an
        # oracle-free speaker-count ESTIMATE into cluster_refine as a
        # count_hint (see its docstring — a hint, not a pin: still runs
        # through the mass-floor/cap repair afterward). MALBIT_DIARIZE_SPEAKERS
        # (an explicit, trusted head count) always wins outright when set —
        # the estimate is never computed for a session the operator already
        # pinned.
        count_mode = COUNT_MODE
        # *Chosen pval=0.05*: the upper end of the plan's cited "SpeechBrain's
        # tuned AMI range" (0.02-0.05) — a single starting default, pending
        # WP-D10 retuning on the (not-yet-existing) gold set; not a measured
        # value of our own.
        prune_pval = PRUNE_PVAL

        do_segment = segment_fn or (lambda s: _segment_oversplit(s, seg_threshold))
        raw_segments = do_segment(samples)
        units = _unitize(raw_segments)
        if not units:
            return [], {}

        embed = _get_embedder(embed_fn)
        emb_rows, emb_unit_idx, emb_durations, emb_spans = [], [], [], []
        orphans = []

        for i, (u_start, u_end, _tmp_label, members) in enumerate(units):
            others = _other_member_intervals(units, i)
            clean = _subtract_intervals([(s, e) for s, e, _ in members], others)
            clean_sec = sum(e - s for s, e in clean)
            if clean_sec < emb_min_sec:
                orphans.append(i)
                continue
            audio = _extract_clean_audio(samples, clean)
            emb = embed(audio) if audio is not None and len(audio) > 0 else None
            if emb is None:
                orphans.append(i)
                continue
            emb_rows.append(emb)
            emb_unit_idx.append(i)
            emb_durations.append(u_end - u_start)
            emb_spans.append((u_start, u_end))

        if not emb_rows:
            return [], {}

        embeddings = np.stack(emb_rows).astype(np.float32)
        durations = np.array(emb_durations, dtype=float)

        count_hint = None
        pinned = bool(num_speakers and num_speakers > 0)
        if count_mode == "eigengap" and not pinned:
            try:
                import spectral_count
                count_hint = spectral_count.estimate_num_speakers(
                    embeddings, min_k=min_speakers, max_k=max_speakers, pval=prune_pval,
                )
            except Exception as e:
                print(f"[diarize] eigengap count estimate skipped: {e}", flush=True)
                count_hint = None

        labels, stats = cluster_refine.cluster_refine(
            embeddings, durations=durations, spans=emb_spans,
            cut_dist=cut_dist, min_cluster_sec=min_cluster_sec,
            min_cluster_pct=min_cluster_pct, max_speakers=max_speakers,
            min_speakers=min_speakers,
            num_speakers=num_speakers if pinned else None,
            count_hint=count_hint,
            adaptive_floor=adaptive_floor, floor_min_sec=floor_min_sec,
        )

        unit_label = {idx: int(lab) for idx, lab in zip(emb_unit_idx, labels)}
        for i in orphans:
            unit_label[i] = _assign_orphan(i, units, unit_label)

        segments = sorted(
            ((u_start, u_end, unit_label[i])
             for i, (u_start, u_end, _tmp_label, _members) in enumerate(units)),
            key=lambda t: t[0],
        )
        return segments, {int(lab): v for lab, v in stats.items()}
    except Exception as e:
        print(f"[diarize] v2 failed: {e}", flush=True)
        return [], {}


def _filter_phantom_speakers(segments, min_total_sec: float):
    """Drop clusters with negligible total speech (mis-clusters from a brief
    blip) by reassigning their segments to the nearest-in-time surviving speaker,
    then renumber speakers contiguously (preserving first-appearance order).
    Never nukes everything: if no speaker clears the bar, the input is returned."""
    if not segments:
        return segments
    totals: dict = {}
    for s, e, spk in segments:
        totals[spk] = totals.get(spk, 0.0) + (e - s)
    survivors = {spk for spk, t in totals.items() if t >= min_total_sec}
    if not survivors or len(survivors) == len(totals):
        return segments  # nothing to fold

    folded = []
    for s, e, spk in segments:
        if spk in survivors:
            folded.append((s, e, spk))
            continue
        mid = (s + e) / 2.0
        best_spk, best_d = None, float("inf")
        for s2, e2, spk2 in segments:
            if spk2 not in survivors:
                continue
            d = 0.0 if (s2 <= mid <= e2) else min(abs(mid - s2), abs(mid - e2))
            if d < best_d:
                best_d, best_spk = d, spk2
        folded.append((s, e, best_spk if best_spk is not None else spk))

    order = []
    for _, _, spk in folded:
        if spk not in order:
            order.append(spk)
    remap = {spk: i for i, spk in enumerate(order)}
    return [(s, e, remap[spk]) for s, e, spk in folded]


def _exclusive_timeline(segments):
    """WP-D8 (item 62e, 2026-08-17 plan): resolve possibly-overlapping
    (start, end, speaker) segments — real concurrent speech, or two
    different-tmp-label diarize_v2 units whose raw time ranges happen to
    intersect — into a NON-overlapping timeline for human-readable
    rendering. "overlapped regions are attributed to <=1 speaker" (the
    WP's objective) applies to what a person reads in diarization.txt, the
    same way it already applies to transcript-line attribution via
    `_speaker_overlap_decision` below — this is that same policy's
    timeline-rendering counterpart.

    [omitted]s NOT touch the RAW `segments` list itself, and is only ever applied
    by `format_timeline` — `overlap_ratio` and `relabel_transcript` keep
    consuming the raw (possibly-overlapping) segments, because THEY need
    the genuine overlap signal (that is the whole point of overlap_ratio,
    and of `_segments_overlap_within` below).

    Policy at each boundary: the LONGEST-duration segment covering that
    instant wins (a brief interjection during a long turn [omitted]s not steal
    the line; ties broken by lowest speaker index for determinism). Never
    drops time where real speech exists — every instant covered by >=1
    input segment keeps exactly one label in the output, never zero.
    """
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: s[0])
    points = sorted({p for s, e, _ in ordered for p in (s, e)})
    out = []
    for i in range(len(points) - 1):
        lo, hi = points[i], points[i + 1]
        if hi <= lo:
            continue
        mid = (lo + hi) / 2.0
        covering = [(e - s, spk) for s, e, spk in ordered if s <= mid < e]
        if not covering:
            continue
        _, spk = max(covering, key=lambda t: (t[0], -t[1]))
        if out and out[-1][2] == spk and lo <= out[-1][1] + 1e-9:
            out[-1] = (out[-1][0], hi, spk)
        else:
            out.append((lo, hi, spk))
    return out


def format_timeline(segments) -> str:
    """Human-readable speaker timeline for transcript/diarization.txt output."""
    if not segments:
        return "Speakers detected: 0 (diarization unavailable or no speech)\n"
    n = len({spk for _, _, spk in segments})
    lines = [f"Speakers detected: {n}", ""]
    for start, end, spk in _exclusive_timeline(segments):
        lines.append(f"[{start:7.1f}s - {end:7.1f}s]  Speaker {spk + 1}")
    return "\n".join(lines) + "\n"


DIARIZATION_MIN_EVIDENCE_SEC = 0.25
DIARIZATION_MIN_COVERAGE = 0.20
DIARIZATION_MIN_DOMINANCE = 0.65
DIARIZATION_MIN_MARGIN = 0.20


def _segments_overlap_within(start: float, end: float, segments) -> bool:
    """WP-D8 (item 62e, 2026-08-17 plan) — True if two DIFFERENT speakers'
    diarization segments genuinely intersect EACH OTHER (not just both
    merely touch the [start, end] window) inside it. The offline-timeline
    counterpart of the live per-utterance `overlap_ratio` signal above,
    computed from the diarization `segments` already in hand — no separate
    `overlap.jsonl` needed for THIS (offline) signal. Used to flag a
    transcript span honestly rather than let a majority-overlap "winner"
    read as unqualified confidence when the room was genuinely talking over
    itself for part of the span."""
    within = [(max(start, s), min(end, e), spk) for s, e, spk in segments
              if min(end, e) > max(start, s)]
    for i in range(len(within)):
        s1, e1, spk1 = within[i]
        for s2, e2, spk2 in within[i + 1:]:
            if spk2 != spk1 and min(e1, e2) > max(s1, s2):
                return True
    return False


def _speaker_overlap_decision(start: float, end: float, segments):
    """Return an evidence-calibrated speaker decision for one transcript span.

    Majority overlap used to force a confident ``Speaker N`` even when the
    model covered only a sliver of the line or two speakers were tied.  Those
    are different states from a resolved identity and are now preserved as
    Unknown/Ambiguous instead of manufacturing certainty.
    """
    duration = max(0.0, end - start)
    if duration <= 0:
        return None
    overlap: dict[int, float] = {}
    for seg_start, seg_end, speaker in segments:
        seconds = max(0.0, min(end, seg_end) - max(start, seg_start))
        if seconds:
            overlap[speaker] = overlap.get(speaker, 0.0) + seconds
    if not overlap:
        return None
    ranked = sorted(overlap.items(), key=lambda item: (-item[1], item[0]))
    best_speaker, best_seconds = ranked[0]
    runner_seconds = ranked[1][1] if len(ranked) > 1 else 0.0
    evidence_seconds = sum(overlap.values())
    coverage = min(1.0, evidence_seconds / duration)
    dominance = best_seconds / evidence_seconds
    margin = (best_seconds - runner_seconds) / evidence_seconds
    if best_seconds < DIARIZATION_MIN_EVIDENCE_SEC or coverage < DIARIZATION_MIN_COVERAGE:
        status, label = "unknown", "Unknown"
    elif len(ranked) > 1 and (
            dominance < DIARIZATION_MIN_DOMINANCE
            or margin < DIARIZATION_MIN_MARGIN):
        status, label = "ambiguous", "Ambiguous"
    else:
        status, label = "resolved", f"Speaker {best_speaker + 1}"
    return {
        "label": label,
        "status": status,
        "confidence": round(dominance, 4),
        "coverage": round(coverage, 4),
        "candidate_speakers": [
            {"speaker": f"Speaker {speaker + 1}", "overlap_sec": round(seconds, 4)}
            for speaker, seconds in ranked[:2]
        ],
        # WP-D8 (item 62e): True when this span's window contains genuine
        # concurrent speech from 2+ speakers (not merely "the majority
        # winner had competition from a SEQUENTIAL runner-up") — an
        # honest, additive signal alongside status/dominance/margin, which
        # already capture the sequential-competition case but not overlap
        # specifically. A caller may use this to render the line
        # low-confidence even when status ended up "resolved" (a dominant
        # speaker existed despite the overlap).
        "overlap": _segments_overlap_within(start, end, segments),
    }


def relabel_transcript(transcript_spans, segments):
    """Re-attribute each transcript line to the AUTHORITATIVE diarization speaker.

    The live transcript is labelled by the greedy online SpeakerTracker, which
    can collapse or over-split speakers because it commits one utterance at a
    time. Offline diarization clusters the whole session at once, so its
    who-spoke-when timeline is far more reliable. This aligns each line's audio
    time-span [audio_start, audio_end] (seconds, session-audio clock) against the
    diarization segments and assigns the speaker whose segments overlap that span
    the most (majority-overlap rule).

    transcript_spans: list[dict] with keys audio_start, audio_end, speaker, and
        any passthrough fields (ts/lang/original/translation).
    segments: diarize() output -> [(start, end, speaker_index), ...].

    Returns a NEW list of dicts (input untouched). Each carries:
      live_speaker -> the original online label (preserved),
      diar_speaker -> the diarization label ("Speaker N", 1-indexed),
      speaker      -> diar_speaker when confident, else the live label.
    Best-effort: with no segments (diarization unavailable) or a line that
    overlaps no segment (silence/gap), the original label is kept. A line whose
    diarization is not confident (unknown / ambiguous) also keeps its live label
    in `speaker`; `diar_speaker` and the `diarization_*` fields record the
    evidence, so a weak assignment never overwrites a good live label.

    WP-D8 (item 62e, 2026-08-17 plan): each row also carries
    `diarization_overlap` (bool) — True when the span's window contains
    genuine concurrent speech from 2+ diarized speakers (see
    `_segments_overlap_within`), so a downstream renderer CAN mark
    attribution low-confidence on a resolved-but-overlapped line, same
    idea as the existing `crosstalk` signal `MALBIT_OVERLAP_LIVE` produces
    live. The manifest relabeling pass persists this evidence.
    """
    if not segments:
        return [dict(s) for s in transcript_spans]

    result = []
    for span in transcript_spans:
        out = dict(span)
        live = span.get("speaker", "Speaker 1")
        out["live_speaker"] = live
        s0 = float(span.get("audio_start", 0.0) or 0.0)
        s1 = float(span.get("audio_end", s0) or s0)
        label = live
        decision = _speaker_overlap_decision(s0, s1, segments)
        if decision is not None:
            label = decision["label"]
            out["diarization_status"] = decision["status"]
            out["diarization_confidence"] = decision["confidence"]
            out["diarization_coverage"] = decision["coverage"]
            out["diarization_candidates"] = decision["candidate_speakers"]
            out["diarization_overlap"] = decision["overlap"]
        else:
            out["diarization_status"] = "unavailable"
            out["diarization_confidence"] = 0.0
            out["diarization_coverage"] = 0.0
            out["diarization_candidates"] = []
            out["diarization_overlap"] = False
        out["diar_speaker"] = label
        out["speaker"] = label if out["diarization_status"] == "resolved" else live
        result.append(out)
    return result


# --- Live overlap detection (2026-07-25): per-utterance, at EOS, NOT a
# continuous rolling window — see MALBIT_OVERLAP_LIVE in sidecar/main.py. ---

def overlap_ratio(samples: np.ndarray) -> float | None:
    """Fraction of a SHORT utterance-length clip's duration where 2+ speakers'
    segments overlap in time, per pyannote segmentation-3.0's own overlap-aware
    output — the exact same model/pipeline diarize() above already uses for
    full-session offline diarization, just scoped to one utterance's audio
    (bounded work: a few seconds) instead of the whole session. Intended to be
    called once per finalized utterance, off the live translation path.

    Returns None (not 0.0) when diarization is unavailable or the clip is too
    short to judge, so a caller can tell "no signal" apart from "confirmed
    clean, ratio 0.0". Never raises — belt-and-suspenders on top of diarize()'s
    own best-effort contract, since this is meant to be called from a live
    per-utterance background thread that must never take the pipeline down."""
    if samples is None or len(samples) == 0:
        return None
    duration = len(samples) / SAMPLE_RATE
    if duration < 0.5:
        return None  # too short for the segmentation model to say anything useful
    try:
        segs = diarize(samples)
        if not segs:
            return None
        # Integrate time with >=2 DISTINCT active speakers. Pairwise sums
        # count three-way speech three ti[omitted], and repeated segments from one
        # speaker must not create additional overlap evidence.
        events = {}
        for start, end, speaker in segs:
            start, end = max(0.0, start), min(duration, end)
            if end <= start:
                continue
            events.setdefault(start, []).append((speaker, 1))
            events.setdefault(end, []).append((speaker, -1))
        active = {}
        total_overlap = 0.0
        previous = 0.0
        for instant in sorted(events):
            if len(active) >= 2:
                total_overlap += instant - previous
            for speaker, delta in events[instant]:
                count = active.get(speaker, 0) + delta
                if count:
                    active[speaker] = count
                else:
                    active.pop(speaker, None)
            previous = instant
        return min(1.0, total_overlap / duration)
    except Exception as e:
        print(f"[diarize] overlap_ratio failed: {e}", flush=True)
        return None


def _cli():
    import argparse

    from ffmpeg_util import find_ffmpeg

    ap = argparse.ArgumentParser(description="Offline speaker diarization of an audio file.")
    ap.add_argument("audio")
    ap.add_argument("--num-speakers", type=int, default=-1, help="fix the count (-1 = auto)")
    ap.add_argument("--threshold", type=float, default=0.7, help="auto-count clustering threshold")
    args = ap.parse_args()
    raw = subprocess.run(
        [find_ffmpeg(), "-v", "quiet", "-i", args.audio, "-ac", "1",
         "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True,
    ).stdout
    samples = np.frombuffer(raw, dtype=np.float32).copy()
    print(f"[diarize] {len(samples)/SAMPLE_RATE:.1f}s, available={available()}")
    print(format_timeline(diarize(samples, args.num_speakers, args.threshold)))


if __name__ == "__main__":
    _cli()
