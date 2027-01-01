"""
Malbit - Python ML Sidecar
WebSocket server on ws://127.0.0.1:8765

100% local. Auto-detects language (Korean / English) per utterance, identifies
speakers via audio fingerprinting, and translates bidirectionally.

Architecture (decoupled, latest-wins - no sequential backlog):

  WS binary audio -> audio_queue --> [STT worker]
                                       VAD segments utterances
                                       partial decodes -> "hypothesis"
                                       end-of-speech    -> "confirmed" + mt_queue
                     mt_queue --------> [MT worker]
                                       streaming translate -> "translation_partial"
                                                              "translation" (final)

Security: the launcher-owned startup context supplies the loopback port and
bearer token. Clients authenticate with that token as their first message.
Manual runs generate a private token unless development insecure mode is set.
"""

import asyncio
import errno
import collections
import contextlib
import hashlib
import inspect
import json
import math
import os

import secrets
import shutil as shutil
from socket import socket as Socket
import sqlite3
import stat
import sys
import concurrent.futures
import threading
import time
import unicodedata
from pathlib import Path

# Earliest process-local timestamp available before importing any heavyweight
# Malbit/ML modules below. This is intentionally not labelled app-launch time:
# native launcher and app-owned Ollama work can begin before CPython reaches
# this line and require a separately correlated packaged harness.
_SIDECAR_IMPORT_ORIGIN_NS = time.monotonic_ns()

import asr_lineage
from error_registry import error_message, validate_error_message
from incident_log import append_capture_incident
from startup_context import get_startup_context
from platform_paths import (
    application_data_root, legacy_recordings_root as _recordings_base, sessions_root as _sessions_base,
)
from sidecar_startup import configure_sidecar_environment

# Direct development uses private paths unless the owner explicitly opts in.
_DIRECT_DEV = (
    __name__ == "__main__"
    and os.environ.get("MALBIT_PRODUCTION") != "1"
    and (
        "--use-prod-data" not in sys.argv[1:]
        or get_startup_context().isolate_owner_data
        or "PYTEST_CURRENT_TEST" in os.environ
    )
)
_development_isolation = configure_sidecar_environment(direct_development=_DIRECT_DEV)

from malbit_config import get_config, selected_llm_model, translation_engine


def _reject_insecure_production() -> None:
    """Require a launcher-owned WebSocket boundary in production."""
    if os.environ.get("MALBIT_PRODUCTION") != "1":
        return
    startup = get_startup_context()
    if startup.extra_origins:
        raise RuntimeError(
            "refusing to start: extra origins are development-only and "
            "cannot widen the production WebSocket origin allowlist"
        )
    token = startup.transport.sidecar_token
    if not token:
        raise RuntimeError(
            "refusing to start: production requires a startup-context token from "
            "the app-owned launcher"
        )
    if len(token.encode("utf-8")) < 32:
        raise RuntimeError(
            "refusing to start: production startup-context token must contain "
            "at least 32 bytes and must be launcher-generated"
        )


_reject_insecure_production()

# Administrator policy takes precedence over user settings. Production startup
# refuses a present policy that cannot be read or validated.
try:
    from enterprise_policy import load as _load_enterprise_policy

    _startup_policy = _load_enterprise_policy()
except Exception as _policy_error:
    if os.environ.get("MALBIT_PRODUCTION") == "1":
        raise
    _startup_policy = {}
    print(
        f"[policy] ignored invalid development policy: {_policy_error}", file=sys.stderr
    )

if _managed_recordings_root := _startup_policy.get("managed_recordings_root"):
    os.environ["MALBIT_RECORDINGS_DIR"] = _managed_recordings_root

# An external policy can supply a recordings override after config was
# isolated. Fence this path before use even if applying the policy failed.
if _development_isolation:
    _development_isolation.isolate_managed_recordings()
    # Post-job subprocesses inherit the same app-private export default.
    os.environ["_MALBIT_DEV_EXPORT_ROOT"] = str(application_data_root() / "exports")


_POLICY_RECORDING_ENABLED = _startup_policy.get("recording_enabled", True)
_POLICY_REQUIRES_ENCRYPTION = _startup_policy.get("require_content_encryption", False)

# The live application always stays offline, including inherited download flags.
from network_observer import install_local_only_runtime

install_local_only_runtime()

import numpy as np
import websockets

from stt import (
    StreamingSTT,
    MIN_DECODE_SEC,
    text_changed,
    MAX_UTTERANCE_SEC,
    _char_similarity,
    is_low_confidence,
    is_unclear_asr,
    ends_with_korean_sentence_final,
    finite_confidence,
    load_stt_config,
)
from translate_validators import production_blocking_failures
from translate import (
    OllamaTranslator,
    build_translator,
    canonical_negation_count,
    is_connection_error,
    is_deadline_exhaustion,
    is_untranslated_final,
    ping_ollama,
    TranslationError,
    UNTRANSLATED_SENTINEL,
)
from terminology import TerminologyEngine
import term_repair
from speaker import SpeakerTracker, SPEAKER_COLORS, SPEAKER_V2
from vad import EnergyVAD, analyze_voiced_audio
from dual_signal import SystemSignalMonitor
import vad_silero
import enhance
import dereverb
from echo import EchoGate
from cross_channel_dedup import CrossChannelDedup, suppression_trace
from audio_dsp import AudioDsp
from metrics import LatencyMetrics, channel_summaries
from asr_diagnostics import note_final as note_asr_final_diagnostic
import asr_hotword_bias
from asr.backend import asr_phase_timings
import cues  # WP-1 (plan 09): pure lexical cue detector, no consumer wired yet
import rolling_minutes
import rolling_open_items
import rolling_summary_wiring
from agc import AGC
from resource_arbiter import (
    JobCancelled,
    JobDeferred,
    OperationWatchdogTimeout,
    Priority as ResourcePriority,
    ResourceArbiter,
    ResourceJob,
    run_arbitrated,
    run_bounded,
)
from resource_monitor import ResourceMonitor
from platform_paths import (
    application_data_root, legacy_recordings_root as _recordings_base, sessions_root as _sessions_base,
)
from audio_protocol import (
    AudioTimeline,
    CaptureProtocolV3Admission,
    CaptureProtocolV3StateMachine,
)
from pcm import CanonicalPCM16
import capture_preview


def _make_agc(enabled: bool = False):
    """Build independent per-channel gain state for explicit offline evaluation."""
    if not enabled:
        return None
    return AGC(
        target_rms=0.05,
        max_gain_db=24.0,
    )


# --------------------------------------------------------------------------
# CM.005 / M0.011 / E0aM.009: capture -> committed-render span emitters.
#
# The span contract lives in eval/harness/trace.py; this module owns the five
# SIDECAR stages of it (`sidecar_frame_received`, `sidecar_audio_queue_admitted`,
# `sidecar_asr_committed`, `sidecar_translation_committed`,
# `sidecar_broadcast_sent`).  They exist so ONE trace ID, derived from
# protocol-v3 frame identity, can be followed from the OS audio callback all
# the way to a committed render in the HUD.
#
# Cost when disabled: `_SPAN_TRACER` is None, so every emitter is a single
# global load plus an `is None` test -- no env lookup, no allocation, no I/O on
# the per-frame path. The capture-render evaluator supplies the output path
# explicitly. Only traced eval frames can carry optional `trace_ids`.
# --------------------------------------------------------------------------
_SPAN_TRACER = None
#: Bound on the per-trace dedupe table.  A stage is recorded at its FIRST
#: occurrence for a trace ID (an utterance legitimately re-broadcasts, and the
#: span contract counts a stage once), so the table must not grow without
#: bound across a long meeting.
_SPAN_TRACE_MEMORY = 8192


class _SpanTracer:
    """Writes `capture_to_render` span-stage records for the sidecar process.

    Deliberately dumb: one lock, one TraceWriter, one bounded "already emitted"
    table.  It never raises into the audio path -- a tracing failure must never
    be able to damage a meeting -- but it also never invents a stage: if the
    caller has no trace ID (tracing off, or a frame with no protocol identity)
    nothing at all is written, and the span stays honestly OPEN.
    """

    def __init__(self, writer, span_stage_event, capture_trace_id):
        self._writer = writer
        self._span_stage_event = span_stage_event
        self._capture_trace_id = capture_trace_id
        self._lock = threading.Lock()
        self._seen: "collections.OrderedDict[tuple[str, str], bool]" = (
            collections.OrderedDict()
        )

    def trace_id(self, *, session_id, source, stream_epoch, start_sample):
        """Derive a frame's trace ID, or None when the identity is incomplete.

        Returning None (rather than minting something) is the whole point: a
        frame whose protocol identity cannot be reconstructed must not get a
        trace ID that the validator would then be unable to prove.
        """
        try:
            return self._capture_trace_id(
                session_id=session_id,
                source=source,
                stream_epoch=stream_epoch,
                start_sample=start_sample,
            )
        except Exception:
            return None

    def stage(self, trace_id, stage, detail=None):
        if not trace_id:
            return
        key = (trace_id, stage)
        with self._lock:
            if key in self._seen:
                return
            self._seen[key] = True
            while len(self._seen) > _SPAN_TRACE_MEMORY:
                self._seen.popitem(last=False)
            try:
                self._writer.write(
                    self._span_stage_event(
                        trace_id=trace_id,
                        stage=stage,
                        process_role="sidecar",
                        detail=detail,
                    )
                )
            except Exception as exc:  # pragma: no cover - tracing is best effort
                print(f"[sidecar] span trace write skipped: {exc}", file=sys.stderr)

    def stage_all(self, trace_ids, stage, detail=None):
        for trace_id in trace_ids or ():
            self.stage(trace_id, stage, detail)

    def close(self):
        try:
            self._writer.handle.close()
        except Exception:
            pass


def _init_span_tracer(path: Path, boot: str | None):
    """Build the capture-render evaluator's shared span tracer."""
    global _SPAN_TRACER
    if _SPAN_TRACER is not None:
        return _SPAN_TRACER
    try:
        # eval/ is a developer tree, not part of the packaged app, so the
        # import is lazy and its absence simply means "no tracing".
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from eval.harness.trace import (
            TraceWriter,
            capture_trace_id,
            span_stage_event,
        )

        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("w", encoding="utf-8")
        _SPAN_TRACER = _SpanTracer(
            TraceWriter(handle, boot=boot),
            span_stage_event,
            capture_trace_id,
        )
        print(f"[sidecar] capture->render span tracing to {path}", file=sys.stderr)
    except Exception as exc:
        print(f"[sidecar] span tracing unavailable: {exc}", file=sys.stderr)
        _SPAN_TRACER = None
    return _SPAN_TRACER


# R-14 (QA audit 2026-08-08 N-9): the sidecar's own process start, so
# time-to-first-translation can be reported against the honest cold-start
# origin (Python import + model loads + Ollama warm) and not just against the
# moment the user pressed Record.
PROCESS_START_T = time.time()
COLD_START_TTFT_TARGET_MS = 15_000
HOST = "127.0.0.1"
# WebSocket bind port (additive; default matches the historical hardcoded 8765).
PORT = get_startup_context().transport.ws_port
WS_PING_INTERVAL_SEC = 30.0
# Final mlx-whisper decodes run off-loop but its Metal/Python extension can
# still hold this process's GIL. A finite protocol-level timeout therefore
# kills a healthy loopback connection at exactly interval+timeout during real
# audio (10 s and 60 s were both reproduced). Send keepalive pings, but don't
# close solely because a pong couldn't be processed while local inference held
# the GIL. OS loopback closure plus the app-owned helper/UI supervisors remain
# the authoritative failure signals. A positive override restores a bounded
# timeout for diagnostic experiments.
_WS_PING_TIMEOUT_CONFIG = 0.0
WS_PING_TIMEOUT_SEC = _WS_PING_TIMEOUT_CONFIG if _WS_PING_TIMEOUT_CONFIG > 0 else None
SAMPLE_RATE = 16000
ASR_PRE_ROLL_MS = 400
ASR_PRE_ROLL_SAMPLES = ASR_PRE_ROLL_MS * SAMPLE_RATE // 1000
ASR_QUIET_MIC_STARTUP_SAMPLES = SAMPLE_RATE
ASR_SOFT_SPLIT_LOOKBACK_MS = max(
    1000, 4000
)
ASR_SOFT_SPLIT_LOOKBACK_SAMPLES = ASR_SOFT_SPLIT_LOOKBACK_MS * SAMPLE_RATE // 1000
ASR_SOFT_CAP_START_SAMPLES = 6 * SAMPLE_RATE
# Item 59 (Korean sentence-ending endpointing), default OFF. VAD-silence-only
# endpointing waits out the FULL hangover (MALBIT_EOS_HANGOVER_MS, 400-700 ms)
# even after a complete Korean sentence (-습니다/-요 family) has already been
# spoken -- and, symmetrically, can cut off content that never gets the
# hangover it needs. This flag lets a SHORT, already Silero-CONFIRMED pause
# (via vad_silero.recent_micro_silences, the same mechanism the long-utterance
# soft-splitter already uses -- see _soft_split_choice) trigger finalize early
# when the STT's committed/partial text already looks sentence-final. It is
# an ADDITIONAL signal layered on top of VAD silence detection, never a
# replacement: it cannot fire without a real confirmed pause already having
# begun, and the primary vad_silence/cap cuts are untouched. Off by default:
# unmeasured, and the text heuristic (stt.ends_with_korean_sentence_final) is
# a precision-first suffix match, not a parser -- ship this only after an A/B.
KO_ENDPOINT_BIAS_ENABLED = False
# How recent a Silero-confirmed micro-silence valley must be (relative to the
# newest audio) to count as "we are in a pause right now". Deliberately much
# smaller than ASR_SOFT_SPLIT_LOOKBACK_MS above (that one hunts backward
# across up to 4 s for the best long-utterance cut point; this one only ever
# wants to know about a pause that just started).
KO_ENDPOINT_LOOKBACK_MS = max(
    150, 300
)
KO_ENDPOINT_LOOKBACK_SAMPLES = KO_ENDPOINT_LOOKBACK_MS * SAMPLE_RATE // 1000
# Minimum accumulated utterance audio before the early-endpoint signal may
# fire at all -- guards against triggering on a one-syllable fragment whose
# committed text happens to share a suffix with a sentence-final morpheme.
KO_ENDPOINT_MIN_UTT_SEC = 0.6
PARTIAL_INTERVAL = 1.0
# LEGACY-TIER ONLY (R-10): read solely by `_stt_loop`'s partial branch, which is
# unreachable unless MALBIT_DRAFT_POLICY=legacy. See PARTIAL_TIER_ACTIVE below.
# seconds between live partial decodes. Default 1.0: 0.45 saturated the single
# Metal GPU queue (the final decode waited behind partials). Env-tunable so the
# first-on-screen text can be made faster (e.g. 0.6) when the GPU has headroom —
# especially paired with a small partial model (MALBIT_PARTIAL_STT_MODEL), which
# makes a partial decode ~38ms instead of ~800ms. The measured TTFT penalty of a
# concurrent turbo partial is small (~+108ms); MT-total grows more under load.
PARTIAL_EMIT_MS = 50
# NB (R-10): PARTIAL_EMIT_MS is NOT part of the dead partial tier despite the
# name — it throttles the FINAL translation's own token stream
# (_run_final_translation / _run_draft_translation), which runs under every
# policy. PARTIAL_INTERVAL below is the one that belongs to the dead tier.
LEVEL_MSG_INTERVAL = 0.25
# Never unloaded on Stop: the next meeting starts warm (owner rule: everything
# always runs, no economy tier). Opt-in only by editing this constant.
UNLOAD_ON_STOP = False
# U24 (meeting-upgrade-plan): cap on consecutive partial decodes skipped
# while a final MT call is in flight (GPU-contention scheduler) — bounds how
# long the live hypothesis/preview can go stale during a long MT stream.
# LEGACY-TIER ONLY (R-10): `_should_skip_partial` has no reachable caller unless
# MALBIT_DRAFT_POLICY=legacy. See PARTIAL_TIER_ACTIVE below.
MAX_PARTIAL_SKIPS_WHILE_MT_BUSY = 3
MAX_WS_FRAME = 256 * 1024
# V6 (Meeting Plan V2): a gap longer than this between consecutive ingested audio
# chunks means the machine was suspended (lid closed / sleep) — no live meeting
# ever starves audio for this long. On 2026-07-13 the evening session ran 14.4 h
# after the Mac slept in a bag and woke in a car, decoding near-silence into 13
# confident phantoms (incl. a domain-plausible "The coolant manifold is a good
# one."). On detection we DROP the stale utterance-in-progress so pre- and
# post-sleep audio are never stitched into one hallucination-prone buffer.
SLEEP_GAP_SEC = 30.0
DEBUG = get_config().debug_telemetry
# --- authoritative-ASR ingest queue depth (R-6, QA audit 2026-08-08 N-1) ---
#
# HISTORY, because this constant has rotted twice and the rot is expensive
# both times:
#   * It was 64 "chunks" when the pipeline still received ~4096-sample/~256 ms
#     buffers, i.e. ~16.4 s, and the relief valve dumped the WHOLE backlog on
#     overrun (Jul 21 audit, P0-3).
#   * It was then cut to 8 "chunks (~2s)" — a number that was only ever true
#     for 256 ms chunks. The capture helper has since been rewritten to ship
#     EXACTLY 640-sample / 40 ms frames (audiocap/mic_capture.swift, the
#     `frameCount = 640` render block), so those 8 frames held **320 ms**, not
#     2 s: ~6.4x less than the comment claimed, and less than a single
#     Whisper decode. Every sub-second consumer stall therefore shed live
#     speech, and because ingest() sheds BEFORE stt.add_audio()/vad.update()
#     the shed samples never reach the authoritative decode at all (see
#     _shed_frame below). A real packaged-app run lost 50.9% of its samples
#     this way.
#
# So the depth is expressed in SECONDS from here on, and the frame size it
# depends on is named rather than implied. _stt_loop removes the whole backlog
# in one drain, then runs its cheap VAD/admission logic at the native frame
# cadence; a deeper queue costs only bounded memory (640 samples x 4 bytes x
# 250 = 640 KB per channel), not an artificial ASR-silence buffer.
CAPTURE_FRAME_SAMPLES = 640  # 40 ms @ 16 kHz
# WP-C1 (2026-08-17 capture-corruption fix; MASTER_CHECKLIST items 100-106):
# 30 ms is comfortably larger than ordinary sub-frame scheduling wobble but
# far smaller than AudioTimeline's own 2 s hard-epoch-reset, and smaller than
# half of one 40 ms transport handoff, so a genuine dropped frame is still
# padded almost in full — only jitter within a frame's own delivery window is
# absorbed. NO_DROP ships default-on: discarding real captured audio to
# satisfy a wall-clock model has no scenario where it is preferable to
# keeping it (the raw-audio-preservation invariant, K6) — a correctness fix,
# not new product behavior, so it ships default-on like other pure bug fixes.
CAPTURE_ALIGN_DEADBAND_SAMPLES = round(30 * SAMPLE_RATE / 1000)
CAPTURE_ALIGN_NO_DROP = True
# Off by default: verbose, diagnostic-only, meant for a deliberately-run
# capture session (e.g. eval/scoreboard.py) investigating a suspected repeat
# of the 17 Aug corruption, not for every meeting.
CAPTURE_ALIGN_TRACE = False
AUDIO_QUEUE_SECONDS = 10.0
AUDIO_QUEUE_MAXSIZE = max(8, round(AUDIO_QUEUE_SECONDS * SAMPLE_RATE / CAPTURE_FRAME_SAMPLES))
# Self-check so a future frame-size change cannot silently shrink the window
# again: this is what the queue really holds at the frame size above.
AUDIO_QUEUE_SECONDS_ACTUAL = AUDIO_QUEUE_MAXSIZE * CAPTURE_FRAME_SAMPLES / SAMPLE_RATE
# P2-4: a shed BURST (several drops in quick succession -- real, sustained
# content loss) is a different signal from an isolated stray drop under a
# momentary stall. This window/threshold is a discrete-event detector layered
# on top of the existing cumulative _audio_dropped_ms total, not a replacement
# for it.
SHED_BURST_WINDOW_SEC = 2.0
SHED_BURST_THRESHOLD = 3
# Owner rule: live audio is never dropped.  When the ASR queue is full the
# overflow waits here, in order, and is fed back as soon as ASR has room (and
# is drained before Stop flushes).  Overflow stays in RAM: re-reading it from
# the canonical PCM would skip the echo-cancel/enhance/AGC views the live frame
# already went through (re-introducing echo into the mic transcript), so the
# ceiling is hours (~1.8 GB/channel) and the real limit is free RAM.  Past that
# ceiling, when free RAM is truly exhausted, or past the Stop deadline, the
# remainder is shed and reported honestly through _shed_frame.
BACKLOG_MAX_FRAMES = 4 * 3600 * 25
BACKLOG_RAM_CHECK_MIN_DEPTH = 1500  # only probe RAM once ~1 min behind
BACKLOG_RAM_CHECK_EVERY_SEC = 5.0
BACKLOG_RAM_FLOOR_BYTES = 256 << 20  # macOS "free pages" is a strict lower bound
STOP_BACKLOG_DRAIN_SEC = 60.0
# R-8/F-04: minimum seconds between DURABLE shed-fault journal writes. The
# first loss of a session is always journaled; after that the write is
# aggregated, because mark_processing_fault costs 3 fsyncs + a tmp-rename and
# firing it 25x/second/channel lengthens the very stall that causes shedding.
SHED_FAULT_INTERVAL_SEC = 5.0
# R-7: depth of the detached post-EOS speaker-labeling queue. Labels are
# disposable, so this is deliberately small — its only job is to absorb a burst
# of finalizes while one CAM++ admission is waiting, never to buffer a meeting.
SPEAKER_JOB_QUEUE_MAXSIZE = 64
DRAFT_POLICY = get_startup_context().draft_policy

# --- R-10 (QA audit 2026-08-08 N-4): the partial/preview streaming tier ------
#
# STATE OF THIS TIER, stated once, here, because it was previously only
# discoverable by tracing a call graph — and every comment near the code
# described it as if it were running.
#
# Under the SHIPPED default (`MALBIT_DRAFT_POLICY=final_whisper`) the
# whole tier is unreachable. Its sole entry point, `_commit_tick`, is called
# from exactly one place in `_stt_loop`, behind the explicit `legacy` or
# `alignatt` policies. So
# under the default:
#   * LocalAgreement never commits (`StreamingSTT.commit_step` is never called),
#     therefore `stt.committed_text` is permanently "" and `stt.language`
#     permanently "" between utterances — which is what makes the two
#     documented cheap exits in `_final_decode_language` unreachable (R-11) and
#     the first-utterance language prior cold (R-12);
#   * no `hypothesis` and no `committed` messages are ever broadcast from here;
#   * no preview MT is ever enqueued, so MT_DEFER_SEC / CLAUSE_MIN_CHARS /
#     SENTENCE_FINAL's preview use are all inert;
#   * `_should_skip_partial` is never called, so PARTIAL_INTERVAL and
#     MAX_PARTIAL_SKIPS_WHILE_MT_BUSY are inert and `partial_skips` is
#     permanently 0 in every persisted row.
#     (PARTIAL_EMIT_MS is NOT in this list — see its definition above.)
#
# The optional `apple_final_whisper` profile uses the Apple draft-ASR caption
# tier (`draft_asr.py`), which is a different mechanism and is macOS-only.
#
# Nothing here is deleted: a separate effort is building streaming incremental
# MT and will land in this seam. `PARTIAL_TIER_ACTIVE` exists so the answer to
# "does any of this run?" is one boolean instead of an inference, and so a test
# can assert what the shipped profile really does (see
# sidecar/tests/test_default_profile.py).
PARTIAL_TIER_ACTIVE = DRAFT_POLICY in {"legacy", "alignatt"}
MT_PREVIEW_ENABLED = PARTIAL_TIER_ACTIVE


def draft_script_matches(text: str, language: str) -> bool:
    """Conservative draft-only script check; finals use authoritative gates."""
    has_hangul = any("HANGUL" in unicodedata.name(ch, "") for ch in text)
    has_latin = any("LATIN" in unicodedata.name(ch, "") for ch in text)
    has_kana_or_han = any(
        (
            "HIRAGANA" in unicodedata.name(ch, "")
            or "KATAKANA" in unicodedata.name(ch, "")
            or "CJK UNIFIED" in unicodedata.name(ch, "")
        )
        for ch in text
    )
    if language == "ko":
        return has_hangul or not (has_latin or has_kana_or_han)
    return not has_hangul and not has_kana_or_han


def _is_sleep_gap(
    now: float, last_ingest: float, threshold: float = SLEEP_GAP_SEC
) -> bool:
    """Pure decision: True when the wall-clock gap since the previous ingested
    chunk exceeds `threshold` (and there WAS a previous chunk), i.e. the process
    was suspended. Extracted for unit testing without driving the audio loop."""
    return last_ingest > 0.0 and (now - last_ingest) > threshold


# V7 (Meeting Plan V2): a sample at/above this magnitude is treated as clipped.
# The 2026-07-13 evening capture drove 5.2% of samples into the rails (a loud /
# close mic), which mangles ASR — surfacing the clip ratio lets the HUD warn
# "mic too hot" instead of the damage only being discoverable in the saved file.
CLIP_THRESHOLD = 0.98
CLIP_WARN_RATIO = 0.01


def _clipped_count(audio: np.ndarray) -> int:
    """Number of samples in `audio` at or above the clipping magnitude. Pure,
    O(n) numpy — extracted so the ratio logic is unit-testable off the hot path."""
    if audio is None or len(audio) == 0:
        return 0
    return int(np.count_nonzero(np.abs(audio) >= CLIP_THRESHOLD))


# --- Phase 3 streaming knobs (LEGACY-TIER ONLY — see PARTIAL_TIER_ACTIVE) ---
# Both constants below are read only from `_on_committed`, which only
# `_commit_tick` calls, which only runs under MALBIT_DRAFT_POLICY=legacy.
# Defer the direction decision + first incremental MT until the utterance buffer
# is confident, so a tiny opening fragment can't flip direction (FIX 7).
# Lowered 1.5 -> 0.8s so previews paint sooner; the per-utterance language lock
# (LANG_LOCK_MIN_SEC = 1.0) plus the EOS reconcile still guard direction.
MT_DEFER_SEC = 0.8
# Minimum newly-committed characters before we enqueue an incremental clause MT
# (unless a sentence-final punctuation closes the clause earlier).
CLAUSE_MIN_CHARS = 24
# Sentence-final punctuation that closes a clause for incremental MT.
SENTENCE_FINAL = (".", "!", "?", "…", "。", "！", "？")
DEFAULT_SPEAKER = "Speaker"
DEFAULT_SPEAKER_COLOR = "#888888"
# R8 (2026-08-26): fixed CHANNEL label/color for the laptop microphone in a
# dual-capture meeting. A room mic can contain the owner and every in-room
# participant, so calling 393/404 rows "You" was false attribution. "Room"
# states what the routing proves without claiming diarization or identity.
MIC_SPEAKER_LABEL = "Room"
# 2026-07-26 (design pass): pure white — the brightest step, uniquely reserved
# (speaker.SPEAKER_COLORS' grayscale ramp starts below white for this reason).
MIC_SPEAKER_COLOR = "#FFFFFF"


def _color_for_speaker_label(label: str) -> str:
    """V18 (Meeting Plan V2): same numbering/color-cycling rule as
    speaker.SpeakerTracker._result, so a diarization-assigned "Speaker N"
    always gets the same color the live tracker would have given it."""
    if label == MIC_SPEAKER_LABEL:
        return MIC_SPEAKER_COLOR
    try:
        num = int(label.split()[-1]) if label.startswith("Speaker") else 1
    except (ValueError, IndexError):
        num = 1
    return SPEAKER_COLORS[(num - 1) % len(SPEAKER_COLORS)]


THOUGHT_GAP_SEC = 1.4
# A fragment the accumulator holds as incomplete is translated at once instead
# of after THOUGHT_GAP_SEC of silence. The result is adopted if the thought
# flushes with unchanged text, and cancelled if it is extended. The only switch.
PROVISIONAL_THOUGHT_MT = True
THOUGHT_MAX_SEC = 8.0
# 2026-08-07 (Phase 3): the same backstop measured in SPEECH rather than in
# wall-clock — see ThoughtAccumulator._exceeds_duration_ceiling for why the two
# are not the same number and cannot share one knob. It must sit above
# MALBIT_MAX_UTT_SEC (8.0): the ceiling is tested AFTER a fragment merges in,
# so a value at or below one utterance's own length would close every thought
# before anything could ever join it — which is exactly the fragmenting this
# phase exists to stop. 12.0 leaves room for one 8.2 s cap-cut tile plus its
# continuation, or for several short fragments, and bounds how long a held
# fragment can wait for its verb. The Korean of a still-accumulating thought is
# already on screen (_finalize emits `confirmed` for the active thought at every
# fragment); it is only the ENGLISH that waits for the sentence to finish.
THOUGHT_MAX_AUDIO_SEC = 12.0
# Live overlap detection (2026-07-25): per-UTTERANCE overlap check at EOS, in
# its own dedicated background thread (never the MT worker thread, never the
# live translation critical path) — NOT a continuous rolling window. Default
# off. Runs sherpa's pyannote-seg-3.0 model on CPU (same model diarize.py's
# offline pass already uses), so it does not contend with Ollama/mlx-whisper
# for the GPU; explicit design decision to bypass ResourceArbiter for this
# first cut rather than add a new resource class for CPU-only, already-
# thread-isolated, default-off work — revisit if real usage shows it
# meaningfully competes with VAD/embedding CPU work on a loaded machine.
OVERLAP_LIVE = False
OVERLAP_THRESHOLD = 0.3
REVISION_QE_GATE_ENABLED = False


import datetime as _datetime
import subprocess
import meeting_export
import notes_export

_subprocess = subprocess

# Opt-in v3 durable-storage wiring (session_v3_mirror=true). Imports nothing
# from this module, so it is safe here rather than down with session_recovery.
import session_v3_bridge

SESSION_SAMPLE_RATE = 16000  # the pipeline runs at 16 kHz mono end-to-end


def _application_support_base() -> str:
    return str(application_data_root())


import session_recovery
import authoritative_result
import terminal_delivery
import session_purge
import session_lifecycle

_PERSISTENCE_FAILURES_LOGGED: dict[str, int] = {}


def _log_persistence_failure(what: str, error: BaseException) -> None:
    """Log a failed result save at the 1st, 10th, 100th ... time per distinct cause.

    A job that cannot be saved is retried; without this every retry printed the
    same generic line and hid the OS error behind it (WinError 3, a path past
    260 characters, looked like "cannot be written" 600 times). The count says
    how often a cause really happens.
    """
    reason = session_lifecycle.failure_reason(error)
    if reason in _PERSISTENCE_FAILURES_LOGGED:
        count = _PERSISTENCE_FAILURES_LOGGED[reason] = _PERSISTENCE_FAILURES_LOGGED[reason] + 1
        if count != 10 ** (len(str(count)) - 1):
            return
    else:
        count = 1
        if len(_PERSISTENCE_FAILURES_LOGGED) < 64:
            _PERSISTENCE_FAILURES_LOGGED[reason] = 1
    print(
        f"[recorder] {what} persistence failed: {error}; cause: {reason} "
        f"(occurrence {count}; logged again at 10, 100, 1000 ...)",
        flush=True,
    )


session_recovery.bind_main_module(sys.modules[__name__])
from session_recovery import (
    CanonicalAppendDisposition,
    CanonicalAppendTicket,
    CanonicalAppendTicketState,
    SessionPersistenceError,
    SessionRecorder as SessionRecorder,
    DurableSessionRecorder,
    _new_session_recorder,
    recover_durable_sessions,
    outstanding_session_work as outstanding_session_work,
    _read_pending_final_jobs as _read_pending_final_jobs,
    _spans_from_manifest as _spans_from_manifest,
    recover_orphaned_sessions,
)

# Module-level singleton so diagnostics, capture and translation share the
# active session. Format 1 remains readable/rollbackable for one release.
_RECORDER = _new_session_recorder()

# Live server reference for process-local recorder warnings. The recorder runs
# on capture threads and cannot await WebSocket I/O. Keeping the bridge here
# preserves that separation: it schedules one authenticated broadcast on the
# server loop and is a no-op before startup or after shutdown.
_ACTIVE_SERVER = None


def note_low_disk(
    detail: str, *, free_bytes: int | None = None, level: str = "warning"
) -> None:
    """Surface the durable recorder warning to the connected HUD."""
    server = _ACTIVE_SERVER
    loop = getattr(server, "loop", None) if server is not None else None
    if (
        server is None
        or loop is None
        or not getattr(loop, "is_running", lambda: False)()
    ):
        return
    message = {
        "type": "storage_warning",
        "detail": str(detail),
        "storage_level": "critical" if level == "critical" else "warning",
        "free_bytes": int(free_bytes) if free_bytes is not None else None,
        "session_id": getattr(_RECORDER, "session_id", None),
    }
    try:
        asyncio.run_coroutine_threadsafe(server.broadcast(message), loop)
    except Exception:
        # The durable session.json warning remains authoritative if the UI is
        # disconnecting at this exact moment.
        pass


def _dbg(line: str):
    """Emit one prefixed diagnostic line when MALBIT_DEBUG=1. Cheap no-op
    otherwise. Used to make a live mic session self-explanatory: each utterance
    prints a [vad]/[stt]/[thought]/[speaker] line covering why it was
    kept/dropped, merged/flushed, and which speaker it landed on. When a session
    is recording with DEBUG on, the same line is also written to its debug.log."""
    if DEBUG:
        print(line, flush=True)
    _RECORDER.log(line)


def _fmt(v, places: int = 4):
    """Compact float formatting for debug lines; 'na' for None."""
    if v is None:
        return "na"
    try:
        return f"{float(v):.{places}f}"
    except (TypeError, ValueError):
        return str(v)


def _clip(text: str, n: int = 60) -> str:
    t = (text or "").replace("\n", " ")
    return t if len(t) <= n else t[: n - 1] + "…"


def _log_vad_gate(gate: dict):
    _dbg(
        f"[vad] accepted={gate.get('accepted')} reason={gate.get('reason')} "
        f"voiced_ms={int(gate.get('voiced_ms') or 0)} "
        f"voiced_ratio={_fmt(gate.get('voiced_ratio'), 2)} "
        f"rms={_fmt(gate.get('rms'))} "
        f"rms_over_noise={_fmt(gate.get('rms_over_noise'), 2)} "
        f"dynamic_ratio={_fmt(gate.get('dynamic_ratio'), 2)}"
    )


def _log_stt(res: dict, lang: str):
    diag = res.get("diag") or {}
    raw = diag.get("raw_text", res.get("text", ""))
    state = (
        "DROPPED"
        if diag.get("dropped")
        else ("EMPTY" if not res.get("text") else "kept")
    )
    _dbg(
        f"[stt] {state} lang={lang} utt={_fmt(diag.get('utterance_sec'), 2)}s "
        f"alp={_fmt(diag.get('avg_logprob'), 2)} nsp={_fmt(diag.get('no_speech_prob'), 2)} "
        f"reason={diag.get('reason', 'na')} text={_clip(raw)!r}"
    )


def _log_thought(flushed: list, current: dict, flushed_ids: set):
    for t in flushed:
        _dbg(
            f"[thought] FLUSH id={t.get('id')} reason={t.get('flush_reason', 'na')} "
            f"speaker={t.get('speaker')} text={_clip(t.get('text', ''))!r}"
        )
    if current.get("id") not in flushed_ids:
        action = "MERGE_INTO_ACTIVE" if not current.get("complete") else "FLUSH"
        _dbg(
            f"[thought] {action} id={current.get('id')} "
            f"text={_clip(current.get('text', ''))!r}"
        )


def _log_speaker(speaker: dict):
    _dbg(
        f"[speaker] {speaker.get('speaker')} cos={_fmt(speaker.get('confidence'), 3)} "
        f"new={speaker.get('is_new')}"
    )


def _ends_sentence(text: str) -> bool:
    return (text or "").rstrip().endswith(SENTENCE_FINAL)


def _is_cjk_char(ch: str) -> bool:
    o = ord(ch)
    return (
        0xAC00 <= o <= 0xD7A3
        or 0x1100 <= o <= 0x11FF
        or 0x3130 <= o <= 0x318F
        or 0x4E00 <= o <= 0x9FFF
        or 0x3040 <= o <= 0x30FF
    )


def _is_hangul_syllable(ch: str) -> bool:
    return 0xAC00 <= ord(ch) <= 0xD7A3


# Whole first tokens that can only be a bound case particle, never a word
# (을지로 / 로봇 / 에어 are words and are NOT matched: the token must be equal).
_KO_BOUND_PARTICLES = frozenset(
    {"를", "을", "에서", "에게", "한테", "으로", "께서", "부터", "까지", "보다"}
)


def _join_fragments(left: str, right: str) -> str:
    a, b = (left or "").strip(), (right or "").strip()
    if not a:
        return b
    if not b:
        return a
    # 2026-08-07 (Phase 3): Korean is space-delimited, Chinese and Japanese are
    # not. Gluing two Hangul fragments together was harmless while merges were
    # rare and nearly always happened across a comma (which carries its own
    # space); now that a dangling particle holds a fragment for merge, the
    # common join is bare Hangul-to-Hangul and "…책임한테" + "자료를" was coming
    # out as "…책임한테자료를" — one nonsense eojeol, handed to MT and to the
    # terminology matcher, which both index on eojeol boundaries. A Korean
    # continuation gets its space; the CJK no-space rule keeps the rest.
    if _is_hangul_syllable(a[-1]) and _is_hangul_syllable(b[0]):
        # K4: a segment that opens with a case particle was cut mid-eojeol
        # ("…검사 설비" + "를 준비하는"): the particle belongs to the word before.
        if b.split()[0] in _KO_BOUND_PARTICLES:
            return a + b
        return a + " " + b
    if _is_cjk_char(a[-1]) and _is_cjk_char(b[0]):
        return a + b
    return a + " " + b


_INCOMPLETE_ENDINGS = {
    "a",
    "an",
    "the",
    "to",
    "of",
    "for",
    "with",
    "and",
    "or",
    "but",
    "because",
    "if",
    "when",
    "while",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "need to",
    "going to",
    "want to",
    "talk about is",
    "you know",
    "i mean",
    # Broadened (measured: conversational fragments like "I feel like…",
    # "when it comes to…", "some of…" were wrongly treated as COMPLETE and sent
    # to MT standalone, which then invented an ending). Trailing prepositions,
    # conjunctions, pronouns, and lead-in phrases signal an unfinished thought
    # to hold for merge with the next fragment.
    "like",
    "so",
    "as",
    "at",
    "in",
    "on",
    "from",
    "by",
    "about",
    "into",
    "than",
    "then",
    "that",
    "which",
    "who",
    "my",
    "your",
    "our",
    "their",
    "we",
    "they",
    "it",
    "this",
    "these",
    "those",
    "some",
    "any",
    "it comes to",
    "when it comes to",
    "some of",
    "kind of",
    "sort of",
    "have to",
    "has to",
    "had to",
    "trying to",
    "about to",
    "supposed to",
}
_COMPLETE_IT_INSPECTIONS = {"check it", "inspect it", "verify it", "measure it", "confirm it"}


# V12: Korean connective/non-final endings (연결어미) — a fragment ending in one
# of these is grammatically mid-sentence, so it should merge with the next
# fragment rather than be translated alone. Only consulted when the streaming
# Silero segmenter is active (MALBIT_VAD_STREAM=silero), which cuts at pauses that
# often fall mid-clause in verb-final Korean; the energy-VAD path is unchanged.
_KO_CONNECTIVE_ENDINGS = (
    "고",
    "서",
    "아서",
    "어서",
    "여서",
    "는데",
    "ㄴ데",
    "은데",
    "인데",
    "니까",
    "으니까",
    "면",
    "으면",
    "지만",
    "며",
    "으며",
    "거나",
    "든지",
    "면서",
    "는데도",
    "라서",
    "라고",
    "다고",
    "냐고",
    "자고",
)


def _ko_merge_enabled() -> bool:
    return vad_silero.stream_enabled()


# 2026-08-07 (Phase 3, ROOT_CAUSE_2026-08-07 §6): Korean case/adverbial particles
# and the adnominal ending, as the LAST thing an utterance says.
#
# _KO_CONNECTIVE_ENDINGS above catches verbs left mid-sentence (…하고, …해서).
# It does not catch the other half of the problem, which a 90 s replay of
# recordings/2026-07-13_09-02-21 (640–730 s) showed is just as common: the cut
# lands after a NOUN's particle, with the verb that governs it still unspoken.
# Four of nine rows in that replay flushed as `looks_complete` while ending on
# "…정리를" (object marker), "…유권석 책임한테" (dative), "…얘기했던" (adnominal —
# grammatically REQUIRES a following noun). Each was then handed to MT alone,
# which is precisely the "invents a complete instruction from an incomplete
# clip" bucket in the owner's review: "그래서 그리고 유권석 책임한테" came back as
# "So and then to Yu Won-suk responsibility".
#
# Deliberately conservative. The subject/topic markers 이/가/은/는 and 도/만 are
# LEFT OUT even though they are also particles, because this project's own
# domain vocabulary ends in those syllables as ordinary nouns — 초도가, 원가,
# 단가, 평가, 제도, 정도 — and a sentence really can end on one of them. The
# tails below are ones a Korean sentence essentially never ends on, so a false
# merge is unlikely; the cost of a miss is only that a fragment stays a
# fragment, while the cost of a false merge is a delayed, wrongly-joined row.
_KO_INCOMPLETE_TAILS = (
    # object / possessive / locative / directional / instrumental
    "를",
    "을",
    "의",
    "에",
    "에서",
    "에게",
    "에게서",
    "한테",
    "한테서",
    "께",
    "께서",
    "으로",
    "로",
    "에서부터",
    "부터",
    "까지",
    "보다",
    "처럼",
    "만큼",
    # comitative / listing
    "와",
    "과",
    "랑",
    "이랑",
    "하고서",
    # adnominal: must be followed by the noun it modifies
    "던",
)


def _ends_ko_particle(text: str) -> bool:
    """True if `text` ends on a Korean particle/adnominal that grammatically
    requires more to follow, ignoring any sentence punctuation Whisper appended.

    Every entry in _KO_INCOMPLETE_TAILS is a Hangul syllable, so a match is by
    construction impossible on a Latin- or kana-script tail — no separate
    script guard is needed and none is written here, because a guard that
    cannot change an answer only invites a test that cannot fail."""
    return (text or "").rstrip(" .,!?…。！？").endswith(_KO_INCOMPLETE_TAILS)


# K4 (external translation review): a Korean segment cut before its predicate
# ends on a noun, so it was handed to MT alone and came back as a confident,
# invented claim ("...and the equipment is urgently needed"). Korean is
# verb-final: a clause that is not closed by a verb/clause ending cannot be
# translated with certainty, so it is held for merge exactly like a dangling
# particle above.
#
# Positive list of the last syllable of a predicate or clause ending (-다, -요,
# -까, -죠, -고, -서, -면, -는데, -지만 via 만, -네, -군, -지, -어/-아, ...): text
# ending in one of these behaves exactly as before. 이/가/은/는/도/만 stay
# "not held" for the same reason _KO_INCOMPLETE_TAILS leaves them out: domain
# nouns end in them (초도가, 원가, 정도, 제도) and -지만/-는데도 end in 만/도.
# Conservative on purpose: a noun that happens to end in one of the listed
# syllables (작업자) is simply not held, which is today's behaviour.
_KO_PREDICATE_FINAL_SYLLABLES = frozenset("다요까죠고서면데네군나냐지걸래어아여야라자게든니며")
_KO_AMBIGUOUS_FINAL_SYLLABLES = frozenset("이가은는도만")


def _ends_ko_without_predicate(text: str) -> bool:
    """True for a multi-word Korean segment that ends on a noun/particle rather
    than a predicate or clause ending. Whisper's invented trailing "."/"!" is
    ignored (as for particles above); a "?" is a finished-sentence signal and
    a single word is a complete answer, so neither is held."""
    stripped = (text or "").strip()
    if stripped.endswith(("?", "？")):
        return False
    tail = stripped.rstrip(" .,!…。！")
    if len(tail.split()) < 2 or not _is_hangul_syllable(tail[-1]):
        return False
    return (
        tail[-1] not in _KO_PREDICATE_FINAL_SYLLABLES
        and tail[-1] not in _KO_AMBIGUOUS_FINAL_SYLLABLES
    )


def _ko_clause_unfinished(text: str) -> bool:
    """The message-level form of the two Korean hold rules (`confirmed.
    incomplete_clause`): the text stops before the word that closes its clause."""
    return _ends_ko_particle(text) or _ends_ko_without_predicate(text)


def _looks_incomplete(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return True
    # Checked BEFORE the punctuation short-circuit below, and it is the only
    # rule here allowed to outrank it. Whisper routinely ends a mid-sentence
    # chunk with a full stop it invented from the audio simply stopping, and
    # that invented period is precisely what convinced the accumulator these
    # fragments were whole sentences. A Korean sentence cannot end on -를 or
    # -한테 or -던, so when the tail under the punctuation is one of those, the
    # punctuation is the thing that is wrong, not the grammar (2026-08-07).
    #
    # Unlike _KO_CONNECTIVE_ENDINGS below this is NOT gated on
    # _ko_merge_enabled(): that list is a silero-segmenter tuning (silero cuts
    # at pauses that fall mid-clause), whereas a dangling particle means the
    # sentence is unfinished no matter which VAD produced the cut — on the
    # energy-VAD path, where the blind 8 s cap does the cutting, more so.
    if _ends_ko_particle(stripped):
        return True
    # K4: same reasoning, same precedence over Whisper's invented full stop.
    if _ends_ko_without_predicate(stripped):
        return True
    if _ends_sentence(stripped):
        return False
    if stripped.endswith((",", ";", ":")):
        return True
    if _ko_merge_enabled():
        # Strip trailing sentence punctuation Whisper may append after a
        # connective, then test the raw (case-preserving) Korean tail.
        ko_tail = stripped.rstrip(" .,!?…。！？")
        if ko_tail.endswith(_KO_CONNECTIVE_ENDINGS):
            return True
    lower = " ".join(stripped.lower().split())
    if lower.removeprefix("please ") in _COMPLETE_IT_INSPECTIONS:
        return False
    return any(lower == ending or lower.endswith(f" {ending}") for ending in _INCOMPLETE_ENDINGS)


class ThoughtAccumulator:
    """Merge VAD-sized fragments into one semantic thought before final MT."""

    def __init__(self, next_id):
        self._next_id = next_id
        self.active: dict | None = None

    def reset(self):
        self.active = None

    def ensure_active(
        self, language: str, direction: str, speaker: str, color: str, now: float
    ) -> dict:
        if self.active is None:
            self.active = {
                "id": self._next_id(),
                "text": "",
                "language": language,
                "direction": direction,
                "speaker": speaker,
                "speakerColor": color,
                "start": now,
                "last": now,
                "complete": False,
                "audio_start": None,  # session-audio-clock span (seconds), for re-label
                "audio_end": None,
            }
        return self.active

    def pop_active(self, reason: str) -> dict | None:
        """Close out the active thought slot and return it for the caller to
        emit/enqueue — UNLESS its accumulated text is empty/whitespace-only,
        in which case the slot is cleared and None is returned instead.

        Jul 21 audit P0-1: `ensure_active()` can create a text="" stub (a
        thought pre-registered at commit-time, before its first real
        fragment lands) that then never receives any text — e.g. the
        utterance's decode comes back empty (hallucination/no-speech) and
        `_finalize` returns before ever calling `add_fragment`. That stub
        was previously left sitting in `self.active` until some later,
        unrelated fragment's no-merge check (most commonly a same-direction
        `gap_too_long`) flushed it as if it were a real completed thought —
        the observed 79-blank-row/session bug. "Non-empty normalized source
        text" is the invariant a thought must satisfy before it may leave
        the accumulator to become a translation job / UI row / recorded
        line; this is the single choke point that enforces it for every
        flush path (no-merge, in-place completion, and the Stop-time flush
        in Pipeline.stop_and_flush)."""
        thought = self.active
        if thought is None:
            return None
        if not str(thought.get("text", "")).strip():
            self.active = None
            return None
        return self._finish_active(reason)

    def add_fragment(
        self,
        text: str,
        language: str,
        direction: str,
        speaker: str,
        color: str,
        now: float,
        uid: int | None = None,
        audio_start: float | None = None,
        audio_end: float | None = None,
        provisional: bool = True,
    ) -> tuple[list[dict], dict]:
        flushed: list[dict] = []
        if self.active is not None:
            no_merge = self._no_merge_reason(
                language, direction, speaker, now, audio_start=audio_start
            )
            if no_merge:
                finished = self.pop_active(no_merge)
                if finished is not None:
                    flushed.append(finished)
        thought = self.ensure_active(language, direction, speaker, color, now)
        if uid is not None and not thought.get("utteranceIds"):
            thought["utteranceIds"] = []
        if uid is not None:
            thought["utteranceIds"].append(uid)
        thought["text"] = _join_fragments(thought["text"], text)
        thought["language"] = language
        thought["direction"] = direction
        thought["speaker"] = speaker
        thought["speakerColor"] = color
        # V18 (Meeting Plan V2): latest-fragment-wins, same convention as
        # speaker/speakerColor above — a merged thought reflects its most
        # recent speaker assignment's confidence.
        thought["speakerProvisional"] = provisional
        thought["last"] = now
        # Grow the thought's audio time-span to cover every merged fragment.
        if audio_start is not None:
            cur = thought.get("audio_start")
            thought["audio_start"] = (
                audio_start if cur is None else min(cur, audio_start)
            )
        if audio_end is not None:
            cur = thought.get("audio_end")
            thought["audio_end"] = audio_end if cur is None else max(cur, audio_end)
        flush_reason = self._flush_reason(thought)
        if flush_reason:
            finished = self.pop_active(flush_reason)
            if finished is not None:
                flushed.append(finished)
                return flushed, finished
            # Defensive only (P0-1): flush_reason fired but the text was
            # somehow still blank after the merge above — never surface an
            # empty thought as `current` either. `thought` still holds
            # whatever (non-flushed) state pop_active left in self.active.
            return flushed, thought
        return flushed, thought

    def pop_after_silence(self, silence_ms: float) -> dict | None:
        if silence_ms < THOUGHT_GAP_SEC * 1000:
            return None
        return self.pop_active("idle_silence")

    def _speech_gap(self, now: float, audio_start: float | None) -> float:
        """How long the SPEAKER was silent between the active thought and the
        fragment now arriving.

        2026-08-07 (Phase 3, ROOT_CAUSE_2026-08-07 §6). This used to be
        `now - thought["last"]`, and `now` is `stt_done` — wall-clock time,
        stamped after the decode. On an idle machine that approximates the
        pause in the audio. Under sustained speech it does not: the same 90 s
        Korean replay that motivated this measured stt_ms up to 9.7 s, so two
        utterances that are CONTIGUOUS in the audio arrive several seconds
        apart in wall-clock, sail past THOUGHT_GAP_SEC, and the incomplete
        thought is flushed with `gap_too_long` — waiting for a continuation
        that had in fact already been captured and was merely still in the
        queue. Two of nine rows in that replay were lost this way, each one
        having correctly been held for merge one step earlier.

        The session-audio timeline says what actually happened: utterance
        spans are contiguous while someone keeps talking, and a real hole
        opens when the VAD gate rejects silence in between (the same replay
        shows a 27 s hole where nobody spoke). So the gap is read from that
        clock when both ends are known — a measurement the machine's own
        backlog cannot move — and falls back to wall-clock when they are not
        (the batch/stop-flush paths, and every caller that passes no spans).
        """
        thought = self.active or {}
        prev_end = thought.get("audio_end")
        if audio_start is not None and prev_end is not None:
            return max(0.0, float(audio_start) - float(prev_end))
        return now - float(thought.get("last") or now)

    def _no_merge_reason(
        self,
        language: str,
        direction: str,
        speaker: str,
        now: float,
        audio_start: float | None = None,
    ) -> str:
        """Empty string => the incoming fragment CAN merge with the active
        thought. Otherwise a short reason the active thought must flush first."""
        thought = self.active
        if thought is None:
            return ""
        if thought["language"] != language:
            return "language_change"
        if thought["direction"] != direction:
            return "direction_change"
        if speaker and thought.get("speaker") and speaker != thought.get("speaker"):
            return "speaker_change"
        if self._speech_gap(now, audio_start) > THOUGHT_GAP_SEC:
            return "gap_too_long"
        if not _looks_incomplete(thought.get("text", "")):
            return "active_looks_complete"
        return ""

    def _exceeds_duration_ceiling(self, thought: dict) -> bool:
        """The backstop that stops one thought growing without end.

        Same 2026-08-07 correction as `_speech_gap`: `last - start` is
        wall-clock, so under load the ceiling fired on how long the PIPELINE
        took rather than on how much the SPEAKER said, and the amount of
        speech one thought could hold shrank as the machine got busier — a
        merge budget that evaporates at exactly the moment the backlog is
        creating the fragments. Measured on the audio span it is a real,
        load-independent bound on merged speech.

        It gets its own constant rather than reusing THOUGHT_MAX_SEC because
        the two quantities are not interchangeable: 8.0 s of wall clock is a
        sane wait, but 8.0 s of AUDIO is shorter than a single MALBIT_MAX_UTT_SEC
        utterance, so reusing it would close every thought before a second
        fragment could arrive. Tested AFTER the merge, so a thought may finish
        one fragment past the bound and never more."""
        start, end = thought.get("audio_start"), thought.get("audio_end")
        if start is not None and end is not None:
            return (float(end) - float(start)) >= THOUGHT_MAX_AUDIO_SEC
        return (
            float(thought.get("last", 0.0)) - float(thought.get("start", 0.0))
        ) >= THOUGHT_MAX_SEC

    def _flush_reason(self, thought: dict) -> str:
        """Empty string => keep accumulating. Otherwise the reason this (merged)
        thought is finished now."""
        text = thought.get("text", "")
        incomplete = _looks_incomplete(text)
        if not incomplete and _ends_sentence(text):
            return "sentence_final"
        if self._exceeds_duration_ceiling(thought):
            return "max_duration"
        if not incomplete:
            return "looks_complete"
        return ""

    # Back-compat predicate wrappers (kept so any external caller/tests using the
    # boolean API still work; the reason-returning methods above are canonical).
    def _can_merge(
        self,
        language: str,
        direction: str,
        speaker: str,
        now: float,
        audio_start: float | None = None,
    ) -> bool:
        return not self._no_merge_reason(
            language, direction, speaker, now, audio_start=audio_start
        )

    def _should_flush(self, thought: dict) -> bool:
        return bool(self._flush_reason(thought))

    def _finish_active(self, reason: str = "") -> dict:
        thought = dict(self.active or {})
        thought["complete"] = True
        if reason:
            thought["flush_reason"] = reason
        self.active = None
        return thought


# Origin allowlist for the localhost WebSocket. The Tauri WebView is a real
# browser WebSocket and DOES send an Origin header, so we must NOT use
# origins=[None] (that would reject the real client). We instead allow the
# Tauri/dev-server origins explicitly. Extra origins can be added via
# the development startup context.
def _allowed_origins(
    *, production: bool | None = None, extra_origins: str | None = None
) -> list[str]:
    """Return the exact browser/native-client Origin trust boundary.

    HTTP dev-server origins and operator-supplied additions are useful for
    local development, but neither belongs in a production process that holds
    meeting content. Production startup separately refuses a non-empty extra
    list so a deployment cannot silently believe the override took effect.
    """
    if production is None:
        production = os.environ.get("MALBIT_PRODUCTION") == "1"
    origins = ["tauri://localhost", "https://tauri.localhost"]
    if production:
        return origins
    origins[:0] = ["http://localhost:1420", "http://127.0.0.1:1420"]
    if extra_origins is None:
        origins.extend(get_startup_context().extra_origins)
    else:
        origins.extend(origin.strip() for origin in extra_origins.split(",") if origin.strip())
    return origins


ALLOWED_ORIGINS = _allowed_origins()

def _ollama_error(model: str) -> str:
    return f"Translation model unavailable — start Ollama and run: ollama pull {model}"


# 2026-08-24 live-meeting incident: when the Ollama SERVER is unreachable the
# old banner told the user to run `ollama pull` — wrong and unactionable, since
# the app runs its own private Ollama instance on a random loopback port that
# the user cannot start by hand. Say what is actually happening instead: the
# supervisor restarts the engine and the sidecar's re-probe drains the queued
# lines the moment it returns. The registry code stays
# `translation_backend_unavailable` for both texts (frontends branch on code).
OLLAMA_DOWN_ERROR = (
    "Translation engine is not running — Malbit is bringing it "
    "back; untranslated lines will catch up automatically"
)
# Non-connection translation failure (engine up, a call errored): the per-line
# retry loop owns recovery; neither "start Ollama" nor "pull the model" helps.
OLLAMA_RETRY_ERROR = (
    "Translation hit an error — Malbit keeps retrying; "
    "affected lines will catch up automatically"
)
# 2026-08-06 audit (N-6): this used to say "check the sidecar logs", and there
# is NO log file -- the sidecar's stdout is piped into the Tauri process. It
# sent the user to look for something that does not exist, at the moment they
# were already stuck. Name the actual fix instead: on a fresh install the
# overwhelmingly common cause is Whisper weights that were never downloaded.
SPEECH_LOAD_ERROR = "Live captions are unavailable. You can still record."


def speech_load_error_message(detail: str) -> str:
    if os.environ.get("MALBIT_FORBID_REAL_MODELS") == "1":
        return f"Silent test: speech models are disabled. ({detail})"
    return SPEECH_LOAD_ERROR
STT_STRUGGLING_ERROR = (
    "Speech engine is struggling — recording continues, but captions may lag or drop"
)
# --- Self-healing knobs (all additive; defaults per the resilience contract) ---
# ≥ this many CONSECUTIVE final-decode exceptions -> one STT_STRUGGLING_ERROR
# broadcast (no spam; the streak resets on the first successful final decode).
STT_ERROR_STREAK_THRESHOLD = 3
STT_DECODE_WATCHDOG_SEC = 20.0
# While Ollama is down, probe it this often; on recovery the sidecar clears the
# translation banner and re-translates the queued backlog automatically.
REPROBE_INTERVAL_SEC = 10.0
# Cap on the "untranslated finals" backlog kept for recovery re-translation.
MT_BACKLOG_MAX = 50
# 2026-08-24: how long a backlog line may wait at DEFERRED_MT before being
# promoted to FINAL_MT. DEFERRED_MT is correct for a fresh backlog line (it
# must never contend with live finals), but during continuous speech the
# arbiter always has a live final to prefer, so the deferred job's deadline
# lapses, it re-queues, and it starves indefinitely — observed live: three
# system-channel lines re-queued for 25+ minutes, which kept the meeting's
# second speaker out of the transcript entirely. Escalation lets a starved
# line take one real MT slot mid-meeting instead of completing only at Stop.
MT_BACKLOG_ESCALATE_SEC = 120.0
# R2 (2026-08-26): a healthy engine must drain recovery work without waiting
# for a future outage/recovery transition. This tracked loop is deliberately
# modest so validator exhaustion cannot become a tight retry loop.
MT_BACKLOG_DRAIN_INTERVAL_SEC = 2.0
MT_BACKLOG_INCIDENT_SEC = 300.0
# A durable final whose exact output could not finish persistence must return
# to the journal, but retrying it in the worker's next tick would turn a full
# disk or broken projection into a CPU/disk busy-spin.  Pace only this exact
# FIFO head; successful completion resets the per-head exponent.
MT_DURABLE_RETRY_BASE_SEC = max(
    0.05, 0.25
)
MT_DURABLE_RETRY_MAX_SEC = max(
    MT_DURABLE_RETRY_BASE_SEC,
    5.0,
)
# A row-local poison item must remain durable, but it may not own the global
# translation head forever. After this many consecutive failures on a healthy
# engine, cool that exact composite key briefly so later admitted finals can
# make progress. Engine-wide outages retain strict FIFO and use the breaker.
MT_DURABLE_FAIRNESS_ATTEMPTS = max(
    2, 3
)
MT_DURABLE_FAIRNESS_COOLDOWN_SEC = max(
    0.1, 30.0
)
# A validator rejection is a verdict on the frozen source, not a transient
# fault: the model runs at temperature 0, so retrying usually reproduces it.
# After this many rejections of one exact row it is retired as a terminal
# "needs review" result (source text kept, untranslated marker, no model text).
# Infrastructure failures (model down/busy, connection errors) never count.
MT_REJECTION_LIMIT = 2
# The row's one remaining chance after a rejection is not a poison-item fairness
# case: the limit above already bounds it, and other captions are never blocked
# (the row only leaves the claim set).  So it waits only long enough to yield
# the worker to ready captions, not the 30 s infrastructure-failure cooldown
# that left correct sentences queued ~32 s and then retired as "...".
MT_REJECTION_RETRY_COOLDOWN_SEC = 1.0
# The model is deterministic at temperature 0, so replaying the identical
# request for a rejected row reproduces the rejected text.  Its retry samples
# its strict corrective attempt at this temperature; every validator still
# gates the result, and a first attempt never samples.
MT_REJECTION_RETRY_TEMPERATURE = 0.3
# A recovery heartbeat is deliberately bounded.  A healthy backend must not
# monopolize the event loop (or the one MT worker) merely because an outage
# left an arbitrarily large journal behind.
MT_BACKLOG_PASS_MAX_JOBS = 25
MT_BACKLOG_PASS_MAX_SEC = 1.0
MT_BACKLOG_RESCAN_INTERVAL_SEC = 30.0
MT_BACKLOG_SCAN_MAX_ROWS = 2000
MT_BACKLOG_SCAN_MAX_BYTES = (4 * 1024 * 1024)
MT_BACKLOG_SCAN_MAX_SEC = 0.25
MT_BACKLOG_SCAN_MAX_SESSIONS = 1024
MT_BACKLOG_SCAN_MAX_ENTRIES = 4096
# Completed identities are durable in deferred_jobs_done.jsonl and the
# rebuildable SQLite index.  RAM only needs a recent duplicate-suppression
# window; leaving every completed identity resident made a long-running
# sidecar's memory grow without bound.
MT_BACKLOG_TERMINAL_CACHE_MAX = 4096
# Restart-recovery post-job traversal and workers must be finite too. The
# session ceiling bounds directory discovery/materialization; the pass ceiling
# prevents one poll from serially consuming an outage-sized queue; the runtime
# ceiling turns a wedged child into durable, visible retry work.
POST_JOB_SCAN_MAX_SESSIONS = 1024
POST_JOB_SCAN_MAX_ENTRIES = 4096
POST_JOB_SCAN_MAX_BYTES = (4 * 1024 * 1024)
POST_JOB_SCAN_MAX_SEC = 0.25
POST_JOB_STATE_MAX_BYTES = (512 * 1024)
POST_JOB_PASS_MAX_JOBS = 8
POST_JOB_RUNTIME_MAX_SEC = (30 * 60.0)
POST_JOB_TERMINATE_GRACE_SEC = 2.0
# Historical post-job backlog is recoverable and non-interactive. Starting it
# the instant cold-start MT becomes warm immediately reconfigures the shared
# qwen runner from the live 2k/4k context to a 32k document context, making the
# just-published Ready state cold again. Give a newly launched app a quiet
# live-use window. A meeting stopped in this process bypasses the grace so its
# own promised summary/finalize work still begins promptly.
POST_JOB_STARTUP_GRACE_SEC = 300.0


class _AsrFirstGate:
    """Counts final ASR decodes that are running or queued, process-wide.

    MALBIT_ASR_FIRST=1 ("speech first"): a NEW MT request waits to start while
    this is non-zero, so qwen3 does not share Metal with a final Whisper decode.
    The wait is capped, and requests already in flight are never cancelled.
    """

    def __init__(self):
        self._cond = threading.Condition()
        self._active = 0

    def active(self) -> int:
        with self._cond:
            return self._active

    @contextlib.contextmanager
    def decode(self):
        with self._cond:
            self._active += 1
        try:
            yield
        finally:
            with self._cond:
                self._active -= 1
                self._cond.notify_all()

    def wait_idle(self, max_wait_s: float) -> float:
        """Block until no final decode is active or max_wait_s elapses.
        Returns the milliseconds actually waited."""
        t0 = time.monotonic()
        deadline = t0 + max(0.0, max_wait_s)
        with self._cond:
            while self._active > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
        return (time.monotonic() - t0) * 1000.0


ASR_FIRST_GATE = _AsrFirstGate()


def _asr_first_max_wait_s() -> float | None:
    """None when speech-first mode is off (the shipped default)."""
    if os.environ.get("MALBIT_ASR_FIRST") != "1":
        return None
    try:
        ms = float(os.environ.get("MALBIT_ASR_FIRST_MAX_WAIT_MS", "1500"))
    except ValueError:
        ms = 1500.0
    if not math.isfinite(ms) or ms < 0:
        ms = 1500.0
    return ms / 1000.0


def _backlog_mt_priority(job: dict, now: float | None = None) -> "ResourcePriority":
    """Priority for a backlog (recovery re-translation) MT job: DEFERRED_MT
    while fresh, FINAL_MT once it has waited past MT_BACKLOG_ESCALATE_SEC.
    A job with no `backlog_since` stamp (pre-2026-08-24 disk rows) counts as
    fresh; its next re-queue stamps it."""
    now = time.time() if now is None else now
    try:
        since = float(job.get("backlog_since") or now)
    except (TypeError, ValueError):
        since = now
    if now - since > MT_BACKLOG_ESCALATE_SEC:
        return ResourcePriority.FINAL_MT
    return ResourcePriority.DEFERRED_MT


# The live queue is only a fast admission window, not the source of truth.
# Bursts beyond this bound are journaled to the session's durable MT backlog
# and claimed back one at a time by the same worker.
MT_FINAL_QUEUE_MAX = 16
# U26 (meeting-upgrade-plan): Stop must flush the in-flight utterance + open
# thought + pending MT jobs before actually stopping, so pressing Stop
# mid-sentence doesn't discard the last thing that was said. Both bounded so
# Stop can never hang the app on a stuck decode/MT call.
STOP_FLUSH_TIMEOUT_SEC = 6.0
STOP_MT_DRAIN_TIMEOUT_SEC = 10.0
# P0-8 (Jul 21 audit): bound on the graceful SIGTERM/SIGINT flush (per
# channel) — mirrors stop_and_flush()'s own internal STOP_FLUSH_TIMEOUT_SEC/
# STOP_MT_DRAIN_TIMEOUT_SEC bounds, so a stuck decode/MT call at shutdown
# can't hang process exit indefinitely either.
SHUTDOWN_FLUSH_TIMEOUT_SEC = 8.0
# WP-SC3 (2026-08-19 plan 16 section 5.6, item #52): floor on a speaker's
# WP-SC1 `recent_text` buffer (speaker.py) before a speaker-conditioned
# resample may use it. The plan's own text states this is "an unmeasured,
# provisional floor" -- not tuned further here, matching RECENT_TEXT_MAXLEN's
# own precedent in speaker.py for stating rather than hiding an unmeasured
# constant.
SPEAKER_CONDITIONED_MIN_HISTORY = 3
# Bounds cooperative in-process shutdown when Python is allowed to finish.
# Native Quit has a separate short retirement deadline after owned capture EOS
# and explicit Save-and-close admission. If polishing cannot finish in that
# window, incremental raw audio remains for recover_orphaned_sessions on boot;
# this constant does not promise that native Quit waits for all nine seconds.
SHUTDOWN_TOTAL_TIMEOUT_SEC = 9.0
# Wave 2 (RE_AUDIT_2026-07-27 macOS session-barrier finding), timing model
# re-stated 2026-08-06 after the 2026-07-31 proto-v3 Swift migration made the
# original description stale: both macOS capture helpers now speak the full
# v3 contract (connect -> hello -> capture_hello_ack -> wait for
# capture_start -> only then touch hardware; docs/CONTRACTS.md "2026-07-31
# update", audiocap/mic_capture.swift, system_audio_capture.swift — SCK
# enumeration now runs AFTER capture_start authorization). The grace window
# is still needed, for a different reason than the pre-v3 comment claimed:
# the system helper's spawn + WS connect + authorization round-trip can
# complete AFTER the frontend already sent "start" with only the mic channel
# registered. Without this window, handle_command("start") latched
# _dual_active False for the whole session and _route_frame silently dropped
# every system-audio frame forever. A late "system" hello within this many
# seconds of "start" still upgrades the session to dual instead (see
# _activate_late_dual_system_channel and _resolve_dual_pending_timeout).
# 6 s was sized against the old pre-authorization SCK setup; it remains a
# generous upper bound for the post-v3 spawn+handshake path.
MEETING_DUAL_LATE_JOIN_GRACE_SEC = 6.0


def _stt_decode_scheduler_fallback(outcome: str, language: str | None) -> dict:
    """R0.003a: the empty-text decode_error fallback for a final decode the
    ResourceArbiter cancelled or deferred, as opposed to one that genuinely
    crashed inside mlx-whisper.

    Mirrors the distinction Pipeline._run_translation already makes between
    JobCancelled and JobDeferred.  The pending-final journal is the exact
    replay authority for final ASR, so neither outcome is terminal: both use
    the same empty-text shape here, but the caller must leave that journal row
    unresolved for recovery.  ``scheduler_outcome`` keeps the cause
    distinguishable in logs/tests instead of collapsing it into a generic
    decode error.
    """
    return {
        "text": "",
        "language": language or "en",
        "decode_error": True,
        "scheduler_outcome": outcome,
    }


def _cancel_aware(job, operation):
    """Wrap an optional job's operation so a cancellation that lands while it
    is still QUEUED prevents the work from starting at all.

    Used by `speaker_id`/`overlap_detection` only — `speaker_refine` no
    longer needs this wrapper (see `_refine_speakers_admitted`): its repair
    loop polls `cancel_token` for real, mid-run, via `cluster_refine.py`'s
    `cancel_cb` parameter, which is a strictly stronger guarantee than
    anything below.

    Read this function's own check for what it is worth precisely: honest,
    but small. `ResourceArbiter.run` (`resource_arbiter.py`) already checks
    `job.cancel_token.is_cancelled()` immediately before calling `operation`,
    on the same thread, with no yield point in between — so the check here
    fires on an already-decided outcome in every realistic case; it exists
    only as an explicit, readable marker of "this job's cancellation story
    ends at admission," not as a second real gate. Once sherpa-onnx / the
    overlap detector is inside its C extension there is no way to interrupt
    it from Python — the same limitation `sidecar/stt.py`'s Whisper decode
    already documents — so a cancellation that lands mid-inference for these
    two jobs still runs to completion and holds the accelerator slot until
    it returns. Genuine mid-inference interruption needs cooperative
    cancellation inside those libraries, which we do not control.
    """

    def _run():
        token = getattr(job, "cancel_token", None)
        if token is not None and token.is_cancelled():
            raise JobCancelled(f"{job.kind} cancelled before it started")
        return operation()

    return _run


class _LatestDraftMTWorker:
    """One serialized, latest-wins worker for optional volatile draft MT.

    Authoritative finals do not enter this mailbox.  A monotonically increasing
    generation invalidates an in-flight result as soon as a newer full-state
    draft arrives, or when an utterance/session reset clears the mailbox.
    """

    def __init__(
        self, work, emit, *, clock=time.monotonic, min_interval_sec: float = 0.4
    ):
        self._work = work
        self._emit = emit
        self._clock = clock
        self._min_interval_sec = max(0.4, float(min_interval_sec))
        self._cv = threading.Condition()
        self._mailbox = None
        self._generation = 0
        self._epoch = 0
        self._last_started = 0.0
        self._last_inference_sec = 0.0
        self._stopped = False
        self._thread = threading.Thread(
            target=self._run, name="malbit-draft-mt", daemon=True
        )
        self._thread.start()

    def submit(self, request: dict) -> int:
        with self._cv:
            if self._stopped:
                return self._generation
            self._generation += 1
            request = dict(request)
            request["generation"] = self._generation
            request["epoch"] = self._epoch
            self._mailbox = request
            self._cv.notify()
            return self._generation

    def reset(self) -> int:
        """Invalidate queued/in-flight work without waiting for model I/O."""
        with self._cv:
            self._epoch += 1
            self._generation += 1
            self._mailbox = None
            self._last_started = 0.0
            self._last_inference_sec = 0.0
            self._cv.notify_all()
            return self._generation

    def stop(self) -> None:
        with self._cv:
            if self._stopped:
                return
            self._stopped = True
            self._generation += 1
            self._mailbox = None
            self._cv.notify_all()
        # Model calls are not cooperatively cancellable.  Keep Stop bounded;
        # generation invalidation guarantees a late return cannot be emitted.
        self._thread.join(timeout=0.25)

    def _run(self) -> None:
        while True:
            with self._cv:
                while self._mailbox is None and not self._stopped:
                    self._cv.wait()
                if self._stopped:
                    return
                pace = max(self._min_interval_sec, 1.2 * self._last_inference_sec)
                wait_for = self._last_started + pace - self._clock()
                if self._last_started and wait_for > 0:
                    # submit() wakes this wait, allowing the mailbox content to
                    # be replaced without starting an obsolete model call.
                    self._cv.wait(timeout=wait_for)
                    continue
                request = self._mailbox
                self._mailbox = None
                started = self._clock()
                self._last_started = started
            try:
                result = self._work(request)
            except Exception:
                result = None
            elapsed = max(0.0, self._clock() - started)
            with self._cv:
                if request["epoch"] == self._epoch:
                    self._last_inference_sec = elapsed
                fresh = (
                    not self._stopped
                    and request["epoch"] == self._epoch
                    and request["generation"] == self._generation
                )
            if fresh and result:
                self._emit(result)


class Pipeline:
    @property
    def recorder(self):
        # A few protocol/unit-test doubles construct Pipeline with
        # object.__new__.  Preserve that lightweight contract while production
        # instances retain an explicit, immutable session binding.
        bound = self.__dict__.get("_session_recorder")
        if bound is not None:
            return bound
        server = self.__dict__.get("server")
        return getattr(server, "active_recorder", _RECORDER)

    @recorder.setter
    def recorder(self, value):
        self.__dict__["_session_recorder"] = value

    def __init__(
        self,
        server: "SidecarServer",
        term_engine,
        engine="quality",
        source: str = "mic",
        primary: "Pipeline | None" = None,
        stt_override=None,
        translator_override=None,
        vad_mode: str = "silero",
        *,
        draft_mt_mode: str = "off",
    ):
        # U3 (meeting-upgrade-plan): `source`/`primary`/`stt_override` are ALL
        # optional and default to exactly today's single-stream construction
        # (source="mic", primary=None -> self._mt_target=self, stt_override=
        # None -> self.stt=server.stt) — every existing call site (and every
        # test) that constructs Pipeline(server, term_engine, engine=...) is
        # therefore byte-for-byte unchanged. A SECOND Pipeline instance for
        # the system-audio channel (created only when MALBIT_MEETING_DUAL=1 and
        # both a "mic" and "system" WS connection are present, see
        # SidecarServer.handle_command) passes source="system",
        # primary=<the mic Pipeline>, stt_override=<a second StreamingSTT>,
        # so it gets its OWN VAD/STT-buffer/ThoughtAccumulator (real per-source
        # utterance segmentation — a loud remote speaker's end-of-speech can no
        # longer cut off a quiet simultaneous local speaker) while sharing the
        # PRIMARY's MT queues/translator/SessionRecorder so translation
        # ordering, Ollama resilience, and the saved transcript stay unified.
        # The two channels' StreamingSTT instances share the same underlying
        # mlx-whisper model weights (mlx_whisper caches by repo path) — this
        # is not a second copy of the model, just a second small text/audio
        # accumulator. B4 fixup (SONNET_FIXUP_PLAN_2026-07-08.md): actual GPU
        # decode calls are serialized ACROSS channels by server.stt_gpu_lock
        # (see _locked_stt) — an EARLIER version of this comment claimed the
        # two channels' `_stt_loop` coroutines running on the same event
        # loop thread already made that impossible, which is wrong: while
        # channel A `await`s its asyncio.to_thread(decode), the event loop
        # is free to run channel B's coroutine, which starts a SECOND
        # concurrent to_thread decode — two simultaneous mlx-whisper decodes
        # on one Metal GPU with no documented thread-safety. _mt_lock /
        # _finalize_in_progress remain the single-flight guard WITHIN one
        # channel; stt_gpu_lock is the analogous guard ACROSS channels.
        # M-30's translator_override is construction-only: it lets cold start
        # reuse the exact translator whose warmup ran concurrently with STT,
        # rather than quietly constructing a second cold live translator.
        self.server = server
        self.term_engine = term_engine
        self.source = source
        self._capture_channel_snapshot = None
        # Session-scoped persistence authority.  Never look this up again from
        # the module singleton during finalization: Stop rotates the singleton
        # to the next capture session while this pipeline may still finish work
        # for the sealed one.
        self.recorder = (
            primary.recorder
            if primary is not None
            else getattr(server, "active_recorder", _RECORDER)
        )
        # Runtime-only meeting context.  The objects are frozen; this pointer may
        # atomically advance to a later revision of the SAME active session, while
        # any decode/job that already captured the old object keeps it forever.
        self._session_id_snapshot = (
            getattr(primary, "_session_id_snapshot", None)
            if primary is not None
            else None
        )
        self._meeting_hotword_context = (
            getattr(primary, "_meeting_hotword_context", None)
            if primary is not None
            else None
        )
        self.stt = stt_override if stt_override is not None else server.stt
        self._is_primary = primary is None
        self._mt_target: "Pipeline" = primary if primary is not None else self
        self.speaker_tracker = server.speaker_tracker
        # V12: the Silero streaming VAD drives utterance segmentation (real
        # sentence boundaries) instead of the energy VAD, which in continuous
        # meeting speech almost never fires end-of-speech, so 99% of utterances
        # hit the blind 8 s cap. Duck-typed to EnergyVAD, so the STT loop is
        # unchanged. Falls back to EnergyVAD if the model/sherpa is unavailable.
        #
        # R-9 (QA audit 2026-08-08 N-11): this is now the DEFAULT. It was
        # opt-in — i.e. the shipped configuration was the one this very comment
        # documents as broken. Standalone evaluators select energy explicitly.
        self._vad_mode = vad_mode
        self.vad = EnergyVAD()
        if vad_silero.stream_enabled(vad_mode):
            _svad = vad_silero.SileroStreamVAD()
            if _svad.available:
                self.vad = _svad
            else:
                print(
                    "[vad] Silero unavailable — "
                    "keeping energy VAD",
                    flush=True,
                )
        # MALBIT_AGC (default off): per-channel software AGC on the Whisper
        # decode view only; recordings and every acoustic gate stay raw.
        self._agc = _make_agc()
        # V27/M-26: per-channel speech enhancement (denoise) view, also
        # decode-only. Chain order in ingest() is dereverb -> enhance -> AGC.
        # Default off.
        self._enhancer = None
        if enhance.enabled():
            _enh = enhance.Enhancer(
                dry_wet=1.0
            )
            self._enhancer = _enh if _enh.available else None
        # Catalog item 51: MALBIT_DEREVERB=wpe, decode-view-only WPE
        # dereverberation, same separation as enhance/AGC above. Default off.
        self._dereverb = None
        if dereverb.enabled():
            _drv = dereverb.Dereverber(
                dry_wet=1.0
            )
            self._dereverb = _drv if _drv.available else None
        self.translator = (
            translator_override
            if translator_override is not None
            else build_translator(term_engine, engine)
        )
        bind_transport = getattr(self.translator, "set_transport_activity", None)
        if callable(bind_transport):
            bind_transport(server.resource_arbiter.transport_activity)
        self.engine = engine
        self.metrics = LatencyMetrics()
        self._unsupported_language_notified = False
        self._uncertain_language_notified = False
        self._audio_dropped_ms = (
            0.0  # U14: cumulative queue-overrun audio loss this session
        )
        self._last_dropped_log_t = 0.0  # C6 fixup: rate-limits the WARN print below
        # P2-4: audio_dropped_ms is a running total with no shape -- it can't
        # tell a single stray drop from a sustained overrun. _audio_shed_count
        # is the discrete event count; _shed_recent is a short rolling window
        # of shed timestamps that turns SHED_BURST_THRESHOLD drops within
        # SHED_BURST_WINDOW_SEC into one _shed_burst_seq increment -- a
        # one-shot signal the HUD can pulse on, instead of a number that only
        # ever goes up.
        self._audio_shed_count = 0
        self._shed_burst_seq = 0
        self._shed_recent: collections.deque = collections.deque()
        # R-8: latched the moment ANY live audio is shed before the
        # authoritative decode. Once true, this session's transcript is known
        # to be missing real speech and every count derived from it is a lower
        # bound. Surfaced in the "metrics" broadcast and via a one-shot
        # "transcript_incomplete" message.
        self._transcript_incomplete = False
        self._last_shed_fault_t = 0.0
        # R-14 (N-9): time-to-first-translation. What a user actually
        # experiences when they press Record and speak — and, per the audit,
        # the honest cold-start metric that was measured nowhere. Reset per
        # session in start(); reported once, on the first delivered final.
        self._session_start_t = 0.0
        self._first_translation_t = None
        # U24: GPU-contention scheduler state. _mt_busy is only ever set/read
        # on self._mt_target (the primary — see _run_translation/_stt_loop);
        # a secondary channel's own copy is simply never touched.
        self._mt_busy = False
        self._partial_skip_streak = 0
        self._partials_skipped = 0
        self._partials_skipped_at_last_final = 0  # V2: per-utterance delta base
        self._last_ingest_wall = 0.0  # V6: wall time of the previous ingest
        self._sleep_gap_pending = False  # V6: drop the next finalize (post-sleep burst)
        # time.monotonic() at which the frame that decided the current cut
        # reached the sidecar (set by _stt_loop, consumed by _finalize_owned).
        self._eos_arrival_mono = None
        self._sleep_events = 0  # V6: surfaced in the metrics broadcast
        self._clip_samples = 0  # V7: cumulative clipped samples this session
        self._total_samples = 0  # V7: cumulative samples this session
        # C1 fixup (SONNET_FIXUP_PLAN_2026-07-08.md): True while
        # stop_and_flush() is running its own _finalize() call. self.recording
        # deliberately stays True for that whole window (so _mt_loop/_stt_loop
        # stay alive to actually process the flush's work) — but that means
        # _stt_loop is STILL RUNNING and could see one more audio chunk arrive
        # and call _finalize()/_commit_tick() on the SAME self.stt out from
        # under stop_and_flush's own in-flight call (double decode/reset,
        # corrupted buffer, duplicate thought-flush). _stt_loop checks this
        # flag and drains instead of processing while it's set.
        self._flushing = False

        self.audio_q: asyncio.Queue = asyncio.Queue(maxsize=AUDIO_QUEUE_MAXSIZE)
        # R-7: post-EOS speaker labeling (CAM++ identity + AHC refine). Bounded
        # and serial: bounded so a stuck arbiter can never grow it without
        # limit, serial so the SHARED SpeakerTracker/SpeakerRefiner only ever
        # see one utterance at a time. Nothing on this queue can affect the
        # transcript or the translation — only labels.
        self._speaker_q: asyncio.Queue = asyncio.Queue(
            maxsize=SPEAKER_JOB_QUEUE_MAXSIZE
        )
        self._speaker_task = None
        self._speaker_jobs_dropped = 0
        # R-15: shared bounded worker for per-utterance crosstalk checks (was
        # one detached, unbounded threading.Thread per utterance). Created on
        # first use so a Pipeline that never runs an overlap check costs no
        # thread at all.
        self._overlap_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._audio_queue_times = collections.deque()
        # Capture metadata mirrors `audio_q` one-for-one. Keeping it in a
        # parallel deque preserves the queue's long-standing ndarray contract
        # while making proto2/3 timestamps observable and consumable instead of
        # stripping them at the WebSocket boundary.
        self._audio_frame_meta = collections.deque()
        # M-26: the acoustic front-end is a DECODE view, not evidence for the
        # gates that were tuned on native capture.  This deque mirrors audio_q
        # one-for-one while preserving the queue's longstanding ndarray payload
        # contract: audio_q holds enhance->AGC samples for Whisper, this deque
        # holds the raw samples for streaming/final VAD.  A signed-profile
        # rollback can restore the historical processed-gate ordering with
        # MALBIT_ACOUSTIC_GATE_VIEW=processed; raw is the safe default.
        self._audio_gate_views = collections.deque()
        self._raw_acoustic_gates = (
            'raw'.strip().lower()
            != "processed"
        )
        # Speech-triggered ASR admission. Raw audio is already durable before
        # it reaches this queue; this bounded ring exists only to retain the
        # consonant/onset that precedes a VAD's speech_started decision.
        self._asr_pre_roll = collections.deque()
        self._asr_pre_roll_samples = 0
        self._asr_active_samples = 0
        # Exact audio/protocol ownership for lossless silence-aware cap splits.
        # Each entry is (audio, protocol_span, capture_meta, context_only).
        self._asr_utterance_parts = collections.deque()
        # Gate-view audio aligned one-for-one with _asr_utterance_parts.  Kept
        # separate so existing clip/split/test consumers retain the four-field
        # tuple contract above.
        self._asr_gate_parts = collections.deque()
        self._last_capture_meta = None
        # CM.005: trace IDs of the frames whose audio is in the utterance
        # currently accumulating. Only ever populated when span tracing is on.
        self._utt_trace_ids: list[str] = []
        # MT scheduling (FIX 2): finals MUST never be dropped, previews are
        # latest-wins. Keeping them in one shared, indiscriminately-drained queue
        # let a busy worker + a new utterance's preview evict a previous
        # utterance's "final" job, so that line never got its authoritative
        # translation/metrics. We therefore split them:
        #   - mt_final_q: bounded FIFO admission window. Overflow is persisted
        #     before returning from _enqueue_final and claimed from disk by the
        #     same worker, so capacity bounds memory rather than correctness.
        #   - _mt_preview: a single "latest preview" slot; a newer preview
        #     supersedes only the previous preview, never a final.
        self.mt_final_q: asyncio.Queue = asyncio.Queue(maxsize=MT_FINAL_QUEUE_MAX)
        self._mt_final_admission_lock = threading.Lock()
        # Start fenced.  A fresh process cannot know that the durable journal
        # is empty until the bounded recovery index has proved it; allowing a
        # new hot token first would let it overtake a pre-crash spill.
        self._mt_durable_spill_active = True
        self._mt_retry_key: tuple[str, str] | None = None
        self._mt_retry_attempt = 0
        self._mt_retry_cooldowns: dict[tuple[str, str], float] = {}
        self._mt_preview = None
        # Provisional translation of a held thought: one queued job (served
        # after every final) plus the records keyed (channel, thought id) that
        # `_run_final_translation` may adopt. Both live on the MT target.
        self._mt_provisional = None
        self._provisional_records: dict = {}
        # V23 (Meeting Plan V2): single latest-wins revision slot + manager
        # (primary only). Served by the MT worker at strict GPU-idle so it never
        # competes with a live final/preview.
        self._mt_revision = None
        # M-53: latest-wins, optional low-confidence ASR second opinion. It is
        # served only after authoritative finals/previews and only at the same
        # strict idle predicate as translation-only revisions.
        self._asr_resample_revision = None
        self._asr_resample_enabled = False
        # WP-SC3 (2026-08-19 plan 16 section 5.6, item #52): third M-53
        # asr_resample producer, reason="speaker_conditioned". Requires BOTH
        # this flag AND MALBIT_SPEAKER_V2 (speaker.SPEAKER_V2) to be on --
        # checked explicitly at trigger time (see
        # _maybe_queue_speaker_conditioned_resample), never assumed from one
        # alone. MALBIT_SPEAKER_V2 stays off by default in production today;
        # this is a genuine, intentional hard external dependency, not
        # something this flag routes around. Default off: nothing queued, no
        # behavior change.
        self._speaker_conditioned_resample_enabled = False
        self._asr_revision_seq: dict[int, int] = {}
        # WP-L3 (2026-08-17 plan 02, item 9b): per-channel revisable tail --
        # the actual item-9b fix ("nothing is revisable"). Holds the last
        # MALBIT_REVISABLE_TAIL_N completed utterances (audio + text) so a
        # LATER utterance's script evidence (Hangul override / Latin relabel
        # in stt.py's decode() -- the only trigger this WP wires; an ECAPA-
        # arbiter dissent trigger is WP-L6, not yet built and, per the 19 Aug
        # WP-L1 replay against the real failed meeting, would not even have
        # fired there) can retroactively re-decode an already-held utterance
        # in the corrected language. Reuses the M-53 asr_resample single-slot
        # seam below (`reason="language_correction"`) rather than a new job
        # kind/scheduling path -- see _update_provisional_tail. Default off:
        # nothing is held, no behavior change (C7). Bounded memory: N x
        # <=MAX_UTTERANCE_SEC float32 mono per channel (~1 MB at N=2).
        self._revisable_tail_enabled = False
        self._provisional_tail: collections.deque = collections.deque(
            maxlen=2
        )
        self._tail_redecode_max = max(
            1, 1
        )
        self._revision_mgr = None
        # V22 (Meeting Plan V2): Apple on-device draft ASR tier — an instant,
        # rough caption shown while the utterance is still in progress,
        # replaced the moment the Whisper→Ollama FINAL lands. Gated by
        # MALBIT_DRAFT_POLICY. The shipped final_whisper policy leaves it off;
        # apple_final_whisper is retained only as an explicit diagnostic A/B.
        # One independent Apple recognizer per active capture channel. Drafts
        # are ephemeral; finals remain Whisper/Qwen and never consume draft
        # text. (2026-08-03: the companion Apple draft-TRANSLATION tier was
        # removed entirely — macOS-only, blocked the planned Windows port, and
        # measured worse than translating nothing until the real final
        # arrived. See docs/CONTRACTS.md's draft_mt_mode row.)
        self._draft_asr = None
        self._draft_translator = None
        self._draft_mt_mode = "off"
        self._draft_mt_worker = None
        self._draft_utterance_id = 0
        # A single ephemeral live-draft line: id=-1 can never collide with a
        # real utterance id (0,1,…). The frontend renders it as the in-progress
        # draft and clears it when the next real committed/confirmed line lands.
        self._draft_uid = -1 if self._is_primary else -1_000_001
        self._draft_last_text = ""  # last draft ASR text (dedupe + MT trigger)
        self._draft_last_mt_t = 0.0  # throttle draft-MT firing
        # P0-1 provisional capture experiment (strict literal-1 opt-in).
        # Protocol owns stable storage and helper ACK; Pipeline owns only this
        # disposable Apple-draft lane.  Reader-thread results stay quarantined
        # behind `_provisional_capture_published_end` until the exact token is
        # settled AND canonical processing admits it as ASR-eligible.  The
        # latter is intentionally stricter than receipt+ACK because echo/system
        # gates run immediately after settlement and must still be able to
        # reject a frame without ever painting its speculative words.
        self._provisional_capture_lock = threading.RLock()
        self._provisional_capture_generation = None
        self._provisional_capture_entries = collections.OrderedDict()
        self._provisional_capture_consumed = collections.OrderedDict()
        self._provisional_capture_events = collections.deque(maxlen=32)
        self._provisional_capture_published_end = 0
        # R-16 (streaming translation, default off): per-utterance streaming-MT
        # state, rebuilt on a direction change (the commit policy is
        # direction-specific). Reset at finish_utterance so one utterance's
        # agreement history can never commit into the next.
        self._streaming_mt = None
        self._streaming_mt_direction = None
        # WP-M6: _streaming_for() can now be reached from two independent
        # background threads for the same utterance -- the legacy Apple
        # draft-caption worker (_run_draft_mt_request in qwen-tiny mode) and the MT worker thread's own preview job
        # (_run_preview_translation, sourced from the ASR committed prefix).
        # Neither holds self._mt_lock. Guards only the read-modify-write of
        # self._streaming_mt/_streaming_mt_direction inside _streaming_for
        # (construction/direction-swap), not push_source() itself -- two
        # pushes racing past this point onto the same instance is the
        # accepted, analyzed behavior documented on _streaming_for (it can
        # only make the commit MORE conservative, never wrong), not a data
        # race on Python-level state.
        self._streaming_mt_lock = threading.Lock()
        # WP-M6 step 2: the last-known committed_text per utterance id, so
        # _run_final_translation can compute `replaced` after the ASR-side
        # utterance boundary has already reset self._streaming_mt to None
        # (see _reset_draft_mt_utterance's call sites -- that reset runs
        # synchronously at finalize time, BEFORE the MT job is even
        # dispatched to the worker thread that runs _run_final_translation).
        # Written by _run_preview_translation's streaming branch; popped
        # (never merely read) by _run_final_translation so every entry is
        # consumed exactly once regardless of which exit path that job takes
        # -- bounded to at most the number of utterances currently between
        # "got at least one streaming preview" and "final translation ran".
        self._streaming_committed_by_uid: dict = {}
        self._draft_dropped_ms = 0.0
        # P2-4: every draft-tier `except Exception` that used to fail silently
        # now also counts itself here, so a half-dead draft tier (spawn works,
        # every event after that raises) is distinguishable from a healthy
        # one -- the swallowing itself is unchanged, drafts stay best-effort.
        # Split from the MT-preview counter below: a broken draft CAPTION and
        # a broken fast-preview TRANSLATION are different failures with
        # different fixes, and folding them into one number would hide that.
        self._draft_asr_failures = 0
        self._draft_mt_failures = 0  # translate_draft() + the MT preview loop
        # 2026-07-26 (audit ASR-08): counts turns whose live draft caption got
        # retracted because its script contradicted the sticky locale from the
        # PREVIOUS utterance (the cost of the single-locale draft tier on a
        # code-switch turn boundary). Never measured before; see also
        # `draft_locale_mismatch` persisted per-utterance below.
        self._draft_script_retractions = 0
        primary_lang = getattr(self.stt, "primary_lang", "auto")
        self._draft_language = "en" if primary_lang == "en" else "ko"
        if DRAFT_POLICY == "apple_final_whisper":
            try:
                import draft_asr

                loc = "en-US" if self._draft_language == "en" else "ko-KR"
                self._draft_asr = draft_asr.DraftASR(
                    on_event=self._on_draft_event,
                    locale=loc,
                )
                if not self._draft_asr.available:
                    self._draft_asr = None
            except Exception as e:
                print(f"[draft] draft ASR unavailable ({e})", flush=True)
                self._draft_asr = None
                self._draft_asr_failures += 1
            self._init_draft_translator(draft_mt_mode)
        self._mt_wake = asyncio.Event()
        self.recording = False
        self._processing_policy_revoked = False
        self._processing_policy_writer_fence = None
        # Kept true while idle for backward-compatible test/embedding callers
        # that toggle `recording` directly; recording=False is still the gate.
        self._accepting_audio = True
        self._finalize_in_progress = (
            False  # True while the final decode runs; the batch drain waits on it
        )
        # One generation-owned admission lane for pending-final ownership.
        # Stop acquires it through ``stop_and_flush`` before folding the durable
        # OPEN complement, so a final cannot publish a pending row after the
        # interval has already been snapshotted/CLOSEd.
        self._finalize_lock = asyncio.Lock()
        self._pending_final_admission_lock = threading.Lock()
        self._pending_final_admission_open = False
        # A secondary (system-channel) Pipeline starts its uid counters at a
        # high offset so its thought/utterance ids can never collide with the
        # primary (mic) channel's ids while both are live in the same
        # session — the frontend keys in-progress transcript lines by this id
        # (appStore's chunk map), and two channels independently counting
        # from 0 would let one overwrite the other's live line.
        self.utt_id = 0 if self._is_primary else 1_000_000
        self.vad_id = 0 if self._is_primary else 1_000_000
        self.thoughts = ThoughtAccumulator(self._next_uid)
        # V19 (Meeting Plan V2): incremental speaker refiner (default off). Only
        # the primary pipeline runs one — in dual mode the system channel's
        # utterances feed the same shared refiner via _mt_target.
        self._refiner = None
        # MT conversation-context carry-over (Phase 6). DEFAULT OFF: the prior A/B
        # that showed a chrF regression was on INDEPENDENT sentences (the wrong
        # test); a live meeting is real multi-turn dialogue where the last 1-2
        # turns disambiguate pronouns and fragments.
        self._mt_context_on = False
        self._mt_context = {
            "en-ko": collections.deque(maxlen=2),
            "ko-en": collections.deque(maxlen=2),
            "zh-en": collections.deque(maxlen=2),
            "zh-ko": collections.deque(maxlen=2),
        }
        self._utt_capture_t = 0.0
        # Protocol-timeline cursor. It can advance across frames deliberately
        # excluded from ASR and therefore stays aligned with canonical PCM.
        self._consumed_samples = 0
        # 2026-08-07: audio the transport SHED (queue overflow) and therefore
        # never consumed. Counted because the fallback timeline cursor below
        # would otherwise pretend that audio never existed -- see
        # `_shed_samples`'s use in `_stt_loop`.
        self._shed_samples = 0
        # R-8: shed samples not yet credited to the timeline. See _shed_frame.
        self._pending_shed_samples = 0
        self._utt_timeline_start_sample = 0
        self._utt_timeline_end_sample = 0
        self._last_partial_t = 0.0
        self._last_emit = ""
        self._stt_task = None
        self._mt_task = None
        # Serializes translator use between the MT worker thread and the
        # recovery backlog drain (OllamaTranslator._chat_once temporarily
        # mutates self.model, so concurrent calls would corrupt each other).
        # Uncontended in normal operation (single MT worker).
        self._mt_lock = threading.Lock()
        # Consecutive final-decode-exception streak (task: surface STT trouble
        # to the HUD once per streak instead of only logging to stderr).
        self._stt_error_streak = 0
        self._stt_error_notified = False
        # Per-utterance streaming state (assigned lazily at first commit).
        self._reset_utt_state()
        # MT worker (single-threaded) state for incremental clause previews.
        self._mt_first_recorded = None  # uid whose mt_commit_first was recorded

    def _next_uid(self) -> int:
        self.utt_id += 1
        return self.utt_id

    def _next_vad_id(self) -> int:
        self.vad_id += 1
        return self.vad_id

    def _reset_utt_state(self):
        """Clear the per-utterance streaming identifiers. A fresh uid + speaker
        are assigned on the first committed token of the next utterance."""
        # Partial decodes run off-loop.  Incrementing the utterance generation
        # here invalidates any completion that returns after EOS/session reset.
        self._partial_evidence_generation = (
            getattr(self, "_partial_evidence_generation", 0) + 1
        )
        self._partial_decode_seq = 0
        self._partial_last_accepted = (-1, -1)
        self._utt_uid = None
        self._utt_speaker = None
        self._utt_speaker_color = None
        self._utt_direction = None
        self._utt_segment_id = None
        self._mt_sent_len = 0  # committed chars already enqueued to MT
        self._utt_first_commit_t = None

    def _clear_asr_pre_roll(self):
        self._asr_pre_roll.clear()
        self._asr_pre_roll_samples = 0
        self._quiet_onset_sample = None

    def _admit_startup_asr_lead_in(self, meta, frame_samples):
        """Use only committed samples immediately before the first live frame."""
        if not getattr(self, "_startup_asr_lead_in", False):
            return
        self._startup_asr_lead_in = False
        recorder = self.recorder
        if (
            not isinstance(recorder, DurableSessionRecorder)
            or self.server._capture_faults
            or not isinstance(meta, dict)
            or meta.get("protocol") != 3
            or (meta.get("flags") or 0) & 2
            or meta.get("alignment_prepend_samples")
            or meta.get("alignment_drop_samples")
        ):
            return
        coordinator = recorder._capture_durability
        if coordinator is None:
            return
        channel = self._span_capture_source()
        snapshot = coordinator.last_snapshot
        lane = snapshot.mic if channel == "mic" else snapshot.system
        end = meta.get("timeline_start_sample")
        if (
            type(end) is not int or end <= 0
            or lane.canonical_sample_end != end + frame_samples
            or recorder._sample_counts[channel] != lane.canonical_sample_end
            or lane.stream_epoch != meta.get("stream_epoch")
            or lane.inclusive_sequence != meta.get("sequence")
            or self.server._capture_gap_stats.get(channel)
        ):
            return

        # The ring already contains the committed live frame. Skip it before
        # taking the lead-in, so ASR receives every frame at most once.
        skip = frame_samples
        # Re-run VAD over the bounded startup backlog. The rolling onset
        # window alone cannot recover speech that began while ASR was loading.
        remaining = min(end, recorder.RING_SAMPLES)
        chunks = []
        for chunk in reversed(recorder._audio_by_channel[channel]):
            if chunk.dtype.kind != "i" or chunk.dtype.itemsize != 2:
                return
            if skip >= len(chunk):
                skip -= len(chunk)
                continue
            right = len(chunk) - skip
            skip = 0
            taken = min(remaining, right)
            chunks.append(chunk[right - taken:right])
            remaining -= taken
            if not remaining:
                break
        if chunks:
            audio = CanonicalPCM16(np.concatenate(chunks[::-1])).float32
            return audio, end - len(audio)

    def _remember_asr_pre_roll(self, audio, span, capture_meta, *, gate_audio=None):
        """Bound the onset ring, preserving quiet speech after digital silence."""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        gate_audio = np.asarray(
            audio if gate_audio is None else gate_audio,
            dtype=np.float32,
        ).reshape(-1)
        if audio.size == 0:
            return
        if gate_audio.size != audio.size:
            # Every supported front-end preserves sample count.  Failing closed
            # to the decode view here is safer than breaking timeline alignment
            # if a future experimental processor violates that contract.
            gate_audio = audio
        # A late trigger can strand the first word outside the decoder.
        # Continuous room noise does not qualify as a microphone onset.
        limit = ASR_PRE_ROLL_SAMPLES
        system = self.source == "system"
        if self.source == "mic" and self._utt_timeline_end_sample == 0:
            if span[0] == 0:
                peak = float(np.max(np.abs(gate_audio)))
                self._quiet_mic_startup = 0 < peak <= 4 / 32768
            # A few PCM steps of dither can hide the initial digital pause.
            # Keep a bounded first-utterance lead-in in that case.
            if getattr(self, "_quiet_mic_startup", False):
                limit = ASR_QUIET_MIC_STARTUP_SAMPLES
        fresh = system and not self._asr_pre_roll and (span[0] == 0 or span[0] > self._consumed_samples)
        onset = getattr(self, "_quiet_onset_sample", None)
        if not gate_audio.any():
            if onset is not None:
                # Never join two quiet clauses across a digital pause.
                self._clear_asr_pre_roll()
        else:
            if fresh or (onset is None and self._asr_pre_roll_samples >= limit
                         and all(not gate.any() and (system or not part.any())
                                 for part, gate, _, _ in self._asr_pre_roll)):
                onset = self._quiet_onset_sample = span[0]
            max_onset = 2 * SAMPLE_RATE if system else 3 * SAMPLE_RATE // 2
            if onset is not None and 0 < span[1] - onset <= max_onset:
                limit = max(limit, span[1] - onset)
        self._asr_pre_roll.append((audio, gate_audio, span, capture_meta))
        self._asr_pre_roll_samples += len(audio)
        # Keep contiguous audio if trimming would leave less than one
        # decodable fragment between adjacent turns.
        if (self._utt_timeline_end_sample > 0
                and self._asr_pre_roll[0][2][0] == self._utt_timeline_end_sample
                and self._asr_pre_roll_samples - limit < int(MIN_DECODE_SEC * SAMPLE_RATE)):
            return
        while self._asr_pre_roll_samples > limit:
            excess = self._asr_pre_roll_samples - limit
            old_audio, old_gate_audio, old_span, old_meta = self._asr_pre_roll[0]
            if excess >= len(old_audio):
                self._asr_pre_roll.popleft()
                self._asr_pre_roll_samples -= len(old_audio)
                continue
            self._asr_pre_roll[0] = (
                old_audio[excess:].copy(),
                old_gate_audio[excess:].copy(),
                (old_span[0] + excess, old_span[1]),
                old_meta,
            )
            self._asr_pre_roll_samples -= excess

    def _clear_asr_utterance_parts(self):
        if not hasattr(self, "_asr_utterance_parts"):
            self._asr_utterance_parts = collections.deque()
        else:
            self._asr_utterance_parts.clear()
        if not hasattr(self, "_asr_gate_parts"):
            self._asr_gate_parts = collections.deque()
        else:
            self._asr_gate_parts.clear()

    def _append_authoritative_asr_audio(
        self, audio, span, capture_meta, *, context_only=False, gate_audio=None
    ):
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        gate_audio = np.asarray(
            audio if gate_audio is None else gate_audio,
            dtype=np.float32,
        ).reshape(-1)
        if audio.size == 0:
            return
        if gate_audio.size != audio.size:
            gate_audio = audio
        parts = getattr(self, "_asr_utterance_parts", None)
        if parts is None:
            parts = self._asr_utterance_parts = collections.deque()
        gate_parts = getattr(self, "_asr_gate_parts", None)
        if gate_parts is None:
            gate_parts = self._asr_gate_parts = collections.deque()
        has_authoritative = any(not entry[3] for entry in parts)
        if not context_only and not has_authoritative:
            self._utt_capture_t = time.time()
            self._utt_timeline_start_sample = span[0]
        self.stt.add_audio(audio)
        parts.append((audio.copy(), span, capture_meta, bool(context_only)))
        gate_parts.append(gate_audio.copy())
        if not context_only:
            self._utt_timeline_end_sample = max(self._utt_timeline_end_sample, span[1])
        if not context_only and _SPAN_TRACER is not None:
            trace_id = self._span_frame_trace_id(capture_meta)
            if trace_id is not None:
                self._utt_trace_ids.append(trace_id)

    def _admit_asr_pre_roll(self):
        for audio, gate_audio, span, capture_meta in self._asr_pre_roll:
            self._append_authoritative_asr_audio(
                audio, span, capture_meta, gate_audio=gate_audio
            )
        self._clear_asr_pre_roll()

    def _discard_short_asr_chatter(self):
        """Drop a VAD pulse that ended before the decoder's minimum audio."""
        self.stt.reset()
        self._utt_capture_t = 0.0
        self._utt_trace_ids.clear()
        self._asr_active_samples = 0
        self._clear_asr_utterance_parts()
        self._utt_timeline_start_sample = self._utt_timeline_end_sample
        self._reset_utt_state()

    def _ko_sentence_endpoint_signal(self) -> float | None:
        """Item 59: an ADDITIONAL, opt-in early-finalize signal.

        Returns the length (ms) of a just-confirmed short pause when ALL of
        the following hold, or None otherwise (the normal VAD-silence/cap
        paths are the only ones that can finalize):
          - MALBIT_KO_ENDPOINT_BIAS is on;
          - the utterance already has at least KO_ENDPOINT_MIN_UTT_SEC of
            accumulated audio (never fires on a one-syllable fragment);
          - the STT's committed text -- or, if nothing has committed yet,
            its still-unstable pending text -- already ends in a recognized
            Korean sentence-final form (stt.ends_with_korean_sentence_final);
          - vad_silero's independent short-window micro-silence detector
            (the same one `_soft_split_choice` above already uses for the
            long-utterance soft-splitter) confirms a pause has begun/just
            closed within the last KO_ENDPOINT_LOOKBACK_SAMPLES.

        This never substitutes for real confirmed silence -- it only ever
        shortens HOW LONG we wait once some silence has genuinely started,
        by consulting a second, short-window detector instead of waiting out
        the primary detector's full hangover. Pure read of existing
        VAD/STT state; never mutates either.
        """
        if not KO_ENDPOINT_BIAS_ENABLED:
            return None
        if self.stt.utterance_sec < KO_ENDPOINT_MIN_UTT_SEC:
            return None
        text = (
            getattr(self.stt, "committed_text", "")
            or getattr(self.stt, "pending_text", "")
            or ""
        ).strip()
        if not text or not ends_with_korean_sentence_final(text):
            return None
        finder = getattr(self.vad, "recent_micro_silences", None)
        if not callable(finder):
            return None
        try:
            valleys = finder(KO_ENDPOINT_LOOKBACK_SAMPLES)
        except Exception:
            return None
        if not valleys:
            return None
        newest = min(valleys, key=lambda v: v.get("end_ago_samples", 1 << 30))
        if newest.get("end_ago_samples", 1 << 30) > KO_ENDPOINT_LOOKBACK_SAMPLES:
            return None
        duration_samples = max(0, int(newest.get("duration_samples", 0)))
        return duration_samples * 1000.0 / SAMPLE_RATE

    def _soft_split_choice(self, *, resumed=False):
        """Pick a frame boundary inside a confirmed Silero pause."""
        finder = getattr(self.vad, "recent_micro_silences", None)
        if resumed:
            # A full frame excludes Silero's unprocessed tail on open pauses.
            # Wait beyond the normal 400 ms hangover to avoid splitting phrases.
            active = self._asr_active_samples
            min_prefix = 2.5 * SAMPLE_RATE
            if not callable(finder) or active < min_prefix:
                return None
            minimum = 0.45 * SAMPLE_RATE
            recent = [v for v in finder(2 * CAPTURE_FRAME_SAMPLES)
                      if CAPTURE_FRAME_SAMPLES <= v["end_ago_samples"] < 2 * CAPTURE_FRAME_SAMPLES
                      and active - v["start_ago_samples"] >= min_prefix
                      and v["start_ago_samples"] - v["end_ago_samples"] >= minimum]
            if not recent:
                return None
        parts = list(getattr(self, "_asr_utterance_parts", ()))
        if not callable(finder) or not parts:
            return None
        total = sum(len(entry[0]) for entry in parts)
        boundaries = []
        cursor = 0
        for index, entry in enumerate(parts[:-1], 1):
            cursor += len(entry[0])
            boundaries.append((cursor, index))
        # Keep the recent-pause rule. Before cutting through speech, look
        # for an older confirmed pause still inside this utterance.
        lookbacks = [ASR_SOFT_SPLIT_LOOKBACK_SAMPLES]
        if not resumed and total > ASR_SOFT_SPLIT_LOOKBACK_SAMPLES:
            lookbacks.append(total)
        for lookback in lookbacks:
            choices = []
            for valley in (recent if resumed else finder(lookback)):
                start = max(0, total - int(valley["start_ago_samples"]))
                end = min(total, total - int(valley["end_ago_samples"]))
                if end - start < int(0.10 * SAMPLE_RATE):
                    continue
                candidates = [
                    (offset, index)
                    for offset, index in boundaries
                    if start <= offset <= end
                ]
                if not candidates:
                    continue
                midpoint = (start + end) // 2
                offset, index = min(candidates, key=lambda item: abs(item[0] - midpoint))
                if offset < int(0.45 * SAMPLE_RATE):
                    continue
                choices.append((end - start, end, offset, index, start))
            if choices:
                _duration, _recent, offset, index, valley_start = max(
                    choices, key=lambda item: (item[0], item[1])
                )
                return offset, index, valley_start
        return None

    def _energy_split_choice(self):
        """No VAD pause: cut at the quietest 20 ms frame of the last ~1.2 s.

        Splits the part holding that frame in place (audio, gate audio, span)
        so the cut is a part boundary; returns (offset, index, offset) like
        `_soft_split_choice`, or None when no usable frame exists.
        """
        parts = list(getattr(self, "_asr_utterance_parts", ()))
        if not parts:
            return None
        gate_parts = list(getattr(self, "_asr_gate_parts", ()))
        if len(gate_parts) != len(parts):
            gate_parts = [entry[0] for entry in parts]
        audio = np.concatenate([entry[0] for entry in parts])
        total = len(audio)
        frame = SAMPLE_RATE // 50
        lo = max(int(0.45 * SAMPLE_RATE), total - int(1.2 * SAMPLE_RATE))
        starts = np.arange(lo, total - frame + 1, frame)
        if len(starts) == 0:
            return None
        rms = [float(np.sqrt(np.mean(audio[s:s + frame] ** 2))) for s in starts]
        # Latest of equally quiet frames keeps the most audio in this utterance.
        best = len(rms) - 1 - int(np.argmin(rms[::-1]))
        # Only a real dip counts; flat or uniformly noisy audio keeps the
        # plain hard-cap cut (no pointless split, no carried remainder).
        if rms[best] > 0.5 * float(np.median(rms)):
            return None
        cut = int(starts[best]) + frame // 2
        cursor = 0
        for index, (entry, gate) in enumerate(zip(parts, gate_parts)):
            end = cursor + len(entry[0])
            if cut <= cursor:
                return None
            if cut < end:
                k = cut - cursor
                a, span, meta, ctx = entry
                s0, s1 = span
                mid = s0 + k if s1 - s0 == len(a) else s0 + int(round((s1 - s0) * k / len(a)))
                parts[index:index + 1] = [
                    (a[:k], (s0, mid), meta, ctx), (a[k:], (mid, s1), meta, ctx),
                ]
                gate_parts[index:index + 1] = [gate[:k], gate[k:]]
                self._asr_utterance_parts = collections.deque(parts)
                self._asr_gate_parts = collections.deque(gate_parts)
                return cut, index + 1, cut
            if cut == end:
                return (cut, index + 1, cut) if index + 1 < len(parts) else None
            cursor = end
        return None

    async def _finalize_at_cap(self, choice=None):
        """Soft-split at a Silero micro-pause, or retain the hard-cap fallback."""
        if choice is None:
            choice = self._soft_split_choice()
        cut_reason = "cap_silence"
        if choice is None:
            choice = self._energy_split_choice()
            cut_reason = "cap"
        if choice is None:
            await self._finalize(cut_reason="cap", eos_lag_ms=0.0)
            self._clear_asr_utterance_parts()
            self._asr_active_samples = 0
            self.vad.reset()
            return

        split_offset, split_index, valley_start = choice
        all_parts = list(self._asr_utterance_parts)
        all_gate_parts = list(getattr(self, "_asr_gate_parts", ()))
        if len(all_gate_parts) != len(all_parts):
            # Compatibility for narrow tests/embedders that seed the legacy
            # four-field part deque directly.
            all_gate_parts = [entry[0] for entry in all_parts]
        prefix = all_parts[:split_index]
        suffix = all_parts[split_index:]
        gate_prefix = all_gate_parts[:split_index]
        gate_suffix = all_gate_parts[split_index:]
        # Overlap only the confirmed silence before the cut. It helps the next
        # decode settle at a natural boundary but owns no timeline or trace and
        # never consumes the next active-speech cap.
        overlap = []
        cursor = 0
        for entry, gate_audio in zip(prefix, gate_prefix):
            next_cursor = cursor + len(entry[0])
            if next_cursor > max(valley_start, split_offset - ASR_PRE_ROLL_SAMPLES):
                overlap.append((entry[0], gate_audio, entry[1], entry[2], True))
            cursor = next_cursor

        self.stt.reset()
        self._asr_utterance_parts = collections.deque(prefix)
        self._asr_gate_parts = collections.deque(gate_prefix)
        self._utt_trace_ids = []
        for audio, _span, meta, context_only in prefix:
            self.stt.add_audio(audio)
            if not context_only and _SPAN_TRACER is not None:
                trace_id = self._span_frame_trace_id(meta)
                if trace_id is not None:
                    self._utt_trace_ids.append(trace_id)
        authoritative_prefix = [entry for entry in prefix if not entry[3]]
        split_timeline = authoritative_prefix[-1][1][1]
        self._utt_timeline_start_sample = authoritative_prefix[0][1][0]
        self._utt_timeline_end_sample = split_timeline
        # The cap can pick a pause several seconds before its decision.
        samples_since_pause = split_offset - valley_start + sum(
            len(entry[0]) for entry in suffix
        )
        try:
            await self._finalize(
                cut_reason=cut_reason,
                eos_lag_ms=samples_since_pause * 1000 / SAMPLE_RATE,
                timeline_end_override_sample=split_timeline,
            )
        finally:
            self.stt.reset()
            self._clear_asr_utterance_parts()
            self._utt_trace_ids.clear()
            self._utt_timeline_start_sample = split_timeline
            self._utt_timeline_end_sample = split_timeline
            for audio, gate_audio, span, meta, _context_only in overlap:
                self._append_authoritative_asr_audio(
                    audio, span, meta, context_only=True, gate_audio=gate_audio
                )
            for (audio, span, meta, context_only), gate_audio in zip(
                suffix, gate_suffix
            ):
                self._append_authoritative_asr_audio(
                    audio, span, meta, context_only=context_only, gate_audio=gate_audio
                )
            self._asr_active_samples = sum(
                len(audio)
                for audio, _span, _meta, context_only in suffix
                if not context_only
            )
            # The retired prefix must leave the segmenter's native buffer too.
            # Rebuild only its carried authoritative gate view; decoder overlap
            # is context and must not count as another speech observation.
            self.vad.reset()
            for (_audio, _span, _meta, context_only), gate_audio in zip(
                suffix, gate_suffix
            ):
                if not context_only:
                    self.vad.update(gate_audio)

    def set_meeting_hotword_context(self, context) -> None:
        """Atomically publish a frozen revision for this pipeline generation."""
        if context is not None:
            if not isinstance(context, asr_hotword_bias.MeetingHotwordContext):
                raise TypeError("invalid meeting ASR context snapshot")
            bound_session = getattr(self, "_session_id_snapshot", None)
            if bound_session is not None and context.session_id != bound_session:
                raise ValueError("meeting ASR context session mismatch")
        self._meeting_hotword_context = context

    def start(
        self,
        *,
        start_recorder: bool = True,
        session_id=None,
        meeting_hotword_context=None,
        capture_channel=None,
        replay_pcm_samples=None,
        meeting_type="other",
    ):
        resolved_session = (
            session_id
            if session_id is not None
            else getattr(self, "_session_id_snapshot", None)
            or getattr(self.server, "session_id", None)
        )
        resolved_context = (
            meeting_hotword_context
            if meeting_hotword_context is not None
            else getattr(self, "_meeting_hotword_context", None)
            or getattr(self.server, "_meeting_hotword_context", None)
        )
        if resolved_context is not None:
            if not isinstance(resolved_context, asr_hotword_bias.MeetingHotwordContext):
                raise TypeError("invalid meeting ASR context snapshot")
            if resolved_context.session_id != resolved_session:
                raise ValueError("meeting ASR context session mismatch")
        prior_session = getattr(self, "_session_id_snapshot", None)
        if prior_session is not None and resolved_session != prior_session:
            raise ValueError("pipeline generation cannot change session")
        resolved_capture_channel = (
            capture_channel
            if capture_channel is not None
            else getattr(self, "_capture_channel_snapshot", None) or self.source
        )
        if resolved_capture_channel not in {"mic", "system"}:
            raise ValueError("invalid pipeline capture channel")
        prior_capture_channel = getattr(self, "_capture_channel_snapshot", None)
        if (
            prior_session is not None
            and prior_capture_channel is not None
            and resolved_capture_channel != prior_capture_channel
        ):
            raise ValueError("pipeline generation cannot change capture channel")
        # Recorder admission is the transaction boundary.  Do it before this
        # Pipeline rotates its generation-owned tracker or resets any live
        # processing state, so a storage/mkdir/starting-state failure leaves the
        # previous in-memory generation byte-for-byte usable.  A failure after
        # DurableSessionRecorder's committed ``recording`` transition is
        # classified by the protocol layer and deliberately fails forward into
        # capture-only ownership instead.
        if self._is_primary and start_recorder:
            recorder_start = self.recorder.start
            parameters = inspect.signature(recorder_start).parameters
            modern_recorder = "session_id" in parameters or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
            )
            if modern_recorder:
                replay_budget = (
                    {} if replay_pcm_samples is None else {"replay_pcm_samples": replay_pcm_samples}
                )
                if meeting_type != "other":
                    replay_budget["meeting_type"] = meeting_type
                recorder_start(
                    session_id=resolved_session,
                    mode=getattr(self.server, "mode", "presentation"),
                    language_policy=getattr(self.server, "primary_lang", "auto"),
                    **replay_budget,
                )
            else:
                recorder_start()  # one-release legacy SessionRecorder
            if (
                resolved_session is None
                and getattr(self.recorder, "_capture_admitted", False) is True
            ):
                # Batch/direct legacy callers do not have a protocol server to
                # mint the id first. Adopt only this recorder's freshly admitted
                # id; an explicit requested id is still checked strictly below.
                resolved_session = getattr(self.recorder, "session_id", None)
            if hasattr(self.recorder, "_capture_admitted") and (
                getattr(self.recorder, "session_id", None) != resolved_session
                or getattr(self.recorder, "_capture_admitted", False) is not True
            ):
                raise SessionPersistenceError(
                    "canonical recorder did not admit the requested session"
                )
        if self._is_primary and resolved_session != prior_session:
            previous_tracker = self.speaker_tracker
            self.speaker_tracker = SpeakerTracker(
                max_speakers=getattr(previous_tracker, "max_speakers", 8),
                embed_fn=getattr(previous_tracker, "_embed_fn", None),
            )
            self.server.speaker_tracker = self.speaker_tracker
        elif not self._is_primary:
            # The secondary shares only its admitted primary generation's
            # mutable speaker state, never the server's later live generation.
            self.speaker_tracker = self._mt_target.speaker_tracker
        self._session_id_snapshot = resolved_session
        self._capture_channel_snapshot = resolved_capture_channel
        self._meeting_hotword_context = resolved_context
        with self._pending_final_admission_lock:
            self._pending_final_admission_open = True
        self.recording = True
        self._accepting_audio = True
        if self._is_primary:
            mark_session = getattr(self.translator, "set_session_active", None)
            if callable(mark_session):
                mark_session(True)
        # Metrics are session evidence. Never carry a prior session's rolling
        # samples into the newly minted session identity.
        self.metrics.reset()
        self._audio_dropped_ms = 0.0
        self._last_dropped_log_t = 0.0
        self._audio_shed_count = 0
        self._shed_burst_seq = 0
        self._shed_recent = collections.deque()
        # R-8: a fresh session starts with a complete transcript by definition.
        self._transcript_incomplete = False
        self._shed_spans, self._shed_unplaced = [], False
        self._last_shed_fault_t = 0.0
        # R-14: restart the time-to-first-translation clock with the session.
        self._session_start_t = time.time()
        self._first_translation_t = None
        self._clip_samples = 0  # V7: reset clip stats per session
        self._total_samples = 0
        self._sleep_events = 0  # V6: reset per session
        self._last_ingest_wall = 0.0
        self.stt.reset()
        self.vad.reset()
        if self._enhancer is not None:
            self._enhancer.reset()
        if self._dereverb is not None:
            self._dereverb.reset()
        if self._agc is not None:
            self._agc.reset()
        # The tracker is generation-owned by the primary and shared with the
        # secondary.  Reset it exactly once when the fresh primary starts;
        # late/dual secondary activation must not erase speaker profiles that
        # the already-running primary accumulated earlier in the meeting.
        if self._is_primary:
            self.speaker_tracker.reset()
        self.thoughts.reset()
        if self._refiner is not None:
            self._refiner.reset()
        if self._revision_mgr is not None:
            self._revision_mgr.reset()
        self._mt_revision = None
        self._asr_resample_revision = None
        self._asr_revision_seq.clear()
        # WP-L3: a held utterance's audio belongs to the session that just
        # ended; never let it survive into a new one (mirrors the two resets
        # immediately above).
        self._provisional_tail.clear()
        # V22: (re)start the draft helpers for this session and reset draft state.
        self._draft_last_text = ""
        self._draft_asr_failures = 0
        self._draft_mt_failures = 0
        self._draft_last_mt_t = 0.0
        self._draft_dropped_ms = 0.0
        self._reset_draft_mt_utterance()
        # 2026-07-26 (audit ASR-08): counts turns whose live draft caption got
        # retracted because its script contradicted the sticky locale from the
        # PREVIOUS utterance (the cost of the single-locale draft tier on a
        # code-switch turn boundary). Never measured before; see also
        # `draft_locale_mismatch` persisted per-utterance below.
        self._draft_script_retractions = 0
        if self._draft_asr is not None:
            self._draft_asr.start()
        self._utt_capture_t = 0.0
        self._consumed_samples = 0
        # 2026-08-07: audio the transport SHED (queue overflow) and therefore
        # never consumed. Counted because the fallback timeline cursor below
        # would otherwise pretend that audio never existed -- see
        # `_shed_samples`'s use in `_stt_loop`.
        self._shed_samples = 0
        # R-8: shed samples not yet credited to the timeline. See _shed_frame.
        self._pending_shed_samples = 0
        self._utt_timeline_start_sample = 0
        self._utt_timeline_end_sample = 0
        self._last_partial_t = 0.0
        self._last_emit = ""
        self._reset_utt_state()
        self._drain(self.audio_q)
        self._backlog.clear()
        self._audio_queue_times.clear()
        self._audio_frame_meta.clear()
        gate_views = getattr(self, "_audio_gate_views", None)
        if gate_views is None:
            self._audio_gate_views = collections.deque()
        else:
            gate_views.clear()
        self._clear_asr_pre_roll()
        self._startup_asr_lead_in = False
        self._quiet_mic_startup = False
        self._clear_asr_utterance_parts()
        self._asr_active_samples = 0
        self._last_capture_meta = None
        self._utt_trace_ids.clear()
        if self._is_primary:
            self._clear_mt()
        if not self._stt_task or self._stt_task.done():
            self._stt_task = asyncio.create_task(self._stt_loop())
        if self._is_primary and (not self._mt_task or self._mt_task.done()):
            self._mt_task = asyncio.create_task(self._mt_loop())
        # R-7: the detached post-EOS labeling worker. Owned by whichever
        # pipeline is its own _mt_target (the primary), matching where
        # _submit_speaker_job routes both channels' jobs.
        self._drain(self._speaker_q)
        self._speaker_jobs_dropped = 0
        if self._mt_target is self and (
            not self._speaker_task or self._speaker_task.done()
        ):
            self._speaker_task = asyncio.create_task(self._speaker_loop())

    def stop(self, *, finalize_recorder: bool = True, synchronous_diarization: bool = False):
        # Windows: audio still parked is counted and queued for re-decoding, never just cleared.
        if sys.platform == "win32" and getattr(self, "_backlog_frames", None):
            self._abandon_parked_audio()
        else:
            self._queue_unheard_run()
        self._save_shed_ranges()
        self.recording = False
        self._accepting_audio = False
        if self._is_primary:
            mark_session = getattr(self.translator, "set_session_active", None)
            if callable(mark_session):
                mark_session(False)
        self._flushing = False  # C1 fixup: reset for the next session
        # A stopped Pipeline is never resumed.  Session rollover constructs a
        # fresh Pipeline, so cancel its generation-owned workers now rather
        # than allowing an immediate Start to revive coroutines whose queued
        # work belongs to the sealed session.
        for task in (self._stt_task, self._mt_task, self._speaker_task):
            if task is not None and not task.done():
                task.cancel()
        if not self._processing_policy_revoked:
            self.stt.reset()
        self._reset_utt_state()
        if not self._processing_policy_revoked:
            self.vad.reset()
        self.thoughts.reset()
        for dq in self._mt_context.values():
            dq.clear()
        # V22: stop the draft helpers and clear the live draft line on the HUD.
        self._stop_draft_helpers()
        if self._draft_asr is not None:
            self._draft_broadcast({"type": "draft_retract", "id": self._draft_uid})
        self._drain(self.audio_q)
        self._backlog.clear()
        self._drain(self._speaker_q)
        # R-15: release the overlap worker with the session that created it.
        # Never waits: a queued crosstalk tag is disposable, and Stop must not
        # block on one.
        pool, self._overlap_pool = self._overlap_pool, None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        if self._is_primary and finalize_recorder:
            recorder_options = {"synchronous": True} if synchronous_diarization else {}
            # V18 (Meeting Plan V2): forward a callback so the offline
            # diarization pass's background thread can broadcast
            # speaker_update once relabeling completes, so a still-open HUD
            # retro-corrects instead of silently diverging from the file that
            # was just rewritten. Captured here (the last point guaranteed to
            # be running ON the event loop) before the diarization thread
            # detaches.
            try:
                loop = asyncio.get_running_loop()

                def _on_speaker_update(message):
                    asyncio.run_coroutine_threadsafe(
                        self.server.broadcast(message), loop
                    )

                self.recorder.stop(on_speaker_update=_on_speaker_update, **recorder_options)
            except RuntimeError:
                # No running loop (e.g. a sync caller outside asyncio) —
                # degrade to the exact prior behavior, no speaker_update.
                self.recorder.stop(**recorder_options)

    async def _finalize_recorder_off_event_loop(self, *, synchronous_diarization: bool = False):
        """Run fixed-block session derivation without stalling asyncio.

        DurableSessionRecorder streams PCM-to-WAV, dual-channel mixing, and
        optional MP3 encoding from disk.  Those operations are deliberately
        blocking and may take seconds for a long meeting or a slow encoder.
        The WebSocket Stop path must therefore dispatch them to a worker only
        after ``seal()`` has made authoritative PCM durable.
        """
        if not self._is_primary:
            return
        loop = asyncio.get_running_loop()

        def _on_speaker_update(message):
            asyncio.run_coroutine_threadsafe(self.server.broadcast(message), loop)

        recorder_options = {"synchronous": True} if synchronous_diarization else {}
        await asyncio.to_thread(
            self.recorder.stop, on_speaker_update=_on_speaker_update, **recorder_options
        )

    async def stop_and_flush(self, *, finalize_recorder: bool = True,
                             synchronous_diarization: bool = False, secondary_flush=None):
        """U26 (meeting-upgrade-plan): force-finalize any in-flight utterance,
        flush a still-open thought, and (primary only) drain the MT-final
        queue — all BEFORE actually stopping — so pressing Stop mid-sentence
        no longer silently discards the last thing that was said. Every step
        is time-bounded so Stop can never hang the app on a stuck decode/MT
        call; anything that doesn't finish in time is abandoned (logged), not
        awaited forever. `self.recording` must stay True until the very end —
        `stop()` flips it False, which would end `_mt_loop`/`_stt_loop`
        early — so this method calls `stop()` last, not first.

        C1 fixup (SONNET_FIXUP_PLAN_2026-07-08.md): sets self._flushing for
        the whole flush window. `_stt_loop` is STILL RUNNING (self.recording
        is still True, on purpose — see above), so without this flag it
        could see one more audio chunk arrive during our `await
        self._finalize()` below and call `_finalize()`/`_commit_tick()` on
        the SAME self.stt concurrently — double decode/reset, corrupted
        buffer, duplicate thought-flush. `stop()` clears it."""
        finalize_options = {"synchronous_diarization": True} if synchronous_diarization else {}
        if self._processing_policy_revoked or not self.recording:
            self.stop(finalize_recorder=False)
            if finalize_recorder:
                await self._finalize_recorder_off_event_loop(**finalize_options)
            return
        # The normal queue can still hold the last speech frames even when
        # capture never overflowed. Setting _flushing discards those frames.
        if self._backlog or (
            getattr(self, "_stt_task", None) and not self._stt_task.done() and not self.audio_q.empty()
        ):
            await self._drain_audio_backlog()
        self._queue_unheard_run()
        self._flushing = True
        try:
            if self.stt.utterance.size > 0 and self.stt.has_min_audio():
                await asyncio.wait_for(self._finalize(), timeout=STOP_FLUSH_TIMEOUT_SEC)
        except Exception as e:
            print(f"[stt] stop-flush finalize skipped/timed out: {e}")

        # P0-1 (Jul 21 audit): pop_active drops an empty/whitespace-only stub
        # silently instead of flushing it as a fake "completed" thought.
        thought = self.thoughts.pop_active("stop")
        if thought is not None:
            now = time.time()
            persisted = False
            try:
                persisted = bool(
                    await self._emit_thought_confirmed(
                        thought, now, persist=True, broadcast=False
                    )
                )
            except Exception as e:
                print(f"[stt] stop-flush confirm skipped: {e}")
            if persisted:
                admitted = await self._enqueue_thought_final_async(thought, now, now, 0.0)
                await self._commit_thought_pending_owners_async(thought, admitted)
                await self._emit_thought_confirmed(
                    thought, now, persist=False, broadcast=True
                )
            else:
                marker = getattr(self.recorder, "mark_processing_fault", None)
                if callable(marker):
                    try:
                        marker(
                            "A Stop-time final ASR result could not be committed; "
                            "its pending-final audio remains queued for recovery."
                        )
                    except Exception as exc:
                        print(f"[stt] persistence fault marker skipped: {exc}")

        if self._is_primary:
            # Both decoders flush concurrently into this one MT worker. An
            # empty queue is conclusive only after the other producer exits.
            # The session barrier bounds both tasks and collects their errors.
            if secondary_flush is not None:
                await asyncio.wait({secondary_flush})
            deadline = time.time() + STOP_MT_DRAIN_TIMEOUT_SEC
            while time.time() < deadline:
                has_durable = getattr(self.server, "has_authoritative_mt", None)
                if (
                    self.mt_final_q.empty()
                    and self._mt_preview is None
                    and not (callable(has_durable) and await asyncio.to_thread(has_durable))
                ):
                    break
                await asyncio.sleep(0.1)

        # V22/CM.004: shut the draft helpers down OFF the event loop. Both
        # stops join a child process and its reader/writer threads --
        # `proc.wait(timeout=1.5)`, then terminate + `wait(timeout=0.5)`, then
        # `t.join(timeout=2)` each -- so a wedged helper could hold the loop
        # for seconds. `stop()` below calls the same method, and calling it
        # twice is cheap and safe (DraftMT drops its handle; DraftASR's wait on
        # an already-exited process returns at once), so this is a pure
        # scheduling change, not a second shutdown path.
        #
        # Stop is supposed to be time-bounded, and the very next line already
        # hops the recorder finalize off the loop for exactly this reason --
        # the draft helpers were simply missed when the draft tier landed.
        # With the old apple_final_whisper default this ran on every Stop,
        # against D0.008's <250 ms healthy-Stop budget. The finals-only default
        # has no helper to join.
        await asyncio.to_thread(self._stop_draft_helpers)
        self.stop(finalize_recorder=False)
        if finalize_recorder:
            await self._finalize_recorder_off_event_loop(**finalize_options)

    def _stop_draft_helpers(self):
        """Blocking: joins the draft child processes and their threads.

        Idempotent by construction, so it is safe both here and on the
        synchronous `stop()` path that non-async callers still use.
        """
        if self._draft_asr is not None:
            self._draft_asr.stop()
        if self._draft_mt_worker is not None:
            self._draft_mt_worker.stop()

    def quiesce_capture(self):
        """Stop accepting new frames without killing final ASR/MT workers."""
        self._accepting_audio = False

    def close_pending_final_admission(self, session_id: str | None) -> bool:
        """Fence pending-row publication before Stop folds successor coverage.

        The worker holds this same native-thread lock across generation check
        and append+fsync.  Returning True therefore proves every winning row is
        already readable and every losing worker can never publish one later,
        even if ``asyncio.to_thread`` outlives cancellation of its coroutine.
        """
        with self._pending_final_admission_lock:
            if self._session_id_snapshot != session_id:
                return False
            self._pending_final_admission_open = False
            return True

    @staticmethod
    def _drain(q: asyncio.Queue):
        while not q.empty():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                break

    def _clear_mt(self):
        """Reset all MT scheduling state (finals queue + latest-preview slot)."""
        release = getattr(
            getattr(self, "server", None), "release_authoritative_mt", None
        )
        while not self.mt_final_q.empty():
            try:
                job = self.mt_final_q.get_nowait()
                if callable(release):
                    release(job)
            except asyncio.QueueEmpty:
                break
        self._mt_preview = None
        for record in list(self._provisional_records_map().values()):
            self._cancel_provisional(record)
        self._provisional_records_map().clear()
        self._mt_provisional = None
        self._mt_revision = None  # V23
        self._mt_wake.clear()

    def _enqueue_final(self, job: dict, *, _publication_loop=None):
        """Admit an authoritative FINAL MT job without allowing burst memory
        growth. The bounded hot queue is preferred; overflow is fsynced to the
        session journal before this method returns and is later claimed by the
        same worker. A persistence failure is raised, never converted into a
        silent authoritative loss.

        Routes through self._mt_target so a secondary (system-channel)
        Pipeline's finals land in the PRIMARY's queue — one unified MT
        worker/ordering for both channels (see __init__)."""
        job.setdefault("channel", self.source)
        session_id = getattr(getattr(self, "server", None), "session_id", None)
        if session_id is not None:
            job.setdefault("session_id", session_id)
        self._stop_running_provisional_except(job)
        target = self._mt_target
        server = getattr(target, "server", None)
        lock = getattr(target, "_mt_final_admission_lock", None)
        if lock is None:
            # Lightweight unit/batch pipelines bypass __init__.
            lock = threading.Lock()
            target._mt_final_admission_lock = lock
        with lock:
            self._enqueue_final_serialized(job, target, server, _publication_loop)

    @staticmethod
    def _publish_mt_on_loop(callback, loop):
        if loop is None:
            return callback()
        published = concurrent.futures.Future()

        def run():
            try:
                published.set_result(callback())
            except BaseException as exc:
                published.set_exception(exc)

        loop.call_soon_threadsafe(run)
        return published.result()

    def _enqueue_final_serialized(self, job: dict, target, server, publication_loop=None):
        """Persist, reserve and publish one final as one ordering critical section."""
        stage = getattr(server, "stage_authoritative_mt", None)
        reserve = getattr(server, "reserve_authoritative_mt", None)
        if callable(stage):
            # Journal every authoritative final before it enters volatile
            # memory. Hot-queue rows are marked claimed for this process; after
            # a crash the empty claim set makes them recoverable from disk.
            if not stage(job):
                raise SessionPersistenceError(
                    "authoritative MT durable backlog persistence failed"
                )
            if job.pop("_mt_already_terminal", False):
                # A finite in-memory tombstone may have evicted this identity,
                # but the generation-validated durable index is authority.
                # Never reserve or publish an already-completed final.
                return
            if job.pop("_mt_already_pending", False) or job.pop(
                "_mt_index_uncertain_accounted", False
            ):
                # An identical durable admission is already recoverable. Its
                # frozen journal payload, not this caller's mutable copy, must
                # be selected by the bounded FIFO scanner.
                target._mt_durable_spill_active = True
                self._publish_mt_on_loop(target._mt_wake.set, publication_loop)
                return
            if getattr(target, "_mt_durable_spill_active", False):
                self._publish_mt_on_loop(target._mt_wake.set, publication_loop)
                return
        token = job
        if callable(stage):
            if not callable(reserve):
                raise SessionPersistenceError(
                    "authoritative MT reservation API is unavailable"
                )
            token = reserve(job)
            if token is None:
                raise SessionPersistenceError("authoritative MT identity is ambiguous")
        # Once a burst has spilled, preserve global FIFO by sending every
        # subsequent final to the same journal until the spill is drained.
        def publish_token():
            try:
                target.mt_final_q.put_nowait(token)
            except asyncio.QueueFull:
                if not callable(stage):
                    raise SessionPersistenceError(
                        "authoritative MT admission queue is full and durable "
                        "backlog is unavailable"
                    )
                target._mt_durable_spill_active = True
                return False
            finally:
                target._mt_wake.set()
            return True

        if not self._publish_mt_on_loop(publish_token, publication_loop):
            release = getattr(server, "release_authoritative_mt", None)
            if callable(release):
                release(token)

    def _push_preview(self, job: dict):
        """Set the latest incremental PREVIEW job. Latest-wins: supersedes only a
        previous preview, never a pending final. Routed through self._mt_target
        (see _enqueue_final)."""
        job.setdefault("channel", self.source)
        session_id = getattr(getattr(self, "server", None), "session_id", None)
        if session_id is not None:
            job.setdefault("session_id", session_id)
        self._mt_target._mt_preview = job
        self._mt_target._mt_wake.set()

    # ---------------------------------------------- provisional thought MT --
    # A held (incomplete) thought is translated at once instead of when it
    # flushes. The record is keyed (channel, thought id) and lives on the MT
    # target. `_state`: queued -> running -> done | failed; `_cancelled` is set
    # when the thought is extended or the work must yield to a real final.

    def _provisional_records_map(self) -> dict:
        target = getattr(self, "_mt_target", None) or self
        records = getattr(target, "_provisional_records", None)
        if records is None:  # lightweight fixtures bypass __init__
            records = target._provisional_records = {}
        return records

    @staticmethod
    def _cancel_provisional(record: dict) -> None:
        record["_cancelled"] = True
        event = record.get("_resource_cancel_event")
        if event is not None:
            event.set()

    def _stop_running_provisional_except(self, job: dict) -> None:
        """A real final never waits on speculative work: stop an in-flight
        provisional unless it is translating exactly this final's own text."""
        identity = (job.get("channel"), job.get("id"), job.get("text"))
        for record in list(self._provisional_records_map().values()):
            if record.get("_state") == "running" and (
                record.get("channel"), record.get("id"), record.get("text")
            ) != identity:
                self._cancel_provisional(record)

    def _drop_extended_provisional(self, thoughts: list[dict]) -> None:
        """A merged fragment changed these thoughts' text: any provisional
        translation of the older text is obsolete and must not be adopted."""
        records = self._provisional_records_map()
        channel = self._span_capture_source()
        for thought in thoughts:
            record = records.get((channel, thought.get("id")))
            if record is not None and record["text"] != thought.get("text"):
                self._cancel_provisional(record)
                del records[(channel, thought.get("id"))]

    def _start_provisional_thought_mt(self, thought: dict, session_id) -> None:
        """Queue a provisional translation of a held thought (once per text)."""
        text = str(thought.get("text") or "")
        if not PROVISIONAL_THOUGHT_MT or not text.strip() or self._ollama_down():
            return
        records = self._provisional_records_map()
        channel = thought["channel"]
        key = (channel, thought["id"])
        if key in records:
            return  # this exact text was already tried (a stale text is dropped earlier)
        for other_key, other in list(records.items()):
            if other_key[0] != channel or other.get("_state") not in ("queued", "running"):
                continue
            if other["_state"] == "running":
                return  # at most one provisional in flight per channel
            self._cancel_provisional(other)
            del records[other_key]
        job = {
            "id": thought["id"],
            "text": text,
            "language": thought.get("language", "en"),
            "direction": thought.get("direction", "en-ko"),
            "channel": channel,
            "kind": "provisional",
            "session_id": session_id,
            "enq_t": time.time(),
            "audio_start": thought.get("audio_start") or 0.0,
            "audio_end": thought.get("audio_end") or 0.0,
            "_state": "queued",
        }
        records[key] = job
        while len(records) > 8:  # bound: oldest record whose final never came
            del records[next(iter(records))]
        self._mt_target._mt_provisional = job
        self._mt_target._mt_wake.set()

    def _take_provisional_result(self, job: dict, mt_ctx):
        """The finished provisional that may stand in for this final's model
        call, or None. The record is consumed either way; one that has not
        finished is cancelled so the final does the work itself."""
        if job.get("backlog"):
            return None
        record = self._provisional_records_map().pop(
            (job.get("channel"), job.get("id")), None
        )
        if record is None:
            return None
        if record.get("_state") != "done":
            self._cancel_provisional(record)
            return None
        same_work = (
            not record.get("_cancelled")
            and record["text"] == job["text"]
            and record["direction"] == job["direction"]
            and record.get("session_id") == job.get("session_id")
            and record["_mt_ctx"] == mt_ctx
        )
        return record if same_work else None

    # ------------------------------------------------------------ V22 draft --

    def _init_draft_translator(self, mode: str = "off"):
        """Build the optional draft translator for the explicitly selected mode.
        `qwen-tiny` = a fast no-retry Ollama draft using the resident quality
        model. Best-effort. (2026-08-03: the `apple` engine — the on-device
        translate-bridge helper — was removed; it was macOS-only, blocked the
        planned Windows port, and measured worse than showing nothing until
        the real final arrived. `off` is the default until a genuinely fast
        local draft model, honoring the full glossary contract, replaces it —
        see the Phase 2.5 MT-cascade plan.)

        `ct2` (plan 07 WP-M7, items 18/30, 2026-08-19): the CPU int8
        CTranslate2 fast-draft engine (`ct2_translate.CT2Translator`) —
        genuinely off the Metal queue Whisper+qwen3 share, unlike
        `qwen-tiny` which just adds a second call to the SAME resident
        model. Draft-tier only: `self.translator` (qwen3/Ollama) remains the
        sole final/committed translator everywhere else in this file: this
        branch never touches `_run_final_translation`. Best-effort by
        construction — `CT2Translator.is_available()` is False (never
        raises) whenever `ctranslate2`/`sentencepiece` aren't installed or
        `MALBIT_CT2_MODEL_DIR` isn't staged, so an unconfigured install
        degrades this tier to inert, just as in the default `off` mode."""
        self._draft_mt_mode = mode
        if self._draft_mt_mode == "qwen-tiny":
            # Reuse the resident quality translator's fast draft path.
            self._draft_translator = self.translator
            self._draft_mt_worker = _LatestDraftMTWorker(
                self._run_draft_mt_request, self._draft_broadcast
            )
        elif self._draft_mt_mode == "ct2":
            try:
                import ct2_translate

                candidate = ct2_translate.CT2Translator(self.term_engine)
                self._draft_translator = candidate if candidate.is_available() else None
            except Exception as e:
                print(
                    f"[draft] Draft mode ct2 requested but unavailable "
                    f"({e}) — draft tier stays off",
                    flush=True,
                )
                self._draft_translator = None
            if self._draft_translator is not None:
                self._draft_mt_worker = _LatestDraftMTWorker(
                    self._run_draft_mt_request, self._draft_broadcast
                )

    def _reset_draft_mt_utterance(self):
        """Invalidate volatile draft MT at an utterance/session boundary."""
        self._draft_utterance_id = getattr(self, "_draft_utterance_id", 0) + 1
        worker = getattr(self, "_draft_mt_worker", None)
        if worker is not None:
            worker.reset()
        # Never mutate an old StreamingMT instance while its serialized worker
        # may still be returning from model I/O.  Detach it; the stale result is
        # generation-rejected and the next request constructs fresh state.
        self._streaming_mt = None
        self._streaming_mt_direction = None

    def _draft_broadcast(self, message: dict):
        """Thread-safe broadcast from the draft reader thread onto the loop."""
        try:
            loop = getattr(self.server, "loop", None)
            if loop is not None:
                asyncio.run_coroutine_threadsafe(self.server.broadcast(message), loop)
        except Exception:
            self._draft_asr_failures += 1

    def _provisional_capture_state(self):
        """Lazily provide the preview state for minimal test embedders.

        Production construction initializes every field.  A number of focused
        tests intentionally construct ``Pipeline.__new__`` objects, so the
        callback seam keeps the same defensive convention as the rest of this
        class instead of turning an optional experiment into a new constructor
        requirement.
        """
        lock = getattr(self, "_provisional_capture_lock", None)
        if lock is None:
            lock = self._provisional_capture_lock = threading.RLock()
        if not hasattr(self, "_provisional_capture_generation"):
            self._provisional_capture_generation = None
        if not hasattr(self, "_provisional_capture_entries"):
            self._provisional_capture_entries = collections.OrderedDict()
        if not hasattr(self, "_provisional_capture_consumed"):
            self._provisional_capture_consumed = collections.OrderedDict()
        if not hasattr(self, "_provisional_capture_events"):
            self._provisional_capture_events = collections.deque(maxlen=32)
        if not hasattr(self, "_provisional_capture_published_end"):
            self._provisional_capture_published_end = int(
                getattr(self, "_total_samples", 0)
            )
        return lock

    @staticmethod
    def _provisional_capture_key(token) -> tuple[int, int]:
        return int(token.stream_epoch), int(token.sequence)

    def _retire_provisional_capture(self, *, retract: bool) -> None:
        """Invalidate all disposable Apple state and rotate its helper.

        Apple SpeechAnalyzer cannot un-feed bytes.  Once any offered token is
        aborted, continuing that child would let uncommitted audio influence a
        later settled hypothesis.  Finishing the utterance replaces the child;
        ``DraftASR`` already suppresses every trailing event from the retiree.
        """
        lock = self._provisional_capture_state()
        with lock:
            had_fed_audio = bool(self._provisional_capture_entries)
            self._provisional_capture_generation = None
            self._provisional_capture_entries.clear()
            self._provisional_capture_consumed.clear()
            self._provisional_capture_events.clear()
            self._provisional_capture_published_end = int(
                getattr(self, "_total_samples", 0)
            )
        if had_fed_audio:
            draft = getattr(self, "_draft_asr", None)
            finish = getattr(draft, "finish_utterance", None)
            if callable(finish):
                try:
                    finish()
                except BaseException:
                    self._draft_asr_failures = (
                        getattr(self, "_draft_asr_failures", 0) + 1
                    )
        self._draft_last_text = ""
        self._reset_draft_mt_utterance()
        if retract:
            self._draft_broadcast(
                {
                    "type": "draft_retract",
                    "id": self._draft_uid,
                    "channel": getattr(self, "source", "mic"),
                    "reason": "provisional_capture_aborted",
                }
            )

    def process_provisional_capture(
        self, token, audio: CanonicalPCM16, capture_meta: dict | None = None,
        *, enabled: bool = False,
    ) -> bool:
        """Feed exact protocol-v3 PCM to Apple without publishing its text.

        This callback is invoked on the preview worker and is deliberately
        unavailable unless the caller explicitly enables it and the Apple helper
        is active.  It owns no recorder, queue, transcript, MT, UI, or canonical
        cursor mutation; the only effect is a disposable helper feed plus a
        bounded in-memory token ledger.
        """
        if enabled is not True:
            return False
        if type(token) is not capture_preview.CapturePreviewToken:
            return False
        if type(audio) is not CanonicalPCM16 or not isinstance(capture_meta, dict):
            return False
        draft = getattr(self, "_draft_asr", None)
        if draft is None or not callable(getattr(draft, "feed", None)):
            return False
        try:
            generation = token.generation
            if (
                not getattr(self, "recording", False)
                or not getattr(self, "_accepting_audio", False)
                or token.session_id
                != str(getattr(self, "_session_id_snapshot", ""))
                or token.source != self._span_capture_source()
                or token.recorder_incarnation
                != str(getattr(self.recorder, "recorder_incarnation", ""))
                or capture_meta.get("stream_epoch") != token.stream_epoch
                or capture_meta.get("sequence") != token.sequence
                or hashlib.sha256(audio.bytes).hexdigest() != token.pcm_sha256
            ):
                return False
        except BaseException:
            return False

        lock = self._provisional_capture_state()
        key = self._provisional_capture_key(token)
        with lock:
            active = self._provisional_capture_generation
            if active is not None and active != generation:
                return False
            if key in self._provisional_capture_entries:
                return False
            prior_end = (
                next(reversed(self._provisional_capture_entries.values()))[
                    "token"
                ].canonical_sample_end
                if self._provisional_capture_entries
                else int(getattr(self, "_total_samples", 0))
            )
            if token.canonical_sample_start != prior_end:
                return False
            if active is None:
                self._provisional_capture_generation = generation
                self._provisional_capture_published_end = prior_end
            self._provisional_capture_entries[key] = {
                "token": token,
                "state": "offered",
            }
        try:
            # speech-draft treats the first supplied offset as the utterance
            # base and adds SpeechAnalyzer's relative t0/t1 to it.  Therefore
            # this is the frame START, not its end; using the end shifts every
            # event one frame beyond the receipt watermark and can strand the
            # last result forever at EOS.
            draft.feed(audio, token.canonical_sample_start)
        except BaseException:
            self._draft_asr_failures = getattr(self, "_draft_asr_failures", 0) + 1
            # feed() is specified as non-throwing, but an injected/future
            # helper could fail after queueing bytes.  Treat that as poisoned,
            # not as a clean no-op that a later frame may build upon.
            self._retire_provisional_capture(retract=True)
            return False
        return True

    def settle_provisional_capture(self, token, *, receipt) -> bool:
        """Mark one exact token settled; publication still waits for ASR gate."""
        if type(token) is not capture_preview.CapturePreviewToken:
            return False
        # The bridge already compares the full receipt.  Repeating the identity
        # fields here prevents an alternate caller from turning this Pipeline
        # callback into a weaker release path.
        try:
            if (
                receipt.session_id != token.session_id
                or receipt.source != token.source
                or receipt.stream_epoch != token.stream_epoch
                or receipt.sequence != token.sequence
                or receipt.recorder_incarnation != token.recorder_incarnation
                or receipt.lease_incarnation != token.lease_incarnation
                or receipt.helper_wire_sample_start
                != token.helper_wire_sample_start
                or receipt.helper_wire_sample_end != token.helper_wire_sample_end
                or receipt.canonical_sample_start != token.canonical_sample_start
                or receipt.canonical_sample_end != token.canonical_sample_end
                or receipt.canonical_byte_end != token.canonical_sample_end * 2
                or not capture_preview.receipt_contract_valid(
                    receipt.durability_profile, receipt.power_loss_contract
                )
            ):
                return False
        except BaseException:
            return False
        lock = self._provisional_capture_state()
        key = self._provisional_capture_key(token)
        with lock:
            if self._provisional_capture_generation != token.generation:
                return False
            entry = self._provisional_capture_entries.get(key)
            if entry is None or entry["token"] != token or entry["state"] != "offered":
                return False
            first_key = next(iter(self._provisional_capture_entries), None)
            if first_key != key:
                return False
            entry["state"] = "settled"
        return True

    def abort_provisional_capture(self, token, *, reason) -> bool:
        """Retract the whole helper generation after any token loses authority."""
        if type(token) is not capture_preview.CapturePreviewToken:
            return False
        lock = self._provisional_capture_state()
        with lock:
            if self._provisional_capture_generation != token.generation:
                return True
            known = self._provisional_capture_key(token) in (
                self._provisional_capture_entries
            )
        if known:
            self._retire_provisional_capture(retract=True)
        return True

    def _consume_provisional_capture(
        self,
        audio: np.ndarray | CanonicalPCM16,
        capture_meta: dict | None,
        *,
        include_draft: bool,
    ) -> tuple[bool, list[dict]]:
        """Consume a settled feed exactly once and return releasable events."""
        if not isinstance(capture_meta, dict):
            return False, []
        epoch = capture_meta.get("stream_epoch")
        sequence = capture_meta.get("sequence")
        if (
            not isinstance(epoch, int)
            or isinstance(epoch, bool)
            or not isinstance(sequence, int)
            or isinstance(sequence, bool)
        ):
            return False, []
        key = (epoch, sequence)
        pcm_bytes = audio.bytes if isinstance(audio, CanonicalPCM16) else None
        if pcm_bytes is None:
            return False, []
        digest = hashlib.sha256(pcm_bytes).hexdigest()
        lock = self._provisional_capture_state()
        retire = False
        ready_events = []
        with lock:
            consumed_digest = self._provisional_capture_consumed.get(key)
            if consumed_digest is not None:
                return consumed_digest == digest, []
            entry = self._provisional_capture_entries.get(key)
            if entry is None:
                return False, []
            token = entry["token"]
            if (
                entry["state"] != "settled"
                or token.pcm_sha256 != digest
                or token.canonical_sample_start
                != int(getattr(self, "_total_samples", 0))
            ):
                retire = True
            elif not include_draft:
                retire = True
            else:
                self._provisional_capture_entries.pop(key, None)
                self._provisional_capture_consumed[key] = digest
                self._provisional_capture_consumed.move_to_end(key)
                while len(self._provisional_capture_consumed) > 64:
                    self._provisional_capture_consumed.popitem(last=False)
                self._provisional_capture_published_end = token.canonical_sample_end
                while self._provisional_capture_events:
                    event = self._provisional_capture_events[0]
                    event_end = event.get("sample_end")
                    if (
                        not isinstance(event_end, int)
                        or isinstance(event_end, bool)
                        or event_end > self._provisional_capture_published_end
                    ):
                        break
                    ready_events.append(self._provisional_capture_events.popleft())
        if retire:
            self._retire_provisional_capture(retract=True)
            return True, []
        return True, ready_events

    def _quarantine_provisional_draft_event(self, event: dict) -> bool:
        """Hold Apple text whose exact sample end exceeds the settled prefix."""
        if event.get("type") not in {"volatile", "final"}:
            return False
        lock = Pipeline._provisional_capture_state(self)
        with lock:
            if self._provisional_capture_generation is None:
                return False
            end = event.get("sample_end")
            if not isinstance(end, int) or isinstance(end, bool) or end < 0:
                # Native production events carry exact sample bounds.  Missing
                # bounds cannot be proven to fall inside a settled prefix.
                return True
            if end <= self._provisional_capture_published_end:
                return False
            self._provisional_capture_events.append(dict(event))
            return True

    def _on_draft_event(self, event: dict):
        # Keep this compatible with the established lightweight callback
        # fixture which binds only `_on_draft_event` onto a SimpleNamespace.
        if Pipeline._quarantine_provisional_draft_event(self, event):
            return
        Pipeline._publish_draft_event(self, event)

    def _publish_draft_event(self, event: dict):
        """Called from DraftASR's reader thread for each NDJSON event. Emits a
        single live draft line (id=self._draft_uid) that the FINAL committed/
        confirmed messages then replace on the frontend. Best-effort; a draft
        must never affect the authoritative pipeline."""
        try:
            etype = event.get("type")
            if etype == "draft_unavailable":
                self._reset_draft_mt_utterance()
                self._draft_broadcast({"type": "draft_retract", "id": self._draft_uid})
                if event.get("reason") == "assets_missing":
                    # Speech assets not installed: finals-only, nothing to show.
                    return
                self._draft_broadcast(
                    {
                        "type": "draft_status",
                        "channel": getattr(self, "source", "mic"),
                        "mode": "finals_only",
                        "detail": "apple_unavailable",
                    }
                )
                return
            if etype == "draft_backpressure":
                self._draft_dropped_ms += max(0.0, float(event.get("dropped_ms", 0.0)))
                return
            if etype not in ("volatile", "final"):
                return
            text = (event.get("text") or "").strip()
            if not text:
                return
            lang = getattr(
                self,
                "_draft_language",
                "en"
                if getattr(getattr(self, "stt", None), "primary_lang", "ko") == "en"
                else "ko",
            )
            # 2026-08-03: Apple's SpeechTranscriber module (unlike the older
            # SFSpeechRecognizer or the unrelated DictationTranscriber module)
            # does NOT support contextualStrings/AnalysisContext biasing --
            # confirmed by Apple engineering on the developer forums, so that
            # avenue for fixing "DemoSupplier"->"incee"/"INZ"/"NZ" on THIS text is a
            # dead end. Apply the same deterministic proper-noun correction
            # the Whisper final path uses instead -- it's already built,
            # tested, and proven on real audio; this just extends it to the
            # tier the user reads FIRST. Best-effort: a correction failure
            # must never break the draft caption.
            if self.term_engine is not None:
                try:
                    text = self.term_engine.apply_proper_noun_corrections(text, lang)
                except Exception:
                    self._draft_asr_failures += 1
            # Apple finalises a segment mid-utterance and starts the next from
            # scratch; earlier finalised segments stay in front of it so the
            # provisional line only ever grows. Utterance boundaries bump
            # `_draft_utterance_id`, which drops the prefix.
            utterance = getattr(self, "_draft_utterance_id", 0)
            if getattr(self, "_draft_prefix_utterance", None) != utterance:
                self._draft_prefix = ""
                self._draft_prefix_utterance = utterance
            segment = text
            if self._draft_prefix:
                text = f"{self._draft_prefix} {segment}"
            if text == self._draft_last_text:
                if etype == "final":
                    self._draft_prefix = text
                return
            self._draft_last_text = text
            channel = getattr(self, "source", "mic")
            if not draft_script_matches(segment, lang):
                self._draft_prefix = ""
                self._draft_last_text = ""
                self._draft_script_retractions += 1
                self._reset_draft_mt_utterance()
                self._draft_broadcast(
                    {
                        "type": "draft_retract",
                        "id": self._draft_uid,
                        "channel": channel,
                        "reason": "script_contradiction",
                    }
                )
                return
            if etype == "final":
                self._draft_prefix = text
            self._draft_broadcast(
                {
                    "type": "draft_asr",
                    "id": self._draft_uid,
                    # 2026-08-03: was "lang" -- every other broadcast (hypothesis,
                    # confirmed, committed) uses "language"; the frontend reads
                    # msg.language exclusively (transcriptSlice.ts), so every
                    # Korean draft rendered with the wrong/default language badge.
                    "text": text,
                    "language": lang,
                    "channel": channel,
                    "temporary": True,
                    "volatile": etype == "volatile",
                    "audio_start_sample": event.get("sample_start"),
                    "audio_end_sample": event.get("sample_end"),
                    "emitted_monotonic_ns": event.get("emitted_monotonic_ns"),
                }
            )
            # Full-state draft updates enter one serialized latest-wins mailbox.
            # The worker owns dynamic inference-proportional pacing; finals use
            # the existing durable queue and never enter this optional tier.
            if self._draft_translator is not None:
                direction = "ko-en" if lang == "ko" else "en-ko"
                self._fire_draft_mt(self._draft_uid, text, direction)
        except Exception:
            self._draft_asr_failures += 1

    def _fire_draft_mt(self, uid: int, text: str, direction: str):
        """Replace the optional draft-MT mailbox with the latest full state."""
        worker = self._draft_mt_worker
        if worker is None or self._draft_translator is None:
            return
        worker.submit(
            {
                "id": uid,
                "utterance_id": self._draft_utterance_id,
                "text": text,
                "direction": direction,
                "channel": getattr(self, "source", "mic"),
            }
        )

    def _run_draft_mt_request(self, request: dict):
        """Worker-thread body. Returns a message; the mailbox emits if fresh."""
        tr = self._draft_translator
        if tr is None:
            return None
        try:
            # R-16 (streaming translation, default off): translate the
            # GROWING prefix and commit only what is stable across consecutive
            # re-translations. It is volatile and never persisted, so it cannot
            # reproduce F-01 (an unvalidated preview becoming a saved final).
            # Any construction failure degrades to the plain one-shot draft.
            try:
                st = self._streaming_for(request["direction"])
            except Exception:
                st = None
            if st is None:
                translated = tr.translate_draft(request["text"], request["direction"])
                if not translated:
                    return None
                return {
                    "type": "draft_mt",
                    "id": request["id"],
                    "text": translated,
                    "engine": self._draft_mt_mode,
                    "channel": request["channel"],
                    "temporary": True,
                    "utterance_id": request["utterance_id"],
                    "generation": request["generation"],
                }
            update = st.push_source(request["text"])
            if update.error:
                self._draft_mt_failures += 1
                return None
            if update.display_text:
                return {
                    "type": "draft_mt",
                    "id": request["id"],
                    "text": update.display_text,
                    # Additive: the HUD may render the agreed prefix solid.
                    "committed_text": update.committed_text,
                    "draft_text": update.draft_text,
                    "engine": self._draft_mt_mode,
                    "channel": request["channel"],
                    "temporary": True,
                    "utterance_id": request["utterance_id"],
                    "generation": request["generation"],
                }
        except Exception:
            # MT-path failure: counts toward draft_mt_failures per
            # docs/CONTRACTS.md (draft_asr_failures is caption-side only).
            self._draft_mt_failures += 1
        return None

    def _streaming_mt_lock_obj(self) -> threading.Lock:
        """Lazily create-and-cache self._streaming_mt_lock.

        Real construction always sets this in __init__. This exists ONLY for
        a Pipeline built via `Pipeline.__new__(Pipeline)` -- the established
        minimal-fixture pattern used by 23 call sites across sidecar/tests
        for methods that don't need the full constructor -- so that adding
        this lock cannot newly crash any of them. Not a meaningful race even
        on such a fixture: __init__ always wins this in the real product,
        and no existing bare-pipeline test drives concurrent threads through
        _streaming_for."""
        lock = getattr(self, "_streaming_mt_lock", None)
        if lock is None:
            lock = self._streaming_mt_lock = threading.Lock()
        return lock

    def _streaming_committed_map(self) -> dict:
        """Lazily create-and-cache self._streaming_committed_by_uid.

        Same rationale as `_streaming_mt_lock_obj` above -- see that field's
        docstring in __init__ for what it holds and why."""
        m = getattr(self, "_streaming_committed_by_uid", None)
        if m is None:
            m = self._streaming_committed_by_uid = {}
        return m

    def _streaming_for(self, direction: str):
        """The per-utterance streaming-MT state machine, or None when off.

        WP-M6 step 1 (2026-08-19): previously gated on `self._draft_translator`
        (only set when draft_mt_mode == "qwen-tiny"), which chained streaming
        behind the legacy draft-ASR tier for no reason the commit policy
        itself needs — `_draft_translator` was always just an alias for
        `self.translator` (see `_init_draft_translator`), never a distinct
        model. Startup context gates streaming by direction, and the translate_fn
        is `self.translator.translate_draft` directly: the existing fast,
        no-retry-ladder draft path of the ONE resident translator, called
        from whichever producer feeds push_source() (today: the ASR
        LocalAgreementCommitter's committed prefix via `_run_preview_translation`,
        and, if draft_mt_mode == "qwen-tiny" is ALSO set, the legacy Apple
        draft-caption path via `_run_draft_mt_request` — both share this one
        per-direction instance, which is safe: `push_source` only ever widens
        the commit on genuine cross-hypothesis agreement, so a second source
        text for the same utterance can make it commit less, never commit
        something false).

        Rebuilt on a direction change: the commit policy is direction-specific
        and deliberately asymmetric. Korean is verb-final, so a ko-en source's
        POLARITY arrives last while the English target carries it early — an
        agreed English prefix can therefore state the opposite of what the
        speaker is about to finish saying. en-ko has the inverse shape and is
        structurally safe. See sidecar/streaming_mt.py.
        """
        if direction not in get_startup_context().streaming_directions:
            return None
        try:
            import streaming_mt
        except Exception:
            return None
        # getattr, not a bare attribute read: this method (like every other
        # Pipeline method reading __init__-only state -- see the
        # `getattr(self.server, "resource_arbiter", None)` convention used
        # throughout this file) must survive a Pipeline built via
        # `Pipeline.__new__(Pipeline)`, the established minimal-fixture
        # pattern in sidecar/tests/*.py (23 call sites) that bypasses
        # __init__ entirely.
        with self._streaming_mt_lock_obj():
            if (
                getattr(self, "_streaming_mt", None) is None
                or getattr(self, "_streaming_mt_direction", None) != direction
            ):
                base = streaming_mt.policy_for(direction)
                policy = streaming_mt.CommitPolicy(
                    direction=base.direction,
                    agreement_k=base.agreement_k,
                    hold_back_words=base.hold_back_words,
                    exclude_last_closed_clause=base.exclude_last_closed_clause,
                    freeze_on_polarity_change=base.freeze_on_polarity_change,
                    # Require enough text and a closed clause before revising the draft.
                    min_growth_chars=12,
                    max_source_chars=base.max_source_chars,
                    require_new_closed_clause=True,
                )
                tr = self.translator
                self._streaming_mt = streaming_mt.StreamingTranslator(
                    lambda src, d: tr.translate_draft(src, d),
                    direction,
                    policy,
                    # WP-M6 step 3: the canonical validator-grade counter, so
                    # the commit policy's polarity-freeze guard and
                    # translate_validators' own negation detection agree on
                    # what a negation is (streaming_mt's built-in counter is
                    # deliberately coarse — see its module docstring).
                    negation_counter=canonical_negation_count,
                )
                self._streaming_mt_direction = direction
            return self._streaming_mt

    @staticmethod
    def _capture_span(
        capture_meta: dict | None, sample_count: int, fallback_start: int
    ) -> tuple[int, int]:
        if isinstance(capture_meta, dict):
            start = capture_meta.get("timeline_start_sample")
            if isinstance(start, int) and start >= 0:
                return start, start + sample_count
        return fallback_start, fallback_start + sample_count

    def persist_canonical_ticket(
        self,
        ticket: CanonicalAppendTicket,
        audio: np.ndarray | CanonicalPCM16,
    ) -> None:
        """Classify one production append through its preallocated ticket."""
        if type(ticket) is not CanonicalAppendTicket:
            raise TypeError("canonical append requires a preallocated ticket")
        if (
            ticket.state is not CanonicalAppendTicketState.NEW
            or ticket.disposition is not None
        ):
            raise ValueError("canonical append ticket was already classified")
        if not self.recording or not self._accepting_audio:
            ticket.state = CanonicalAppendTicketState.ROLLED_BACK
            ticket.disposition = CanonicalAppendDisposition.VERIFIED_NOT_COMMITTED
            return
        channel = self._span_capture_source()
        if not isinstance(self.recorder, DurableSessionRecorder):
            # A non-durable recorder cannot issue production transport
            # authority.  Lightweight embedders remain on the legacy combined
            # ingest path where ambiguity is fenced rather than retried.
            ticket.state = CanonicalAppendTicketState.ROLLED_BACK
            ticket.disposition = CanonicalAppendDisposition.VERIFIED_NOT_COMMITTED
            return
        self.recorder.append_audio_ticket(ticket, audio, channel=channel)

    def persist_canonical(self, audio: np.ndarray | CanonicalPCM16) -> bool:
        """Append one exact frame and return its canonical receipt.

        This is intentionally smaller than ``ingest``: protocol-v3 ACK
        authority ends at the recorder write/count postcondition. Tracing,
        draft helpers, DSP and ASR queues run only after this method succeeds
        and therefore cannot turn a post-write exception into an unacknowledged
        duplicate or delete later frames from the receive FIFO.
        """
        if not self.recording or not self._accepting_audio:
            return False
        channel = self._span_capture_source()
        before = None
        if isinstance(self.recorder, DurableSessionRecorder):
            try:
                before = int(self.recorder._sample_counts.get(channel, 0))
            except BaseException:
                # No recorder call happened, so this is an unambiguous
                # precommit failure and must not manufacture a receipt.
                return False
        receipt = self.recorder.add_audio(audio, channel=channel)
        if receipt is False or (
            isinstance(self.recorder, DurableSessionRecorder) and receipt is not True
        ):
            return False
        if before is not None:
            try:
                after = int(self.recorder._sample_counts.get(channel, 0))
                expected = before + len(audio)
                if after != expected:
                    marker = getattr(self.recorder, "mark_capture_fault", None)
                    if callable(marker):
                        marker(
                            f"{channel} committed receipt count read-back "
                            "was inconsistent; canonical append retained",
                            declared=False,
                        )
            except BaseException:
                # add_audio returned its committed receipt. A defensive
                # read-back, conversion, len(), or evidence writer cannot
                # revoke it and trigger a transport retry into duplicate PCM.
                pass
        return True

    def _after_canonical_persisted(
        self,
        audio: np.ndarray | CanonicalPCM16,
        *,
        include_draft: bool,
        capture_meta: dict | None = None,
    ) -> None:
        """Advance fallible processing after the committed append receipt."""
        provisional_consumed, provisional_events = self._consume_provisional_capture(
            audio,
            capture_meta,
            include_draft=include_draft,
        )
        # V6: detect a sleep/suspend gap. ingest() and _finalize() run on the same
        # event loop, so a plain flag needs no lock. On a gap we mark the in-flight
        # utterance to be DROPPED at the next finalize so the pre-sleep tail and the
        # post-wake burst are never decoded together into a phantom.
        _now = time.time()
        if _is_sleep_gap(_now, self._last_ingest_wall):
            self._sleep_gap_pending = True
            self._clear_asr_pre_roll()
            self._sleep_events += 1
            print(
                f"[stt] WARN {_now - self._last_ingest_wall:.0f}s ingest gap on "
                f"'{self.source}' (machine likely slept) — dropping stale utterance",
                flush=True,
            )
        self._last_ingest_wall = _now
        # V7: clipping monitor on the RAW chunk (before any AGC/enhance view).
        self._clip_samples += (
            audio.clipped_count(CLIP_THRESHOLD)
            if isinstance(audio, CanonicalPCM16)
            else _clipped_count(audio)
        )
        self._total_samples += len(audio)
        # B2 fixup (SONNET_FIXUP_PLAN_2026-07-08.md): BOTH channels record —
        # the earlier "only the primary writes" gate meant a genuine dual
        # session never saved the system (remote-participant) audio at all,
        # which is most of a real meeting, and starved diarization/training
        # clips of the audio they need. SessionRecorder now buffers each
        # channel separately (add_audio(audio, channel=...)) and only
        # switches stop()'s output to the per-channel mic.wav+system.wav
        # shape when BOTH channels actually populated — a single-stream
        # session (self.source=="mic" always, nothing else recording) keeps
        # writing into exactly the same one "mic" bucket as before, so its
        # output is byte-for-byte unchanged.
        # V22: tee the RAW chunk to the Apple draft-ASR helper (no-op unless
        # MALBIT_DRAFT_ASR=apple). Apple's transcriber does its own front-end;
        # feeding the raw (pre-enhance/pre-AGC) audio keeps it independent of the
        # Whisper path's conditioning. Never blocks — feed() is a pipe write.
        if (
            include_draft
            and self._draft_asr is not None
            and not provisional_consumed
        ):
            self._draft_asr.feed(audio, self._total_samples - len(audio))
        # Publish only after the exact frame has crossed durable receipt,
        # helper ACK, and this method's ASR-eligibility gate.  Events remain
        # volatile UI/MT drafts; authoritative transcript persistence still
        # happens exclusively in the final Whisper path.
        for provisional_event in provisional_events:
            self._publish_draft_event(provisional_event)

    def _record_raw(
        self, audio: np.ndarray | CanonicalPCM16, *, include_draft: bool
    ) -> bool:
        """Compatibility wrapper for non-protocol callers."""
        if not self.persist_canonical(audio):
            return False
        self._after_canonical_persisted(
            audio,
            include_draft=include_draft,
            capture_meta=None,
        )
        return True

    def _span_capture_source(self) -> str:
        """The capture source this pipeline's frames were identified by.

        `_route_frame` hands the SYSTEM connection to the primary ("mic")
        pipeline in online mode (no mic ever connects there), so the
        pipeline's own label is not always the source the capture helper
        derived its trace ID from.
        """
        return getattr(self, "_capture_channel_snapshot", None) or self.source

    def _span_frame_trace_id(self, capture_meta: dict | None):
        """Trace ID of one received protocol-v3 frame (None unless tracing).

        Derived from the SAME four identity fields the capture helper used
        (`session|source|stream_epoch|start_sample`), so the sidecar never
        mints an ID: either it can reconstruct the capture's, or the frame
        gets none and its span stays honestly open.
        """
        tracer = _SPAN_TRACER
        if tracer is None or not isinstance(capture_meta, dict):
            return None
        return tracer.trace_id(
            session_id=getattr(self, "_session_id_snapshot", None),
            source=self._span_capture_source(),
            stream_epoch=capture_meta.get("stream_epoch"),
            start_sample=capture_meta.get("start_sample"),
        )

    def record_only(
        self, audio: np.ndarray | CanonicalPCM16, capture_meta: dict | None = None
    ):
        """Durably record a frame excluded from ASR (for example echo).

        Later processed frames carry absolute protocol positions, so utterance
        spans remain aligned without advancing the ASR cursor ahead of queued
        audio that has not yet been consumed.
        """
        if not self.persist_canonical(audio):
            return False
        return self.process_persisted(
            audio, capture_meta=capture_meta, include_asr=False
        )

    def ingest(
        self, audio: np.ndarray | CanonicalPCM16, capture_meta: dict | None = None
    ):
        if not self.persist_canonical(audio):
            return False
        return self.process_persisted(
            audio, capture_meta=capture_meta, include_asr=True
        )

    def process_persisted(
        self,
        audio: np.ndarray | CanonicalPCM16,
        capture_meta: dict | None = None,
        *,
        include_asr: bool = True,
        echo_filtered_audio: np.ndarray | None = None,
        include_draft: bool = True,
    ) -> bool:
        """Run post-receipt processing without writing canonical PCM again."""
        if isinstance(capture_meta, dict):
            capture_meta = {**capture_meta, 'canonical_frame_count': len(audio),
                            'canonical_frame_flags': capture_meta.get('flags')}
        span_trace_id = None
        if _SPAN_TRACER is not None:
            span_trace_id = self._span_frame_trace_id(capture_meta)
            _SPAN_TRACER.stage(
                span_trace_id,
                "sidecar_frame_received",
                {
                    "channel": self.source,
                    "path": "ingest" if include_asr else "record_only",
                },
            )
        self._after_canonical_persisted(
            audio,
            include_draft=include_asr and include_draft,
            capture_meta=capture_meta,
        )
        if not include_asr:
            return True
        # Capture, transport, durable recording, and Apple drafts retain the
        # exact native int16 payload. Only the authoritative signal-processing
        # boundary requests the cached historical float representation.
        if isinstance(audio, CanonicalPCM16):
            audio = audio.float32
        # Own the native view before calling any pluggable processor.  The
        # bundled processors currently return new arrays, but the gate contract
        # must also survive a future/injected in-place processor.
        if echo_filtered_audio is not None:
            if len(echo_filtered_audio) != len(audio):
                raise ValueError("echo view must preserve canonical sample count")
            audio = np.asarray(echo_filtered_audio, dtype=np.float32).copy()
        gate_audio = np.asarray(audio, dtype=np.float32).copy()
        # Catalog item 51 MALBIT_DEREVERB: WPE dereverberation runs FIRST, on
        # the same native decode view, before denoising -- WPE's linear-
        # prediction filter is estimated from the signal's own statistics,
        # and a nonlinear denoiser run first would distort those statistics
        # before WPE ever sees them (see dereverb.py module docstring). The
        # Echo-cleaned gate_audio is captured BEFORE optional conditioning,
        # so dereverberation cannot alter VAD evidence.
        if self._dereverb is not None:
            audio = self._dereverb.process(audio)
        # V27/M-26 MALBIT_ENHANCE: denoise the Whisper decode view before AGC
        # (clean, THEN level). The echo-cleaned gate reference remains the
        # authority for VAD/final gates; recordings were already captured raw.
        if self._enhancer is not None:
            audio = self._enhancer.process(audio)
        # MALBIT_AGC: normalize the Whisper decode view only. It preserves
        # sample count, so the parallel raw gate view stays exactly aligned.
        if self._agc is not None:
            audio = self._agc.process(audio)
        if not getattr(self, "_raw_acoustic_gates", True):
            gate_audio = audio
        # Room again, so a run of shed audio has ended (only Windows notes one).
        if getattr(self, "_unheard_run", None) and len(self._backlog) < BACKLOG_MAX_FRAMES:
            self._queue_unheard_run()
        if self._backlog or self.audio_q.full():
            # Never drop live audio: park it behind the queue, in order.
            if self._backlog_has_room():
                self._backlog.append(
                    (audio, gate_audio, capture_meta, time.monotonic())
                )
                self._refill_audio_q_from_backlog()
                return True
            # R-8 (QA audit 2026-08-08 N-3): shed the NEWEST frame, not the
            # oldest.
            #
            # The old valve dropped the oldest queued frame ("latest wins").
            # That was written for a 320 ms queue, where "oldest" meant "40 ms
            # ago" — but it splices a HOLE into the middle of an utterance:
            # stt.utterance already holds audio up to time T, and the retained
            # queue then starts at T+gap, so the authoritative decode is handed
            # two non-adjacent stretches of speech as if they were one
            # sentence. Under the common stall (the previous utterance's
            # finalize) the deleted frames were the OPENING of the next
            # sentence, which is exactly the audio a Whisper decode can least
            # afford to lose. Refusing the newest frame instead keeps whatever
            # survives strictly contiguous: the buffer is truthful up to the
            # shed point and simply stops there.
            self._shed_newest(len(audio), capture_meta)
            return True
        try:
            lead_in = self._admit_startup_asr_lead_in(capture_meta, len(audio))
            if lead_in is not None and self.audio_q.empty() and self.audio_q.maxsize != 1:
                # Prime VAD on the saved speech as well as supplying ASR
                # context. Otherwise live onset detection trims the lead-in
                # out of its rolling window before admitting an utterance.
                lead_audio, lead_start = lead_in
                self.audio_q.put_nowait(lead_audio)
                self._audio_queue_times.append(time.monotonic())
                self._audio_frame_meta.append({"timeline_start_sample": lead_start})
                gate_views = getattr(self, "_audio_gate_views", None)
                if gate_views is None:
                    gate_views = self._audio_gate_views = collections.deque()
                gate_views.append(lead_audio)
            self.audio_q.put_nowait(audio)
            self._audio_queue_times.append(time.monotonic())
            self._audio_frame_meta.append(capture_meta)
            gate_views = getattr(self, "_audio_gate_views", None)
            if gate_views is None:
                gate_views = self._audio_gate_views = collections.deque()
            gate_views.append(gate_audio)
        except asyncio.QueueFull:
            # Same event as the full() branch above (a racing producer won the
            # slot); park it exactly like the full() branch does.
            if self._backlog_has_room():
                self._backlog.append(
                    (audio, gate_audio, capture_meta, time.monotonic())
                )
                return True
            self._shed_newest(len(audio), capture_meta)
            return True
        if _SPAN_TRACER is not None and span_trace_id is not None:
            # The authoritative bounded ASR queue really did ADMIT this frame
            # (a shed/overflowed frame never reaches here, so its span stays
            # open and the run is invalid rather than silently short).
            _SPAN_TRACER.stage(
                span_trace_id,
                "sidecar_audio_queue_admitted",
                {"channel": self.source, "queue_depth": self.audio_q.qsize()},
            )
        return True

    @property
    def _backlog(self) -> collections.deque:
        """Ordered overflow behind audio_q: (audio, gate_audio, meta, queued_at)."""
        backlog = self.__dict__.get("_backlog_frames")
        if backlog is None:
            backlog = self.__dict__["_backlog_frames"] = collections.deque()
        return backlog

    def _backlog_has_room(self) -> bool:
        """Park another frame unless the ceiling or free RAM says it cannot be held."""
        depth = len(self._backlog)
        if depth >= BACKLOG_MAX_FRAMES:
            return False
        if depth < BACKLOG_RAM_CHECK_MIN_DEPTH:
            return True
        now = time.monotonic()
        checked = self.__dict__.get("_backlog_ram_checked_t")
        if checked is None or now - checked >= BACKLOG_RAM_CHECK_EVERY_SEC:
            self.__dict__["_backlog_ram_checked_t"] = now
            try:
                from platform_os import available_memory_bytes

                free = available_memory_bytes()
            except Exception:
                free = None  # unmeasurable: keep holding audio
            self.__dict__["_backlog_ram_ok"] = (
                free is None or free >= BACKLOG_RAM_FLOOR_BYTES
            )
        return self.__dict__.get("_backlog_ram_ok", True)

    def _refill_audio_q_from_backlog(self) -> None:
        """Move parked frames into audio_q, oldest first, while it has room."""
        gate_views = getattr(self, "_audio_gate_views", None)
        if gate_views is None:
            gate_views = self._audio_gate_views = collections.deque()
        while self._backlog and not self.audio_q.full():
            audio, gate_audio, meta, queued_at = self._backlog[0]
            try:
                self.audio_q.put_nowait(audio)
            except asyncio.QueueFull:
                return
            self._backlog.popleft()
            self._audio_queue_times.append(queued_at)
            self._audio_frame_meta.append(meta)
            gate_views.append(gate_audio)

    async def _drain_audio_backlog(self) -> None:
        """Stop: let ASR catch up on parked audio before the final flush."""
        now = time.monotonic()
        deadline = now + STOP_BACKLOG_DRAIN_SEC
        pending, progressed_at = None, now
        try:
            while (self._backlog or not self.audio_q.empty()) and self.recording:
                now = time.monotonic()
                left = len(self._backlog) + self.audio_q.qsize()
                if pending is None or left < pending:
                    pending, progressed_at = left, now
                # A dead or wedged consumer must not hold Stop for the full bound.
                if now >= deadline or now - progressed_at > 10.0:
                    break
                await asyncio.sleep(0.02)
        except asyncio.CancelledError:
            # Stop's time limit cancelled the wait.
            if sys.platform == "win32":
                self._abandon_parked_audio()
            raise
        self._abandon_parked_audio()

    def _abandon_parked_audio(self) -> None:
        """Count parked audio live ASR will not get. Windows also queues it for re-decoding."""
        if sys.platform != "win32":
            # Anything still parked is genuinely unrecoverable for live ASR.
            while self._backlog:
                self._shed_frame(len(self._backlog.popleft()[0]))
            return
        lost = []
        while not self.audio_q.empty():  # refilled from the backlog, so parked audio too
            audio = self.audio_q.get_nowait()
            meta = self._audio_frame_meta.popleft() if self._audio_frame_meta else None
            lost.append((audio, meta))
        while self._backlog:
            audio, _gate, meta, _queued_at = self._backlog.popleft()
            lost.append((audio, meta))
        if lost:
            self._audio_queue_times.clear()
            getattr(self, "_audio_gate_views", collections.deque()).clear()
            for audio, meta in lost:
                self._note_unheard(meta, len(audio))
            self._shed_frame(sum(len(audio) for audio, _meta in lost))
        self._queue_unheard_run()

    def _shed_newest(self, samples: int, meta: dict | None) -> None:
        """Shed one arriving frame that no longer fits the queue or the backlog."""
        self._shed_frame(samples)
        self._note_unheard(meta, samples)
        run = getattr(self, "_unheard_run", None)
        # One range per 30 s of loss, so a crash cannot lose track of a long run.
        if run and run[1] - run[0] >= 30 * SAMPLE_RATE:
            self._queue_unheard_run()

    def _note_unheard(self, meta: dict | None, samples: int) -> None:
        """Windows: remember where audio ASR will not get sits in the saved recording."""
        start = meta.get("timeline_start_sample") if isinstance(meta, dict) else None
        if sys.platform != "win32":
            return
        if type(start) is not int or start < 0:
            self._shed_unplaced = True  # cannot be re-decoded, so the mark must stay
            return
        run = getattr(self, "_unheard_run", None) or (start, start + samples)
        self._unheard_run = (min(run[0], start), max(run[1], start + samples))

    def _queue_unheard_run(self) -> None:
        """Leave the noted range open, so the after-meeting replay decodes it."""
        run, self._unheard_run = getattr(self, "_unheard_run", None), None
        if run is None:
            return
        # Never claim audio a caption already owns: two owners of one range stop all recovery.
        start = max(run[0], self._consumed_samples, self._utt_timeline_end_sample)
        journal = getattr(self.server, "_journal_capture_recovery_ranges", None)
        recorder = self.recorder
        if start >= run[1]:
            return
        if not callable(journal) or recorder is None:
            self._shed_unplaced = True
            return
        channel = self._span_capture_source()
        self._shed_spans = getattr(self, "_shed_spans", []) + [[start, run[1]]]
        journal(
            {channel: run[1]},
            start_counts={channel: start},
            session_id=getattr(recorder, "session_id", None),
            recorder=recorder,
        )

    def _save_shed_ranges(self) -> None:
        """Windows: save where the shed audio sits, so a successful replay can lift the mark."""
        spans, self._shed_spans = getattr(self, "_shed_spans", []), []
        save = getattr(self.recorder, "record_shed_ranges", None)
        if spans and callable(save) and not getattr(self, "_shed_unplaced", False):
            try:
                save(self._span_capture_source(), spans)
            except Exception as e:
                print(f"[stt] shed ranges not saved; the meeting stays marked incomplete: {e}", flush=True)

    def _shed_frame(self, dropped_samples: int) -> None:
        """Account for one frame of live audio the authoritative ASR path could
        not accept (R-8, QA audit 2026-08-08 N-3).

        HONESTY CONTRACT. This shed happens in `ingest()`, BEFORE `vad.update()`
        and BEFORE `stt.add_audio()`. The shed samples therefore never reach the
        *authoritative final decode* — they are missing from the transcript,
        permanently, and no later repair puts them back. The previous fault
        string said only "canonical PCM retained", which is true (the recorder
        already captured the frame, one line earlier in ingest()) and reads as
        "nothing was lost". Both facts have to be stated, because they mean
        opposite things to a user: the AUDIO is on disk, the TRANSCRIPT is not
        complete, and the saved clip for the surrounding utterance will still
        claim full timeline coverage.
        """
        if dropped_samples <= 0:
            return
        dropped_ms = dropped_samples / SAMPLE_RATE * 1000
        # 2026-08-07: the shed audio still HAPPENED. Without this the fallback
        # timeline cursor (`_consumed_samples`, which only advances over frames
        # the pipeline actually consumed) silently rewinds the session clock by
        # the shed amount, and every later utterance is stamped that much too
        # early. Measured on a real 45-minute meeting: 19.2s of shed audio put
        # the transcript ~17s out of step with its own clips, so each saved clip
        # played speech from roughly two utterances earlier.
        #
        # R-8: held PENDING rather than folded in immediately. With
        # newest-frame shedding the lost audio is temporally AFTER everything
        # currently queued, so crediting it now would push the cursor past
        # frames that have not been consumed yet and stamp the next batch too
        # LATE. `_stt_loop` folds it in once that batch has been drained, which
        # is exactly where the shed audio really belongs in the timeline.
        self._pending_shed_samples += dropped_samples
        self._note_audio_shed(dropped_ms)
        first_loss = not self._transcript_incomplete
        self._transcript_incomplete = True
        now = time.monotonic()
        # R-8 / F-04: the durable fault write is 3 fsyncs + a tmp-rename per
        # call (session_recovery.mark_processing_fault). One per shed frame
        # means, at 25 frames/second/channel, a write storm that lengthens the
        # very stall that is causing the shedding. Journal the FIRST loss
        # immediately (it is the one that changes the session's meaning), then
        # at most one aggregate per rate-limit window.
        if first_loss or now - self._last_shed_fault_t >= SHED_FAULT_INTERVAL_SEC:
            self._last_shed_fault_t = now
            detail = (
                f"{self.source} authoritative ASR queue overflow dropped "
                f"{dropped_samples} samples ({dropped_ms:.0f}ms) BEFORE "
                f"transcription; this speech is MISSING from the "
                f"transcript (transcript incomplete, "
                f"{self._audio_dropped_ms:.0f}ms lost so far this "
                f"session) — canonical PCM retained on disk for recovery"
            )
            structured_marker = getattr(
                self.recorder, "mark_transcript_incomplete", None
            )
            marker = getattr(self.recorder, "mark_processing_fault", None)
            if callable(marker):
                try:
                    if first_loss and callable(structured_marker):
                        structured_marker(detail, channel=self.source)
                    else:
                        marker(detail)
                except Exception as e:
                    if DEBUG:
                        _dbg(f"[stt] shed fault journal skipped: {e}")
        if first_loss:
            # Session-level signal, not just a fault string buried in
            # session.json: the transcript for this session is now known to be
            # incomplete and every downstream count derived from it is a lower
            # bound.
            print(
                f"[stt] TRANSCRIPT INCOMPLETE: {self.source} audio was shed "
                f"before the authoritative decode; transcript text is missing",
                flush=True,
            )
            self._announce_transcript_incomplete()
        # C6 fixup (SONNET_FIXUP_PLAN_2026-07-08.md): sustained GPU overload
        # used to print one WARN line per dropped chunk — under real contention
        # that's dozens of lines/sec, drowning out everything else in the log.
        # The cumulative total (_audio_dropped_ms, surfaced via the "metrics"
        # broadcast) already tracks the real damage; the log line is only for a
        # human skimming the console, so once per ~5s per channel is plenty.
        if now - self._last_dropped_log_t >= 5.0:
            self._last_dropped_log_t = now
            print(
                f"[stt] WARN dropped {dropped_ms:.0f}ms of {self.source} "
                f"audio (queue overrun, {self._audio_dropped_ms:.0f}ms total, "
                f"NOT in the transcript)",
                flush=True,
            )

    def _announce_transcript_incomplete(self) -> None:
        """Broadcast the one-shot session-level "this transcript is missing
        real speech" signal (R-8). Best-effort and never raises: the shed path
        runs on the hot ingest call and must not be able to break capture."""
        loop = getattr(self.server, "loop", None)
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                # Called outside asyncio (unit tests, batch harness): the
                # console line above is the whole signal there.
                return
        message = {
            "type": "transcript_incomplete",
            "session_id": getattr(self.server, "session_id", None),
            "channel": self.source,
            "reason": "audio_queue_overflow",
            "detail": (
                "Live audio was shed before transcription, so this session's "
                "transcript is missing speech. The recorded audio is intact "
                "on disk."
            ),
        }
        try:
            if loop.is_running():
                asyncio.run_coroutine_threadsafe(self.server.broadcast(message), loop)
        except Exception as e:
            if DEBUG:
                _dbg(f"[stt] transcript_incomplete broadcast skipped: {e}")

    def _note_audio_shed(self, dropped_ms: float) -> None:
        """Record one audio-queue overrun: the cumulative total (unchanged
        behavior) plus a discrete count, plus burst detection (P2-4).

        A burst is SHED_BURST_THRESHOLD sheds within SHED_BURST_WINDOW_SEC.
        _shed_burst_seq increments once per burst (not once per frame inside
        it) and the window is cleared on trip, so a sustained overrun pulses
        repeatedly rather than firing continuously.
        """
        self._audio_dropped_ms += dropped_ms
        self._audio_shed_count += 1
        now = time.monotonic()
        self._shed_recent.append(now)
        while self._shed_recent and now - self._shed_recent[0] > SHED_BURST_WINDOW_SEC:
            self._shed_recent.popleft()
        if len(self._shed_recent) >= SHED_BURST_THRESHOLD:
            self._shed_burst_seq += 1
            self._shed_recent.clear()

    async def _stt_loop(self):
        while self.recording:
            self._refill_audio_q_from_backlog()
            try:
                chunk = await asyncio.wait_for(self.audio_q.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

            if self._flushing:
                # C1 fixup (SONNET_FIXUP_PLAN_2026-07-08.md): stop_and_flush
                # is mid-finalize on the same self.stt (self.recording stays
                # True during that whole window on purpose, so this loop and
                # _mt_loop stay alive to process the flush's own work) — a
                # chunk arriving here must be drained, NOT processed, or this
                # loop would call _finalize()/_commit_tick() concurrently
                # with stop_and_flush's own in-flight _finalize() call on
                # the SAME accumulator (double decode/reset, corrupted
                # buffer, duplicate thought-flush). The chunk is genuinely
                # discarded here — the session is ending, there's no future
                # utterance left to feed it into.
                continue

            try:
                queued_at = (
                    self._audio_queue_times.popleft()
                    if self._audio_queue_times
                    else time.monotonic()
                )
                chunk_queued = [queued_at]
                chunks = [chunk]
                gate_chunks = [
                    self._audio_gate_views.popleft()
                    if getattr(self, "_audio_gate_views", None)
                    else chunk
                ]
                frame_meta = [
                    self._audio_frame_meta.popleft() if self._audio_frame_meta else None
                ]
                while not self.audio_q.empty():
                    try:
                        chunks.append(self.audio_q.get_nowait())
                        gate_chunks.append(
                            self._audio_gate_views.popleft()
                            if getattr(self, "_audio_gate_views", None)
                            else chunks[-1]
                        )
                        chunk_queued.append(
                            self._audio_queue_times.popleft()
                            if self._audio_queue_times
                            else time.monotonic()
                        )
                        frame_meta.append(
                            self._audio_frame_meta.popleft()
                            if self._audio_frame_meta
                            else None
                        )
                    except asyncio.QueueEmpty:
                        break
                self._last_capture_meta = next(
                    (meta for meta in reversed(frame_meta) if meta is not None), None
                )
                self.metrics.record_audio_queue_age(
                    (time.monotonic() - queued_at) * 1000
                )

                spans = []
                # Shed audio is added back here and ONLY here. `_capture_span`
                # consults this cursor solely when a frame carries no protocol
                # timeline position of its own, so on protocol v3 -- where every
                # frame states where it belongs -- this term is never read and
                # this line cannot change a single timestamp. It exists for the
                # legacy/meta-less path, where the alternative is a clock that
                # rewinds itself every time the machine gets busy.
                fallback_cursor = self._consumed_samples + self._shed_samples
                for part, meta in zip(chunks, frame_meta):
                    span = self._capture_span(meta, len(part), fallback_cursor)
                    spans.append(span)
                    fallback_cursor = max(fallback_cursor, span[1])
                # VAD and ASR admission are intentionally per transport frame,
                # even though queue removal remains batched. Asking VAD once
                # about the concatenated backlog let seconds of leading silence
                # enter Whisper and consume MAX_UTTERANCE_SEC before speech.
                asr_parts = []
                part_arrival = []
                for queued_part, queued_gate_part, queued_meta, queued_span, queued_t in zip(
                    chunks, gate_chunks, frame_meta, spans, chunk_queued
                ):
                    # Browser/replay callers may enqueue a multi-second block;
                    # native helpers normally enqueue 40 ms. Normalize both to
                    # the same VAD cadence so a start+cap inside one large block
                    # cannot collapse into a ring containing only its tail.
                    for offset in range(0, len(queued_part), CAPTURE_FRAME_SAMPLES):
                        part = queued_part[offset : offset + CAPTURE_FRAME_SAMPLES]
                        gate_part = queued_gate_part[
                            offset : offset + CAPTURE_FRAME_SAMPLES
                        ]
                        meta = queued_meta
                        if offset and isinstance(queued_meta, dict):
                            meta = {
                                **queued_meta,
                                "flags": int(queued_meta.get("flags") or 0) & ~2,
                            }
                        asr_parts.append(
                            (
                                part,
                                gate_part,
                                meta,
                                (
                                    queued_span[0] + offset,
                                    queued_span[0] + offset + len(part),
                                ),
                            )
                        )
                        # When this frame's last sample reached the sidecar: a
                        # multi-frame block arrived whole, so earlier frames
                        # of it were spoken earlier than the block's arrival.
                        part_arrival.append(
                            queued_t
                            - (len(queued_part) - offset - len(part)) / SAMPLE_RATE
                        )

                for index, (part, gate_part, meta, span) in enumerate(asr_parts):
                    # A frame skipped after capture has no sender flag. Its
                    # absolute position still proves a break in the ASR input.
                    if isinstance(meta, dict) and (
                        int(meta.get("flags") or 0) & 2
                        or (
                            isinstance(meta.get("timeline_start_sample"), int)
                            and span[0] > self._consumed_samples
                        )
                    ):
                        if self.stt.utterance_sec > 0:
                            if self.stt.has_min_audio():
                                await self._finalize(
                                    cut_reason="discontinuity", eos_lag_ms=None
                                )
                                self._clear_asr_utterance_parts()
                            else:
                                self._discard_short_asr_chatter()
                        self._asr_active_samples = 0
                        self.vad.reset()
                        self._clear_asr_pre_roll()

                    was_in_speech = bool(self.vad.in_speech)
                    if not was_in_speech:
                        self._remember_asr_pre_roll(
                            part, span, meta, gate_audio=gate_part
                        )
                    if getattr(self.vad, "uses_adaptive_endpoint", False):
                        self.vad.set_endpoint_context(
                            self.stt.language or self.stt.primary_lang,
                            self.stt.committed_text,
                            self.stt.pending_text,
                        )
                    ev = self.vad.update(gate_part)
                    # Any cut decided on this frame is dated from its arrival,
                    # not from when this (possibly backed-up) loop reached it.
                    self._eos_arrival_mono = part_arrival[index]

                    if was_in_speech:
                        self._append_authoritative_asr_audio(
                            part, span, meta, gate_audio=gate_part
                        )
                        self._asr_active_samples = getattr(
                            self, "_asr_active_samples", 0
                        ) + len(part)
                    elif ev["speech_started"]:
                        # The current frame is already the newest ring entry.
                        # Admit the complete bounded onset context exactly once.
                        self._admit_asr_pre_roll()
                        self._asr_active_samples = getattr(
                            self, "_asr_active_samples", 0
                        ) + len(part)

                    self._consumed_samples = max(self._consumed_samples, span[1])
                    now = time.time()
                    active_samples = getattr(self, "_asr_active_samples", 0)
                    hard_cap_samples = MAX_UTTERANCE_SEC * SAMPLE_RATE
                    at_cap = active_samples >= hard_cap_samples
                    early_pause_ms = None
                    if self.vad.in_speech and ASR_SOFT_CAP_START_SAMPLES <= active_samples and not at_cap:
                        quiet_pause = getattr(self.vad, "confirmed_quiet_pause_ms", None)
                        if callable(quiet_pause):
                            # Give a stronger earlier pause priority if it will
                            # still be in the hard cap's lookback window.
                            remaining = int(hard_cap_samples - active_samples)
                            early_pause_ms = quiet_pause(
                                gate_part, ASR_SOFT_SPLIT_LOOKBACK_SAMPLES - remaining,
                            )
                    if (ev["speech_ended"] or early_pause_ms is not None) and self.stt.has_min_audio():
                        early_cut = not ev["speech_ended"]
                        await self._finalize(
                            cut_reason="cap_silence" if early_cut else "vad_silence",
                            eos_lag_ms=early_pause_ms if early_cut else ev.get("eos_lag_ms", 0.0),
                        )
                        self._asr_active_samples = 0
                        self._clear_asr_utterance_parts()
                        self._clear_asr_pre_roll()
                        if early_cut:
                            self.vad.reset()
                    elif at_cap and self.stt.has_min_audio():
                        await self._finalize_at_cap()
                        self._clear_asr_pre_roll()
                    elif (self.vad.in_speech and self.stt.has_min_audio()
                          and (choice := self._soft_split_choice(resumed=True)) is not None):
                        await self._finalize_at_cap(choice)
                        self._clear_asr_pre_roll()
                    elif ev["speech_ended"] and self.stt.utterance_sec > 0:
                        # VAD chatter must not remain attached to the next real
                        # turn merely because it missed Whisper's duration floor.
                        self._discard_short_asr_chatter()
                        self._clear_asr_pre_roll()
                    elif (
                        self.vad.in_speech
                        and self.stt.has_min_audio()
                        and (_ko_endpoint_ms := self._ko_sentence_endpoint_signal())
                        is not None
                    ):
                        # Item 59: an additional, opt-in early trigger -- only
                        # reachable when ev["speech_ended"] did NOT already
                        # fire this frame (self.vad.in_speech guards that),
                        # so this can never race or double-fire against the
                        # primary vad_silence cut above.
                        await self._finalize(
                            cut_reason="ko_sentence_endpoint",
                            eos_lag_ms=_ko_endpoint_ms,
                        )
                        self._asr_active_samples = 0
                        self._clear_asr_utterance_parts()
                        self._clear_asr_pre_roll()
                    elif (
                        (DRAFT_POLICY == "legacy" or DRAFT_POLICY == "alignatt")
                        and self.vad.in_speech
                        and self.stt.has_min_audio()
                        and (now - self._last_partial_t) >= PARTIAL_INTERVAL
                    ):
                        if not self._should_skip_partial(pending_batch=index + 1 < len(asr_parts)):
                            self._last_partial_t = now
                            await self._commit_tick(now)
                    if not self._flushing and not self.vad.in_speech:
                        thought = self.thoughts.pop_after_silence(ev.get("eos_lag_ms", 0.0))
                        if thought is not None:
                            await self._flush_silent_thought(thought)

                # R-8: this batch is the audio that was queued BEFORE the
                # newest-frame sheds; those shed frames come immediately after
                # it in real time, so credit them to the timeline now (never
                # earlier — see _shed_frame). Producers can only enqueue again
                # once this drain has freed room, so nothing that arrives later
                # can slip in ahead of them.
                if self._pending_shed_samples:
                    self._shed_samples += self._pending_shed_samples
                    self._pending_shed_samples = 0
            except vad_silero.SileroPolicyRefused:
                self.server.request_processing_policy_transition(self)
                return
            except Exception as e:
                # Self-healing: one bad chunk / decode / speaker hiccup must not
                # silently kill the whole STT loop (previously any exception that
                # escaped here ended live captioning until the next Start).
                print(f"[stt] loop error (recovered): {e}", flush=True)

    def _should_skip_partial(self, *, pending_batch: bool = False) -> bool:
        """U24 (meeting-upgrade-plan): True if this partial-decode tick should
        be skipped because a final MT call is in flight on the shared target
        (self._mt_target._mt_busy) and we haven't already skipped
        MAX_PARTIAL_SKIPS_WHILE_MT_BUSY in a row — bounds how stale the live
        hypothesis/preview can go during a long MT stream. Reading _mt_busy
        (a plain bool set/cleared from the MT worker's to_thread) is a soft
        scheduling hint, not a lock — a torn read only costs one extra/fewer
        skip, never correctness, so no synchronization is needed. Pulled out
        of _stt_loop as a pure(ish) method so the decision is unit-testable
        without driving the whole async loop. Captured audio always takes
        priority over drafts, even after the final-MT skip cap is reached."""
        if pending_batch or self._backlog or not self.audio_q.empty():
            self._partials_skipped += 1
            return True
        if (
            getattr(self._mt_target, "_mt_busy", False)
            and self._partial_skip_streak < MAX_PARTIAL_SKIPS_WHILE_MT_BUSY
        ):
            self._partial_skip_streak += 1
            self._partials_skipped += 1
            return True
        self._partial_skip_streak = 0
        return False

    def _locked_stt(self, fn, *args):
        """Run one decode under the immutable context captured by its caller.

        Direct/legacy callers that did not activate a context get this pipeline
        generation's current frozen pointer.  An already-activated older
        revision wins, which is exactly what a decode scheduled before an active
        context update needs.
        """
        decode_context = asr_hotword_bias.current_meeting_hotword_context()
        if decode_context is None:
            decode_context = getattr(self, "_meeting_hotword_context", None)
        session_id = (
            decode_context.session_id
            if decode_context is not None
            else getattr(self, "_session_id_snapshot", None)
        )
        bound_session = getattr(self, "_session_id_snapshot", None)
        if (
            decode_context is not None
            and bound_session is not None
            and decode_context.session_id != bound_session
        ):
            raise ValueError("decode context does not belong to pipeline session")
        with asr_hotword_bias.activate_meeting_hotword_context(decode_context):
            return self._locked_stt_bound(fn, *args, _session_id=session_id)

    def _locked_stt_bound(self, fn, *args, _session_id=None):
        """B4 fixup (SONNET_FIXUP_PLAN_2026-07-08.md): run an mlx-whisper
        decode call under server.stt_gpu_lock, serializing it against the
        OTHER channel's decodes on the same Metal GPU. Must be passed to
        asyncio.to_thread as the target (not called directly) so the lock is
        acquired ON THE WORKER THREAD — waiting for it there never blocks
        the event loop, it just makes that worker thread wait its turn.

        R0.004: the arbiter branch below also wraps the call in
        resource_arbiter.run_bounded() so a genuinely hung decode cannot hold
        the scheduler slot (and therefore starve every OTHER resource class —
        Ollama MT, speaker jobs, the other channel's ASR) forever. mlx-whisper
        exposes no mid-call cancel hook, so run_bounded can only bound how
        long the CALLER waits, not interrupt the underlying decode itself —
        stt_gpu_lock is therefore now acquired INSIDE the bounded closure
        (previously only the no-arbiter fallback below took it at all), so a
        subsequent decode call safely blocks on the real lock instead of ever
        running concurrently with an abandoned, still-running one.
        """
        arbiter = getattr(self.server, "resource_arbiter", None)
        if arbiter is None:
            with self.server.stt_gpu_lock:
                return fn(*args)
        timing_start = time.monotonic()
        timing = {}
        log_metric = getattr(getattr(self, "recorder", None), "log_metric", None)
        admission_seconds = 8.0
        job = ResourceJob(
            session_id=_session_id or "no-session",
            channel=self.source,
            kind="final_whisper_asr",
            priority=ResourcePriority.FINAL_ASR,
            deadline=time.monotonic() + admission_seconds,
            model_digest=get_startup_context().models.asr_digest,
        )

        def _gpu_locked_decode():
            timing["lock_requested"] = time.monotonic()
            with self.server.stt_gpu_lock:
                timing["decode_started"] = time.monotonic()
                with asr_phase_timings() as phases:
                    # Share only phase metadata while the physical call runs;
                    # a watchdog cannot wait for this worker's finally block.
                    timing["decode_phases"] = phases
                    try:
                        return fn(*args)
                    finally:
                        timing["decode_phases"] = phases.copy()
                        timing["decode_finished"] = time.monotonic()

        def _watchdog_bounded_decode():
            timing["admitted"] = time.monotonic()
            watchdog = STT_DECODE_WATCHDOG_SEC
            return run_bounded(
                _gpu_locked_decode,
                timeout_sec=watchdog,
                cancel_event=job.cancel_token.event,
                # R-15 (QA audit 2026-08-08 N-10): when the watchdog gives up,
                # the decode thread keeps running — and keeps stt_gpu_lock. The
                # arbiter used to clear its slot at that moment and admit an
                # Ollama MT call to share Metal with the still-live Whisper
                # decode, which is exactly the contention it exists to prevent.
                # Reserve the slot until the abandoned thread really finishes.
                on_abandoned=lambda done: arbiter.register_orphan(
                    done, kind="final_whisper_asr_abandoned"
                ),
            )

        # R0.003a: submit through the same start/cancel/terminal adapter MT
        # uses (run_arbitrated) instead of calling arbiter.run() directly.
        # No on_cancelled/on_deferred here — both still propagate to the
        # caller exactly as arbiter.run() itself would raise them (identical
        # to the pre-adapter behavior); _commit_tick and the final-decode
        # call site are where JobCancelled/JobDeferred get distinguished
        # from a genuine decode crash, mirroring where MT does the same.
        # OperationWatchdogTimeout IS a JobCancelled subclass (see
        # resource_arbiter.run_bounded), so a watchdog trip lands in exactly
        # those same handlers with no further plumbing needed here.
        completed = False
        try:
            result = run_arbitrated(arbiter, job, _watchdog_bounded_decode)
            completed = True
            return result
        finally:
            # stt_ms includes admission and lock waits; never label it model compute.
            # An abandoned worker may still be running, so unfinished phases stay null.
            stamps = timing.copy()
            if callable(log_metric):
                lock_requested = stamps.get("lock_requested")
                admitted = stamps.get("admitted")
                decode_started = stamps.get("decode_started")
                decode_finished = stamps.get("decode_finished")
                observed_phases = stamps.get("decode_phases", {}).copy()
                phases = observed_phases if decode_finished is not None else {}
                active = observed_phases.get("_active_phase") if decode_finished is None else None
                if not (isinstance(active, tuple) and len(active) == 2
                        and active[0] in {"language_id_ms", "transcribe_ms"}):
                    active = None
                row = {
                    "clock_domain": "process_monotonic",
                    "channel": self.source,
                    "completed": completed,
                    "active_phase": active[0] if active is not None else None,
                    "active_phase_elapsed_ms": (
                        max(0.0, (time.monotonic() - active[1]) * 1000)
                        if active is not None else None
                    ),
                    # Kinds of the jobs that were running when this decode was
                    # queued (content-free): what the scheduler wait was spent on.
                    "queued_behind": list(job.queued_behind),
                    "scheduler_wait_ms": ((admitted - timing_start) * 1000
                                          if admitted is not None else None),
                    "worker_dispatch_ms": ((lock_requested - admitted) * 1000
                                           if lock_requested is not None else None),
                    "gpu_lock_wait_ms": ((decode_started - lock_requested) * 1000
                                         if decode_started is not None else None),
                    "decoder_call_ms": ((decode_finished - decode_started) * 1000
                                        if decode_finished is not None else None),
                    "language_id_ms": phases.get("language_id_ms"),
                    "transcribe_ms": phases.get("transcribe_ms"),
                }
                try:
                    log_metric("[asr-timing] " + json.dumps(row, sort_keys=True))
                except Exception:
                    pass  # Diagnostic failure must not change decode delivery.

    def _reserve_partial_evidence(self) -> dict:
        """Identity for one slow partial decode over current audio coverage."""
        self._partial_decode_seq += 1
        return {
            "utterance_id": self._partial_evidence_generation,
            "decode_seq": self._partial_decode_seq,
            "audio_end_sample": int(
                max(self._utt_timeline_end_sample, self._consumed_samples)
            ),
        }

    def _accept_partial_evidence(self, evidence: dict) -> bool:
        """Reject old-session/utterance, out-of-order and replayed evidence."""
        if evidence.get("utterance_id") != self._partial_evidence_generation:
            return False
        # Only the latest scheduled decode may become a LocalAgreement
        # observation. This matters when cancellation cannot stop its worker.
        if evidence.get("decode_seq") != self._partial_decode_seq:
            return False
        seq = int(evidence.get("decode_seq", -1))
        audio_end = int(evidence.get("audio_end_sample", -1))
        last_seq, last_audio_end = self._partial_last_accepted
        if seq <= last_seq or audio_end <= last_audio_end:
            return False
        self._partial_last_accepted = (seq, audio_end)
        return True

    async def _commit_tick(self, now: float):
        """Advance the LocalAgreement committer one step: broadcast any newly
        stable committed delta (ADD-only), emit the still-unstable tail as a
        `hypothesis`, and enqueue incremental clause MT once confident."""
        evidence = self._reserve_partial_evidence()
        decode_partial = getattr(self.stt, "decode_partial", None)
        decode_context = getattr(self, "_meeting_hotword_context", None)
        try:
            with asr_hotword_bias.activate_meeting_hotword_context(decode_context):
                if callable(decode_partial):
                    decoded = await asyncio.to_thread(self._locked_stt, decode_partial)
                else:  # compatibility for narrow legacy test/embedding doubles
                    decoded = await asyncio.to_thread(
                        self._locked_stt, self.stt.commit_step
                    )
        except JobCancelled as e:
            # R0.003a: an incremental commit tick is disposable (the next
            # chunk will simply re-decode a slightly larger buffer), so a
            # scheduler cancellation is skipped quietly here rather than
            # falling into _stt_loop's generic "loop error (recovered)"
            # handler, which would log it indistinguishably from a real bug.
            if DEBUG:
                _dbg(f"[stt] commit tick cancelled by scheduler: {e}")
            return
        except JobDeferred as e:
            # Same "skip this tick" outcome as JobCancelled above — there is
            # no durable backlog for partial commits (unlike MT's
            # _queue_untranslated) because raw audio capture is already
            # durable independent of decode (audio/transcript separation
            # rule); the next tick re-decodes the same (plus new) audio.
            if DEBUG:
                _dbg(f"[stt] commit tick deferred by scheduler: {e}")
            return
        if callable(decode_partial) and decoded is None:
            return
        if not self._accept_partial_evidence(evidence):
            if DEBUG:
                _dbg(f"[stt] stale partial rejected: {evidence}")
            return
        if callable(decode_partial):
            delta, pending = self.stt.apply_partial(decoded)
        else:
            delta, pending = decoded
        # Sample the commit timestamp AFTER the committing decode so commit_lag
        # reflects the real audio-arrival -> committed-token latency instead of
        # understating it by the decode duration (optional metrics fix).
        commit_t = time.time()
        lang = self.stt.language or "en"

        if delta:
            await self._on_committed(delta, lang, now, commit_t, evidence)

        # The unstable tail keeps streaming as a hypothesis (same contract as
        # before; the committed prefix now arrives via "committed" messages).
        if pending and text_changed(self._last_emit, pending):
            self._last_emit = pending
            try:
                await self.server.broadcast(
                    {
                        "type": "hypothesis",
                        "text": pending,
                        "language": lang,
                        "timestamp": now,
                        **evidence,
                    }
                )
            except Exception as e:
                print(f"[stt] hypothesis broadcast skipped: {e}")

    async def _on_committed(
        self,
        delta: str,
        lang: str,
        now: float,
        commit_t: float,
        evidence: dict | None = None,
    ):
        # First committed token of the utterance: allocate the shared uid and
        # identify the speaker (best-effort; authoritatively re-stated by the
        # `confirmed` message at EOS).
        if self._utt_uid is None:
            self._utt_segment_id = self._next_vad_id()
            self._utt_first_commit_t = now
            if self._utt_capture_t:
                self.metrics.record_commit_lag((commit_t - self._utt_capture_t) * 1000)
            # Live preview label only: read the last confirmed speaker WITHOUT
            # running identify() here. The commit-time buffer is short/unreliable
            # and identify()'s state mutations (last_speaker / miss_streak) would
            # bias the authoritative EOS decision — a cause of the "1 speaker"
            # collapse. The `confirmed` message at EOS re-states the speaker.
            try:
                # U4 (meeting-upgrade-plan): the "mic channel IS the local
                # user" guarantee holds ONLY while a genuine dual capture
                # session is active (system audio arrives on its OWN separate
                # stream — physics, not a voice-print guess). In SINGLE-stream
                # sessions (presentation/online/single-device meeting — still
                # the common case), "mic" is the ONLY channel and can easily
                # contain multiple people talking into one microphone (e.g. an
                # in-room meeting), so it must keep going through the normal
                # CAM++ tracker exactly as before U4 existed. Checked
                # dynamically (not baked in at construction) since the SAME
                # long-lived primary pipeline object serves both dual and
                # non-dual sessions across repeated start/stop cycles.
                if self.source == "mic" and getattr(self.server, "_dual_active", False):
                    spk = {"speaker": MIC_SPEAKER_LABEL, "color": MIC_SPEAKER_COLOR}
                else:
                    spk = self.speaker_tracker.peek_last()
                self._utt_speaker = spk["speaker"]
                self._utt_speaker_color = spk["color"]
            except Exception as e:
                print(f"[stt] speaker peek (commit) skipped: {e}")
                self._utt_speaker = DEFAULT_SPEAKER
                self._utt_speaker_color = DEFAULT_SPEAKER_COLOR
            direction = "ko-en" if lang == "ko" else "en-ko"
            thought = self.thoughts.ensure_active(
                lang,
                direction,
                self._utt_speaker or DEFAULT_SPEAKER,
                self._utt_speaker_color or DEFAULT_SPEAKER_COLOR,
                now,
            )
            self._utt_uid = thought["id"]

        # Direction is best-effort here and only used once the buffer is
        # confident; the EOS reconcile remains authoritative (FIX 7).
        direction = "ko-en" if lang == "ko" else "en-ko"
        self._utt_direction = direction
        full_text = self.stt.committed_text
        display_text = full_text
        if self.thoughts.active is not None and self.thoughts.active.get("text"):
            display_text = _join_fragments(
                str(self.thoughts.active.get("text", "")), full_text
            )

        try:
            await self.server.broadcast(
                {
                    "type": "committed",
                    "id": self._utt_uid,
                    "thought_id": self._utt_uid,
                    "text_delta": delta,
                    "full_text": display_text,
                    "language": lang,
                    "direction": direction,
                    "speaker": self._utt_speaker or DEFAULT_SPEAKER,
                    "speakerColor": self._utt_speaker_color or DEFAULT_SPEAKER_COLOR,
                    "thought_complete": False,
                    "timestamp": now,
                    **(evidence or {}),
                }
            )
        except Exception as e:
            print(f"[stt] committed broadcast skipped: {e}")

        # Low-latency incremental MT preview. Once the direction is settled
        # (MT_DEFER_SEC after the first commit) and a clause has closed,
        # translate the committed-so-far text so a DRAFT translation paints
        # BEFORE end-of-speech. Best-effort + latest-wins; a preview can NEVER
        # evict the authoritative EOS final (the FIX-2 queue keeps finals
        # un-evictable), and the `confirmed`/`translation` messages overwrite
        # the draft at EOS.
        #
        # R-10 CORRECTION (QA audit 2026-08-08 N-4). This comment used to
        # assert, in the present tense, that this is "the single biggest
        # EOS->first-word win" — while describing code that has not executed in
        # any shipped configuration. `_on_committed` is only reached from
        # `_commit_tick`, which only runs under MALBIT_DRAFT_POLICY=legacy, and
        # MT_PREVIEW_ENABLED is now False whenever that tier is inactive. It is
        # a hypothesis about a path that is off, not a description of the
        # product. The live pre-EOS text users actually see under the shipped
        # default comes from the Apple draft tier (draft_asr.py) instead.
        if (
            MT_PREVIEW_ENABLED  # V13: MALBIT_MT_PREVIEW=0 → finals-only MT (the
            # final still token-streams to the HUD; this only
            # removes the 1-3 extra pre-EOS preview MT calls
            # per utterance that dominated idle Ollama duty)
            and self._utt_direction is not None
            and self._utt_first_commit_t is not None
            and (now - self._utt_first_commit_t) >= MT_DEFER_SEC
            and self._clause_ready(full_text)
        ):
            self._enqueue_preview(full_text, self._utt_direction, now)

    def _clause_ready(self, full_text: str) -> bool:
        ct = full_text.rstrip()
        if not ct:
            return False
        if ct.endswith(SENTENCE_FINAL):
            return True
        return (len(full_text) - self._mt_sent_len) >= CLAUSE_MIN_CHARS

    def _enqueue_preview(self, full_text: str, direction: str, now: float):
        """Enqueue a low-latency incremental MT preview for the committed text.
        Latest-wins: a newer cumulative preview supersedes an older one — but it
        can NEVER evict a pending final job (FIX 2)."""
        job = {
            "id": self._utt_uid,
            "text": full_text,
            "direction": direction,
            "kind": "preview",
            "enq_t": now,
        }
        self._push_preview(job)
        self._mt_sent_len = len(full_text)

    async def _emit_thought_confirmed(
        self,
        thought: dict,
        timestamp: float,
        session_id: str | None = None,
        *,
        persist: bool = True,
        broadcast: bool = True,
    ):
        """`session_id`: D0.010 -- the caller's PRE-DECODE-AWAIT captured
        session id, when this thought is finishing a decode that could have
        spanned a Stop/Start (see `_finalize`'s `_pending_job_session`).
        Without one (e.g. `stop_and_flush`'s synchronous flush, no await in
        between capture and use) this derives it live, exactly as before --
        that call site has no race window to protect against."""
        resolved_session_id = (
            session_id
            if session_id is not None
            else getattr(self.server, "session_id", None)
        )
        trace_ids = thought.get("trace_ids") or None
        persisted = not persist
        if persist:
            try:
                persist_fn = getattr(self.recorder, "record_authoritative_asr", None)
                if not callable(persist_fn):
                    raise SessionPersistenceError(
                        "authoritative ASR recorder is unavailable"
                    )
                persist_fn(thought, session_id=resolved_session_id)
                persisted = True
                if _SPAN_TRACER is not None and trace_ids:
                    # This stage proves a successful authoritative write, not an
                    # attempted one. Emitting it before the recorder call made a
                    # failed store look committed in capture-to-render evidence.
                    _SPAN_TRACER.stage_all(
                        trace_ids,
                        "sidecar_asr_committed",
                        {"channel": self.source, "thought_id": thought.get("id")},
                    )
            except Exception as e:
                print(f"[stt] confirmed persistence skipped: {e}")
                try:
                    await self.server.broadcast(
                        error_message(
                            "final_result_persistence_failed",
                            session_id=resolved_session_id,
                        )
                    )
                except Exception:
                    pass
                return False
        if not broadcast:
            return persisted
        try:
            await self.server.broadcast(
                {
                    "type": "confirmed",
                    # D0.010: stamped explicitly so SidecarServer.broadcast()'s
                    # own "session_id" not in message fallback (which would use
                    # whatever is current NOW, not what this thought belongs to)
                    # never gets a chance to fire for this message.
                    "session_id": resolved_session_id,
                    **({"trace_ids": trace_ids} if trace_ids else {}),
                    "id": thought["id"],
                    "thought_id": thought["id"],
                    "utterance_ids": thought.get("utteranceIds", []),
                    "text": thought.get("text", ""),
                    "translation": "",
                    "language": thought.get("language", "en"),
                    "direction": thought.get("direction", "en-ko"),
                    "channel": thought.get("channel", self.source),
                    "audio_start": thought.get("audio_start"),
                    "audio_end": thought.get("audio_end"),
                    "boundary_start_sample": round(
                        float(thought.get("audio_start") or 0) * SAMPLE_RATE
                    ),
                    "boundary_end_sample": round(
                        float(thought.get("audio_end") or 0) * SAMPLE_RATE
                    ),
                    "speaker": thought.get("speaker", DEFAULT_SPEAKER),
                    "speakerColor": thought.get("speakerColor", DEFAULT_SPEAKER_COLOR),
                    # V18 (Meeting Plan V2): True unless the label came from a
                    # confident direct match (or the certain dual-mode mic="You"
                    # case). The HUD renders provisional labels dimmed/italic; the
                    # offline diarization pass (or a future registry match) is
                    # authoritative and corrects them via `speaker_update`.
                    "speaker_provisional": bool(
                        thought.get("speakerProvisional", True)
                    ),
                    # Authoritative live speaker count (distinct profiles the tracker
                    # has minted), so the HUD shows the real count instead of deriving
                    # it from unique committed-label strings (which lagged badly).
                    "speaker_count": len(
                        getattr(self.speaker_tracker, "profiles", {}) or {}
                    ),
                    "thought_complete": bool(thought.get("complete")),
                    # K4: the text stops before the word that closes its Korean
                    # clause. While true the row is provisional: its continuation
                    # re-sends `confirmed` for the SAME id with the joined text.
                    "incomplete_clause": _ko_clause_unfinished(
                        str(thought.get("text") or "")
                    ),
                    # K5: this row's own ASR confidence is clearly low (the
                    # decode's give-up lines, stt.is_unclear_asr), measured on
                    # the same last-fragment decode utterances.jsonl records.
                    "unclear": is_unclear_asr(
                        (thought.get("final_fragment_timing") or {}).get("avg_logprob"),
                        (thought.get("final_fragment_timing") or {}).get("no_speech_prob"),
                    ),
                    "timestamp": timestamp,
                }
            )
            return persisted
        except Exception as e:
            print(f"[stt] confirmed broadcast skipped: {e}")
            # Delivery failure does not rewrite storage truth. SidecarServer's
            # normal fan-out isolates individual clients; if a stand-in or a
            # future outer transport still raises here, callers must not be
            # told that an already-durable ASR event failed persistence.
            return persisted

    def _enqueue_thought_final(
        self,
        thought: dict,
        eos_t: float,
        stt_done: float,
        stt_ms: float,
        cut_reason: str = "cap",
        partial_skips: int | None = None,
        avg_logprob: float | None = None,
        no_speech_prob: float | None = None,
        session_id: str | None = None,
        speech_end_t: float | None = None,
        gate_ms: float | None = None,
        capture_clock: dict | None = None,
        first_text_t: float | None = None,
        _enqueue: bool = True,
    ):
        # D0.010: when the caller has a pre-decode-await captured session id
        # (see _finalize's _pending_job_session), that value wins outright.
        # Left unset (e.g. stop_and_flush's synchronous flush), _enqueue_final
        # below still derives it live via its own setdefault -- unchanged.
        # P0-1 (Jul 21 audit) backstop: whatever the caller/flush path was,
        # a thought with no real text must never become a translation job —
        # it wastes a model call, inflates queue-time metrics, and inserts a
        # bogus UI/recording row. ThoughtAccumulator.pop_active() is the
        # primary guard; this is defense-in-depth at the actual enqueue
        # point in case of a future/unaudited call site.
        if not str(thought.get("text", "")).strip():
            if DEBUG:
                _dbg(f"[thought] dropped empty final job (id={thought.get('id')})")
            return None
        job = {
            "id": thought["id"],
            "thought_id": thought["id"],
            "text": thought.get("text", ""),
            "language": thought.get("language", "en"),
            "direction": thought.get("direction", "en-ko"),
            "speaker": thought.get("speaker", DEFAULT_SPEAKER),
            "speakerColor": thought.get("speakerColor", DEFAULT_SPEAKER_COLOR),
            "speaker_provisional": bool(thought.get("speakerProvisional", True)),
            "channel": thought.get("channel", self.source),
            "kind": "final",
            "eos_t": eos_t,
            # 2026-08-06 audit (L-7): the honest end-of-speech instant — eos_t
            # minus the VAD hangover that had already elapsed before _finalize
            # ran. None when no VAD boundary produced the cut (stop-flush), in
            # which case speech_end_ms is written null rather than invented.
            "speech_end_t": speech_end_t,
            # Time between the post-hangover EOS event and authoritative ASR
            # dispatch. Kept separate from stt_ms so scheduler/journal gating
            # cannot hide inside model runtime.
            "gate_ms": gate_ms,
            # When the source text first reached the UI (early draft caption).
            "first_text_t": first_text_t,
            "stt_done": stt_done,
            "stt_ms": stt_ms,
            "audio_start": thought.get("audio_start") or 0.0,
            "audio_end": thought.get("audio_end") or 0.0,
            # V2 instrumentation (nullable, additive):
            "cut_reason": cut_reason,
            # 2026-08-07 (Phase 3): cut_reason says why the AUDIO was cut;
            # flush_reason says why the accumulator stopped merging and sent
            # this text to MT. Diagnosing the fragment problem needed both and
            # only the first was recorded — the second had to be read out of
            # MALBIT_DEBUG stdout, which ordinary sessions do not keep.
            "flush_reason": thought.get("flush_reason"),
            "partial_skips": partial_skips,
            # 2026-07-25 (idea 15/16): the STT decode's own confidence signals,
            # for confidence-gated resample scoring and room-profile sweeps.
            # When a thought merges multiple fragments (ThoughtAccumulator),
            # this is the LAST contributing fragment's decode — same
            # simplification cut_reason above already makes.
            "avg_logprob": avg_logprob,
            "no_speech_prob": no_speech_prob,
            "enq_t": time.time(),  # for mt_queue_ms at MT-worker pickup
            # P2-4: snapshotted HERE, before MT ever runs, not re-read later in
            # _run_final_translation -- draft ASR keeps running independently
            # on its own thread while a final's MT is in flight, so a late
            # read risks diffing this utterance's final against the NEXT
            # utterance's draft.
            "draft_text_snapshot": self._draft_last_text,
        }
        lineage = thought.get("asr_lineage")
        lineage_digest = thought.get("asr_lineage_digest")
        if lineage is not None or lineage_digest is not None:
            if not asr_lineage.digest_matches(
                lineage,
                lineage_digest,
                source_text=str(job["text"]),
                direction=str(job["direction"]),
            ):
                raise SessionPersistenceError(
                    "thought ASR lineage does not match its authoritative source"
                )
            job["asr_lineage"] = lineage
            job["asr_lineage_digest"] = lineage_digest
        # CM.005: carry the contributing frames' trace IDs onto the MT job so
        # the final translation can close their capture->render spans.
        trace_ids = thought.get("trace_ids")
        if trace_ids:
            job["trace_ids"] = list(trace_ids)
        pending_refs = thought.get("pendingFinalJobs") or []
        if pending_refs:
            owners = []
            owned_text = ""
            for ref in pending_refs:
                if not isinstance(ref, dict) or not ref.get("job_id"):
                    raise SessionPersistenceError(
                        "thought pending-final owner is invalid"
                    )
                proof_text = ref.get("proof_text")
                text_sha256 = ref.get("text_sha256")
                if (
                    not isinstance(proof_text, str)
                    or not proof_text.strip()
                    or text_sha256
                    != hashlib.sha256(proof_text.encode("utf-8")).hexdigest()
                ):
                    raise SessionPersistenceError(
                        "thought pending-final proof content is invalid"
                    )
                owned_text = _join_fragments(owned_text, proof_text)
                owners.append(
                    {
                        "job_id": str(ref["job_id"]),
                        "session_id": str(ref.get("session_id") or ""),
                        "channel": str(ref.get("channel") or ""),
                        "audio_start_sample": int(ref.get("audio_start_sample")),
                        "audio_end_sample": int(ref.get("audio_end_sample")),
                        "text_sha256": text_sha256,
                        "audio_sha256": str(ref.get("audio_sha256") or ""),
                        "language": str(ref.get("language") or ""),
                        "direction": str(ref.get("direction") or ""),
                    }
                )
            if owned_text != str(job.get("text") or ""):
                raise SessionPersistenceError(
                    "authoritative thought text is not the canonical owner fold"
                )
            job["pending_final_job_ids"] = [owner["job_id"] for owner in owners]
            job["pending_final_proofs"] = owners
        # D0.010: set explicitly so _enqueue_final's own setdefault (which
        # derives session_id live from self.server) never gets a chance to
        # override a pre-captured value with whatever session is current NOW.
        if session_id is not None:
            job["session_id"] = session_id
        if capture_clock is not None:
            job['capture_clock'] = dict(capture_clock)
        if _enqueue:
            self._enqueue_final(job)
        return job

    async def _enqueue_thought_final_async(self, *args, **kwargs):
        """Keep fsync/lock waits off the loop; publish only on its owning loop.

        The worker retains the shared dual-lane ordering lock through the
        publication handshake. Cancellation cannot abandon its durable owner.
        """
        job = self._enqueue_thought_final(*args, **kwargs, _enqueue=False)
        if job is None:
            return None
        job.setdefault("session_id", getattr(self.server, "session_id", None))
        worker = asyncio.create_task(asyncio.to_thread(
            self._enqueue_final, job, _publication_loop=asyncio.get_running_loop()))
        cancelled = False
        while True:
            try:
                await asyncio.shield(worker)
                break
            except asyncio.CancelledError:
                cancelled = True
                if worker.done():
                    worker.result()
                    break
        if cancelled:
            raise asyncio.CancelledError
        return job

    async def _commit_thought_pending_owners_async(self, thought, admitted_job):
        # Keep journal lock/fsync waits off the loop. A cancelled finalize must
        # retain its transfer until the physical writer retires.
        owners = {"pendingFinalJobs": [
            dict(ref) for ref in thought.get("pendingFinalJobs") or ()
            if isinstance(ref, dict)
        ]}
        if not owners["pendingFinalJobs"] or not admitted_job:
            return
        admitted = dict(admitted_job) if admitted_job else None
        worker = asyncio.create_task(asyncio.to_thread(
            self._commit_thought_pending_owners, owners, admitted))
        cancelled = False
        while True:
            try:
                await asyncio.shield(worker)
                break
            except asyncio.CancelledError:
                cancelled = True
                if worker.done():
                    worker.result()
                    break
        if cancelled:
            raise asyncio.CancelledError

    async def _flush_silent_thought(self, thought):
        timing = thought["final_fragment_timing"]
        session_id = timing["session_id"]
        timestamp = timing["stt_done"]
        if not await self._emit_thought_confirmed(
            thought, timestamp, session_id=session_id, broadcast=False
        ):
            return
        admitted = await self._enqueue_thought_final_async(thought, **timing)
        await self._commit_thought_pending_owners_async(thought, admitted)
        await self._emit_thought_confirmed(
            thought, timestamp, session_id=session_id, persist=False
        )

    def _commit_thought_pending_owners(
        self, thought: dict, admitted_job: dict | None
    ) -> None:
        """Transfer each fragment owner only after its thought has durable MT."""
        if not admitted_job or not admitted_job.get("job_id"):
            return
        commit = getattr(self.server, "commit_pending_final_job", None)
        if not callable(commit):
            return
        for ref in thought.get("pendingFinalJobs") or ():
            if not isinstance(ref, dict) or not ref.get("job_id"):
                continue
            try:
                committed = commit(
                    session_id=ref.get("session_id"),
                    job_id=ref.get("job_id"),
                    channel=ref.get("channel"),
                    audio_start_sample=ref.get("audio_start_sample"),
                    audio_end_sample=ref.get("audio_end_sample"),
                    mt_job_id=admitted_job.get("job_id"),
                )
            except Exception as exc:
                if DEBUG:
                    _dbg(f"[stt] pending-final transfer skipped: {exc}")
                continue
            if committed:
                self._resolve_pending_final(ref.get("session_id"), ref.get("job_id"))

    def _queue_low_confidence_resample(
        self,
        *,
        thought: dict,
        audio: np.ndarray,
        language: str,
        avg_logprob: float | None,
        no_speech_prob: float | None,
        session_id: str | None,
        meeting_hotword_context=None,
    ) -> None:
        """M-53: queue one optional source-correction second opinion.

        This is deliberately latest-wins and only accepts already-flushed
        thoughts: an incomplete thought can still merge with a later fragment,
        so revising it independently would translate a source span that never
        became an authoritative line. The original final and its durable MT
        admission always exist before this optional job can be observed.
        """
        if not getattr(self, "_asr_resample_enabled", False):
            return
        if not is_low_confidence(avg_logprob, no_speech_prob):
            return
        text = str(thought.get("text", "")).strip()
        if not text or not bool(thought.get("complete")):
            return
        # ``audio`` is this finalize call's buffer. A semantic thought may
        # merge several VAD fragments, in which case replacing the whole
        # thought from only the newest fragment would delete earlier speech.
        # Resample only exact one-buffer/one-thought pairs.
        if len(thought.get("utteranceIds") or ()) != 1:
            return
        target = self._mt_target
        target._asr_resample_revision = {
            "kind": "asr_resample",
            "id": thought["id"],
            "text": text,
            "language": language,
            "direction": thought.get(
                "direction", "ko-en" if language == "ko" else "en-ko"
            ),
            "audio": np.asarray(audio, dtype=np.float32).copy(),
            # Dual capture owns one StreamingSTT per channel. The shared MT
            # worker must resample through the originating lane, not silently
            # run system audio through the mic lane's language/session state.
            "stt": self.stt,
            "avg_logprob": avg_logprob,
            "no_speech_prob": no_speech_prob,
            "session_id": session_id,
            "channel": thought.get("channel", self.source),
            "meeting_hotword_context": (
                meeting_hotword_context
                if meeting_hotword_context is not None
                else getattr(self, "_meeting_hotword_context", None)
            ),
        }
        target._mt_wake.set()

    def _update_provisional_tail(
        self,
        *,
        thought: dict,
        audio: np.ndarray,
        language: str,
        session_id: str | None,
        cut_reason: str,
        script_override: str | None,
        meeting_hotword_context=None,
    ) -> None:
        """WP-L3 (2026-08-17 plan 02, item 9b): the revisable 2-utterance
        tail -- the actual fix for "nothing is revisable". Independent of
        M-53 above (a different reason on the same seam): where M-53 asks
        "was THIS utterance itself low-confidence", this asks "does THIS
        utterance's own script evidence retroactively contradict an
        already-held earlier one".

        `script_override` is set (to the corrected "ko"/"en") only when
        stt.py's decode() Hangul-override / Latin-relabel just flipped THIS
        utterance's language -- i.e. acoustic/script evidence intrinsic to
        this decode, never text carry-over (C4: no prior text is ever fed
        back into a decoder here). That flip is evidence a recently held
        utterance's language decision may share the same fault, so the
        (reverse-chronological, most-recent-first) tail is checked for the
        first still-correctable entry emitted in the OTHER language and, if
        found, one forced re-decode is queued through the M-53 asr_resample
        seam (`_queue_tail_redecode`). At most one correction per trigger
        event -- the seam is a single latest-wins slot, so queuing a second
        would just discard the first before it could ever run.

        The held-entry scan runs BEFORE this utterance is appended below, so
        an utterance can never trigger a check against itself; entries are
        capped at MALBIT_REVISABLE_TAIL_N (deque maxlen) and each may be
        corrected at most MALBIT_TAIL_REDECODE_MAX times.
        """
        if not self._revisable_tail_enabled or language == "zh":
            return
        if script_override in ("ko", "en"):
            for entry in reversed(self._provisional_tail):
                if (
                    entry["channel"] == self.source
                    and entry["session_id"] == session_id
                    and entry["language"] != script_override
                    and entry["redecode_attempts"] < self._tail_redecode_max
                ):
                    entry["redecode_attempts"] += 1
                    self._queue_tail_redecode(entry, corrected_language=script_override)
                    break
        text = str(thought.get("text", "")).strip()
        if not text or not bool(thought.get("complete")):
            return
        # Same one-buffer/one-thought restriction as M-53 above, and for the
        # same reason: a still-merging thought's audio span isn't final yet.
        if len(thought.get("utteranceIds") or ()) != 1:
            return
        self._provisional_tail.append(
            {
                "id": thought["id"],
                "session_id": session_id,
                "channel": thought.get("channel", self.source),
                "audio": np.asarray(audio, dtype=np.float32).copy(),
                "text": text,
                "translation": thought.get("translation"),
                "language": language,
                "direction": thought.get(
                    "direction", "ko-en" if language == "ko" else "en-ko"
                ),
                "ts": time.time(),
                "cut_reason": cut_reason,
                "redecode_attempts": 0,
                "meeting_hotword_context": (
                    meeting_hotword_context
                    if meeting_hotword_context is not None
                    else getattr(self, "_meeting_hotword_context", None)
                ),
            }
        )

    def _queue_tail_redecode(self, entry: dict, *, corrected_language: str) -> None:
        """WP-L3: queue one forced-language re-decode for an already-held
        utterance through the EXISTING M-53 asr_resample single-slot seam --
        same OPTIONAL/strict-GPU-idle scheduling (`_revision_idle`, the
        `_next_mt_job` claim at the top of this file), same dispatch
        (`_run_translation_admitted`'s `kind == "asr_resample"` arm), same
        fail-closed persistence. Deliberately NOT a new job kind/scheduling
        slot (verified against `docs/plans/2026-08-17/02-language-recovery.md`
        WP-L3 design decision 1: "Transport = asr_revision, not revision.").
        `reason="language_correction"` is what lets `_run_asr_resample_
        revision` tell this apart from an ordinary low-confidence resample.
        """
        corrected_direction = "ko-en" if corrected_language == "ko" else "en-ko"
        target = self._mt_target
        target._asr_resample_revision = {
            "kind": "asr_resample",
            "reason": "language_correction",
            "id": entry["id"],
            # The OLD (held) text -> becomes "previous_text" on the eventual
            # asr_revision broadcast; "language"/"direction" here are the
            # TARGET of the forced re-decode, which is also what the
            # broadcast should report as the new authoritative pair (see
            # _run_asr_resample_revision).
            "text": entry["text"],
            "language": corrected_language,
            "direction": corrected_direction,
            "audio": entry["audio"],
            # Dual capture owns one StreamingSTT per channel; this job
            # always originates from and targets the SAME channel's lane
            # (the tail is per-channel), matching M-53's own "stt" field.
            "stt": self.stt,
            "avg_logprob": None,
            "no_speech_prob": None,
            "session_id": entry["session_id"],
            "channel": entry["channel"],
            "meeting_hotword_context": entry.get("meeting_hotword_context"),
        }
        target._mt_wake.set()

    def _maybe_queue_speaker_conditioned_resample(
        self,
        *,
        thought: dict,
        speaker: dict,
        audio,
        language: str,
        avg_logprob: float | None,
        no_speech_prob: float | None,
        session_id: str | None,
        channel: str,
        origin_stt=None,
        meeting_hotword_context=None,
    ) -> None:
        """WP-SC3 (2026-08-19 plan 16 section 5.6, item #52): third producer
        onto the EXISTING M-53 `_asr_resample_revision` single-slot seam (see
        `_queue_low_confidence_resample`/`_queue_tail_redecode` above) --
        `reason="speaker_conditioned"`. Called only from
        `_patch_authoritative_speaker`, on the detached post-EOS
        speaker-labeling worker (`_speaker_loop`), AFTER this utterance's
        original decode is already committed and AFTER speaker identity has
        just resolved for it.

        ALL FOUR conditions (plan section 5.4/5.6) must hold, each gated
        independently so any one absence alone is enough to keep this a
        no-op:
          1. The utterance's ORIGINAL decode was itself low-confidence
             (`is_low_confidence`, reused unchanged -- no new confidence
             check invented here).
          2. This utterance's speaker resolved NON-provisionally THIS time
             (a confident direct match -- speaker.py's `_identify_locked`,
             the `decision_sim >= assign_thr` branch; the sticky-band /
             crosstalk-assign / miss-mint paths are all still best-effort
             guesses this trigger must not act on).
          3. `MALBIT_SPEAKER_CONDITIONED_RESAMPLE=1` AND `MALBIT_SPEAKER_V2=1`
             -- BOTH checked explicitly. `MALBIT_SPEAKER_V2` stays off by
             default in production today; this is a genuine, intentional
             hard external dependency, never assumed from this flag alone.
          4. That speaker's WP-SC1 text buffer (`speaker.py`'s
             `get_recent_text()`) already holds >= SPEAKER_CONDITIONED_MIN_
             HISTORY prior confirmed utterances -- an unmeasured, provisional
             floor per the plan's own section 5.6 text; not tuned further
             here.

        Also requires -- matching the SAME single-buffer/single-thought
        restriction `_queue_low_confidence_resample` already enforces above,
        for the same reason -- that `thought` is a FLUSHED, single-fragment
        thought (`complete` True, exactly one `utteranceIds` entry): a still-
        merging thought's text/audio span isn't final yet, and its `id` may
        still change what it refers to.

        Queues onto the SAME slot the other two producers already share
        (section 1.1's existing precedent) -- no new slot, and deliberately
        NO priority ordering between the three producers competing for it
        (WP-SC5, explicitly not built here per the plan: "not built without
        real contention data"). Never raises; a failure here costs nothing
        but this one optional second opinion.
        """
        if not getattr(self, "_speaker_conditioned_resample_enabled", False):
            return
        if not SPEAKER_V2:
            return
        if not is_low_confidence(avg_logprob, no_speech_prob):
            return
        if bool(speaker.get("provisional", True)):
            return
        if not thought.get("complete"):
            return
        if len(thought.get("utteranceIds") or ()) != 1:
            return
        sid = speaker.get("speaker")
        if not sid:
            return
        text = str(thought.get("text", "")).strip()
        if not text or audio is None:
            return
        tracker = getattr(self, "speaker_tracker", None)
        get_recent = getattr(tracker, "get_recent_text", None)
        if not callable(get_recent):
            return
        try:
            history = get_recent(sid)
        except Exception:
            return
        if len(history) < SPEAKER_CONDITIONED_MIN_HISTORY:
            return
        target = self._mt_target
        target._asr_resample_revision = {
            "kind": "asr_resample",
            "reason": "speaker_conditioned",
            "id": thought["id"],
            "text": text,
            "language": language,
            "direction": thought.get(
                "direction", "ko-en" if language == "ko" else "en-ko"
            ),
            "audio": np.asarray(audio, dtype=np.float32).copy(),
            # Dual capture owns one StreamingSTT per channel; this must
            # resample through the ORIGINATING lane (captured at `_finalize`
            # time, before the post-EOS worker ever runs), not whichever
            # channel happens to own the shared post-EOS labeling worker --
            # same reasoning as M-53's own "stt" field above.
            "stt": origin_stt or self.stt,
            "avg_logprob": avg_logprob,
            "no_speech_prob": no_speech_prob,
            "session_id": session_id,
            "channel": channel,
            # WP-SC1 buffer contents: the term/context source for WP-SC2's
            # per-call hotword filter (see _run_asr_resample_revision's
            # "speaker_conditioned" branch).
            "speaker_terms": history,
            "meeting_hotword_context": (
                meeting_hotword_context
                if meeting_hotword_context is not None
                else getattr(self, "_meeting_hotword_context", None)
            ),
        }
        target._mt_wake.set()

    def _provisional_final_speaker(self) -> dict:
        """Return a no-model speaker label suitable for immediate MT admission."""
        if self.source == "mic" and getattr(self.server, "_dual_active", False):
            return {
                "speaker": MIC_SPEAKER_LABEL,
                "color": MIC_SPEAKER_COLOR,
                "confidence": 1.0,
                "is_new": False,
                "provisional": False,
            }
        speaker = self._utt_speaker
        color = self._utt_speaker_color
        if not speaker:
            try:
                prior = self.speaker_tracker.peek_last()
                speaker = prior.get("speaker")
                color = prior.get("color")
            except Exception:
                pass
        return {
            "speaker": speaker or DEFAULT_SPEAKER,
            "color": color or DEFAULT_SPEAKER_COLOR,
            "confidence": 0.0,
            "is_new": False,
            "provisional": True,
        }

    def _speaker_job_generation_is_current(
        self,
        session_id: str | None,
        meeting_hotword_context,
        tracker,
    ) -> bool:
        """Return whether an optional speaker result may mutate live state."""
        if session_id is None:
            return True  # narrow legacy/bare-Pipeline test compatibility
        if (
            getattr(self, "_session_id_snapshot", None) != session_id
            or getattr(self.server, "session_id", None) != session_id
        ):
            return False
        current_primary = self._mt_target if not self._is_primary else self
        server_primary = getattr(self.server, "pipeline", current_primary)
        if server_primary is not current_primary:
            return False
        # Same-session revision swaps are allowed: this already-scheduled job
        # owns its captured frozen object. Only a different session/generation
        # is stale.
        if (
            meeting_hotword_context is not None
            and meeting_hotword_context.session_id != session_id
        ):
            return False
        server_tracker = getattr(self.server, "speaker_tracker", tracker)
        return server_tracker is tracker

    def _identify_speaker_admitted(
        self,
        audio,
        language: str,
        channel: str | None = None,
        *,
        session_id: str | None = None,
        tracker=None,
    ) -> dict | None:
        """Run the CAM++ speaker-embedding inference (sherpa-onnx) under
        ResourceArbiter admission — RE_AUDIT_2026-07-27 finding A: this used
        to call self.speaker_tracker.identify directly, letting it contend
        unmanaged with Whisper/Ollama for CPU/GPU under thermal or memory
        pressure. Priority.OPTIONAL is the same disposable tier already used
        for preview/revision MT: this patch is a nice-to-have label
        correction, never required for the transcript/translation itself, so
        it is fine for it to be cancelled or deferred under load exactly like
        those jobs. Falls back to a direct call when no arbiter is wired up
        (bare-Pipeline unit tests).

        R-7 (QA audit 2026-08-08 N-2), two fixes:
          * `JobDeferred` was NOT caught here (contrast `_refine_speakers_admitted`
            and `_overlap_ratio_admitted`, which both catch it), so a missed
            admission deadline propagated to a catch-all that swallowed it
            unless MALBIT_DEBUG=1. Returning None instead makes "no label this
            time" an explicit, non-broadcasting outcome.
          * The deadline was the shared 2.0 s OPTIONAL budget, spent while the
            audio consumer was blocked behind it. This call now runs on the
            detached post-EOS labeling worker (`_speaker_loop`), so waiting
            longer costs nobody any audio — and the arbiter exempts
            `speaker_id`/`speaker_refine` from the battery/speech-active
            OPTIONAL gate that made this job permanently unsatisfiable on the
            product's primary power scenario (all 70 utterances of the
            measured E2E run fell back to "Speaker 1").
        """
        tracker = tracker or self.speaker_tracker
        session_id = session_id or getattr(self, "_session_id_snapshot", None)
        arbiter = getattr(self.server, "resource_arbiter", None)
        if arbiter is None:
            return tracker.identify(audio, language)
        job = ResourceJob(
            session_id=session_id or "no-session",
            channel=channel or self.source,
            kind="speaker_id",
            priority=ResourcePriority.OPTIONAL,
            deadline=time.monotonic()
            + 8.0,
            model_digest="speaker-campplus-local",
        )
        try:
            return arbiter.run(
                job, _cancel_aware(job, lambda: tracker.identify(audio, language))
            )
        except (JobDeferred, JobCancelled) as e:
            # Disposable by design: the row keeps its provisional label and the
            # next utterance tries again. Logged (not silently swallowed) so a
            # session where EVERY utterance lands here is diagnosable.
            print(f"[speaker] identity skipped by scheduler: {e}", flush=True)
            return None

    async def _patch_authoritative_speaker(
        self,
        *,
        thought: dict,
        jobs: list[dict],
        audio,
        language: str,
        session_id: str | None,
        channel: str | None = None,
        full_audio=None,
        avg_logprob: float | None = None,
        no_speech_prob: float | None = None,
        origin_stt=None,
        meeting_hotword_context=None,
    ) -> dict | None:
        """Run speaker embedding after MT admission and patch the exact row.

        `channel` (R-7) names the capture channel this utterance came from.
        The post-EOS labeling worker is owned by the PRIMARY pipeline and
        processes both channels' jobs serially — which is also what keeps the
        shared SpeakerTracker from being mutated by two channels at once — so
        the channel can no longer be inferred from `self.source`.

        `full_audio`/`avg_logprob`/`no_speech_prob`/`origin_stt` (WP-SC3,
        2026-08-19 plan 16, item #52) are additive and optional: the
        untruncated utterance audio, this decode's own confidence, and the
        originating channel's STT engine, needed only if
        `_maybe_queue_speaker_conditioned_resample` ends up firing below --
        `audio` above stays the short (<=3s) embedding-only clip
        `_identify_speaker_admitted` actually needs and must not be reused
        for a full re-decode.
        """
        channel = channel or self.source
        tracker = self.speaker_tracker
        speaker = await asyncio.to_thread(
            self._identify_speaker_admitted,
            audio,
            language,
            channel,
            session_id=session_id,
            tracker=tracker,
        )
        if speaker is None:
            # Deferred/cancelled: nothing was measured, so there is nothing to
            # patch and no update to broadcast. Broadcasting the unchanged
            # provisional label here would claim a speaker decision that never
            # happened.
            return None
        if not self._speaker_job_generation_is_current(
            session_id, meeting_hotword_context, tracker
        ):
            return None
        _log_speaker(speaker)
        thought["speaker"] = speaker["speaker"]
        thought["speakerColor"] = speaker["color"]
        thought["speakerProvisional"] = bool(speaker.get("provisional", False))
        for job in jobs:
            if job.get("id") == thought.get("id"):
                job["speaker"] = speaker["speaker"]
                job["speakerColor"] = speaker["color"]
                job["speaker_provisional"] = bool(speaker.get("provisional", False))

        message = {
            "type": "speaker_update",
            "session_id": session_id,
            "channel": channel,
            "updates": [
                {
                    "thought_id": thought["id"],
                    "channel": channel,
                    "speaker": speaker["speaker"],
                    "speakerColor": speaker["color"],
                }
            ],
            "speaker_count": len(getattr(tracker, "profiles", {}) or {}),
            "final": not bool(speaker.get("provisional", False)),
        }
        await self.server.broadcast(message)
        persist = getattr(self.recorder, "update_live_speaker", None)
        if callable(persist):
            persist(
                f"utt_{thought['id']}",
                speaker["speaker"],
                speaker["color"],
                channel=channel,
                session_id=session_id,
            )
        # WP-SC3 (item #52): a pure tail-call -- everything above (broadcast,
        # persisted label) has already happened unconditionally, exactly as
        # before this WP. This only ever ENQUEUES onto the M-53 seam; it
        # never blocks and never changes what this function returns.
        #
        # 2026-08-20 (red-team finding, confirmed real): this call MUST run
        # BEFORE this utterance's own text is added to the speaker's
        # recent_text buffer below, not after. get_recent_text() inside this
        # call is the "speaker_terms" used to hotword-bias THIS utterance's
        # OWN re-decode -- if its own (possibly low-confidence/garbled) text
        # were already in the buffer, the re-decode would be biased toward
        # reproducing its own original wording, defeating the point of an
        # independent second opinion, and the MIN_HISTORY floor could be
        # satisfied by prior utterances plus itself instead of genuinely
        # prior ones only.
        self._maybe_queue_speaker_conditioned_resample(
            thought=thought,
            speaker=speaker,
            audio=full_audio,
            language=language,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech_prob,
            session_id=session_id,
            channel=channel,
            origin_stt=origin_stt,
            meeting_hotword_context=meeting_hotword_context,
        )
        # 2026-08-20 (red-team finding on WP-SC1/SC3, item #52): the ONE
        # caller that actually populates the WP-SC1 buffer
        # `_maybe_queue_speaker_conditioned_resample`'s own condition 4
        # depends on -- confirmed missing end-to-end (speaker.py's
        # add_recent_text had zero real callers; the gate always saw an
        # empty history and the whole feature could never fire even with
        # both flags on). Unconditional/no-flag, matching cues.py's own
        # precedent (WP-1): cheap, bounded, in-memory-only, and inert until
        # a gated consumer reads it back -- see RECENT_TEXT_MAXLEN's own
        # comment in speaker.py. Only for a NON-provisional resolution: a
        # still-uncertain guess must never contaminate a real speaker's own
        # vocabulary history under the wrong id. Deliberately AFTER the call
        # above -- this utterance's own text must never be part of the
        # history used to bias its own re-decode (see the comment above).
        if not bool(speaker.get("provisional", True)):
            tracker_for_history = tracker
            add_recent_text = getattr(tracker_for_history, "add_recent_text", None)
            if callable(add_recent_text):
                utterance_text = str(thought.get("text", "") or "").strip()
                if utterance_text:
                    try:
                        add_recent_text(speaker["speaker"], utterance_text)
                    except Exception:
                        pass
        return speaker

    def _time_to_first_translation_evidence(
        self, *, observed_at: float | None = None
    ) -> dict | None:
        """Build the first-translation metric without consuming it.

        The caller snapshots this object into the same authoritative manifest
        transaction as the first delivered translation.  Only after that
        transaction succeeds may :meth:`_note_time_to_first_translation` mark
        the per-session slot consumed.  This split keeps a failed persistence
        attempt from making the next successfully committed row look like a
        later utterance with no cold-start evidence.
        """
        if getattr(self, "_first_translation_t", None) is not None:
            return None
        now = time.time() if observed_at is None else float(observed_at)
        if not math.isfinite(now):
            return None
        started = getattr(self, "_session_start_t", 0.0)
        session_ms = None
        if isinstance(started, (int, float)) and not isinstance(started, bool):
            started = float(started)
            if started > 0.0 and math.isfinite(started):
                session_ms = round(max(0.0, now - started) * 1000.0, 1)
        process_ms = round(max(0.0, now - PROCESS_START_T) * 1000.0, 1)
        warm_ms = getattr(self.server, "_mt_warm_ms", None)
        if (
            not isinstance(warm_ms, (int, float))
            or isinstance(warm_ms, bool)
            or not math.isfinite(float(warm_ms))
            or float(warm_ms) < 0.0
        ):
            warm_ms = None
        else:
            warm_ms = round(float(warm_ms), 1)
        return {
            "session_ms": session_ms,
            "process_ms": process_ms,
            "mt_warm_ms": warm_ms,
        }

    def _note_time_to_first_translation(
        self,
        evidence: dict | None = None,
        *,
        observed_at: float | None = None,
    ) -> None:
        """R-14 (QA audit 2026-08-08 N-9): record and log the first delivered
        translation of the session.

        `response_ms` measures ONE utterance's pipeline once everything is warm.
        Nothing measured what a user actually waits for: press Record, speak,
        and see the first translation — which on a cold start also pays the
        Ollama model load that `status:"ready"` used to be broadcast ahead of.
        Two clocks, both honest and neither derivable from the other:
          * session_ms — since this session started recording,
          * process_ms — since the sidecar process started, which is what a
            user who launches the app and immediately talks lives through.
        Best-effort; never raises on the MT worker thread.
        """
        # getattr throughout: several suites build a Pipeline via __new__ and
        # set only the fields under test, and a measurement must never be able
        # to break the translation it is measuring.
        if getattr(self, "_first_translation_t", None) is not None:
            return
        now = time.time() if observed_at is None else float(observed_at)
        if evidence is None:
            evidence = self._time_to_first_translation_evidence(observed_at=now)
        if evidence is None:
            return
        self._first_translation_t = now
        try:
            session_ms = evidence.get("session_ms")
            process_ms = evidence["process_ms"]
            warm_ms = evidence.get("mt_warm_ms")
            cold_start_result = (
                "PASS" if process_ms <= COLD_START_TTFT_TARGET_MS else "FAIL"
            )
            print(
                "[latency] time_to_first_translation "
                f"session={'n/a' if session_ms is None else f'{session_ms:.0f}ms'} "
                f"process={process_ms:.0f}ms "
                f"mt_warm={'n/a' if warm_ms is None else f'{warm_ms:.0f}ms'} "
                f"cold_start_target={COLD_START_TTFT_TARGET_MS}ms "
                f"cold_start_result={cold_start_result}",
                flush=True,
            )
            _dbg(
                "[latency] time_to_first_translation "
                f"session_ms={session_ms} process_ms={process_ms:.0f} "
                f"mt_warm_ms={warm_ms}"
            )
        except Exception:
            pass

    def _submit_overlap_check(self, fn) -> None:
        """Run one per-utterance crosstalk check on the shared, bounded overlap
        worker (R-15). Lazily created, single-threaded, daemon: the check is
        pure tagging, so losing a queued one at shutdown costs an
        `overlap_ratio` field and nothing else. Never raises."""
        try:
            executor = self._overlap_pool
            if executor is None:
                executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="overlap"
                )
                self._overlap_pool = executor
            executor.submit(fn)
        except Exception as e:
            print(f"[overlap] check not scheduled (non-fatal): {e}", flush=True)

    def _submit_speaker_job(self, job: dict) -> None:
        """Hand one utterance's post-EOS labeling work to the detached worker
        (R-7). Never blocks, never raises, never awaits — it is called from
        `_finalize`, which `_stt_loop` awaits, so anything slow here is audio
        loss.

        Routed to `self._mt_target` (the primary pipeline in dual mode) exactly
        like MT finals are, so BOTH channels' label work runs on one serial
        consumer against the one shared SpeakerTracker/SpeakerRefiner.
        """
        target = getattr(self, "_mt_target", None) or self
        queue = getattr(target, "_speaker_q", None)
        if queue is None:
            return
        try:
            queue.put_nowait(job)
        except asyncio.QueueFull:
            # Labels are disposable; audio is not. Drop the OLDEST pending
            # label job (its row keeps a provisional label and the refiner
            # will re-cluster it later anyway) rather than block ingest.
            try:
                queue.get_nowait()
                queue.task_done()
            except asyncio.QueueEmpty:
                pass
            target._speaker_jobs_dropped += 1
            try:
                queue.put_nowait(job)
            except asyncio.QueueFull:
                target._speaker_jobs_dropped += 1

    async def _speaker_loop(self):
        """Serial post-EOS speaker-labeling worker (R-7).

        Owned by the primary pipeline. Runs identity + refine for every
        finalized utterance of every channel, one at a time, entirely off the
        `_stt_loop` -> `_finalize` await chain, so no amount of arbiter
        admission waiting can stall audio consumption again.
        """
        while True:
            job = await self._speaker_q.get()
            try:
                await self._run_speaker_job(job)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                print(
                    f"[speaker] post-EOS labeling failed (non-fatal): {e}", flush=True
                )
            finally:
                self._speaker_q.task_done()

    async def _run_speaker_job(self, job: dict) -> None:
        """One utterance's identity patch + refiner feed. See `_speaker_loop`."""
        job_context = job.get("meeting_hotword_context")
        job_tracker = self.speaker_tracker
        if not self._speaker_job_generation_is_current(
            job.get("session_id"), job_context, job_tracker
        ):
            return
        speaker = None
        if job.get("needs_identity"):
            try:
                speaker = await self._patch_authoritative_speaker(
                    thought=job["thought"],
                    jobs=job["jobs"],
                    audio=job["audio"],
                    language=job["language"],
                    session_id=job["session_id"],
                    channel=job.get("channel"),
                    # WP-SC3 (item #52): additive, absent from every job this
                    # file itself doesn't build (e.g. test_audio_shedding's
                    # bare {"needs_identity": False, ...} job never reaches
                    # this call at all) -- job.get() defaults all four to
                    # None, matching _patch_authoritative_speaker's own
                    # defaults.
                    full_audio=job.get("full_audio"),
                    avg_logprob=job.get("avg_logprob"),
                    no_speech_prob=job.get("no_speech_prob"),
                    origin_stt=job.get("origin_stt"),
                    meeting_hotword_context=job.get("meeting_hotword_context"),
                )
            except Exception as e:
                print(f"[speaker] post-admission identity skipped: {e}", flush=True)

        if not self._speaker_job_generation_is_current(
            job.get("session_id"), job_context, job_tracker
        ):
            return

        # V19: feed this utterance's embedding to the incremental refiner and,
        # on cadence, re-cluster the session so far and broadcast corrections.
        # Keyed by the thought id (== confirmed/translation id), so the frontend
        # speaker_update join is exact. Only the primary owns a refiner; a
        # secondary channel routes its embeddings to the shared one via _mt_target.
        refiner = (
            self._mt_target._refiner if self._mt_target is not None else self._refiner
        )
        if refiner is None:
            return
        try:
            # R-15 (N-10): the embedding comes from the identify() RESULT for
            # THIS utterance, never from `speaker_tracker.last_embedding` read
            # after an await. That shared attribute is overwritten by whichever
            # channel identified most recently, so in dual mode the refiner was
            # being handed channel A's voice under channel B's thought id and
            # then broadcasting the wrong label for it. `identify()` now
            # returns the embedding it computed, under the tracker's own lock.
            emb = (speaker or {}).get("embedding")
            refiner.add(
                job.get("uid"),
                emb,
                job.get("voiced_sec", 0.0),
                job.get("audio_start_sec", 0.0),
                job.get("audio_end_sec", 0.0),
            )
            stt_done = job.get("stt_done", 0.0)
            if refiner.due(stt_done):
                # RE_AUDIT_2026-07-27 finding A: the AHC re-cluster (real CPU
                # work over every session embedding so far, via
                # cluster_refine.py) used to run inline, unmanaged, on THIS
                # event loop thread. asyncio.to_thread both moves it off the
                # event loop and lets _refine_speakers_admitted gate it through
                # the same ResourceArbiter tier as speaker_id above.
                changed = await asyncio.to_thread(
                    self._refine_speakers_admitted,
                    refiner,
                    stt_done,
                    session_id=job.get("session_id"),
                )
                if not self._speaker_job_generation_is_current(
                    job.get("session_id"), job_context, job_tracker
                ):
                    return
                if changed:
                    await self.server.broadcast(
                        {
                            "type": "speaker_update",
                            "updates": [
                                {
                                    "thought_id": uid,
                                    "speaker": lab,
                                    "speakerColor": _color_for_speaker_label(lab),
                                }
                                for uid, lab in changed.items()
                            ],
                            "speaker_count": refiner.speaker_count,
                            "final": False,
                        }
                    )
        except Exception as e:
            print(f"[speaker] refine skipped: {e}", flush=True)

    def _refine_speakers_admitted(
        self,
        refiner,
        stt_done: float,
        *,
        session_id: str | None = None,
    ) -> dict:
        """Run the incremental AHC re-cluster (SpeakerRefiner.refine ->
        cluster_refine.py) under ResourceArbiter admission — RE_AUDIT
        2026-07-27 finding A. Same disposable Priority.OPTIONAL tier as
        preview/revision MT and speaker_id: a deferred/cancelled refine
        simply tries again next cadence, so JobCancelled/JobDeferred are
        treated as "no changes yet" rather than propagated as errors. Falls
        back to a direct call when no arbiter is wired up."""
        arbiter = getattr(self.server, "resource_arbiter", None)
        if arbiter is None:
            return refiner.refine(stt_done)
        job = ResourceJob(
            session_id=(
                session_id
                or getattr(self, "_session_id_snapshot", None)
                or "no-session"
            ),
            channel=self.source,
            kind="speaker_refine",
            priority=ResourcePriority.OPTIONAL,
            # R-7: same budget as speaker_id — this runs on the detached
            # post-EOS labeling worker now, so a longer admission wait costs
            # no audio, and the arbiter no longer refuses the kind outright on
            # battery.
            deadline=time.monotonic()
            + 8.0,
            model_digest="speaker-refine-local",
        )
        try:
            # R0.003c: unlike speaker_id/overlap_detection, refine()'s repair
            # loop is pure Python/numpy with real iteration boundaries (see
            # cluster_refine.py), so it genuinely polls cancel_token mid-run
            # instead of only at admission time -- no _cancel_aware needed.
            return arbiter.run(
                job,
                lambda: refiner.refine(
                    stt_done, cancel_cb=job.cancel_token.is_cancelled
                ),
            )
        except (JobCancelled, JobDeferred):
            return {}

    def _overlap_ratio_admitted(self, clip, *, session_id: str | None, channel: str):
        """Run diarize.overlap_ratio (crosstalk detection) under
        ResourceArbiter admission — RE_AUDIT_2026-07-27 finding A. Called
        from _check_overlap's own dedicated per-utterance daemon thread
        (never the MT worker thread or the event loop), so blocking here on
        arbiter.run() is safe. Same disposable Priority.OPTIONAL tier as
        preview/revision MT, speaker_id and speaker_refine: a deferred/
        cancelled check just skips tagging this one utterance. Falls back to
        a direct call when no arbiter is wired up."""
        import diarize as _diar

        arbiter = getattr(self.server, "resource_arbiter", None)
        if arbiter is None:
            return _diar.overlap_ratio(clip)
        job = ResourceJob(
            session_id=session_id or "no-session",
            channel=channel,
            kind="overlap_detection",
            priority=ResourcePriority.OPTIONAL,
            deadline=time.monotonic()
            + 2.0,
            model_digest="overlap-local",
        )
        try:
            return arbiter.run(
                job, _cancel_aware(job, lambda: _diar.overlap_ratio(clip))
            )
        except (JobCancelled, JobDeferred):
            return None

    def _resolve_pending_final(self, session_id, job_id, reason=None) -> None:
        """Best-effort companion to journal_pending_final_job (RE_AUDIT
        finding 2): retire a pending-final journal entry once this decode's
        outcome (real text durably recorded, or nothing to replay) is known.
        Never raises — a failure here only risks a redundant re-decode on
        recovery, never lost work."""
        if not job_id:
            return
        # An exact-sample row is retired only by terminal proof; a bare done
        # marker leaves it open for Stop-time replay. A live decision that
        # carries its drop reason is recorded as that proof.
        drop = getattr(self.server, "record_pending_final_dropped", None)
        if reason and callable(drop):
            try:
                if drop(session_id, job_id, reason):
                    return
            except Exception as e:
                if DEBUG:
                    _dbg(f"[stt] pending-final drop proof skipped: {e}")
        resolve = getattr(self.server, "resolve_pending_final_job", None)
        if callable(resolve):
            try:
                resolve(session_id, job_id)
            except Exception as e:
                if DEBUG:
                    _dbg(f"[stt] pending-final resolve skipped: {e}")

    async def _finalize(
        self,
        cut_reason: str = "cap",
        eos_lag_ms: float | None = None,
        timeline_end_override_sample: int | None = None,
    ):
        """Serialize one generation's pending-final admission and commit.

        The lock spans journal-before-decode through terminal proof/retirement,
        not merely the raw model await.  A Stop-time flush therefore forms an
        exact writer barrier before the OPEN successor-complement is folded.
        """
        lock = getattr(self, "_finalize_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._finalize_lock = lock
        async with lock:
            try:
                return await self._finalize_owned(
                    cut_reason=cut_reason,
                    eos_lag_ms=eos_lag_ms,
                    timeline_end_override_sample=timeline_end_override_sample,
                )
            finally:
                # The early source caption is provisional: whatever the durable
                # chain decided (confirmed row sent, failed, cancelled), the
                # draft row must not outlive this finalize.
                await self._retract_early_caption()

    async def _broadcast_early_caption(
        self, text: str, lang: str, session_id, start_sample: int, end_sample: int
    ) -> float:
        """Send the decoded source text as a provisional ``draft_asr`` row.

        Uses the message kind the UI already renders as a reduced-opacity draft
        and replaces with the confirmed row, so no UI change is needed. The UI
        shows a draft only once two consecutive ``draft_asr`` messages agree
        (LocalAgreement-2); a final decode is its own agreement, so it is sent
        twice. Returns the wall time at which the text was handed to clients.
        """
        channel = self._span_capture_source()
        message = {
            "type": "draft_asr",
            "id": self._draft_uid,
            "text": text,
            "language": lang,
            "channel": channel,
            "session_id": session_id,
            "temporary": True,
            "volatile": False,
            "audio_start_sample": start_sample,
            "audio_end_sample": end_sample,
        }
        self._early_caption = {
            "id": self._draft_uid, "channel": channel, "session_id": session_id,
        }
        await self.server.broadcast(message)
        await self.server.broadcast(dict(message))
        return time.time()

    async def _retract_early_caption(self) -> None:
        early = getattr(self, "_early_caption", None)
        if not early:
            return
        self._early_caption = None
        try:
            await self.server.broadcast({"type": "draft_retract", **early})
        except Exception as exc:
            if DEBUG:
                _dbg(f"[stt] early caption retract skipped: {exc}")

    async def _finalize_owned(
        self,
        cut_reason: str = "cap",
        eos_lag_ms: float | None = None,
        timeline_end_override_sample: int | None = None,
        *,
        admitted_child_job_id: str | None = None,
        parent_timing: tuple[float, float] | None = None,
    ):
        """Flush the utterance: run the authoritative language=None reconcile
        decode and emit `confirmed` (+ the final `translation`). The uid is the
        one assigned at the first commit so committed/confirmed/translation all
        share it; if nothing was ever committed we allocate a fresh uid here so
        the batch path still works as a complete fallback.

        `eos_lag_ms` (2026-08-06 audit, L-7) is how much trailing silence the
        VAD had already waited out before it decided to call this — the offset
        between the speaker actually stopping and `eos_t` below. `None` means
        "no VAD boundary produced this cut" (the stop-flush path), and the
        honest number is then left null rather than guessed at."""
        # Every caller checks the duration before requesting a finalize, but
        # that check happens before this generation lock. A natural EOS final
        # can finish and reset the accumulator while a concurrent Stop waits
        # here; rechecking under the lock prevents Stop from decoding and
        # publishing that already-retired buffer a second time.
        if (
            not getattr(self.stt, "utterance", np.array([])).size
            or not self.stt.has_min_audio()
        ):
            return
        # CM.005: take the trace IDs of every frame that fed this utterance.
        # Taken FIRST so every early return below (sleep gap, audio gate,
        # empty decode) drops them: those frames genuinely never reached a
        # commit, and their spans must stay open rather than be back-dated
        # onto a later utterance.
        span_trace_ids: list[str] = self._utt_trace_ids
        self._utt_trace_ids = []
        # V6: a sleep/suspend gap was detected mid-utterance. Drop this buffer
        # (it spans the gap and is prone to the post-wake silence hallucination)
        # and reset cleanly rather than decoding it. The raw audio is already in
        # the recorder, so nothing is lost from recordings/.
        if self._sleep_gap_pending:
            self._sleep_gap_pending = False
            self.stt.reset()
            self._reset_utt_state()
            self._last_partial_t = time.time()
            if DEBUG:
                _dbg("[stt] dropped utterance across a sleep/suspend gap (V6)")
            return
        utt_audio = self.stt.utterance.copy()
        gate_parts = list(getattr(self, "_asr_gate_parts", ()))
        gate_audio = (
            np.concatenate(gate_parts).astype(np.float32, copy=False)
            if gate_parts
            else utt_audio
        )
        if len(gate_audio) != len(utt_audio):
            # A view mismatch would make the gate judge different timeline
            # coverage from the decoder.  Preserve correctness and observability
            # by reverting this utterance to the decode view, never by truncating.
            if DEBUG:
                _dbg(
                    "[stt] acoustic gate/decode view length mismatch; "
                    "using decode view for this utterance"
                )
            gate_audio = utt_audio
        # Immutable binding for diagnostic persistence across the decode await;
        # Stop/Start may rotate the server's active recorder while this final is
        # still running, but this event belongs to the recorder that captured it.
        _diagnostic_dir = getattr(self.recorder, "dir", None)
        eos_t = time.time()  # end-of-speech: user just paused
        # How long the frame that decided this cut waited before the pipeline
        # acted on it (a busy loop or the finalize lock, not VAD silence).
        _arrival_mono = getattr(self, "_eos_arrival_mono", None)
        self._eos_arrival_mono = None
        eos_backlog_ms = (
            max(0.0, (time.monotonic() - _arrival_mono) * 1000.0)
            if _arrival_mono is not None and eos_lag_ms is not None
            else 0.0
        )
        # 2026-08-06 audit (L-7): "just paused" is generous. This line runs only
        # AFTER the VAD's whole trailing-silence window has elapsed (EnergyVAD
        # end_ms=650, or MALBIT_EOS_HANGOVER_MS=400 on Silero), so `response_ms`
        # — which starts its clock at eos_t — under-reports what the user
        # perceives by that window. speech_end_t is when they really stopped.
        # Carried ALONGSIDE eos_t, never instead of it: silently redefining
        # response_ms would make every historical latency number in this repo
        # incomparable, and the eval discipline here depends on comparability.
        # The backlog term keeps a cut that waited behind a busy loop from
        # reading as prompt: speech_end_t = frame arrival minus the VAD window.
        speech_end_t = parent_timing[1] if parent_timing is not None else (
            eos_t - (max(0.0, float(eos_lag_ms)) + eos_backlog_ms) / 1000.0
            if eos_lag_ms is not None
            else None
        )
        # RE_AUDIT_2026-07-27 P1 finding 2: journal this utterance's pending
        # final job (session id, channel, utterance id, source audio span)
        # BEFORE the decode/translate work actually runs, so a crash (or a
        # cancelled _stt_task — see Pipeline.stop) leaves a resumable record
        # instead of silently discarding the in-flight utterance. Resolved
        # below once the ASR text has been durably recorded (or once we know
        # there is nothing to replay). Best-effort: never blocks/affects the
        # real finalize path.
        _pending_job_session = getattr(self, "_session_id_snapshot", None)
        # Capture before the first await. Active-session context updates swap the
        # pipeline pointer, but this utterance must finish under the exact
        # revision that owned it at its decode boundary.
        _decode_meeting_context = getattr(self, "_meeting_hotword_context", None)
        _pending_utt_id = (
            self._utt_uid or self._utt_segment_id or f"seg-{time.time_ns()}"
        )
        _pending_end_sample = (
            int(timeline_end_override_sample)
            if timeline_end_override_sample is not None
            else max(self._utt_timeline_end_sample, self._consumed_samples)
        )
        _pending_start_sample = min(
            self._utt_timeline_start_sample, _pending_end_sample
        )
        from capture_clock import capture_audio_end
        _capture_clock_end = capture_audio_end(
            [(span, metadata, context_only) for _audio, span, metadata, context_only
             in getattr(self, '_asr_utterance_parts', ())],
            _pending_end_sample,
        )
        # 2026-07-25 (idea 14, "speculative final MT" — step 1, measurement
        # only, no behavior change): capture what LocalAgreement had already
        # committed BEFORE the EOS reconcile decode runs, so we can measure
        # how often the reconcile agrees with it. If agreement is high, firing
        # MT on the committed text in parallel with this decode (instead of
        # serially after it) would remove stt_ms from the critical path on the
        # common case; if agreement is low, the reconcile's corrections
        # (language re-detection, hallucination filtering) are pulling their
        # weight too often for that trade to be safe. Sizes the win before
        # anyone builds the (architecturally riskier) parallel-fire mechanism.
        _pre_final_committed = getattr(self.stt, "committed_text", "")
        primary_stt = self.stt
        snapshot_final = getattr(primary_stt, "snapshot_final_decode", None)
        final_stt = (
            snapshot_final(utt_audio)
            if callable(snapshot_final)
            else primary_stt
        )

        def _gate_journal_decode():
            """Keep gate scans, pending-final fsync, and decode off the loop."""
            try:
                audio_gate = analyze_voiced_audio(
                    gate_audio, noise_floor_hint=getattr(self.vad, "noise", None)
                )
                # Silero is authoritative when available. Do the second
                # full-buffer scan on this worker too; otherwise it blocks the
                # other channel's websocket ingest during every finalize.
                if getattr(self, "_vad_mode", "silero") == "silero" and vad_silero.enabled():
                    silero_gate = vad_silero.get_gate()
                    if silero_gate.available:
                        speech_sec = silero_gate.speech_seconds(gate_audio)
                        if speech_sec is not None:
                            accepted = speech_sec >= silero_gate.min_speech_sec
                            audio_gate = {
                                **audio_gate,
                                "accepted": accepted,
                                "reason": ("accepted" if accepted else "silero_no_speech"),
                                "silero_speech_sec": round(speech_sec, 2),
                            }
                # WP-V1 (plan 03, item 61a): rejection observability. Only on
                # the rejection path; vad_silero.rejection_evidence() is
                # internally fail-open (never raises), so this can only ever
                # add evidence, never turn a clean rejection into a
                # decode_exception via the except below.
                if not audio_gate.get("accepted", False):
                    audio_gate = {
                        **audio_gate,
                        "vad_evidence": vad_silero.rejection_evidence(gate_audio),
                    }
                _log_vad_gate(audio_gate)
            except Exception as exc:
                return None, None, time.time(), None, exc

            if not audio_gate.get("accepted", False):
                return audio_gate, None, None, None, None

            pending_job_id = admitted_child_job_id
            try:
                with self._pending_final_admission_lock:
                    if (
                        not self._pending_final_admission_open
                        or self._session_id_snapshot != _pending_job_session
                    ):
                        raise RuntimeError(
                            "pending-final admission is closed for this generation"
                        )
                    journal = getattr(self.server, "journal_pending_final_job", None)
                    if pending_job_id is None and callable(journal) and _pending_job_session is not None:
                        # The one write that lost live captions to a 50 ms lock wait.
                        with session_recovery.journal_lock_budget(
                                session_recovery.JOURNAL_LOCK_DECODE_SEC):
                            pending_job_id = journal(
                                session_id=_pending_job_session,
                                channel=self._span_capture_source(),
                                utterance_id=_pending_utt_id,
                                audio_start=_pending_start_sample / SAMPLE_RATE,
                                audio_end=_pending_end_sample / SAMPLE_RATE,
                                audio_start_sample=_pending_start_sample,
                                audio_end_sample=_pending_end_sample,
                            )
                    interval = getattr(self.server, "_capture_only_intervals", {}).get(
                        self._span_capture_source()
                    )
                    liability_required = bool(
                        interval is not None
                        and interval.get("session_id") == _pending_job_session
                        and interval.get("recorder") is self.recorder
                    )
                    if liability_required and not pending_job_id:
                        raise RuntimeError(
                            "pending-final ownership was not durably admitted"
                        )
            except Exception as exc:
                return audio_gate, None, time.time(), None, exc

            decode_started = time.time()
            decode_error = None
            decoded = None
            try:
                with ASR_FIRST_GATE.decode():
                    decoded = self._locked_stt(final_stt.decode, True, audio_gate)
            except Exception as exc:
                decode_error = exc
            return (audio_gate, pending_job_id, decode_started, decoded, decode_error)

        self._finalize_in_progress = True
        try:
            with asr_hotword_bias.activate_meeting_hotword_context(
                _decode_meeting_context
            ):
                (
                    audio_gate,
                    _pending_job_id,
                    decode_t0,
                    res,
                    decode_exception,
                ) = await asyncio.to_thread(_gate_journal_decode)
        finally:
            self._finalize_in_progress = False

        if (
            final_stt is not primary_stt
            and self.stt is primary_stt
            and decode_exception is None
            and res is not None
            and res.get("asr_decision") == "accepted"
        ):
            primary_stt.accept_final_decode_prior(final_stt)

        if audio_gate is not None and not audio_gate.get("accepted", False):
            # WP-V1 (plan 03, items 61a + 0i): thread the audio-timeline
            # offsets (already computed above, pre-gate) and the VAD
            # rejection evidence computed in _gate_journal_decode through to
            # the journal. `.get("vad_evidence")` degrades to {} if the
            # worker-thread computation never ran (defensive; it always
            # does on this path), so every .get(...) below is still safe.
            _vad_evidence = audio_gate.get("vad_evidence") or {}
            note_asr_final_diagnostic(
                self.metrics,
                directory=_diagnostic_dir,
                log_metric=getattr(self.recorder, "log_metric", None),
                channel=self.source,
                cut_reason=cut_reason,
                drop_reason=(f"audio_gate:{audio_gate.get('reason') or 'rejected'}"),
                utterance_ms=len(utt_audio) * 1000.0 / SAMPLE_RATE,
                audio_start_s=_pending_start_sample / SAMPLE_RATE,
                audio_end_s=_pending_end_sample / SAMPLE_RATE,
                silero_speech_sec=audio_gate.get("silero_speech_sec"),
                vad_speech_sec_t015=_vad_evidence.get("vad_speech_sec_t015"),
                vad_speech_sec_t005=_vad_evidence.get("vad_speech_sec_t005"),
                vad_threshold=vad_silero.silero_threshold(),
                dbfs=_vad_evidence.get("dbfs"),
                zero_ratio=_vad_evidence.get("zero_ratio"),
                peak=_vad_evidence.get("peak"),
            )
            if self._draft_asr is not None:
                self._draft_asr.finish_utterance()
                self._reset_draft_mt_utterance()
                self._draft_broadcast(
                    {
                        "type": "draft_retract",
                        "id": self._draft_uid,
                        "channel": self.source,
                    }
                )
            _dbg(
                f"[stt] GATED reason=audio_gate:{audio_gate.get('reason')} "
                "(decode skipped)"
            )
            self.stt.reset()
            self._last_emit = ""
            self._utt_capture_t = 0.0
            self._reset_utt_state()
            return

        if isinstance(decode_exception, JobCancelled):
            e = decode_exception
            # R0.003a: distinguish "the scheduler cancelled this authoritative
            # decode" (e.g. a purge of its session, per
            # resource_arbiter.cancel_session) from a genuine mlx-whisper
            # crash — same terminal-contract category MT already
            # distinguishes (main.py's _run_translation: except JobCancelled).
            # mlx-whisper's decode() has no mid-call cancel hook, so the
            # underlying transcribe call already ran to completion; this is
            # purely about not mislabeling an expected scheduler outcome as
            # "crashed" in logs/metrics. Falls back to the same empty-text
            # shape decode_error already produces (raw audio capture is
            # durable independent of decode, per the audio/transcript
            # separation rule, so nothing is lost by skipping this decode).
            print(f"[stt] final decode cancelled by scheduler: {e}", flush=True)
            res = _stt_decode_scheduler_fallback("cancelled", self.stt.language)
        elif isinstance(decode_exception, JobDeferred):
            e = decode_exception
            # Same distinction for a missed admission deadline / critical
            # defer. FINAL_ASR is the arbiter's top priority so this is rare
            # in practice, but it must not be conflated with a real crash.
            print(f"[stt] final decode deferred by scheduler: {e}", flush=True)
            res = _stt_decode_scheduler_fallback("deferred", self.stt.language)
        elif isinstance(decode_exception, session_lifecycle.SessionWorkBusy):
            e = decode_exception
            # Lifecycle metadata/locking trouble is retryable uncertainty, not
            # proof that this session was purged and not a model crash. Keep
            # the pending-final row unresolved below so recovery owns the
            # exact audio span once the lifecycle authority is readable again.
            print(f"[stt] final decode deferred by lifecycle fence: {e}", flush=True)
            res = _stt_decode_scheduler_fallback(
                "lifecycle_busy", self.stt.language
            )
        elif decode_exception is not None:
            e = decode_exception
            # decode() catches its own transcription errors; anything that still
            # escapes must not kill the STT loop. Treat it as a decode error.
            print(f"[stt] final decode crashed: {e}", flush=True)
            res = {
                "text": "",
                "language": self.stt.language or "en",
                "decode_error": True,
            }

        # Closing pending-final admission is the Stop generation's final
        # writer barrier. A native decode admitted before cancellation can
        # outlive the coroutine that awaited it; if the explicit CLOSE won
        # while it ran, its durable P row remains recovery authority but the
        # late result must not mutate ASR diagnostics, transcript/MT state, or
        # the UI after that boundary.
        with self._pending_final_admission_lock:
            generation_still_open = (
                self._pending_final_admission_open
                and self._session_id_snapshot == _pending_job_session
            )
        if not generation_still_open:
            marker = getattr(self.recorder, "mark_processing_fault", None)
            if callable(marker):
                marker(
                    "A final decode crossed the closed session generation; "
                    "its exact pending-final audio remains queued for recovery."
                )
            self.stt.reset()
            self._last_emit = ""
            self._utt_capture_t = 0.0
            self._reset_utt_state()
            return

        if not res.get("scheduler_outcome") or isinstance(decode_exception, OperationWatchdogTimeout):
            await self._note_final_decode(ok=not res.get("decode_error"))
        stt_done = time.time()
        stt_ms = (stt_done - decode_t0) * 1000
        text = res["text"]
        lang = res["language"] or "en"
        if lang == "ko" and text:
            # Settle misheard Korean industry terms once, here: the early caption,
            # HUD row, recorder/transcript and translation all read this `text`.
            # decoder_text (below) keeps the raw Whisper string for lineage.
            text = term_repair.repair(text)
        direction = {"ko": "ko-en", "zh": "zh-en"}.get(lang, "en-ko")
        decoder_text = res.get("decoder_text")
        if not isinstance(decoder_text, str):
            # Compatibility for test/backends returning the historical
            # {text, language} shape. Empty means "not captured", never a
            # fabricated claim that accepted text was the decoder string.
            decoder_text = ""
        asr_decision = res.get("asr_decision")
        if not isinstance(asr_decision, str) or not asr_decision:
            asr_decision = "legacy_result"
        if DEBUG:
            try:
                _a = "".join((_pre_final_committed or "").split())
                _b = "".join((text or "").split())
                _sim = (
                    1.0
                    if (_a == _b)
                    else (_char_similarity(_a, _b) if _a and _b else 0.0)
                )
                _dbg(
                    f"[speculative-mt-probe] committed_vs_final_similarity={_sim:.3f} "
                    f"committed={_pre_final_committed!r} final={text!r}"
                )
            except Exception:
                pass  # measurement-only; must never affect the real finalize path
        # Whisper's final decides the sticky locale for the *next* utterance.
        # Closing stdin asks SpeechAnalyzer to finalize, then the supervisor
        # preheats a fresh analyzer at the boundary without blocking capture.
        #
        # 2026-08-03 (known limitation, not fixed this pass): this is a
        # structural bilingual gap, not just a tuning knob. Every REAL
        # language turn-change (the common case in a KO<->EN meeting) is
        # predicted wrong for the whole next utterance -- the draft ASR
        # listens in yesterday's language, draft_script_matches() below
        # detects the contradiction and retracts, and the user sees no draft
        # (or brief garbage) at exactly the turn boundaries a translation HUD
        # exists for. The only fix that actually closes this gap is running
        # TWO concurrent Apple recognizers (ko-KR + en-US) per channel and
        # picking whichever one's result matches its own script -- deferred
        # because it needs: (a) live validation of the CPU/ANE/thermal cost
        # of two concurrent on-device recognizers on this hardware, which
        # batch.py's single-locale-per-process replay cannot exercise, and
        # (b) a merge policy for when both recognizers report simultaneously.
        # Do not attempt without a real meeting to validate against.
        self._draft_language = "ko" if lang == "ko" else "en"
        if self._draft_asr is not None:
            next_locale = "ko-KR" if self._draft_language == "ko" else "en-US"
            self._draft_asr.finish_utterance(next_locale)
            self._reset_draft_mt_utterance()
            # Awaited, not queued via the draft thread-hop: the early caption
            # below must land AFTER this retract or the retract would erase it.
            await self.server.broadcast(
                {"type": "draft_retract", "id": self._draft_uid, "channel": self.source}
            )
        _log_stt(res, lang)
        segment_id = self._utt_segment_id or self._next_vad_id()
        drop_reason = None
        if not text:
            drop_reason = res.get("drop_reason")
            if not drop_reason and res.get("scheduler_outcome"):
                drop_reason = f"scheduler_{res['scheduler_outcome']}"
            if not drop_reason:
                drop_reason = (
                    "decode_error" if res.get("decode_error") else "empty_final"
                )
        note_asr_final_diagnostic(
            self.metrics,
            directory=_diagnostic_dir,
            log_metric=getattr(self.recorder, "log_metric", None),
            channel=self._span_capture_source(),
            cut_reason=cut_reason,
            drop_reason=drop_reason,
            utterance_ms=len(utt_audio) * 1000.0 / SAMPLE_RATE,
            avg_logprob=res.get("avg_logprob"),
            no_speech_prob=res.get("no_speech_prob"),
            lid_evidence=res.get("lid_evidence"),
            third_language_gate=res.get("third_language_gate"),
            # WP-V1 (0i fix): same sample-derived offsets as the gate-drop
            # site above; the ladder/dBFS evidence is gate-path-only (this
            # path already has avg_logprob/no_speech_prob from the decode
            # itself). WP-V4: salvage-rate telemetry for this final.
            audio_start_s=_pending_start_sample / SAMPLE_RATE,
            audio_end_s=_pending_end_sample / SAMPLE_RATE,
            loop_collapsed=res.get("loop_collapsed"),
        )
        self.stt.reset()
        self._last_emit = ""
        self._utt_capture_t = 0.0
        if not text:
            # A successful empty/hallucination-filtered decode is a terminal
            # observation and may retire its exact pending-final row. A
            # failed, cancelled, deferred, or lifecycle-fenced decode is not:
            # its durable row is the only exact span authority recovery can
            # replay. Retiring every empty result here used to turn a
            # transient SessionWorkBusy (and any other decode failure) into
            # silent, permanent transcript loss.
            self._reset_utt_state()
            if res.get("decode_error"):
                marker = getattr(self.recorder, "mark_processing_fault", None)
                if callable(marker):
                    marker(
                        "Final ASR did not complete; its exact pending-final "
                        "audio remains queued for recovery."
                    )
            elif drop_reason == "third_language_probability":
                try:
                    recorded = await asyncio.to_thread(
                        self.server.record_pending_final_unsupported_language,
                        _pending_job_session,
                        _pending_job_id,
                        res.get("lid_evidence"),
                        res.get("third_language_gate"),
                    )
                except (OSError, ValueError, SessionPersistenceError):
                    print("[stt] unsupported speech audio remains queued for recovery", flush=True)
                else:
                    if recorded and not self._unsupported_language_notified:
                        self._unsupported_language_notified = True
                        await self.server.broadcast(error_message(
                            "speech_language_unsupported", session_id=_pending_job_session,
                        ))
            elif drop_reason in {
                "speech_language_uncertain", "speech_measurement_uncertain", "prompt_echo",
            }:
                cut = res.get("_mixed_language_cut_sample")
                if (
                    type(cut) is int and _pending_job_session and _pending_job_id
                    and admitted_child_job_id is None
                    and len(utt_audio) == _pending_end_sample - _pending_start_sample
                ):
                    split_admitted = False
                    try:
                        split_admitted = await asyncio.to_thread(
                            self.server.record_pending_final_unsupported_language,
                            _pending_job_session, _pending_job_id, None, None,
                            confirmed_cut=cut,
                        )
                    except (OSError, ValueError, SessionPersistenceError):
                        print("[stt] mixed-language span remains queued for review", flush=True)
                    if split_admitted:
                        try:
                            for index, (left, right) in enumerate(((0, cut), (cut, len(utt_audio)))):
                                if (
                                    not self._pending_final_admission_open
                                    or self._session_id_snapshot != _pending_job_session
                                ):
                                    break
                                self.stt.reset()
                                self.stt.add_audio(utt_audio[left:right])
                                self._asr_gate_parts = collections.deque([gate_audio[left:right]])
                                self._utt_timeline_start_sample = _pending_start_sample + left
                                self._utt_timeline_end_sample = _pending_start_sample + right
                                # The parent already holds the generation lock.
                                # The exact child journal rows own either retry.
                                await self._finalize_owned(
                                    cut_reason=cut_reason,
                                    timeline_end_override_sample=_pending_start_sample + right,
                                    admitted_child_job_id=f"{_pending_job_id}:part:{index}",
                                    # Only the trailing child shares the
                                    # parent's measured end of speech.
                                    parent_timing=(eos_t, speech_end_t)
                                    if index == 1 and speech_end_t is not None else None,
                                )
                                await self._retract_early_caption()
                        finally:
                            self.stt.reset()
                            self._clear_asr_utterance_parts()
                            self._utt_timeline_start_sample = _pending_end_sample
                            self._utt_timeline_end_sample = _pending_end_sample
                        return
                # Uncertain speech retains its pending row for an exact
                # audio retry during finalization.
                if _pending_job_session and not getattr(self, "_uncertain_language_notified", False):
                    self._uncertain_language_notified = True
                    await self.server.broadcast(error_message(
                        "speech_language_uncertain", session_id=_pending_job_session,
                    ))
            else:
                await asyncio.to_thread(
                    self._resolve_pending_final,
                    _pending_job_session, _pending_job_id, drop_reason,
                )
            return

        dedup = getattr(self.server, "_cross_channel_dedup", None)
        if (dedup is not None and getattr(self.server, "_dual_active", False)
                and get_config().aec_enabled):
            suppressed_echo = dedup.observe(
                self._span_capture_source(), text,
                _pending_start_sample / SAMPLE_RATE,
                session_id=_pending_job_session,
            )
            if suppressed_echo:
                # Canonical audio is already durable; retain the decision in
                # the local diagnostic trace but never admit duplicate text
                # into the live thought/MT/HUD path.
                log_metric = getattr(self.recorder, "log_metric", None)
                if callable(log_metric):
                    log_metric(suppression_trace(
                        self._span_capture_source(), _pending_start_sample,
                        _pending_end_sample, text,
                    ))
                await asyncio.to_thread(
                    self._resolve_pending_final,
                    _pending_job_session, _pending_job_id, "cross_channel_echo",
                )
                self._reset_utt_state()
                return

        # Caption first: the recognised text goes to the UI as a provisional
        # draft row now; the durable chain below (proof, ASR persist, MT
        # admission, owner commit) is unchanged and its confirmed row replaces
        # this one. A failed durable step retracts it (see `_finalize`).
        _first_text_t = await self._broadcast_early_caption(
            text, lang, _pending_job_session, _pending_start_sample, _pending_end_sample
        )
        # Where this utterance's time to first caption went (content-free):
        # VAD window, loop/lock backlog, gate+journal, decode incl. scheduler
        # wait (see [asr-timing] for its split), early-caption hand-off.
        log_metric = getattr(self.recorder, "log_metric", None)
        if callable(log_metric):
            try:
                log_metric("[latency-trace] " + json.dumps({
                    "channel": self.source,
                    "cut_reason": cut_reason,
                    "utterance_ms": round(len(utt_audio) * 1000.0 / SAMPLE_RATE),
                    "eos_lag_ms": None if eos_lag_ms is None else round(float(eos_lag_ms), 1),
                    "eos_backlog_ms": round(eos_backlog_ms, 1),
                    "gate_journal_ms": round((decode_t0 - eos_t) * 1000.0, 1),
                    "asr_ms": round(stt_ms, 1),
                    "first_text_ms": round((_first_text_t - stt_done) * 1000.0, 1),
                }, sort_keys=True))
            except Exception:
                pass  # Diagnostics never change caption delivery.

        # Persist one immutable, job-scoped ASR proof before semantic thought
        # aggregation. A ThoughtAccumulator may span several pending cores; its
        # UI-oriented wide span is not authority for any one fragment.
        record_pending_proof = getattr(
            self.server, "record_pending_final_asr_proof", None
        )
        pending_proof_durable = False
        pending_proof_snapshot = None
        if callable(record_pending_proof) and _pending_job_id:
            try:
                pending_proof_durable = bool(
                    record_pending_proof(
                        session_id=_pending_job_session,
                        job_id=_pending_job_id,
                        channel=self._span_capture_source(),
                        audio_start_sample=_pending_start_sample,
                        audio_end_sample=_pending_end_sample,
                        text=text,
                        language=lang,
                        direction=direction,
                        decoder_text=decoder_text,
                        decision=asr_decision,
                    )
                )
                if pending_proof_durable:
                    proof_snapshot = getattr(
                        self.server, "pending_final_asr_proof_snapshot", None
                    )
                    if callable(proof_snapshot):
                        pending_proof_snapshot = proof_snapshot(
                            session_id=_pending_job_session,
                            job_id=_pending_job_id,
                        )
                    pending_proof_durable = bool(pending_proof_snapshot)
            except Exception as exc:
                if DEBUG:
                    _dbg(f"[stt] pending-final ASR proof skipped: {exc}")

        if _pending_job_session and not pending_proof_durable:
            # A decoded fragment cannot enter the authoritative thought, MT,
            # transcript, or UI before its exact owner proof is durable. Keeping
            # it out (while leaving P unresolved) lets recovery produce it once;
            # adding it without a proof would mix unowned text into a later
            # multi-fragment MT job and then replay it a second time.
            marker = getattr(self.recorder, "mark_processing_fault", None)
            if callable(marker):
                marker(
                    "Authoritative ASR fragment proof was not durable; exact "
                    "audio remains queued for recovery."
                )
            self._reset_utt_state()
            return

        # M3.007: speaker embedding is not on the EOS→MT-admission critical
        # path. Paint the commit-time label as explicitly provisional, admit
        # authoritative text/MT below, then patch this exact
        # session/channel/thought once CAM++ finishes. Dual-mode mic remains
        # the certain "You" label and needs no embedding.
        speaker = self._provisional_final_speaker()
        needs_speaker_identity = bool(speaker.get("provisional", True))
        _spk_audio = (
            utt_audio[-3 * SAMPLE_RATE :]
            if len(utt_audio) > 3 * SAMPLE_RATE
            else utt_audio
        )
        # D0.010: reuse the value _pending_job_session already captured
        # BEFORE this decode's await, rather than re-deriving live here --
        # Stop/Start can rotate self.server.session_id during a slow decode
        # (mlx-whisper, 1-5+s under contention), and by this point that
        # rotation may already have happened.
        speaker_session_id = _pending_job_session
        self._reset_utt_state()

        # If an early partial mis-detected direction (e.g. English-leaning LID on
        # a Korean utterance), the active thought may hold the wrong direction
        # with no real text yet. Discard that empty stub so the authoritative
        # final direction starts clean instead of flushing a blank wrong-way row.
        active = self.thoughts.active
        if (
            active is not None
            and active.get("direction") != direction
            and not str(active.get("text", "")).strip()
        ):
            self.thoughts.reset()

        # Protocol timeline positions—not merely samples Whisper consumed—keep
        # this span aligned after queue shedding, echo exclusion or restart.
        audio_end_sample = (
            int(timeline_end_override_sample)
            if timeline_end_override_sample is not None
            else max(self._utt_timeline_end_sample, self._consumed_samples)
        )
        audio_start_sample = min(self._utt_timeline_start_sample, audio_end_sample)
        audio_end_sec = audio_end_sample / SAMPLE_RATE
        audio_start_sec = max(0.0, audio_start_sample / SAMPLE_RATE)
        self._utt_timeline_start_sample = audio_end_sample
        self._utt_timeline_end_sample = audio_end_sample
        flushed, current = self.thoughts.add_fragment(
            text,
            lang,
            direction,
            speaker["speaker"],
            speaker["color"],
            stt_done,
            uid=segment_id,
            audio_start=audio_start_sec,
            audio_end=audio_end_sec,
            provisional=speaker.get("provisional", True),
        )
        current["channel"] = self._span_capture_source()
        self._drop_extended_provisional([*flushed, current])
        current["audio_start_sample"] = audio_start_sample
        current["audio_end_sample"] = audio_end_sample
        current["pending_final_job_id"] = _pending_job_id
        current["pending_audio_start_sample"] = _pending_start_sample
        current["pending_audio_end_sample"] = _pending_end_sample
        if _pending_job_id and pending_proof_durable:
            current.setdefault("pendingFinalJobs", []).append(
                {
                    "job_id": _pending_job_id,
                    "session_id": _pending_job_session,
                    "channel": self._span_capture_source(),
                    "audio_start_sample": _pending_start_sample,
                    "audio_end_sample": _pending_end_sample,
                    "proof_text": pending_proof_snapshot["text"],
                    "text_sha256": pending_proof_snapshot["text_sha256"],
                    "audio_sha256": pending_proof_snapshot["audio_sha256"],
                    "language": pending_proof_snapshot["language"],
                    "direction": pending_proof_snapshot["direction"],
                }
            )
        # Keep exact decoder provenance out of the live websocket while
        # binding it to the cumulative accepted source in the durable ASR
        # event and deferred-MT job. One entry is retained per VAD/final
        # decode, so a semantic thought that merges fragments never destroys
        # the original model boundaries.
        try:
            prior_lineage = current.get("asr_lineage")
            lineage_fragments = []
            if prior_lineage is not None:
                lineage_fragments.extend(
                    asr_lineage.validate(prior_lineage)["fragments"]
                )
            lineage_fragments.append(
                asr_lineage.fragment(
                    pending_final_job_id=_pending_job_id,
                    fragment_id=segment_id,
                    decoder_text=decoder_text,
                    accepted_text=text,
                    decision=asr_decision,
                )
            )
            folded_text = ""
            for lineage_fragment in lineage_fragments:
                folded_text = _join_fragments(
                    folded_text, lineage_fragment["accepted_text"]
                )
            if folded_text != str(current.get("text") or ""):
                raise asr_lineage.ASRLineageError(
                    "ASR lineage fragment fold does not match the thought"
                )
            lineage = asr_lineage.build(
                fragments=lineage_fragments,
                asr_text=str(current.get("text") or ""),
                direction=direction,
            )
            current["asr_lineage"] = lineage
            current["asr_lineage_digest"] = asr_lineage.digest(
                lineage,
                source_text=str(current.get("text") or ""),
                direction=direction,
            )
        except asr_lineage.ASRLineageError as exc:
            # Provenance is important evidence, but it must never make a real
            # accepted utterance disappear. Mark the session degraded and omit
            # the partial lineage rather than asserting false model history.
            current.pop("asr_lineage", None)
            current.pop("asr_lineage_digest", None)
            marker = getattr(self.recorder, "mark_processing_fault", None)
            if callable(marker):
                marker(f"ASR lineage could not be committed: {exc}")
        if span_trace_ids:
            # The thought dict IS the accumulator's live object, so a thought
            # merged from several fragments carries every contributing frame.
            current.setdefault("trace_ids", []).extend(span_trace_ids)
        flushed_ids = {t.get("id") for t in flushed}
        _log_thought(flushed, current, flushed_ids)
        # V2: partial decodes skipped (GPU-contention backoff) during THIS
        # utterance — a proxy for how much MT contention starved the previews.
        partial_skips = self._partials_skipped - self._partials_skipped_at_last_final
        self._partials_skipped_at_last_final = self._partials_skipped
        current["final_fragment_timing"] = {
            "eos_t": parent_timing[0] if parent_timing is not None else eos_t,
            "stt_done": stt_done,
            "stt_ms": stt_ms,
            "cut_reason": cut_reason,
            "partial_skips": partial_skips,
            "avg_logprob": res.get("avg_logprob"),
            "no_speech_prob": res.get("no_speech_prob"),
            "session_id": _pending_job_session,
            "speech_end_t": speech_end_t,
            "first_text_t": _first_text_t,
            "gate_ms": round((decode_t0 - eos_t) * 1000, 1),
            "capture_clock": _capture_clock_end,
        }
        admitted_jobs = []
        authoritative_asr_committed = True
        persisted_flushed_ids = set()
        for thought in flushed:
            thought["channel"] = self._span_capture_source()
            thought["pending_final_job_id"] = _pending_job_id
            thought["pending_audio_start_sample"] = _pending_start_sample
            thought["pending_audio_end_sample"] = _pending_end_sample
            thought.setdefault(
                "audio_start_sample",
                max(
                    0,
                    int(round(float(thought.get("audio_start") or 0.0) * SAMPLE_RATE)),
                ),
            )
            thought.setdefault(
                "audio_end_sample",
                max(
                    int(thought["audio_start_sample"]),
                    int(round(float(thought.get("audio_end") or 0.0) * SAMPLE_RATE)),
                ),
            )
            # Persist authoritative ASR first, then admit durable MT before the
            # renderer is told a final exists. This removes local broadcast
            # latency from the EOS->MT critical path while preserving the
            # transcript-before-translation durability ordering.
            persisted = await self._emit_thought_confirmed(
                thought,
                stt_done,
                session_id=_pending_job_session,
                persist=True,
                broadcast=False,
            )
            authoritative_asr_committed = authoritative_asr_committed and bool(
                persisted
            )
            if not persisted:
                marker = getattr(self.recorder, "mark_processing_fault", None)
                if callable(marker):
                    try:
                        marker(
                            "A final ASR result could not be committed; its exact "
                            "pending-final audio remains queued for recovery."
                        )
                    except Exception as exc:
                        print(f"[stt] persistence fault marker skipped: {exc}")
                # No derived authority may cross this boundary. Do not stage
                # MT or show a confirmed row for text whose source event did
                # not make it to the authoritative session ledger.
                continue
            persisted_flushed_ids.add(thought.get("id"))
            # FIX 2: finals go through the never-evicted path so a concurrent
            # preview can never wipe this authoritative translation/metrics job.
            admitted = await self._enqueue_thought_final_async(
                thought,
                **thought.get("final_fragment_timing", current["final_fragment_timing"]),
            )
            if admitted is not None:
                admitted_jobs.append(admitted)
                await self._commit_thought_pending_owners_async(thought, admitted)
            await self._emit_thought_confirmed(
                thought,
                stt_done,
                session_id=_pending_job_session,
                persist=False,
                broadcast=True,
            )
        if current.get("id") not in flushed_ids:
            persisted = await self._emit_thought_confirmed(
                current,
                stt_done,
                session_id=_pending_job_session,
                persist=True,
                broadcast=False,
            )
            authoritative_asr_committed = authoritative_asr_committed and bool(
                persisted
            )
            if persisted:
                await self._emit_thought_confirmed(
                    current,
                    stt_done,
                    session_id=_pending_job_session,
                    persist=False,
                    broadcast=True,
                )
                self._start_provisional_thought_mt(current, _pending_job_session)
            else:
                marker = getattr(self.recorder, "mark_processing_fault", None)
                if callable(marker):
                    try:
                        marker(
                            "A final ASR result could not be committed; its exact "
                            "pending-final audio remains queued for recovery."
                        )
                    except Exception as exc:
                        print(f"[stt] persistence fault marker skipped: {exc}")
        elif current.get("id") in persisted_flushed_ids:
            # M-53 never extends EOS->first-translation: the authoritative MT
            # admission above is durable and higher priority before this optional
            # second opinion is made visible to the idle worker.
            self._queue_low_confidence_resample(
                thought=current,
                audio=utt_audio,
                language=lang,
                avg_logprob=res.get("avg_logprob"),
                no_speech_prob=res.get("no_speech_prob"),
                session_id=_pending_job_session,
                meeting_hotword_context=_decode_meeting_context,
            )
            # WP-L3 (item 9b): independent check -- does THIS utterance's own
            # script evidence (res["script_override"], stt.py's Hangul
            # override / Latin relabel) retroactively contradict an
            # already-held earlier utterance? Flag-gated, default off (C7).
            self._update_provisional_tail(
                thought=current,
                audio=utt_audio,
                language=lang,
                session_id=_pending_job_session,
                cut_reason=cut_reason,
                script_override=res.get("script_override"),
                meeting_hotword_context=_decode_meeting_context,
            )
        # A fragment remains pending while its semantic thought is still open.
        # `_commit_thought_pending_owners` retires every constituent core only
        # after that thought is flushed into the durable MT backlog. This makes
        # a crash after current-ASR fsync recoverable instead of losing the
        # untranslated in-memory accumulator.

        # R-7 (QA audit 2026-08-08 N-2): speaker identity + incremental refine
        # used to be AWAITED right here, inside `_finalize`, which `_stt_loop`
        # itself awaits — so the audio consumer sat idle for the whole of a
        # CAM++ admission wait (a 2.0 s OPTIONAL deadline the arbiter could
        # NOT satisfy on battery / non-nominal thermal / while the other
        # channel was speaking) plus the AHC re-cluster, on top of the 1-5 s
        # decode. With the old 320 ms ingest queue that guaranteed shedding on
        # every single utterance. Neither step can change the transcript, the
        # translation, the direction or the row ID — they only patch a LABEL —
        # so they belong off the audio path entirely.
        #
        # They are handed to a detached, SERIAL worker (`_speaker_loop`) owned
        # by the primary pipeline. Serial, not fire-and-forget-per-utterance,
        # because both channels share one SpeakerTracker and one
        # SpeakerRefiner: a queue with a single consumer is what makes the
        # embedding that `refiner.add()` stores provably belong to the
        # utterance it is keyed by (see N-10 / R-15).
        if not authoritative_asr_committed:
            # Speaker/refinement updates are derived from this ASR result and
            # must not publish after any source thought failed its authority
            # write. Successfully admitted rows keep their provisional label;
            # unresolved pending rows remain exclusively recovery-owned.
            return

        self._submit_speaker_job(
            {
                "needs_identity": needs_speaker_identity,
                "thought": current,
                "jobs": admitted_jobs,
                "audio": _spk_audio,
                "language": lang,
                "session_id": speaker_session_id,
                "channel": self._span_capture_source(),
                "uid": current.get("id"),
                "voiced_sec": len(utt_audio) / SAMPLE_RATE,
                "audio_start_sec": audio_start_sec,
                "audio_end_sec": audio_end_sec,
                "stt_done": stt_done,
                # WP-SC3 (2026-08-19 plan 16, item #52): captured here (per-
                # channel `self`, this decode's own `res`) because
                # `_patch_authoritative_speaker` later runs on the PRIMARY
                # pipeline regardless of which channel this utterance came from
                # -- `self.stt`/`res` at THAT point would be the wrong channel's.
                # `full_audio` is the UNTRUNCATED buffer for a possible full
                # re-decode; `_spk_audio` above stays the <=3s embedding-only
                # clip and must never be reused for this.
                "full_audio": utt_audio,
                "avg_logprob": res.get("avg_logprob"),
                "no_speech_prob": res.get("no_speech_prob"),
                "origin_stt": self.stt,
                "meeting_hotword_context": _decode_meeting_context,
            }
        )

    async def _note_final_decode(self, ok: bool):
        """Surface repeated final-decode exceptions to the HUD (they previously
        only went to stderr). One error broadcast per streak of
        STT_ERROR_STREAK_THRESHOLD consecutive failures — no spam — and the
        streak (plus the notified latch) resets on the first success."""
        if ok:
            if self._stt_error_streak >= STT_ERROR_STREAK_THRESHOLD and hasattr(
                self.server, "update_health"
            ):
                await self.server.update_health(
                    detail="speech engine recovered", stt="ready"
                )
            self._stt_error_streak = 0
            self._stt_error_notified = False
            return
        self._stt_error_streak += 1
        if (
            self._stt_error_streak < STT_ERROR_STREAK_THRESHOLD
            or self._stt_error_notified
        ):
            return
        self._stt_error_notified = True
        try:
            await self.server.broadcast(
                error_message("speech_decode_repeated_failure", STT_STRUGGLING_ERROR)
            )
        except Exception:
            pass
        if hasattr(self.server, "update_health"):
            await self.server.update_health(
                detail="speech decodes are failing repeatedly — check the debug log",
                stt="error",
            )

    # --- MT resilience helpers (all server hooks are optional so stand-in
    # servers — batch.py's BatchServer, test fakes — keep working unchanged) ---

    def _ollama_down(self) -> bool:
        """True while the Ollama circuit breaker is open (fail fast: skip the
        model call instead of paying a connect/timeout per utterance)."""
        fn = getattr(self.server, "ollama_is_down", None)
        try:
            return bool(fn()) if callable(fn) else False
        except Exception:
            return False

    def _passthrough(self, text: str, direction: str) -> str:
        """The protected-source passthrough (protect->restore, no model call) —
        the same safe fallback translate() returns today when no valid
        translation could be produced."""
        try:
            fn = getattr(self.translator, "passthrough", None)
            if callable(fn):
                return fn(text, direction)
        except Exception:
            pass
        return text

    def _queue_untranslated(self, job: dict):
        """Queue a final that could not be translated (Ollama down) for
        automatic re-translation on recovery."""
        session_id = job.get("session_id")
        if (
            isinstance(session_id, str)
            and session_id
            and session_lifecycle.is_blocked_or_tombstoned(session_id)
        ):
            return
        fn = getattr(self.server, "queue_untranslated", None)
        if callable(fn):
            fn(job)

    def _note_mt_exception(self, e: Exception, job: dict, loop):
        """Report a final failure and keep a spent job budget local to its row."""
        connection_lost = is_connection_error(e)
        if not connection_lost and is_deadline_exhaustion(e):
            job["_mt_deadline_exhausted"] = True
            return
        self.server.note_translation_failed(loop)
        if connection_lost:
            self._queue_untranslated(job)
            fn = getattr(self.server, "note_ollama_down", None)
            if callable(fn):
                fn(loop, str(e))
        else:
            fn = getattr(self.server, "note_mt_degraded", None)
            if callable(fn):
                fn(loop, str(e))

    async def _mt_loop(self):
        loop = asyncio.get_running_loop()
        while self.recording:
            job = None
            try:
                job = await self._next_mt_job()
                if job is None:
                    continue
                translated = await asyncio.to_thread(
                    self._run_translation, job, loop
                )
                if translated is False:
                    await self._defer_failed_authoritative_mt(job)
                elif translated is True:
                    self._reset_authoritative_mt_retry(job)
            except Exception as e:
                # Never let a single job kill the MT worker.
                print(f"[translate] worker error (recovered): {e}", flush=True)
                if job is not None:
                    await self._defer_failed_authoritative_mt(job)

    @staticmethod
    def _authoritative_mt_retry_key(job):
        if not isinstance(job, dict):
            return None
        session_id, job_id = job.get("session_id"), job.get("job_id")
        if not (
            isinstance(session_id, str)
            and session_id
            and isinstance(job_id, str)
            and job_id
        ):
            return None
        return session_id, job_id

    def _reset_authoritative_mt_retry(self, job) -> None:
        key = self._authoritative_mt_retry_key(job)
        if key is not None and getattr(self, "_mt_retry_key", None) == key:
            self._mt_retry_key = None
            self._mt_retry_attempt = 0

    def _active_authoritative_mt_cooldowns(self) -> set[tuple[str, str]]:
        now = time.monotonic()
        cooldowns = getattr(self, "_mt_retry_cooldowns", None)
        if not isinstance(cooldowns, dict):
            return set()
        expired = [key for key, until in cooldowns.items() if until <= now]
        for key in expired:
            cooldowns.pop(key, None)
        return set(cooldowns)

    async def _defer_failed_authoritative_mt(self, job) -> None:
        """Release and pace an unresolved durable final after an attempt.

        ``_run_final_translation`` returns ``False`` for recoverable failures.
        At that point its immutable selected result may already exist in the
        authoritative result DB; reclaiming the frozen journal row makes the
        next attempt load those exact bytes instead of sampling again.
        """
        defer = getattr(
            getattr(self, "server", None), "defer_authoritative_mt_retry", None
        )
        if not callable(defer):
            return
        key = await asyncio.to_thread(defer, job)
        if key is None:
            return
        engine_down = self._ollama_down()
        durable_state = None
        remaining_cooldown = 0.0
        note_failure = getattr(
            getattr(self, "server", None), "note_authoritative_mt_failure", None
        )
        if not engine_down and callable(note_failure):
            durable_state = await asyncio.to_thread(note_failure, job)
        if engine_down:
            # A shared model outage is not evidence that this row is poison.
            # Preserve the local count for backoff only; never advance or
            # cycle restart-durable row-local fairness state.
            attempt = int(getattr(self, "_mt_retry_attempt", 0)) + 1
        elif isinstance(durable_state, dict):
            persisted = durable_state.get("attempts")
            attempt = int(persisted) if isinstance(persisted, int) else 1
            remaining_cooldown = float(durable_state.get("cooldown_until") or 0.0) - time.time()
            if remaining_cooldown > 0:
                attempt = 0
        elif getattr(self, "_mt_retry_key", None) == key:
            attempt = int(getattr(self, "_mt_retry_attempt", 0)) + 1
        else:
            attempt = 1
        self._mt_retry_key = key
        self._mt_retry_attempt = attempt
        if (
            not engine_down
            and durable_state is None
            and (job.get("_mt_rejected_output") or attempt >= MT_DURABLE_FAIRNESS_ATTEMPTS)
        ):
            remaining_cooldown = (
                MT_REJECTION_RETRY_COOLDOWN_SEC
                if job.get("_mt_rejected_output")
                else MT_DURABLE_FAIRNESS_COOLDOWN_SEC
            )
            self._mt_retry_key = None
            self._mt_retry_attempt = 0
        delay = min(
            MT_DURABLE_RETRY_MAX_SEC,
            MT_DURABLE_RETRY_BASE_SEC * (2 ** min(max(0, attempt - 1), 8)),
        )
        if not engine_down and job.get("_mt_deadline_exhausted"):
            # This row already spent its live model budget. Pace its retry
            # without making other ready captions wait for it again.
            remaining_cooldown = max(remaining_cooldown, delay)
        if remaining_cooldown > 0:
            cooldowns = getattr(self, "_mt_retry_cooldowns", None)
            if not isinstance(cooldowns, dict):
                cooldowns = {}
                self._mt_retry_cooldowns = cooldowns
            cooldowns[key] = time.monotonic() + remaining_cooldown
            return
        await asyncio.sleep(delay)

    async def _claim_live_mt(self, claim, *args):
        # Cancelling the generation-owned coroutine cannot stop an active
        # journal scan. Keep its result observable so an abandoned claim
        # returns to the durable queue instead of blocking later finals.
        pending = asyncio.create_task(asyncio.to_thread(claim, *args))
        try:
            return await asyncio.shield(pending)
        except asyncio.CancelledError:
            release = getattr(self.server, "release_authoritative_mt", None)

            def release_abandoned(completed):
                if completed.cancelled():
                    return
                error = completed.exception()
                if error is not None:
                    print(f"[translate] cancelled claim failed: {error}", flush=True)
                    return
                job = completed.result()
                if callable(release) and isinstance(job, dict):
                    cleanup = asyncio.get_running_loop().run_in_executor(
                        None, release, job
                    )

                    def report_cleanup_error(retired):
                        error = retired.exception()
                        if error is not None:
                            print(f"[translate] cancelled claim release failed: {error}", flush=True)

                    cleanup.add_done_callback(report_cleanup_error)

            pending.add_done_callback(release_abandoned)
            raise

    async def _next_mt_job(self):
        """Pick the next MT job. Finals have strict priority and are served in
        FIFO order (never dropped); the latest preview is served only when no
        final is pending, and never blocks/evicts a final (FIX 2)."""
        while self.recording:
            if not self.mt_final_q.empty():
                try:
                    queued_head = self.mt_final_q._queue[0]
                    if isinstance(queued_head, tuple):
                        claim_older = getattr(
                            getattr(self, "server", None),
                            "claim_authoritative_mt_before",
                            None,
                        )
                        if callable(claim_older):
                            cooldowns = self._active_authoritative_mt_cooldowns()
                            older = await self._claim_live_mt(
                                claim_older, queued_head, cooldowns
                            ) if cooldowns else await self._claim_live_mt(
                                claim_older, queued_head
                            )
                            if older is False:
                                # The bounded index has not reached a stable
                                # global EOF yet. Fail closed rather than let
                                # this hot token overtake an unseen pre-crash
                                # admission.
                                await asyncio.sleep(0.01)
                                continue
                            if older is True:
                                # The queue may have reset while the durable
                                # comparison ran. Retire only its exact head.
                                if (
                                    self.mt_final_q.empty()
                                    or self.mt_final_q._queue[0] != queued_head
                                ):
                                    continue
                                terminal = self.mt_final_q.get_nowait()
                                release = getattr(
                                    getattr(self, "server", None),
                                    "release_authoritative_mt",
                                    None,
                                )
                                if callable(release):
                                    await asyncio.to_thread(release, terminal)
                                continue
                            if isinstance(older, dict):
                                older_key = (
                                    str(older.get("session_id")),
                                    str(older.get("job_id")),
                                )
                                try:
                                    self.mt_final_q._queue.remove(older_key)
                                except ValueError:
                                    pass
                                return older
                    queued = self.mt_final_q.get_nowait()
                    if isinstance(queued, tuple):
                        load = getattr(
                            getattr(self, "server", None),
                            "claim_reserved_authoritative_mt",
                            None,
                        )
                        def claim_reserved():
                            job = None
                            try:
                                job = load(queued) if callable(load) else None
                                return job
                            finally:
                                if job is None:
                                    # Keep failed-claim cleanup with the worker:
                                    # cancellation cannot release its reservation
                                    # before the physical claim has retired.
                                    release = getattr(
                                        getattr(self, "server", None),
                                        "release_authoritative_mt",
                                        None,
                                    )
                                    if callable(release):
                                        release(queued)

                        job = await self._claim_live_mt(claim_reserved)
                        if job is None:
                            raise SessionPersistenceError(
                                f"durable MT job {queued} could not be loaded"
                            )
                        return job
                    if isinstance(queued, str):
                        raise SessionPersistenceError(
                            "legacy MT hot token lacks session identity"
                        )
                    return queued
                except asyncio.QueueEmpty:
                    pass
            # Durable admission spill is the second tier of the same final FIFO,
            # ahead of every disposable/optional job. Only one row is
            # materialized at a time, keeping burst memory bounded.
            claim = getattr(
                getattr(self, "server", None), "claim_authoritative_mt", None
            )
            if callable(claim):
                cooldowns = self._active_authoritative_mt_cooldowns()
                durable_job = await self._claim_live_mt(
                    claim, cooldowns
                ) if cooldowns else await self._claim_live_mt(claim)
                if durable_job is False:
                    await asyncio.sleep(0.01)
                    continue
                if durable_job is not None:
                    return durable_job
                if cooldowns:
                    # All presently visible durable rows may be cooling. Avoid
                    # a has_authoritative_mt() busy-spin while preserving the
                    # journal as the retry authority.
                    await asyncio.sleep(0.1)
                    return None
                self._mt_durable_spill_active = False
            # A provisional translation is speculative: served only once no
            # final (hot or durable) is waiting, and before disposable work.
            if getattr(self, "_mt_provisional", None) is not None:
                job, self._mt_provisional = self._mt_provisional, None
                if job.get("_cancelled"):
                    continue
                return job
            if self._mt_preview is not None:
                job, self._mt_preview = self._mt_preview, None
                return job
            if self._asr_resample_revision is not None and self._revision_idle():
                job, self._asr_resample_revision = (self._asr_resample_revision, None)
                return job
            # V23: serve a second-thought revision ONLY at strict GPU-idle — no
            # final/preview pending, no final decode in flight, and nobody
            # currently speaking on either channel — so it never delays live
            # translation. Latest-wins single slot.
            if self._mt_revision is not None and self._revision_idle():
                job, self._mt_revision = self._mt_revision, None
                return job
            # Nothing pending: clear then re-check (closes the set/clear race)
            # before sleeping on the wake event.
            self._mt_wake.clear()
            has_durable = getattr(
                getattr(self, "server", None), "has_authoritative_mt", None
            )
            optional_ready = bool(
                (
                    self._asr_resample_revision is not None
                    or self._mt_revision is not None
                )
                and self._revision_idle()
            )
            if (
                not self.mt_final_q.empty()
                or self._mt_preview is not None
                or getattr(self, "_mt_provisional", None) is not None
                or optional_ready
                or (callable(has_durable) and await asyncio.to_thread(has_durable))
            ):
                continue
            try:
                await asyncio.wait_for(self._mt_wake.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                return None
        return None

    def _revision_idle(self) -> bool:
        """V23: True only when the GPU is genuinely free for a background
        revision — no final decode in flight and nobody speaking on either
        channel. (mt_final_q/preview emptiness is already checked by the caller.)"""
        if self._finalize_in_progress:
            return False
        if getattr(self.vad, "in_speech", False):
            return False
        system_pipeline = getattr(self.server, "pipeline_system", None)
        if system_pipeline is not None:
            if getattr(system_pipeline, "_finalize_in_progress", False):
                return False
            if getattr(getattr(system_pipeline, "vad", None), "in_speech", False):
                return False
        return True

    def _run_translation(self, job, loop):
        # MALBIT_ASR_FIRST: start this MT request only once any final ASR decode
        # has finished (capped). Done before arbiter admission so no arbiter slot
        # or admission deadline is spent waiting.
        asr_first_cap = _asr_first_max_wait_s()
        if asr_first_cap is not None:
            job["mt_wait_asr_ms"] = round(
                job.get("mt_wait_asr_ms", 0.0) + ASR_FIRST_GATE.wait_idle(asr_first_cap), 1
            )
        arbiter = getattr(self.server, "resource_arbiter", None)
        if arbiter is None:
            return self._run_translation_admitted(job, loop)
        kind = job.get("kind", "final")
        priority = (
            ResourcePriority.OPTIONAL
            if kind in {"preview", "revision", "asr_resample"}
            else _backlog_mt_priority(job)
            if job.get("backlog")
            else ResourcePriority.FINAL_MT
        )
        resource_job = ResourceJob(
            session_id=job.get("session_id")
            or getattr(self.server, "session_id", None)
            or "no-session",
            channel=job.get("channel") or getattr(self, "source", "mic"),
            kind={
                "preview": "preview_mt",
                "revision": "revision_mt",
                "asr_resample": "asr_resample_revision",
            }.get(kind, "final_qwen_mt"),
            priority=priority,
            deadline=time.monotonic()
            + (
                2.0
                if priority >= ResourcePriority.OPTIONAL
                else 10.0
            ),
            model_digest=get_startup_context().models.llm_digest,
            payload_reference=str(job.get("id", "")),
        )
        # Active optional jobs must observe scheduler preemption inside the
        # actual Ollama request, so closing the request releases the sole Metal
        # slot for an arriving authoritative job.
        job["_resource_cancel_event"] = resource_job.cancel_token.event
        job["_resource_deadline"] = resource_job.deadline
        # 2026-07-25: mt_first_ms's own sub-fields (mt_queue_ms/mt_prefill_ms/
        # mt_load_ms, all Ollama SERVER-side stats) left a measured, unexplained
        # gap averaging p50=676ms/p90=1867ms across a real 441-utterance session
        # (recordings/2026-07-21_18-07-03) that none of them accounted for.
        # Hypothesis: it's the time spent HERE, waiting for ResourceArbiter
        # admission — most plausibly the cost of cancelling and waiting out an
        # in-flight OPTIONAL (preview) job before a FINAL can be admitted (see
        # the MALBIT_MT_PREEMPT_PREVIEW note above), not something Ollama's own
        # stats could ever see. mt_admit_ms below tests that hypothesis with
        # real per-utterance data instead of leaving it as inference.
        _admit_wait_t0 = time.monotonic()

        def _run_admitted():
            job["mt_admit_ms"] = round((time.monotonic() - _admit_wait_t0) * 1000, 1)
            return self._run_translation_admitted(job, loop)

        def _requeue_authoritative(exc, *, scheduler_deferred: bool):
            """Preserve a final that did not reach a terminal MT commit.

            ``JobCancelled`` is not synonymous with disposable work: the
            arbiter's operation watchdog also subclasses it, and a final can
            therefore arrive here after the model transport exceeded its hard
            bound.  Only OPTIONAL previews/revisions may disappear.  Every
            authoritative job stays in the durable backlog and returns False
            so a recovery drain cannot mistake cancellation for success.
            """
            if priority >= ResourcePriority.OPTIONAL:
                return None
            if kind == "provisional":
                # Speculative head start: the final path is untouched, so
                # losing it costs nothing and nothing durable is owed.
                job["_state"] = "failed"
                if scheduler_deferred:
                    arbiter.resolve_deferred(resource_job.job_id)
                return None
            if scheduler_deferred:
                prior_deferred_id = job.get("_resource_deferred_job_id")
                if prior_deferred_id:
                    # A durable backlog item deferred again is still one
                    # current job, not a second current backlog entry.
                    arbiter.resolve_deferred(resource_job.job_id)
                else:
                    job["_resource_deferred_job_id"] = resource_job.job_id
            self._queue_untranslated(job)
            try:
                asyncio.run_coroutine_threadsafe(
                    self.server.broadcast(
                        {
                            "type": "session_state",
                            "session_id": resource_job.session_id,
                            "state": "complete_degraded",
                            "phase": "final_mt",
                            "completed": 0,
                            "total": 1,
                            "detail": str(exc),
                            "recoverable": True,
                        }
                    ),
                    loop,
                )
            except Exception:
                pass
            return False

        def _on_cancelled(exc):
            return _requeue_authoritative(exc, scheduler_deferred=False)

        def _on_deferred(exc):
            return _requeue_authoritative(exc, scheduler_deferred=True)

        # R0.003a/b: same run_arbitrated adapter _locked_stt (STT) submits
        # through — the cancel/deferred REACTIONS below are still MT-specific
        # (disposable-drop vs. durable requeue+broadcast), but the submit/
        # observe-outcome shape is now one shared function, not two
        # independently hand-rolled try/excepts around arbiter.run().
        return run_arbitrated(
            arbiter,
            resource_job,
            _run_admitted,
            on_cancelled=_on_cancelled,
            on_deferred=_on_deferred,
        )

    def _run_translation_admitted(self, job, loop):
        # The lock serializes the MT worker with the recovery backlog drain
        # (both call into the same translator from worker threads).
        with self._mt_lock:
            if job.get("kind") == "preview":
                self._run_preview_translation(job, loop)
            elif job.get("kind") == "revision":
                self._run_revision_translation(job, loop)
            elif job.get("kind") == "asr_resample":
                self._run_asr_resample_revision(job, loop)
            else:
                # U24: signal "a final MT call is in flight" for the duration
                # of the (potentially multi-second) translate call, so both
                # channels' _stt_loop can back off disposable partial decodes
                # instead of contending with it on the same GPU. Always runs
                # on self (=the primary/_mt_target — see _enqueue_final).
                self._mt_busy = True
                try:
                    if job.get("kind") == "provisional":
                        return self._run_provisional_translation(job, loop)
                    return self._run_final_translation(job, loop)
                finally:
                    self._mt_busy = False

    def _run_provisional_translation(self, job, loop):
        """Translate a held thought before it flushes.

        Streams `translation_partial` into the thought's own caption row and,
        when the stream ends on a validated translation, keeps the result for
        `_run_final_translation` to adopt. Persists nothing, never lights the
        error banner and records no metrics: the final path owns all of that.
        """
        uid, text, direction = job["id"], job["text"], job["direction"]
        if job.get("_cancelled") or self._ollama_down():
            job["_state"] = "failed"
            return
        mt_ctx = (
            list(self._mt_context.get(direction, ()))
            if getattr(self, "_mt_context_on", False)
            else None
        )
        g0 = (
            getattr(self.translator, "_glossary_hits", 0),
            getattr(self.translator, "_glossary_misses", 0),
        )
        cancel_event = job.get("_resource_cancel_event")
        result, first_token_t, last_emit_t = "", None, 0.0
        job["_state"] = "running"
        try:
            for partial in self.translator.translate_stream(
                text,
                direction,
                context=mt_ctx,
                cancel_event=cancel_event,
                deadline=job.get("_resource_deadline"),
                audio_duration_sec=(
                    max(0.0, job["audio_end"] - job["audio_start"]) or None
                ),
            ):
                if job.get("_cancelled"):
                    break
                now = time.time()
                if first_token_t is None:
                    first_token_t = now
                result = partial
                if (now - last_emit_t) * 1000 >= PARTIAL_EMIT_MS:
                    last_emit_t = now
                    asyncio.run_coroutine_threadsafe(
                        self.server.broadcast(
                            {
                                "type": "translation_partial",
                                "id": uid,
                                "translation": partial,
                                "session_id": job.get("session_id"),
                            }
                        ),
                        loop,
                    )
        except Exception as e:
            print(f"[translate] provisional error (non-fatal): {e}")
            result = ""
        cancelled = job.get("_cancelled") or (
            cancel_event is not None and cancel_event.is_set()
        )
        if cancelled or not result or is_untranslated_final(text, result, direction):
            job["_state"] = "failed"
            return
        # What the final path reads from the translator after a model call.
        job["_snap"] = {
            name: getattr(self.translator, name)
            for name in (
                "last_call_stats",
                "last_retry_stats",
                "last_safety_report",
                "_accepted_backend_response",
            )
            if hasattr(self.translator, name)
        }
        job.update(
            _result=result, _first_t=first_token_t, _mt_ctx=mt_ctx, _g0=g0, _state="done"
        )

    def _run_preview_translation(self, job, loop):
        """Incremental, low-latency MT of the committed-so-far text. Emits only
        `translation_partial` (keyed by the shared uid); the authoritative final
        `translation` is emitted by the EOS path. Never lights the error banner —
        the final path owns that — and never records e2e metrics.

        WP-M6 step 1 (2026-08-19, streaming translation, default off): `text`
        here is already the ASR LocalAgreementCommitter's growing committed
        prefix (`self.stt.committed_text`, produced by `_commit_tick` and
        forwarded through `_enqueue_preview`/`_push_preview` — unchanged by
        this WP). When streaming is enabled for this direction, that prefix
        drives the LocalAgreement/RALCP commit policy instead of a raw
        retranslate-the-whole-prefix call, and a `draft_mt` message carries
        the committed/draft split (plan 06 renders it; the current frontend
        only reads `.text`, so this is additive and inert until that lands —
        see docs/CONTRACTS.md's draft_mt row). The flag-off path below this
        block is byte-identical to before this change.
        """
        if self._ollama_down():
            return  # previews are best-effort; skip entirely while down
        uid = job["id"]
        text = job["text"]
        direction = job["direction"]

        def emit(message):
            message.setdefault("session_id", job.get("session_id"))
            asyncio.run_coroutine_threadsafe(self.server.broadcast(message), loop)

        try:
            st = self._streaming_for(direction)
        except Exception:
            st = None
        if st is not None:
            try:
                update = st.push_source(text)
            except Exception as e:
                print(f"[translate] streaming preview error (non-fatal): {e}")
                self._draft_mt_failures += 1
                return
            if update.error:
                self._draft_mt_failures += 1
                return
            if update.committed_text:
                # WP-M6 step 2: survives the ASR-side reset of self._streaming_mt
                # (see the field's own docstring in __init__) so
                # _run_final_translation can still compute `replaced` later.
                self._streaming_committed_map()[uid] = update.committed_text
            if update.display_text:
                emit(
                    {
                        "type": "draft_mt",
                        "id": uid,
                        "text": update.display_text,
                        # Additive HUD contract fields (WP-M6 step 6): the
                        # frontend may render committed_text solid / draft_text
                        # dim, and treat `conflict` as "mark this line unstable".
                        "committed_text": update.committed_text,
                        "draft_text": update.draft_text,
                        "conflict": update.conflict,
                        "engine": "streaming_mt",
                        "channel": job.get("channel", getattr(self, "source", "mic")),
                        "temporary": True,
                    }
                )
            return

            first_token_t = None
        last_emit_t = 0.0
        try:
            for partial in self.translator.translate_stream(
                text,
                direction,
                cancel_event=job.get("_resource_cancel_event"),
                deadline=job.get("_resource_deadline"),
            ):
                now = time.time()
                if first_token_t is None:
                    first_token_t = now
                    # mt_commit_first: clause enqueue -> first MT token, once/utt.
                    if self._mt_first_recorded != uid:
                        self._mt_first_recorded = uid
                        self.metrics.record_mt_commit_first((now - job["enq_t"]) * 1000)
                if (now - last_emit_t) * 1000 >= PARTIAL_EMIT_MS:
                    last_emit_t = now
                    emit(
                        {
                            "type": "translation_partial",
                            "id": uid,
                            "translation": partial,
                        }
                    )
        except TranslationError as e:
            # Preview is best-effort; the EOS final translation will surface the
            # banner if Ollama is genuinely down. Stay quiet here.
            print(f"[translate] preview error (non-fatal): {e}")
            self._draft_mt_failures += 1
        except Exception as e:
            print(f"[translate] preview unexpected error (non-fatal): {e}")
            self._draft_mt_failures += 1

    def _run_revision_translation(self, job, loop):
        """V23: the second-thought pass. Re-translate a prior line with its
        following-utterance context; on a materially-different valid result,
        broadcast `revision` (in-place line replacement), persist it, and mark it
        so the cap is respected. Best-effort — never lights the error banner."""
        if self._ollama_down():
            return
        uid = job["uid"]
        try:
            new_mt = self.translator.translate_revision(
                job["src"],
                job["prev_translation"],
                job["following_src"],
                job["direction"],
                preceding=job.get("preceding_src"),
                cancel_event=job.get("_resource_cancel_event"),
                deadline=job.get("_resource_deadline"),
            )
        except Exception as e:
            print(f"[translate] revision error (non-fatal): {e}")
            return
        if not new_mt:
            return  # invalid / not materially different -> no-op (never churn)
        # 2026-07-25 (idea 18, MALBIT_REVISION_QE_GATE, default off): a
        # round-trip (back-translation) quality gate on the revision itself,
        # NOT a trigger for whether to attempt one — round_trip_score() costs
        # a real extra translation call (sidecar/qe.py's own docstring: "k
        # forward + k back translations... reserve it for the FINAL
        # committed line"), so it must never run on revision.py's
        # synchronous _triggers() check (that runs on the shared MT worker
        # thread and would stall it picking up the next job). Safe HERE
        # instead: _run_revision_translation only ever runs after the
        # ResourceArbiter has already admitted this job as OPTIONAL priority
        # (genuinely GPU-idle, see _run_translation's priority mapping), so
        # one more translation call here costs nothing on the live path.
        # sidecar/qe.py's own model choice (round-trip chrF++, not a learned
        # COMET/xCOMET-lite model) is deliberate too — that module's docstring
        # explains installing unbabel-comet would downgrade numpy and break
        # the mlx-whisper STT stack; round-trip QE reuses the existing
        # translator with zero new dependencies.
        if REVISION_QE_GATE_ENABLED:
            # Scoring is the only part allowed to fail open (a translate()
            # call throwing mid-scan is real and must never block a
            # legitimate revision). The reject decision below is NOT inside
            # this try: _dbg()'s unconditional _RECORDER.log() call must
            # never be able to swallow a `return` and let a revision that
            # scored WORSE ship anyway.
            prev_score = new_score = None
            try:
                import qe as _qe

                prev_score = _qe.round_trip_score(
                    self.translator,
                    job["prev_translation"],
                    job["src"],
                    job["direction"],
                )
                new_score = _qe.round_trip_score(
                    self.translator, new_mt, job["src"], job["direction"]
                )
            except Exception as e:
                print(f"[translate] revision QE gate skipped (non-fatal): {e}")
            if (
                prev_score is not None
                and new_score is not None
                and new_score < prev_score
            ):
                try:
                    if DEBUG:
                        _dbg(
                            f"[revision] QE gate rejected uid={uid} "
                            f"(prev={prev_score:.1f} new={new_score:.1f})"
                        )
                except Exception:
                    pass
                return  # the "fix" scored worse than the original -> don't churn
        try:
            asyncio.run_coroutine_threadsafe(
                self.server.broadcast(
                    {
                        "type": "revision",
                        "session_id": job.get("session_id"),
                        "id": uid,
                        "rev": job.get("rev", 1),
                        "translation": new_mt,
                        "reason": "second_thought",
                        "timestamp": time.time(),
                    }
                ),
                loop,
            )
            self.recorder.update_revision(f"utt_{uid}", new_mt)
            if self._revision_mgr is not None:
                self._revision_mgr.mark_emitted(uid, new_mt)
        except Exception as e:
            print(f"[translate] revision emit skipped: {e}")

    def _run_asr_resample_revision(self, job, loop):
        """M-53: issue one source-changing revision at strict GPU idle.

        The original ASR and its final-MT admission are already durable before
        this OPTIONAL job is eligible.  The alternate decode is serialized by
        the same cross-channel STT lock as authoritative Whisper calls; the
        ResourceArbiter owns the surrounding OPTIONAL slot and can cancel it
        as soon as live work arrives.  A corrected source is never paired with
        the old translation: adoption requires a fresh, valid translation and
        is published as its own ``asr_revision`` protocol class.

        WP-L3 (2026-08-17 plan 02, item 9b) extends this same seam with a
        second `job["reason"]`: `"language_correction"` (default/absent is
        `"low_confidence_resample"`, unchanged). Only the redecode call
        itself differs -- `job["language"]`/`job["direction"]` already carry
        whatever this job's redecode should target for EITHER reason (the
        resample path keeps them equal to the original; the tail-holder in
        `_queue_tail_redecode` sets them to the corrected values), so every
        step downstream of the redecode (translate/persist/broadcast) is
        unchanged from the M-53 path.

        WP-SC3 (2026-08-19 plan 16 section 5.6, item #52) extends the same
        seam with a THIRD reason: `"speaker_conditioned"` (see
        `_maybe_queue_speaker_conditioned_resample`). Its redecode call
        installs WP-SC2's per-call hotword filter, then reuses the SAME
        `resample_low_confidence` call/adoption path as the default arm --
        `job["language"]`/`job["direction"]` stay equal to the original for
        this reason (no forced correction), so downstream translate/persist/
        broadcast needs only one small addition (the persisted `reason` tag)
        to stay accurate; see the `reason == "speaker_conditioned"` branch
        below.
        """
        if self._ollama_down():
            return
        cancel_event = job.get("_resource_cancel_event")
        deadline = job.get("_resource_deadline")
        if (cancel_event is not None and cancel_event.is_set()) or (
            deadline is not None and time.monotonic() >= deadline
        ):
            return

        reason = job.get("reason") or "low_confidence_resample"
        meeting_context = job.get("meeting_hotword_context")
        if meeting_context is not None:
            if not isinstance(meeting_context, asr_hotword_bias.MeetingHotwordContext):
                return
            if meeting_context.session_id != job.get("session_id"):
                return
        try:
            # This job is already admitted as OPTIONAL.  Do not call
            # _locked_stt(): that helper would submit a second, nested
            # FINAL_ASR resource job and could deadlock the single-slot
            # arbiter.  We only need its physical cross-channel model lock.
            resample_stt = job.get("stt") or self.stt
            with asr_hotword_bias.activate_meeting_hotword_context(meeting_context):
                # Optional revisions must never hold the MT worker behind a
                # still-running (possibly abandoned) authoritative decode.
                if not self.server.stt_gpu_lock.acquire(blocking=False):
                    return
                try:
                    if (cancel_event is not None and cancel_event.is_set()) or (
                        deadline is not None and time.monotonic() >= deadline
                    ):
                        return
                    if reason == "language_correction":
                        # No prev_text/glossary-coverage comparison here (C4: no
                        # text carry-over) -- adoption is decided entirely inside
                        # decode_with_forced_language by whether the candidate's
                        # own script confirms the forced language.
                        redecoded = resample_stt.decode_with_forced_language(
                            job["audio"],
                            job["language"],
                            term_engine=self.term_engine,
                        )
                        corrected = redecoded[0] if redecoded is not None else None
                    elif reason == "speaker_conditioned":
                        # WP-SC3 (2026-08-19 plan 16 section 5.6, item #52):
                        # install WP-SC2's per-call/per-Task hotword filter for
                        # exactly this one decode (never the process-global
                        # install_hotword_bias() path), then decode through the
                        # SAME resample_low_confidence() call/adoption path the
                        # default arm below already uses -- the strictly-better-
                        # score comparison lives entirely inside that function,
                        # so this branch reuses it rather than re-deriving a
                        # second, looser bar. Restore is automatic (contextmanager
                        # `finally`) whether the decode succeeds, rejects, or
                        # raises.
                        from speaker_redecode import technical_terms
                        speaker_terms = technical_terms(
                            job.get('speaker_terms') or [],
                            asr_hotword_bias.collect_hotword_terms(self.term_engine))
                        with asr_hotword_bias.speaker_conditioned_bias(speaker_terms):
                            corrected = resample_stt.resample_low_confidence(
                                job["audio"],
                                job["language"],
                                job["text"],
                                job.get("avg_logprob"),
                                job.get("no_speech_prob"),
                                term_engine=self.term_engine,
                            )
                    else:
                        corrected = resample_stt.resample_low_confidence(
                            job["audio"],
                            job["language"],
                            job["text"],
                            job.get("avg_logprob"),
                            job.get("no_speech_prob"),
                            term_engine=self.term_engine,
                        )
                finally:
                    self.server.stt_gpu_lock.release()
        except Exception as e:
            print(f"[stt] {reason} redecode failed (non-fatal): {e}")
            return
        if not corrected:
            return
        if (cancel_event is not None and cancel_event.is_set()) or (
            deadline is not None and time.monotonic() >= deadline
        ):
            return

        try:
            new_mt = self.translator.translate(
                corrected,
                job["direction"],
                cancel_event=cancel_event,
                deadline=deadline,
            )
        except Exception as e:
            # This path is an optional quality improvement.  The already
            # durable authoritative final remains correct and visible.
            print(f"[translate] ASR resample translation failed (non-fatal): {e}")
            return
        if is_untranslated_final(corrected, new_mt, job["direction"]):
            return

        uid = job["id"]
        rev = self._asr_revision_seq.get(uid, 0) + 1
        persist = getattr(self.recorder, "update_asr_revision", None)
        if callable(persist):
            try:
                persist_kwargs = {
                    "session_id": job.get("session_id"),
                    "channel": job.get("channel", self.source),
                }
                if reason == "language_correction":
                    # Additive-with-defaults (session_recovery.py): omitted
                    # for the ordinary resample path above, which never
                    # changes language/direction, so its revisions.jsonl
                    # rows are byte-identical to before this WP.
                    persist_kwargs["reason"] = reason
                    persist_kwargs["language"] = job["language"]
                    persist_kwargs["direction"] = job["direction"]
                elif reason == "speaker_conditioned":
                    # WP-SC3: same language/direction as the original (no
                    # forced correction here) -- only the reason tag differs
                    # from the default, so revisions.jsonl records which of
                    # the three M-53 producers made this correction instead
                    # of silently defaulting to "low_confidence_resample".
                    persist_kwargs["reason"] = reason
                persisted = persist(
                    f"utt_{uid}",
                    corrected,
                    new_mt,
                    **persist_kwargs,
                )
            except Exception as e:
                print(f"[recorder] ASR revision write failed (non-fatal): {e}")
                return
            # Source-changing revisions fail closed on durable recorders.  A
            # test/legacy recorder may return None (the historical best-effort
            # convention), which remains compatible.
            if persisted is False:
                return

        self._asr_revision_seq[uid] = rev
        try:
            asyncio.run_coroutine_threadsafe(
                self.server.broadcast(
                    {
                        "type": "asr_revision",
                        "session_id": job.get("session_id"),
                        "id": uid,
                        "rev": rev,
                        "previous_text": job["text"],
                        "text": corrected,
                        "translation": new_mt,
                        "language": job["language"],
                        "direction": job["direction"],
                        "channel": job.get("channel", self.source),
                        "reason": reason,
                        "timestamp": time.time(),
                    }
                ),
                loop,
            )
        except Exception as e:
            print(f"[translate] ASR revision emit skipped: {e}")

    def _mt_rejection_bound_reached(self, job, directory) -> bool:
        """True when this validator rejection is the MT_REJECTION_LIMIT-th for
        the exact frozen row, so it must retire as "needs review".

        Counts only rejections the scheduler durably recorded (see
        JobSchedulerMixin.authoritative_mt_rejections); a cancelled attempt, a
        non-durable job or a server without the counter keeps today's retry.
        """
        cancel = job.get("_resource_cancel_event")
        if (
            directory is None
            or (cancel is not None and cancel.is_set())
            or not callable(getattr(self.server, "_mark_deferred_job_done", None))
            or not (
                job.get("durable_admission")
                or job.get("completion_contract") == "authoritative_result.v1"
            )
        ):
            return False
        rejections = getattr(self.server, "authoritative_mt_rejections", None)
        return callable(rejections) and rejections(job) + 1 >= MT_REJECTION_LIMIT

    def _rejected_retry_kwargs(self, job) -> dict:
        """Ask for a sampled strict attempt on a row the validators already
        rejected once (its temperature-0 answer would only repeat)."""
        options = {}
        if isinstance(self.translator, OllamaTranslator):
            options["retry_key"] = self._authoritative_mt_retry_key(job)
        rejections = getattr(self.server, "authoritative_mt_rejections", None)
        if (
            callable(rejections)
            and (
                job.get("durable_admission")
                or job.get("completion_contract") == "authoritative_result.v1"
            )
            and rejections(job) >= 1
        ):
            options["retry_temperature"] = MT_REJECTION_RETRY_TEMPERATURE
        return options

    def _run_final_translation(self, job, loop):
        job.pop("_mt_rejected_output", None)
        job.pop("_mt_deadline_exhausted", None)
        capture_readiness = getattr(self.server, "_translation_readiness_identity", None)
        readiness_identity = capture_readiness(self.translator) if callable(capture_readiness) else None
        accepted_backend_before = getattr(self.translator, "_accepted_backend_response", None)
        uid = job["id"]
        text = job["text"]
        direction = job["direction"]
        is_backlog = bool(job.get("backlog"))
        # WP-M6 step 2: popped (not merely read) so this utterance's entry is
        # consumed exactly once no matter which of this function's several
        # exit paths is taken -- see the field's docstring in __init__.
        # _streaming_committed_map(): getattr-defensive lazy accessor, not a
        # bare attribute read -- survives a Pipeline.__new__(Pipeline) bare
        # fixture exactly like every other __init__-only field this function
        # already reads that way (see that helper's own docstring).
        # A recovered meeting-A row may share a numeric uid with the live
        # meeting-B stream. The map is process-local and keyed only by uid, so
        # backlog work has no authority to consume it.
        _streaming_committed = (
            "" if is_backlog else self._streaming_committed_map().pop(uid, "")
        )
        # Item 26: a complete utterance has a well-defined audio span, so its
        # final translation call may replace the flat num_predict=128 with a
        # per-utterance ceiling -- see _token_cap_for_duration in translate.py.
        _audio_duration_sec = (
            None
            if is_backlog
            else max(0.0, job.get("audio_end", 0.0) - job.get("audio_start", 0.0))
            or None
        )
        # Enqueue-to-admission latency. This includes worker FIFO wait and
        # resource admission wait, which is also reported separately.
        pickup_t = time.time()
        mt_queue_ms = (
            round((pickup_t - job["enq_t"]) * 1000, 1)
            if job.get("enq_t") and not is_backlog
            else None
        )

        def emit(message):
            message.setdefault("session_id", job.get("session_id"))
            return asyncio.run_coroutine_threadsafe(
                self.server.broadcast(message), loop
            )

        def result_directory():
            session_id = job.get("session_id")
            job_id = job.get("job_id")
            if (
                not isinstance(self.recorder, DurableSessionRecorder)
                or not isinstance(session_id, str)
                or not session_id
                or not isinstance(job_id, str)
                or not job_id
            ):
                return None
            active_directory = getattr(self.recorder, "dir", None)
            if (
                getattr(self.recorder, "session_id", None) == session_id
                and active_directory
            ):
                directory = active_directory
            else:
                directory = os.path.join(_sessions_base(), session_id)
            return directory if os.path.isdir(directory) else None

        def artifact_baseline(directory):
            try:
                stored = authoritative_result.stored_projection_baselines(
                    directory, session_id=str(job["session_id"])
                )
                if stored is not None:
                    return stored
                if (
                    getattr(self.recorder, "session_id", None) == job.get("session_id")
                    and getattr(self.recorder, "dir", None) == directory
                ):
                    artifacts = self.recorder._state.get("artifact_status") or {}
                else:
                    with open(
                        os.path.join(directory, "session.json"), encoding="utf-8"
                    ) as source:
                        artifacts = json.load(source).get("artifact_status") or {}
                return (
                    int((artifacts.get("transcript") or {}).get("completed", 0)),
                    int((artifacts.get("mt") or {}).get("completed", 0)),
                )
            except (
                OSError,
                ValueError,
                TypeError,
                json.JSONDecodeError,
                authoritative_result.AuthoritativeResultError,
            ) as exc:
                raise SessionPersistenceError(
                    "authoritative result ledger baseline is unavailable"
                ) from exc

        def sync_artifact_count(directory, artifact):
            session_id = str(job["session_id"])
            transcript_target, mt_target = authoritative_result.projection_counts(
                directory, session_id=session_id
            )
            target = transcript_target if artifact == "transcript" else mt_target
            # Use the recorder's existing state-transition functions, but make
            # the desired count come from the durable result DB. If a process
            # died after projection commit and before this state write, retry
            # converges to the same target instead of double-incrementing.
            if (
                getattr(self.recorder, "session_id", None) == session_id
                and getattr(self.recorder, "dir", None) == directory
            ):
                with self.recorder._state_lock:
                    entry = self.recorder._state["artifact_status"][artifact]
                    while int(entry.get("completed", 0)) < target:
                        self.recorder._note_artifact_result(
                            artifact,
                            f"result:{job['job_id']}:{artifact}:"
                            f"{entry.get('completed', 0)}",
                        )
                        entry = self.recorder._state["artifact_status"][artifact]
                return
            while True:
                try:
                    with open(
                        os.path.join(directory, "session.json"), encoding="utf-8"
                    ) as source:
                        state = json.load(source)
                    current = int(state["artifact_status"][artifact]["completed"])
                except (
                    OSError,
                    KeyError,
                    TypeError,
                    ValueError,
                    json.JSONDecodeError,
                ) as exc:
                    raise SessionPersistenceError(
                        "authoritative result ledger cannot be reconciled"
                    ) from exc
                if current >= target:
                    return
                self.recorder._note_external_artifact_result(
                    session_id,
                    artifact,
                    f"result:{job['job_id']}:{artifact}:{current}",
                )

        def ensure_result_event(directory, event, result):
            job_id = str(job["job_id"])
            payload = {
                "utterance_id": result["utterance_id"],
                "mt_job_id": job_id,
                "result_bundle_sha256": result["bundle_sha256"],
                "recovery_bundle_sha256": job.get("recovery_bundle_sha256"),
            }
            session_id = str(job["session_id"])
            manifest_sha256 = (
                result["manifest_sha256"] if event == "authoritative_result" else None
            )
            if manifest_sha256 is not None:
                payload["manifest_sha256"] = manifest_sha256

            # The authority stores the byte boundary immediately before this
            # job's event. A retry scans only that bounded tail; it never
            # materializes the meeting's entire event ledger per utterance.
            def append_event():
                if (
                    getattr(self.recorder, "session_id", None) == session_id
                    and getattr(self.recorder, "dir", None) == directory
                ):
                    self.recorder._append_event(event, payload)
                else:
                    self.recorder._append_external_event(
                        session_id, event, {**payload, "late_result": True}
                    )

            authoritative_result.ensure_result_event(
                directory,
                session_id=session_id,
                job_id=job_id,
                source_text=text,
                direction=direction,
                event=event,
                result_bundle_sha256=result["bundle_sha256"],
                manifest_sha256=manifest_sha256,
                append_event=append_event,
            )

        def project_live_span(directory, result):
            if getattr(self.recorder, "dir", None) != directory:
                return
            utt_id = result["utterance_id"]
            if any(
                span.get("utt_id") == utt_id for span in self.recorder._transcript_spans
            ):
                return
            transcript_line = (
                bytes(result["transcript_payload"]).decode("utf-8").rstrip("\n")
            )
            self.recorder._transcript.append(transcript_line)
            self.recorder._transcript_spans.append(
                {
                    "ts": result["wall_ts"],
                    "speaker": job.get("speaker", DEFAULT_SPEAKER),
                    "lang": direction.split("-", 1)[0],
                    "original": text,
                    "translation": result["translation"],
                    "audio_start": float(job.get("audio_start", 0.0)),
                    "audio_end": float(job.get("audio_end", 0.0)),
                    "channel": job.get("channel", "mic"),
                    "utt_id": utt_id,
                }
            )

        directory = result_directory()
        committed_result = None
        translation_precommit = None
        completion_binding = None
        if directory is not None:
            try:
                committed_result = authoritative_result.load_result(
                    directory,
                    session_id=str(job["session_id"]),
                    job_id=str(job["job_id"]),
                    source_text=text,
                    direction=direction,
                )
                translation_precommit = (
                    authoritative_result.load_translation_precommit(
                        directory,
                        session_id=str(job["session_id"]),
                        job_id=str(job["job_id"]),
                        utterance_id=f"utt_{uid}",
                        source_text=text,
                        direction=direction,
                    )
                )
                if (
                    committed_result is not None
                    and translation_precommit is not None
                    and committed_result.get("translation")
                    != translation_precommit.get("translation")
                ):
                    raise authoritative_result.AuthoritativeResultError(
                        "authoritative result conflicts with translation precommit"
                    )
            except authoritative_result.AuthoritativeResultError as exc:
                # A corrupt/conflicting precommit is unresolved durability
                # state, never permission to sample a new model answer. This
                # lookup occurs before the main translation try-block so emit
                # the same explicit degraded contract here instead of letting
                # the worker merely log/defer it without telling the HUD.
                detail = str(exc)
                print(
                    "[recorder] authoritative result recovery failed: "
                    f"{detail}",
                    flush=True,
                )
                emit(
                    error_message(
                        "final_result_persistence_failed",
                        "Final result could not be saved",
                    )
                )
                emit(
                    {
                        "type": "session_state",
                        "state": "complete_degraded",
                        "phase": "final_mt",
                        "completed": 0,
                        "total": 1,
                        "detail": detail,
                        "recoverable": True,
                    }
                )
                return False
        # A crash may leave the selected transcript result durable while its
        # manifest is still absent. Such a retry must still be allowed to bind
        # the first-translation evidence into that result's immutable manifest.
        # Only a result whose manifest already exists is historical/replayed
        # evidence that must not be relabeled with this process's clocks.
        result_manifest_preexisted = bool(
            committed_result is not None
            and committed_result.get("manifest_record") is not None
        )
        result_output_preexisted = (
            committed_result is not None or translation_precommit is not None
        )
        # A prior attempt already retired this row as "needs review" (its
        # result is the untranslated marker) but died before the done marker:
        # finish that exact commit, never sample the model again.
        needs_review = (
            committed_result is not None
            and committed_result.get("translation") == UNTRANSLATED_SENTINEL
        )

        # Fail-fast circuit breaker: while Ollama is known-down, don't pay a
        # connect/timeout per utterance. Emit the protected-source passthrough
        # immediately (same fallback translate() produces when it can't get a
        # valid output), keep the banner lit, and queue the job so it is
        # re-translated automatically when Ollama comes back.
        if (
            committed_result is None
            and translation_precommit is None
            and self._ollama_down()
        ):
            self._queue_untranslated(job)
            emit(
                {
                    "type": "translation",
                    "id": uid,
                    "translation": self._passthrough(text, direction),
                    "done": True,
                    "provisional": True,
                }
            )
            self.server.note_translation_failed(loop)
            return False

        first_token_t = None
        last_partial = ""
        last_emit_t = 0.0
        # Raw filesystem/SQLite failures are persistence failures only after a
        # usable translation has completed and the authoritative projection
        # begins. Keeping this phase bit false during model execution avoids
        # misclassifying an unrelated model/network OSError as saved-result
        # bookkeeping trouble.
        persistence_stage = False
        mt_ctx = (
            list(self._mt_context.get(direction, ()))
            if not is_backlog and getattr(self, "_mt_context_on", False)
            else None
        )
        # R-23: the translator's glossary counters are CUMULATIVE across the
        # session, so the QE gate needs a per-utterance delta, not the total.
        _g0 = (
            getattr(self.translator, "_glossary_hits", 0),
            getattr(self.translator, "_glossary_misses", 0),
        )
        adopted = self._take_provisional_result(job, mt_ctx)
        try:
            if committed_result is not None:
                # A prior attempt selected the output before it died. Never
                # resample: all retries project and deliver these exact bytes.
                last_partial = str(committed_result["translation"])
            elif translation_precommit is not None:
                # A completed target crossed the private precommit barrier but
                # the result DB did not. Restart must consume those exact bytes
                # without sampling the model again.
                last_partial = str(translation_precommit["translation"])
            elif adopted is not None:
                # The provisional translated exactly this text and its stream
                # ended on a validated result: reuse it instead of a second
                # model call. Everything below (validation, persistence, the
                # final message) runs unchanged. The translator's per-call
                # reports are put back as that call left them, and the first
                # token cannot predate the fragment that triggered this flush.
                last_partial = adopted["_result"]
                first_token_t = max(adopted["_first_t"], job.get("stt_done", 0.0))
                _g0 = adopted["_g0"]
                accepted_backend_before = None
                for name, value in adopted["_snap"].items():
                    setattr(self.translator, name, value)
            else:
                for partial in self.translator.translate_stream(
                    text,
                    direction,
                    context=mt_ctx,
                    cancel_event=job.get("_resource_cancel_event"),
                    deadline=job.get("_resource_deadline"),
                    audio_duration_sec=_audio_duration_sec,
                    **self._rejected_retry_kwargs(job),
                ):
                    now = time.time()
                    if first_token_t is None:
                        first_token_t = now
                    last_partial = partial
                    if (now - last_emit_t) * 1000 >= PARTIAL_EMIT_MS:
                        last_emit_t = now
                        emit(
                            {
                                "type": "translation_partial",
                                "id": uid,
                                "translation": partial,
                            }
                        )

            done_t = time.time()
            # V2: Ollama server-side timing for THIS final call (prompt-eval /
            # load), to split the ~2 s TTFT into prompt-processing vs GPU-queue.
            mt_stats = (
                None
                if committed_result is not None or translation_precommit is not None
                else getattr(self.translator, "last_call_stats", None)
            )
            mt_retry = (
                {}
                if committed_result is not None or translation_precommit is not None
                else getattr(self.translator, "last_retry_stats", None) or {}
            )
            # A terminal sentinel / same-language echo is a safe user-visible
            # failure marker, not an authoritative translation.  It must not
            # enter transcript.txt or utterances.jsonl, advance the MT ledger,
            # clear degraded health, or retire the durable admission.  Keeping
            # the admission unresolved is what makes stop() seal the session as
            # complete_degraded and lets the finalize post-job retry it without
            # re-running ASR.  The deferred_jobs journal already contains the
            # frozen source text + direction, so no meeting evidence is lost.
            mt_untranslated = is_untranslated_final(text, last_partial, direction)
            if mt_untranslated or needs_review:
                # A rejected final has already used the model's validation and
                # retry budget. Keep it durable without delaying the next line
                # -- until it has been rejected MT_REJECTION_LIMIT times, when
                # it is retired below as a terminal "needs review" result.
                job["_mt_rejected_output"] = True
                if not needs_review:
                    needs_review = self._mt_rejection_bound_reached(job, directory)
                if not needs_review:
                    self._queue_untranslated(job)
                    emit(
                        {
                            "type": "translation",
                            "id": uid,
                            "translation": UNTRANSLATED_SENTINEL,
                            "done": True,
                            "provisional": True,
                            "recoverable": True,
                        }
                    )
                    note_degraded = getattr(self.server, "note_mt_degraded", None)
                    if callable(note_degraded):
                        note_degraded(
                            loop,
                            "translation validation exhausted; queued for retry",
                        )
                    return False
                # Never an unvalidated translation: the untranslated marker.
                last_partial = UNTRANSLATED_SENTINEL
            src_lang = direction.split("-", 1)[0]
            persistence_stage = True
            if directory is not None:
                if committed_result is None and not needs_review:
                    try:
                        translation_precommit = (
                            authoritative_result.freeze_translation_precommit(
                                directory,
                                session_id=str(job["session_id"]),
                                job_id=str(job["job_id"]),
                                utterance_id=f"utt_{uid}",
                                source_text=text,
                                direction=direction,
                                translation=last_partial,
                                speaker=job.get("speaker", DEFAULT_SPEAKER),
                                language=src_lang,
                                wall_ts=(
                                    str(translation_precommit["wall_ts"])
                                    if translation_precommit is not None
                                    else None
                                ),
                            )
                        )
                    except authoritative_result.AuthoritativeResultError as exc:
                        raise SessionPersistenceError(str(exc)) from exc
                    # A racing/restarted attempt may have sampled differently;
                    # the first durable receipt is the only target allowed to
                    # enter the result transaction.
                    last_partial = str(translation_precommit["translation"])
                transcript_baseline, mt_baseline = artifact_baseline(directory)
                try:
                    committed_result = authoritative_result.begin_result(
                        directory,
                        session_id=str(job["session_id"]),
                        job_id=str(job["job_id"]),
                        utterance_id=f"utt_{uid}",
                        source_text=text,
                        direction=direction,
                        translation=last_partial,
                        speaker=(
                            str(translation_precommit["speaker"])
                            if translation_precommit is not None
                            else job.get("speaker", DEFAULT_SPEAKER)
                        ),
                        language=(
                            str(translation_precommit["language"])
                            if translation_precommit is not None
                            else src_lang
                        ),
                        wall_ts=(
                            str(translation_precommit["wall_ts"])
                            if translation_precommit is not None
                            else None
                        ),
                        baseline_transcript_completed=transcript_baseline,
                        baseline_mt_completed=mt_baseline,
                    )
                except authoritative_result.AuthoritativeResultError as exc:
                    raise SessionPersistenceError(str(exc)) from exc
                # First committed output wins even if a newly sampled retry
                # reached this point concurrently or after a crash.
                last_partial = str(committed_result["translation"])
                project_live_span(directory, committed_result)
                ensure_result_event(
                    directory, "authoritative_transcript", committed_result
                )
                sync_artifact_count(directory, "transcript")
            else:
                # Compatibility for format-1/test recorders. Production v2/v3
                # sessions always take the transaction path above.
                self.recorder.add_transcript(
                    job.get("speaker", DEFAULT_SPEAKER),
                    src_lang,
                    text,
                    last_partial,
                    audio_start_sec=job.get("audio_start", 0.0),
                    audio_end_sec=job.get("audio_end", 0.0),
                    channel=job.get("channel", "mic"),
                    utt_id=f"utt_{uid}",
                    session_id=job.get("session_id"),
                )
            # U28 (meeting-upgrade-plan): the training-grade manifest. Every
            # meeting becomes fine-tuning fuel with zero extra user effort —
            # the fields the closed SFT/CPO effort was actually short on
            # (training/TRAINING_EFFORT_SUMMARY.md: real bottleneck was
            # meeting-register data VOLUME). No-op when no session is active.
            # C2(b) fixup (SONNET_FIXUP_PLAN_2026-07-08.md): backlog
            # re-translations (Ollama was down, this final was queued and is
            # only reaching translation now on recovery) used to be skipped
            # here entirely — since the FIRST attempt already early-returned
            # before ever reaching this call (see _run_final_translation's
            # _ollama_down() branch above), that meant the utterance was
            # PERMANENTLY missing from the manifest, not just delayed. Now
            # written unconditionally, tagged "backlog": true, with the
            # latency fields left null (their stt_done/eos_t timestamps are
            # from BEFORE the outage — not real values, would corrupt any
            # future latency analysis of the training data).
            # R-23 (quality actions off by default): a referenceless
            # confidence score for THIS final, from signals already computed
            # locally — validator outcomes, glossary coverage, script/length
            # ratios, ASR confidence. It exists so three things can stop being
            # all-or-nothing: a HUD confidence mark, refining only the worst
            # segments instead of doubling latency on every one, and harvesting
            # high-confidence pairs for the translation memory. Scoring never
            # changes the translation and never raises; with the flag off the
            # decision is still computed (pure string arithmetic) so scoreboard
            # runs can correlate it, but needs_refine/harvest_ok are forced
            # false. See sidecar/qe_gate.py.
            qe_decision = None
            try:
                import qe_gate

                gate = getattr(self, "_qe_gate", None)
                if gate is None:
                    gate = self._qe_gate = qe_gate.default_gate()
                _hits = getattr(self.translator, "_glossary_hits", 0) - _g0[0]
                _miss = getattr(self.translator, "_glossary_misses", 0) - _g0[1]
                qe_decision = gate.evaluate(
                    qe_gate.QESignals(
                        source=text,
                        target=last_partial,
                        direction=direction,
                        validator_failures=tuple(
                            production_blocking_failures(text, last_partial, direction)
                        ),
                        glossary_expected=_hits + _miss,
                        glossary_hits=_hits,
                        asr_avg_logprob=job.get("avg_logprob"),
                        asr_no_speech_prob=job.get("no_speech_prob"),
                        mt_done_reason=(
                            mt_stats.get("done_reason") if mt_stats else None
                        ),
                    )
                )
            except Exception as e:
                if DEBUG:
                    print(f"[translate] qe scoring skipped: {e}", flush=True)
                qe_decision = None
            # M-30: snapshot the first user-visible translation latency before
            # constructing the manifest, but do not consume the one-per-session
            # slot until the authoritative manifest commit below succeeds.
            # A fully materialized crash-replay result is not silently relabeled
            # as a newly measured cold start. A selected result whose manifest
            # is still absent remains eligible, because this commit is the one
            # that makes its translation deliverable.
            first_translation_evidence = (
                None
                if is_backlog or result_manifest_preexisted or needs_review
                else self._time_to_first_translation_evidence(observed_at=done_t)
            )
            first_translation_result = (
                None
                if first_translation_evidence is None
                else (
                    "PASS"
                    if first_translation_evidence["process_ms"]
                    <= COLD_START_TTFT_TARGET_MS
                    else "FAIL"
                )
            )
            manifest_record = {
                "id": f"utt_{uid}",
                "session_id": job.get("session_id"),
                "channel": job.get("channel", "mic"),
                "speaker": job.get("speaker", DEFAULT_SPEAKER),
                "lang": src_lang,
                "direction": direction,
                "asr_text": text,
                # Full decoder strings remain in internal ASR/deferred-event
                # journals. The renderer-readable training manifest receives
                # only their integrity binding.
                "asr_lineage_digest": job.get("asr_lineage_digest"),
                "mt_text": last_partial,
                # Untranslated terminals return before authoritative
                # persistence above, except a row retired as "needs review"
                # after repeated validator rejections: its translation is the
                # untranslated marker and this field says so (verify_sampler
                # ranks it for human review). Every other row written here has
                # proved it is not the sentinel/source echo.
                "mt_untranslated": needs_review,
                # A replayed selected result did not run the translator in
                # this call. Its mutable last_safety_report may belong to a
                # different meeting and therefore cannot be attributed here.
                "translation_safety": (
                    None
                    if result_output_preexisted
                    else getattr(self.translator, "last_safety_report", None)
                ),
                "qe": (
                    {
                        "score": qe_decision.score,
                        "band": qe_decision.band,
                        "reasons": list(qe_decision.reasons),
                        "scorer": qe_decision.scorer,
                    }
                    if qe_decision
                    else None
                ),
                "wall_ts": (
                    committed_result["wall_ts"]
                    if committed_result is not None
                    else _datetime.datetime.now().strftime("%H:%M:%S")
                ),
                "audio_start": job.get("audio_start", 0.0),
                "audio_end": job.get("audio_end", 0.0),
                "backlog": is_backlog,
                # M-30: present on exactly the first newly committed final of
                # this session.  This is durable evidence, not a product-pass
                # claim; eval/latency_report.py validates the complete object,
                # canonical target and redundant result fail-closed.
                "time_to_first_translation": first_translation_evidence,
                "cold_start_target_ms": (
                    COLD_START_TTFT_TARGET_MS
                    if first_translation_evidence is not None
                    else None
                ),
                "cold_start_result": first_translation_result,
                # 2026-08-06 audit (E-10): the draft the ASR showed before the
                # final replaced it. Persisted so `verify_sampler` can rank a
                # segment by draft-vs-final divergence AFTER the meeting --
                # until now that divergence was computed per commit and
                # broadcast only, so the signal existed live and nothing
                # durable could ever use it. This is the one line that turns
                # the sampler's "diverged" tier on; without it the tier is
                # silently empty and only the confidence and random tiers fill
                # the batch.
                "draft_text_snapshot": job.get("draft_text_snapshot"),
                # 2026-07-25 (idea 15/16): STT confidence signals, always
                # present now (see stt.py _decode_result), not just under
                # MALBIT_DEBUG — needed on ordinary production sessions.
                "stt_avg_logprob": finite_confidence(job.get("avg_logprob")),
                "stt_no_speech_prob": finite_confidence(job.get("no_speech_prob")),
                "stt_ms": None if is_backlog else job.get("stt_ms"),
                "gate_ms": None if is_backlog else job.get("gate_ms"),
                "mt_first_ms": (
                    None
                    if is_backlog or first_token_t is None
                    else round((first_token_t - job["stt_done"]) * 1000, 1)
                ),
                "mt_total_ms": None
                if is_backlog
                else round((done_t - job["stt_done"]) * 1000, 1),
                "response_ms": None
                if is_backlog
                else round((done_t - job["eos_t"]) * 1000, 1),
                # 2026-08-06 audit (L-7): the SAME event measured from when the
                # speaker actually stopped, not from when the VAD finished
                # waiting out its trailing-silence window. response_ms is kept
                # byte-identical so every historical manifest stays comparable;
                # this is the number a listener actually experiences, and it is
                # what eval/latency_report.py's G4b gates. eos_lag_ms is the
                # difference — the EOS window this utterance paid for (0 on a
                # blind MAX_UTTERANCE_SEC cap, which cuts mid-sentence). Both
                # null on backlog rows and on a stop-flush, where no VAD
                # boundary dated the end of speech.
                "speech_end_ms": (
                    None
                    if is_backlog or job.get("speech_end_t") is None
                    else round((done_t - job["speech_end_t"]) * 1000, 1)
                ),
                "eos_lag_ms": (
                    None
                    if is_backlog or job.get("speech_end_t") is None
                    else round((job["eos_t"] - job["speech_end_t"]) * 1000, 1)
                ),
                # Speaker stopped -> source text on screen (early draft caption).
                "first_text_ms": (
                    None
                    if is_backlog
                    or job.get("speech_end_t") is None
                    or job.get("first_text_t") is None
                    else round((job["first_text_t"] - job["speech_end_t"]) * 1000, 1)
                ),
                # V2 instrumentation (nullable, additive — old readers ignore):
                "cut_reason": job.get("cut_reason"),
                "flush_reason": job.get("flush_reason"),
                "mt_queue_ms": mt_queue_ms,
                "mt_prefill_ms": mt_stats.get("prefill_ms") if mt_stats else None,
                "mt_prompt_tokens": mt_stats.get("prompt_tokens") if mt_stats else None,
                "mt_load_ms": mt_stats.get("load_ms") if mt_stats else None,
                "mt_prepare_ms": mt_stats.get("prepare_ms") if mt_stats else None,
                "mt_first_content_ms": mt_stats.get("first_content_ms") if mt_stats else None,
                "mt_generation_ms": mt_stats.get("generation_ms") if mt_stats else None,
                "mt_generation_tokens": mt_stats.get("generation_tokens") if mt_stats else None,
                # 2026-07-26 (audit MT-07): "length" means num_predict=128
                # truncated the output mid-sentence -- was previously
                # unmeasured entirely; now every real session quantifies it.
                "mt_done_reason": mt_stats.get("done_reason") if mt_stats else None,
                # M-10: make validator/retry exhaustion visible in ordinary
                # production manifests instead of reconstructing it from log
                # timing. A streamed candidate that succeeds has zero blocking
                # ladder attempts; a rejected stream sets ladder_entered when
                # translate_stream falls through with skip_first_attempt=True.
                "mt_ladder_entered": bool(mt_retry.get("ladder_entered", False)),
                "mt_attempts": int(mt_retry.get("attempts", 0)),
                "mt_attempt_ms": list(mt_retry.get("attempt_ms") or []),
                # Which check turned the model's answer into the sentinel (e.g.
                # "validator:layer_a_value_dropped"); None on a translated row.
                "mt_reject_reason": (
                    getattr(self.translator, "last_reject_reason", None)
                    if needs_review and not result_output_preexisted
                    else None
                ),
                # 2026-07-25: time spent waiting for ResourceArbiter admission
                # before this job's translate call even started — tests the
                # hypothesis that this (not anything Ollama's own stats could
                # see) is the source of mt_first_ms's previously-unexplained
                # ~670ms(p50)/~1870ms(p90) gap. See the arbiter.run() call above.
                "mt_admit_ms": job.get("mt_admit_ms"),
                "partial_skips": job.get("partial_skips"),
                # Filled later by the U29 correction workflow — never by
                # the pipeline itself.
                "human_asr_text": None,
                "human_mt_text": None,
                "error_side": None,
            }
            if directory is not None:
                # Keep the historical manifest schema explicit even when clip
                # generation is unavailable during a detached replay. The
                # canonical result transaction owns this field thereafter.
                manifest_record.setdefault("audio_filepath", None)
                try:
                    committed_result = authoritative_result.finish_result(
                        directory,
                        session_id=str(job["session_id"]),
                        job_id=str(job["job_id"]),
                        source_text=text,
                        direction=direction,
                        manifest_record=manifest_record,
                    )
                except authoritative_result.AuthoritativeResultError as exc:
                    raise SessionPersistenceError(str(exc)) from exc
                completion_binding = authoritative_result.verified_completion_binding(
                    directory,
                    session_id=str(job["session_id"]),
                    job_id=str(job["job_id"]),
                    source_text=text,
                    direction=direction,
                )
                if completion_binding is None:
                    raise SessionPersistenceError(
                        "authoritative result projections are not exact"
                    )
                ensure_result_event(directory, "authoritative_result", committed_result)
                sync_artifact_count(directory, "mt")
                job.update(completion_binding)
                # A websocket send is not delivery authority: there may be no
                # UI client, the renderer can die after TCP accepts the frame,
                # and broadcast() intentionally swallows per-client failures.
                # Persist a self-contained source+translation replay row before
                # retiring the durable MT admission. A crash anywhere after
                # this point replays the exact authoritative result bytes.
                # A needs-review result has no translation to replay; the HUD
                # was told "unavailable" below, and nothing is outstanding.
                delivery_row = None
                try:
                    if not needs_review:
                        delivery_row = terminal_delivery.enqueue_translation_result(
                            directory, result=committed_result
                        )
                except terminal_delivery.TerminalDeliveryError as exc:
                    raise SessionPersistenceError(
                        "terminal translation replay could not be committed"
                    ) from exc
                if translation_precommit is not None and not needs_review:
                    try:
                        authoritative_result.discard_translation_precommit(
                            directory,
                            session_id=str(job["session_id"]),
                            job_id=str(job["job_id"]),
                            utterance_id=f"utt_{uid}",
                            source_text=text,
                            direction=direction,
                            result=committed_result,
                            delivery=delivery_row,
                        )
                    except authoritative_result.AuthoritativeResultError as exc:
                        # The exact result and terminal replay are already
                        # authoritative. Ambiguous cleanup retains the private
                        # retry receipt; it cannot revoke or duplicate success.
                        print(
                            "[recorder] translation precommit cleanup deferred: "
                            f"{exc}",
                            flush=True,
                        )
            else:
                self.recorder.add_utterance(manifest_record)
            # AU-27: cue accounting and the live open-items window are one
            # session-scoped side effect.  A persisted A backlog job may
            # legitimately finish while B is recording, so neither the
            # process-global Pipeline recorder nor a clear-at-Start alone is
            # sufficient authority.  ``directory`` was resolved from the
            # immutable job identity above; SidecarServer atomically proves it
            # still matches the active admitted recorder generation before
            # either side effect. Batch/replay servers intentionally expose no
            # live-artifact hook.
            # A terminal rejection is a committed manifest row. Keep the
            # tracker aligned without counting it as a translated cue.
            note_live_artifacts = (
                getattr(self.server, "open_items_note_final", None)
                if needs_review
                else getattr(self.server, "note_live_artifacts_for_result", None)
            )
            if callable(note_live_artifacts):
                try:
                    note_live_artifacts(
                        uid=uid,
                        speaker=job.get("speaker", DEFAULT_SPEAKER),
                        lang=src_lang,
                        text=text,
                        translation=last_partial,
                        session_id=job.get("session_id"),
                        session_dir=directory,
                        loop=loop,
                        **({} if needs_review else {
                            "backlog": is_backlog,
                            "channel": job.get("channel", "mic"),
                            "audio_start": job.get("audio_start", 0.0),
                            "audio_end": job.get("audio_end", 0.0),
                        }),
                    )
                except Exception as error:
                    print(
                        f"[live-artifacts] note_final skipped: {error}",
                        flush=True,
                    )
            # Live overlap detection (2026-07-25, MALBIT_OVERLAP_LIVE, default
            # off): a SEPARATE dedicated thread per utterance — never inline
            # here, since this method runs on the shared MT worker thread and
            # must never delay it picking up the NEXT job. Tag-only: never
            # suppresses/re-decodes/delays the live translation already
            # emitted above; a crosstalk flag can only arrive AFTER the line
            # is already on screen, as a follow-up `overlap_update` message.
            if OVERLAP_LIVE and not is_backlog:
                overlap_utt_id, overlap_session_id = f"utt_{uid}", job.get("session_id")
                overlap_start, overlap_end = (
                    job.get("audio_start", 0.0),
                    job.get("audio_end", 0.0),
                )
                overlap_channel = job.get("channel", "mic")

                def _check_overlap():
                    try:
                        clip = self.recorder._audio_slice(
                            overlap_start, overlap_end, channel=overlap_channel
                        )
                        if clip is None or not clip.size:
                            return
                        # RE_AUDIT_2026-07-27 finding A: overlap_ratio used to
                        # run straight off the arbiter's radar. This thread is
                        # already dedicated/disposable (see the comment
                        # above), so blocking it on arbiter.run() is safe —
                        # it never delays the MT worker thread or the event
                        # loop. Same Priority.OPTIONAL tier as preview/
                        # revision MT and speaker_id/speaker_refine above.
                        ratio = self._overlap_ratio_admitted(
                            clip, session_id=overlap_session_id, channel=overlap_channel
                        )
                        if ratio is None:
                            return
                        crosstalk = ratio >= OVERLAP_THRESHOLD
                        self.recorder.update_overlap(overlap_utt_id, ratio, crosstalk)
                        asyncio.run_coroutine_threadsafe(
                            self.server.broadcast(
                                {
                                    "type": "overlap_update",
                                    "session_id": overlap_session_id,
                                    "id": uid,
                                    "overlap_ratio": round(ratio, 4),
                                    "crosstalk": crosstalk,
                                }
                            ),
                            loop,
                        )
                    except Exception as e:
                        print(f"[overlap] check failed (non-fatal): {e}", flush=True)

                # R-15 (QA audit 2026-08-08 N-10): this used to be a fresh,
                # unreferenced `threading.Thread` PER UTTERANCE, with no pool,
                # no join and no bound. A long meeting spawned hundreds of
                # them, each one waiting on arbiter admission, so a stalled
                # arbiter turned every finalized utterance into another parked
                # OS thread. One shared single-worker executor does the same
                # job: still off the MT worker thread and off the event loop,
                # still tag-only, but bounded — and the queue makes the checks
                # run in utterance order instead of racing each other.
                self._submit_overlap_check(_check_overlap)
            # CM.005: the authoritative translation for this thought is now
            # committed. Emitted BEFORE the broadcast is scheduled so the
            # sidecar's own sequence counter proves the stage order
            # (asr_committed -> translation_committed -> broadcast_sent).
            span_trace_ids = job.get("trace_ids")
            if _SPAN_TRACER is not None and span_trace_ids:
                _SPAN_TRACER.stage_all(
                    span_trace_ids,
                    "sidecar_translation_committed",
                    {"channel": job.get("channel"), "thought_id": uid},
                )
            # WP-M6 step 6 (HUD contract): `replaced` is present only when
            # streaming actually produced a committed prefix for this
            # utterance -- omitted entirely otherwise, rather than always
            # publishing a vacuous False, so the field's presence itself
            # tells a future frontend "streaming was live on this line."
            _replaced_field = {}
            if _streaming_committed:
                try:
                    import streaming_mt

                    _replaced_field["replaced"] = streaming_mt.is_replaced(
                        _streaming_committed, last_partial
                    )
                except Exception:
                    pass
            done_writer = getattr(self.server, "_mark_deferred_job_done", None)
            # Proof, not a volatile queue flag, determines whether this result
            # can retire durable work. Restart-loaded rows may lack (or carry
            # false for) durable_admission even though their exact output is
            # now committed and must be terminally resolved.
            will_mark_done = completion_binding is not None and callable(done_writer)
            if (
                job.get("durable_admission")
                or job.get("completion_contract") == "authoritative_result.v1"
            ) and not will_mark_done:
                raise SessionPersistenceError(
                    "durable MT admission has no exact result binding"
                )
            emit(
                {
                    "type": "translation",
                    "id": uid,
                    # The HUD's existing rejected-line message: source text
                    # stays, "Translation unavailable" replaces "translating…".
                    **(
                        {"translation": "", "error": "Translation unavailable"}
                        if needs_review
                        else {"translation": last_partial}
                    ),
                    "done": True,
                    **({"trace_ids": list(span_trace_ids)} if span_trace_ids else {}),
                    **_replaced_field,
                }
            )
            if first_translation_evidence is not None:
                self._note_time_to_first_translation(
                    first_translation_evidence, observed_at=done_t
                )
            # Carry this committed turn forward as context for the next few
            # utterances (only when enabled, and never a non-translation sentinel).
            if (
                not is_backlog
                and getattr(self, "_mt_context_on", False)
                and last_partial
                and last_partial != UNTRANSLATED_SENTINEL
            ):
                self._mt_context[direction].append((text, last_partial))
            note_ok = getattr(self.server, "note_mt_ok", None)
            if callable(note_ok) and not needs_review:
                if callable(capture_readiness):
                    accepted_backend = getattr(self.translator, "_accepted_backend_response", None)
                    current_backend_completed = (
                        not getattr(self.translator, "uses_ollama", False)
                        or (type(accepted_backend) is tuple and len(accepted_backend) == 2
                            and accepted_backend is not accepted_backend_before
                            and accepted_backend[0] is not None and accepted_backend[1] == last_partial)
                    )
                    if readiness_identity is not None and not result_output_preexisted and current_backend_completed:
                        note_ok(loop, readiness_identity=readiness_identity,
                                accepted_backend_response=accepted_backend, validated_target=last_partial)
                else:
                    note_ok(loop)
            if will_mark_done:
                # The translation and transcript are authoritative before the
                # completion marker is appended. A crash before this fsync may
                # replay idempotently; it can never make the job disappear.
                if done_writer(job) is not True:
                    # Both projections and the delivery outbox are already
                    # durable. Retry the admission without downgrading the caption.
                    print("[recorder] saved translation completion marker deferred", flush=True)
                    return False
                if needs_review:
                    note_retired = getattr(self.server, "note_mt_retired", None)
                    if callable(note_retired):
                        note_retired(loop, directory)

            # V23: record this finalized line and check whether the PREVIOUS
            # line is now a revision candidate (the following utterance = this
            # one = its disambiguating context). Latest-wins: a newer candidate
            # supersedes an un-served one. Never for backlog re-translations.
            if (
                getattr(self, "_revision_mgr", None) is not None
                and not is_backlog
                and not needs_review
            ):
                try:
                    self._revision_mgr.record(
                        uid,
                        text,
                        last_partial,
                        direction,
                        cut_reason=job.get("cut_reason", "cap"),
                    )
                    cand = self._revision_mgr.candidate()
                    if cand is not None:
                        cand.setdefault("session_id", job.get("session_id"))
                        self._mt_revision = cand
                        self._mt_wake.set()
                        if DEBUG:
                            _dbg(
                                f"[revision] candidate queued for utt_{cand.get('uid')} "
                                f"(direction={cand.get('direction')}, rev={cand.get('rev')})"
                            )
                except Exception as e:
                    if DEBUG:
                        _dbg(f"[mt] revision candidate skipped: {e}")

            # Backlog re-translations skip latency metrics: their eos_t/stt_done
            # timestamps are from BEFORE the outage and would pollute the p50s.
            if first_token_t is not None and not is_backlog and not needs_review:
                stt_ms = job["stt_ms"]
                mt_first_ms = (first_token_t - job["stt_done"]) * 1000
                mt_total_ms = (done_t - job["stt_done"]) * 1000
                # Perceived latency: from the moment the speaker pauses to the
                # fully-rendered translation (excludes how long they spoke).
                # 2026-08-06 audit (L-7): eos_t is stamped only after the VAD
                # has finished waiting out its trailing-silence window, so this
                # is the SMALLER of the two honest readings. It stays the
                # rolling-metrics series (that dashboard contract and every
                # historical p50 in this repo are defined on it); speech_end_ms
                # below is the one a listener actually feels, and it is what
                # eval/latency_report.py gates.
                response_ms = (done_t - job["eos_t"]) * 1000
                speech_end_t = job.get("speech_end_t")
                speech_end_ms = (
                    None if speech_end_t is None else (done_t - speech_end_t) * 1000
                )
                self.metrics.record(
                    stt_ms,
                    mt_first_ms,
                    mt_total_ms,
                    response_ms,
                    speech_end_ms=speech_end_ms,
                )
                log_span = getattr(_RECORDER, 'queue_latency_span', None)
                if callable(log_span):
                    log_span(job.get('session_id'), loop, utterance_id=job.get('id'),
                             channel={'mic': 1, 'system': 2}.get(job.get('channel')),
                             eos_t=job['eos_t'], stt_done=job['stt_done'],
                             first_token_t=first_token_t, done_t=done_t,
                             speech_end_t=speech_end_t, capture_clock=job.get('capture_clock'),
                             mt_wait_asr_ms=job.get('mt_wait_asr_ms'),
                             first_text_t=job.get('first_text_t'))
                summary = self.metrics.summary()
                speech_p50 = summary["speech_end_p50"]
                speech_p95 = summary["speech_end_p95"]
                speech_p50_text = (
                    "n/a" if speech_p50 is None else f"{speech_p50}ms"
                )
                speech_p95_text = (
                    "n/a" if speech_p95 is None else f"{speech_p95}ms"
                )
                # This line is intentionally emitted in production too. The
                # structured utterance manifest above is durable authority;
                # this rolling line makes p50/p95 visible during a session.
                latency_line = (
                    f"[latency] stt={stt_ms:.0f}ms mt_first={mt_first_ms:.0f}ms "
                    f"mt_total={mt_total_ms:.0f}ms response={response_ms:.0f}ms "
                    f"speech_end="
                    f"{'n/a' if speech_end_ms is None else f'{speech_end_ms:.0f}ms'} "
                    f"| speech_end_p50={speech_p50_text} "
                    f"speech_end_p95={speech_p95_text} "
                    f"speech_end_count={summary['speech_end_count']} "
                    f"e2e_p50={summary['e2e_p50']}ms"
                )
                _dbg(latency_line)
                log_metric = getattr(_RECORDER, "log_metric", None)
                if callable(log_metric):
                    log_metric(latency_line)
                # _run_final_translation always runs as a method call on the
                # PRIMARY pipeline (dual mode routes both channels' final jobs
                # through the primary's single MT worker — see _enqueue_final
                # / self._mt_target), so self._audio_dropped_ms alone would
                # silently miss a secondary (system) channel's drops. Add it
                # in explicitly when a dual session is active.
                dropped_ms_total = self._audio_dropped_ms
                sleep_events_total = getattr(self, "_sleep_events", 0)
                clip_samples_total = getattr(self, "_clip_samples", 0)
                total_samples_total = getattr(self, "_total_samples", 0)
                system_pipeline = getattr(self.server, "pipeline_system", None)
                if system_pipeline is not None:
                    dropped_ms_total += getattr(
                        system_pipeline, "_audio_dropped_ms", 0.0
                    )
                    sleep_events_total += getattr(system_pipeline, "_sleep_events", 0)
                    clip_samples_total += getattr(system_pipeline, "_clip_samples", 0)
                    total_samples_total += getattr(system_pipeline, "_total_samples", 0)
                draft_dropped_ms = getattr(self, "_draft_dropped_ms", 0.0)
                draft_script_retractions = getattr(self, "_draft_script_retractions", 0)
                if system_pipeline is not None:
                    draft_dropped_ms += getattr(
                        system_pipeline, "_draft_dropped_ms", 0.0
                    )
                    draft_script_retractions += getattr(
                        system_pipeline, "_draft_script_retractions", 0
                    )
                # P2-4: same dual-pipeline aggregation as the counters above --
                # a shed/failure on the secondary (system) channel must not go
                # missing just because this broadcast always runs from the
                # primary's MT worker.
                audio_shed_count = getattr(self, "_audio_shed_count", 0)
                shed_burst_seq = getattr(self, "_shed_burst_seq", 0)
                draft_asr_failures = getattr(self, "_draft_asr_failures", 0)
                draft_mt_failures = getattr(self, "_draft_mt_failures", 0) + getattr(
                    self.translator, "_draft_translate_failures", 0
                )
                if system_pipeline is not None:
                    audio_shed_count += getattr(system_pipeline, "_audio_shed_count", 0)
                    # Bursts are per-channel events; report the more recently
                    # tripped one rather than summing two unrelated sequences.
                    shed_burst_seq = max(
                        shed_burst_seq, getattr(system_pipeline, "_shed_burst_seq", 0)
                    )
                    draft_asr_failures += getattr(
                        system_pipeline, "_draft_asr_failures", 0
                    )
                    draft_mt_failures += getattr(
                        system_pipeline, "_draft_mt_failures", 0
                    )
                # R-8: audio_dropped_ms is a quantity; this is the VERDICT
                # derived from it. Any shed at all means the transcript for
                # this session is missing real speech, so every count taken
                # from it (wrap-up totals, exported TXT/SRT, "N utterances")
                # is a lower bound, not a measurement.
                transcript_incomplete = bool(
                    getattr(self, "_transcript_incomplete", False)
                    or (
                        system_pipeline is not None
                        and getattr(system_pipeline, "_transcript_incomplete", False)
                    )
                )
                # How far the on-screen draft caption drifted from what the
                # authoritative final actually said, for THIS utterance only
                # (not cumulative) -- None when no draft preceded it (draft
                # tier off, or the very first utterance of the session).
                draft_snapshot = job.get("draft_text_snapshot") or ""
                draft_final_divergence = (
                    round(1.0 - _char_similarity(draft_snapshot, text), 4)
                    if draft_snapshot
                    else None
                )
                # V7: cumulative clip fraction this session (0..1).
                clip_ratio = (
                    (clip_samples_total / total_samples_total)
                    if total_samples_total
                    else 0.0
                )
                # 2026-07-26 (audit MT-08): tm_cache existed but exported no
                # hit-rate evidence anywhere -- the whole point of building it
                # measurement-first (see ExactMatchCache's docstring). Best-
                # effort: never let a missing/renamed attribute break the
                # metrics broadcast.
                tm_cache = getattr(self.translator, "tm_cache", None)
                emit(
                    {
                        "type": "metrics",
                        **summary,
                        "channels": channel_summaries(
                            self.metrics,
                            system_pipeline.metrics
                            if system_pipeline is not None
                            else None,
                        ),
                        "audio_dropped_ms": round(dropped_ms_total, 1),
                        "draft_dropped_ms": round(draft_dropped_ms, 1),
                        # P2-4: audio_shed_count/shed_burst_seq are the discrete
                        # counterpart of audio_dropped_ms (a running ms total
                        # can't distinguish one stray drop from a sustained
                        # overrun); draft_asr_failures/draft_mt_failures make a
                        # half-dead draft tier distinguishable from a healthy
                        # one; draft_final_divergence is this utterance's own
                        # draft-vs-final gap, not a running total.
                        "audio_shed_count": audio_shed_count,
                        "shed_burst_seq": shed_burst_seq,
                        # R-8: the session-level verdict, not a quantity.
                        "transcript_incomplete": transcript_incomplete,
                        "draft_asr_failures": draft_asr_failures,
                        "draft_mt_failures": draft_mt_failures,
                        "draft_final_divergence": draft_final_divergence,
                        # 2026-07-26 (audit ASR-08): code-switch turns whose live
                        # draft caption got retracted for contradicting the
                        # sticky single-locale assumption from the prior turn.
                        "draft_script_retractions": draft_script_retractions,
                        "tm_cache_hits": getattr(tm_cache, "hits", 0),
                        "tm_cache_misses": getattr(tm_cache, "misses", 0),
                        "tm_cache_size": len(tm_cache) if tm_cache is not None else 0,
                        "sleep_events": sleep_events_total,  # V6
                        "clip_ratio": round(clip_ratio, 4),
                    }
                )  # V7
            return True
        except SessionPersistenceError as e:
            _log_persistence_failure("authoritative result", e)
            # Durability failure must not erase a translation the model has
            # already completed. Show the exact result as explicitly
            # provisional/recoverable while leaving its durable admission
            # unresolved for retry; never mislabel it as saved authority.
            if last_partial and not is_untranslated_final(
                text, last_partial, direction
            ):
                emit(
                    {
                        "type": "translation",
                        "id": uid,
                        "translation": last_partial,
                        "done": True,
                        "provisional": True,
                        "recoverable": True,
                        # This is a durability warning, not a translation
                        # failure.  Keeping it out of ``error`` matters:
                        # the HUD deliberately replaces errored translations
                        # with "Translation unavailable".  The dedicated bit
                        # lets it keep the completed text visible while making
                        # the unsaved/retrying state explicit.
                        "translation_unsaved": True,
                    }
                )
            emit(
                error_message(
                    "final_result_persistence_failed", "Final result could not be saved"
                )
            )
            emit(
                {
                    "type": "session_state",
                    "state": "complete_degraded",
                    "phase": "final_mt",
                    "completed": 0,
                    "total": 1,
                    "detail": str(e),
                    "recoverable": True,
                }
            )
            return False
        except TranslationError as e:
            print(f"[translate] error: {e}")
            emit(
                {
                    "type": "translation",
                    "id": uid,
                    "translation": "",
                    "error": "Translation unavailable",
                    "done": True,
                }
            )
            self._note_mt_exception(e, job, loop)
            return False
        except Exception as e:
            if persistence_stage and isinstance(e, (OSError, sqlite3.Error)):
                # The public authoritative-result helpers normally normalize
                # storage faults, but SQLite FULL/BUSY and ENOSPC can escape
                # from deeper transaction/event/count seams. A model result
                # already exists at this point, so preserve it on screen and
                # keep the durable admission unresolved exactly like the
                # typed SessionPersistenceError path.
                _log_persistence_failure("raw authoritative result", e)
                if last_partial and not is_untranslated_final(
                    text, last_partial, direction
                ):
                    emit(
                        {
                            "type": "translation",
                            "id": uid,
                            "translation": last_partial,
                            "done": True,
                            "provisional": True,
                            "recoverable": True,
                            "translation_unsaved": True,
                        }
                    )
                emit(
                    error_message(
                        "final_result_persistence_failed",
                        "Final result could not be saved",
                    )
                )
                emit(
                    {
                        "type": "session_state",
                        "state": "complete_degraded",
                        "phase": "final_mt",
                        "completed": 0,
                        "total": 1,
                        "detail": str(e),
                        "recoverable": True,
                    }
                )
                return False
            print(f"[translate] unexpected error: {e}")
            emit(
                {
                    "type": "translation",
                    "id": uid,
                    "translation": "",
                    "error": "Translation unavailable",
                    "done": True,
                }
            )
            self._note_mt_exception(e, job, loop)
            return False


# MOD.001 (Wave 5 module decomposition): imported here -- immediately above
# SidecarServer, deliberately AFTER DurableSessionRecorder/Pipeline/
# SessionRecorder and every module-level constant protocol_handlers.py needs
# are already defined -- rather than up with the rest of this file's imports.
# protocol_handlers.py reads main.py's namespace back via a bound reference
# (see bind_main_module below), not a plain `import main`: this file is
# normally launched directly (`python3 sidecar/main.py`), in which case
# Python runs it as "__main__" and never registers it under sys.modules
# ["main"] at all -- a bare `import main` from protocol_handlers.py would
# then import this file a SECOND time under the separate name "main",
# re-running everything above (including this very import) against a
# partially-initialized module. `sys.modules[__name__]` is always correct
# instead, whether that name is "__main__" or "main" (the latter is what
# every test in sidecar/tests/ uses, via `import main`/`from main import
# ...`). See protocol_handlers.py's module docstring for the full
# rationale, including why `_main._RECORDER` is read live off the bound
# module object there instead of via a plain `from main import _RECORDER`
# snapshot.
import protocol_handlers
import generated_protocol

protocol_handlers.bind_main_module(sys.modules[__name__])
import job_scheduler

job_scheduler.bind_main_module(sys.modules[__name__])


# A startup directory cursor owns at most this many names/work items between
# event-loop yields.  The number is intentionally code-owned rather than an
# environment knob: it is a responsiveness invariant, not a deployment
# tuning surface.  A single session can still contain substantial recovery
# work; keeping each batch small bounds cancellation delay to one session and
# prevents archive-sized ``listdir``/``sorted`` allocations on the socket path.
_STARTUP_SCAN_BATCH_ENTRIES = 16
# Deferred archive hygiene is deliberately more conservative than the
# crash-critical scan.  Its workers can open journals, walk a session tree or
# delete an expired session; admitting sixteen of those in one thread handoff
# made the name cursor look bounded while the actual unit of work was not.
# One session per handoff gives capture a scheduling/checkpoint opportunity
# between every independently-owned archive directory.
_STARTUP_MAINTENANCE_BATCH_ENTRIES = 1

# Model admission is not authority for notes/permission/retention hygiene.  A
# wedged model loader must therefore not hide that work forever.  This is only
# a deferral window (maintenance remains capture-aware below), not a model
# timeout and never cancels the loader.
_STARTUP_MAINTENANCE_MODEL_WAIT_SECONDS = 5.0

# Per-session ceilings for automatic, non-critical startup work.  Crossing a
# ceiling does not relabel the work complete: the maintenance status records a
# pending item for explicit/manual or later idle handling.  Crash-critical
# recovery intentionally does not use these ceilings; it keeps capture fenced
# and reports ``recovering`` until the old recording authority is safe.
_STARTUP_NOTES_MAX_SOURCE_BYTES = 8 * 1024 * 1024
_STARTUP_RETENTION_MAX_SESSION_ENTRIES = 4096
_STARTUP_RETENTION_MAX_SESSION_BYTES = 1024 * 1024 * 1024
_STARTUP_TREE_COST_SLICE_ENTRIES = 64


def _next_startup_scan_batch(scanner, limit: int) -> tuple[str, ...]:
    """Read one plain-name batch from an open ``os.scandir`` iterator."""
    names: list[str] = []
    while len(names) < limit:
        try:
            entry = next(scanner)
        except StopIteration:
            break
        name = entry.name
        if (
            isinstance(name, str)
            and name
            and os.path.basename(name) == name
            and name not in {".", ".."}
        ):
            names.append(name)
    return tuple(names)


async def _run_startup_directory_batches(
    root: str,
    worker,
    *,
    before_batch=None,
    batch_entries: int = _STARTUP_SCAN_BATCH_ENTRIES,
    worker_uses_anchored_root: bool = False,
) -> tuple[int, int]:
    """Run one bounded worker cooperatively over an anchored directory.

    Directory enumeration and each bounded unit of filesystem work run away
    from the WebSocket event loop.  No archive-wide name list is retained.
    Crash-critical workers opt into ``worker(anchored_root, names)``; ordinary
    maintenance workers retain the historical ``worker(names)`` call shape.
    The return value is ``(entries_seen, worker_result_total)``.
    """
    if (
        not isinstance(batch_entries, int)
        or isinstance(batch_entries, bool)
        or batch_entries <= 0
        or batch_entries > _STARTUP_SCAN_BATCH_ENTRIES
    ):
        raise ValueError("startup scan batch_entries is outside its fixed bound")
    try:
        root_descriptor, root_identity, anchored_children = (
            await asyncio.to_thread(
                session_recovery._open_recovery_directory, root)
        )
    except (FileNotFoundError, NotADirectoryError):
        return 0, 0
    if worker_uses_anchored_root and anchored_children:
        try:
            descriptor_root = await asyncio.to_thread(
                session_recovery._descriptor_recovery_path,
                root_descriptor,
                root_identity,
            )
            # A trailing final ``.`` makes Linux procfs fd paths present as
            # real directories to lstat/no-follow users while preserving the
            # retained-fd authority. macOS normally resolves this to /.vol.
            worker_root = descriptor_root + os.sep + "."
        except BaseException:
            os.close(root_descriptor)
            raise
    else:
        # On Windows _open_recovery_directory retains a CreateFileW handle
        # without FILE_SHARE_DELETE, so this pathname cannot be replaced for
        # the descriptor's lifetime. Ordinary read-only maintenance workers
        # retain their existing API and receive no root argument below.
        worker_root = root
    try:
        scanner = await asyncio.to_thread(
            os.scandir,
            root_descriptor if os.scandir in os.supports_fd else root,
        )
    except BaseException:
        os.close(root_descriptor)
        raise
    seen = 0
    total = 0
    try:
        while True:
            names = await asyncio.to_thread(
                _next_startup_scan_batch,
                scanner,
                batch_entries,
            )
            if not names:
                break
            if before_batch is not None:
                await before_batch()
            if worker_uses_anchored_root:
                result = await asyncio.to_thread(worker, worker_root, names)
            else:
                result = await asyncio.to_thread(worker, names)
            # Descriptor authority prevents redirection during the worker.
            # The canonical pathname is also an admission invariant: if it
            # was replaced, do not publish capture-ready against an unscanned
            # root even though the retained original was recovered safely.
            await asyncio.to_thread(
                session_recovery._assert_recovery_directory_descriptor,
                root_descriptor,
                root_identity,
            )
            await asyncio.to_thread(
                session_recovery._assert_recovery_directory,
                root,
                root_identity,
            )
            seen += len(names)
            if isinstance(result, int) and not isinstance(result, bool):
                total += result
            # An explicit scheduling point remains useful with eager/fake
            # ``to_thread`` implementations in deterministic tests.
            await asyncio.sleep(0)
        # Empty roots have no worker boundary at which to run the checks
        # above. They still must name the directory that was scanned before
        # capture-ready can be published.
        await asyncio.to_thread(
            session_recovery._assert_recovery_directory_descriptor,
            root_descriptor,
            root_identity,
        )
        await asyncio.to_thread(
            session_recovery._assert_recovery_directory,
            root,
            root_identity,
        )
    finally:
        try:
            await asyncio.to_thread(scanner.close)
        finally:
            os.close(root_descriptor)
    return seen, total


class _StartupTreeCostCursor:
    """Metadata-only, resumable cost scan for one private session tree.

    ``advance`` inspects at most ``limit`` directory entries.  It never reads
    file contents and never follows symlinks.  Holding the open scandir
    iterators makes progress monotonic without rebuilding an archive-sized
    pathname list between cooperative event-loop turns.
    """

    def __init__(self, root: str):
        self.root = root
        self.entries = 0
        self.bytes = 0
        self._stack = []
        try:
            metadata = os.lstat(root)
            if stat.S_ISDIR(metadata.st_mode) and not stat.S_ISLNK(metadata.st_mode):
                self._stack.append(os.scandir(root))
            elif stat.S_ISREG(metadata.st_mode):
                self.entries = 1
                self.bytes = int(metadata.st_size)
        except OSError:
            pass

    def advance(self, limit: int) -> bool:
        inspected = 0
        while self._stack and inspected < limit:
            scanner = self._stack[-1]
            try:
                entry = next(scanner)
            except StopIteration:
                scanner.close()
                self._stack.pop()
                continue
            except OSError:
                scanner.close()
                self._stack.pop()
                continue
            inspected += 1
            self.entries += 1
            try:
                metadata = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISREG(metadata.st_mode):
                self.bytes += int(metadata.st_size)
            elif stat.S_ISDIR(metadata.st_mode) and not entry.is_symlink():
                try:
                    self._stack.append(os.scandir(entry.path))
                except OSError:
                    continue
        return not self._stack

    def close(self) -> None:
        while self._stack:
            try:
                self._stack.pop().close()
            except OSError:
                pass


async def _bounded_startup_tree_cost(
    root: str,
    *,
    before_slice,
    max_entries: int,
    max_bytes: int,
) -> tuple[bool, int, int]:
    """Return ``(within_budget, entries, bytes)`` with bounded scan slices."""
    cursor = _StartupTreeCostCursor(root)
    try:
        while True:
            if cursor.entries > max_entries or cursor.bytes > max_bytes:
                return False, cursor.entries, cursor.bytes
            await before_slice()
            done = await asyncio.to_thread(
                cursor.advance, _STARTUP_TREE_COST_SLICE_ENTRIES)
            if done:
                return (
                    cursor.entries <= max_entries and cursor.bytes <= max_bytes,
                    cursor.entries,
                    cursor.bytes,
                )
            await asyncio.sleep(0)
    finally:
        await asyncio.to_thread(cursor.close)


def _startup_permission_identity(
    metadata: os.stat_result,
) -> tuple[int, int]:
    return int(metadata.st_dev), int(metadata.st_ino)


def _open_windows_startup_permission_descriptor(
    path: str, *, directory: bool,
) -> int:
    """Pin one Windows entry without granting rename/delete sharing."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    flags = 0x00200000  # FILE_FLAG_OPEN_REPARSE_POINT
    if directory:
        flags |= 0x02000000  # FILE_FLAG_BACKUP_SEMANTICS
    handle = kernel32.CreateFileW(
        path,
        0x80000000,  # GENERIC_READ
        0x00000003,  # FILE_SHARE_READ | FILE_SHARE_WRITE; never DELETE
        None,
        3,  # OPEN_EXISTING
        flags,
        None,
    )
    invalid = wintypes.HANDLE(-1).value
    if handle == invalid:
        raise OSError(
            ctypes.get_last_error(),
            "could not anchor startup permission entry",
        )
    try:
        return msvcrt.open_osfhandle(handle, os.O_RDONLY)
    except BaseException:
        kernel32.CloseHandle(handle)
        raise


def _chmod_startup_permission_descriptor(
    descriptor: int,
    path: str,
    mode: int,
    *,
    pathname_mutation_guarded: bool,
) -> None:
    """Change only the already-validated entry, never a later pathname."""
    # Even a no-op chmod changes ctime on macOS. The capture owner includes
    # that timestamp in its integrity check through the final descriptor close.
    if stat.S_IMODE(os.fstat(descriptor).st_mode) == mode:
        return
    fchmod = getattr(os, "fchmod", None)
    if callable(fchmod):
        fchmod(descriptor, mode)
        return
    if os.chmod in os.supports_fd:
        os.chmod(descriptor, mode)
        return
    if pathname_mutation_guarded:
        # Windows' retained handle omitted FILE_SHARE_DELETE, so the path
        # cannot be renamed/replaced between the identity check and chmod.
        os.chmod(path, mode)
        return
    raise OSError("descriptor-relative chmod is unavailable")


class _StartupPermissionCursor:
    """Incremental identity-anchored permission repair."""

    def __init__(self, root: str, *, recursive: bool):
        self._stack = []
        self.remediated = 0
        self.failed = 0
        self.recursive = recursive
        try:
            descriptor, identity, anchored_children = (
                session_recovery._open_recovery_directory(root)
            )
            scanner = os.scandir(
                descriptor if os.scandir in os.supports_fd else root)
        except (OSError, SessionPersistenceError) as exc:
            if not isinstance(exc, FileNotFoundError) or "descriptor" in locals():
                self.failed += 1
            if "descriptor" in locals():
                try:
                    os.close(descriptor)
                except OSError:
                    pass
            return
        self._stack.append(
            (descriptor, identity, root, scanner, anchored_children))
        try:
            _chmod_startup_permission_descriptor(
                descriptor,
                root,
                0o700,
                pathname_mutation_guarded=not anchored_children,
            )
            self.remediated = 1
        except OSError:
            # A root-mode failure must not suppress repair of independently
            # accessible descendants; every entry remains best-effort.
            self.failed += 1

    @staticmethod
    def _entry_metadata(
        parent_descriptor: int, parent_path: str, name: str,
    ) -> os.stat_result:
        if os.stat in os.supports_dir_fd:
            return os.stat(
                name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
        return os.lstat(os.path.join(parent_path, name))

    @staticmethod
    def _open_file(
        parent_descriptor: int,
        parent_path: str,
        name: str,
        expected_identity: tuple[int, int],
    ) -> tuple[int, bool]:
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        flags |= getattr(os, "O_NONBLOCK", 0)
        path = os.path.join(parent_path, name)
        if os.open in os.supports_dir_fd:
            descriptor = os.open(name, flags, dir_fd=parent_descriptor)
            guarded = False
        elif os.name == "nt":
            descriptor = _open_windows_startup_permission_descriptor(
                path, directory=False)
            guarded = True
        else:
            raise OSError("anchored startup permission open is unavailable")
        try:
            metadata = os.fstat(descriptor)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or int(getattr(metadata, "st_reparse_tag", 0) or 0) != 0
                or _startup_permission_identity(metadata) != expected_identity
            ):
                raise OSError("startup permission entry identity changed")
            return descriptor, guarded
        except BaseException:
            os.close(descriptor)
            raise

    def advance(self, limit: int) -> bool:
        inspected = 0
        while self._stack and inspected < limit:
            (
                parent_descriptor,
                parent_identity,
                parent_path,
                scanner,
                _parent_anchored_children,
            ) = self._stack[-1]
            try:
                entry = next(scanner)
            except StopIteration:
                scanner.close()
                os.close(parent_descriptor)
                self._stack.pop()
                continue
            except OSError:
                self.failed += 1
                scanner.close()
                os.close(parent_descriptor)
                self._stack.pop()
                continue
            inspected += 1
            name = entry.name
            if (
                not isinstance(name, str)
                or not name
                or os.path.basename(name) != name
                or name in {".", ".."}
            ):
                continue
            entry_path = os.path.join(parent_path, name)
            try:
                metadata = self._entry_metadata(
                    parent_descriptor, parent_path, name)
                if (
                    stat.S_ISLNK(metadata.st_mode)
                    or int(getattr(metadata, "st_reparse_tag", 0) or 0) != 0
                ):
                    continue
                identity = _startup_permission_identity(metadata)
                if stat.S_ISDIR(metadata.st_mode):
                    child_descriptor, child_identity, anchored_children = (
                        session_recovery._open_recovery_child_directory(
                            parent_path,
                            parent_descriptor,
                            parent_identity,
                            name,
                            expected_identity=identity,
                        )
                    )
                    try:
                        try:
                            _chmod_startup_permission_descriptor(
                                child_descriptor,
                                entry_path,
                                0o700,
                                pathname_mutation_guarded=not anchored_children,
                            )
                            self.remediated += 1
                        except OSError:
                            self.failed += 1
                        if self.recursive:
                            child_scanner = os.scandir(
                                child_descriptor
                                if os.scandir in os.supports_fd
                                else entry_path
                            )
                            self._stack.append((
                                child_descriptor,
                                child_identity,
                                entry_path,
                                child_scanner,
                                anchored_children,
                            ))
                            child_descriptor = -1
                    finally:
                        if child_descriptor >= 0:
                            os.close(child_descriptor)
                elif stat.S_ISREG(metadata.st_mode):
                    descriptor, guarded = self._open_file(
                        parent_descriptor, parent_path, name, identity)
                    try:
                        _chmod_startup_permission_descriptor(
                            descriptor,
                            entry_path,
                            0o600,
                            pathname_mutation_guarded=guarded,
                        )
                        self.remediated += 1
                    finally:
                        os.close(descriptor)
            except OSError:
                self.failed += 1
                continue
        return not self._stack

    def close(self) -> None:
        while self._stack:
            descriptor, _identity, _path, scanner, _anchored = (
                self._stack.pop())
            try:
                scanner.close()
            except OSError:
                pass
            try:
                os.close(descriptor)
            except OSError:
                pass


async def _remediate_startup_permissions_bounded(
    root: str, *, before_slice, recursive: bool = True,
) -> int:
    """Repair a whole tree in fixed entry slices with capture checkpoints."""
    cursor = _StartupPermissionCursor(root, recursive=recursive)
    try:
        while True:
            await before_slice()
            done = await asyncio.to_thread(
                cursor.advance, _STARTUP_TREE_COST_SLICE_ENTRIES)
            if done:
                if cursor.failed:
                    raise SessionPersistenceError(
                        f"startup permission repair failed for {cursor.failed} entries")
                return cursor.remediated
            await asyncio.sleep(0)
    finally:
        await asyncio.to_thread(cursor.close)


class SidecarServer(
    protocol_handlers.ProtocolHandlerMixin,
    session_recovery.SessionRecoveryMixin,
    job_scheduler.JobSchedulerMixin,
):
    def __init__(
        self, *, trace_path: Path | None = None, trace_boot: str | None = None,
        cue_deliverables: bool = False,
        screen_names: bool = False,
        meeting_memory_chat: bool = False,
        term_learning: bool = False,
        replay_listener: Socket | None = None,
    ):
        self._replay_listener = replay_listener
        self._startup_phase_ns = {
            "sidecar_import_origin": _SIDECAR_IMPORT_ORIGIN_NS,
            "server_init_start": time.monotonic_ns(),
        }
        print("[sidecar] Initializing...")
        self._trace_scheduler = trace_path is not None
        if trace_path is not None:
            _init_span_tracer(trace_path, trace_boot)
        self.active_recorder = _RECORDER
        # D0.008/D0.009/D0.010 live wiring, opt-in behind session_v3_mirror=true.
        # `create_supervisor()` returns None on the default format, and every
        # `self._v3` call site in protocol_handlers/session_recovery is a bare
        # `is not None` check, so with the flag unset nothing in the v3 layer
        # is constructed, opened or executed. The supervisor is per SERVER
        # because the property D0.010 asserts spans sessions (meeting A's
        # finalizer is still open while meeting B records); the per-SESSION
        # state lives on a mirror attached to each recorder, below.
        self._v3 = session_v3_bridge.create_supervisor()
        if self._v3 is not None:
            self._v3.attach(self.active_recorder)
        # Background tasks are keyed by the immutable session ID.  Keeping a
        # strong reference here makes finalization observable and idempotent;
        # each task owns the recorder that was detached at that session's seal.
        self._session_finalizers: dict[str, asyncio.Task] = {}
        self._sealed_sessions: set[str] = set()
        # RE_AUDIT_2026-07-27 P1 finding 1: the Stop handler returns as soon
        # as the session is durably sealed; retiring the old pipeline(s) and
        # building the fresh one the next session needs happens in this
        # tracked background task instead of blocking the WebSocket
        # connection's read loop. See _finish_stop_teardown / handle_command.
        self._stop_teardown_task: asyncio.Task | None = None
        self._processing_policy_transition_task: asyncio.Task | None = None
        self._processing_policy_transition_error = None
        self._processing_policy_owners = ()
        # Start/Stop identity, context revision, recorder admission and pipeline
        # binding are one lifecycle transaction across all WebSocket clients.
        self._session_lifecycle_lock = asyncio.Lock()
        self.auth_token = get_startup_context().transport.sidecar_token
        if not self.auth_token:
            self.auth_token = secrets.token_urlsafe(32)
            print(
                "[sidecar] No launcher token supplied — generated a private "
                "ephemeral token. Supply transport in MALBIT_STARTUP_CONTEXT "
                "for a manual authenticated client.",
                file=sys.stderr,
            )
        self.engine = translation_engine()
        # The start command can set a primary language for a single meeting.
        self.primary_lang = get_config().source_lang
        # G7 fix (meeting-upgrade-plan U3): the frontend has always sent
        # `mode` on the "start" message but it was received and discarded.
        # Stored here so Pipeline/dual-capture logic can tell meeting mode
        # apart from presentation/online (e.g. gate MALBIT_MEETING_DUAL routing,
        # channel-based speaker attribution).
        self.mode = "presentation"
        self._primary_capture_channel: str | None = None
        self._stopping_session: str | None = None

        # Lightweight, fast-to-construct dependencies are loaded eagerly.
        self.term_engine = TerminologyEngine()
        print("[sidecar] Terminology engine loaded")

        self.speaker_tracker = SpeakerTracker()
        print("[sidecar] Speaker tracker initialized")

        # The heavy STT model (and the Pipeline that depends on it) are loaded
        # AFTER the WS server is listening — see _load_model(). The first-run
        # Whisper download is ~1.5GB and must never block the port from opening,
        # and a load failure must not crash the process.
        self.stt = None
        self.pipeline = None
        self.model_ready = False
        self.model_error: str | None = None
        self.translation_unavailable = False
        # Which human text the sticky translation banner last used, so a client
        # connecting mid-outage replays the same cause-specific message instead
        # of the generic "run ollama pull" advice (2026-08-24).
        self.translation_unavailable_error = _ollama_error(selected_llm_model())
        # R-14: how long the MT lane took to become genuinely usable (Ollama
        # reachable + model present + prefill warm). None until startup gets
        # there; reported alongside time-to-first-translation.
        self._mt_warm_ms: float | None = None
        # R-15: held so a failure in _load_model's post-model_ready tail cannot
        # vanish with a garbage-collected Task.
        self._load_task = None
        # Socket readiness and capture readiness are deliberately separate.
        # The server binds first and reports ``recovering`` while the bounded
        # crash-recovery cursor examines old sessions.  A new recorder is not
        # admitted until that pass is complete, so it cannot race a previous
        # process's unfinished session; model loading begins immediately after
        # the fence opens and may still overlap a capture-only session.
        self._startup_recovery_task = None
        self._startup_maintenance_task = None
        self._startup_maintenance_status = {
            "state": "not_started",
            "pending": [],
            "errors": [],
        }
        # Constructor-only test/embedding users historically exercise command
        # handlers without running ``start()``. The production fence is armed
        # synchronously at the top of ``start()``, before the listener exists,
        # so no network client can observe this constructor default.
        self._startup_recovery_ready = True
        self._startup_recovery_error: str | None = None
        # M-30: tracked separately from the primary loader.  It is scheduled
        # only after the whole user-facing lane is truthfully ready, so the
        # optional second-channel warmup cannot extend cold-start readiness.
        self._system_stt_prewarm_task = None
        # status broadcast to clients on connect: ``recovering`` (socket is
        # responsive, capture fenced) -> ``loading`` (capture available) ->
        # ``ready``/``error`` (processing lane outcome).
        self.status = "loading"

        # U3 (meeting-upgrade-plan): dual mic+system capture, gated behind
        # MALBIT_MEETING_DUAL (default ON as of the 2026-07-08 fixup — see
        # SONNET_FIXUP_PLAN_2026-07-08.md B1; the frontend has started BOTH
        # capture binaries in meeting mode since U1, so the sidecar's
        # default must actually run them as two channels or it corrupts the
        # primary pipeline by interleaving unrelated audio — see
        # _route_frame). `_conn_sources` tracks which sources currently have
        # a live WS connection (populated by "hello" messages in handler());
        # a session only runs dual when meeting mode is active AND both
        # "mic" and "system" are connected. `pipeline_system` is created
        # lazily (once) on the first dual session and reused across
        # start/stop cycles like `pipeline` itself, so repeat meetings don't
        # pay a second model-warmup cost every time. `_dual_active` records
        # whether the CURRENT recording session is actually running dual, so
        # stop()/ingest() routing agree with what start() decided even if
        # env/connections change mid-session.
        self.pipeline_system = None
        self._conn_sources: set = set()
        self._capture_v3_sources: set[str] = set()
        self._capture_protocol_states: dict[object, CaptureProtocolV3StateMachine] = {}
        # Immutable WebSocket role authority. Helpers are published into the
        # non-observer set before hello/admission can touch shared capture
        # state, so even a rejected/stale helper cannot masquerade as a HUD or
        # later downgrade into the legacy/UI command surface.
        self._connection_roles: dict[object, str] = {}
        self._non_observer_connections: set[object] = set()
        self._connection_audio_sources: dict[object, str] = {}
        self._capture_recv_queues: dict[object, object] = {}
        self._capture_recv_consumers: dict[object, asyncio.Task] = {}
        self._capture_recv_producers: dict[object, asyncio.Task] = {}
        # Stop cancellation is first-wins per receive owner. A retry while the
        # original consumer still owns an active lease must not inject a second
        # cancellation that abandons the in-flight canonical write.
        self._capture_recv_cancel_requested: set[object] = set()
        self._capture_recv_cutoff: set[object] = set()
        # Sole in-process capture authority. Lane guards and exact-token
        # terminals are published before shared admission and mutated in place
        # at ambiguity/EOS boundaries; the older sets/maps below are projections.
        self._capture_authority_registry = protocol_handlers.CaptureAuthorityRegistry()
        # A receipt ambiguity poisons the shared canonical lane across helper
        # reconnect epochs. Only recorder rotation/new-session admission or an
        # explicit verified helper reconciliation may release it.
        self._capture_lane_fences: set[tuple[str, str]] = set()
        self._capture_owner_state = "idle"
        self._draining_capture_tokens: set[tuple[object, str, int]] = set()
        # Owners revoked locally at OWNER_FROZEN while their TCP socket may
        # remain open after a lost EOS ACK. Their eventual handler finally must
        # not remove a newer generation's source registration.
        self._retired_capture_owners: set[object] = set()
        self._capture_admission = CaptureProtocolV3Admission()
        self._capture_expected: set[str] = set()
        self._capture_accepted: set[str] = set()
        self._recording_announced_session: str | None = None
        # 2026-07-31: watchdogs that seal a session whose capture helpers all
        # vanished without a Stop (see _schedule_orphan_watchdog). Keyed by
        # session_id so a session can only ever have one in flight.
        self._orphan_watchdogs: dict[str, object] = {}
        # 2026-08-06 (R-2): the observer-side twin — a bounded window for the
        # HUD to reconnect before its absence seals the meeting. Same keying
        # rule: one in flight per session, so repeated drops cannot extend it.
        self._observer_watchdogs: dict[str, object] = {}
        # Capture authorization is independent from heavyweight model
        # availability.  A Start received while Whisper is loading/failing
        # creates the durable session immediately and authorizes the native
        # helpers; frames are written straight to canonical PCM until the
        # authoritative pipeline can be admitted.
        self._capture_only_active = False
        self._capture_only_channels: set[str] = set()
        self._capture_pipeline_detail: str | None = None
        self._capture_eos: dict[str, dict] = {}
        self._capture_eos_by_token: dict[tuple[str, str, int], dict] = {}
        # Helper capability and reverse-EOS delivery are generation-scoped.
        # Stop uses these projections only to decide whether a macOS helper's
        # delayed unclean ledger needs a bounded readiness grace before the
        # single authoritative spool reconciliation.
        self._capture_helper_backends: dict[tuple[str, str, int], str] = {}
        self._capture_eos_ack_delivered: set[tuple[str, str, int]] = set()
        self._capture_eos_events = {
            "mic": asyncio.Event(),
            "system": asyncio.Event(),
        }
        # Session-scoped transport evidence. ``raw_accepted_samples`` counts
        # protocol-v3 PCM payload samples after identity/state validation but
        # before AudioTimeline trim/pad; it therefore shares neither the
        # helper's epoch-relative end-offset coordinate nor the durable
        # recorder's aligned coordinate. Keeping all three explicit prevents
        # another invalid helper-vs-durable comparison at Stop. The first
        # capture_started timestamp supports a wall-time coverage invariant:
        # a live PID that emits seven seconds into a 28-minute meeting is an
        # authoritative capture failure, not merely an ASR fault.
        self._capture_raw_accepted_samples: dict[str, int] = {}
        self._capture_channel_started_ns: dict[str, int] = {}
        self._capture_gap_stats: dict[str, dict[str, int]] = {}
        self._capture_v3_session_channels: set[str] = set()
        # Exact generation-owned intervals for channels that are currently
        # capture-only. Each record binds session + recorder object + starting
        # canonical sample, so disjoint capture-only periods can never be
        # conflated with audio already processed live.
        self._capture_only_intervals: dict[str, dict] = {}
        # Completed Stop observations remain available until the next Start so
        # retries of the same session cannot wait again or invent a different
        # end-offset verdict.
        self._capture_stop_observations: dict[str, dict[str, dict]] = {}
        self._capture_faults: list[str] = []
        # True only while every fault recorded this session is a client-
        # declared, protocol-compliant, correctly-padded discontinuity (see
        # _fault_is_declared_discontinuity). Any EOS timeout, end-offset
        # mismatch, dropped-chunk report, or unflagged/unreported gap flips
        # this to False for the rest of the session -- it never flips back
        # until the next "start" resets it.
        self._capture_fault_all_declared: bool = True
        self._capture_stream_epochs: dict[str, int] = {}
        self._audio_timeline = AudioTimeline(
            sample_rate=SAMPLE_RATE,
            deadband_samples=CAPTURE_ALIGN_DEADBAND_SAMPLES,
            no_drop=CAPTURE_ALIGN_NO_DROP,
        )
        self._dual_active = False
        # RE_AUDIT_2026-07-27 ("automatic mode detection is not signal
        # detection"): mode itself stays a pure user declaration (see
        # capturePlanForDeclaredMode on the frontend and _dual_active above) —
        # this is a SEPARATE, additive check on the system channel's actual,
        # measured audio energy WITHIN an already-declared-and-admitted dual
        # session, never a gate on whether that session is allowed to start.
        # `_system_signal_monitor` is (re)armed by _reset_system_signal_monitor
        # every time `_dual_active` is (re)computed at "start"; it stays None
        # (feature off) whenever the session
        # isn't genuinely dual, in which case _should_ingest_system_audio
        # always returns True — byte-identical to behavior before this
        # existed. Leading digital silence stays recorded and the first
        # nonzero system frame goes directly to speech detection.
        self._system_signal_monitor: SystemSignalMonitor | None = None
        self._system_signal_active = True
        self._system_signal_downgrade_logged = False
        # Wave 2 (RE_AUDIT_2026-07-27 macOS session-barrier finding): absolute
        # monotonic deadline until which a late "system" hello may still
        # upgrade the CURRENT session to dual (see MEETING_DUAL_LATE_JOIN_
        # GRACE_SEC above). 0.0 means no session is currently waiting on a
        # late-join decision -- time.monotonic() is always > 0, so the
        # "hello" handler's `< self._dual_pending_deadline` check is always
        # False by default.
        self._dual_pending_deadline = 0.0
        # P0-8 (Jul 21 FOLLOW-UP audit): server-owned session identity. Minted on
        # each FRESH start and reported on every (re)connect so a client can tell
        # "the server is already in session S — resume/observe" from "no session —
        # safe to start", instead of inferring it from the generic ready status
        # (which stays "ready" while recording). Monotonic seq guards ordering.
        self.session_id: str | None = None
        self.session_seq = 0
        # Runtime-only. Sensitive attendee/program terms are never serialized;
        # each recorder/pipeline/job instead holds its own frozen in-memory
        # snapshot for the duration of the session work it owns.
        self._meeting_hotword_context = None
        # B1 fixup: true once we've logged that a system-audio connection's
        # frames are being dropped this session (dual inactive) — printed
        # once, not once-per-frame. Reset alongside _dual_active on "start".
        self._dropped_system_frame_logged = False
        # B3 fixup (SONNET_FIXUP_PLAN_2026-07-08.md): the system channel's
        # StreamingSTT, built off-loop during _load_model()'s normal
        # "loading" phase (see there) instead of inline in the "start"
        # handler, which used to block the WHOLE WS server (every client,
        # every audio frame) for the several seconds a warmup decode takes,
        # right at the moment the user presses Start. Consumed (set back to
        # None) the first time a dual session actually needs it.
        self._system_stt_prewarmed = None
        # One generation-checked commit lane for warm Start, late system hello,
        # and post-ready prewarm. Heavy model construction may overlap Stop,
        # but only one exact current generation can ever attach a secondary.
        self._system_activation_lock = asyncio.Lock()
        self._system_activation_task: asyncio.Task | None = None
        # P0-8 (Jul 21 audit): graceful-shutdown state. Real values are set
        # by start() once the async server loop actually runs; the None/
        # False defaults here just make _handle_shutdown_signal safe to
        # reason about if a signal somehow arrived before that.
        self._shutdown_future = None
        self._shutting_down = False
        # U11: construct the cross-stream echo gate before capture starts.
        # It is only consulted in dual-channel sessions.
        self._echo_gate = EchoGate()
        self._cross_channel_dedup = CrossChannelDedup()
        self._audio_dsp = AudioDsp.staged()
        # B4 fixup (SONNET_FIXUP_PLAN_2026-07-08.md): serializes BOTH
        # channels' mlx-whisper decode calls onto one Metal GPU. A
        # Pipeline.__init__ comment previously claimed this was already
        # impossible because "both channels' _stt_loop run as awaited
        # coroutines on the same event loop" — that's wrong: while channel
        # A awaits its asyncio.to_thread(decode), the event loop is free to
        # run channel B's coroutine, which starts a SECOND concurrent
        # to_thread decode. See Pipeline._locked_stt for the actual
        # enforcement (acquired ON THE WORKER THREAD inside the to_thread
        # call, so waiting for it never blocks the event loop itself).
        self.stt_gpu_lock = threading.Lock()
        self._local_mlx_lock = threading.Lock()
        self.resource_arbiter = ResourceArbiter(
            enabled=True,
            # M-57: signed-profile-only, default-off experiment.  The arbiter
            # itself enforces the exact FINAL_ASR + FINAL_MT pair; this merely
            # exposes the release-controlled switch to the live scheduler.
            dual_slot=False,
            # 2026-12-18: the next caption's recognition starts beside the
            # previous utterance's running translation instead of waiting it
            # out (measured: ASR 5-6 s behind a 1-4 s translation chain).
            asr_beside_mt=True,
            speech_active=self._speech_active,
            recording_active=lambda: bool(
                getattr(self, "_capture_start_pending", 0)
                or getattr(self, "_capture_only_active", False)
                or any(
                    pipeline is not None and getattr(pipeline, "recording", False)
                    for pipeline in (self.pipeline, self.pipeline_system)
                )
            ),
        )
        self.resource_snapshot = {
            # Unknown is evidence; nominal is a measurement. Never invent a
            # healthy thermal reading before the native monitor reports one.
            "thermal_state": "unknown",
            "low_power_mode": None,
            "power_source": None,
            "memory_pressure": None,
            "available_physical_memory": None,
            "swap_bytes": None,
        }
        self.resource_monitor = ResourceMonitor(self._on_resource_sample)
        self._post_job_task = None
        # END_OF_MEETING_UX §2.2: dedup key for the last `blocked`
        # post_job_update broadcast, so the 15s poll doesn't spam one on
        # every tick while still-ineligible. Reset to None whenever a job
        # actually runs or no deferred candidate remains.
        self._last_blocked_broadcast = None
        # F4 §3.2: lets _post_job_loop wake immediately on Stop instead of
        # waiting up to 15s for the next poll, and opens the eager window
        # (EAGER_WINDOW_SEC after this timestamp, finalize+summary first).
        # -inf so a freshly-started sidecar with no Stop yet
        # is correctly outside any eager window.
        self._post_job_wakeup = asyncio.Event()
        self._last_stop_monotonic = float("-inf")
        self._summary_after_stop: str | None = None
        # Newest stopped meeting: its post-jobs outrank older sessions' leftovers.
        self._last_stopped_session: str | None = None
        # F2 §5.8g: {session_id: monotonic deadline} for the minutes hot
        # window -- a bounded, user-initiated priority window for "minutes",
        # armed in
        # _finalize_detached_session only when MALBIT_POST_MINUTES=1.
        self._minutes_hot: dict = {}

        self.clients: set = set()
        self.loop = None
        self._screen_names = screen_names
        self._meeting_memory_chat = meeting_memory_chat
        self._term_learning = term_learning
        self._cue_deliverables = cue_deliverables
        self._init_health_state()

    # M1.012 -- longest prefix span handed to one finalize job. The disk-backed
    # finalize path decodes a span in one Whisper call, so an unbounded prefix
    # (a user who leaves Start pressed through a very slow first model load)
    # would become a single enormous decode. Split into windows instead.
    CAPTURE_PREFIX_WINDOW_SEC = float(
        '30'
    )

    def _journal_capture_recovery_ranges(
        self,
        end_counts: dict,
        *,
        start_counts: dict | None = None,
        session_id: str | None = None,
        recorder=None,
        window_samples: int | None = None,
    ) -> dict:
        """Durably own exact unprocessed canonical ranges.

        The deterministic utterance id makes a Stop retry (or a crash/retry
        between journaling and seal) idempotent in the pending-final reader.
        ``covered_end`` advances only through contiguous successful windows;
        a later successful row can never hide an earlier gap.
        """
        recorder = recorder if recorder is not None else self.active_recorder
        session_id = session_id if session_id is not None else self.session_id
        start_counts = dict(start_counts or {})
        result = {
            "expected": 0,
            "queued": 0,
            "complete": True,
            "covered_end": {},
        }
        journal = None
        if isinstance(recorder, DurableSessionRecorder):
            expected_dir = os.path.realpath(
                os.path.join(_sessions_base(), str(session_id or ""))
            )
            recorder_dir = getattr(recorder, "dir", None)
            if (
                session_id
                and recorder.session_id == session_id
                and recorder._capture_admitted is True
                and not recorder._sealed
                and recorder_dir is not None
                and os.path.realpath(recorder_dir) == expected_dir
            ):
                journal = getattr(self, "journal_pending_final_job", None)
        else:
            # Narrow legacy/test recorder compatibility. Production durable
            # ownership always goes through the generation-verified server API.
            journal = getattr(recorder, "journal_pending_final_job", None)
        if not callable(journal) or not session_id:
            has_work = any(
                max(0, int(end_counts.get(channel, 0) or 0))
                > max(0, int(start_counts.get(channel, 0) or 0))
                for channel in end_counts
            )
            result["complete"] = not has_work
            return result

        rate = int(SESSION_SAMPLE_RATE)
        window_samples = max(
            rate,
            int(window_samples)
            if window_samples is not None
            else int(self.CAPTURE_PREFIX_WINDOW_SEC * rate),
        )
        for channel, raw_end in sorted(end_counts.items()):
            end_sample = max(0, int(raw_end or 0))
            start_sample = max(
                0, min(end_sample, int(start_counts.get(channel, 0) or 0))
            )
            cursor = start_sample
            covered_end = start_sample
            contiguous = True
            while cursor < end_sample:
                window_end = min(end_sample, cursor + window_samples)
                result["expected"] += 1
                utterance_id = f"capture_prefix:{channel}:{cursor}:{window_end}"
                try:
                    journal_kwargs = {
                        "session_id": session_id,
                        "channel": channel,
                        "utterance_id": utterance_id,
                        "audio_start": cursor / float(rate),
                        "audio_end": window_end / float(rate),
                    }
                    parameters = inspect.signature(journal).parameters
                    if "audio_start_sample" in parameters or any(
                        p.kind is inspect.Parameter.VAR_KEYWORD
                        for p in parameters.values()
                    ):
                        journal_kwargs.update(
                            {
                                "audio_start_sample": cursor,
                                "audio_end_sample": window_end,
                            }
                        )
                    job_id = journal(**journal_kwargs)
                except Exception as exc:  # pragma: no cover - defensive
                    print(
                        "[sidecar] failed to queue capture recovery span: "
                        f"{type(exc).__name__}",
                        flush=True,
                    )
                    job_id = None
                if job_id:
                    result["queued"] += 1
                    if contiguous:
                        covered_end = window_end
                else:
                    contiguous = False
                    result["complete"] = False
                cursor = window_end
            result["covered_end"][channel] = covered_end
            if covered_end != end_sample:
                result["complete"] = False
        return result

    def _open_capture_only_interval(
        self,
        channel: str,
        *,
        session_id: str | None = None,
        recorder=None,
        start_sample: int | None = None,
    ) -> None:
        """Open, but never widen backward, one exact capture-only interval."""
        session_id = session_id if session_id is not None else self.session_id
        recorder = recorder if recorder is not None else self.active_recorder
        if not session_id or recorder is None:
            return
        intervals = getattr(self, "_capture_only_intervals", None)
        if intervals is None:
            intervals = {}
            self._capture_only_intervals = intervals
        prior = intervals.get(channel)
        if (
            prior is not None
            and prior.get("session_id") == session_id
            and prior.get("recorder") is recorder
        ):
            return
        if start_sample is None:
            start_sample = int(getattr(recorder, "_sample_counts", {}).get(channel, 0))
        window_samples = max(
            int(SESSION_SAMPLE_RATE),
            int(self.CAPTURE_PREFIX_WINDOW_SEC * SESSION_SAMPLE_RATE),
        )
        interval_id = None
        open_durable = getattr(recorder, "open_capture_processing_interval", None)
        if callable(open_durable):
            interval_id = open_durable(
                channel, start_sample, window_samples=window_samples
            )
        intervals[channel] = {
            "session_id": session_id,
            "recorder": recorder,
            "start_sample": max(0, int(start_sample)),
            "interval_id": interval_id,
            "window_samples": window_samples,
        }

    def _journal_and_close_capture_only_interval(
        self,
        channel: str,
        *,
        end_sample: int | None = None,
        close: bool = True,
    ) -> dict:
        """Journal one exact interval and close it only after full durability."""
        intervals = getattr(self, "_capture_only_intervals", {})
        interval = intervals.get(channel)
        if interval is None:
            return {"expected": 0, "queued": 0, "complete": False, "covered_end": {}}
        recorder = interval["recorder"]
        session_id = interval["session_id"]
        if end_sample is None:
            end_sample = int(getattr(recorder, "_sample_counts", {}).get(channel, 0))
        start_sample = int(interval["start_sample"])
        end_sample = max(start_sample, int(end_sample))
        outcome = self._journal_capture_recovery_ranges(
            {channel: end_sample},
            start_counts={channel: start_sample},
            session_id=session_id,
            recorder=recorder,
            window_samples=interval.get("window_samples"),
        )
        if outcome["complete"] and close:
            close_durable = getattr(recorder, "close_capture_processing_interval", None)
            interval_id = interval.get("interval_id")
            if callable(close_durable) and interval_id is not None:
                try:
                    close_durable(interval_id, channel, end_sample)
                except Exception:
                    outcome["complete"] = False
                    return outcome
            intervals.pop(channel, None)
        return outcome

    def _commit_capture_only_interval_close(
        self,
        channel: str,
        *,
        end_sample: int,
    ) -> bool:
        """Publish CLOSE after replay rows and replacement processing succeed."""
        intervals = getattr(self, "_capture_only_intervals", {})
        interval = intervals.get(channel)
        if interval is None:
            return False
        recorder = interval["recorder"]
        end_sample = int(end_sample)
        actual_end = int(getattr(recorder, "_sample_counts", {}).get(channel, 0))
        if not (
            interval["session_id"] == getattr(recorder, "session_id", None)
            and int(interval["start_sample"]) <= end_sample <= actual_end
        ):
            return False
        close_durable = getattr(recorder, "close_capture_processing_interval", None)
        interval_id = interval.get("interval_id")
        if callable(close_durable) and interval_id is not None:
            close_durable(interval_id, channel, end_sample)
        intervals.pop(channel, None)
        return True

    def _journal_capture_prefix(self, prefix_counts: dict) -> int:
        """Queue the pre-model-ready audio prefix for disk-backed recovery.

        Returns the number of spans journaled. Best-effort by design, exactly
        like `journal_pending_final_job` itself: failing to queue recovery
        must never take down a session that is otherwise recording fine.
        """
        outcome = self._journal_capture_recovery_ranges(
            prefix_counts,
            start_counts={channel: 0 for channel in prefix_counts},
            session_id=self.session_id,
            recorder=self.active_recorder,
        )
        queued = int(outcome["queued"])
        if queued:
            print(
                f"[sidecar] queued {queued} capture-prefix span(s) for "
                f"disk-backed ASR recovery",
                flush=True,
            )
        return queued

    # --- MOD.003: the jobs/scheduler/runtime-adapter methods that used to
    # live here now live in job_scheduler.JobSchedulerMixin (byte-for-byte
    # relocation; SidecarServer inherits them). ---
    def _init_health_state(self):
        """Component-health tracking + Ollama-outage recovery state. Factored out
        of __init__ so tests can wire a bare server without the heavy deps."""
        # Health contract (fixed):
        #   stt: loading|ready|error|degraded-final · mt: warming|ready|degraded|down
        #   ollama: up|down|unknown (unprobed diagnostic startup only)
        # Broadcast to each client on connect and to all clients on any change.
        # Translation stays warming until a startup probe or live result proves readiness.
        self._translation_recovery_lock = threading.RLock()
        self._translation_outage_generation = 0
        self._health_revision = 0
        self._health_publish_lock = asyncio.Lock()
        self._capture_claim_publish_lock = asyncio.Lock()
        models_forbidden = os.environ.get("MALBIT_FORBID_REAL_MODELS") == "1"
        self.health = {
            "stt": "loading",
            "mt": "degraded" if models_forbidden else "warming",
            "ollama": "unknown" if models_forbidden else "up",
        }
        self.health_detail = "speech model loading"
        # Untranslated finals awaiting Ollama recovery. RAM is capped; FIFO
        # authority beyond the cap remains in the append-only session journal.
        # Mutated from both the event loop (drain) and MT worker threads
        # (queue_untranslated on a translate failure) — guarded by
        # _mt_backlog_lock so a drain's snapshot-and-reset can't race an
        # append and silently lose a line.
        self.mt_backlog: collections.deque = collections.deque()
        self._mt_backlog_lock = threading.Lock()
        self._mt_backlog_admission_lock = threading.Lock()
        self._mt_backlog_queued_keys: set[tuple[str, str]] = set()
        self._mt_backlog_inflight_keys: set[tuple[str, str]] = set()
        self._mt_backlog_translation_pending_keys: set[tuple[str, str]] = set()
        self._mt_backlog_completion_pending_keys: set[tuple[str, str]] = set()
        self._mt_backlog_durable_keys: set[tuple[str, str]] = set()
        self._mt_backlog_terminal_keys: set[tuple[str, str]] = set()
        self._mt_backlog_terminal_order: collections.deque = collections.deque()
        self._mt_backlog_mutation_generation = 0
        # Changes only when a durable deferred row is appended. A scan closes
        # direct RAM admission before sampling this value: later appends stay
        # on disk for the next frozen epoch without invalidating publication
        # of the already-frozen FIFO prefix.
        self._mt_backlog_persist_generation = 0
        self._mt_backlog_rescan_required = True
        # Fail closed across restart: no newcomer may enter RAM until the
        # startup journal scan proves there is no older durable spill.
        self._mt_backlog_fifo_fenced = True
        self._mt_backlog_last_scan_monotonic = 0.0
        self._mt_backlog_scan_lock: asyncio.Lock | None = None
        self._mt_backlog_drain_lock: asyncio.Lock | None = None
        self._mt_backlog_task: asyncio.Task | None = None
        self._mt_backlog_incident_sessions: set[str] = set()
        # Admission-spill rows use the existing append-only deferred journal,
        # but are claimed directly by the live MT worker instead of being held
        # in the outage recovery deque. Claimed IDs prevent duplicate delivery
        # while a worker call is in flight.
        self._durable_mt_lock = threading.RLock()
        self._durable_mt_claimed: set[tuple[str, str]] = set()
        self._durable_mt_hot: dict[tuple[str, str], dict] = {}
        self._authoritative_mt_recovery_pending = True
        # Rolling open items (rolling_open_items.py): one tracker per live
        # meeting, fed every committed final and read a chunk at a time in
        # speech gaps. ``session_id`` alone is insufficient to identify a
        # meeting because a failed admission can be retried with the same
        # requested identity, so the monotonic generation is the exact token
        # a Start compares against: Start B retires A's tracker atomically.
        self._oi_session_id: str | None = None
        self._oi_generation = 0
        self._oi_rolling: "rolling_open_items.RollingOpenItems | None" = None
        self._oi_lock = threading.RLock()
        self._reprobe_task = None
        # Journal discovery is intentionally not performed in __init__: this
        # constructor may run on the asyncio thread. The tracked backlog loop
        # and `_next_mt_job` submit every scan to a worker thread while these
        # fail-closed fences prevent newer work from overtaking recovery.

    # --- F3: open-items live producer -----------------------------------

    def _begin_live_artifact_session(self, session_id: str) -> int:
        """Atomically retire all process-local live-deliverable state.

        Called exactly when a fresh Start mints its server-owned identity (not
        on reconnect/resume).  Old daemon passes may finish, but their
        generation token is stale and their result is discarded before any
        ledger write or broadcast.
        """
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("live artifact session identity is invalid")
        retired_session_id = None
        with self._oi_lock:
            if self._oi_session_id == session_id:
                return self._oi_generation
            retired_session_id = self._oi_session_id
            self._oi_generation += 1
            self._oi_session_id = session_id
            # The old meeting's tracker stops reading (its worker exits at the
            # next step); what it saved stays in that meeting's own session dir.
            if getattr(self, "_oi_rolling", None) is not None:
                self._oi_rolling.close()
            self._oi_rolling = None
            generation = self._oi_generation
        if retired_session_id is not None:
            cues.retire_session(retired_session_id)
        return generation

    def _live_artifact_identity_matches_locked(
        self, session_id: str | None, session_dir: str | None
    ) -> bool:
        """Prove that a result belongs to the one active recorder generation."""
        if (
            not isinstance(session_id, str)
            or not session_id
            or not isinstance(session_dir, str)
            or not session_dir
            or self.session_id != session_id
            or self._oi_session_id != session_id
        ):
            return False
        recorder = getattr(self, "active_recorder", None)
        recorder_dir = getattr(recorder, "dir", None)
        if (
            getattr(recorder, "session_id", None) != session_id
            or not isinstance(recorder_dir, str)
            or not recorder_dir
        ):
            return False
        try:
            return os.path.realpath(recorder_dir) == os.path.realpath(session_dir)
        except (OSError, TypeError, ValueError):
            return False

    def note_live_artifacts_for_result(
        self,
        *,
        uid,
        speaker,
        lang,
        text,
        translation,
        session_id,
        session_dir,
        loop,
        backlog: bool = False,
        channel: str = "mic",
        audio_start: float = 0.0,
        audio_end: float = 0.0,
    ) -> None:
        """Route cue/open-item side effects through one exact identity fence.

        The MT recovery queue is process-wide and may legitimately finish A
        while B is recording.  Holding ``_oi_lock`` across the identity check,
        cue accounting, and window admission makes Start B an atomic boundary:
        a cross-session backlog result has *zero* cue/window/pass effects.
        """
        if not text:
            return
        with self._oi_lock:
            if not self._live_artifact_identity_matches_locked(
                session_id, session_dir
            ):
                return
            try:
                cue_hits = cues.note_final(
                    session_id=session_id,
                    session_dir=session_dir,
                    text=text,
                    translation=translation,
                )
            except Exception as error:
                print(f"[cues] note_final skipped: {error}", flush=True)
                cue_hits = set()
            try:
                self._open_items_note_final_locked(
                    uid=uid,
                    speaker=speaker,
                    lang=lang,
                    text=text,
                    translation=translation,
                    session_id=session_id,
                    session_dir=session_dir,
                    loop=loop,
                    cue_hit=bool(cue_hits),
                )
            except Exception as error:
                print(f"[open-items] note_final skipped: {error}", flush=True)
            self._rolling_note(
                session_id=session_id,
                session_dir=session_dir,
                uid=uid,
                speaker=speaker,
                lang=lang,
                text=text,
                translation=translation,
                channel=channel,
                start=audio_start,
                end=audio_end,
            )

    # --- Rolling in-meeting summary (rolling_summary_wiring.py) --------------

    def _rolling_note(self, *, session_id, session_dir, **row) -> None:
        """Feed one committed final. Caller holds ``_oi_lock`` with identity
        proven. Never raises: captions and open items are not this feature's."""
        self._rolling_diarize_kick(session_id, session_dir)
        if not rolling_summary_wiring.ROLLING_SUMMARY:
            return
        try:
            rolling = getattr(self, "_rolling", None)
            if rolling is None or rolling.session_id != session_id:
                if rolling is not None:
                    rolling.close()
                rolling = self._rolling = rolling_summary_wiring.RollingSession(
                    session_id, session_dir,
                    on_update=self._schedule_broadcast_from_worker,
                )
            rolling.feed(**row)
            if not get_startup_context().defer_live_notes:
                rolling.kick(
                    self._rolling_execute(
                        session_id, "deliverable_extract",
                        rolling_summary_wiring.STRETCH_ADMISSION_SECONDS,
                    ),
                    self._rolling_quiet,
                )
        except Exception as error:
            print(f"[rolling-summary] feed skipped: {error}", flush=True)
        self._rolling_minutes_note(session_id, session_dir, row)

    def _rolling_minutes_note(self, session_id, session_dir, row) -> None:
        """Feed the same final to the rolling minutes (rolling_minutes.py); its
        chunks run in speech gaps through the same OPTIONAL deliverable_extract
        arbiter path. Never raises."""
        if not rolling_minutes.ROLLING_MINUTES:
            return
        try:
            minutes_session = getattr(self, "_rolling_minutes", None)
            if minutes_session is None or minutes_session.session_id != session_id:
                if minutes_session is not None:
                    minutes_session.close()
                minutes_session = self._rolling_minutes = rolling_minutes.RollingMinutes(
                    session_id, session_dir)
            minutes_session.feed(
                uid=row["uid"], speaker=row["speaker"], lang=row["lang"], text=row["text"],
                translation=row["translation"], channel=row["channel"],
                start=row["start"], end=row["end"])
            if not get_startup_context().defer_live_notes:
                minutes_session.kick(
                    self._rolling_execute(
                        session_id, "deliverable_extract",
                        rolling_summary_wiring.STRETCH_ADMISSION_SECONDS),
                    self._rolling_quiet,
                )
        except Exception as error:
            print(f"[minutes] rolling feed skipped: {error}", file=sys.stderr, flush=True)

    def _rolling_note_untranslated(self, job: dict) -> None:
        """A final whose translation was rejected or failed still belongs in
        the notes: it is fed with no translation and shows as needs review."""
        if not rolling_summary_wiring.ROLLING_SUMMARY:
            return
        try:
            session_id = job.get("session_id")
            session_dir = getattr(getattr(self, "active_recorder", None), "dir", None)
            with self._oi_lock:
                if not self._live_artifact_identity_matches_locked(session_id, session_dir):
                    return
                self._rolling_note(
                    session_id=session_id,
                    session_dir=session_dir,
                    uid=job["id"],
                    speaker=job.get("speaker", DEFAULT_SPEAKER),
                    lang=str(job.get("direction", "ko-en")).split("-", 1)[0],
                    text=job.get("text", ""),
                    translation="",
                    channel=job.get("channel", "mic"),
                    start=job.get("audio_start", 0.0),
                    end=job.get("audio_end", 0.0),
                )
        except Exception as error:
            print(f"[rolling-summary] pending feed skipped: {error}", flush=True)

    def _rolling_execute(self, session_id, kind, admission_seconds, tail=False):
        """Run an operation as an OPTIONAL arbiter job: queued OPTIONAL work is
        cancelled when a final ASR/MT job arrives, which sets the event the
        operation receives. `tail`: Stop's own bounded extraction, the only
        rolling job the arbiter still admits after Stop."""

        def execute(operation, starved=False):
            # `starved`: the worker has gone STARVED_AFTER_SECONDS without
            # finishing anything because someone was always speaking; the
            # arbiter then ignores speech_active() for this one job. It is still
            # OPTIONAL, so the next final cancels it.
            deadline = time.monotonic() + admission_seconds
            if tail and kind == "deliverable_extract":
                # Share the admission budget. Never hold the model slot while
                # the same meeting's summary is still using the runner.
                owner, done = getattr(self, "_stop_summary_done", (None, None))
                if owner == session_id and done is not None:
                    done.wait(min(admission_seconds, rolling_summary_wiring.TAIL_LLM_SECONDS))
            job = ResourceJob(
                session_id=session_id,
                channel="session",
                kind=kind,
                priority=ResourcePriority.OPTIONAL,
                deadline=deadline,
                model_digest=get_startup_context().models.llm_digest,
                speech_tolerant=bool(starved),
                stop_tail=tail,
            )
            return self.resource_arbiter.run(
                job, lambda: operation(job.cancel_token.event)
            )

        return execute

    def _rolling_quiet(self) -> bool:
        """The strict gap test, used until a worker is starved (see
        rolling_summary_wiring.Gap): no ASR/MT job queued or running, nobody is
        speaking, and no live line is waiting for the model: a final in the
        worker's queue (or spilled to the durable one) or being transcribed is
        not yet an arbiter job, so the arbiter alone looks idle between two
        lines. A starved worker skips this test and lets the arbiter order it."""
        try:
            return bool(
                self.resource_arbiter.is_idle()
                and not self._speech_active()
                and not any(
                    not pipeline.mt_final_q.empty()
                    # Both channels route translations to the primary. The
                    # secondary has no worker to clear its initial spill fence.
                    or (getattr(pipeline, "_is_primary", True)
                        and getattr(pipeline, "_mt_durable_spill_active", False))
                    or getattr(pipeline, "_finalize_in_progress", False)
                    for pipeline in (
                        getattr(self, "pipeline", None),
                        getattr(self, "pipeline_system", None),
                    )
                    if pipeline is not None
                )
            )
        except Exception:
            return False

    def _start_rolling_summary_publication(self, session_id, session_dir) -> None:
        """Stop: publish the notes in the background, independent of finalize
        replay and of the audio encode. Takes the session's rolling state now,
        so a quick next Start cannot hand it a different meeting's rows."""
        rolling_summary_wiring.write_counts(session_id, session_dir)   # starvation counts, no content
        summary_done = threading.Event()
        self._stop_summary_done = (session_id, summary_done)
        self._start_rolling_minutes_finish(session_id)
        self._start_stop_drafts(session_id, session_dir)
        if not rolling_summary_wiring.ROLLING_SUMMARY or not session_dir:
            summary_done.set()
            return
        try:
            with self._oi_lock:
                # Left in place (closed by publishing): a late backlog result
                # for this session must not start a second RollingSummary
                # that would overwrite the saved rolling_summary.json.
                rolling = getattr(self, "_rolling", None)
                if rolling is not None and rolling.session_id != session_id:
                    rolling = None
                # Capture this recorder before a quick Start can replace it.
                # Pending finals can revise the tail; the post-job reads them once.
                recorder = getattr(self, "active_recorder", None)
                sealed = getattr(recorder, "_sealed_outstanding", None)
                defer_tail = bool(sealed and recorder.session_id == session_id
                                  and sealed.get("pending_final_count", 0) > 0)
            # A thread of its own, started now: the saved notes reach the disk
            # even while the event loop is busy with the rest of Stop. The task
            # only lets the caller (and tests) wait for it.
            loop = asyncio.get_running_loop()
            finished = loop.create_future()

            def publish() -> None:
                try:
                    self._publish_rolling_summary_at_stop(
                        session_id, session_dir, rolling, defer_tail=defer_tail)
                finally:
                    summary_done.set()
                    try:
                        loop.call_soon_threadsafe(
                            lambda: finished.done() or finished.set_result(None))
                    except RuntimeError:   # the loop is gone: nobody is waiting
                        pass

            threading.Thread(target=publish, daemon=True, name="rolling-summary-stop").start()

            async def wait_published() -> None:
                await finished

            task = loop.create_task(wait_published())
            tasks = getattr(self, "_rolling_publication_tasks", None)
            if tasks is None:
                tasks = self._rolling_publication_tasks = set()
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        except Exception as error:
            summary_done.set()
            print(f"[rolling-summary] stop publication not started: {error}", flush=True)

    def _start_stop_drafts(self, session_id, session_dir) -> None:
        """Stop: the first version of the transcript export, minutes, open
        items and speaker timeline, from what the meeting already saved. A
        thread of its own: no model call, nothing waits for it, and the
        post-Stop jobs refine the same documents afterwards."""
        if not session_dir:
            return

        def announce(kind, path) -> None:
            job = "minutes" if kind == "minutes" else "open_items" if kind == "open_items" else None
            if job:
                self._broadcast_post_job_update(session_id, job, "complete")

        def run() -> None:
            import stop_drafts
            stop_drafts.publish_at_stop(session_dir, announce)

        threading.Thread(target=run, daemon=True, name="stop-drafts").start()

    def _start_rolling_minutes_finish(self, session_id) -> None:
        """Stop: extract only the unprocessed tail of the rolling minutes in
        the background and save the state; the post-Stop minutes job then
        assembles the documents from it without a model call."""
        if not rolling_minutes.ROLLING_MINUTES:
            return
        try:
            with self._oi_lock:
                rolling = getattr(self, "_rolling_minutes", None)
            if rolling is None or rolling.session_id != session_id:
                return
            # Pending finals can revise this tail. Preserve saved drafts and
            # let the existing post-job read the finalized transcript once.
            recorder = getattr(self, "active_recorder", None)
            sealed = getattr(recorder, "_sealed_outstanding", None)
            if (sealed and recorder.session_id == session_id
                    and sealed.get("pending_final_count", 0) > 0):
                rolling.close()
                return
            done = rolling_minutes.begin_finish(session_id)
            task = asyncio.get_running_loop().create_task(asyncio.to_thread(
                rolling_minutes.finish_at_stop, session_id, rolling,
                self._rolling_execute(
                    session_id, "deliverable_extract",
                    rolling_summary_wiring.TAIL_ADMISSION_SECONDS, tail=True),
                done,
            ))
            tasks = getattr(self, "_rolling_publication_tasks", None)
            if tasks is None:
                tasks = self._rolling_publication_tasks = set()
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        except Exception as error:
            print(f"[minutes] rolling stop not started: {error}", file=sys.stderr, flush=True)

    def _publish_rolling_summary_at_stop(
        self, session_id, session_dir, rolling, *, defer_tail=False,
    ) -> None:
        """Worker thread: the saved sections first, then the tail's fuller notes."""
        def execute(operation):
            if defer_tail:
                raise JobDeferred("summary tail awaits finalized speech")
            return self._rolling_execute(
                session_id, "summary", rolling_summary_wiring.TAIL_ADMISSION_SECONDS,
            )(operation)

        def announce(published) -> None:
            # Called after each write: the first one (saved sections, no model
            # call) and, if the tail changed them, the refreshed one.
            self._broadcast_post_job_update(session_id, "summary", "complete")
            self._schedule_broadcast_from_worker(
                job_scheduler.build_post_job_complete_message(
                    session_id,
                    "summary",
                    "complete",
                    None,
                    artifact_path=os.path.join(session_dir, "summary.txt"),
                    summary_text=published["text"],
                    summary_json=published["json"],
                )
            )

        try:
            rolling_summary_wiring.publish_at_stop(
                session_id,
                session_dir,
                rolling,
                execute,
                announce,
                on_final_start=lambda: self._broadcast_post_job_update(session_id, "summary", "running"),
            )
        except Exception as error:
            print(f"[rolling-summary] stop publication failed: {error}", flush=True)

    def _start_rolling_open_items_tail(self, session_id, session_dir) -> None:
        """Stop: stop reading in the background and read what is still unread
        (the tail) now, in one OPTIONAL job of at most STOP_MAX_CALLS model
        calls, so the post-Stop job finds the tracker already covering the
        transcript. Anything not read here stays pending for that job."""
        if not session_dir:
            return
        try:
            with self._oi_lock:
                rolling = getattr(self, "_oi_rolling", None)
                if rolling is None or rolling.session_id != session_id:
                    return
                rolling.close()
                recorder = getattr(self, "active_recorder", None)
                sealed = getattr(recorder, "_sealed_outstanding", None)
                if (sealed and recorder.session_id == session_id
                        and sealed.get("pending_final_count", 0) > 0):
                    return
            done = rolling_open_items.begin_stop_tail(session_id)
            try:
                task = asyncio.get_running_loop().create_task(
                    self._finish_rolling_open_items_at_stop(session_id, rolling, done)
                )
            except Exception:
                rolling_open_items.end_stop_tail(session_id, done)
                raise
            tasks = getattr(self, "_oi_stop_tasks", None)
            if tasks is None:
                tasks = self._oi_stop_tasks = set()
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        except Exception as error:
            print(f"[open_items] stop tail not started: {error}", file=sys.stderr, flush=True)

    async def _finish_rolling_open_items_at_stop(self, session_id, rolling, done) -> None:
        try:
            await asyncio.to_thread(self._read_open_items_tail, session_id, rolling)
        except Exception as error:
            print(f"[open_items] stop tail left for the post-Stop job: {error}",
                  file=sys.stderr, flush=True)
        finally:
            rolling_open_items.end_stop_tail(session_id, done)

    def _read_open_items_tail(self, session_id, rolling) -> None:
        from post_job_runner import _rolling_state_writer

        rolling._write = _rolling_state_writer(session_id)   # Stop saves under the producer lease

        def operation(cancel_event):
            deadline = time.monotonic() + rolling_open_items.STOP_TAIL_SECONDS
            model = rolling_open_items.OllamaModel(cancel_event, deadline, live=False)
            return rolling.finish(
                model, max_calls=rolling_open_items.STOP_MAX_CALLS, deadline=deadline
            )

        self._rolling_execute(
            session_id, "deliverable_extract", rolling_open_items.STOP_ADMISSION_SECONDS,
            tail=True,
        )(operation)

    # --- Rolling in-meeting diarization (rolling_diarization.py) -------------

    def _rolling_diarize_kick(self, session_id, session_dir) -> None:
        """Keep one worker diarizing already-journaled audio windows while the
        meeting runs (CPU lane, continuously), so Stop has only the tail
        left. Idempotent and cheap per call. Never raises."""
        try:
            import rolling_diarization

            if (not rolling_diarization.ENABLED or not session_dir
                    or not self._has_durable_capture_session(session_id)):
                return
            import diarize

            if not diarize.available():
                return
            channel = "system" if self._durable_capture_end_sample(session_id, "system") > 0 else "mic"
            live = getattr(self, "_rolling_diarization", None)
            if live is not None and (live.session_id != session_id or live.channel != channel):
                live.close()
                live = None
            if live is None:
                live = self._rolling_diarization = rolling_diarization.RollingDiarization(
                    session_id, session_dir, channel,
                    durable_end=lambda: self._durable_capture_end_sample(session_id, channel),
                )

            def execute(operation, starved=False):
                job = ResourceJob(
                    session_id=session_id,
                    channel="session",
                    kind=rolling_diarization.LIVE_KIND,
                    priority=ResourcePriority.OPTIONAL,
                    resource_class="cpu_only",
                    deadline=time.monotonic() + rolling_diarization.ADMISSION_SECONDS,
                    speech_tolerant=bool(starved),
                )
                return self.resource_arbiter.run(
                    job, lambda: operation(job.cancel_token.event)
                )

            live.kick(
                execute, self._rolling_quiet,
                lambda: self._has_durable_capture_session(session_id),
            )
        except Exception as error:
            print(f"[rolling-diarization] kick skipped: {error}", flush=True)

    def open_items_note_final(
        self,
        *,
        uid,
        speaker,
        lang,
        text,
        translation,
        session_id,
        session_dir=None,
        loop,
        cue_hit: bool = False,
    ) -> None:
        with self._oi_lock:
            self._open_items_note_final_locked(
                uid=uid,
                speaker=speaker,
                lang=lang,
                text=text,
                translation=translation,
                session_id=session_id,
                session_dir=session_dir,
                loop=loop,
                cue_hit=cue_hit,
            )

    def _open_items_note_final_locked(
        self,
        *,
        uid,
        speaker,
        lang,
        text,
        translation,
        session_id,
        session_dir,
        loop,
        cue_hit: bool = False,
    ) -> None:
        """Feed one committed final to this meeting's rolling open-items
        tracker. Never creates ledger items: those come from the post-Stop job,
        which reuses what the tracker saved. Only when the owner chose the
        open-items deliverable; a chunk is read in a speech gap by one
        OPTIONAL ``deliverable_extract`` job, so live
        captions keep the model."""
        if not text or not self._live_artifact_identity_matches_locked(
            session_id, session_dir
        ):
            return
        import config

        if not config.artifact_enabled("open_items"):
            return
        rolling = getattr(self, "_oi_rolling", None)
        if rolling is None or rolling.session_id != session_id:
            if rolling is not None:
                rolling.close()
            rolling = self._oi_rolling = rolling_open_items.RollingOpenItems(
                session_dir, session_id, rolling_open_items.ollama_model_factory
            )
        rolling.feed(
            uid=uid,
            utt_id=f"utt_{uid}",
            speaker=speaker,
            lang=lang,
            text=text,
            translation=translation or "",
        )
        if not get_startup_context().defer_live_notes:
            rolling.kick(
                self._rolling_execute(
                    session_id, "deliverable_extract", rolling_open_items.ADMISSION_SECONDS
                ),
                self._rolling_quiet,
                lambda: self._oi_live(session_id, session_dir),
            )

    def _oi_live(self, session_id, session_dir) -> bool:
        """True while this is still the one live meeting (the tracker's worker
        stops reading once it is not)."""
        with self._oi_lock:
            return self._live_artifact_identity_matches_locked(session_id, session_dir)

    # --- Health protocol (ADDITIVE — `status` message semantics unchanged) ---

    def health_message(self) -> dict:
        return {
            "type": "health",
            "components": dict(self.health),
            "detail": self.health_detail,
        }

    def _set_health(self, detail: str | None = None, **components) -> bool:
        """Apply component/detail updates; True if anything changed."""
        with self._translation_recovery_lock:
            recovery_generation = components.pop("_recovery_generation", None)
            if recovery_generation is None and (
                components.get("ollama") == "down"
                or components.get("mt") in {"down", "degraded"}
            ):
                # Every failure observation fences prior probes, including
                # repeated down->down reports from worker threads.
                self._translation_outage_generation += 1
            changed = False
            for comp, state in components.items():
                if comp in self.health and self.health[comp] != state:
                    self.health[comp] = state
                    changed = True
            if detail is not None and detail != self.health_detail:
                self.health_detail = detail
                changed = True
            if changed or (recovery_generation is None and (components.get("ollama") == "down" or components.get("mt") in {"down", "degraded"})):
                self._health_revision += 1
            return changed

    async def update_health(self, detail: str | None = None, **components):
        with self._translation_recovery_lock:
            previous_revision = self._health_revision
            changed = self._set_health(detail, **components)
            revision = self._health_revision
            message = self.health_message() if changed or revision != previous_revision else None
        if message is not None:
            await self._broadcast_health_revision(revision, message)

    def update_health_threadsafe(self, loop, detail: str | None = None, **components):
        with self._translation_recovery_lock:
            previous_revision = self._health_revision
            changed = self._set_health(detail, **components)
            revision = self._health_revision
            message = self.health_message() if changed or revision != previous_revision else None
        if message is not None:
            try:
                asyncio.run_coroutine_threadsafe(self._broadcast_health_revision(revision, message), loop)
            except Exception:
                pass

    # --- Ollama resilience: fail-fast breaker + re-probe + backlog ---

    def ollama_is_down(self) -> bool:
        return self.health.get("ollama") == "down"

    def queue_untranslated(self, job: dict):
        """Remember a final whose translation failed while Ollama was down, so
        it can be re-translated automatically on recovery. The journal append
        is authority and therefore precedes volatile admission. The bounded
        deque never evicts its FIFO head: a full queue leaves the newcomer on
        disk and schedules a rescan.

        Returns True only when the job is already accounted for or its durable
        append succeeded. A sessionless uid is not a valid global identity.
        """
        rolling_note = getattr(self, "_rolling_note_untranslated", None)
        if callable(rolling_note):  # BatchServer borrows this method without the feed
            rolling_note(job)
        session_id = job.get("session_id")
        if (
            isinstance(session_id, str)
            and session_id
            and session_lifecycle.is_blocked_or_tombstoned(session_id)
        ):
            return False
        ensure_tracking = getattr(self, "_ensure_mt_backlog_tracking", None)
        if callable(ensure_tracking):
            ensure_tracking()
        else:  # BatchServer reuses this method without inheriting the mixin.
            job_scheduler.JobSchedulerMixin._ensure_mt_backlog_tracking(self)
        job = dict(job)
        job["backlog"] = True
        job.setdefault("backlog_since", time.time())
        key_fn = getattr(self, "_mt_backlog_key", None)
        key = (
            key_fn(job)
            if callable(key_fn)
            else job_scheduler.JobSchedulerMixin._mt_backlog_key(job)
        )
        if key is None:
            print(
                "[sidecar] refusing MT backlog job without durable identity", flush=True
            )
            return False
        queued = False

        def leave_for_durable_replay() -> None:
            release = getattr(self, "release_authoritative_mt", None)
            if callable(release):
                release(job)

        def fence_for_rescan() -> None:
            with self._mt_backlog_lock:
                self._mt_backlog_rescan_required = True
                self._mt_backlog_fifo_fenced = True
                self._mt_backlog_disk_remaining = max(
                    1, getattr(self, "_mt_backlog_disk_remaining", 0)
                )

        # Serialize check -> fsync -> publish. This prevents two worker threads
        # from appending the same logical row while still keeping model work
        # outside the short queue-state lock.
        with self._mt_backlog_admission_lock, self._durable_mt_lock:
            with self._mt_backlog_lock:
                cached_terminal = key in self._mt_backlog_terminal_keys
                if (
                    key in self._mt_backlog_queued_keys
                    or key in self._mt_backlog_inflight_keys
                    or key in self._mt_backlog_translation_pending_keys
                    or key in self._mt_backlog_completion_pending_keys
                ):
                    return True

            refresh = getattr(self, "_refresh_mt_key_state", None)
            state = (
                refresh(key)
                if callable(refresh)
                else job_scheduler.JobSchedulerMixin._refresh_mt_key_state(self, key)
            )
            if cached_terminal and state != "terminal":
                # Tombstones are only hints. Journal rotation can legitimately
                # reuse an identity in a new physical generation; retain the
                # cache entry only when the exact generation-bound index still
                # proves its completion.
                with self._mt_backlog_lock:
                    self._mt_backlog_terminal_keys.discard(key)
                    self._mt_backlog_terminal_order = collections.deque(
                        retained
                        for retained in self._mt_backlog_terminal_order
                        if retained != key
                    )
            if state == "terminal":
                with self._mt_backlog_lock:
                    remember = getattr(self, "_remember_mt_terminal_locked", None)
                    if callable(remember):
                        remember(key)
                    else:
                        job_scheduler.JobSchedulerMixin._remember_mt_terminal_locked(
                            self, key
                        )
                    self._mt_backlog_durable_keys.discard(key)
                leave_for_durable_replay()
                return True
            if state == "pending":
                fence_for_rescan()
                leave_for_durable_replay()
                return True
            if state == "unknown":
                if job.get(
                    "durable_admission"
                ) is True and job_scheduler.source_digest_matches(job):
                    # This exact payload already crossed durable admission.
                    # Only the scanner may choose its terminal/pending state;
                    # never append or translate this mutable retry copy.
                    fence_for_rescan()
                    leave_for_durable_replay()
                    return True
                # Bounded discovery may not finish under load. The append
                # remains durable authority; prevent execution until indexing
                # resolves duplicates and any older admissions.
                fence_for_rescan()
                state = "absent"
            if state != "absent" or not self._persist_deferred_job(job):
                return False
            with self._mt_backlog_lock:
                terminal_race = job.pop("_mt_already_terminal", False)
                if terminal_race:
                    remember = getattr(self, "_remember_mt_terminal_locked", None)
                    if callable(remember):
                        remember(key)
                    else:
                        job_scheduler.JobSchedulerMixin._remember_mt_terminal_locked(
                            self, key
                        )
                    self._mt_backlog_durable_keys.discard(key)
                already_accounted = job.pop("_mt_already_pending", False) or job.pop(
                    "_mt_index_uncertain_accounted", False
                )
                already_active = (
                    key in self._mt_backlog_queued_keys
                    or key in self._mt_backlog_inflight_keys
                    or key in self._mt_backlog_translation_pending_keys
                    or key in self._mt_backlog_completion_pending_keys
                )
                if terminal_race or already_accounted:
                    self._mt_backlog_rescan_required = True
                    self._mt_backlog_fifo_fenced = True
                    self._mt_backlog_disk_remaining = max(
                        1, getattr(self, "_mt_backlog_disk_remaining", 0)
                    )
                elif already_active:
                    pass
                elif (
                    not self._mt_backlog_fifo_fenced
                    and MT_BACKLOG_MAX > 0
                    and len(self.mt_backlog) < MT_BACKLOG_MAX
                ):
                    self.mt_backlog.append(job)
                    self._mt_backlog_queued_keys.add(key)
                    self._mt_backlog_durable_keys.add(key)
                    queued = True
                    self._mt_backlog_mutation_generation += 1
                else:
                    self._mt_backlog_rescan_required = True
                    self._mt_backlog_fifo_fenced = True
                    self._mt_backlog_disk_remaining = max(
                        1, getattr(self, "_mt_backlog_disk_remaining", 0)
                    )
                    print(
                        f"[sidecar] MT memory queue full ({MT_BACKLOG_MAX}) — "
                        f"new job remains durable for FIFO rescan "
                        f"(session={key[0]}, job={key[1]})",
                        flush=True,
                    )
            if terminal_race or (
                not already_active and (already_accounted or not queued)
            ):
                leave_for_durable_replay()
        if queued and getattr(self, "loop", None) is not None:
            # queue_untranslated normally runs on the MT worker thread. The
            # periodic task already guarantees progress; nudging it is not
            # required for correctness, so a closed-loop race may safely no-op.
            try:
                self.loop.call_soon_threadsafe(lambda: None)
            except Exception:
                pass
        return True

    def note_ollama_down(self, loop, detail: str = ""):
        """MT-thread hook: a connection-type translate failure means the Ollama
        server itself is unreachable/hung. Open the fail-fast breaker and start
        the async re-probe loop (recovers without any user action)."""
        if detail:
            print(f"[sidecar] Ollama unreachable: {detail}", flush=True)
        self.update_health_threadsafe(
            loop,
            detail="Ollama is not responding — queued lines will be translated "
            "automatically when it returns",
            ollama="down",
            mt="down",
        )
        try:
            loop.call_soon_threadsafe(self._ensure_reprobe)
        except Exception:
            pass

    def note_mt_degraded(self, loop, detail: str = ""):
        """MT-thread hook: a non-connection translation failure (Ollama is up
        but a call errored). MT keeps retrying per utterance."""
        if detail:
            print(f"[sidecar] translation degraded: {detail}", flush=True)
        self.update_health_threadsafe(
            loop,
            detail="translation hit an error — retrying on the next line",
            mt="degraded",
        )

    def note_mt_ok(self, loop, *, readiness_identity=None, accepted_backend_response=None, validated_target=None):
        # A completed admitted final is useful evidence only for the exact
        # failure generation and translator captured before its model work.
        with self._translation_recovery_lock:
            if readiness_identity is None or self.ollama_is_down():
                return
            generation, pipeline, translator = readiness_identity
            if (generation != self._translation_outage_generation
                    or self.pipeline is not pipeline
                    or pipeline.translator is not translator):
                return
            if getattr(translator, "uses_ollama", False) and (
                type(accepted_backend_response) is not tuple
                or len(accepted_backend_response) != 2
                or getattr(translator, "_accepted_backend_response", None) is not accepted_backend_response
                or accepted_backend_response[0] is None
                or accepted_backend_response[1] != validated_target
            ):
                return
            self.translation_unavailable = False
            changed = self._set_health(detail="translation ready", mt="ready")
            revision = self._health_revision
            message = self.health_message() if changed else None
        if message is not None:
            try:
                asyncio.run_coroutine_threadsafe(self._broadcast_health_revision(revision, message), loop)
            except Exception:
                pass

    def note_mt_retired(self, loop, directory):
        """MT-thread hook: a row was just retired as "needs review". The
        "retrying" status raised for its rejections is stale once nothing in
        the session is left in retry; clear it. A real outage, an unreadable
        ledger or any other admitted row still in retry leaves it alone."""
        try:
            # Health banner only: a cheap count, not the proven (slow) answer.
            if session_recovery.unfinished_mt_admissions_unproven(directory):
                return
        except Exception:
            return
        with self._translation_recovery_lock:
            if (self.ollama_is_down() or self.translation_unavailable
                    or self.health.get("mt") != "degraded"):
                return
            changed = self._set_health(detail="translation ready", mt="ready")
            revision = self._health_revision
            message = self.health_message() if changed else None
        if message is not None:
            try:
                asyncio.run_coroutine_threadsafe(self._broadcast_health_revision(revision, message), loop)
            except Exception:
                pass

    def _ensure_reprobe(self, *, startup=False):
        """Start the Ollama re-probe task if it isn't already running. Must be
        called on the event-loop thread."""
        if self._reprobe_task is None or self._reprobe_task.done():
            self._reprobe_task = asyncio.get_running_loop().create_task(
                self._ollama_reprobe(startup=startup)
            )

    def _probe_translation_backend(self) -> bool:
        """Cheap liveness probe (runs in a worker thread): Ollama answering AND
        the translation model present. Non-Ollama engines always probe true."""
        translator = self.pipeline.translator if self.pipeline is not None else None
        if translator is None:
            return False
        if not getattr(translator, "uses_ollama", False):
            return True
        if not ping_ollama():
            return False
        try:
            return (
                bool(translator.check_model())
                if hasattr(translator, "check_model")
                else True
            )
        except Exception:
            return False

    def _mark_translation_unavailable(self):
        with self._translation_recovery_lock:
            self._translation_outage_generation += 1
            self._health_revision += 1
            self.translation_unavailable = True

    async def _broadcast_health_revision(self, revision, message):
        # Async serialization orders complete health deliveries. Worker threads
        # retain immediate state mutation; no threading lock spans an await.
        async with self._health_publish_lock:
            with self._translation_recovery_lock:
                if self._health_revision != revision:
                    return
            await self.broadcast(message)

    async def _send_health_snapshot(self, websocket):
        timeout = protocol_handlers.WS_SEND_TIMEOUT_SECONDS
        async def ordered_snapshot():
            async with self._health_publish_lock:
                with self._translation_recovery_lock:
                    message = self.health_message()
                await websocket.send(generated_protocol.encode_ui_event(message))
        # One deadline includes queue acquisition and send, avoiding N queued
        # handshakes each imposing a new full timeout on later health broadcasts.
        await asyncio.wait_for(ordered_snapshot(), timeout=timeout)

    def _translation_readiness_identity(self, translator):
        with self._translation_recovery_lock:
            pipeline = self.pipeline
            if pipeline is None or pipeline.translator is not translator:
                return None
            return self._translation_outage_generation, pipeline, translator

    async def _publish_translation_recovery(self, generation, pipeline, translator, *, detail, mt):
        """Commit only the exact observed outage and translator generation."""
        with self._translation_recovery_lock:
            if (self._translation_outage_generation != generation
                    or self.pipeline is not pipeline
                    or pipeline.translator is not translator):
                return False
            self.translation_unavailable = False
            changed = self._set_health(detail=detail, ollama="up", mt=mt,
                                       _recovery_generation=generation)
            revision = self._health_revision
            message = self.health_message() if changed else None
        if mt == "ready" and changed:
            self._post_job_wakeup.set()
        if message is not None:
            await self._broadcast_health_revision(revision, message)
        return True

    async def _ollama_reprobe(self, *, startup=False):
        """Probe the local service while it is down. On recovery,
        clear the sticky translation_unavailable flag WITHOUT requiring the user
        to restart recording, broadcast health, and re-translate the backlog."""
        def needs_recovery():
            return self.ollama_is_down() or (
                self.translation_unavailable and self.health.get("mt") == "degraded"
            )

        print("[sidecar] Checking for translation recovery", flush=True)
        # A managed daemon cold start often needs only a few extra seconds.
        # Use a short, bounded burst of catalog checks before normal backoff.
        startup_checks = 3 if startup else 0
        while needs_recovery():
            interval = min(2.0, REPROBE_INTERVAL_SEC) if startup_checks else REPROBE_INTERVAL_SEC
            if startup_checks:
                startup_checks -= 1
            await asyncio.sleep(interval)
            if not needs_recovery():
                break  # something else (e.g. boot check) already recovered us
            with self._translation_recovery_lock:
                generation = self._translation_outage_generation
                pipeline = self.pipeline
                translator = pipeline.translator if pipeline is not None else None
            if translator is None:
                continue
            # An available service can still accept live captions. Retry its
            # failed prefill when idle so Stop can finish without another line.
            if not self.ollama_is_down() and getattr(pipeline, "recording", False):
                continue
            up = await asyncio.to_thread(self._probe_translation_backend)
            if not up or not needs_recovery():
                continue
            # The catalog probe runs off-loop. Do not prefill a superseded
            # pipeline or compete with already active work under pressure.
            with self._translation_recovery_lock:
                if (generation != self._translation_outage_generation
                        or self.pipeline is not pipeline or pipeline.translator is not translator):
                    continue
            startup_checks = 0
            if getattr(translator, "uses_ollama", False):
                if (self.resource_snapshot.get("pressure_state") == "critical"
                        and not self.resource_arbiter.is_idle()):
                    continue
                epoch = object()
                warm = asyncio.create_task(asyncio.to_thread(
                    translator.warmup, recovery_epoch=epoch
                ))
                try:
                    await asyncio.shield(warm)
                except asyncio.CancelledError:
                    try:
                        translator.cancel_warmup(recovery_epoch=epoch)
                    except BaseException as error:
                        try:
                            print(f"[sidecar] recovery cancellation signaling failed: {error}", flush=True)
                        except BaseException:
                            pass
                    # Preserve the first cancellation, but repeated cancellation
                    # cannot allow this owner to leave while its exact task runs.
                    while not warm.done():
                        try:
                            await asyncio.shield(warm)
                        except asyncio.CancelledError:
                            continue
                        except BaseException:
                            if not warm.done():
                                raise
                    if not warm.cancelled():
                        warm.exception()
                    raise
                except Exception as error:
                    print(f"[sidecar] translation recovery prefill failed: {error}", flush=True)
                    continue
            print("[sidecar] Ollama is back — resuming translation", flush=True)
            n = len(self.mt_backlog)
            published = await self._publish_translation_recovery(
                generation, pipeline, translator,
                detail=(
                    f"translation restored — catching up on {n} queued line(s)"
                    if n
                    else "translation restored"
                ),
                mt=("degraded" if n else "ready"),
            )
            if not published:
                continue
            await self._drain_mt_backlog()
            # A completion-future callback may legitimately advance the
            # mutation generation while the drain's final scan is in flight.
            # Perform one bounded convergence scan before deciding whether the
            # user-visible health state is still degraded.
            await self.refill_persisted_mt_backlog_async(force=True)
            if not self.ollama_is_down():
                with self._mt_backlog_lock:
                    recovery_pending = bool(
                        self.mt_backlog
                        or self._mt_backlog_inflight_keys
                        or self._mt_backlog_rescan_required
                        or getattr(self, "_mt_backlog_disk_remaining", 0)
                    )
                await self._publish_translation_recovery(
                    generation, pipeline, translator,
                    detail=(
                        "translation restored — queued lines are still catching up"
                        if recovery_pending
                        else "translation ready"
                    ),
                    mt=("degraded" if recovery_pending else "ready"),
                )
            # If the drain hit another connection failure, ollama is "down"
            # again and the while-loop keeps probing.

    async def _mt_backlog_loop(self):
        """Continuously converge durable MT recovery work while the engine is
        healthy. Previously backlog drain was reachable only from the Ollama
        DOWN->UP transition, so jobs queued for a non-connection error—or left
        behind after a partial drain—could remain forever while health was UP."""
        while True:
            await asyncio.sleep(max(0.05, MT_BACKLOG_DRAIN_INTERVAL_SEC))
            startup_managed = self._startup_recovery_task is not None
            if (
                self.pipeline is None
                or (
                    startup_managed
                    and (
                        self.status != "ready"
                        or self.health.get("mt") != "ready"
                        or self.health.get("ollama") != "up"
                    )
                )
            ):
                continue
            try:
                await self.refill_persisted_mt_backlog_async()
                if self.mt_backlog:
                    await self._drain_mt_backlog()
                    await asyncio.to_thread(self._report_stale_mt_backlog)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(
                    f"[sidecar] continuous MT backlog drain skipped: {exc}", flush=True
                )

    def _report_stale_mt_backlog(self):
        """Write one content-free incident per affected session after the
        bounded retry loop has failed to converge for five minutes."""
        now = time.time()
        with self._mt_backlog_lock:
            jobs = list(self.mt_backlog)
        for job in jobs:
            try:
                age = now - float(job.get("backlog_since") or now)
            except (TypeError, ValueError):
                age = 0.0
            session_id = str(job.get("session_id") or "")
            # A malformed/legacy row may have no session id.  It still needs a
            # loud incident, but without a stable sentinel this loop emitted
            # the same incident every polling interval forever.
            incident_key = session_id or "<sessionless>"
            if (
                age < MT_BACKLOG_INCIDENT_SEC
                or incident_key in self._mt_backlog_incident_sessions
            ):
                continue
            appended = append_capture_incident(
                "mt_backlog",
                "stalled",
                source="sidecar",
                session_id=session_id or None,
                code=-1,
                reason="translation-backlog-not-converged",
            )
            if appended is True:
                self._mt_backlog_incident_sessions.add(incident_key)

    async def _drain_mt_backlog(self):
        """Re-translate the queued untranslated finals (FIFO), re-emitting the
        authoritative `translation` for each original uid. If Ollama goes down
        again mid-drain, the remaining jobs are re-queued and we stop."""
        if self._mt_backlog_drain_lock is None:
            self._mt_backlog_drain_lock = asyncio.Lock()
        async with self._mt_backlog_drain_lock:
            await self._drain_mt_backlog_locked()

    async def _drain_mt_backlog_locked(self):
        if self.pipeline is None:
            return
        self._ensure_mt_backlog_tracking()
        max_jobs = max(1, MT_BACKLOG_PASS_MAX_JOBS)
        deadline = time.monotonic() + max(0.01, MT_BACKLOG_PASS_MAX_SEC)
        # Lifecycle authority may wait on SQLite or filesystem locks. Snapshot
        # the finite FIFO prefix without dequeueing anything, then read that
        # authority off-loop without holding the lock needed by live finals.
        with self._mt_backlog_lock:
            candidates = []
            runnable_count = 0
            for candidate in self.mt_backlog:
                candidate_key = self._mt_backlog_key(candidate)
                if candidate_key is None:
                    continue
                candidates.append((candidate, candidate_key))
                if candidate_key in self._mt_backlog_terminal_keys:
                    continue
                if (
                    candidate_key in self._mt_backlog_translation_pending_keys
                    or candidate_key in self._mt_backlog_completion_pending_keys
                ):
                    break
                runnable_count += 1
                if runnable_count >= max_jobs:
                    break

        def lifecycle_snapshot():
            tombstones = {}
            for _, candidate_key in candidates:
                if candidate_key[0] not in tombstones:
                    tombstones[candidate_key[0]] = session_lifecycle.is_tombstoned(
                        candidate_key[0]
                    )
            return {
                id(candidate): (candidate, candidate_key, tombstones[candidate_key[0]])
                for candidate, candidate_key in candidates
            }

        lifecycle = await asyncio.to_thread(lifecycle_snapshot)
        with self._mt_backlog_lock:
            jobs = []
            queue_mutated = False
            while self.mt_backlog and len(jobs) < max_jobs:
                job = self.mt_backlog[0]
                key = self._mt_backlog_key(job)
                if key is None:
                    self.mt_backlog.popleft()
                    queue_mutated = True
                    continue
                checked = lifecycle.get(id(job))
                if checked is None or checked[0] is not job or checked[1] != key:
                    break
                if checked[2]:
                    self.mt_backlog.popleft()
                    self._mt_backlog_queued_keys.discard(key)
                    self._mt_backlog_durable_keys.discard(key)
                    self._mt_backlog_inflight_keys.discard(key)
                    queue_mutated = True
                    continue
                if key in self._mt_backlog_terminal_keys:
                    self.mt_backlog.popleft()
                    self._mt_backlog_queued_keys.discard(key)
                    queue_mutated = True
                    continue
                if (
                    key in self._mt_backlog_translation_pending_keys
                    or key in self._mt_backlog_completion_pending_keys
                ):
                    break
                self.mt_backlog.popleft()
                self._mt_backlog_queued_keys.discard(key)
                self._mt_backlog_inflight_keys.add(key)
                jobs.append(job)
                queue_mutated = True
            if queue_mutated:
                self._mt_backlog_mutation_generation += 1
        if not jobs:
            return

        def restore_prefix(items):
            """Put failed current+suffix before every concurrently-added tail."""
            with self._mt_backlog_lock:
                prefix = collections.deque()
                for item in items:
                    item_key = self._mt_backlog_key(item)
                    if item_key is None:
                        continue
                    self._mt_backlog_inflight_keys.discard(item_key)
                    if (
                        item_key in self._mt_backlog_terminal_keys
                        or item_key in self._mt_backlog_queued_keys
                    ):
                        continue
                    prefix.append(item)
                    self._mt_backlog_queued_keys.add(item_key)
                prefix.extend(self.mt_backlog)
                self.mt_backlog = prefix
                self._mt_backlog_mutation_generation += 1

        print(f"[sidecar] re-translating {len(jobs)} queued line(s)", flush=True)
        for index, job in enumerate(jobs):
            if self.ollama_is_down() or time.monotonic() >= deadline:
                restore_prefix(jobs[index:])
                return
            key = self._mt_backlog_key(job)
            with self._mt_backlog_lock:
                self._mt_backlog_translation_pending_keys.add(key)
            translation_future = asyncio.get_running_loop().run_in_executor(
                None, self.pipeline._run_translation, job, self.loop
            )

            def translation_settled(_future, *, translation_key=key):
                with self._mt_backlog_lock:
                    self._mt_backlog_translation_pending_keys.discard(translation_key)
                    self._mt_backlog_mutation_generation += 1

            translation_future.add_done_callback(translation_settled)
            try:
                translated = await asyncio.wait_for(
                    asyncio.shield(translation_future),
                    timeout=max(0.001, deadline - time.monotonic()),
                )
            except asyncio.CancelledError:
                restore_prefix(jobs[index:])
                raise
            except asyncio.TimeoutError:
                restore_prefix(jobs[index:])
                print(
                    "[sidecar] backlog translation exceeded bounded pass; "
                    "worker remains fenced until it returns",
                    flush=True,
                )
                return
            except Exception as exc:
                restore_prefix(jobs[index:])
                print(
                    f"[sidecar] backlog translation raised "
                    f"{type(exc).__name__}; retrying later",
                    flush=True,
                )
                return
            if translated is not True or self.ollama_is_down():
                restore_prefix(jobs[index:])
                return
            with self._mt_backlog_lock:
                self._mt_backlog_completion_pending_keys.add(key)
            completion_future = asyncio.get_running_loop().run_in_executor(
                None, self._mark_deferred_job_done, job
            )

            def settle_completion(future, *, completion_key=key):
                try:
                    succeeded = future.result() is True
                except BaseException:
                    succeeded = False
                with self._mt_backlog_lock:
                    self._mt_backlog_completion_pending_keys.discard(completion_key)
                    if succeeded:
                        self._remember_mt_terminal_locked(completion_key)
                        self._mt_backlog_durable_keys.discard(completion_key)
                        self._mt_backlog_inflight_keys.discard(completion_key)
                        kept = collections.deque()
                        for queued_job in self.mt_backlog:
                            queued_key = self._mt_backlog_key(queued_job)
                            if queued_key == completion_key:
                                self._mt_backlog_queued_keys.discard(queued_key)
                            else:
                                kept.append(queued_job)
                        self.mt_backlog = kept
                    self._mt_backlog_mutation_generation += 1

            completion_future.add_done_callback(settle_completion)
            try:
                marked = await asyncio.wait_for(
                    asyncio.shield(completion_future),
                    timeout=max(0.001, deadline - time.monotonic()),
                )
            except asyncio.CancelledError:
                restore_prefix(jobs[index:])
                raise
            except asyncio.TimeoutError:
                restore_prefix(jobs[index:])
                print(
                    "[sidecar] backlog completion exceeded bounded pass; "
                    "worker remains fenced until it returns",
                    flush=True,
                )
                return
            except Exception as exc:
                restore_prefix(jobs[index:])
                print(
                    f"[sidecar] backlog completion raised "
                    f"{type(exc).__name__}; retrying later",
                    flush=True,
                )
                return
            if marked is not True:
                restore_prefix(jobs[index:])
                return
            with self._mt_backlog_lock:
                changed = key in self._mt_backlog_inflight_keys
                self._mt_backlog_inflight_keys.discard(key)
                if key not in self._mt_backlog_terminal_keys:
                    self._remember_mt_terminal_locked(key)
                    changed = True
                self._mt_backlog_durable_keys.discard(key)
                if changed:
                    self._mt_backlog_mutation_generation += 1

        # Populate the next bounded heartbeat without scanning journals on the
        # event-loop thread. Newly loaded rows intentionally wait for the next
        # pass so a large outage cannot become one unbounded callback.
        try:
            await self.refill_persisted_mt_backlog_async()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[sidecar] backlog refill skipped: {type(exc).__name__}", flush=True)

    async def _send_capture_connection_status(self, websocket):
        """Current paired capture snapshot, ordered with Stop and wholly bounded."""
        timeout = protocol_handlers.WS_SEND_TIMEOUT_SECONDS
        async def ordered_status():
            async with self._capture_claim_publish_lock:
                session_id = self.session_id
                recording = bool(self._capture_only_active or (
                    self.pipeline is not None and getattr(self.pipeline, "recording", False)
                )) and not (
                    session_id == getattr(self, "_stopping_session", None)
                    or getattr(self, "_shutting_down", False)
                )
                message = {
                    "type": "status",
                    "status": "recording" if recording else self.status,
                    "recording": recording,
                    "session_id": session_id,
                    "capture_ready": bool(recording or getattr(self, "_startup_recovery_ready", True)),
                    **({"detail": "Interrupted meeting recovery could not be verified; recording remains blocked."}
                       if getattr(self, "_startup_recovery_error", None) else {}),
                }
                await websocket.send(generated_protocol.encode_ui_event(message))
        # Includes gate queueing and send; cancellation retires this exact
        # snapshot before the handler's outer membership cleanup returns.
        await asyncio.wait_for(ordered_status(), timeout=timeout)

    async def broadcast(self, message: dict):
        # Serialize only user capture claims with Stop's quiescing publication.
        # Stop still freezes earned READY/PCM/EOS ownership before any await.
        recording_claim = (
            message.get("type") == "status" and message.get("status") == "recording"
        ) or (
            message.get("type") == "session_state" and message.get("state") == "recording"
        )
        stop_claim = (
            message.get("type") == "session_state" and message.get("state") == "quiescing"
        )
        if recording_claim or stop_claim:
            async with self._capture_claim_publish_lock:
                claim_session = message.get("session_id") or self.session_id
                if recording_claim and (
                    claim_session != self.session_id
                    or claim_session == getattr(self, "_stopping_session", None)
                    or getattr(self, "_shutting_down", False)
                ):
                    return
                # Already-admitted sends finish before quiescing. A queued
                # recording send after Stop is rejected above, not reordered.
                return await self._broadcast_capture_claim_current(message)
        return await self._broadcast_capture_claim_current(message)

    async def _broadcast_capture_claim_current(self, message: dict):
        """Send to every client. Hardened to never raise: a slow or broken
        client is dropped rather than allowed to tear down the calling task
        (e.g. the STT loop)."""
        try:
            message_type = generated_protocol.broadcast_message_type(message)
            validate_error_message(message)
        except ValueError as exc:
            # Fail closed: a new/free-form reason must be added to the versioned
            # registry before it can cross the WebSocket boundary.
            print(f"[sidecar] rejected outbound protocol error: {exc}", file=sys.stderr)
            return
        if message_type == "capture_start":
            session_id = message.get("session_id")
            for websocket, machine in tuple(self._capture_protocol_states.items()):
                if machine.can_authorize(session_id):
                    machine.authorize(
                        {
                            "type": "capture_start",
                            "session_id": session_id,
                        }
                    )
        if not self.clients:
            return
        if (
            message_type
            in {
                "draft_asr",
                "draft_mt",
                "draft_retract",
                "committed",
                "confirmed",
                "hypothesis",
                "translation_partial",
                "translation",
                "revision",
                "asr_revision",
                "speaker_update",
                "error",
                "metrics",
            }
            and "session_id" not in message
        ):
            message = {**message, "session_id": self.session_id}
        # Protocol-v3 capture helpers have a deliberately tiny reverse
        # protocol. They must never receive transcript/translation/metrics/UI
        # broadcasts (the Windows helper is send-only while streaming). The
        # only broadcast capture control is capture_start; connection-scoped
        # ACK/EOS/error replies use handler.send_capture_message directly.
        recipients = self.clients.copy()
        if message_type == "capture_start":
            recipients.intersection_update(self._capture_protocol_states)
        else:
            roles = getattr(self, "_connection_roles", {})
            recipients = {
                websocket
                for websocket in recipients
                if (
                    type(roles) is dict
                    and roles.get(websocket) == protocol_handlers.ConnectionRole.UI
                )
            }
        # Encoding is a message-level validation boundary, not evidence that
        # every connected client is broken. A malformed producer payload must
        # be rejected once without disconnecting healthy HUDs from all future
        # broadcasts.
        try:
            encoded_message = generated_protocol.encode_broadcast_message(message)
        except (generated_protocol.ProtocolSurfaceError, ValueError) as exc:
            print(
                f"[sidecar] rejected malformed broadcast: {exc}",
                file=sys.stderr,
            )
            return
        send_timeout = protocol_handlers.WS_SEND_TIMEOUT_SECONDS

        async def _deliver(ws):
            try:
                await asyncio.wait_for(
                    # The payload was validated and encoded exactly once
                    # above. Reusing those immutable bytes makes malformed
                    # producer data a message-level rejection and prevents
                    # per-client encoder behavior from splitting the fan-out.
                    ws.send(encoded_message),
                    timeout=send_timeout,
                )
                return True
            except asyncio.CancelledError:
                raise
            except Exception:
                # ConnectionClosed or any transport error -> drop that client.
                self.clients.discard(ws)
                return False

        delivered = (
            any(await asyncio.gather(*(_deliver(ws) for ws in recipients)))
            if recipients
            else False
        )
        # CM.005: the terminal `translation` message is the one whose arrival
        # commits a rendered line in the HUD, so it — and only it — closes the
        # sidecar leg of the capture->render span. `confirmed` also carries the
        # trace IDs (so the UI can correlate) but must not be mistaken for the
        # final hand-off, or the sidecar's stage order would invert.
        if _SPAN_TRACER is not None and delivered and message_type == "translation":
            _SPAN_TRACER.stage_all(
                message.get("trace_ids"),
                "sidecar_broadcast_sent",
                {"message_type": "translation", "id": message.get("id")},
            )

    def _build_stt(self, *, warm_model=True, local_worker: bool = False):
        """Construct the STT model. Runs in a worker thread and MAY raise on
        model-load/download failure (handled by _load_model)."""
        whisper_prompt = self.term_engine.get_whisper_prompt()
        if os.environ.get("MALBIT_PRODUCTION") != "1" and local_worker:
            config = load_stt_config()
            if config["engine"] == "mlx-whisper":
                from asr.local_mlx_process import LocalMlxProcess
                with self._local_mlx_lock:
                    backend = getattr(self, "_local_mlx_backend", None)
                    if backend is None:
                        backend = LocalMlxProcess(config["model"], None, None)
                        self._local_mlx_backend = backend
                    if backend.model != config["model"]:
                        raise ValueError("local MLX model changed; restart the sidecar")
                return StreamingSTT(
                    whisper_prompt=whisper_prompt, debug=DEBUG, term_engine=self.term_engine,
                    backend=backend, warm_model=warm_model,
                )
        return StreamingSTT(
            whisper_prompt=whisper_prompt, debug=DEBUG, term_engine=self.term_engine,
            warm_model=warm_model,
        )

    def _build_live_channel_stt(
        self,
        channel: str,
        *,
        session_id: str | None = None,
        meeting_hotword_context=None,
    ):
        """Admit heavyweight live-channel activation through the one model slot.

        Capture is already authorized and canonical PCM is already durable when
        this runs, so scheduler delay, critical thermal deferral, or model-load
        failure can degrade processing but can never delay/drop source audio.
        """
        if meeting_hotword_context is not None:
            if not isinstance(
                meeting_hotword_context,
                asr_hotword_bias.MeetingHotwordContext,
            ):
                raise TypeError("invalid meeting ASR context snapshot")
            if meeting_hotword_context.session_id != session_id:
                raise ValueError("meeting ASR context session mismatch")
        with asr_hotword_bias.activate_meeting_hotword_context(meeting_hotword_context):
            build_stt = self._build_stt
            primary = self.stt
            if (
                channel == "system" and self.model_ready
                and getattr(primary, "engine", None) == "mlx-whisper"
                and load_stt_config() == {"engine": "mlx-whisper", "model": primary.model_repo}
            ):
                # Each lane needs its own accumulator. The local MLX runtime
                # already holds the same model weights after primary warmup.
                def build_stt():
                    return self._build_stt(warm_model=False)
            if session_id is None:
                return build_stt()
            digest = get_startup_context().models.asr_digest
            job = ResourceJob(
                session_id=session_id,
                channel=channel,
                kind="pipeline_activation",
                priority=ResourcePriority.FINAL_ASR,
                deadline=time.monotonic() + 30.0,
                model_digest=digest,
                payload_reference=f"capture:{session_id}:{channel}",
            )
            return self.resource_arbiter.run(job, build_stt)

    def _on_load_model_done(self, task) -> None:
        """R-15: make a failure in `_load_model`'s post-`model_ready` tail
        visible instead of letting it die with an un-awaited Task."""
        if task.cancelled():
            return
        exc = task.exception()
        if exc is None:
            return
        self.model_error = str(exc)
        print(
            f"[sidecar] startup task failed after the model became ready: {exc!r}",
            file=sys.stderr,
            flush=True,
        )
        try:
            loop = getattr(self, "loop", None)
            if loop is not None and loop.is_running():
                # No new protocol error code: health detail is the existing
                # channel for "the sidecar is up but startup did not finish".
                loop.create_task(
                    self.update_health(detail=f"startup did not finish cleanly: {exc}")
                )
        except Exception:
            pass

    def _on_system_stt_prewarm_done(self, task) -> None:
        """Observe the post-ready system-channel warmup without downgrading the
        already-usable primary lane when the optional second instance fails."""
        if task.cancelled():
            return
        try:
            exc = task.exception()
        except Exception as error:
            exc = error
        if exc is not None:
            print(f"[sidecar] system-channel STT pre-warm skipped: {exc}", flush=True)

    async def _prewarm_system_stt_after_ready(self) -> None:
        """Build the optional second StreamingSTT only after status=ready.

        M-30 deliberately removes this several-second, independent build from
        the cold-start critical path.  A meeting that begins before it finishes
        still records canonical system audio and uses the existing lazy/off-loop
        activation path; no capture permission or frame admission waits here.
        """
        if not get_startup_context().dual_capture:
            return
        if self._system_stt_prewarmed is not None or self.pipeline_system is not None:
            return
        expected_session = self.session_id
        expected_context = self._meeting_hotword_context
        expected_primary = self.pipeline
        if expected_session is not None:
            await self._activate_system_pipeline_generation(
                expected_session, expected_context, expected_primary
            )
            return
        # Neutral prewarm and live activation share one build/commit lock. A
        # Start racing this await waits for and claims this exact neutral model
        # container instead of launching a second heavyweight build.
        async with self._system_activation_lock:
            if self._system_stt_prewarmed is not None:
                system_stt = self._system_stt_prewarmed
            elif self.pipeline_system is not None:
                return
            else:
                system_stt = await asyncio.to_thread(
                    self._build_live_channel_stt,
                    "system",
                    session_id=None,
                    meeting_hotword_context=None,
                )
                self._system_stt_prewarmed = system_stt
        print("[sidecar] system-channel STT pre-warmed after ready", flush=True)
        # A context-neutral build may be retained for a later admitted session.
        # A build that ran under a now-stale session is discarded rather than
        # ever being attached to a newer generation.
        if (
            self.session_id is not None
            and self._dual_active
            and "system" in self._capture_only_channels
        ):
            # A Start raced the neutral prewarm. Keep the model container as a
            # neutral prewarm and let the current-generation single-flight bind
            # the exact admitted session/context.
            self._schedule_system_pipeline_activation(
                self.session_id, self._meeting_hotword_context, self.pipeline
            )

    async def _wait_for_startup_sample(self):
        observed = getattr(self, "_startup_resource_observed", None)
        if observed is not None and not observed.is_set():
            try:
                await asyncio.wait_for(observed.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                # The monitor continues updating the snapshot. Do not spend
                # another startup wait if its first sample missed the budget.
                self._startup_resource_observed = None

    async def _build_startup_stt(self):
        """Retry transient local loads without switching model authority."""
        local_mlx = load_stt_config()["engine"] == "mlx-whisper"
        if local_mlx and getattr(self, "_startup_resource_observed", None) is not None:
            await self._wait_for_startup_sample()

        async def build_when_memory_permits():
            # A Metal OOM can abort the entire capture process. Keep the
            # socket and recorder responsive until the native monitor clears
            # known critical pressure before entering local GPU code.
            if local_mlx and getattr(self, "resource_snapshot", {}).get("pressure_state") == "critical":
                # At most a brief pause for the monitor to settle, then load
                # anyway: memory pressure never holds the speech model back.
                print("[startup] local speech warmup under memory pressure; loading now", flush=True)
                deadline = time.monotonic() + 3.0
                while (getattr(self, "resource_snapshot", {}).get("pressure_state") == "critical"
                       and time.monotonic() < deadline):
                    await asyncio.sleep(0.25)
            return await asyncio.to_thread(self._build_stt)

        for delay in (0.25, 2.0, 3.0):
            try:
                return await build_when_memory_permits()
            except OSError as exc:
                if not isinstance(exc, (TimeoutError, ConnectionError)) and exc.errno not in {
                    errno.EAGAIN, errno.EBUSY, errno.EINTR, errno.ETIMEDOUT,
                }:
                    raise
                print(f"[sidecar] Temporary speech load failure; retrying in {delay:g}s", flush=True)
            await asyncio.sleep(delay)
        return await build_when_memory_permits()

    async def _load_model(self, *, parallel_warmup: bool = True):
        """Load the STT model off the event loop, broadcasting progress. Never
        crashes the process on failure — the server stays up and reports it."""
        self._startup_phase_ns["model_lane_start"] = time.monotonic_ns()
        await self.broadcast({"type": "status", "status": "loading"})
        # HL-24: overlap independent primary-STT loading and bilingual MT
        # prefill. Readiness still waits for both; cancellation drains the MT
        # worker, and the process-wide real-model ban remains authoritative.
        startup_engine = self.engine
        startup_translator = None
        translation_warm_task = None
        translation_warm_t0 = None
        # Observe the same first sample before deciding whether to overlap.
        if parallel_warmup and getattr(self, "_startup_resource_observed", None) is not None:
            await self._wait_for_startup_sample()
        # Under known critical pressure use the existing sequential warmup.
        if (parallel_warmup and self.resource_snapshot.get("pressure_state") != "critical"
                and os.environ.get("MALBIT_FORBID_REAL_MODELS") != "1"):
            try:
                startup_translator = build_translator(self.term_engine, self.engine)
                bind_transport = getattr(
                    startup_translator, "set_transport_activity", None
                )
                if callable(bind_transport):
                    bind_transport(self.resource_arbiter.transport_activity)
                translation_warm_t0 = time.monotonic()
                self._startup_phase_ns["mt_warm_start"] = time.monotonic_ns()
                translation_warm_task = asyncio.create_task(
                    self._check_translation(startup_translator, defer_unready=True)
                )
            except Exception as e:
                # A construction-only failure must not take down STT startup.
                # Fall back to the measured sequential path and let its normal
                # health/error contract describe the translation backend.
                print(
                    f"[sidecar] parallel translation warmup unavailable "
                    f"({e}) — using sequential startup",
                    flush=True,
                )
                startup_translator = None
                translation_warm_task = None
                translation_warm_t0 = None

        async def _cancel_and_drain_translation_warmup():
            """Do not return while the bounded startup coordinator still runs.

            Cancelling an asyncio.to_thread wrapper cannot stop its worker.
            The translator owns cancellation/transport close and a 25-second
            overall bound, so signal it and then observe that exact task to
            completion.  A fixed short wait followed by Task.cancel() merely
            hid the worker while asyncio.run still had to drain its executor.
            """
            if translation_warm_task is None:
                return
            cancel_warmup = getattr(startup_translator, "cancel_warmup", None)
            if callable(cancel_warmup):
                cancel_warmup()
            try:
                await asyncio.shield(translation_warm_task)
            except BaseException:
                # The original STT/coroutine failure remains authoritative;
                # this await exists solely to prove cleanup has converged.
                pass
        try:
            from model_access_policy import refuse_real_model
            refuse_real_model("startup speech/translation", "startup")
            self._startup_phase_ns["stt_build_start"] = time.monotonic_ns()
            stt = await self._build_startup_stt()
            self._startup_phase_ns["stt_build_end"] = time.monotonic_ns()
        except asyncio.CancelledError:
            await _cancel_and_drain_translation_warmup()
            raise
        except Exception as e:
            await _cancel_and_drain_translation_warmup()
            self.model_error = str(e)
            self.status = "error"
            print(f"[sidecar] STT model load failed: {e}")
            await self.broadcast(
                error_message("speech_model_load_failed", speech_load_error_message(str(e)))
            )
            await self.update_health(
                detail=f"speech model failed to load: {e}", stt="error",
                **({"mt": "degraded"}
                   if self.health.get("mt") == "warming"
                   or os.environ.get("MALBIT_FORBID_REAL_MODELS") == "1"
                   else {}),
            )
            if self._capture_only_active and self.session_id is not None:
                detail = (
                    "Authoritative speech processing is unavailable; canonical "
                    f"audio is still recording for recovery ({e})."
                )
                self._capture_pipeline_detail = detail
                marker = getattr(self.active_recorder, "mark_processing_fault", None)
                if callable(marker):
                    marker(detail)
                await self.broadcast(
                    {
                        "type": "session_state",
                        "session_id": self.session_id,
                        "state": "recording",
                        "phase": "final_asr",
                        "completed": 0,
                        "total": 1,
                        "detail": detail,
                        "recoverable": True,
                    }
                )
            return

        self.stt = stt
        # Carry any primary-language prior chosen before the model finished
        # loading into the freshly-built STT engine.
        self.stt.primary_lang = self.primary_lang
        self._startup_phase_ns["pipeline_build_start"] = time.monotonic_ns()
        if startup_translator is None or startup_engine != self.engine:
            self.pipeline = Pipeline(self, self.term_engine, engine=self.engine)
        else:
            # Reuse the exact translator being warmed; constructing another one
            # here would make the concurrent warmup a lie (the live Pipeline
            # would still own a cold model/client).
            self.pipeline = Pipeline(
                self,
                self.term_engine,
                engine=self.engine,
                translator_override=startup_translator,
            )
        self._startup_phase_ns["pipeline_build_end"] = time.monotonic_ns()
        self.model_ready = True
        # R-14 (QA audit 2026-08-08 N-9): this used to say "ready" here — before
        # the second (system-channel) STT build below, before Ollama had been
        # reached at all, and before `translator.warmup()` had prefilled it.
        # "Ready" therefore meant "speech-to-text is loaded", while the user's
        # FIRST utterance still paid a 10-30 s Ollama model load. That is not a
        # slow first translation; it is a status message that is not true yet.
        # The distinct state lets the UI say what is actually happening instead
        # of inviting the user to speak into a pipeline that cannot answer.
        self.status = "warming_translation"
        print("[sidecar] STT model loaded (translation still warming)")
        await self.update_health(
            detail="speech model loaded — warming translation", stt="ready"
        )
        await self.broadcast(
            {
                "type": "status",
                "status": "warming_translation",
                "recording": self.session_id is not None,
                "session_id": self.session_id,
            }
        )

        # Start may already have authorized capture while this model was
        # loading. Attach processing without restarting/replacing the durable
        # recorder. Any prefix captured before this point remains canonical on
        # disk and is explicitly marked for disk-backed ASR recovery.
        if self._capture_only_active and self.session_id is not None:
            expected_session = self.session_id
            expected_context = self._meeting_hotword_context
            expected_primary = self.pipeline
            prefix_counts = (
                dict(self.active_recorder._sample_counts)
                if isinstance(self.active_recorder, DurableSessionRecorder)
                and self.active_recorder.session_id == expected_session
                else {}
            )
            if (
                not self._meeting_generation_is_current(
                    expected_session,
                    expected_context,
                    expected_primary,
                    require_primary_recording=False,
                    require_primary_bound=False,
                )
                or not self._capture_only_active
            ):
                return
            # Give every pre-model sample a durable replay owner BEFORE live
            # processing is allowed to take over. A partial journal is not a
            # reason to lose capture: stay capture-only and surface a generic
            # recoverability fault so Stop can retry the exact deterministic
            # ranges.
            primary_channel = getattr(self, "_primary_capture_channel", None) or "mic"
            primary_channels = {
                channel
                for channel, interval in getattr(
                    self, "_capture_only_intervals", {}
                ).items()
                if channel == primary_channel
                and interval.get("session_id") == expected_session
                and interval.get("recorder") is self.active_recorder
            }
            # The durable OPEN is a successor-liability guard across the live
            # handoff. Do not materialize a prefix snapshot here: a retry at a
            # later sample would overlap it, and the helper may have a durable
            # unsent tail beyond the recorder count. Stop/startup freezes the
            # final canonical endpoint once, subtracts exact live ownership,
            # and materializes the deterministic complement.
            prefix_complete = primary_channels == {primary_channel}
            prefix_queued = 0
            if not prefix_complete:
                detail = (
                    "Canonical pre-model audio remains durable, but its "
                    "automatic transcription recovery journal is incomplete; "
                    "capture-only mode is retained."
                )
                marker = getattr(self.active_recorder, "mark_processing_fault", None)
                if callable(marker):
                    marker(detail)
                self._capture_pipeline_detail = detail
                await self.broadcast(
                    {
                        "type": "session_state",
                        "session_id": expected_session,
                        "state": "recording",
                        "phase": "final_asr",
                        "completed": 0,
                        "total": 1,
                        "detail": detail,
                        "recoverable": True,
                    }
                )
                return
            try:
                self._start_pipeline_for_session(
                    expected_primary,
                    expected_session,
                    expected_context,
                    start_recorder=False,
                )
            except Exception:
                # Recorder ownership was admitted before model load. Retire any
                # partially-created processing helpers/tasks but never touch the
                # recorder, session id, or frozen context.
                await self._fail_forward_capture_only(
                    expected_session,
                    expected_context,
                    dual_pending=(
                        "system" in getattr(self, "_capture_expected", set())
                        and not self._dual_active
                    ),
                    announce_capture_start=False,
                    preserve_capture_expected=True,
                )
                return
            if self._dual_active:
                self._capture_only_channels.add("system")
            if callable(getattr(expected_primary, "_admit_startup_asr_lead_in", None)):
                expected_primary._startup_asr_lead_in = True
            self._capture_only_active = False
            prefix_samples = sum(int(value) for value in prefix_counts.values())
            detail = None
            if prefix_samples:
                # M1.012: the prefix was durable but nothing ever transcribed
                # it. `run_finalize` only replays rows already in
                # pending_finals.jsonl, and the prefix has none -- no VAD or
                # pipeline was running to produce utterance boundaries -- so
                # everything said while Whisper loaded was recorded to disk
                # and then silently dropped from the transcript, which is
                # exactly the "initial remote speech lost" this item forbids.
                # Journal the prefix span per channel so the existing
                # disk-backed finalize path decodes and translates it.
                queued = prefix_queued
                detail = (
                    f"{prefix_samples} canonical samples were captured before "
                    "the authoritative model pipeline was ready"
                    + (
                        f" and are queued for disk-backed ASR recovery "
                        f"({queued} span(s))."
                        if queued
                        else " and remain durable for disk-backed ASR recovery."
                    )
                )
                marker = getattr(self.active_recorder, "mark_processing_fault", None)
                if callable(marker):
                    marker(detail)
            self._capture_pipeline_detail = detail
            await self.broadcast(
                {
                    "type": "session_state",
                    "session_id": self.session_id,
                    "state": "recording",
                    "phase": "final_asr",
                    "completed": 1,
                    "total": 1,
                    "detail": detail,
                    "recoverable": True,
                }
            )

        # FIX 4: verify the translation backend up front so a missing Ollama /
        # un-pulled model lights the global banner instead of failing per-line.
        # R-14: this is also where `translator.warmup()` runs (the 10-30 s
        # Ollama model load + prefill), so only AFTER it returns is the whole
        # pipeline genuinely able to answer.
        _warm_t0 = translation_warm_t0 or time.monotonic()
        if translation_warm_task is None:
            self._startup_phase_ns["mt_warm_start"] = time.monotonic_ns()
            checked = await self._check_translation()
        else:
            checked = await translation_warm_task
        # Qualify the attached translator if a speculative check ran before
        # the daemon was reachable, or an engine change superseded its probe.
        while checked is False:
            checked = await self._check_translation()
        self._startup_phase_ns["mt_warm_end"] = time.monotonic_ns()
        self._mt_warm_ms = (time.monotonic() - _warm_t0) * 1000
        self.status = "ready"
        print(
            f"[sidecar] translation warm after {self._mt_warm_ms:.0f}ms"
            if not self.translation_unavailable
            else "[sidecar] translation unavailable — proceeding without a warm MT lane",
            flush=True,
        )

        await self.broadcast(
            {
                "type": "status",
                "status": ("recording" if self.session_id is not None else "ready"),
                "recording": self.session_id is not None,
                "session_id": self.session_id,
            }
        )
        self._startup_phase_ns["ready_published"] = time.monotonic_ns()
        print(
            "[sidecar] startup_phases "
            + json.dumps(self._startup_phase_ns, sort_keys=True, separators=(",", ":")),
            flush=True,
        )
        print("[sidecar] Ready (auto language + speaker tracking)")

        # The user-facing pipeline is ready now.  Only now may the independent
        # system-channel STT prewarm consume model/GPU resources.  It is tracked
        # and observed, never an unreferenced fire-and-forget task.
        if get_startup_context().dual_capture and (
            self._system_stt_prewarm_task is None
            or self._system_stt_prewarm_task.done()
        ):
            self._system_stt_prewarm_task = asyncio.create_task(
                self._prewarm_system_stt_after_ready()
            )
            self._system_stt_prewarm_task.add_done_callback(
                self._on_system_stt_prewarm_done
            )
            if (
                self.session_id is not None
                and self._dual_active
                and "system" in self._capture_only_channels
            ):
                # Capture began during cold start. Readiness has already been
                # announced; keep this tracked loader alive long enough to attach
                # disk-backed processing instead of letting loop teardown cancel
                # it in embedders/tests that await _load_model directly.
                await self._system_stt_prewarm_task

    async def _check_translation(self, translator=None, *, defer_unready=False):
        translator = translator or self.pipeline.translator
        with self._translation_recovery_lock:
            startup_generation = self._translation_outage_generation
            startup_pipeline = self.pipeline
            if getattr(translator, "uses_ollama", False):
                epoch = getattr(self, "_startup_translation_warmup_epoch", None)
                if (epoch is None or epoch[0] != startup_generation
                        or epoch[1] is not startup_pipeline
                        or epoch[2] is not translator):
                    epoch = (startup_generation, startup_pipeline, translator, object())
                    self._startup_translation_warmup_epoch = epoch
                startup_epoch = epoch[3]
        def still_current():
            current_pipeline = self.pipeline
            return (
                startup_generation == self._translation_outage_generation
                and (startup_pipeline is None or current_pipeline is startup_pipeline)
                and (current_pipeline is None or current_pipeline.translator is translator)
            )
        # For the Ollama engine, ping the server first (short timeout) so a
        # dead/hung Ollama can be told apart from a missing model — and so it
        # can never stall startup.
        if getattr(translator, "uses_ollama", False):
            def timed_catalog_snapshot():
                started = time.monotonic_ns()
                completed = False
                try:
                    result = translator.catalog_snapshot()
                    completed = True
                    return result
                finally:
                    # Time the actual worker call even if its asyncio waiter
                    # was cancelled. No text, model name or transport data.
                    timing = {"duration_ns": time.monotonic_ns() - started,
                              "completed": completed}
                    try:
                        print("[sidecar] startup_catalog " + json.dumps(
                            timing, sort_keys=True, separators=(",", ":")), flush=True)
                    except Exception:
                        pass  # Diagnostic output cannot change readiness.
            catalog_started = time.monotonic()
            catalog = (await asyncio.to_thread(timed_catalog_snapshot)
                       if hasattr(translator, 'catalog_snapshot') else None)
            # The app's private Ollama process may still be binding its port.
            # Recheck a quick refusal once before publishing an outage.
            if catalog == (False, False) and time.monotonic() - catalog_started < 0.25:
                await asyncio.sleep(0.25)
                with self._translation_recovery_lock:
                    if not still_current():
                        return False
                catalog = await asyncio.to_thread(timed_catalog_snapshot)
            up = catalog[0] if catalog is not None else await asyncio.to_thread(ping_ollama)
            if not up:
                if defer_unready:
                    # The early probe overlaps daemon startup. Leave the
                    # outage decision to the attached pipeline's check.
                    return False
                with self._translation_recovery_lock:
                    if not still_current():
                        return False
                    self._mark_translation_unavailable()
                    startup_generation = self._translation_outage_generation
                self.translation_unavailable_error = OLLAMA_DOWN_ERROR
                print(
                    "[sidecar] WARNING: Ollama is not responding — translation paused"
                )
                await self.broadcast(
                    error_message("translation_backend_unavailable", OLLAMA_DOWN_ERROR)
                )
                with self._translation_recovery_lock:
                    if not still_current():
                        return False
                await self.update_health(
                    detail="Ollama is not running — translation paused until it returns",
                    ollama="down",
                    mt="down",
                )
                self._ensure_reprobe(startup=True)
                return
        try:
            ok = (
                catalog[1]
                if getattr(translator, "uses_ollama", False) and catalog is not None
                else (translator.check_model() if hasattr(translator, "check_model") else True)
            )
        except Exception as e:
            print(f"[sidecar] translation check error: {e}")
            ok = False
        if not ok:
            with self._translation_recovery_lock:
                if not still_current():
                    return False
                self._mark_translation_unavailable()
                startup_generation = self._translation_outage_generation
            model = getattr(translator, "model", None) or selected_llm_model()
            self.translation_unavailable_error = _ollama_error(model)
            print(
                f"[sidecar] WARNING: Ollama translation model not found. Run: ollama pull {model}"
            )
            await self.broadcast(
                error_message("translation_backend_unavailable", self.translation_unavailable_error)
            )
            with self._translation_recovery_lock:
                if not still_current():
                    return False
            await self.update_health(
                detail=f"translation model missing — run: ollama pull {model}",
                ollama="down",
                mt="down",
            )
            if getattr(translator, "uses_ollama", False):
                # The re-probe also checks the model, so pulling it recovers us.
                self._ensure_reprobe()
            return
        if hasattr(translator, "warmup"):
            try:
                if getattr(translator, "uses_ollama", False):
                    warm = asyncio.create_task(asyncio.to_thread(
                        translator.warmup, recovery_epoch=startup_epoch
                    ))
                    try:
                        await asyncio.shield(warm)
                    except asyncio.CancelledError:
                        try:
                            translator.cancel_warmup(recovery_epoch=startup_epoch)
                        except BaseException as error:
                            try:
                                print(f"[sidecar] startup cancellation signaling failed: {error}", flush=True)
                            except BaseException:
                                pass
                        while not warm.done():
                            try:
                                await asyncio.shield(warm)
                            except asyncio.CancelledError:
                                continue
                            except BaseException:
                                if not warm.done():
                                    raise
                        if not warm.cancelled():
                            warm.exception()
                        raise
                else:
                    await asyncio.to_thread(translator.warmup)
            except Exception as e:
                # A model-list response proves only that Ollama is reachable.
                # A failed prefill is not a warm translation lane and must
                # never be relabelled mt=ready.  Startup may still finish so
                # capture/ASR remain usable; health and the sticky banner tell
                # the truth until a subsequent translation succeeds or the
                # connection re-probe recovers.
                with self._translation_recovery_lock:
                    if not still_current():
                        return False
                    self._mark_translation_unavailable()
                    startup_generation = self._translation_outage_generation
                if is_connection_error(e):
                    self.translation_unavailable_error = OLLAMA_DOWN_ERROR
                    print(f"[sidecar] translation warmup connection failure: {e}")
                    await self.broadcast(
                        error_message(
                            "translation_backend_unavailable", OLLAMA_DOWN_ERROR
                        )
                    )
                    with self._translation_recovery_lock:
                        if not still_current():
                            return False
                    await self.update_health(
                        detail=(
                            "Ollama stopped responding during translation "
                            "warmup — queued lines will catch up automatically"
                        ),
                        ollama="down",
                        mt="down",
                    )
                    self._ensure_reprobe()
                else:
                    self.translation_unavailable_error = OLLAMA_RETRY_ERROR
                    print(f"[sidecar] translation warmup failed: {e}")
                    await self.broadcast(
                        error_message(
                            "translation_backend_unavailable", OLLAMA_RETRY_ERROR
                        )
                    )
                    with self._translation_recovery_lock:
                        if not still_current():
                            return False
                    await self.update_health(
                        detail=(
                            "translation warmup failed — the next line will "
                            "retry and affected lines remain recoverable"
                        ),
                        ollama="up",
                        mt="degraded",
                    )
                    if getattr(translator, "uses_ollama", False):
                        self._ensure_reprobe()
                return
        # A liveness/model-list success is not a warm lane.  Publish readiness
        # only after the prefill call returns.
        with self._translation_recovery_lock:
            if not still_current():
                return False
            self.translation_unavailable = False
            changed = self._set_health(detail="ready", mt="ready", ollama="up",
                                       _recovery_generation=startup_generation)
            revision = self._health_revision
            message = self.health_message() if changed else None
        if message is not None:
            await self._broadcast_health_revision(revision, message)
        return True

    def note_translation_failed(self, loop):
        """Called from the MT worker thread when a translation raises. Lights the
        global banner once (avoids spamming on every subsequent line).

        2026-08-03: this used to leave `self.health["mt"]` untouched, so a
        client connecting mid-outage got a `health` message claiming
        `mt: "ready"` immediately followed by this error broadcast claiming
        the opposite -- and `note_mt_ok`'s recovery broadcast (gated on
        `health.get("mt") != "ready"`) would never fire on recovery, since
        health never left "ready" in the first place. Marking it "degraded"
        here keeps health state and the sticky flag consistent both ways.
        """
        if self.translation_unavailable:
            return
        self._mark_translation_unavailable()
        self.translation_unavailable_error = OLLAMA_RETRY_ERROR
        self.update_health_threadsafe(
            loop,
            detail="translation hit an error — retrying on the next line",
            mt="degraded",
        )
        try:
            asyncio.run_coroutine_threadsafe(
                self.broadcast(
                    error_message("translation_backend_unavailable", OLLAMA_RETRY_ERROR)
                ),
                loop,
            )
        except Exception:
            pass

    # _durable_capture_end_sample, _has_durable_capture_session,
    # _wait_for_capture_helpers, _finalize_detached_session,
    # _detach_sealed_session, _finish_stop_teardown moved to
    # session_recovery.SessionRecoveryMixin (MOD.002) -- SidecarServer
    # inherits them from there; see that module's docstring.

    def _install_signal_handlers(self):
        """P0-8 (Jul 21 audit): Python's default SIGTERM behavior is to kill
        the process immediately — no exception, no cleanup. Rust sends
        SIGTERM on quit/restart (src-tauri/src/lib.rs), so without this an
        active session's transcript.txt/audio.wav (only written by
        SessionRecorder.stop(), which never ran) could be lost even though
        the crash-safe .pcm still lets the NEXT startup recover the raw
        audio. Installed once start() is actually running (never during
        unit tests, which construct SidecarServer() but don't run its async
        server loop). Best-effort: some environments (non-main thread,
        platforms without POSIX signals) don't support add_signal_handler —
        degrade to the prior "no special handling" behavior there."""
        import signal

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                self.loop.add_signal_handler(
                    sig,
                    lambda s=sig: asyncio.ensure_future(
                        self._handle_shutdown_signal(s)
                    ),
                )
            except (NotImplementedError, RuntimeError) as e:
                print(
                    f"[sidecar] signal handler for {sig!r} unavailable ({e})",
                    flush=True,
                )

    async def _handle_shutdown_signal(self, sig):
        if getattr(self, "_shutting_down", False):
            return
        self._shutting_down = True
        print(
            f"[sidecar] received {sig!r} — flushing any active session before exit",
            flush=True,
        )
        try:
            # Bound the WHOLE flush, not just each pipeline, so process exit is
            # guaranteed before Rust's GRACEFUL_WAIT force-kill (P0-8 follow-up).
            await asyncio.wait_for(
                self._flush_active_sessions(), timeout=SHUTDOWN_TOTAL_TIMEOUT_SEC
            )
        except asyncio.TimeoutError:
            print(
                f"[sidecar] shutdown flush exceeded {SHUTDOWN_TOTAL_TIMEOUT_SEC}s budget — "
                f"exiting; canonical audio is recoverable from crash-safe .pcm on next start",
                flush=True,
            )
        except Exception as e:
            print(f"[sidecar] shutdown flush error: {e}", flush=True)
        if self._shutdown_future is not None and not self._shutdown_future.done():
            self._shutdown_future.set_result(None)

    async def _flush_active_sessions(self):
        """Flush recording pipelines in the SAME order as the normal Stop
        (secondary before primary), so the secondary's final MT job is queued in
        the shared primary queue before the primary drains it — otherwise the
        secondary channel's last translation can be lost. Each pipeline keeps its
        own SHUTDOWN_FLUSH_TIMEOUT_SEC bound; the caller caps the total."""
        await self._retire_revoked_processing_for_shutdown()
        for p in (self.pipeline_system, self.pipeline):
            if p is not None and getattr(p, "recording", False):
                try:
                    await asyncio.wait_for(
                        p.stop_and_flush(), timeout=SHUTDOWN_FLUSH_TIMEOUT_SEC
                    )
                except Exception as e:
                    print(
                        f"[sidecar] shutdown flush failed for {getattr(p, 'source', '?')}: {e}",
                        flush=True,
                    )
        # Capture starts before model admission.  During that interval there
        # is intentionally no Pipeline to flush, but the durable recorder may
        # already own canonical PCM handles.  Seal it directly so an
        # authenticated shutdown/SIGTERM closes and fsyncs those handles
        # instead of relying on interpreter exit and next-start recovery.
        recorder = self.active_recorder
        if (
            isinstance(recorder, DurableSessionRecorder)
            and recorder.dir is not None
            and not recorder._sealed
        ):
            if (
                recorder._capture_durability is not None
                and recorder._capture_durability_sealed_receipt is None
            ):
                # Only Stop owns the terminal capture evidence. Teardown
                # closes this writer after the listener drains, and startup
                # recovers its authenticated audio without inventing EOS.
                print("[sidecar] unsealed stable capture retained for startup recovery", flush=True)
            else:
                await asyncio.to_thread(recorder.seal)
        # Queue emptiness is not enough: timeout/cancellation closes the HTTP
        # response, but its worker may still be unwinding.  Keep the sidecar
        # alive until both the scheduler job and its app-owned model transport
        # have exited, so Tauri cannot tear down Ollama underneath live I/O.
        idle = await asyncio.to_thread(
            self.resource_arbiter.wait_for_idle,
            SHUTDOWN_FLUSH_TIMEOUT_SEC,
        )
        if not idle:
            snapshot = self.resource_arbiter.snapshot()
            raise TimeoutError(
                "resource scheduler did not become transport-idle before "
                f"shutdown: {snapshot}"
            )

    async def _run_startup_crash_recovery(self) -> None:
        """Open the capture fence after a cooperative crash-recovery pass.

        Only work that can change the truth of interrupted audio/session state
        is on this fence.  Notes projection, permission backfill, and retention
        are deferred maintenance and cannot delay capture readiness.
        """
        started = time.monotonic()
        await self.broadcast(
            {
                "type": "status",
                "status": "recovering",
                "recording": False,
                "session_id": None,
                "capture_ready": False,
                "detail": "Recovering interrupted meeting state.",
            }
        )

        recordings_root = _recordings_base()
        sessions_root = _sessions_base()
        orphan_seen, orphan_recovered = await _run_startup_directory_batches(
            recordings_root,
            lambda anchored_root, names: recover_orphaned_sessions(
                anchored_root, session_names=names
            ),
            worker_uses_anchored_root=True,
        )
        durable_seen, durable_recovered = await _run_startup_directory_batches(
            sessions_root,
            lambda anchored_root, names: recover_durable_sessions(
                anchored_root, session_names=names),
            worker_uses_anchored_root=True,
        )
        v3_seen = 0
        v3_recovered = 0
        if session_v3_bridge.v3_enabled():
            v3_root = session_v3_bridge.live_sessions_root()
            v3_seen, v3_recovered = await _run_startup_directory_batches(
                v3_root,
                lambda anchored_root, names: session_v3_bridge.recover_v3_sessions(
                    anchored_root, session_names=names
                ),
                worker_uses_anchored_root=True,
            )

        elapsed_ms = round((time.monotonic() - started) * 1000, 1)
        self._startup_recovery_ready = True
        self._startup_recovery_error = None
        self.status = "loading"
        print(
            "[startup] crash recovery complete "
            f"in {elapsed_ms}ms "
            f"(legacy={orphan_recovered}/{orphan_seen}, "
            f"durable={durable_recovered}/{durable_seen}, "
            f"v3={v3_recovered}/{v3_seen})",
            flush=True,
        )
        # This is the capture publication point.  A client that had already
        # asked to resume while recovery was fenced replays Start on this exact
        # message; it need not wait for the speech/translation models.
        await self.broadcast(
            {
                "type": "status",
                "status": "loading",
                "recording": False,
                "session_id": None,
                "capture_ready": True,
                "recovery_ms": elapsed_ms,
            }
        )
        self._load_task = asyncio.create_task(self._load_model())
        self._load_task.add_done_callback(self._on_load_model_done)
        self._startup_maintenance_task = asyncio.create_task(
            self._run_deferred_startup_maintenance()
        )
        self._startup_maintenance_task.add_done_callback(
            self._on_startup_maintenance_done
        )

    def request_processing_policy_transition(self, caller):
        """Retire only authentic current processing; canonical OPEN stays owned."""
        owners = tuple(owner for owner in (self.pipeline, self.pipeline_system)
                       if owner is not None)
        session = self.session_id
        recorder = self.active_recorder
        context = self._meeting_hotword_context
        if (caller not in owners or asyncio.current_task() is not caller._stt_task
                or not self._recorder_owns_unsealed_session(recorder, session)
                or recorder._capture_admitted is not True
                or context is None or context.session_id != session
                or any(owner.recorder is not recorder
                       or owner._session_id_snapshot != session
                       or owner._meeting_hotword_context is not context for owner in owners)):
            raise SessionPersistenceError("policy transition has no current processing owner")
        opened = session_recovery._read_open_capture_processing_intervals(str(recorder.dir))
        channels = {owner._capture_channel_snapshot for owner in owners}
        original_channels = {row["channel"] for row in opened.values()
                             if row["session_id"] == session and row["start_sample"] == 0}
        if not channels <= original_channels or not self._capture_expected <= original_channels:
            raise SessionPersistenceError("policy transition has no original capture OPEN")
        existing = self._processing_policy_transition_task
        if existing is not None and not existing.done():
            if all(owner._processing_policy_revoked for owner in owners):
                return
            raise SessionPersistenceError("another processing transition remains owned")
        # Revoke and route capture before any task/callback allocation can fail.
        self._processing_policy_owners = owners
        self._capture_only_active = True
        self._capture_only_channels.update(channels)
        current_task = asyncio.current_task()
        for owner in owners:
            owner._processing_policy_revoked = True
            owner.recording = owner._accepting_audio = False
            for owned in (owner._stt_task, owner._mt_task, owner._speaker_task):
                if owned is not None and owned is not current_task and not owned.done():
                    owned.cancel()
        coroutine = self._retire_processing_policy(owners, session, recorder, context, opened)
        try:
            task = asyncio.create_task(coroutine, name=f"processing-policy:{session}")
        except BaseException as error:
            coroutine.close()
            self._processing_policy_transition_error = type(error).__name__
            self._capture_pipeline_detail = "Processing coordinator allocation failed; canonical capture remains owned."
            try:
                recorder.mark_processing_fault(self._capture_pipeline_detail)
            except BaseException as secondary:
                error.add_note("processing fault persistence also failed: " + type(secondary).__name__)
            raise
        self._processing_policy_transition_task = task
        try:
            task.add_done_callback(self._on_processing_policy_transition_done)
        except BaseException as error:
            # Keep the real published task and revoked owners; shutdown retrieves it.
            self._processing_policy_transition_error = type(error).__name__
            self._capture_pipeline_detail = "Processing coordinator observation registration failed."
            try:
                recorder.mark_processing_fault(self._capture_pipeline_detail)
            except BaseException as secondary:
                error.add_note("processing fault persistence also failed: " + type(secondary).__name__)
            raise

    def _on_processing_policy_transition_done(self, task):
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            print(f"[processing] policy retirement failed ({type(error).__name__})", flush=True)

    async def _retire_processing_policy(self, owners, session, recorder, context, opened):
        def current():
            return (self.session_id == session and self.active_recorder is recorder
                    and self._meeting_hotword_context is context
                    and tuple(owner for owner in (self.pipeline, self.pipeline_system)
                              if owner is not None) == owners
                    and self._recorder_owns_unsealed_session(recorder, session)
                    and getattr(self, "_stopping_session", None) != session)

        async with self._session_lifecycle_lock:
            if not current():
                return
            if session_recovery._read_open_capture_processing_intervals(str(recorder.dir)) != opened:
                raise SessionPersistenceError("original capture OPEN changed during retirement")
            tasks = {task for owner in owners for task in
                     (owner._stt_task, owner._mt_task, owner._speaker_task) if task is not None}
            tasks.discard(asyncio.current_task())
            for task in tasks:
                if not task.done():
                    task.cancel()
            done, pending = await asyncio.wait(tasks, timeout=2.0) if tasks else (set(), set())
            failures = [task.exception() for task in done if not task.cancelled()]
            failed = any(error is not None for error in failures)
            if not current():
                return
            self._capture_only_active = True
            self._capture_only_channels.update(owner._capture_channel_snapshot for owner in owners)
            detail = "Model-use policy revoked live processing; original canonical audio awaits recovery."
            if pending or failed:
                detail += " Processing retirement has an unresolved owned task liability."
            recorder.mark_processing_fault(detail)
            self._capture_pipeline_detail = detail
            await self.broadcast({"type": "session_state", "session_id": session,
                                  "state": "recording", "phase": "capture",
                                  "completed": 0, "total": 0, "detail": detail,
                                  "recoverable": True})

    async def _retire_revoked_processing_for_shutdown(self):
        """Do not equate cancelled coroutines with the native append barrier."""
        owners = self._processing_policy_owners
        if not owners:
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 2.0
        tasks = {task for owner in owners for task in
                 (owner._stt_task, owner._mt_task, owner._speaker_task) if task is not None}
        coordinator = self._processing_policy_transition_task
        if coordinator is not None:
            tasks.add(coordinator)
        tasks.discard(asyncio.current_task())
        for task in tasks:
            if not task.done():
                task.cancel()
        done, pending = (await asyncio.wait(tasks, timeout=max(0, deadline - loop.time()))
                         if tasks else (set(), set()))
        errors = [task.exception() for task in done if not task.cancelled()]
        if pending:
            raise SessionPersistenceError("shutdown retains nonterminal processing owners")
        # Native workers may still hold this lock after their coroutine is done.
        # Never cancel the retained to_thread task or replace it on a retry.
        for owner in owners:
            if owner._processing_policy_writer_fence is None:
                coroutine = asyncio.to_thread(owner.close_pending_final_admission,
                                              owner._session_id_snapshot)
                try:
                    task = asyncio.create_task(coroutine, name="processing-writer-fence")
                except BaseException:
                    coroutine.close()
                    raise
                owner._processing_policy_writer_fence = task
        fences = {owner._processing_policy_writer_fence for owner in owners}
        done, pending = await asyncio.wait(fences, timeout=max(0, deadline - loop.time()))
        if pending:
            raise SessionPersistenceError("shutdown retains an unfenced native pending-final writer")
        if any(task.cancelled() or task.exception() is not None or task.result() is not True
               for task in done):
            raise SessionPersistenceError("shutdown pending-final writer fence refused")
        if any(error is not None for error in errors):
            recorder = owners[0].recorder
            recorder.mark_processing_fault("Processing task failed before shutdown; native writer fenced.")

    def _on_startup_recovery_done(self, task) -> None:
        """Surface a recovery coordinator failure and keep capture closed."""
        if task.cancelled():
            return
        try:
            exc = task.exception()
        except Exception as callback_error:  # pragma: no cover - defensive
            exc = callback_error
        if exc is None:
            return
        self._startup_recovery_ready = False
        self._startup_recovery_error = f"{type(exc).__name__}: {exc}"[:512]
        self.status = "error"
        print(
            f"[startup] crash recovery failed closed: {self._startup_recovery_error}",
            flush=True,
        )
        if self.loop is not None and not self.loop.is_closed():
            self.loop.create_task(
                self.broadcast(
                    {
                        "type": "status",
                        "status": "error",
                        "recording": False,
                        "session_id": None,
                        "capture_ready": False,
                        "detail": (
                            "Interrupted meeting recovery could not be verified; "
                            "recording remains blocked."
                        ),
                    }
                )
            )

    def _on_startup_maintenance_done(self, task) -> None:
        """Retain an inspectable verdict for non-critical startup work."""
        if task.cancelled():
            return
        try:
            exc = task.exception()
        except Exception as callback_error:  # pragma: no cover - defensive
            exc = callback_error
        if exc is None:
            return
        current = getattr(self, "_startup_maintenance_status", {})
        pending = list(current.get("pending") or [])
        errors = list(current.get("errors") or [])
        errors.append({
            "kind": "startup_maintenance",
            "reason": f"{type(exc).__name__}: {exc}"[:512],
        })
        self._startup_maintenance_status = {
            **current,
            "state": "failed",
            "pending": pending,
            "errors": errors,
        }
        print(
            "[startup] deferred maintenance failed without affecting capture: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

    def _startup_maintenance_is_blocked(self) -> bool:
        """Archive maintenance yields whenever capture is pending or active."""
        return bool(
            getattr(self, "_capture_start_pending", 0)
            or getattr(self, "_capture_only_active", False)
            or (
                self.pipeline is not None and getattr(self.pipeline, "recording", False)
            )
        )

    async def _wait_for_startup_maintenance_window(self) -> None:
        while self._startup_maintenance_is_blocked():
            await asyncio.sleep(0.25)

    async def _run_deferred_startup_maintenance(self) -> None:
        """Run non-critical archive work in cancellable, capture-aware batches."""
        status = self._startup_maintenance_status = {
            "state": "waiting_for_model",
            "pending": [],
            "errors": [],
            "model_wait_expired": False,
        }
        load_task = self._load_task
        if load_task is not None:
            done, _pending = await asyncio.wait(
                {load_task}, timeout=_STARTUP_MAINTENANCE_MODEL_WAIT_SECONDS)
            if not done:
                status["model_wait_expired"] = True
                print(
                    "[startup] model load still pending after maintenance "
                    f"deferral window ({_STARTUP_MAINTENANCE_MODEL_WAIT_SECONDS}s); "
                    "continuing bounded archive hygiene",
                    flush=True,
                )
            else:
                try:
                    await load_task
                except Exception:
                    # Model admission is independent of local archive hygiene.
                    pass

        status["state"] = "running"
        started = time.monotonic()
        notes_written = 0
        permission_entries = 0
        retention_removed = 0
        deferred_notes: list[str] = []
        bases = tuple(dict.fromkeys((_sessions_base(), _recordings_base())))
        for base in bases:
            _seen, written = await _run_startup_directory_batches(
                base,
                lambda anchored_base, names: notes_export.sweep_notes_projection(
                    [anchored_base],
                    session_names_by_base={anchored_base: names},
                    max_source_bytes=_STARTUP_NOTES_MAX_SOURCE_BYTES,
                    deferred_sessions=deferred_notes,
                ),
                before_batch=self._wait_for_startup_maintenance_window,
                batch_entries=_STARTUP_MAINTENANCE_BATCH_ENTRIES,
                worker_uses_anchored_root=True,
            )
            notes_written += written
        await asyncio.to_thread(meeting_export.retry_owed)  # copies a busy lock kept from being written
        for directory in deferred_notes:
            status["pending"].append({
                "kind": "notes_projection",
                "session": os.path.basename(directory),
                "reason": "source_byte_budget_exceeded",
            })

        permission_roots = tuple(
            dict.fromkeys(
                (
                    _sessions_base(),
                    session_v3_bridge.live_sessions_root(),
                )
            )
        )
        for root in permission_roots:
            permission_entries += await _remediate_startup_permissions_bounded(
                root, before_slice=self._wait_for_startup_maintenance_window,
            )

        # The top-level application files (not the runtime/session subtrees)
        # include config.json and export-audit.jsonl.  Harden those directly;
        # all descendants are handled cooperatively here as well.
        permission_entries += await _remediate_startup_permissions_bounded(
            str(application_data_root()),
            before_slice=self._wait_for_startup_maintenance_window,
            recursive=False,
        )

        policy = session_purge.configured_retention()
        if policy.retain_days is not None:
            initial_roots = session_purge.PurgeRoots.from_env(
                active_session_id=self.session_id
            )
            due_sessions: set[str] = set()
            for root in initial_roots.session_roots():
                def find_due_batch(names, root=root):
                    live_roots = session_purge.PurgeRoots.from_env(
                        active_session_id=self.session_id
                    )
                    due_sessions.update(session_purge.retention_due(
                        live_roots,
                        policy,
                        session_names_by_root={root: names},
                    ))
                    return 0

                await _run_startup_directory_batches(
                    root,
                    find_due_batch,
                    before_batch=self._wait_for_startup_maintenance_window,
                    batch_entries=_STARTUP_MAINTENANCE_BATCH_ENTRIES,
                )
            for session_id in sorted(due_sessions):
                entries = 0
                byte_count = 0
                within_budget = True
                for root in initial_roots.session_roots():
                    candidate = os.path.join(root, session_id)
                    ok, candidate_entries, candidate_bytes = (
                        await _bounded_startup_tree_cost(
                            candidate,
                            before_slice=self._wait_for_startup_maintenance_window,
                            max_entries=max(
                                0,
                                _STARTUP_RETENTION_MAX_SESSION_ENTRIES - entries,
                            ),
                            max_bytes=max(
                                0,
                                _STARTUP_RETENTION_MAX_SESSION_BYTES - byte_count,
                            ),
                        )
                    )
                    entries += candidate_entries
                    byte_count += candidate_bytes
                    if not ok:
                        within_budget = False
                        break
                if not within_budget:
                    status["pending"].append({
                        "kind": "retention",
                        "session": session_id,
                        "reason": "automatic_work_budget_exceeded",
                        "entries_observed": entries,
                        "bytes_observed": byte_count,
                    })
                    continue
                await self._wait_for_startup_maintenance_window()
                report = await asyncio.to_thread(
                    session_purge.purge_session,
                    session_id,
                    session_purge.PurgeRoots.from_env(
                        active_session_id=self.session_id),
                )
                if report.ok:
                    retention_removed += 1
                else:
                    status["errors"].append({
                        "kind": "retention",
                        "session": session_id,
                        "reason": "purge_incomplete",
                    })

        elapsed_ms = round((time.monotonic() - started) * 1000, 1)
        status.update({
            "state": (
                "complete_with_pending"
                if status["pending"] or status["errors"]
                else "complete"
            ),
            "elapsed_ms": elapsed_ms,
            "notes_written": notes_written,
            "permission_entries": permission_entries,
            "retention_removed": retention_removed,
        })
        print(
            "[startup] deferred maintenance complete "
            f"in {elapsed_ms}ms (notes={notes_written}, "
            f"permission_entries={permission_entries}, "
            f"retention_removed={retention_removed}, "
            f"pending={len(status['pending'])}, "
            f"errors={len(status['errors'])})",
            flush=True,
        )

    async def start(self):
        global _ACTIVE_SERVER
        _ACTIVE_SERVER = self
        self.loop = asyncio.get_running_loop()
        # Arm before the socket is created: there is no admission window in
        # which a client can race the crash-recovery cursor.
        self._startup_recovery_ready = False
        self._startup_recovery_error = None
        self.status = "recovering"
        metrics_task = None
        try:
            EchoGate.prepare()
            self._startup_resource_observed = asyncio.Event()
            self.resource_monitor.start()
            print(f"[sidecar] Starting WebSocket server on ws://{HOST}:{PORT}")
            endpoint = (
                {"host": HOST, "port": PORT} if self._replay_listener is None
                else {"sock": self._replay_listener}
            )
            async with websockets.serve(
                self.handler,
                **endpoint,
                max_size=MAX_WS_FRAME,
                ping_interval=WS_PING_INTERVAL_SEC,
                ping_timeout=WS_PING_TIMEOUT_SEC,
                origins=ALLOWED_ORIGINS,
            ):
                print(f"[sidecar] Server running on ws://{HOST}:{PORT}")
                # The port is now open. Recover interrupted sessions through a
                # cooperative cursor while clients observe an honest
                # ``recovering`` state. The recovery task opens capture before
                # it starts the heavyweight model loader.
                self._startup_recovery_task = asyncio.create_task(
                    self._run_startup_crash_recovery()
                )
                self._startup_recovery_task.add_done_callback(
                    self._on_startup_recovery_done
                )
                metrics_task = asyncio.create_task(self._runtime_metrics_loop())
                self._post_job_task = asyncio.create_task(self._post_job_loop())
                self._mt_backlog_task = asyncio.create_task(self._mt_backlog_loop())
                self._shutdown_future = self.loop.create_future()
                self._install_signal_handlers()
                await self._shutdown_future
        finally:
            processing_primary_error = sys.exception()
            self._shutting_down = True
            processing_retirement_error = None
            try:
                await self._retire_revoked_processing_for_shutdown()
            except BaseException as error:
                processing_retirement_error = error
            background_tasks = [
                task
                for task in (
                    metrics_task,
                    self._post_job_task,
                    self._mt_backlog_task,
                    self._startup_recovery_task,
                    self._startup_maintenance_task,
                    self._load_task,
                    self._system_activation_task,
                )
                if task is not None
            ]
            for task in background_tasks:
                task.cancel()
            if background_tasks:
                await asyncio.gather(*background_tasks, return_exceptions=True)
            self._close_mt_backlog_discovery()
            self.resource_monitor.stop()
            if processing_retirement_error is not None:
                if processing_primary_error is None:
                    raise processing_retirement_error
                processing_primary_error.add_note(
                    "secondary processing retirement refusal: "
                    + type(processing_retirement_error).__name__
                )
                raise processing_primary_error
            # Defensive close for startup failure and forced teardown. Normal
            # Stop/seal already closed these handles; this idempotent call
            # covers the lifecycle exits that never reached either operation.
            # The active v3 mirror owns a second, independent session-lifetime
            # producer lease. Close it first; sealed mirrors belong to their
            # tracked detached finalizers and are intentionally not selected.
            v3 = getattr(self, "_v3", None)
            if v3 is not None:
                try:
                    v3.close(self.active_recorder)
                except Exception as exc:
                    print(f"[v3] teardown close failed: {exc}", flush=True)
            close_recorder = getattr(self.active_recorder, "close", None)
            if callable(close_recorder):
                try:
                    close_recorder()
                except Exception as exc:
                    print(f"[recorder] teardown close failed: {exc}", flush=True)
            if _ACTIVE_SERVER is self:
                _ACTIVE_SERVER = None


def _take_replay_listener(value: str) -> Socket:
    """Take custody of the source replay launcher's prebound local socket."""
    startup = get_startup_context()
    support = application_data_root()
    if (
        os.environ.get("MALBIT_PRODUCTION") == "1"
        or not startup.isolate_owner_data
        or not startup.transport.sidecar_token.strip()
        or startup.transport.application_support_dir != str(support)
        or startup.transport.recordings_dir != str(support / "sessions")
        or Path(_sessions_base()).resolve() != support / "sessions"
    ):
        raise ValueError("Replay listener requires explicit isolated source storage and authentication")
    from platform_os import adopt_replay_listener
    from platform_paths import refuse_isolated_owner_path

    refuse_isolated_owner_path(support)
    refuse_isolated_owner_path(support / "sessions")
    return adopt_replay_listener(value, PORT, support)


def main():
    from app_bootstrap import run
    replay_fd = os.environ.pop("MALBIT_REPLAY_LISTENER_FD", None)
    if replay_fd is None:
        run(SidecarServer, shutdown_timeout=SHUTDOWN_TOTAL_TIMEOUT_SEC)
    else:
        with _take_replay_listener(replay_fd) as listener:
            run(lambda: SidecarServer(replay_listener=listener),
                shutdown_timeout=SHUTDOWN_TOTAL_TIMEOUT_SEC)


if __name__ == "__main__":
    main()
