"""Batch / file-input mode: run a saved audio file straight through the FULL
production Pipeline (VAD -> STT -> MT -> speaker -> SessionRecorder) with NO
WebSocket and NO acoustic replay.

This reuses the live pipeline 100%, so the transcript matches what the live app
would produce on CLEAN input — which is exactly what you want for (a) evaluating
the pipeline on a recording without playing it through speakers (acoustic replay
loses ~45% of speech to mic degradation), and (b) transcribing an already-recorded
meeting. 100% local.

Usage:
  sidecar/.venv312/bin/python sidecar/batch.py <audio_file> [--engine quality|fast|mock]

Writes a recordings/<timestamp>/ folder (transcript.txt + audio.mp3) via the
existing SessionRecorder and prints the path. Set MALBIT_DEBUG=1 to also get
debug.log in that folder.
"""
import argparse
import asyncio
import collections
import json
import os
import subprocess
import sys
import threading
import time
import uuid

import numpy as np

from terminology import TerminologyEngine
from speaker import SpeakerTracker
from stt import StreamingSTT, SAMPLE_RATE
from ffmpeg_util import find_ffmpeg
from resource_arbiter import ResourceArbiter
import main as sidecar_main
from main import Pipeline, DEBUG
from session_recovery import SessionRecoveryMixin
from job_scheduler import JobSchedulerMixin


class IncompleteReplay(RuntimeError):
    """A replay exited its pipeline without a complete durable record."""


class InvalidRtfxMode(ValueError):
    """The replay settings cannot produce a comparable RTFx result."""


def _require_complete_replay(output_dir: str | None) -> None:
    if not output_dir:
        raise IncompleteReplay("batch replay did not publish a session")
    try:
        with open(os.path.join(output_dir, "session.json"), encoding="utf-8") as handle:
            state = json.load(handle)
    except (OSError, ValueError) as exc:
        raise IncompleteReplay("batch replay could not verify its saved session") from exc
    if (
        not isinstance(state, dict)
        or state.get("lifecycle_state") not in {"complete", "complete_degraded"}
        or state.get("record_complete") is not True
    ):
        raise IncompleteReplay("batch replay saved an incomplete record; recovery may be required")


def _decode_audio(path: str) -> np.ndarray:
    """Decode any ffmpeg-readable file to 16 kHz mono float32 (same format the
    AudioWorklet produces live)."""
    if not os.path.exists(path):
        raise SystemExit(f"[batch] file not found: {path}")
    raw = subprocess.run(
        [find_ffmpeg(), "-v", "quiet", "-i", path, "-ac", "1",
         "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True,
    ).stdout
    if not raw:
        raise SystemExit(f"[batch] could not decode audio: {path} (is ffmpeg installed?)")
    return np.frombuffer(raw, dtype=np.float32).copy()


class BatchServer(SessionRecoveryMixin, JobSchedulerMixin):
    """Minimal stand-in for SidecarServer. Satisfies the interface Pipeline calls
    (broadcast / note_translation_failed / stt / speaker_tracker / term_engine /
    primary_lang) but collects messages instead of sending them over WebSocket."""

    queue_untranslated = sidecar_main.SidecarServer.queue_untranslated

    def __init__(self, term_engine, speaker_tracker, stt):
        self.term_engine = term_engine
        self.speaker_tracker = speaker_tracker
        self.stt = stt
        self.primary_lang = "auto"
        self.clients = set()
        self.events = []
        self.active_recorder = sidecar_main._RECORDER
        self.session_id = str(uuid.uuid4())
        self.mt_backlog = collections.deque()
        self._mt_backlog_lock = threading.Lock()
        self._mt_backlog_fifo_fenced = False  # fresh one-shot batch session
        self._durable_mt_lock = threading.RLock()
        self._durable_mt_claimed = set()
        self._durable_mt_hot = {}
        self._authoritative_mt_recovery_pending = False
        # B4 fixup (SONNET_FIXUP_PLAN_2026-07-08.md): Pipeline._locked_stt
        # reads server.stt_gpu_lock on every decode call — missing this
        # silently crashed EVERY final decode in batch mode (caught by
        # _finalize's own except-and-continue, so it looked like "it ran"
        # but produced an empty/degraded transcript instead of an error).
        self.stt_gpu_lock = threading.Lock()
        # 2026-07-25: without a resource_arbiter attribute, Pipeline._run_
        # translation's `getattr(self.server, "resource_arbiter", None)` is
        # always None here, so it took the early-return path straight to
        # _run_translation_admitted — meaning EVERY admission-queueing/
        # preview-preemption behavior the real SidecarServer has was silently
        # absent from every batch.py timing measurement ever taken, despite
        # this module's own docstring promising "reuses the live pipeline
        # 100%". speech_active/recording_active only gate OPTIONAL-priority
        # jobs (summary/diarization background work), never FINAL_MT/preview,
        # which is what actually drives live latency — simple stand-ins are
        # faithful enough for that, matching real SidecarServer's defaults.
        self.resource_arbiter = ResourceArbiter(
            enabled=True,
            # Keep replay scheduling faithful to the live signed-profile
            # experiment. Default off preserves historical batch evidence.
            dual_slot=False,
            speech_active=lambda: False,
            recording_active=lambda: True,
        )

    async def broadcast(self, message: dict):
        self.events.append(message)
        if message.get("type") == "translation" and message.get("done"):
            # Live echo so a long run shows progress; the authoritative record is
            # written by SessionRecorder on stop().
            print(f"[batch] +translation (uid={message.get('id')})", flush=True)

    def note_translation_failed(self, loop):
        print("[batch] translation failed — is Ollama running with the model?",
              file=sys.stderr, flush=True)

    def open_items_note_final(self, **_kwargs):
        """The file replay gate does not run the optional live open-items UI.

        Keep the production Pipeline interface complete without emitting one
        misleading warning per successfully translated utterance.  Post-session
        open-items reconciliation remains separately exercised by its own gate.
        """
        return None


def _drain_loop_busy(pipeline, server) -> bool:
    """True while run()'s drain loop must keep waiting.

    Pulled out of run() as a pure, duck-typed function (not tied to a real
    Pipeline/BatchServer instance) purely so its exact busy criteria are
    independently testable without standing up real audio/STT/MT -- see
    sidecar/tests/test_batch_server_parity.py's drain-loop tests.
    """
    return (
        not pipeline.audio_q.empty()
        or bool(getattr(pipeline, "_backlog", ()))
        or not pipeline.mt_final_q.empty()
        or (
            callable(getattr(server, "has_authoritative_mt", None))
            and server.has_authoritative_mt()
        )
        or pipeline._mt_preview is not None
        or getattr(pipeline, "_finalize_in_progress", False)
    )


async def run(
    path: str, engine: str, realtime: bool = False, *,
    warm_model: bool = False, report_rtfx: bool = False,
):
    if report_rtfx and (not warm_model or realtime or engine == "mock"):
        raise InvalidRtfxMode(
            "--report-rtfx requires --warm-model, a real engine, and unpaced replay"
        )
    print(f"[batch] decoding {path} ...", flush=True)
    audio = _decode_audio(path)
    dur = len(audio) / SAMPLE_RATE
    print(f"[batch] {dur:.1f}s of audio @ {SAMPLE_RATE} Hz, engine={engine}"
          f"{' (realtime)' if realtime else ''}", flush=True)

    term = TerminologyEngine()
    stt = StreamingSTT(whisper_prompt=term.get_whisper_prompt(), debug=DEBUG, term_engine=term)
    server = BatchServer(term, SpeakerTracker(), stt)
    pipeline = Pipeline(server, term, engine=engine)

    if warm_model:
        # Make warm runs comparable to capture after the desktop is ready.
        # Keep this outside the paced audio clock and fail before admitting
        # any utterances if the production readiness probe fails.
        warmup_started = time.monotonic()
        await asyncio.to_thread(pipeline.translator.warmup)
        print(f"[batch] translation warmup: {time.monotonic() - warmup_started:.2f}s", flush=True)

    trailing_silence = np.zeros(int(SAMPLE_RATE * 0.8), dtype=np.float32)
    rtfx_started = time.monotonic() if report_rtfx else None
    pipeline.start(replay_pcm_samples=len(audio) + len(trailing_silence))
    CHUNK = 4096  # 256 ms, same as the live AudioWorklet frame
    qmax = pipeline.audio_q.maxsize or 64
    for i in range(0, len(audio), CHUNK):
        # Backpressure: never let the queue reach the latest-wins drain point, or
        # audio would be silently discarded faster than the STT loop consumes it.
        while pipeline.audio_q.qsize() > qmax * 0.5:
            await asyncio.sleep(0.05)
        pipeline.ingest(audio[i:i + CHUNK])
        if realtime:
            # V2: pace the feed at 1x wall-clock so the logged latency fields
            # (mt_queue_ms/response_ms/...) and thermal profile are meaningful,
            # instead of the fast-feed default that compresses 45 min into a
            # GPU-bound burst. eval/latency_report.py + scripts/thermal_profile.sh
            # consume paced replays.
            await asyncio.sleep(CHUNK / SAMPLE_RATE)
        elif (i // CHUNK) % 4 == 0:
            await asyncio.sleep(0)  # let the STT loop run
    # EOF: trailing silence so EnergyVAD fires speech_ended on the final utterance.
    pipeline.ingest(trailing_silence)

    # Drain: wait until both the audio queue and MT queue have been idle for a
    # continuous window (long enough that it can't fall inside one decode+MT).
    deadline = time.time() + max(180.0, dur * 2.0)
    last_busy = time.time()
    drained_idle = False
    while time.time() < deadline:
        busy = _drain_loop_busy(pipeline, server)
        if busy:
            last_busy = time.time()
        elif time.time() - last_busy > 1.0:
            drained_idle = True
            break
        await asyncio.sleep(0.25)
    if not drained_idle:
        print(
            "[batch] WARNING: drain deadline reached. "
            f"audio_queue={pipeline.audio_q.qsize()} "
            f"final_queue={pipeline.mt_final_q.qsize()} "
            f"authoritative_mt={server.has_authoritative_mt()} "
            f"preview={pipeline._mt_preview is not None} "
            f"finalizing={pipeline._finalize_in_progress} "
            f"mt_claimed={len(server._durable_mt_claimed)} "
            f"mt_hot={len(server._durable_mt_hot)} "
            f"mt_recovery_pending={server._authoritative_mt_recovery_pending}. "
            "The saved transcript may be incomplete.",
            file=sys.stderr,
            flush=True,
        )

    out_dir = getattr(sidecar_main._RECORDER, "dir", None)
    if drained_idle:
        # Empty queues do not prove VAD has closed the last utterance.
        await pipeline.stop_and_flush(synchronous_diarization=True)
    else:
        pipeline.stop(synchronous_diarization=True)
    if out_dir:
        print(f"\n[batch] transcript -> {out_dir}/transcript.txt")
        print(f"[batch] audio      -> {out_dir}/audio.mp3")
        if DEBUG:
            print(f"[batch] debug log  -> {out_dir}/debug.log")
        # 2026-08-22: batch.py creates its own session directly, bypassing
        # main()'s startup (where the permission backfill is wired). Found
        # live: real meeting content world-readable after this session's
        # own M-22 fresh-recording sweep.
        try:
            import session_store_v3
            session_store_v3.remediate_legacy_session_permissions(out_dir)
        except Exception as e:
            print(f"[batch] permission backfill skipped: {e}", flush=True)
    if not drained_idle:
        raise TimeoutError("batch replay did not finish draining")
    _require_complete_replay(out_dir)
    if rtfx_started is not None:
        elapsed = time.monotonic() - rtfx_started
        report = {
            "measurement_surface": "translation-prewarmed batch pipeline",
            "engine": engine,
            "audio_seconds": dur,
            "processing_seconds": elapsed,
            "rtfx": dur / elapsed,
        }
        print(f"MALBIT_BATCH_RTFX={json.dumps(report)}", flush=True)
    print("[batch] done.", flush=True)


def cli():
    ap = argparse.ArgumentParser(
        description="Run an audio file through the Malbit pipeline (no mic, no acoustic replay)."
    )
    ap.add_argument("audio", help="path to an audio file (mp3/wav/m4a/...)")
    ap.add_argument("--engine", default="quality", choices=("quality", "fast", "mock"),
                    help="translation engine (default: quality)")
    ap.add_argument("--realtime", action="store_true",
                    help="pace the feed at 1x wall-clock so latency fields + thermal "
                         "profile are meaningful (default: fast-feed for quality runs)")
    ap.add_argument("--warm-model", action="store_true",
                    help="require the production translation warmup before feeding audio")
    ap.add_argument("--report-rtfx", action="store_true",
                    help="report batch RTFx after verifying a complete replay record")
    args = ap.parse_args()
    engine = args.engine
    try:
        asyncio.run(run(args.audio, engine, realtime=args.realtime, warm_model=args.warm_model,
                        report_rtfx=args.report_rtfx))
    except InvalidRtfxMode as exc:
        ap.error(str(exc))
    except (TimeoutError, IncompleteReplay) as exc:
        print(f"[batch] {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    cli()
